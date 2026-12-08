"""Everything the dashboard shows, as plain functions (the Streamlit page only lays them out).

A run, step by step, as the New scan panel shows it (:data:`STEPS`):

1. **Checked the files**: read the CT and mask, refuse anything the pipeline cannot run on, in
   plain language (:class:`InputError`), including scans too large for the free host
   (:data:`MAX_SCAN_VOXELS`, :data:`MAX_PREPARED_VOXELS`).
2. **Prepared the scan**: Phase 2 preprocessing (frozen).
3. **Found branches**: the frozen method (OOF).
4. **Measured them**: the finish (trace, measure, size rules).
5. **Built the 3D view**: the scene and slice atlases (:mod:`aorta_branch.scene`).

Steps 3 and 4 are reported by :func:`aorta_branch.pipeline.find_branches`'s ``progress``
callback, which changes nothing in the results. Uploaded files are written to a temporary
folder, read, and deleted before the pipeline starts; nothing is stored.

The results view (:func:`component_html`) is one self-contained HTML page built from
``static/``: ``viewer.js`` (the 3D view, WebGL), ``slicer.js`` (slices cut live from the
atlases), ``app.js`` (toolbar, findings, selection) and ``dashboard.html`` (markup and CSS),
with the scene, the atlases, the findings text and the bundled fonts inlined.
"""

from __future__ import annotations

import base64
import json
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

from aorta_branch import io, pipeline, preprocess, quality, report, scene
from aorta_branch import mask as mask_ops
from aorta_branch.config import PreprocessConfig, load_config, load_detect_config
from aorta_branch.words import (  # noqa: F401  (also read as dashboard.<name>)
    NAMED,
    SLIGHT,
    course_terms,
    course_words,
    point_words,
    signed,
    wall_words,
)

#: What the New scan panel lists while a scan runs, in order.
STEPS = (
    "Checked the files",
    "Prepared the scan",
    "Found branches",
    "Measured them",
    "Built the 3D view",
)
#: File endings the app accepts.
NIFTI_SUFFIXES = (".nii.gz", ".nii")
#: The study line's first words (the challenge's scans are CT angiograms).
MODALITY = "CT angiography"

#: Size limits for the free host (Streamlit Community Cloud, about 2.7 GB of memory), set from
#: one measurement of the 20 development scans (docs/phase4_plan.md, "Limits"). Peak memory
#: follows the voxels as stored while the scan is prepared, and the voxels after cropping and
#: resampling while branches are found. The worst development scans have 54 million and 21.8
#: million; at these limits the predicted peak is about 1.8 GB and 2.2 GB.
MAX_SCAN_VOXELS = 60_000_000
MAX_PREPARED_VOXELS = 25_000_000

#: Called with (step number from 0, seconds since the run started) as each step ends.
StepCallback = Callable[[int, float], None]


class InputError(ValueError):
    """A file the pipeline cannot run on. The message is plain language, shown as is."""


@dataclass(frozen=True)
class Run:
    """One finished scan: the pipeline's result and what the page draws."""

    case_name: str
    result: pipeline.CaseResult
    scene: dict[str, Any]
    atlases: dict[str, scene.Atlas]
    size: tuple[int, int, int]  # voxels (x, y, z) of the scan as uploaded
    spacing_mm: tuple[float, float, float]
    seconds: float
    quality: quality.Quality
    synthetic: bool = False
    step_seconds: list[float] = field(default_factory=list)

    @property
    def study_line(self) -> str:
        """``CT angiography · 512 × 512 × 400 · 0.70 × 0.70 × 0.80 mm · 6.0 s``."""
        size = " × ".join(str(n) for n in self.size)
        spacing = " × ".join(f"{s:.2f}" for s in self.spacing_mm)
        return f"{MODALITY} · {size} · {spacing} mm · {self.seconds:.1f} s"


# --------------------------------------------------------------------------- inputs


def case_name(filename: str) -> str:
    """The uploaded CT's file name without ``.nii`` / ``.nii.gz``."""
    name = Path(filename).name
    for suffix in NIFTI_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def load_upload(filename: str, data: bytes, role: str) -> sitk.Image:
    """Read one uploaded file through a temporary folder that is deleted at once.

    ``role`` names the file in messages ("CT" or "mask").
    """
    if not filename.lower().endswith(NIFTI_SUFFIXES):
        raise InputError(f"The {role} file must be NIfTI (.nii or .nii.gz); “{filename}” is not.")
    if not data:
        raise InputError(f"The {role} file “{filename}” is empty.")
    suffix = ".nii.gz" if filename.lower().endswith(".nii.gz") else ".nii"
    with tempfile.TemporaryDirectory(prefix="aorta-branch-") as folder:
        path = Path(folder) / f"{role.lower()}{suffix}"
        path.write_bytes(data)
        check_header(path, filename, role)
        return read_image(path, filename, role)


def check_header(path: Path | str, filename: str, role: str) -> None:
    """Refuse a file too large for the host from its header alone, before its voxels are read.

    A compressed file can be small and still unpack to a huge scan, so the header's grid is
    checked, not the file size. A header that cannot be read is left to :func:`read_image`,
    which explains it.
    """
    try:
        grid = io.read_header(path)
    except Exception:  # any reading failure: read_image gives the plain-language message
        return
    if grid.voxels > MAX_SCAN_VOXELS:
        raise InputError(
            f"The {role} file “{filename}” is too large for this free server: "
            f"{_size(grid.size)} voxels ({_millions(grid.voxels)} million; the limit is "
            f"{_millions(MAX_SCAN_VOXELS)} million). A scan cropped closer to the aorta will fit."
        )


def prepared_voxels(mask: sitk.Image, cfg: PreprocessConfig | None = None) -> int:
    """Voxels the prepared scan will have: the mask's box plus the crop margin, resampled.

    The same box and grid as :func:`aorta_branch.preprocess.prepare`, but from the mask as
    uploaded: preparation first keeps only the mask's largest piece, which can only shrink
    the box, so this never undercounts.
    """
    cfg = load_config() if cfg is None else cfg
    start, size = mask_ops.bounding_box_with_margin(mask, cfg.crop.margin_mm)
    box = sitk.RegionOfInterest(mask, size, start)
    grid, _ = preprocess.output_grid(box, cfg.resample.spacing_mm)
    return int(np.prod(grid, dtype=np.int64))


def check_prepared_size(mask: sitk.Image) -> None:
    """Refuse a scan whose prepared grid would need more memory than the host has."""
    n = prepared_voxels(mask)
    if n > MAX_PREPARED_VOXELS:
        raise InputError(
            "The aorta in this scan spans too large an area for this free server: around it, "
            f"the prepared scan would have {_millions(n)} million voxels (the limit is "
            f"{_millions(MAX_PREPARED_VOXELS)} million). A mask covering a shorter stretch of "
            "the aorta will fit."
        )


def _millions(n: int) -> str:
    return f"{n / 1e6:.1f}".removesuffix(".0")


def read_image(path: Path | str, filename: str, role: str) -> sitk.Image:
    """Load a NIfTI file, turning every failure into a plain-language :class:`InputError`."""
    try:
        image = io.load_image(path)
    except ValueError as err:
        if "rotation" in str(err) or "direction" in str(err):
            raise InputError(
                f"The {role} file “{filename}” stores an orientation that is not a rotation, "
                "so its voxels cannot be placed in millimetres."
            ) from err
        raise InputError(f"The {role} file “{filename}” could not be read as a 3D scan.") from err
    except (RuntimeError, OSError, TypeError, EOFError) as err:
        raise InputError(
            f"The {role} file “{filename}” could not be read. It may be damaged or not NIfTI."
        ) from err
    if image.GetDimension() != 3:
        raise InputError(f"The {role} file “{filename}” is not a 3D scan.")
    return image


def check_pair(ct: sitk.Image, mask: sitk.Image) -> None:
    """Refuse a CT and mask the pipeline cannot run on, in plain language."""
    if ct.GetSize() != mask.GetSize():
        raise InputError(
            "The CT and the mask have different sizes "
            f"({_size(ct.GetSize())} and {_size(mask.GetSize())} voxels). "
            "They must be on the same grid."
        )
    same = (
        np.allclose(ct.GetSpacing(), mask.GetSpacing(), atol=1e-4)
        and np.allclose(ct.GetOrigin(), mask.GetOrigin(), atol=1e-3)
        and np.allclose(ct.GetDirection(), mask.GetDirection(), atol=1e-4)
    )
    if not same:
        raise InputError(
            "The CT and the mask are not in the same place: their voxel size, position or "
            "orientation differ. They must be on the same grid."
        )
    if not (sitk.GetArrayViewFromImage(mask) > 0).any():
        raise InputError("The mask is empty: it marks no aorta.")


def _size(size: tuple[int, ...]) -> str:
    return " × ".join(str(n) for n in size)


# --------------------------------------------------------------------------- running


def run_upload(
    ct_name: str,
    ct_data: bytes,
    mask_name: str,
    mask_data: bytes,
    on_step: StepCallback | None = None,
) -> Run:
    """Check two uploaded files, then run everything on them."""
    start = perf_counter()
    ct = load_upload(ct_name, ct_data, "CT")
    mask = load_upload(mask_name, mask_data, "mask")
    return run_images(ct, mask, case_name(ct_name), on_step, start=start)


def run_images(
    ct: sitk.Image,
    mask: sitk.Image,
    name: str,
    on_step: StepCallback | None = None,
    synthetic: bool = False,
    start: float | None = None,
) -> Run:
    """Run the five steps on a CT and mask in memory (default: the frozen settings)."""
    start = perf_counter() if start is None else start
    times: list[float] = []

    def tick(step: int) -> None:
        times.append(perf_counter() - start)
        if on_step is not None:
            on_step(step, times[-1])

    check_pair(ct, mask)
    check_prepared_size(mask)
    image_quality = quality.check_scan(ct, mask)  # Phase 1's rules, on the scan as uploaded
    tick(0)
    try:
        prepared = preprocess.prepare(ct, mask, load_config(), name)
    except ValueError as err:  # preprocessing's own checks explain themselves in plain words
        raise InputError(f"This scan cannot be prepared. {err}") from err
    tick(1)
    result = pipeline.find_branches(
        prepared,
        load_detect_config(),
        progress=lambda stage: tick(2 if stage == pipeline.FOUND else 3),
    )
    built = scene.build_scene(result)
    atlases = scene.build_atlases(ct, mask, result)
    tick(4)
    size = ct.GetSize()
    spacing = ct.GetSpacing()
    return Run(
        case_name=name,
        result=result,
        scene=built,
        atlases=atlases,
        size=(int(size[0]), int(size[1]), int(size[2])),
        spacing_mm=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
        seconds=times[-1],
        quality=image_quality,
        synthetic=synthetic,
        step_seconds=times,
    )


def run_example(on_step: StepCallback | None = None) -> Run:
    """Run everything on the synthetic example, drawn in memory (:mod:`aorta_branch.example`)."""
    from aorta_branch import example

    drawn = example.build_example()
    return run_images(drawn.image, drawn.mask, drawn.name, on_step, synthetic=True)


# --------------------------------------------------------------------------- findings


def finding_rows(run: Run) -> list[dict[str, Any]]:
    """One row per branch for the findings list, superior to inferior."""
    rows = []
    for b in run.scene["branches"]:
        rows.append(
            {
                "id": b["id"],
                "name": f"Branch {b['id']}",
                "instance_id": b["name"],
                "colour": b["colour"],
                "origin": wall_words(b["origin_wall"]),
                "z_mm": b["ostium"][2],
                "diameter_mm": b["diameter_mm"],
                "course": course_words(b["direction"]),
                "ostium": b["ostium"],
                "seed": b["seed"],
                "direction": b["direction"],
            }
        )
    return rows


# --------------------------------------------------------------------------- the results view

#: Colours and fonts the 3D view and the slices draw with (DESIGN.md). The top level is dark
#: mode, which the black image panels always use; ``light`` replaces some of them in the 3D view
#: in light mode (darker shades, so lines and text keep their contrast on a light background).
COLOURS: dict[str, Any] = {
    "bg": "#000000",
    "aorta": "#DCE3EC",
    "aortaAlpha": 0.12,
    "rim": "#9FB6D6",
    "rimAlpha": 0.0,
    "cut": "#E0A458",
    "axial": "#E35D5D",
    "coronal": "#5DBB7A",
    "sagittal": "#E2C04D",
    "branch": ["#5B9BF8", "#F59E4C", "#43C59E", "#B48CF2", "#EF6F9B"],
    "ink": "#FFFFFF",
    "badge": "#11151B",
    "pillText": "#0A0D12",
    "dim": "#000000",
    "light": {
        "bg": "#F7F8FA",
        "aorta": "#7F90A6",
        "aortaAlpha": 0.1,
        "rim": "#000000",
        "rimAlpha": 0.45,
        "cut": "#A8651A",
        "axial": "#C43C3C",
        "coronal": "#2B8048",
        "sagittal": "#8E6E00",
        "branch": ["#1F6AD6", "#B8560C", "#0B7F5E", "#7348C8", "#C0336A"],
        "ink": "#1D232B",
        "badge": "#FFFFFF",
        "pillText": "#FFFFFF",
        "dim": "#FFFFFF",
    },
    "fontUi": "'Atkinson Hyperlegible Next', system-ui, sans-serif",
    "fontData": "'Atkinson Hyperlegible Mono', ui-monospace, monospace",
    "window": "W 700  L 200",
}
#: The page chrome's colours in each mode, as CSS variables (DESIGN.md). Header, toolbar,
#: findings and the 3D view follow the mode; the CT panels and the cross-section stay black.
CHROME: dict[str, dict[str, str]] = {
    "dark": {
        "bg-page": "#07090C",
        "bg-chrome": "#0C1015",
        "bg-toolbar": "#0A0D11",
        "bg-selected": "#141A21",
        "bg-hover": "#121820",
        "bg-control-hover": "#1A2029",
        "bg-3d": "#000000",
        "bg-float": "rgba(12, 16, 21, 0.7)",
        "line": "#1A1F26",
        "line-strong": "#232A33",
        "track": "#2A313B",
        "knob": "#07090C",
        "swatch-off": "#4A525D",
        "text-strong": "#F1F3F6",
        "text": "#D7DCE2",
        "text-soft": "#C3CAD2",
        "text-muted": "#8B949E",
        "text-off": "#7D8691",
        "value": "#E6EAEE",
        "ok": "#4CC285",
        "warn": "#E8A33D",
        "bg-warn": "#2A2111",
        "focus": "#8AB4F8",
        "primary-bg": "#E6EAEE",
        "primary-fg": "#07090C",
        "cut": "#E0A458",
    },
    "light": {
        "bg-page": "#F7F8FA",
        "bg-chrome": "#FFFFFF",
        "bg-toolbar": "#F7F8FA",
        "bg-selected": "#E8ECF1",
        "bg-hover": "#EEF1F4",
        "bg-control-hover": "#E8ECF1",
        "bg-3d": "#F7F8FA",
        "bg-float": "rgba(255, 255, 255, 0.85)",
        "line": "#E2E7ED",
        "line-strong": "#D0D7DF",
        "track": "#C9D0D8",
        "knob": "#FFFFFF",
        "swatch-off": "#7A8592",
        "text-strong": "#0B0E12",
        "text": "#1D232B",
        "text-soft": "#333B46",
        "text-muted": "#55606C",
        "text-off": "#5E6874",
        "value": "#1D232B",
        "ok": "#17804F",
        "warn": "#8A5300",
        "bg-warn": "#FFF4DB",
        "focus": "#1F6AD6",
        "primary-bg": "#1D232B",
        "primary-fg": "#FFFFFF",
        "cut": "#A8651A",
    },
}
#: Where the chosen mode is remembered in the browser (both the page and the header read it).
THEME_KEY = "aorta-branch-theme"


def css_vars(selector: str, mode: str) -> str:
    """One CSS rule setting the chrome's variables for ``mode`` ("dark" or "light")."""
    body = " ".join(f"--{name}: {value};" for name, value in CHROME[mode].items())
    return f"{selector} {{ {body} }}"


def theme_css(prefix: str = "") -> str:
    """The chrome's variables: dark by default (whatever the system's setting), light when
    the page's ``<html>`` carries the class ``{prefix}light`` (the user chose light)."""
    return "\n".join([css_vars(":root", "dark"), css_vars(f"html.{prefix}light", "light")])


#: The page's files, in ``src/aorta_branch/static/``.
STATIC = Path(__file__).parent / "static"
#: Script files, in the order the page loads them.
SCRIPTS = ("viewer.js", "slicer.js", "app.js")
#: The fonts (SIL Open Font License; the licence texts sit beside them).
FONTS = {
    "Atkinson Hyperlegible Next": ("AtkinsonHyperlegibleNext-wght.ttf", "400 600"),
    "Atkinson Hyperlegible Mono": ("AtkinsonHyperlegibleMono-wght.ttf", "400 500"),
}


#: The line mark (the aorta with branches leaving it) on an 18-unit square: (start, end) pairs.
MARK_LINES = (((8, 1.5), (8, 16.5)), ((8, 6.5), (14, 4)), ((8, 10), (3, 11.5)), ((8, 13), (13, 15)))


def favicon(size: int = 64) -> Image.Image:
    """The browser-tab icon: the line mark, light on the chrome colour (DESIGN.md), drawn
    four times larger and shrunk so its edges are smooth."""
    big = size * 4
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, big - 1, big - 1), radius=big // 5, fill="#0C1015")
    scale = big / 18
    width = round(1.8 * scale)
    for (x0, y0), (x1, y1) in MARK_LINES:
        a, b = (x0 * scale, y0 * scale), (x1 * scale, y1 * scale)
        draw.line((a, b), fill="#D7DCE2", width=width)
        for x, y in (a, b):  # round ends
            r = width / 2
            draw.ellipse((x - r, y - r, x + r, y + r), fill="#D7DCE2")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def font_faces() -> str:
    """``@font-face`` rules with the bundled fonts inlined, so the page needs no network."""
    rules = []
    for family, (filename, weights) in FONTS.items():
        data = base64.b64encode((STATIC / "fonts" / filename).read_bytes()).decode("ascii")
        rules.append(
            f'@font-face {{ font-family: "{family}"; font-weight: {weights}; font-display: swap; '
            f'src: url(data:font/ttf;base64,{data}) format("truetype"); }}'
        )
    return "\n".join(rules)


def view_rows(run: Run) -> list[dict[str, Any]]:
    """The findings panel's text for each branch, formatted as the screen shows it."""
    rows = []
    for r in finding_rows(run):
        d = r["direction"]
        rows.append(
            {
                "id": r["id"],
                "name": r["name"],
                "wall": r["origin"].removesuffix(" wall"),
                "origin": r["origin"],
                "z": signed(r["z_mm"], 1),
                "diameter": f"{r['diameter_mm']:.2f}",
                "course": r["course"],
                "ostium": point_words(r["ostium"]),
                "seed": point_words(r["seed"]),
                "direction": "(" + point_words(d, 3) + ")",
            }
        )
    return rows


def view_data(run: Run) -> dict[str, Any]:
    """Everything the results view's page reads: scene, atlases, text and colours."""
    return {
        "scene": run.scene,
        "atlases": {k: a.to_json() for k, a in run.atlases.items()},
        "rows": view_rows(run),
        "quality": {
            "label": run.quality.label,
            "level": run.quality.level,
            "facts": run.quality.facts(),
            "warnings": [a.message for a in run.quality.alerts],
        },
        "report": report.report_sentences(finding_rows(run), len(run.scene["cut_ends"])),
        "method": report.METHOD,
        "colours": COLOURS,
        "themeKey": THEME_KEY,
    }


# --------------------------------------------------------------------------- downloads


def downloads(run: Run) -> dict[str, tuple[str, str, str]]:
    """The header's three downloads: label → (file name, text, MIME type)."""
    rows = finding_rows(run)
    text = report.report_text(
        run.case_name,
        run.study_line,
        rows,
        len(run.scene["cut_ends"]),
        run.quality.label,
        run.quality.facts(),
        [a.message for a in run.quality.alerts],
    )
    stem = run.case_name or "scan"
    return {
        "JSON": (f"{stem}_branches.json", report.json_text(run.result), "application/json"),
        "CSV": (f"{stem}_branches.csv", report.csv_text(rows), "text/csv"),
        "Report": (f"{stem}_report.txt", text, "text/plain"),
    }


def component_html(run: Run) -> str:
    """The results view as one self-contained HTML page: toolbar, 3D view, the three live
    slice panels and the findings panel. Every interaction runs in the page's own JavaScript
    (``static/``); nothing goes back to Python."""
    page = (STATIC / "dashboard.html").read_text(encoding="utf-8")
    # No "<" may reach the HTML parser from the data (a file name could hold "</script>");
    # "<" reads the same in JSON.
    data = json.dumps(view_data(run), separators=(",", ":")).replace("<", "\\u003c")
    scripts = "\n".join((STATIC / name).read_text(encoding="utf-8") for name in SCRIPTS)
    if "</script" in scripts:
        raise ValueError("A script file must not contain '</script'.")
    parts = {
        "/*__FONT_FACES__*/": font_faces(),
        "/*__THEME__*/": theme_css() + "\n" + css_vars(".ct", "dark"),
        "__DATA__": data,
        "/*__SCRIPTS__*/": scripts,
    }
    for marker in parts:
        if page.count(marker) != 1:
            raise ValueError(f"dashboard.html must hold {marker} exactly once.")
    # One pass, so text put in never gets searched for the next marker.
    pattern = "|".join(re.escape(m) for m in parts)
    return re.sub(pattern, lambda m: parts[m.group(0)], page)
