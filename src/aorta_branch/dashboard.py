"""Everything the dashboard shows, as plain functions (the Streamlit page only lays them out).

A run, step by step, as the New scan panel shows it (:data:`STEPS`):

1. **Checked the files**: read the CT and mask, refuse anything the pipeline cannot run on, in
   plain language (:class:`InputError`).
2. **Prepared the scan**: Phase 2 preprocessing (frozen).
3. **Found branches**: the frozen method (OOF).
4. **Measured them**: the finish (trace, measure, size rules).
5. **Built the 3D view**: the scene and slice atlases (:mod:`aorta_branch.scene`).

Steps 3 and 4 are reported by :func:`aorta_branch.pipeline.find_branches`'s ``progress``
callback, which changes nothing in the results. Uploaded files are written to a temporary
folder, read, and deleted before the pipeline starts; nothing is stored.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import SimpleITK as sitk

from aorta_branch import io, pipeline, preprocess, scene
from aorta_branch.config import load_config, load_detect_config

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
        return read_image(path, filename, role)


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
        synthetic=synthetic,
        step_seconds=times,
    )


def run_example(on_step: StepCallback | None = None) -> Run:
    """Run everything on the synthetic example, drawn in memory (:mod:`aorta_branch.example`)."""
    from aorta_branch import example

    drawn = example.build_example()
    return run_images(drawn.image, drawn.mask, drawn.name, on_step, synthetic=True)


# --------------------------------------------------------------------------- words


#: Names of each direction's positive and negative sense, in LPS order (x, y, z).
_SENSES = (("left", "right"), ("posterior", "anterior"), ("superior", "inferior"))
#: A component this large is named; half as large is "slightly".
NAMED, SLIGHT = 0.5, 0.25


def course_terms(direction: Any) -> tuple[list[str], list[str]]:
    """The words for where a branch heads: (clear, slight), largest component first.

    Components with ``|c| >= 0.5`` are named, ``0.25 <= |c| < 0.5`` are "slightly"; smaller
    ones are left out. LPS: +x left, +y posterior, +z superior.
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    clear, slight = [], []
    for k in np.argsort(-np.abs(d)):
        word = _SENSES[k][0] if d[k] > 0 else _SENSES[k][1]
        if abs(d[k]) >= NAMED:
            clear.append(word)
        elif abs(d[k]) >= SLIGHT:
            slight.append(word)
    return clear, slight


def course_words(direction: Any) -> str:
    """Plain words for a branch's course, e.g. ``"Right, slightly inferior"``."""
    clear, slight = course_terms(direction)
    parts = []
    if clear:
        parts.append(" and ".join(clear))
    if slight:
        parts.append("slightly " + " and ".join(slight))
    text = ", ".join(parts)
    return text[:1].upper() + text[1:]


def wall_words(wall: str) -> str:
    """``"right anterolateral"`` → ``"Right anterolateral wall"``."""
    return wall[:1].upper() + wall[1:] + " wall"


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
