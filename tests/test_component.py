"""Tests for the results view (``dashboard.component_html`` and ``static/``), synthetic data only.

The page's slicing maths (``static/slicer.js``) runs in Node here (skipped if Node is missing):
its atlas unpacking must give back the cropped volumes exactly, and its slices must show each
branch's label at the branch's own mm position, on straight and tilted grids alike.
"""

from __future__ import annotations

import base64
import io as _bytes_io
import json
import re
import shutil
import subprocess
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aorta_branch import dashboard, phantoms, pipeline, report, scene, words

ROOT = Path(__file__).resolve().parents[1]
SLICER = ROOT / "src" / "aorta_branch" / "static" / "slicer.js"
CHECK = Path(__file__).parent / "js" / "slicer_check.js"
NODE = shutil.which("node")
TILTS = [0.0, 10.0]
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


@cache
def run(tilt_deg: float = 0.0) -> dashboard.Run:
    p = phantoms.aorta_phantom("straight", spacing_mm=0.8, noise_sd_hu=20.0, tilt_deg=tilt_deg)
    return dashboard.run_images(p.image, p.mask, f"straight-{tilt_deg:g}")


@cache
def known(tilt_deg: float = 0.0):
    return phantoms.aorta_phantom("straight", spacing_mm=0.8, noise_sd_hu=20.0, tilt_deg=tilt_deg)


def page_data(html: str) -> dict:
    found = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    assert found
    return json.loads(found.group(1))


# --------------------------------------------------------------------------- the page


def test_the_page_holds_every_branch_ostium_and_cut_end():
    r = run()
    html = dashboard.component_html(r)
    data = page_data(html)
    daughters = pipeline.to_json(r.result)["daughters"]
    assert [b["ostium"] for b in data["scene"]["branches"]] == [
        d["ostium_xyz_mm"] for d in daughters
    ]
    assert [b["seed"] for b in data["scene"]["branches"]] == [d["seed_xyz_mm"] for d in daughters]
    assert len(data["rows"]) == len(daughters) > 0
    assert data["scene"]["cut_ends"] == r.scene["cut_ends"]
    assert len(data["scene"]["cut_ends"]) == 2
    assert set(data["atlases"]) == {"ct", "mask", "labels"}


def test_the_page_shows_quality_the_report_and_the_status_bar():
    r = run()
    html = dashboard.component_html(r)
    data = page_data(html)
    assert data["quality"]["label"] == r.quality.label
    assert data["quality"]["tone"] == r.quality.tone
    assert data["quality"]["warnings"] == [a.message for a in r.quality.alerts]
    assert [list(f) for f in r.quality.facts()] == data["quality"]["facts"]
    assert data["report"][: len(r.scene["branches"])] == [
        report.branch_sentence(row) for row in dashboard.finding_rows(r)
    ]
    assert data["method"] == report.METHOD
    for marker in ('id="alert"', 'id="report"', 'id="quality-facts"', 'id="cursor-pos"'):
        assert marker in html


def test_the_page_is_self_contained():
    html = dashboard.component_html(run())
    for marker in ("/*__FONT_FACES__*/", "__DATA__", "/*__SCRIPTS__*/"):
        assert marker not in html
    assert html.count("data:font/ttf;base64,") == 2
    assert "createViewer" in html and "createSlicer" in html
    assert "http://" not in html and "https://" not in html.replace("http://www.w3.org", "")


def test_no_text_in_the_data_can_end_the_script_early():
    r = run()
    named = replace(r, scene={**r.scene, "case_id": "</script><b>x"})
    html = dashboard.component_html(named)
    data_part = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert "<" not in data_part
    assert page_data(html)["scene"]["case_id"] == "</script><b>x"


def test_the_findings_text_is_formatted_as_the_screen_shows_it():
    r = run()
    rows = dashboard.view_rows(r)
    for row, b in zip(rows, r.scene["branches"], strict=True):
        assert row["name"] == f"Branch {b['id']}"
        assert row["diameter"] == f"{b['diameter_mm']:.2f}"
        assert row["origin"] == row["wall"] + " wall"
        assert row["direction"].startswith("(") and row["direction"].endswith(")")
        assert "-" not in row["ostium"] + row["seed"] + row["direction"] + row["z"]
        x, y, z = (float(v.replace("−", "-")) for v in row["ostium"].split(", "))
        assert (x, y, z) == pytest.approx(b["ostium"], abs=0.006)


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two ``#RRGGBB`` colours."""

    def lum(h: str) -> float:
        c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    hi, lo = sorted([lum(a), lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_both_modes_set_every_chrome_colour_and_light_text_is_readable():
    dark, light = dashboard.CHROME["dark"], dashboard.CHROME["light"]
    assert dark.keys() == light.keys()
    for surface in ("bg-chrome", "bg-toolbar", "bg-selected"):
        for text in ("text-strong", "text", "text-soft", "text-muted", "text-off", "value"):
            assert contrast(light[text], light[surface]) >= 4.5, (text, surface)
    assert contrast(light["primary-fg"], light["primary-bg"]) >= 4.5


def test_the_light_3d_colours_keep_their_contrast():
    light = dashboard.COLOURS["light"]
    assert set(light) <= set(dashboard.COLOURS)
    assert len(light["branch"]) == len(dashboard.COLOURS["branch"])
    for colour in [*light["branch"], light["axial"], light["coronal"], light["sagittal"]]:
        assert contrast(colour, light["bg"]) >= 4.5, colour  # badge numbers are text
        assert contrast(light["pillText"], colour) >= 4.5, colour  # the selected pill
    assert contrast(light["cut"], light["bg"]) >= 3


def test_the_page_switches_modes_but_the_ct_panels_stay_dark():
    html = dashboard.component_html(run())
    assert 'id="theme"' in html and "Switch to light mode" in html
    assert page_data(html)["themeKey"] == dashboard.THEME_KEY
    assert dashboard.css_vars(":root", "dark") in html
    assert dashboard.css_vars("html.light", "light") in html
    assert dashboard.css_vars(".ct", "dark") in html  # the slice panels keep dark controls
    style = (dashboard.STATIC / "dashboard.html").read_text(encoding="utf-8").split("</style>")[0]
    # Every colour is a variable, except the black of the image panels.
    assert set(re.findall(r"#[0-9A-Fa-f]{6}\b", style)) == {"#000000"}


def test_signed_numbers_use_a_true_minus():
    assert words.signed(-6.3, 2) == "−6.30"
    assert words.point_words([1, -2.345, 123.4]) == "1.00, −2.35, 123.40"


def test_the_fonts_and_their_licences_are_bundled():
    fonts = ROOT / "src" / "aorta_branch" / "static" / "fonts"
    for filename, _ in dashboard.FONTS.values():
        assert (fonts / filename).read_bytes()[:4] == b"\x00\x01\x00\x00"  # TrueType
    for family in ("Next", "Mono"):
        text = (fonts / f"OFL-AtkinsonHyperlegible{family}.txt").read_text(encoding="utf-8")
        assert "SIL Open Font License" in text


# --------------------------------------------------------------------------- slicer.js in Node


def rgba_pages(atlas: scene.Atlas) -> list[dict]:
    """Each page as the browser's getImageData gives it: grey in red, green and blue."""
    pages = []
    for png in atlas.pages:
        grey = np.asarray(Image.open(_bytes_io.BytesIO(png)))
        rgba = np.stack([grey, grey, grey, np.full_like(grey, 255)], axis=-1)
        pages.append(
            {"width": grey.shape[1], "rgba": base64.b64encode(rgba.tobytes()).decode("ascii")}
        )
    return pages


def node(atlases: dict[str, scene.Atlas], tmp_path: Path, **queries) -> dict:
    payload = {
        "atlases": {k: {"geom": a.geometry(), "pages": rgba_pages(a)} for k, a in atlases.items()},
        "slices": queries.get("slices", []),
        "crosses": queries.get("crosses", []),
        "contours": queries.get("contours", []),
    }
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert NODE is not None
    done = subprocess.run(
        [NODE, str(CHECK), str(SLICER), str(path)], capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


def array(b64: str, dtype) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype=dtype)


@needs_node
@pytest.mark.parametrize("tilt", TILTS)
def test_the_page_unpacks_every_atlas_exactly(tilt, tmp_path):
    atlases = run(tilt).atlases
    out = node(atlases, tmp_path)
    for kind, atlas in atlases.items():
        ni, nj, nk = atlas.size
        got = array(out["volumes"][kind], np.uint8).reshape(nk, nj, ni)
        np.testing.assert_array_equal(got, scene.read_atlas(atlas))


@needs_node
def test_atlas_pages_split_and_still_unpack_exactly(tmp_path):
    r = run()
    p = known()
    atlases = scene.build_atlases(p.image, p.mask, r.result, max_page_px=512)
    assert len(atlases["ct"].pages) > 1
    out = node(atlases, tmp_path)
    for kind, atlas in atlases.items():
        ni, nj, nk = atlas.size
        got = array(out["volumes"][kind], np.uint8).reshape(nk, nj, ni)
        np.testing.assert_array_equal(got, scene.read_atlas(atlas))


# --------------------------------------------------------------------------- PNG reading in Node

PNG_CHECK = Path(__file__).parent / "js" / "png_check.js"


def png_node(tmp_path: Path, atlases=None, pngs=()) -> dict:
    """What slicer.js's decodeAtlas makes of each atlas, and its readPng of each loose PNG."""
    payload = {
        "atlases": {k: a.to_json() for k, a in (atlases or {}).items()},
        "pngs": [base64.b64encode(p).decode("ascii") for p in pngs],
    }
    path = tmp_path / "png_input.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert NODE is not None
    done = subprocess.run(
        [NODE, str(PNG_CHECK), str(SLICER), str(path)], capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


def png_with_filters(grey: np.ndarray) -> bytes:
    """An 8-bit greyscale PNG whose rows use filters 0-4 in turn (Pillow picks its own), so
    every filter the reader must undo is exercised."""
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + crc

    h, w = grey.shape
    g = grey.astype(np.int32)
    rows = []
    for y in range(h):
        f = y % 5
        a = np.concatenate([[0], g[y, :-1]])
        b = g[y - 1] if y else np.zeros(w, np.int32)
        c = np.concatenate([[0], b[:-1]])
        if f == 0:
            predict = np.zeros(w, np.int32)
        elif f == 1:
            predict = a
        elif f == 2:
            predict = b
        elif f == 3:
            predict = (a + b) // 2
        else:
            p = a + b - c
            pa, pb, pc = np.abs(p - a), np.abs(p - b), np.abs(p - c)
            predict = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
        rows.append(bytes([f]) + ((g[y] - predict) % 256).astype(np.uint8).tobytes())
    data = zlib.compress(b"".join(rows))
    half = len(data) // 2  # two IDAT chunks, as long images have
    return (
        bytes([137, 80, 78, 71, 13, 10, 26, 10])  # the PNG signature
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", data[:half])
        + chunk(b"IDAT", data[half:])
        + chunk(b"IEND", b"")
    )


@needs_node
@pytest.mark.parametrize("tilt", TILTS)
def test_the_page_decodes_every_atlas_exactly_without_a_canvas(tilt, tmp_path):
    """The page's own decodeAtlas, on the atlases as sent: no canvas, so no browser can
    alter the values (Safari's canvas noise turned label 0 into branch 1 on iPhones)."""
    atlases = run(tilt).atlases
    out = png_node(tmp_path, atlases)
    for kind, atlas in atlases.items():
        ni, nj, nk = atlas.size
        got = array(out["atlases"][kind], np.uint8).reshape(nk, nj, ni)
        np.testing.assert_array_equal(got, scene.read_atlas(atlas))


@needs_node
def test_read_png_undoes_every_row_filter(tmp_path):
    rng = np.random.default_rng(7)
    grey = rng.integers(0, 256, size=(23, 37), dtype=np.uint8)
    grey[5:12, 4:20] = 3  # flat patches and edges, like label pages
    out = png_node(tmp_path, pngs=[png_with_filters(grey)])["pngs"][0]
    assert (out["width"], out["height"]) == (37, 23)
    np.testing.assert_array_equal(array(out["grey"], np.uint8).reshape(23, 37), grey)


@needs_node
def test_read_png_refuses_what_it_cannot_read(tmp_path):
    buffer = _bytes_io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    out = png_node(tmp_path, pngs=[buffer.getvalue(), b"not a png at all"])["pngs"]
    assert "greyscale" in out[0]["error"]
    assert out[1]["error"] == "not a PNG"


def plane_to_mm(key, P, F, half, u, v):
    """Python twin of slicer.js's planeToMm, for the expected answers."""
    if key == "axial":
        return np.stack([F[0] - half + 2 * half * u, F[1] - half + 2 * half * v, 0 * u + P[2]])
    if key == "coronal":
        return np.stack([F[0] - half + 2 * half * u, 0 * u + P[1], F[2] + half - 2 * half * v])
    return np.stack([0 * u + P[0], F[1] - half + 2 * half * u, F[2] + half - 2 * half * v])


def expected_labels(atlas: scene.Atlas, key, P, F, n):
    """Nearest-neighbour labels at each pixel centre, and where a voxel boundary is too close
    to call (rounding order may differ there)."""
    volume = scene.read_atlas(atlas)  # [k, j, i]
    y, x = np.mgrid[0:n, 0:n]
    mm = plane_to_mm(key, P, F, 40.0, (x + 0.5) / n, (y + 0.5) / n).reshape(3, -1)
    m = np.asarray(atlas.mm_to_index)
    f = m[:, :3] @ mm + m[:, 3:]
    idx = np.floor(f + 0.5).astype(int)
    size = np.asarray(atlas.size)[:, None]
    inside = ((idx >= 0) & (idx < size)).all(axis=0)
    labels = np.zeros(n * n, dtype=np.uint8)
    i, j, k = idx[:, inside]
    labels[inside] = volume[k, j, i]
    close = (np.abs(f % 1 - 0.5) < 1e-6).any(axis=0)
    return labels, close


@needs_node
@pytest.mark.parametrize("tilt", TILTS)
def test_slices_show_each_label_where_the_atlas_has_it(tilt, tmp_path):
    r = run(tilt)
    n = 120
    queries = []
    for b in r.scene["branches"]:
        for key in ("axial", "coronal", "sagittal"):
            queries.append({"key": key, "P": b["seed"], "F": b["ostium"], "n": n})
    out = node(r.atlases, tmp_path, slices=queries)
    for q, got in zip(queries, out["slices"], strict=True):
        labels = array(got["labels"], np.uint8)
        want, close = expected_labels(r.atlases["labels"], q["key"], q["P"], q["F"], n)
        assert (labels == want)[~close].all()
        assert (labels > 0).any()


@needs_node
@pytest.mark.parametrize("tilt", TILTS)
def test_a_slice_through_a_known_branch_shows_it_at_its_mm_position(tilt, tmp_path):
    """Cut the plane most across each drawn branch, 5 mm out from its drawn ostium: the pixel
    at that mm point carries that branch's label."""
    r = run(tilt)
    branches = r.scene["branches"]
    n = 160
    queries, ids = [], []
    for k in known(tilt).branches:
        point = (k.ostium_mm + 5.0 * k.direction).tolist()
        found = min(branches, key=lambda b: np.linalg.norm(np.asarray(b["ostium"]) - k.ostium_mm))
        key = ("sagittal", "coronal", "axial")[int(np.argmax(np.abs(k.direction)))]
        queries.append({"key": key, "P": point, "F": point, "n": n, "target": point})
        ids.append(found["id"])
    out = node(r.atlases, tmp_path, slices=queries)
    for q, got, branch_id in zip(queries, out["slices"], ids, strict=True):
        labels = array(got["labels"], np.uint8).reshape(n, n)
        u, v = got["target"]
        assert (u, v) == pytest.approx((0.5, 0.5))  # the point is at the field's centre
        x, y = int(u * n), int(v * n)
        assert labels[y, x] in (2 * branch_id - 1, 2 * branch_id), q["key"]


@needs_node
def test_slice_pixels_are_where_the_plane_says(tmp_path):
    r = run(10.0)
    P = F = r.scene["branches"][0]["ostium"]
    n = 100
    queries = [{"key": k, "P": P, "F": F, "n": n} for k in ("axial", "coronal", "sagittal")]
    out = node(r.atlases, tmp_path, slices=queries)
    half = 40.0
    corners = {
        "axial": [F[0] - half, F[1] - half, P[2]],
        "coronal": [F[0] - half, P[1], F[2] + half],
        "sagittal": [P[0], F[1] - half, F[2] + half],
    }
    pixel = 2 * half / n
    for q, got in zip(queries, out["slices"], strict=True):
        step = {"axial": [1, 1, 0], "coronal": [1, 0, -1], "sagittal": [0, 1, -1]}[q["key"]]
        expected = np.asarray(corners[q["key"]]) + 0.5 * pixel * np.asarray(step)
        assert got["corner"] == pytest.approx(expected.tolist())


@needs_node
def test_the_scan_is_sampled_smoothly_and_matches_the_atlas_at_voxel_centres(tmp_path):
    r = run()
    atlas = r.atlases["ct"]
    volume = scene.read_atlas(atlas)
    m = np.asarray(atlas.index_to_mm)
    i, j, k = (s // 2 for s in atlas.size)
    centre = (m[:, :3] @ np.array([i, j, k]) + m[:, 3]).tolist()
    # An odd pixel count puts the middle pixel's centre on the field's centre.
    n = 81
    out = node(r.atlases, tmp_path, slices=[{"key": "axial", "P": centre, "F": centre, "n": n}])
    ct = array(out["slices"][0]["ct"], np.float32).reshape(n, n)
    assert ct[n // 2, n // 2] == pytest.approx(float(volume[k, j, i]), abs=1e-3)


@needs_node
def test_the_cross_section_is_perpendicular_to_the_branch(tmp_path):
    r = run()
    queries = [{"centre": b["seed"], "direction": b["direction"]} for b in r.scene["branches"]]
    out = node(r.atlases, tmp_path, crosses=queries)
    for q, got in zip(queries, out["crosses"], strict=True):
        c, right, up = (np.asarray(got[k]) for k in ("centre", "right", "up"))
        d = np.asarray(q["direction"]) / np.linalg.norm(q["direction"])
        assert c == pytest.approx(q["centre"])
        for edge in (right, up):
            assert np.linalg.norm(edge - c) == pytest.approx(15.0)
            assert abs((edge - c) @ d) < 1e-9
        assert (right - c)[0] >= 0  # patient left to the right of the image
        assert (up - c)[2] >= 0  # superior at the top


@needs_node
def test_outlines_trace_a_disc_at_its_edge(tmp_path):
    n, radius = 64, 20.0
    y, x = np.mgrid[0:n, 0:n] + 0.5
    field = (np.hypot(x - n / 2, y - n / 2) < radius).astype(float)
    out = node(
        run().atlases,
        tmp_path,
        contours=[{"field": field.ravel().tolist(), "n": n, "level": 0.5}],
    )
    points = np.asarray(out["contours"][0]).reshape(-1, 2)
    distance = np.hypot(points[:, 0] - n / 2, points[:, 1] - n / 2)
    assert len(points) > 100
    assert np.abs(distance - radius).max() < 1.0


@needs_node
@pytest.mark.parametrize("tilt", TILTS)
def test_slider_ranges_cover_the_scan_and_steps_are_one_voxel(tilt, tmp_path):
    r = run(tilt)
    out = node(r.atlases, tmp_path)
    atlas = r.atlases["ct"]
    m = np.asarray(atlas.index_to_mm)
    ni, nj, nk = atlas.size
    corners = np.array([[i, j, k] for i in (0, ni - 1) for j in (0, nj - 1) for k in (0, nk - 1)])
    mm = corners @ m[:, :3].T + m[:, 3]
    for ax in range(3):
        assert out["ranges"]["ct"][ax] == pytest.approx([mm[:, ax].min(), mm[:, ax].max()])
    spacing = known(tilt).image.GetSpacing()
    assert out["steps"]["ct"][2] == pytest.approx(spacing[2] * np.cos(np.radians(tilt)), rel=0.02)


def test_the_tab_icon_is_the_line_mark_on_the_chrome_colour():
    icon = dashboard.favicon(64)
    assert icon.size == (64, 64)
    pixels = np.asarray(icon.convert("RGB")).reshape(-1, 3)
    assert (pixels == [0x0C, 0x10, 0x15]).all(axis=1).mean() > 0.5  # mostly background
    assert (pixels.min(axis=1) > 0xC0).any()  # and the light mark
