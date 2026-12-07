"""Scene data for the dashboard: what the 3D view and the slice panels draw for one scan.

Two kinds of output, both plain data (no HTML; the page is built elsewhere):

- :func:`build_scene`: the aorta and every kept branch as triangle meshes in physical mm, with
  surface normals for shading; each branch's ostium, seed, direction, arrow tip, diameter and
  origin wall; and both cut ends of the mask as rings. Branch numbers come straight from the
  challenge JSON (:func:`aorta_branch.pipeline.to_json`), so the page shows exactly the numbers
  the download holds.
- :func:`build_atlases`: the scan, the mask and the branch labels as lossless 8-bit PNG
  "atlases" (one tile per axial slice, tiles laid out in a grid on one or more pages), each with
  its full voxel-to-mm transform. The page decodes them once and cuts slices in the browser.

Everything is in SimpleITK's physical frame (LPS: +x left, +y posterior, +z superior, in mm).
Nothing here changes detection or measurement; it only reads a finished
:class:`aorta_branch.pipeline.CaseResult`.
"""

from __future__ import annotations

import base64
import io as _bytes_io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import SimpleITK as sitk
from PIL import Image
from scipy import ndimage

from aorta_branch import io
from aorta_branch.detect import DetectInput
from aorta_branch.finish import Branch
from aorta_branch.pipeline import CaseResult, to_json
from aorta_branch.viewer import surface

#: Most vertices a whole scene may hold (aorta and every branch). Measured branch stretches are
#: always drawn at full detail; when a scene is over, the aorta is coarsened first, then the parts
#: of branches beyond their measured stretch.
VERTEX_BUDGET = 150_000
#: Coarsest marching-cubes step tried before giving up on the budget.
MAX_STEP = 4
#: Length of the direction arrows (mm).
ARROW_MM = 18.0
#: Points on each cut-end ring.
RING_POINTS = 64
#: The slice panels' crop: the mask's bounding box plus this much on each in-plane side (mm).
CROP_MARGIN_MM = 45.0
#: The CTA window (W 700, L 200) the 8-bit scan atlas is stored in: HU from ``HU_LOW`` (0) to
#: ``HU_HIGH`` (255).
HU_LOW = -150.0
HU_HIGH = 550.0
#: Largest atlas page side (pixels); some browsers refuse bigger images.
MAX_PAGE_PX = 4096
#: Number of branch colours the page cycles through (``colour`` is an index into them).
N_COLOURS = 5
#: Origin walls, in order of angle from anterior towards the patient's left (45 degrees each).
WALLS = (
    "anterior",
    "left anterolateral",
    "left lateral",
    "left posterolateral",
    "posterior",
    "right posterolateral",
    "right lateral",
    "right anterolateral",
)


# --------------------------------------------------------------------------- the 3D scene


@dataclass(frozen=True)
class OriginWall:
    """The side of the aorta a branch leaves from, seen on the axial slice through its ostium."""

    name: str  # one of WALLS
    angle_deg: float  # 0 anterior, 90 the patient's left, 180 posterior, 270 right
    centre_mm: np.ndarray  # the aorta's centre on that slice (x, y, z)


def build_scene(result: CaseResult, budget: int = VERTEX_BUDGET) -> dict[str, Any]:
    """Everything the 3D view and the findings list draw for one finished case.

    Branches are listed head to foot (``id`` 1 is ``branch_001``), with the challenge JSON's
    rounded numbers. Meshes are packed as by :func:`aorta_branch.viewer.surface`, plus ``"n"``
    (normals). ``steps`` records the marching-cubes step used for the aorta and for the parts
    beyond the measured stretches (1 is full detail).
    """
    data = result.data
    daughters = to_json(result)["daughters"]
    meshes = _meshes(data, result.branches, budget)
    branches = []
    for n, (b, d) in enumerate(zip(result.branches, daughters, strict=True), start=1):
        ostium = np.asarray(d["ostium_xyz_mm"])
        direction = np.asarray(d["direction_xyz"])
        wall = origin_wall(data, b.ostium_mm)
        branches.append(
            {
                "id": n,
                "name": d["instance_id"],
                "colour": (n - 1) % N_COLOURS,
                "ostium": d["ostium_xyz_mm"],
                "seed": d["seed_xyz_mm"],
                "direction": d["direction_xyz"],
                "tip": _list(ostium + ARROW_MM * direction, 2),
                "radius_mm": d["radius_mm"],
                "diameter_mm": round(2 * d["radius_mm"], 2),
                "origin_wall": wall.name,
                "wall_angle_deg": round(wall.angle_deg, 1),
                "reach_mm": round(float(b.reach_mm), 1),
                "split_mm": None if b.split_mm is None else round(float(b.split_mm), 1),
                "measured": meshes["measured"][n - 1],
                "rest": meshes["rest"][n - 1],
            }
        )
    shapes = [meshes["aorta"], *meshes["measured"], *(m for m in meshes["rest"] if m)]
    return {
        "case_id": result.case_id,
        "frame": "LPS",
        "units": "mm",
        "aorta": meshes["aorta"],
        "branches": branches,
        "cut_ends": cut_end_rings(data),
        "box": _box(shapes),
        "vertices": sum(vertex_count(m) for m in shapes),
        "steps": meshes["steps"],
    }


def vertex_count(mesh: dict | None) -> int:
    """Number of vertices in a packed mesh (12 bytes each)."""
    return 0 if not mesh else len(base64.b64decode(mesh["v"])) // 12


def _meshes(data: DetectInput, branches: Sequence[Branch], budget: int) -> dict[str, Any]:
    """Meshes at the finest detail that fits ``budget``: aorta coarsened first, then the rest."""
    measured = [surface(data, b.measured, step=1, normals=True) for b in branches]
    fixed = sum(vertex_count(m) for m in measured)

    def rests(step: int) -> list[dict | None]:
        return [
            surface(data, b.rest, step=step, normals=True) if len(b.rest) else None
            for b in branches
        ]

    aorta_voxels = np.argwhere(data.aorta)
    rest, rest_step = rests(1), 1
    rest_count = sum(vertex_count(m) for m in rest)
    aorta, aorta_step = {}, 1
    for aorta_step in range(1, MAX_STEP + 1):
        aorta = surface(data, aorta_voxels, step=aorta_step, normals=True)
        if vertex_count(aorta) + fixed + rest_count <= budget:
            break
    while vertex_count(aorta) + fixed + rest_count > budget and rest_step < MAX_STEP:
        rest_step += 1
        rest = rests(rest_step)
        rest_count = sum(vertex_count(m) for m in rest)
    return {
        "aorta": aorta,
        "measured": measured,
        "rest": rest,
        "steps": {"aorta": aorta_step, "measured": 1, "rest": rest_step},
    }


def origin_wall(data: DetectInput, ostium_mm: np.ndarray) -> OriginWall:
    """Which of the eight walls (:data:`WALLS`) a branch leaves from.

    The aorta's centre is taken on the axial plane through the ostium (mask voxels within half
    a voxel of it), using only the piece of the aorta nearest the ostium, so a slice that cuts
    the aortic arch twice still gives the right centre. The wall is the sector of the angle from
    that centre to the ostium, measured from anterior (-y) towards the patient's left (+x).
    """
    ostium = np.asarray(ostium_mm, dtype=float)
    voxels = np.argwhere(data.aorta)
    points = data.to_mm(voxels)
    half = data.spacing_mm / 2
    near = np.abs(points[:, 2] - ostium[2]) <= half
    while not near.any() and half < 5.0:  # far outside the mask's z range; widen the band
        half *= 2
        near = np.abs(points[:, 2] - ostium[2]) <= half
    if not near.any():
        near = np.ones(len(points), dtype=bool)
    slab, slab_points = voxels[near], points[near]
    low = slab.min(axis=0)
    box = np.zeros(slab.max(axis=0) - low + 1, dtype=bool)
    box[tuple((slab - low).T)] = True
    labels, _ = cast(tuple[np.ndarray, int], ndimage.label(box, structure=np.ones((3, 3, 3))))
    piece_labels = labels[tuple((slab - low).T)]
    nearest = int(np.argmin(np.linalg.norm(slab_points - ostium, axis=1)))
    centre = slab_points[piece_labels == piece_labels[nearest]].mean(axis=0)
    offset = ostium - centre
    angle = float(np.degrees(np.arctan2(offset[0], -offset[1]))) % 360.0
    return OriginWall(WALLS[int(np.round(angle / 45.0)) % 8], angle, centre)


def cut_end_rings(data: DetectInput, n_points: int = RING_POINTS) -> list[dict[str, Any]]:
    """Each cut end of the mask as a closed ring of points in mm, superior end first.

    The ring is the outline of the end face, seen along the end's direction: for each of
    ``n_points`` angles around the face's centre, the furthest face voxel. An end with no face
    voxels (never seen in practice) gets a circle of the end's radius.
    """
    ends = data.ends.ends
    face = np.argwhere(data.ends.face)
    face_mm = data.to_mm(face) if len(face) else np.zeros((0, 3))
    centres = np.array([e.centre_mm for e in ends])
    owner = (
        np.argmin(np.linalg.norm(face_mm[:, None, :] - centres[None], axis=2), axis=1)
        if len(face_mm)
        else np.zeros(0, dtype=int)
    )
    out = []
    for k, end in enumerate(ends):
        centre, axis = np.asarray(end.centre_mm, float), _unit(np.asarray(end.direction, float))
        u = _unit(np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]))
        w = np.cross(axis, u)
        mine = face_mm[owner == k] - centre
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        if len(mine):
            a = np.arctan2(mine @ w, mine @ u) % (2 * np.pi)
            r = np.hypot(mine @ u, mine @ w)
            bins = np.minimum((a / (2 * np.pi) * n_points).astype(int), n_points - 1)
            radius = np.full(n_points, np.nan)
            np.fmax.at(radius, bins, r)
            radius = _fill_circular(radius)
        else:
            radius = np.full(n_points, float(end.radius_mm))
        ring = centre + radius[:, None] * (
            np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * w
        )
        out.append(
            {
                "centre": _list(centre, 2),
                "direction": _list(axis, 4),
                "ring": [_list(p, 2) for p in ring],
            }
        )
    return out


def _fill_circular(values: np.ndarray) -> np.ndarray:
    """Fill NaN gaps in a ring of values by interpolating between their neighbours."""
    known = ~np.isnan(values)
    if known.all():
        return values
    n = len(values)
    idx = np.arange(n)
    k = idx[known]
    return np.interp(idx, np.concatenate([k - n, k, k + n]), np.tile(values[known], 3))


def _box(meshes: Sequence[dict]) -> list[list[float]]:
    los = [m["lo"] for m in meshes if m and m["lo"]]
    his = [m["hi"] for m in meshes if m and m["hi"]]
    if not los:
        return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    return [np.min(los, axis=0).tolist(), np.max(his, axis=0).tolist()]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _list(v: np.ndarray, decimals: int) -> list[float]:
    return [round(float(x), decimals) for x in v]


# --------------------------------------------------------------------------- slice atlases


@dataclass(frozen=True)
class Atlas:
    """A cropped 8-bit volume stored as PNG pages, one tile per axial slice.

    Slice ``k`` sits on page ``k // per_page``, at tile ``t = k % per_page``, whose top-left
    pixel is ``((t % cols) * size[0], (t // cols) * size[1])``. ``index_to_mm`` is the 3 x 4
    transform from the cropped volume's ``(i, j, k)`` (x, y, z) indices to mm, and
    ``mm_to_index`` its inverse.
    """

    kind: str  # "ct", "mask" or "labels"
    size: tuple[int, int, int]  # (ni, nj, nk): voxels along x, y, z of the cropped volume
    index_to_mm: list[list[float]]
    mm_to_index: list[list[float]]
    cols: int
    per_page: int
    pages: list[bytes]  # lossless 8-bit grayscale PNG
    interpolation: str  # "linear" (scan) or "nearest" (mask, labels)
    values: dict[str, Any]  # what the 8-bit values mean

    @property
    def n_bytes(self) -> int:
        return sum(len(p) for p in self.pages)

    def geometry(self) -> dict[str, Any]:
        """Everything but the pages, as JSON-ready data."""
        return {
            "kind": self.kind,
            "size": list(self.size),
            "index_to_mm": self.index_to_mm,
            "mm_to_index": self.mm_to_index,
            "cols": self.cols,
            "per_page": self.per_page,
            "n_pages": len(self.pages),
            "interpolation": self.interpolation,
            "values": self.values,
        }

    def to_json(self) -> dict[str, Any]:
        """Geometry plus the pages as base64 text."""
        return {
            **self.geometry(),
            "pages": [base64.b64encode(p).decode("ascii") for p in self.pages],
        }


def build_atlases(
    ct: sitk.Image, mask: sitk.Image, result: CaseResult, max_page_px: int = MAX_PAGE_PX
) -> dict[str, Atlas]:
    """The scan, the supplied mask and the branch labels as atlases.

    ``ct`` and ``mask`` are the inputs as loaded (original grid); the scan is stored in the CTA
    window (:data:`HU_LOW` to :data:`HU_HIGH`) and the mask as 0 / 255. Labels are on the
    pipeline's own grid: 0 background, ``2 * id - 1`` a branch's measured stretch and
    ``2 * id`` the rest of it (``id`` 1 is ``branch_001``). Each is cropped to the mask's
    bounding box plus :data:`CROP_MARGIN_MM` in-plane, keeping every slice.
    """
    if not _same_grid(ct, mask):
        raise ValueError("The scan and the mask are not on the same grid.")
    mask_zyx = sitk.GetArrayViewFromImage(mask) > 0
    if not mask_zyx.any():
        raise ValueError("The mask is empty.")
    lo, hi = _crop_box(mask_zyx, ct.GetSpacing())
    ct_zyx = sitk.GetArrayViewFromImage(ct)[_slices(lo, hi)].astype(np.float32)
    ct_u8 = np.round(np.clip((ct_zyx - HU_LOW) / (HU_HIGH - HU_LOW), 0, 1) * 255).astype(np.uint8)
    mask_u8 = mask_zyx[_slices(lo, hi)].astype(np.uint8) * 255

    data = result.data
    if len(result.branches) > 127:
        raise ValueError("More than 127 branches do not fit in 8-bit labels.")
    labels = np.zeros(data.aorta.shape, dtype=np.uint8)
    for n, b in enumerate(result.branches, start=1):
        if len(b.rest):
            labels[tuple(np.asarray(b.rest).T)] = 2 * n
    for n, b in enumerate(result.branches, start=1):
        labels[tuple(np.asarray(b.measured).T)] = 2 * n - 1
    llo, lhi = _crop_box(data.aorta, data.reference.GetSpacing())
    labels_u8 = labels[_slices(llo, lhi)]

    window = {"0": HU_LOW, "255": HU_HIGH, "unit": "HU", "window": "W 700  L 200"}
    return {
        "ct": _atlas("ct", ct_u8, ct, lo, "linear", window, max_page_px),
        "mask": _atlas("mask", mask_u8, mask, lo, "nearest", {"255": "aorta"}, max_page_px),
        "labels": _atlas(
            "labels",
            labels_u8,
            data.reference,
            llo,
            "nearest",
            {"2*id-1": "measured stretch", "2*id": "rest of the branch"},
            max_page_px,
        ),
    }


def read_atlas(atlas: Atlas) -> np.ndarray:
    """Decode an atlas back into its cropped volume, ``[z, y, x]`` uint8."""
    ni, nj, nk = atlas.size
    out = np.zeros((nk, nj, ni), dtype=np.uint8)
    for p, png in enumerate(atlas.pages):
        page = np.asarray(Image.open(_bytes_io.BytesIO(png)))
        for t in range(atlas.per_page):
            k = p * atlas.per_page + t
            if k >= nk:
                break
            x0, y0 = (t % atlas.cols) * ni, (t // atlas.cols) * nj
            out[k] = page[y0 : y0 + nj, x0 : x0 + ni]
    return out


def _atlas(
    kind: str,
    volume_zyx: np.ndarray,
    grid: sitk.Image,
    lo_zyx: np.ndarray,
    interpolation: str,
    values: dict[str, Any],
    max_page_px: int,
) -> Atlas:
    nk, nj, ni = volume_zyx.shape
    if ni > max_page_px or nj > max_page_px:
        raise ValueError(f"A {ni} x {nj} slice does not fit on a {max_page_px} px page.")
    cols = min(max_page_px // ni, nk)
    per_page = cols * (max_page_px // nj)
    pages = []
    for first in range(0, nk, per_page):
        tiles = volume_zyx[first : first + per_page]
        rows = -(-len(tiles) // cols)
        page = np.zeros((rows * nj, cols * ni), dtype=np.uint8)
        for t, tile in enumerate(tiles):
            y0, x0 = (t // cols) * nj, (t % cols) * ni
            page[y0 : y0 + nj, x0 : x0 + ni] = tile
        buffer = _bytes_io.BytesIO()
        Image.fromarray(page, mode="L").save(buffer, format="PNG", compress_level=6)
        pages.append(buffer.getvalue())
    m, origin = _index_to_mm(grid)
    start_xyz = np.asarray(lo_zyx, dtype=float)[::-1]
    origin = origin + m @ start_xyz
    forward = np.hstack([m, origin[:, None]])
    inverse_m = np.linalg.inv(m)
    inverse = np.hstack([inverse_m, (-inverse_m @ origin)[:, None]])
    return Atlas(
        kind=kind,
        size=(int(ni), int(nj), int(nk)),
        index_to_mm=forward.tolist(),
        mm_to_index=inverse.tolist(),
        cols=int(cols),
        per_page=int(per_page),
        pages=pages,
        interpolation=interpolation,
        values=values,
    )


def _index_to_mm(image: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """``(M, origin)`` with ``mm = origin + M @ (i, j, k)``, as :mod:`aorta_branch.io` uses."""
    origin = io.index_to_physical(image, np.zeros(3))
    m = np.stack([io.index_to_physical(image, e) - origin for e in np.eye(3)], axis=1)
    return m, origin


def _crop_box(
    inside_zyx: np.ndarray, spacing_xyz: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """``[z, y, x]`` low and high (exclusive) corners: every slice, the mask's x and y range
    plus :data:`CROP_MARGIN_MM`, clamped to the volume."""
    found = np.argwhere(inside_zyx)
    shape = np.asarray(inside_zyx.shape)
    margin = np.array([0] + [int(np.ceil(CROP_MARGIN_MM / s)) for s in spacing_xyz[1::-1]])
    lo = np.maximum(found.min(axis=0) - margin, 0)
    hi = np.minimum(found.max(axis=0) + 1 + margin, shape)
    lo[0], hi[0] = 0, shape[0]
    return lo, hi


def _slices(lo: np.ndarray, hi: np.ndarray) -> tuple[slice, ...]:
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))


def _same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing())
        and np.allclose(a.GetOrigin(), b.GetOrigin())
        and np.allclose(a.GetDirection(), b.GetDirection())
    )


# --------------------------------------------------------------------------- files


def write_scene(folder: Path | str, scene: dict[str, Any], atlases: dict[str, Atlas]) -> Path:
    """Write ``scene.json``, ``atlases.json`` (geometry) and each atlas page as a PNG.

    For looking at a scene locally; the dashboard passes the same data to the page in memory.
    The folder belongs in the disposable cache, never in git.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    geometry = {}
    for name, atlas in atlases.items():
        geometry[name] = atlas.geometry()
        for p, png in enumerate(atlas.pages):
            (folder / f"atlas_{name}_{p}.png").write_bytes(png)
    (folder / "atlases.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    return folder
