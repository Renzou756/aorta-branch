"""Synthetic CT volumes and masks with known geometry.

Used by the test suite (``tests/phantoms.py`` re-exports this module, so tests import it as
``phantoms``) and by the dashboard's synthetic example (:mod:`aorta_branch.example`). It never
touches patient data.

Every shape is specified in **physical millimetres**, never voxels. Each voxel's
physical position is computed from the image's own origin, spacing and direction
(exactly as SimpleITK does), so the same shape can be drawn on any grid:
anisotropic, non-cubic or tilted.

Images are ``float32`` in Hounsfield units; masks are ``uint8`` (0/1) on the same
grid. Drawing functions return a new image and leave their input unchanged.

Typical use::

    image = make_grid((80, 80, 60), (0.7, 0.7, 1.5), fill_hu=-100.0)
    image = add_cylinder(image, (28, 28, 5), (28, 28, 80), radius_mm=10, value_hu=350)
    mask = cylinder_mask(image, (28, 28, 5), (28, 28, 80), radius_mm=10)
    image = add_noise(image, sd_hu=20, seed=0)
    path = write_image(image, tmp_path / "orig1.nii.gz")
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

Vec3 = Sequence[float] | np.ndarray

#: Value outside the scanned area in the real data (see Phase 1).
FILL_VALUE_HU = -2048.0


# --------------------------------------------------------------------------- grids


def rotation_about_axis(axis: str, angle_deg: float) -> tuple[float, ...]:
    """Row-major 3x3 rotation about ``"x"``, ``"y"`` or ``"z"``, as a SimpleITK direction."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    matrices = {
        "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
        "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
    }
    return tuple(np.asarray(matrices[axis], dtype=float).ravel())


def make_grid(
    size: Sequence[int],
    spacing: Vec3 = (1.0, 1.0, 1.0),
    origin: Vec3 = (0.0, 0.0, 0.0),
    direction: Sequence[float] | None = None,
    fill_hu: float = -1000.0,
) -> sitk.Image:
    """An empty ``float32`` image filled with ``fill_hu``.

    Args:
        size: Number of voxels ``(x, y, z)``.
        spacing: Voxel size in mm ``(x, y, z)``; may differ per axis.
        origin: Physical position (mm) of voxel ``(0, 0, 0)``.
        direction: Row-major 3x3 rotation (9 numbers), e.g. from
            :func:`rotation_about_axis`. Identity if omitted.
        fill_hu: Value of every voxel.
    """
    array = np.full(tuple(size)[::-1], fill_hu, dtype=np.float32)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(tuple(float(s) for s in spacing))
    image.SetOrigin(tuple(float(o) for o in origin))
    if direction is not None:
        image.SetDirection(tuple(float(d) for d in direction))
    return image


def physical_coordinates(image: sitk.Image) -> np.ndarray:
    """Physical position (mm) of every voxel centre, shape ``(nz, ny, nx, 3)`` in ``x, y, z``.

    ``point = origin + direction @ (spacing * index)``, the same mapping as
    ``image.TransformIndexToPhysicalPoint``.
    """
    nx, ny, nz = image.GetSize()
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    step = direction * np.asarray(image.GetSpacing(), dtype=float)  # column i: mm per index i
    origin = np.asarray(image.GetOrigin(), dtype=float)
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    index = np.stack([i, j, k], axis=-1).astype(float)  # (nz, ny, nx, 3) as (x, y, z)
    return index @ step.T + origin


# --------------------------------------------------------------------------- regions in mm


def _sphere_region(image: sitk.Image, centre_mm: Vec3, radius_mm: float) -> np.ndarray:
    """Boolean ``[z, y, x]`` array: voxel centres within ``radius_mm`` of ``centre_mm``."""
    offset = physical_coordinates(image) - np.asarray(centre_mm, dtype=float)
    return np.einsum("...i,...i->...", offset, offset) <= radius_mm**2


def _cylinder_region(
    image: sitk.Image, start_mm: Vec3, end_mm: Vec3, radius_mm: float
) -> np.ndarray:
    """Boolean ``[z, y, x]`` array: a straight tube with flat ends between two points."""
    start = np.asarray(start_mm, dtype=float)
    axis = np.asarray(end_mm, dtype=float) - start
    length = float(np.linalg.norm(axis))
    if length == 0:
        raise ValueError("Cylinder start and end must differ")
    unit = axis / length
    offset = physical_coordinates(image) - start
    along = offset @ unit
    radial = offset - along[..., None] * unit
    within_ends = (along >= 0) & (along <= length)
    return within_ends & (np.einsum("...i,...i->...", radial, radial) <= radius_mm**2)


def _paint(image: sitk.Image, region: np.ndarray, value: float) -> sitk.Image:
    array = sitk.GetArrayFromImage(image)
    array[region] = value
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out


def _as_mask(image: sitk.Image, region: np.ndarray) -> sitk.Image:
    mask = sitk.GetImageFromArray(region.astype(np.uint8))
    mask.CopyInformation(image)
    return mask


# --------------------------------------------------------------------------- drawing


def add_sphere(image: sitk.Image, centre_mm: Vec3, radius_mm: float, value_hu: float) -> sitk.Image:
    """Set every voxel whose centre lies inside the sphere to ``value_hu``."""
    return _paint(image, _sphere_region(image, centre_mm, radius_mm), value_hu)


def add_cylinder(
    image: sitk.Image, start_mm: Vec3, end_mm: Vec3, radius_mm: float, value_hu: float
) -> sitk.Image:
    """Set every voxel inside a straight tube from ``start_mm`` to ``end_mm`` to ``value_hu``.

    The ends are flat (perpendicular to the axis), like the crop planes of a real
    aorta mask. Several cylinders make an aorta with branches.
    """
    return _paint(image, _cylinder_region(image, start_mm, end_mm, radius_mm), value_hu)


def add_region(
    image: sitk.Image, index_box: tuple[Sequence[int], Sequence[int]], value: float
) -> sitk.Image:
    """Write a raw ``value`` into a box of voxels, given by index (not mm).

    ``index_box = ((x0, y0, z0), (x1, y1, z1))``, start inclusive and end exclusive,
    like Python slices. Used for the -2048 fill border outside the scanned area.
    """
    (x0, y0, z0), (x1, y1, z1) = index_box
    array = sitk.GetArrayFromImage(image)
    array[z0:z1, y0:y1, x0:x1] = value
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out


def add_noise(image: sitk.Image, sd_hu: float, seed: int) -> sitk.Image:
    """Add Gaussian noise with standard deviation ``sd_hu``; the same seed gives the same noise."""
    rng = np.random.default_rng(seed)
    array = sitk.GetArrayFromImage(image)
    noisy = (array + rng.normal(0.0, sd_hu, size=array.shape)).astype(array.dtype)
    out = sitk.GetImageFromArray(noisy)
    out.CopyInformation(image)
    return out


# --------------------------------------------------------------------------- masks


def sphere_mask(image: sitk.Image, centre_mm: Vec3, radius_mm: float) -> sitk.Image:
    """``uint8`` mask on ``image``'s grid: 1 inside the sphere, 0 elsewhere."""
    return _as_mask(image, _sphere_region(image, centre_mm, radius_mm))


def cylinder_mask(image: sitk.Image, start_mm: Vec3, end_mm: Vec3, radius_mm: float) -> sitk.Image:
    """``uint8`` mask on ``image``'s grid: 1 inside the tube, 0 elsewhere."""
    return _as_mask(image, _cylinder_region(image, start_mm, end_mm, radius_mm))


# --------------------------------------------------------------------------- files


def write_image(image: sitk.Image, path: Path | str) -> Path:
    """Write ``image`` to ``path`` (``.nii`` or ``.nii.gz``, e.g. under pytest's ``tmp_path``)."""
    path = Path(path)
    if not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"Expected a .nii or .nii.gz path, got {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
    return path


# --------------------------------------------------------------------------- branching aortas

TISSUE_HU = 50.0
BLOOD_HU = 350.0
VEIN_HU = 260.0  # dimmer than arterial blood, still above the half-way cutoff
BONE_HU = 700.0
SPONGY_HU = 300.0  # the inside of a bone: as good as blood, to a brightness cutoff
AORTA_RADIUS_MM = 9.0
FIELD_MM = (80.0, 80.0, 90.0)  # x and y centred on 0, z from 0


@dataclass(frozen=True)
class KnownBranch:
    """A branch whose right answer is known, because we drew it."""

    ostium_mm: np.ndarray  # where its axis crosses the aorta wall
    direction: np.ndarray  # unit vector, outward
    radius_mm: float


@dataclass(frozen=True)
class AortaPhantom:
    name: str
    image: sitk.Image  # HU, float32
    mask: sitk.Image  # the aorta only, uint8
    branches: list[KnownBranch]  # empty if a method should find nothing


@dataclass
class _Scene:
    """Shapes to draw, in mm. Tubes are (points, radius); later groups cover earlier ones."""

    aorta: Sequence[Vec3] = ((0, 0, -60), (0, 0, 150))
    branches: list[KnownBranch] = field(default_factory=list)
    blood: list[tuple[Sequence[Vec3], float]] = field(default_factory=list)
    vein: list[tuple[Sequence[Vec3], float]] = field(default_factory=list)
    bone: list[tuple[Sequence[Vec3], float]] = field(default_factory=list)
    spongy: list[tuple[Sequence[Vec3], float]] = field(default_factory=list)
    mask_z: tuple[float, float] = (-np.inf, np.inf)

    def branch(self, z: float, angle_deg: float, radius: float, length: float = 60.0) -> np.ndarray:
        """A straight branch, square to a straight aorta; returns its direction."""
        a = np.radians(angle_deg)
        direction = np.array([np.cos(a), np.sin(a), 0.0])
        ostium = np.array([0.0, 0.0, z]) + AORTA_RADIUS_MM * direction
        self.branches.append(KnownBranch(ostium, direction, radius))
        self.blood.append((((0, 0, z), ostium + length * direction), radius))
        return direction


def _tube_distance(points: np.ndarray, line: Sequence[Vec3], radius: float) -> np.ndarray:
    """Signed distance (mm) to a round-ended tube along a line of points; negative inside."""
    best = np.full(points.shape[:-1], np.inf, dtype=np.float32)
    nodes = np.asarray(line, dtype=float)
    for a, b in zip(nodes[:-1], nodes[1:], strict=True):
        ab = b - a
        t = np.clip((points - a) @ ab / (ab @ ab), 0, 1)
        best = np.minimum(best, np.linalg.norm(points - a - t[..., None] * ab, axis=-1))
    return best - radius


def _straight(s: _Scene) -> None:
    for z, angle, radius in ((20, 0, 3.0), (35, 180, 2.5), (50, -90, 2.0), (65, 60, 1.5)):
        s.branch(z, angle, radius)


def _smallest(s: _Scene) -> None:
    s.branch(45, 0, 1.0)  # 2 mm across: the smallest that counts


def _close_pair(s: _Scene) -> None:
    s.branch(42, 0, 1.5)
    s.branch(48, 0, 1.5)  # 3 mm of wall between them


def _trunk_split(s: _Scene) -> None:
    u = s.branch(45, 0, 3.0, length=7.0)
    fork = s.branches[0].ostium_mm + 7.0 * u
    for side in (-1, 1):
        s.blood.append(((fork, fork + np.array([30.0, 0.0, 20.0 * side])), 2.0))


def _curved_branch(s: _Scene) -> None:
    """Leaves square to the aorta, then bends down through a quarter circle of radius 10 mm."""
    ostium = np.array([AORTA_RADIUS_MM, 0.0, 45.0])
    s.branches.append(KnownBranch(ostium, np.array([1.0, 0.0, 0.0]), 2.0))
    bend = np.linspace(0, np.pi / 2, 12)
    arc = [(AORTA_RADIUS_MM + 2 + 10 * np.sin(t), 0.0, 45 - 10 * (1 - np.cos(t))) for t in bend]
    s.blood.append((((0, 0, 45), ostium, *arc, (AORTA_RADIUS_MM + 12, 0, 10)), 2.0))


def _leaks(s: _Scene) -> None:
    """One real branch, a vein reached by a thin bridge, and bone bridged to the aorta."""
    s.branch(45, 0, 2.0)
    s.vein.append((((20, -7, -60), (20, -7, 150)), 4.0))  # 1 mm from the branch
    s.vein.append((((20, -1, 45), (20, -4, 45)), 1.0))
    s.bone.append((((0, 26, 25), (0, 26, 65)), 15.0))  # 2 mm behind the aorta
    s.bone.append((((0, 8, 45), (0, 13, 45)), 1.0))


def _continuing(s: _Scene) -> None:
    """The mask stops well inside the image while the aorta goes on."""
    s.mask_z = (20.0, 70.0)
    s.branch(45, 0, 2.0)


def _near_end(s: _Scene) -> None:
    s.mask_z = (20.0, 70.0)
    s.branch(65, 0, 1.5)  # 5 mm from the cut


def _alongside(s: _Scene) -> None:
    """Leaves the aorta, then runs down beside it, never more than 5 mm from the wall."""
    ostium = np.array([AORTA_RADIUS_MM, 0.0, 65.0])
    s.branches.append(KnownBranch(ostium, np.array([1.0, 0.0, 0.0]), 1.2))
    s.blood.append((((0, 0, 65), (AORTA_RADIUS_MM + 3, 0, 65), (AORTA_RADIUS_MM + 3, 0, 20)), 1.2))


def _vertebra(s: _Scene) -> None:
    """A hard shell with a spongy inside, bridged to the aorta, and a branch passing close by."""
    s.branch(45, -90, 2.0)
    middle = ((0, 28, 25), (0, 28, 65))
    s.bone.append((middle, 15.0))  # 4 mm behind the aorta
    s.spongy.append((middle, 13.0))
    s.bone.append((((0, 8, 45), (0, 16, 45)), 1.0))
    ostium = np.array([-AORTA_RADIUS_MM, 0.0, 55.0])
    s.branches.append(KnownBranch(ostium, np.array([-1.0, 0.0, 0.0]), 1.5))
    s.blood.append((((0, 0, 55), (-13, 0, 55), (-19, 14, 55), (-19, 34, 55)), 1.5))


def _calcium(s: _Scene) -> None:
    """Hard, bone-bright specks in the wall of a branch."""
    s.branch(45, 0, 2.0)
    for x in (14.0, 22.0, 30.0):
        s.bone.append((((x - 1, 1.5, 45), (x + 1, 1.5, 45)), 1.0))


def _none(s: _Scene) -> None:
    pass


SCENES: dict[str, Callable[[_Scene], None]] = {
    "straight": _straight,
    "smallest": _smallest,
    "close_pair": _close_pair,
    "trunk_split": _trunk_split,
    "curved_branch": _curved_branch,
    "leaks": _leaks,
    "continuing": _continuing,
    "near_end": _near_end,
    "alongside": _alongside,
    "vertebra": _vertebra,
    "calcium": _calcium,
    "none": _none,
}


def aorta_phantom(
    name: str,
    spacing_mm: float = 0.8,
    noise_sd_hu: float = 0.0,
    blur_mm: float = 0.6,
    tilt_deg: float = 0.0,
    seed: int = 0,
) -> AortaPhantom:
    """Draw one of :data:`SCENES` with known branches.

    Edges are partial-volume averaged and blurred (``blur_mm`` is a Gaussian width),
    as a scanner does. The anatomy stays at the same physical place whatever the
    voxel size or the tilt of the grid.
    """
    scene = _Scene()
    SCENES[name](scene)
    size = [int(round(f / spacing_mm)) for f in FIELD_MM]
    direction = np.asarray(rotation_about_axis("x", tilt_deg)).reshape(3, 3)
    middle = np.array([0.0, 0.0, FIELD_MM[2] / 2])
    origin = middle - direction @ ((np.array(size) - 1) / 2 * spacing_mm)
    image = make_grid(size, (spacing_mm,) * 3, origin.tolist(), direction.ravel().tolist())
    points = physical_coordinates(image)

    aorta = _tube_distance(points, scene.aorta, AORTA_RADIUS_MM)
    hu = np.full(aorta.shape, TISSUE_HU)
    groups = (
        (VEIN_HU, scene.vein),
        (BONE_HU, scene.bone),
        (SPONGY_HU, scene.spongy),
        (BLOOD_HU, [(scene.aorta, AORTA_RADIUS_MM), *scene.blood]),
    )
    for value, tubes in groups:
        for line, radius in tubes:
            distance = _tube_distance(points, line, radius)
            cover = np.clip(0.5 - distance / spacing_mm, 0, 1)  # share of the voxel inside
            if value == SPONGY_HU:  # replaces the bone it is inside
                hu = hu + cover * (value - hu)
                continue
            hu = np.where(cover > 0, np.maximum(hu, TISSUE_HU + cover * (value - TISSUE_HU)), hu)

    drawn = sitk.GetImageFromArray(hu.astype(np.float32))
    drawn.CopyInformation(image)
    if blur_mm > 0:
        drawn = sitk.SmoothingRecursiveGaussian(drawn, [blur_mm] * 3)
    if noise_sd_hu > 0:
        drawn = add_noise(drawn, noise_sd_hu, seed)
    z = points[..., 2]
    inside = (aorta <= 0) & (z >= scene.mask_z[0]) & (z <= scene.mask_z[1])
    return AortaPhantom(name, drawn, _as_mask(image, inside), scene.branches)
