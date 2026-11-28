"""Synthetic CT volumes and masks with known geometry, for tests.

This is support code for the test suite, not a test file and not part of the
library. It never touches patient data.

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

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import SimpleITK as sitk

Vec3 = Sequence[float]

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
