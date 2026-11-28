"""Tests for the synthetic phantom generator in ``tests/phantoms.py``.

These check that shapes land where they are asked to in physical millimetres,
on any grid, so later tests can trust the phantoms they build.
"""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

import phantoms
from aorta_branch import io

# A tilted, non-cubic grid like subject 24's 4.4 degree tilt, at fine spacing.
TILTED = {
    "size": (64, 60, 56),
    "spacing": (0.30, 0.33, 0.36),
    "origin": (-12.0, 25.0, 140.0),
    "direction": phantoms.rotation_about_axis("x", 4.4),
    "fill_hu": 0.0,
}


def tilted_grid() -> sitk.Image:
    return phantoms.make_grid(**TILTED)


def centre_of_grid(image: sitk.Image) -> np.ndarray:
    """Physical position of the grid's middle, nudged off the voxel lattice."""
    middle = (np.asarray(image.GetSize()) - 1) / 2 + np.array([0.37, -0.21, 0.13])
    return np.asarray(image.TransformContinuousIndexToPhysicalPoint(middle.tolist()))


def test_grid_geometry_is_as_requested():
    image = tilted_grid()
    assert image.GetSize() == TILTED["size"]
    assert image.GetPixelID() == sitk.sitkFloat32
    np.testing.assert_allclose(image.GetSpacing(), TILTED["spacing"])
    np.testing.assert_allclose(image.GetOrigin(), TILTED["origin"])
    np.testing.assert_allclose(image.GetDirection(), TILTED["direction"], atol=1e-12)


def test_voxel_positions_match_simpleitk():
    image = tilted_grid()
    coords = phantoms.physical_coordinates(image)
    for x, y, z in [(0, 0, 0), (63, 0, 0), (5, 59, 3), (10, 20, 55), (63, 59, 55)]:
        np.testing.assert_allclose(
            coords[z, y, x], image.TransformIndexToPhysicalPoint((x, y, z)), atol=1e-9
        )


def test_sphere_centre_on_tilted_grid():
    """The intensity-weighted centre of a sphere is the requested physical point."""
    image = tilted_grid()
    centre = centre_of_grid(image)
    image = phantoms.add_sphere(image, centre, radius_mm=5.0, value_hu=1.0)
    weights = sitk.GetArrayFromImage(image)
    coords = phantoms.physical_coordinates(image)
    weighted_centre = (coords * weights[..., None]).sum(axis=(0, 1, 2)) / weights.sum()
    assert np.linalg.norm(weighted_centre - centre) < 0.1


def test_sphere_volume():
    image = tilted_grid()
    radius = 5.0
    mask = phantoms.sphere_mask(image, centre_of_grid(image), radius)
    voxel_volume = float(np.prod(image.GetSpacing()))
    volume = sitk.GetArrayFromImage(mask).sum() * voxel_volume
    expected = 4 / 3 * np.pi * radius**3
    assert abs(volume - expected) / expected < 0.02


def test_masks_share_the_image_grid_and_match_the_drawing():
    image = tilted_grid()
    start, end = centre_of_grid(image) - [0, 0, 6], centre_of_grid(image) + [0, 0, 6]
    drawn = phantoms.add_cylinder(image, start, end, radius_mm=3.0, value_hu=400.0)
    mask = phantoms.cylinder_mask(image, start, end, radius_mm=3.0)
    assert mask.GetPixelID() == sitk.sitkUInt8
    assert io.grid_mismatches(image, mask) == []
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(drawn) == 400.0, sitk.GetArrayFromImage(mask) == 1
    )


def test_cylinder_has_flat_ends_and_the_requested_radius():
    image = phantoms.make_grid((40, 40, 60), (0.25, 0.25, 0.25), fill_hu=0.0)
    mask = phantoms.cylinder_mask(image, (5.0, 5.0, 2.0), (5.0, 5.0, 12.0), radius_mm=2.0)
    array = sitk.GetArrayFromImage(mask)
    filled_slices = np.flatnonzero(array.any(axis=(1, 2)))
    # z = 2.0 .. 12.0 mm at 0.25 mm spacing: slices 8 .. 48 inclusive.
    assert filled_slices.min() == 8 and filled_slices.max() == 48
    area = array[20].sum() * 0.25**2
    assert abs(area - np.pi * 2.0**2) / (np.pi * 2.0**2) < 0.05


def test_add_region_writes_raw_values_by_index():
    image = phantoms.make_grid((10, 8, 6), fill_hu=-1000.0)
    image = phantoms.add_region(image, ((0, 0, 0), (10, 2, 6)), phantoms.FILL_VALUE_HU)
    array = sitk.GetArrayFromImage(image)
    assert (array[:, :2, :] == -2048).all()
    assert (array[:, 2:, :] == -1000).all()


def test_drawing_does_not_change_the_input():
    image = phantoms.make_grid((10, 10, 10), fill_hu=0.0)
    phantoms.add_sphere(image, (5, 5, 5), 3, 100)
    assert sitk.GetArrayFromImage(image).max() == 0


def test_noise_is_deterministic_per_seed():
    image = phantoms.make_grid((20, 20, 20), fill_hu=40.0)
    a = sitk.GetArrayFromImage(phantoms.add_noise(image, sd_hu=15.0, seed=1))
    b = sitk.GetArrayFromImage(phantoms.add_noise(image, sd_hu=15.0, seed=1))
    c = sitk.GetArrayFromImage(phantoms.add_noise(image, sd_hu=15.0, seed=2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert abs(a.std() - 15.0) < 1.0


@pytest.mark.parametrize("name", ["phantom.nii", "phantom.nii.gz"])
def test_written_files_load_with_the_same_geometry(tmp_path, name):
    image = phantoms.add_sphere(tilted_grid(), centre_of_grid(tilted_grid()), 4.0, 300.0)
    loaded = io.load_image(phantoms.write_image(image, tmp_path / name))
    assert io.grid_mismatches(image, loaded) == []
    np.testing.assert_array_equal(sitk.GetArrayFromImage(loaded), sitk.GetArrayFromImage(image))
