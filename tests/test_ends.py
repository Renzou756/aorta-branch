"""Tests for finding the cut ends of the aorta mask, on shapes with known ends."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

import phantoms
from aorta_branch import config
from aorta_branch.ends import find_ends

CFG = config.load_detect_config(config.CONTEST_START_PATH).ends
SPACING = 0.75
RADIUS = 9.0


def tube(line, keep=lambda p: np.ones(p.shape[:-1], bool), tilt_deg=0.0):
    """A mask of a tube along ``line`` (mm), restricted to points where ``keep`` is true."""
    size = (100, 80, 130)
    direction = np.asarray(phantoms.rotation_about_axis("x", tilt_deg)).reshape(3, 3)
    origin = np.array([0.0, 0.0, 45.0]) - direction @ ((np.array(size) - 1) / 2 * SPACING)
    grid = phantoms.make_grid(size, (SPACING,) * 3, origin.tolist(), direction.ravel().tolist())
    points = phantoms.physical_coordinates(grid)
    region = (phantoms._tube_distance(points, line, RADIUS) <= 0) & keep(points)
    return phantoms._as_mask(grid, region), points


def between_z(low, high):
    return lambda p: (p[..., 2] >= low) & (p[..., 2] <= high)


UPRIGHT = ((0, 0, -100), (0, 0, 200))


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ np.asarray(b) / np.linalg.norm(b), -1, 1))))


@pytest.mark.parametrize("tilt_deg", [0.0, 4.4])
def test_flat_ends_of_a_straight_aorta(tilt_deg):
    mask, _ = tube(UPRIGHT, between_z(20, 70), tilt_deg)
    top, bottom = find_ends(mask, CFG).ends
    np.testing.assert_allclose(top.centre_mm, (0, 0, 70), atol=1.0)
    np.testing.assert_allclose(bottom.centre_mm, (0, 0, 20), atol=1.0)
    assert angle_deg(top.direction, (0, 0, 1)) < 5
    assert angle_deg(bottom.direction, (0, 0, -1)) < 5


def test_centreline_stays_in_the_middle():
    mask, _ = tube(UPRIGHT, between_z(20, 70))
    line = find_ends(mask, CFG).centreline_mm
    middle = line[(line[:, 2] > 32) & (line[:, 2] < 58)]
    assert len(middle) > 20
    assert np.linalg.norm(middle[:, :2], axis=1).max() < 1.0
    assert line[0, 2] > line[-1, 2]  # runs from ends[0] to ends[1]


@pytest.mark.parametrize("lean_deg", [30, 45, 55])
def test_oblique_cut_is_found_whole(lean_deg):
    """The scan cuts a leaning aorta flat in z: the face is the cut, not the aorta's direction."""
    t = np.tan(np.radians(lean_deg))
    line = ((-100 * t, 0, -55), (100 * t, 0, 145))
    mask, points = tube(line, between_z(30, 60))
    found = find_ends(mask, CFG)
    for end, z, way in zip(found.ends, (60, 30), (1, -1), strict=True):
        assert angle_deg(end.direction, (0, 0, way)) < 8
        np.testing.assert_allclose(end.centre_mm, (t * (z - 45), 0, z), atol=2.0)
    # The whole continuing aorta just beyond each cut is blocked, not only its middle.
    whole, _ = tube(line)
    aorta = sitk.GetArrayFromImage(whole) > 0
    z = points[..., 2]
    for low, high in ((61, 64), (26, 29)):
        beyond = aorta & (z > low) & (z < high)
        assert found.blocked[beyond].mean() > 0.97


def test_curved_aorta():
    bend = np.linspace(-0.2, np.pi + 0.2, 40)
    arch = [(18 * np.cos(a), 0, 45 + 18 * np.sin(a)) for a in bend]
    mask, _ = tube(((18, 0, 0), *arch[1:-1], (-18, 0, 0)), lambda p: p[..., 2] >= 25)
    found = find_ends(mask, CFG)
    assert sorted(round(float(e.centre_mm[0]) / 18) for e in found.ends) == [-1, 1]
    for end in found.ends:
        assert angle_deg(end.direction, (0, 0, -1)) < 10
        assert abs(end.centre_mm[2] - 25) < 1.5


def test_rounded_ends():
    mask, _ = tube(((0, 0, 25), (0, 0, 65)))
    top, bottom = find_ends(mask, CFG).ends
    # A dome has no single direction, so this only needs to be roughly along the aorta.
    assert angle_deg(top.direction, (0, 0, 1)) < 20
    assert angle_deg(bottom.direction, (0, 0, -1)) < 20


def test_the_side_wall_is_never_an_end():
    mask, points = tube(UPRIGHT, between_z(20, 70))
    z = points[find_ends(mask, CFG).face][:, 2]
    assert ((z > 67) | (z < 23)).all()


def test_blocked_zone_is_outside_the_mask_and_beyond_the_cuts():
    mask, points = tube(UPRIGHT, between_z(20, 70))
    found = find_ends(mask, CFG)
    assert not (found.blocked & (sitk.GetArrayFromImage(mask) > 0)).any()
    z = points[found.blocked][:, 2]
    # Starts at most 2 mm before the cut (the rim), so it takes no side wall to speak of.
    assert ((z > 68) | (z < 22)).all()
    # The whole aorta cross-section just beyond the cut is blocked.
    x, y, z = np.moveaxis(points, -1, 0)
    beyond = (np.hypot(x, y) <= RADIUS) & (z > 71) & (z < 80)
    assert found.blocked[beyond].all()


def test_mask_touching_the_image_edge():
    phantom = phantoms.aorta_phantom("straight", spacing_mm=0.8)
    found = find_ends(phantom.mask, CFG)
    for end, z in zip(found.ends, (90, 0), strict=True):
        assert abs(end.centre_mm[2] - z) < 2.0
        np.testing.assert_allclose(end.centre_mm[:2], (0, 0), atol=1.0)


def test_branch_5_mm_from_a_cut_is_not_blocked():
    phantom = phantoms.aorta_phantom("near_end", spacing_mm=0.75)
    found = find_ends(phantom.mask, CFG)
    branch = phantom.branches[0]
    points = phantoms.physical_coordinates(phantom.mask)
    line = (branch.ostium_mm, branch.ostium_mm + 15 * branch.direction)
    in_branch = phantoms._tube_distance(points, line, branch.radius_mm) <= 0
    assert in_branch.any()
    assert not found.blocked[in_branch].any()


def test_bad_masks_are_rejected():
    mask, points = tube(UPRIGHT, between_z(20, 70))
    with pytest.raises(ValueError, match="empty"):
        find_ends(mask * 0, CFG)
    two = sitk.GetArrayFromImage(mask)
    two[(points[..., 2] > 40) & (points[..., 2] < 50)] = 0
    pieces = sitk.GetImageFromArray(two)
    pieces.CopyInformation(mask)
    with pytest.raises(ValueError, match="several pieces"):
        find_ends(pieces, CFG)
    with pytest.raises(ValueError, match="shorter than"):
        find_ends(tube(UPRIGHT, between_z(40, 48))[0], CFG)
    stretched = sitk.Image(mask)
    stretched.SetSpacing((0.75, 0.75, 1.5))
    with pytest.raises(ValueError, match="isotropic"):
        find_ends(stretched, CFG)
