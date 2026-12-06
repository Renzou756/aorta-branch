"""Tests for the wall scan, on synthetic aortas with known branches."""

from __future__ import annotations

import copy
from functools import cache

import numpy as np
import pytest
import yaml

import phantoms
from aorta_branch import config, detect, preprocess, wallscan
from aorta_branch.score import Score, score

PRE = config.load_config()
CFG = config.load_detect_config(config.CONTEST_START_PATH)


@cache
def scene(name, spacing_mm=0.8):
    phantom = phantoms.aorta_phantom(name, spacing_mm=spacing_mm, noise_sd_hu=20.0)
    prepared = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    return phantom, detect.build_input(prepared, CFG)


def result(name, spacing_mm=0.8):
    phantom, data = scene(name, spacing_mm)
    return score(wallscan.wall_scan(data, CFG), [b.ostium_mm for b in phantom.branches])


@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
@pytest.mark.parametrize(
    "name",
    ["straight", "close_pair", "trunk_split", "curved_branch", "continuing", "near_end", "none"],
)
def test_scenes_are_solved(name, spacing_mm):
    known = len(scene(name, spacing_mm)[0].branches)
    assert result(name, spacing_mm) == Score(found=known, missed=0, false=0)


def test_smallest_branch_at_fine_resolution():
    assert result("smallest") == Score(found=1, missed=0, false=0)


def test_smallest_branch_is_missed_at_coarse_resolution():
    """A known limit: rays use the same half-way cutoff as the fills."""
    assert result("smallest", 1.5).missed == 1


@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
def test_a_branch_bending_away_at_once_is_missed(spacing_mm):
    """A known limit: no straight 5 mm ray stays inside it."""
    assert result("alongside", spacing_mm).missed == 1


def test_bone_touching_the_aorta_gives_false_hits():
    """A known limit: nothing here tells bone from a vessel. The real branch is still found."""
    s = result("leaks")
    assert s.found == 1
    assert s.false >= 1


def test_branches_are_followed_to_the_image_edge():
    _, data = scene("straight")
    for c in wallscan.wall_scan(data, CFG):
        assert data.distance_mm[tuple(c.voxels.T)].max() > 25


def test_re_aiming_follows_a_bend():
    """The branch turns a full quarter circle; a straight ray could not get to its far end."""
    phantom, data = scene("curved_branch")
    found = wallscan.wall_scan(data, CFG)
    z = data.to_mm(found[0].voxels)[:, 2]
    assert z.min() < 14  # it was drawn down to z = 10


def test_a_split_is_followed_down_one_side():
    _, data = scene("trunk_split")
    found = wallscan.wall_scan(data, CFG)
    far = data.to_mm(found[0].voxels)
    far = far[far[:, 0] > 35][:, 2]
    assert (far > 45 + 5).any() != (far < 45 - 5).any()


def test_starts_lie_on_the_wall_near_the_true_ostium():
    phantom, data = scene("straight", 1.5)
    for c in wallscan.wall_scan(data, CFG):
        assert min(np.linalg.norm(c.start_mm - b.ostium_mm) for b in phantom.branches) < 1.5


def test_candidates_do_not_overlap_the_aorta_or_each_other():
    for name in ("close_pair", "leaks", "trunk_split"):
        _, data = scene(name)
        voxels = np.concatenate([c.voxels for c in wallscan.wall_scan(data, CFG)])
        assert len(np.unique(voxels, axis=0)) == len(voxels)
        assert data.bright()[tuple(voxels.T)].all()
        assert not data.aorta[tuple(voxels.T)].any()


# --------------------------------------------------------------------------- pieces


def test_cone_is_unit_vectors_within_the_angle():
    aim = np.array([1.0, 2.0, -1.0]) / np.sqrt(6)
    cone = wallscan._cone(aim, 60)
    np.testing.assert_allclose(np.linalg.norm(cone, axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(cone[0], aim, atol=1e-9)
    assert (cone @ aim).min() == pytest.approx(0.5, abs=1e-9)


def test_fan_has_one_straight_ray_and_eight_per_tilt():
    facing = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.8, 0.0]])
    fan = wallscan._fan(facing, (0.0, 30.0, 55.0))
    assert len(fan) == 17
    for n, ray in enumerate(fan):
        angle = np.degrees(np.arccos((ray * facing).sum(axis=1)))
        np.testing.assert_allclose(angle, 0 if n == 0 else 30 if n <= 8 else 55, atol=1e-4)


def test_merge_joins_paths_that_run_together_and_keeps_others():
    line = np.column_stack([np.zeros(40), np.zeros(40), np.arange(40.0)])
    groups = [np.array([0]), np.array([1, 2]), np.array([3, 4, 5])]
    paths = [line, line + [0, 1.0, 0], line + [0, 8.0, 0]]
    merged = wallscan.merge_same(groups, paths)
    assert sorted(sorted(g.tolist()) for g in merged) == [[0, 1, 2], [3, 4, 5]]


@pytest.mark.parametrize(
    ("key", "value"), [("tilts_deg", [30, 0]), ("tilts_deg", [0, 90]), ("typo", 1), ("turn_deg", 0)]
)
def test_bad_wall_scan_values_are_rejected(key, value):
    with config.CONTEST_START_PATH.open(encoding="utf-8") as f:
        data = copy.deepcopy(yaml.safe_load(f))
    data["wall_scan"][key] = value
    with pytest.raises(config.ConfigError):
        config.detect_config_from_dict(data)
