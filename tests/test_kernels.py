"""Tests for the Frangi and OOF kernels, on shapes with known scores and synthetic aortas."""

from __future__ import annotations

import copy
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import yaml

import phantoms
from aorta_branch import config, detect, kernels, phase3, preprocess
from aorta_branch.methods import METHODS
from aorta_branch.score import Score, score

PRE = config.load_config()
CFG = config.load_detect_config(config.CONTEST_START_PATH)
RADII_VOX = np.array([1.5, 2, 3, 4, 6, 8])
SCORES = {"frangi": kernels.frangi_score, "oof": kernels.oof_score}


@cache
def scene(name, spacing_mm=0.8):
    phantom = phantoms.aorta_phantom(name, spacing_mm=spacing_mm, noise_sd_hu=20.0)
    prepared = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    return phantom, detect.build_input(prepared, CFG)


def result(name, method, spacing_mm=0.8, cfg=CFG):
    phantom, data = scene(name, spacing_mm)
    return score(METHODS[method](data, cfg), [b.ostium_mm for b in phantom.branches])


def soft(distance):
    """A shape of brightness 1 from its signed distance (negative inside), one-voxel edge."""
    return np.clip(0.5 - distance, 0, 1).astype(np.float32)


GRID = np.indices((56, 56, 56)).astype(np.float64) - 28
SHAPES = {
    "tube": lambda r: soft(np.hypot(GRID[1], GRID[2]) - r),
    "ball": lambda r: soft(np.sqrt((GRID**2).sum(axis=0)) - r),
    "plate": lambda r: soft(np.abs(GRID[2]) - r),
}


def centre_score(shape, radius, method):
    want = np.zeros(GRID.shape[1:], bool)
    want[28, 28, 28] = True
    return float(SCORES[method](SHAPES[shape](radius), want, RADII_VOX)[0])


# --------------------------------------------------------------------------- the maths


def test_eigenvalues_match_numpy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 3, 3))
    a = (a + a.transpose(0, 2, 1)) / 2
    a[0] = 0.0
    a[1] = np.eye(3)
    a[2] = np.diag([1.0, 1.0, -2.0])
    entries = [a[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    np.testing.assert_allclose(
        kernels.symmetric_eigenvalues(*entries), np.linalg.eigvalsh(a).T, atol=1e-6
    )


@pytest.mark.parametrize("radius", [2, 3, 4, 6])
def test_oof_is_scaled_so_an_ideal_tube_scores_one(radius):
    want = np.zeros(GRID.shape[1:], bool)
    want[28, 28, 28] = True
    tube = SHAPES["tube"](radius)
    one_size = kernels.oof_score(tube, want, np.array([float(radius)]))[0]
    assert one_size == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("method", list(SCORES))
@pytest.mark.parametrize("radius", [2, 4])
def test_tubes_score_high_and_plates_low(method, radius):
    tube = centre_score("tube", radius, method)
    assert tube > 0.6
    assert centre_score("plate", radius, method) < 0.15 * tube


def test_frangi_scores_a_ball_below_a_tube():
    assert centre_score("ball", 4, "frangi") < 0.5 * centre_score("tube", 4, "frangi")


@pytest.mark.parametrize("method", list(SCORES))
def test_direction_of_the_tube_does_not_matter(method):
    want = np.zeros(GRID.shape[1:], bool)
    want[28, 28, 28] = True
    diagonal = np.array([1, 1, 1]) / np.sqrt(3)
    along = np.tensordot(diagonal, GRID, axes=1)
    across = np.sqrt(np.maximum((GRID**2).sum(axis=0) - along**2, 0))
    tilted = float(SCORES[method](soft(across - 3), want, RADII_VOX)[0])
    assert tilted == pytest.approx(centre_score("tube", 3, method), rel=0.1)


@pytest.mark.parametrize("method", list(SCORES))
def test_only_wanted_voxels_are_scored(method):
    want = np.zeros(GRID.shape[1:], bool)
    want[20:30, 28, 28] = True
    values = SCORES[method](SHAPES["tube"](3), want, RADII_VOX)
    assert values.shape == (10,)
    assert values.std() < 0.02  # the same everywhere along the tube


# --------------------------------------------------------------------------- on synthetic aortas


@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
@pytest.mark.parametrize(
    "name",
    ["straight", "close_pair", "trunk_split", "curved_branch", "continuing", "none"],
)
@pytest.mark.parametrize("method", list(SCORES))
def test_scenes_are_solved(name, method, spacing_mm):
    known = len(scene(name, spacing_mm)[0].branches)
    assert result(name, method, spacing_mm) == Score(found=known, missed=0, false=0)


@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
@pytest.mark.parametrize("method", list(SCORES))
def test_leak_scene_gives_the_branch_and_at_most_a_short_stub(method, spacing_mm):
    """Any extra is shorter than the challenge's 5 mm, which is applied later."""
    phantom, data = scene("leaks", spacing_mm)
    long = [
        c for c in METHODS[method](data, CFG) if data.distance_mm[tuple(c.voxels.T)].max() >= 5.0
    ]
    ostia = [b.ostium_mm for b in phantom.branches]
    assert score(long, ostia) == Score(found=1, missed=0, false=0)


@pytest.mark.parametrize("method", list(SCORES))
def test_a_branch_running_along_the_aorta_is_found(method):
    assert result("alongside", method).found == 1


@pytest.mark.parametrize("method", list(SCORES))
def test_smallest_coarse_branch_stands_out_but_is_below_the_starting_threshold(method):
    """The fills cannot see this branch at all; the kernels can, with a lower threshold."""
    assert result("smallest", method, 1.5).missed == 1
    lower = replace(CFG.kernels, frangi_threshold=0.15, oof_threshold=0.2)
    assert result("smallest", method, 1.5, replace(CFG, kernels=lower)).found == 1


@pytest.mark.parametrize("method", list(SCORES))
def test_candidates_stay_outside_the_aorta_and_are_not_cut_short(method):
    _, data = scene("straight")
    found = METHODS[method](data, CFG)
    voxels = np.concatenate([c.voxels for c in found])
    assert len(np.unique(voxels, axis=0)) == len(voxels)
    assert data.allowed[tuple(voxels.T)].all()
    for c in found:
        assert data.distance_mm[tuple(c.voxels.T)].max() > 25


def test_scale_is_the_patients_own():
    """Brighter blood must not change the answer: only tissue and blood levels matter."""
    _, data = scene("straight")
    lv = data.levels
    doubled = replace(
        data,
        image_hu=lv.tissue_hu + 2 * (data.image_hu - lv.tissue_hu),
        levels=replace(lv, blood_hu=lv.tissue_hu + 2 * (lv.blood_hu - lv.tissue_hu)),
    )
    np.testing.assert_allclose(kernels.normalised(doubled), kernels.normalised(data), atol=1e-5)


# --------------------------------------------------------------------------- settings


def test_settings_can_be_changed_by_path():
    changed = phase3.with_settings(CFG, {"kernels.oof_threshold": 0.2, "fills.skin_mm": 1})
    assert (changed.kernels.oof_threshold, changed.fills.skin_mm) == (0.2, 1)
    for bad in ("kernels.typo", "typo.skin_mm", "version.deeper"):
        with pytest.raises(config.ConfigError, match="unknown setting"):
            phase3.with_settings(CFG, {bad: 1})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("radii_mm", [2, 1]),
        ("radii_mm", []),
        ("frangi_threshold", 1),
        ("merge_touching", 1),
        ("typo", 1),
    ],
)
def test_bad_kernel_values_are_rejected(key, value):
    with config.CONTEST_START_PATH.open(encoding="utf-8") as f:
        data = copy.deepcopy(yaml.safe_load(f))
    data["kernels"][key] = value
    with pytest.raises(config.ConfigError):
        config.detect_config_from_dict(data)


# --------------------------------------------------------------------------- joining pieces


def at_wall(data, out_mm, n):
    """``n`` voxels in a straight row along x, starting ``out_mm`` outside the aorta wall."""
    centre = np.argwhere(data.aorta).mean(axis=0).round().astype(int)
    line = data.distance_mm[centre[0], centre[1], centre[2] :]
    row = centre[2] + np.argwhere(line > out_mm)[0, 0]  # outward from the middle
    return np.array([[centre[0], centre[1], row + i] for i in range(n)])


def test_touching_candidates_become_one_with_the_start_nearest_the_wall():
    _, data = scene("straight")
    inner = at_wall(data, 1.0, 4)
    outer = inner[-1] + np.array([0, 0, 1]) + np.array([[0, 0, i] for i in range(6)])
    apart = inner + np.array([0, 20, 0])
    found = [
        detect.Candidate(np.ones(3), outer, score=2.0),
        detect.Candidate(np.zeros(3), inner, score=1.0),
        detect.Candidate(np.full(3, 5.0), apart),
    ]
    joined = detect.merge_touching(data, found)
    assert len(joined) == 2
    np.testing.assert_array_equal(joined[0].start_mm, np.zeros(3))  # the piece nearer the wall
    assert len(joined[0].voxels) == 10 and joined[0].score == 1.0
    assert joined[1] is found[2]
    assert detect.merge_touching(data, found[:1]) == found[:1]


def test_joining_is_off_by_default_and_keeps_close_branches_apart():
    assert not CFG.kernels.merge_touching
    on = phase3.with_settings(CFG, {"kernels.merge_touching": True})
    phantom, data = scene("close_pair", 1.5)
    found = METHODS["oof"](data, on)
    assert score(found, [b.ostium_mm for b in phantom.branches]).found == 2
