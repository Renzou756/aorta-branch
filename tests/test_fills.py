"""Tests for the three fills, on synthetic aortas with known branches."""

from __future__ import annotations

import copy
from functools import cache

import numpy as np
import pytest
import yaml

import phantoms
from aorta_branch import config, detect, fills, phase3, preprocess
from aorta_branch.detect import Candidate
from aorta_branch.score import Score, score

PRE = config.load_config()
CFG = config.load_detect_config()
#: Scenes every method must solve completely, at both resolutions.
CLEAN = ("straight", "close_pair", "trunk_split", "curved_branch", "continuing", "near_end", "none")


@cache
def scene(name, spacing_mm=0.8):
    phantom = phantoms.aorta_phantom(name, spacing_mm=spacing_mm, noise_sd_hu=20.0)
    prepared = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    return phantom, detect.build_input(prepared, CFG)


def result(name, method, spacing_mm=0.8, **settings):
    phantom, data = scene(name, spacing_mm)
    cfg = phase3.with_settings(CFG.fills, settings)
    return score(fills.METHODS[method](data, cfg), [b.ostium_mm for b in phantom.branches])


@pytest.mark.parametrize("method", list(fills.METHODS))
@pytest.mark.parametrize("name", CLEAN)
@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
def test_clean_scenes_are_solved(name, method, spacing_mm):
    known = len(scene(name, spacing_mm)[0].branches)
    assert result(name, method, spacing_mm) == Score(found=known, missed=0, false=0)


@pytest.mark.parametrize("method", list(fills.METHODS))
def test_smallest_branch_at_fine_resolution(method):
    assert result("smallest", method) == Score(found=1, missed=0, false=0)


@pytest.mark.parametrize("method", list(fills.METHODS))
def test_smallest_branch_is_missed_at_coarse_resolution(method):
    """A known limit of the half-way cutoff, pinned so that a change to it is noticed."""
    assert result("smallest", method, spacing_mm=1.5).missed == 1


def test_plain_fill_is_fooled_by_the_leak_scene():
    """If this ever passes cleanly, the scene has stopped testing leaks."""
    phantom, data = scene("leaks")
    found = fills.plain_fill(data, CFG.fills)
    assert score(found, [b.ostium_mm for b in phantom.branches]).false >= 1
    painted = np.concatenate([c.voxels for c in found])
    vein = np.abs(data.to_mm(painted)[:, 1] + 7) < 3
    assert vein.sum() > 5000  # it ran along the vein


def is_stub(data, candidate):
    """Too short for the challenge's 5 mm rule, which is applied later, after a method is picked."""
    return data.distance_mm[tuple(candidate.voxels.T)].max() < 5.0


@pytest.mark.parametrize("method", ["two_step", "wavefront"])
@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
def test_leak_checks_find_the_branch_and_at_most_a_short_stub(method, spacing_mm):
    """The thin bridge to the bone may remain as a stub; the bone itself must not."""
    phantom, data = scene("leaks", spacing_mm)
    found = fills.METHODS[method](data, CFG.fills)
    long = [c for c in found if not is_stub(data, c)]
    ostia = [b.ostium_mm for b in phantom.branches]
    assert score(long, ostia) == Score(found=1, missed=0, false=0)


def test_two_step_blocks_the_whole_blob_not_only_the_part_it_saw():
    """With no distance limit, the paint must not flow around the block into the same bone."""
    _, data = scene("leaks")
    short = phase3.with_settings(CFG.fills, {"two_step.leak_check_mm": 8})
    voxels = np.concatenate([c.voxels for c in fills.two_step_fill(data, short)])
    plain = np.concatenate([c.voxels for c in fills.plain_fill(data, CFG.fills)])
    bone = (data.image_hu > 600) & ~data.aorta
    assert bone[tuple(plain.T)].sum() > 5000
    assert bone[tuple(voxels.T)].sum() < 0.1 * bone[tuple(plain.T)].sum()


def test_counting_at_the_wall_merges_branches_through_the_skin():
    assert result("straight", "plain", skin_mm=0).found < 4
    assert result("straight", "plain", skin_mm=2).found == 4


@pytest.mark.parametrize("method", list(fills.METHODS))
def test_branches_are_followed_all_the_way_to_the_image_edge(method):
    """No method cuts a branch short: the straight branches run out of the image."""
    _, data = scene("straight")
    found = fills.METHODS[method](data, CFG.fills)
    for c in found:
        assert data.distance_mm[tuple(c.voxels.T)].max() > 25


@pytest.mark.parametrize("method", list(fills.METHODS))
def test_candidates_do_not_overlap_the_aorta_or_each_other(method):
    for name in ("close_pair", "leaks", "trunk_split"):
        _, data = scene(name)
        voxels = np.concatenate([c.voxels for c in fills.METHODS[method](data, CFG.fills)])
        assert len(np.unique(voxels, axis=0)) == len(voxels)
        assert not data.aorta[tuple(voxels.T)].any()
        assert data.bright()[tuple(voxels.T)].all()


# --------------------------------------------------------------------------- pieces


def test_limb_keeps_a_bump_but_drops_a_balloon():
    def ripple(n):
        return np.full((n, 3), n)

    limb = fills._Limb(branch=0)
    for area in (10, 10, 25, 10):  # one wide ripple, then back to normal
        assert limb.accept(ripple(area), area, factor=2, patience=2, widest=1e9)
    assert [len(v) for v in limb.own] == [10, 10, 25, 10]

    limb = fills._Limb(branch=0)
    assert limb.accept(ripple(10), 10, 2, 2, 1e9)
    assert limb.accept(ripple(30), 30, 2, 2, 1e9)
    assert not limb.accept(ripple(90), 90, 2, 2, 1e9)
    assert [len(v) for v in limb.own] == [10]  # cut where the ballooning began


def test_thick_parts_keeps_the_ball_and_not_the_rod():
    grid = np.indices((40, 40, 40)) - 20
    ball = (grid**2).sum(axis=0) <= 10**2
    rod = (grid[0] ** 2 + grid[1] ** 2) <= 2**2
    thick = fills.thick_parts(ball | rod, radius_vox=6)
    assert thick[20, 20, 20]
    assert not thick[20, 20, 2]
    assert (thick & ball).sum() > 0.85 * ball.sum()


@pytest.mark.parametrize("method", list(fills.METHODS))
def test_branch_running_along_the_aorta_is_long_enough(method):
    """It never gets 5 mm from the wall, and its start is where it joins, not half way along."""
    _, data = scene("alongside")
    found = fills.METHODS[method](data, CFG.fills)
    assert len(found) == 1
    assert data.distance_mm[tuple(found[0].voxels.T)].max() < 5.0
    assert result("alongside", method) == Score(found=1, missed=0, false=0)


# --------------------------------------------------------------------------- scoring


def test_score_counts_found_missed_and_duplicates():
    def at(*xyz):
        return Candidate(np.array(xyz, float), np.zeros((1, 3), int))

    known = [(0, 0, 0), (20, 0, 0)]
    assert score([at(1, 0, 0), at(0, 1, 0)], known) == Score(found=1, missed=1, false=1)
    assert score([], known) == Score(0, 2, 0)
    assert score([at(0, 0, 0)], []) == Score(0, 0, 1)
    assert score([at(0, 0, 3.5)], known[:1]) == Score(0, 1, 1)  # too far


# --------------------------------------------------------------------------- settings


def test_sweep_file_loads_and_applies():
    sweeps = phase3.load_fill_sweeps()
    for sweep in sweeps.values():
        labels = {phase3.settings_label(s) for s in sweep.settings}
        assert len(labels) == len(sweep.settings)
        for s in sweep.settings:
            phase3.with_settings(CFG, s)
    changed = phase3.with_settings(CFG.fills, {"two_step.whole_ml": 7, "skin_mm": 1})
    assert (changed.two_step.whole_ml, changed.skin_mm) == (7, 1)
    assert CFG.fills.skin_mm == 2


def test_unknown_sweep_setting_is_an_error():
    with pytest.raises(config.ConfigError, match="unknown setting"):
        phase3.with_settings(CFG.fills, {"wavefront.typo": 1})


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("two_step", "leak_rule", "maybe"),
        ("wavefront", "balloon_factor", 1),
        ("wavefront", "balloon_ripples", 1.5),
        ("wavefront", "typo", 1),
    ],
)
def test_bad_fill_values_are_rejected(section, key, value):
    with config.DEFAULT_DETECT_PATH.open(encoding="utf-8") as f:
        data = copy.deepcopy(yaml.safe_load(f))
    data["fills"][section][key] = value
    with pytest.raises(config.ConfigError):
        config.detect_config_from_dict(data)
