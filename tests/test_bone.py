"""Tests for the bone blocker, on simple shapes and synthetic aortas."""

from __future__ import annotations

import copy
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import yaml

import phantoms
from aorta_branch import bone, config, detect, phase3, preprocess
from aorta_branch.methods import METHODS
from aorta_branch.score import score

PRE = config.load_config()
OFF = config.load_detect_config(config.CONTEST_START_PATH)
ON = phase3.with_settings(OFF, {"bone_blocker.enabled": True})
SPACINGS = [0.8, 1.5]


@cache
def scene(name, spacing_mm, blocked):
    phantom = phantoms.aorta_phantom(name, spacing_mm=spacing_mm, noise_sd_hu=20.0)
    prepared = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    return phantom, detect.build_input(prepared, ON if blocked else OFF)


def distance_to(data, line, radius):
    points = phantoms.physical_coordinates(data.reference)
    return phantoms._tube_distance(points, line, radius)


def ball(radius, size=41):
    grid = np.indices((size,) * 3) - size // 2
    return (grid**2).sum(axis=0) <= radius**2


# --------------------------------------------------------------------------- on synthetic aortas


def test_it_is_off_by_default():
    assert not OFF.bone_blocker.enabled
    _, data = scene("vertebra", 0.8, False)
    assert not data.bone.any()


@pytest.mark.parametrize("spacing_mm", SPACINGS)
def test_shell_and_inside_of_a_vertebra_are_blocked(spacing_mm):
    _, data = scene("vertebra", spacing_mm, True)
    inside = distance_to(data, ((0, 28, 25), (0, 28, 65)), 13.0) < 0
    assert data.bone[inside].mean() > 0.98
    assert not (data.allowed & data.bone).any()


@pytest.mark.parametrize("spacing_mm", SPACINGS)
def test_a_branch_passing_close_to_bone_is_not_blocked(spacing_mm):
    _, data = scene("vertebra", spacing_mm, True)
    line = ((-9, 0, 55), (-13, 0, 55), (-19, 14, 55), (-19, 34, 55))
    assert not data.bone[distance_to(data, line, 1.5) < 0].any()


@pytest.mark.parametrize("spacing_mm", SPACINGS)
def test_calcium_is_not_blocked(spacing_mm):
    _, data = scene("calcium", spacing_mm, True)
    lv = data.levels
    shell_hu = lv.tissue_hu + ON.bone_blocker.shell_level * (lv.blood_hu - lv.tissue_hu)
    if spacing_mm < 1:  # bright enough to be tested at all
        assert (data.image_hu > shell_hu).any()
    assert not data.bone.any()


@pytest.mark.parametrize("spacing_mm", SPACINGS)
@pytest.mark.parametrize("name", [n for n in phantoms.SCENES if n not in ("leaks", "vertebra")])
def test_scenes_without_bone_are_untouched(name, spacing_mm):
    _, data = scene(name, spacing_mm, True)
    assert not data.bone.any()
    np.testing.assert_array_equal(data.allowed, scene(name, spacing_mm, False)[1].allowed)


@pytest.mark.parametrize("spacing_mm", SPACINGS)
@pytest.mark.parametrize("method", list(METHODS))
def test_no_method_enters_bone_or_loses_a_branch(method, spacing_mm):
    phantom, off = scene("vertebra", spacing_mm, False)
    _, on = scene("vertebra", spacing_mm, True)
    ostia = [b.ostium_mm for b in phantom.branches]
    found_on = METHODS[method](on, ON)
    for c in found_on:
        assert not on.bone[tuple(c.voxels.T)].any()
    before, after = score(METHODS[method](off, OFF), ostia), score(found_on, ostia)
    assert after.found >= before.found


# --------------------------------------------------------------------------- pieces


def test_closing_bridges_small_gaps_only():
    plate = np.zeros((20, 20, 30), bool)
    plate[:, :, 5:12] = plate[:, :, 15:25] = True  # a 3-voxel gap
    assert bone.close_gaps(plate, 4)[10, 10, 12:15].all()
    assert not bone.close_gaps(plate, 1)[10, 10, 12:15].any()


def test_closing_does_not_grow_a_round_shape():
    shape = ball(10)
    closed = bone.close_gaps(shape, 4)
    assert not (closed & ~ball(11)).any()
    assert closed[shape].all()


def test_a_shape_at_the_border_keeps_its_border():
    shape = np.zeros((10, 10, 10), bool)
    shape[:3] = True
    closed = bone.close_gaps(shape, 3)
    assert closed[shape].all()
    assert not closed[3:].any()


def test_open_shell_is_filled_slice_by_slice():
    shell = ball(10) & ~ball(8)
    shell[:20, 19:22, 19:22] = False  # a hole through the shell, so not closed in 3D
    assert bone.fill_inside(shell)[20, 20, 20]


def test_small_pieces_are_dropped():
    shape = ball(3)
    shape[35:38, 35:38, 35:38] = True
    kept = bone.large_pieces(shape, 50)
    assert kept[20, 20, 20]
    assert not kept[36, 36, 36]
    assert not bone.large_pieces(np.zeros((4, 4, 4), bool), 1).any()


def test_nothing_unavailable_is_ever_blocked():
    image = np.where(ball(10) & ~ball(8), 900.0, 50.0)
    levels = replace(scene("vertebra", 1.5, False)[1].levels, blood_hu=350.0, tissue_hu=50.0)
    available = np.ones(image.shape, bool)
    available[:, :, :20] = False
    found = bone.find_bone(image, available, levels, 1.0, ON.bone_blocker)
    assert found.any()
    assert not found[:, :, :20].any()


def test_scale_is_the_patients_own():
    _, data = scene("vertebra", 1.5, True)
    lv = data.levels
    brighter = replace(lv, blood_hu=lv.tissue_hu + 2 * (lv.blood_hu - lv.tissue_hu))
    image = lv.tissue_hu + 2 * (data.image_hu - lv.tissue_hu)
    outside = ~data.aorta
    np.testing.assert_array_equal(
        bone.find_bone(data.image_hu, outside, lv, data.spacing_mm, ON.bone_blocker),
        bone.find_bone(image, outside, brighter, data.spacing_mm, ON.bone_blocker),
    )


# --------------------------------------------------------------------------- settings


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("enabled", 1),
        ("shell_level", 0),
        ("close_mm", -1),
        ("min_piece_ml", 0),
        ("margin_mm", -1),
        ("typo", 1),
    ],
)
def test_bad_bone_values_are_rejected(key, value):
    with config.CONTEST_START_PATH.open(encoding="utf-8") as f:
        data = copy.deepcopy(yaml.safe_load(f))
    data["bone_blocker"][key] = value
    with pytest.raises(config.ConfigError):
        config.detect_config_from_dict(data)


def test_a_margin_grows_the_blocked_bone_and_none_changes_nothing():
    _, data = scene("vertebra", 1.5, True)
    available = data.allowed | data.bone
    lv, s = data.levels, data.spacing_mm
    plain = bone.find_bone(data.image_hu, available, lv, s, ON.bone_blocker)
    zero = replace(ON.bone_blocker, margin_mm=0.0)
    np.testing.assert_array_equal(plain, bone.find_bone(data.image_hu, available, lv, s, zero))
    grown = bone.find_bone(data.image_hu, available, lv, s, replace(ON.bone_blocker, margin_mm=3.0))
    assert (grown >= plain).all() and grown.sum() > plain.sum()
    assert not (grown & ~available).any()
    reach = bone.ndimage.distance_transform_edt(~plain)[grown] * s
    assert reach.max() <= 3.0 + 1e-6
