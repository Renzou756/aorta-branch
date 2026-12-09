"""Tests for the branching phantoms, the detection input and the detection config."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import SimpleITK as sitk
import yaml

from aorta_branch import config, detect, phantoms, preprocess

PRE = config.load_config()
#: The contest's starting values, which these tests were written for.
CFG = config.with_settings(config.load_detect_config(), config.CONTEST_START)


def prepared(name, **kwargs):
    phantom = phantoms.aorta_phantom(name, **kwargs)
    return phantom, preprocess.prepare(phantom.image, phantom.mask, PRE, name)


def hu_at(image, point_mm):
    return image.EvaluateAtPhysicalPoint(np.asarray(point_mm).tolist(), sitk.sitkLinear)


# --------------------------------------------------------------------------- phantoms


@pytest.mark.parametrize("name", list(phantoms.SCENES))
@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
def test_known_answers_match_what_was_drawn(name, spacing_mm):
    phantom = phantoms.aorta_phantom(name, spacing_mm=spacing_mm, blur_mm=0.0)
    for b in phantom.branches:
        assert np.linalg.norm(b.direction) == pytest.approx(1.0)
        # On the wall, bright 5 mm further out, and tissue beside the branch.
        assert np.linalg.norm(b.ostium_mm[:2]) == pytest.approx(phantoms.AORTA_RADIUS_MM)
        if (
            name not in ("curved_branch", "alongside", "vertebra")
            and b.radius_mm >= 1.5 * spacing_mm
        ):
            assert hu_at(phantom.image, b.ostium_mm + 5 * b.direction) > 300
    assert set(np.unique(sitk.GetArrayFromImage(phantom.mask))) == {0, 1}


def test_expected_number_of_branches():
    counts = {n: len(phantoms.aorta_phantom(n, spacing_mm=1.5).branches) for n in phantoms.SCENES}
    assert counts == {
        "straight": 4,
        "smallest": 1,
        "close_pair": 2,
        "trunk_split": 1,  # one origin, though it divides
        "curved_branch": 1,
        "leaks": 1,
        "continuing": 1,
        "near_end": 1,
        "alongside": 1,
        "vertebra": 2,
        "calcium": 1,
        "none": 0,
    }


def test_drawn_anatomy_does_not_move_with_the_grid():
    flat = phantoms.aorta_phantom("straight", spacing_mm=0.8)
    tilted = phantoms.aorta_phantom("straight", spacing_mm=0.8, tilt_deg=4.4)
    for b in flat.branches:
        for out in (1.0, 5.0, 10.0):
            p = b.ostium_mm + out * b.direction
            assert hu_at(flat.image, p) == pytest.approx(hu_at(tilted.image, p), abs=25)


def test_leak_scene_really_touches_above_the_cutoff():
    """The bridges must be bright enough to leak through, or the scene tests nothing."""
    phantom, case = prepared("leaks", noise_sd_hu=10.0)
    cutoff = case.report.levels.cutoff_hu
    for p in ((20, -2.5, 45), (0, 10, 45)):  # vein bridge, bone bridge
        assert hu_at(case.image, p) > cutoff


# --------------------------------------------------------------------------- input


def test_input_blocks_the_continuing_aorta():
    phantom, case = prepared("continuing", noise_sd_hu=10.0)
    data = detect.build_input(case, CFG)
    bright = data.bright()
    points = phantoms.physical_coordinates(data.reference)
    x, y, z = np.moveaxis(points, -1, 0)
    continuing = (np.hypot(x, y) <= phantoms.AORTA_RADIUS_MM) & ((z > 72) & (z < 82))
    assert continuing.any()
    assert (data.image_hu[continuing] > data.levels.cutoff_hu).mean() > 0.95  # bright, but
    assert not bright[continuing].any()  # not available
    b = phantom.branches[0]
    k, j, i = (round(v) for v in _index(data, b.ostium_mm + 5 * b.direction))
    assert bright[k, j, i]
    assert not (bright & data.aorta).any()


def _index(data, point_mm):
    return data.reference.TransformPhysicalPointToContinuousIndex(np.asarray(point_mm).tolist())[
        ::-1
    ]


def test_index_to_mm_round_trip():
    _, case = prepared("none", noise_sd_hu=10.0, tilt_deg=4.4, spacing_mm=1.5)
    data = detect.build_input(case, CFG)
    index = (10, 20, 30)
    expected = data.reference.TransformIndexToPhysicalPoint((30, 20, 10))
    np.testing.assert_allclose(data.to_mm(np.array(index)), expected, atol=1e-6)
    np.testing.assert_allclose(_index(data, data.to_mm(np.array(index))), index, atol=1e-6)


# --------------------------------------------------------------------------- config


def detect_dict():
    with config.DEFAULT_DETECT_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_detect_config_loads_and_hashes():
    cfg = config.load_detect_config()
    assert cfg.version == 2
    changed = copy.deepcopy(detect_dict())
    changed["ends"]["blocked_depth_mm"] = 20
    assert config.detect_config_from_dict(changed).hash != cfg.hash
    assert config.detect_config_from_dict(detect_dict()).hash == cfg.hash


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("typo_mm", 1.0),
        ("facing_angle_deg", 90),
        ("blocked_depth_mm", 0),
        ("blocked_margin_mm", -1),
    ],
)
def test_bad_detect_values_are_rejected(key, value):
    data = detect_dict()
    data["ends"][key] = value
    with pytest.raises(config.ConfigError):
        config.detect_config_from_dict(data)


def test_missing_detect_key_is_rejected():
    data = detect_dict()
    del data["ends"]["blocked_depth_mm"]
    with pytest.raises(config.ConfigError, match="missing"):
        config.detect_config_from_dict(data)
