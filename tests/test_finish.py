"""Tests for the finish (trace, measure, size rules), the pipeline and its JSON, on synthetic
aortas whose ostia, directions and radii are known."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import SimpleITK as sitk
import yaml

import phantoms
from aorta_branch import config, contest, detect, finish, pipeline, preprocess, viewer
from aorta_branch.methods import METHODS

PRE = config.load_config()
CFG = config.load_detect_config()
#: Scenes whose branches leave straight out of the aorta for at least 10 mm.
STRAIGHT_OUT = ["straight", "smallest", "close_pair", "continuing", "near_end", "leaks", "calcium"]


@cache
def scene(name, spacing_mm=0.8, tilt_deg=0.0):
    phantom = phantoms.aorta_phantom(
        name, spacing_mm=spacing_mm, noise_sd_hu=20.0, tilt_deg=tilt_deg
    )
    prepared = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    return phantom, prepared, pipeline.find_branches(prepared, CFG)


def matched(name, spacing_mm=0.8, tilt_deg=0.0):
    """Each known branch with the kept branch nearest its ostium."""
    phantom, _, result = scene(name, spacing_mm, tilt_deg)
    pairs = []
    for known in phantom.branches:
        found = min(result.branches, key=lambda b: np.linalg.norm(b.ostium_mm - known.ostium_mm))
        pairs.append((known, found))
    return pairs


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


# --------------------------------------------------------------------------- the final settings


def test_the_frozen_config_is_the_starting_values_plus_the_users_pick():
    """detect.yaml (frozen) and the contest's record can never disagree."""
    start = config.load_detect_config(config.CONTEST_START_PATH)
    pick = contest.load_picks()["picks"]["round3/oof"]["settings"]
    assert CFG.version == 1 and start.version == 0
    assert replace(CFG, version=0) == contest.with_settings(start, pick)
    assert CFG.method == "oof"


def test_the_config_names_only_methods_that_exist():
    assert set(config.DETECT_METHODS) == set(METHODS)


def test_an_unknown_method_is_rejected():
    with config.DEFAULT_DETECT_PATH.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data["method"] = "magic"
    with pytest.raises(config.ConfigError):
        config.detect_config_from_dict(data)


def test_the_pipeline_runs_the_method_the_config_names():
    _, prepared, _ = scene("straight")
    result = pipeline.find_branches(prepared, replace(CFG, method="frangi"))
    frangi = METHODS["frangi"](result.data, CFG)
    assert len(result.candidates) == len(frangi)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("split_share", 1),
        ("seed_mm", 0),
        ("min_diameter_mm", -1),
        ("min_volume_ul", -1),
        ("trace_mm", "x"),
        ("typo", 1),
    ],
)
def test_bad_finish_values_are_rejected(key, value):
    with config.DEFAULT_DETECT_PATH.open(encoding="utf-8") as f:
        data = copy.deepcopy(yaml.safe_load(f))
    data["finish"][key] = value
    with pytest.raises(config.ConfigError):
        config.detect_config_from_dict(data)


# --------------------------------------------------------------------------- measurements


@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
@pytest.mark.parametrize("name", STRAIGHT_OUT)
def test_every_branch_is_kept_once_with_no_extras(name, spacing_mm):
    phantom, _, result = scene(name, spacing_mm)
    assert len(result.branches) == len(phantom.branches)
    assert len({id(b) for _, b in matched(name, spacing_mm)}) == len(phantom.branches)


@pytest.mark.parametrize("spacing_mm", [0.8, 1.5])
@pytest.mark.parametrize("name", STRAIGHT_OUT)
def test_ostium_direction_and_radius_are_close_to_the_truth(name, spacing_mm):
    """Limits from what the synthetic aortas show (plan, section 17), with some room."""
    for known, found in matched(name, spacing_mm):
        assert np.linalg.norm(found.ostium_mm - known.ostium_mm) <= 1.5 * spacing_mm
        assert angle_deg(found.direction, known.direction) <= 15
        seed = known.ostium_mm + CFG.finish.seed_mm * known.direction
        assert np.linalg.norm(found.seed_mm - seed) <= 1.5 * spacing_mm
        if known.radius_mm >= 1.5:
            assert found.radius_mm == pytest.approx(known.radius_mm, rel=0.15)
        else:  # small and blurred: half-way-to-its-own-peak reads it a little wide, never narrow
            assert known.radius_mm * 0.9 <= found.radius_mm <= known.radius_mm * 1.4


def test_directions_are_unit_vectors_in_mm():
    for _, found in matched("straight"):
        assert np.linalg.norm(found.direction) == pytest.approx(1.0)


def test_a_tilted_grid_gives_the_same_physical_answer():
    """Coordinates go through the image's own direction matrix: tilting the grid changes nothing."""
    for known, found in matched("straight", tilt_deg=20.0):
        assert np.linalg.norm(found.ostium_mm - known.ostium_mm) <= 1.2
        assert angle_deg(found.direction, known.direction) <= 10


def test_a_trunk_that_splits_is_one_branch_measured_before_the_split():
    _, _, result = scene("trunk_split")
    (branch,) = result.branches
    assert branch.split_mm is not None and 6 <= branch.split_mm <= 12
    assert branch.radius_mm == pytest.approx(3.0, rel=0.15)  # the trunk, not a daughter


@pytest.mark.parametrize("name", ["curved_branch", "alongside", "vertebra"])
def test_bending_branches_are_kept(name):
    phantom, _, result = scene(name)
    assert len(result.branches) == len(phantom.branches)


def test_measured_and_rest_split_the_candidate_at_ten_mm():
    _, _, result = scene("straight")
    for b in result.branches:
        assert len(b.measured) + len(b.rest) == len(b.candidate.voxels)
        assert len(b.measured) and len(b.rest)
        far = result.data.distance_mm[tuple(b.measured.T)].max()
        assert far <= CFG.finish.trace_mm + 1.5


# --------------------------------------------------------------------------- rules


def test_a_candidate_too_short_is_dropped():
    _, prepared, result = scene("straight")
    data = result.data
    cut = []
    for c in METHODS[CFG.method](data, CFG):
        near = data.distance_mm[tuple(c.voxels.T)] <= 4.0
        cut.append(replace(c, voxels=c.voxels[near]))
    measured = finish.finish(data, cut, CFG.finish)
    assert {b.dropped for b in measured} == {finish.SHORT}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"finish.min_reach_mm": 100}, finish.SHORT),
        ({"finish.min_diameter_mm": 10}, finish.NARROW),
        ({"finish.min_volume_ul": 1e6}, finish.TINY),
    ],
)
def test_the_size_rules_drop_what_they_should(change, reason):
    _, prepared, _ = scene("straight")
    result = pipeline.find_branches(prepared, contest.with_settings(CFG, change))
    assert result.branches == []
    assert {b.dropped for b in result.dropped} == {reason}


def test_a_speck_is_dropped_as_tiny():
    """A candidate that passes the reach and width rules but is only a few voxels in all."""
    _, _, result = scene("straight")
    data, (big, *_) = result.data, result.branches
    keep = data.distance_mm[tuple(big.candidate.voxels.T)] <= 6.5  # reaches 5 mm, wide enough
    speck = replace(big.candidate, voxels=big.candidate.voxels[keep])
    loose = replace(CFG.finish, min_volume_ul=0.0)
    assert finish.measure(data, speck, loose).dropped is None
    volume = len(speck.voxels) * data.spacing_mm**3
    tight = replace(CFG.finish, min_volume_ul=volume + 1)
    assert finish.measure(data, speck, tight).dropped == finish.TINY


def test_the_smallest_branch_that_counts_is_kept_at_coarse_voxels():
    """2 mm across at 1.5 mm voxels: found by the final OOF settings, not dropped as narrow or
    tiny."""
    _, _, result = scene("smallest", 1.5)
    assert len(result.branches) == 1


# --------------------------------------------------------------------------- output


def test_json_is_in_the_challenges_format():
    phantom, _, result = scene("straight")
    out = json.loads(json.dumps(pipeline.to_json(result)))
    assert out["case_id"] == "straight"
    assert out["parent"] == {"instance_id": "aorta"}
    daughters = out["daughters"]
    assert [d["instance_id"] for d in daughters] == [
        f"branch_{n:03d}" for n in range(1, len(phantom.branches) + 1)
    ]
    for d in daughters:
        assert set(d) == {
            "instance_id",
            "parent_instance_id",
            "ostium_xyz_mm",
            "seed_xyz_mm",
            "radius_mm",
            "direction_xyz",
        }
        assert d["parent_instance_id"] == "aorta"
        assert np.linalg.norm(d["direction_xyz"]) == pytest.approx(1.0, abs=1e-3)
        assert d["radius_mm"] > 0
    heights = [d["ostium_xyz_mm"][2] for d in daughters]
    assert heights == sorted(heights, reverse=True)  # named from head to foot


def test_a_scan_with_no_branches_gives_an_empty_list():
    _, _, result = scene("none")
    assert pipeline.to_json(result)["daughters"] == []


def test_the_command_writes_a_file(tmp_path):
    phantom = phantoms.aorta_phantom("smallest", spacing_mm=1.5, noise_sd_hu=20.0)
    image, mask = tmp_path / "ct.nii.gz", tmp_path / "mask.nii.gz"
    sitk.WriteImage(phantom.image, str(image))
    sitk.WriteImage(phantom.mask, str(mask))
    assert pipeline.main([str(image), str(mask), "--out", str(tmp_path / "out.json")]) == 0
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert out["case_id"] == "ct" and len(out["daughters"]) == 1


def test_branch_page_has_every_branch(tmp_path):
    _, _, result = scene("straight")
    path = viewer.write_branch_page(
        tmp_path / "pages" / "s.html", "s", result.data, result.branches, result.names()
    )
    page = path.read_text(encoding="utf-8")
    data = json.loads(page.split("const DATA = ")[1].split(";\n")[0])
    assert [b["name"] for b in data["branches"]] == result.names()
    assert all(b["rest"] is not None for b in data["branches"])
    assert "branch_001" in page.split("<table>")[1]


def test_rows_cover_kept_and_dropped():
    _, _, result = scene("straight")
    rows = pipeline.branch_rows(result)
    assert len(rows) == len(result.branches) + len(result.dropped)
    assert rows[0]["branch"] == "branch_001" and rows[0]["kept"]


def test_input_and_candidates_come_back_with_the_result():
    _, prepared, result = scene("straight")
    assert isinstance(result.data, detect.DetectInput)
    assert len(result.candidates) == len(result.branches) + len(result.dropped)
