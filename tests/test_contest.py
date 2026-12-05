"""Tests for the settings contest (running, scoring, saving, picks) and its 3D viewer."""

from __future__ import annotations

import json
from functools import cache

import numpy as np
import pytest
import yaml

import phantoms
from aorta_branch import config, contest, detect, preprocess, viewer
from aorta_branch.detect import Candidate
from aorta_branch.methods import METHODS
from aorta_branch.score import details

PRE = config.load_config()
CFG = config.load_detect_config(config.CONTEST_START_PATH)


@cache
def prepared(name="straight", spacing_mm=1.5):
    phantom = phantoms.aorta_phantom(name, spacing_mm=spacing_mm, noise_sd_hu=20.0)
    case = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    return case, np.array([b.ostium_mm for b in phantom.branches])


def tiny_step():
    vary = [{"wall_scan.ray_mm": [2, 5]}, {"bone_blocker.enabled": [False, True]}]
    return contest.Step("test/wall_scan", "wall_scan", tuple(contest.expand(vary)))


def at(*xyz, n=1):
    return Candidate(np.array(xyz, float), np.zeros((n, 3), int))


# --------------------------------------------------------------------------- steps


def test_expand_gives_every_combination_first_axis_slowest():
    combos = contest.expand([{"a.x": [1, 2]}, [{"b": 1, "c": 2}, {"b": 3, "c": 4}]])
    assert combos == [
        {"a.x": 1, "b": 1, "c": 2},
        {"a.x": 1, "b": 3, "c": 4},
        {"a.x": 2, "b": 1, "c": 2},
        {"a.x": 2, "b": 3, "c": 4},
    ]


@pytest.mark.parametrize(
    "vary", [[{"a": 1}], [{"a": [1], "b": [2]}], [{"a": [1, 1]}], [5], [{"a": []}]]
)
def test_bad_axes_are_rejected(vary):
    with pytest.raises(config.ConfigError):
        contest.expand(vary)


def test_round_one_loads_with_one_step_per_method_and_known_settings():
    steps = contest.load_steps("round1", CFG)
    assert sorted(s.method for s in steps.values()) == sorted(METHODS)
    assert sum(len(s.settings) for s in steps.values()) == 46
    for step in steps.values():
        labels = [contest.setting_label(s) for s in step.settings]
        assert len(set(labels)) == len(labels)
        assert {s["bone_blocker.enabled"] for s in step.settings} == {False, True}


def test_round_two_runs_only_the_finalists():
    steps = contest.load_steps("round2", CFG)
    assert {s.method for s in steps.values()} == set(contest.load_picks()["finalists"])
    assert sum(len(s.settings) for s in steps.values()) == 18


def test_round_three_tunes_oof_against_the_round_two_pick():
    steps = contest.load_steps("round3", CFG)
    assert [s.method for s in steps.values()] == ["oof"]
    settings = steps["round3/oof"].settings
    assert len(settings) == 19
    baseline = contest.with_settings(CFG, settings[0])
    picked = contest.with_settings(CFG, contest.load_picks()["picks"]["round2/oof"]["settings"])
    assert baseline == picked


def test_unknown_settings_and_methods_are_caught_when_loading(tmp_path):
    path = tmp_path / "contest.yaml"
    for step in (
        {"method": "oof", "vary": [{"kernels.typo": [1]}]},
        {"method": "magic", "vary": [{"kernels.oof_threshold": [0.2]}]},
        {"method": "oof"},
    ):
        path.write_text(yaml.safe_dump({"r": {"s": step}}), encoding="utf-8")
        with pytest.raises(config.ConfigError):
            contest.load_steps("r", CFG, path)


def test_labels_and_ids():
    s = {"cutoff_fraction": 0.4, "bone_blocker.enabled": True, "kernels.oof_threshold": 0.2}
    assert contest.setting_label(s) == "cutoff 40%, bone on, oof_threshold 0.2"
    assert contest.setting_id(s) == contest.setting_id(dict(reversed(list(s.items()))))
    assert contest.setting_id(s) != contest.setting_id({**s, "cutoff_fraction": 0.3})


# --------------------------------------------------------------------------- the cutoff setting


def test_cutoff_at_one_half_is_phase_twos_cutoff():
    case, _ = prepared()
    data = detect.build_input(case, CFG)
    assert data.levels.cutoff_hu == pytest.approx(case.report.levels.cutoff_hu, abs=1e-3)


def test_a_lower_cutoff_makes_more_voxels_bright():
    case, _ = prepared()
    lower = contest.with_settings(CFG, {"cutoff_fraction": 0.3})
    assert (
        detect.build_input(case, lower).bright().sum()
        > detect.build_input(case, CFG).bright().sum()
    )


# --------------------------------------------------------------------------- scores


def test_details_count_long_false_candidates_and_start_errors():
    known = [(0, 0, 0), (20, 0, 0)]
    found = [at(1, 0, 0), at(50, 0, 0), at(60, 0, 0), at(0, 0.5, 0)]
    d = details(found, known, reach_mm=[30, 8, 2, 30])
    assert (d.found, d.missed, d.false, d.false_long) == (1, 1, 3, 2)
    assert d.error_mm == (0.5,)
    assert np.isnan(details([], known, []).mean_error_mm)


# --------------------------------------------------------------------------- running and saving


def test_saved_candidates_come_back_the_same(tmp_path):
    found = [at(1, 2, 3, n=4), at(4, 5, 6, n=1)]
    found[0].voxels[:] = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [0, 0, 1]]
    back = contest.load_candidates(contest.save_candidates(tmp_path / "a.npz", found))
    assert len(back) == 2
    for a, b in zip(found, back, strict=True):
        np.testing.assert_array_equal(a.voxels, b.voxels)
        np.testing.assert_allclose(a.start_mm, b.start_mm)
    assert contest.load_candidates(contest.save_candidates(tmp_path / "b.npz", [])) == []


def test_run_step_scores_saves_and_reuses_inputs(tmp_path):
    case, known = prepared()
    inputs = contest.InputCache({"straight": case})
    step = tiny_step()
    table = contest.run_step(step, inputs, CFG, {"straight": known}, tmp_path)
    assert len(table) == 4
    assert (table.found == len(known)).all()
    assert len(inputs._built) == 2  # bone off and on; the ray does not change the input
    small = contest.InputCache({"straight": case}, max_variants=1)
    first = small.get("straight", CFG)
    small.get("straight", contest.with_settings(CFG, {"bone_blocker.enabled": True}))
    assert len(small._built) == 1
    assert small.get("straight", CFG) is not first  # rebuilt after being dropped
    saved = contest.load_step(step.name, "straight", tmp_path)
    assert list(saved) == list(table.setting)
    for (_, found), count in zip(saved.values(), table.candidates, strict=True):
        assert len(found) == count
    summary = contest.step_summary(table)
    assert list(summary.index) == list(table.setting)
    assert summary.loc["ray_mm 5, bone off", "found"] == len(known)


def test_picks_are_recorded_and_checked(tmp_path):
    path = tmp_path / "picks.yaml"
    path.write_text("picks: {}\nfinalists: []\n", encoding="utf-8")
    step = tiny_step()
    contest.record_pick(step, step.settings[1], "clean", path)
    contest.record_finalists(["oof", "wall_scan"], path)
    data = contest.load_picks(path)
    assert data["picks"][step.name]["settings"] == step.settings[1]
    assert data["finalists"] == ["oof", "wall_scan"]
    with pytest.raises(config.ConfigError):
        contest.record_pick(step, {"wall_scan.ray_mm": 4}, path=path)
    with pytest.raises(config.ConfigError):
        contest.record_finalists(["magic"], path)


def test_the_repositorys_picks_are_real_settings_of_their_steps():
    data = contest.load_picks()
    steps = {}
    for round_name in ("round1", "round2", "round3"):
        steps.update(contest.load_steps(round_name, CFG))
    ids = {name: {contest.setting_id(s) for s in step.settings} for name, step in steps.items()}
    for name, pick in data["picks"].items():
        assert contest.setting_id(pick["settings"]) in ids[name]
    assert set(data["finalists"]) <= set(METHODS)


# --------------------------------------------------------------------------- viewer


def test_surface_is_in_mm_around_the_voxels():
    case, _ = prepared()
    data = detect.build_input(case, CFG)
    voxels = np.argwhere(data.aorta)
    points, faces = viewer.unpack(viewer.surface(data, voxels))
    centres = data.to_mm(voxels)
    for axis in range(3):
        assert points[:, axis].min() == pytest.approx(centres[:, axis].min(), abs=1.0)
        assert points[:, axis].max() == pytest.approx(centres[:, axis].max(), abs=1.0)
    assert faces.max() < len(points)


def test_big_shapes_get_coarser_surfaces():
    case, _ = prepared()
    data = detect.build_input(case, CFG)
    block = np.argwhere(np.ones((60, 60, 60), bool))  # 216,000 voxels: step 3
    _, faces = viewer.unpack(viewer.surface(data, block))
    _, fine = viewer.unpack(viewer.surface(data, block[: viewer.COARSE_VOXELS // 2]))
    assert len(faces) < 6 * 2 * (60 / 3 + 1) ** 2 * 1.5  # about two triangles per face square
    assert len(fine) > 0


def test_a_branch_keeps_its_colour_across_panels():
    starts = [[np.zeros(3), np.array([30.0, 0, 0])], [np.array([30.5, 0, 0]), np.array([0, 9, 0])]]
    colour = viewer.same_place_colours(starts)
    assert colour[(0, 1)] == colour[(1, 0)]
    assert len({colour[(0, 0)], colour[(0, 1)], colour[(1, 1)]}) == 3


def test_pages_are_written_with_their_data(tmp_path):
    case, known = prepared()
    inputs = contest.InputCache({"straight": case})
    step = tiny_step()
    table = contest.run_step(step, inputs, CFG, {"straight": known}, tmp_path / "cache")
    index = contest.write_step_pages(
        step, inputs, CFG, tmp_path / "pages", table, table, tmp_path / "cache"
    )
    page = (index.parent / "straight.html").read_text(encoding="utf-8")
    assert (index.parent.parent / viewer.PLOTLY_FILE).stat().st_size > 1_000_000
    assert '<script src="../plotly.min.js">' in page
    data = json.loads(page.split("const DATA = ")[1].split(";\n")[0])
    assert [o["label"] for o in data["options"]] == list(table.setting)
    assert all(o["bone"] is None for o in data["options"][::2])  # bone off
    assert "straight.html" in index.read_text(encoding="utf-8")
