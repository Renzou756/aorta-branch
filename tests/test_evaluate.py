"""Tests for the held-out scoring (evaluate.py), on hand-made points and synthetic aortas only."""

from __future__ import annotations

import json
import math
from functools import cache

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

import phantoms
from aorta_branch import config, evaluate, pipeline, preprocess, viewer

PRE = config.load_config()
CFG = config.load_detect_config()


def ref(n, ostium, direction=(1, 0, 0), radius=2.0, seed=None):
    ostium = np.asarray(ostium, dtype=float)
    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    return evaluate.Reference(
        instance_id=f"branch_{n:03d}",
        label=n,
        ostium_mm=ostium,
        seed_mm=ostium + 5 * d if seed is None else np.asarray(seed, dtype=float),
        direction=d,
        radius_mm=radius,
    )


def pred(n, ostium, direction=(1, 0, 0), radius=2.0):
    ostium = np.asarray(ostium, dtype=float)
    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    return evaluate.Prediction(f"branch_{n:03d}", ostium, ostium + 5 * d, d, radius)


# --------------------------------------------------------------------------- pairing


def test_pairs_are_one_to_one_closest_first():
    ours = [np.array([0.0, 0, 0]), np.array([1.0, 0, 0])]
    theirs = [np.array([0.9, 0, 0])]
    assert evaluate.pair(ours, theirs, 5) == [(1, 0, pytest.approx(0.1))]


def test_nothing_pairs_beyond_the_match_distance():
    assert evaluate.pair([np.zeros(3)], [np.array([5.01, 0, 0])], 5) == []
    assert evaluate.pair([np.zeros(3)], [np.array([5.0, 0, 0])], 5)[0][:2] == (0, 0)


def test_a_duplicate_counts_as_not_in_the_reference():
    rows = evaluate.score_case("c", [pred(1, (0, 0, 0)), pred(2, (0.5, 0, 0))], [ref(1, (0, 0, 0))])
    c = evaluate.counts(rows)
    assert (c["matched"], c["not_in_reference"], c["missed"]) == (1, 1, 0)


def test_counts_precision_recall_and_f1():
    ours = [pred(1, (0, 0, 0)), pred(2, (50, 0, 0)), pred(3, (100, 0, 0))]
    theirs = [ref(1, (1, 0, 0)), ref(2, (51, 0, 0)), ref(3, (200, 0, 0)), ref(4, (300, 0, 0))]
    c = evaluate.counts(evaluate.score_case("c", ours, theirs))
    assert (c["matched"], c["not_in_reference"], c["missed"]) == (2, 1, 2)
    assert c["precision"] == pytest.approx(2 / 3)
    assert c["recall"] == pytest.approx(2 / 4)
    assert c["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 2))


def test_empty_cases_give_nan_not_errors():
    c = evaluate.counts(evaluate.score_case("c", [], []))
    assert c["matched"] == 0 and math.isnan(c["precision"]) and math.isnan(c["f1"])
    c = evaluate.counts(evaluate.score_case("c", [], [ref(1, (0, 0, 0))]))
    assert c["recall"] == 0 and math.isnan(c["precision"])


def test_pair_measurements():
    theirs = [ref(1, (0, 0, 0), direction=(1, 0, 0), radius=2.0)]
    ours = [pred(1, (3, 4, 0), direction=(1, 1, 0), radius=2.5)]
    (row,) = evaluate.score_case("c", ours, theirs)
    assert row["status"] == evaluate.MATCHED and row["reference"] == "branch_001"
    assert row["ostium_error_mm"] == pytest.approx(5.0)
    assert row["angle_deg"] == pytest.approx(45.0)
    assert row["radius_diff_mm"] == pytest.approx(0.5)
    assert row["seed_inside"] is None  # no label image given


def test_a_reference_without_a_radius_is_left_out_of_the_radius_numbers():
    theirs = [ref(1, (0, 0, 0), radius=None), ref(2, (50, 0, 0), radius=2.0)]
    ours = [pred(1, (0, 0, 0)), pred(2, (50, 0, 0), radius=3.0)]
    table = pd.DataFrame(evaluate.score_case("c", ours, theirs))
    (row,) = evaluate.summary(table).query("case == 'all'").to_dict("records")
    assert row["radius_unresolved"] == 1
    assert row["radius_diff_median_mm"] == pytest.approx(1.0)


def test_the_count_curve_never_loses_matches_as_the_distance_grows():
    theirs = [ref(n, (20.0 * n, 0, 0)) for n in range(1, 6)]
    ours = [pred(n, (20.0 * n + n, 0, 0)) for n in range(1, 6)]  # 1, 2, ... 5 mm off
    curve = evaluate.count_curve({"c": (ours, theirs)})
    assert list(curve.matched) == sorted(curve.matched)
    assert curve.set_index("match_mm").matched[3.0] == 3
    assert curve.set_index("match_mm").matched[5.0] == 5


def test_reading_annotations_and_predictions():
    data = {
        "daughters": [
            {
                "instance_id": "branch_001",
                "label_value": 1,
                "ostium_xyz_mm": [1, 2, 3],
                "seed_xyz_mm": [6, 2, 3],
                "direction_xyz": [2, 0, 0],
                "radius_mm": None,
                "other": "ignored",
            }
        ]
    }
    (r,) = evaluate.references_from_dict(data)
    assert r.radius_mm is None and np.allclose(r.direction, [1, 0, 0]) and r.label == 1
    with pytest.raises(ValueError):
        bad = {**data["daughters"][0], "direction_xyz": [0, 0, 0]}
        evaluate.references_from_dict({"daughters": [bad]})


# --------------------------------------------------------------------------- synthetic aortas


@cache
def scene(name="straight", spacing_mm=1.5):
    """The pipeline's answer on a synthetic aorta, and a reference made from its known branches,
    with a label image of each branch's first 10 mm."""
    phantom = phantoms.aorta_phantom(name, spacing_mm=spacing_mm, noise_sd_hu=20.0)
    prepared = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    result = pipeline.find_branches(prepared, CFG)
    labels = sitk.Image(phantom.mask.GetSize(), sitk.sitkUInt8)
    labels.CopyInformation(phantom.mask)
    theirs = []
    for n, k in enumerate(phantom.branches, start=1):
        end = k.ostium_mm + 10 * k.direction
        labels = phantoms.add_cylinder(labels, k.ostium_mm, end, k.radius_mm, n)
        theirs.append(ref(n, k.ostium_mm, k.direction, k.radius_mm))
    ours = evaluate.predictions_from_dict(json.loads(json.dumps(pipeline.to_json(result))))
    return result, ours, theirs, sitk.Cast(labels, sitk.sitkUInt8)


def test_the_pipeline_scores_fully_on_a_synthetic_aorta():
    _, ours, theirs, labels = scene()
    rows = evaluate.score_case("straight", ours, theirs, evaluate.MATCH_MM, labels)
    c = evaluate.counts(rows)
    assert c["matched"] == len(theirs) and c["not_in_reference"] == 0 and c["missed"] == 0
    assert all(r["seed_inside"] for r in rows)
    assert all(r["angle_deg"] < 15 and r["ostium_error_mm"] < 2.5 for r in rows)


def test_label_at_reads_the_nearest_voxel_and_zero_outside():
    _, _, theirs, labels = scene()
    assert evaluate.label_at(labels, theirs[0].seed_mm) == theirs[0].label
    assert evaluate.label_at(labels, np.array([1e5, 0, 0])) == 0


def test_a_moved_reference_is_missed_and_ours_is_not_in_it():
    _, ours, theirs, _ = scene()
    moved = [ref(r.label, r.ostium_mm + [0, 0, 30], r.direction) for r in theirs]
    c = evaluate.counts(evaluate.score_case("straight", ours, moved))
    assert c["matched"] == 0 and c["missed"] == len(theirs) == c["not_in_reference"]


def test_the_page_draws_the_reference(tmp_path):
    result, _, theirs, _ = scene()
    path = viewer.write_branch_page(
        tmp_path / "pages" / "s.html", "s", result.data, result.branches, result.names(),
        reference=theirs,
    )  # fmt: skip
    data = json.loads(path.read_text(encoding="utf-8").split("const DATA = ")[1].split(";\n")[0])
    assert [r["name"] for r in data["reference"]] == [r.instance_id for r in theirs]
