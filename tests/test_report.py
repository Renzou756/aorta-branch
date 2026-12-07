"""The draft report and the downloads, on a synthetic aorta: they say what the JSON says."""

from __future__ import annotations

import csv
import io as _text_io
import json
import re
from functools import cache

import numpy as np
import pytest

import phantoms
from aorta_branch import dashboard, pipeline, report


@cache
def run() -> dashboard.Run:
    p = phantoms.aorta_phantom("straight", spacing_mm=0.8, noise_sd_hu=20.0)
    return dashboard.run_images(p.image, p.mask, "straight")


def row(direction, **extra):
    base = {
        "name": "Branch 3",
        "origin": "Right anterolateral wall",
        "z_mm": 123.46,
        "diameter_mm": 5.0,
        "direction": direction,
    }
    return base | extra


def test_a_branch_sentence_reads_as_the_plan_shows_it():
    sentence = report.branch_sentence(row((-0.9, 0.0, -0.4)))
    assert sentence == (
        "Branch 3 arises from the right anterolateral wall at z 123.5 mm, measures 5.00 mm "
        "and courses to the right, slightly inferiorly."
    )


@pytest.mark.parametrize(
    ("direction", "words"),
    [
        ((0.0, -1.0, 0.0), "anteriorly"),
        ((0.7, 0.0, 0.7), "to the left and superiorly"),
        ((0.0, 0.9, -0.3), "posteriorly, slightly inferiorly"),
    ],
)
def test_courses_become_adverbs(direction, words):
    assert report.course_phrase(direction) == words


def test_negative_heights_use_a_true_minus():
    assert "at z −12.0 mm" in report.branch_sentence(row((1, 0, 0), z_mm=-12.0))


@pytest.mark.parametrize(("n", "words"), [(2, "Both ends"), (1, "One end"), (0, "Neither end")])
def test_the_cut_end_sentence_counts_the_ends(n, words):
    assert report.cut_end_sentence(n).startswith(words)


def test_no_branches_says_so():
    assert report.report_sentences([], 2)[0] == "No branches were found."


def test_the_report_has_one_sentence_per_branch_matching_the_json():
    r = run()
    data = report.json_text(r.result)
    found = json.loads(data)["daughters"]
    rows = dashboard.finding_rows(r)
    sentences = report.report_sentences(rows, len(r.scene["cut_ends"]))
    assert len(sentences) == len(found) + 1 and len(found) > 0
    by_name = {d["instance_id"]: d for d in found}
    for sentence, rw in zip(sentences, rows, strict=False):
        d = by_name[rw["instance_id"]]
        z = float(re.search(r"at z (−?[\d.]+) mm", sentence).group(1).replace("−", "-"))
        size = float(re.search(r"measures ([\d.]+) mm", sentence).group(1))
        assert z == pytest.approx(d["ostium_xyz_mm"][2], abs=0.05)
        assert size == pytest.approx(2 * d["radius_mm"], abs=0.006)
        assert rw["name"] in sentence


def test_the_json_download_is_the_challenge_format():
    r = run()
    assert json.loads(report.json_text(r.result)) == pipeline.to_json(r.result)


def test_the_csv_download_has_one_row_per_branch_with_the_json_numbers():
    r = run()
    name, text, mime = dashboard.downloads(r)["CSV"]
    assert name == "straight_branches.csv" and mime == "text/csv"
    table = list(csv.DictReader(_text_io.StringIO(text)))
    assert list(table[0]) == list(report.CSV_COLUMNS)
    found = {d["instance_id"]: d for d in pipeline.to_json(r.result)["daughters"]}
    assert len(table) == len(found)
    for line in table:
        d = found[line["instance_id"]]
        ostium = [float(line[f"ostium_{k}_mm"]) for k in "xyz"]
        direction = [float(line[f"direction_{k}"]) for k in "xyz"]
        assert ostium == pytest.approx(d["ostium_xyz_mm"], abs=0.006)
        assert direction == pytest.approx(d["direction_xyz"], abs=6e-5)
        assert np.linalg.norm(direction) == pytest.approx(1, abs=1e-3)


def test_the_report_download_is_marked_a_draft_for_research():
    r = run()
    name, text, mime = dashboard.downloads(r)["Report"]
    assert name == "straight_report.txt" and mime == "text/plain"
    assert report.RUO in text and "not reviewed by a clinician" in text
    assert r.study_line in text and f"Image quality: {r.quality.label}" in text
    for sentence in report.report_sentences(dashboard.finding_rows(r), len(r.scene["cut_ends"])):
        assert sentence in text
