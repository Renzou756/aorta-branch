"""The dashboard's image quality on the 20 development scans matches Phase 1, marked ``realdata``.

CI deselects these; run them locally with ``uv run pytest -m realdata``. Training files only.
"""

from __future__ import annotations

import pandas as pd
import pytest

from aorta_branch import io, phase1, quality

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (io.DEFAULT_DATA_DIR / "train").is_dir(), reason="data/train not present"
    ),
]
FLAGS = phase1.DEFAULT_OUTPUT_DIR / "flags.csv"
CASES = phase1.DEFAULT_OUTPUT_DIR / "cases.csv"


def test_every_scan_gets_its_phase1_numbers_and_warnings():
    cases = pd.read_csv(CASES).set_index("case")
    flags = pd.read_csv(FLAGS)
    fired = flags[flags.level.isin(["caution", "problem"])]
    weak = []
    for case in io.find_training_cases():
        image, mask = io.load_case(case)
        q = quality.check_scan(image, mask)
        for check in phase1.FLAG_CHECKS:  # the CSV keeps 6 significant figures
            assert q.metrics[check.column] == pytest.approx(
                cases.loc[case.name, check.column], rel=1e-5, abs=1e-9
            ), (case.name, check.column)
        expected = sorted(fired[fired.case == case.name].check)
        assert sorted(a.check for a in q.alerts) == expected, case.name
        if any(a.check == "Contrast-to-noise" for a in q.alerts):
            weak.append(case.subject_id)
    assert weak == [16, 18, 24]  # the weak-contrast scans (Phase 1, figure 6)
