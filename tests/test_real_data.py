"""Checks against the real data folder, marked ``realdata``.

CI deselects these explicitly (``pytest -m "not realdata"``); run them locally
with ``uv run pytest -m realdata``. They are also skipped if ``data/`` is absent.

These read only training files, plus evaluation *image* files for the checksum
guard. They never open annotations.
"""

from __future__ import annotations

import pytest

from aorta_branch import io

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (io.DEFAULT_DATA_DIR / "train").is_dir(), reason="data/train not present"
    ),
]


def test_twenty_training_cases_and_no_held_out_overlap():
    cases = io.find_training_cases()  # runs the checksum guard
    ids = [c.subject_id for c in cases]
    assert ids == [n for n in range(1, 26) if n not in io.EXCLUDED_TRAINING_SUBJECTS]


def test_excluded_subjects_really_duplicate_eval():
    """The exclusion list is justified: each excluded subject matches its eval case."""
    train_dir = io.DEFAULT_DATA_DIR / "train"
    eval_dir = io.DEFAULT_DATA_DIR / "eval"
    if not eval_dir.is_dir():
        pytest.skip("data/eval not present")
    if not all((train_dir / f"subject{n:03d}").is_dir() for n in io.EXCLUDED_TRAINING_SUBJECTS):
        pytest.skip("duplicate training folders deleted; the guard still covers a re-download")
    excluded = [
        io.Case(
            n,
            io._find_nifti(train_dir / f"subject{n:03d}", f"orig{n}"),
            io._find_nifti(train_dir / f"subject{n:03d}", f"mask{n}"),
            "train",
        )
        for n in io.EXCLUDED_TRAINING_SUBJECTS
    ]
    with pytest.raises(io.HeldOutOverlapError):
        io.check_no_eval_overlap(excluded, eval_dir)
