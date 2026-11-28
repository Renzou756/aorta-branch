"""Phase 2 checks on the real training scans, marked ``realdata`` (never run in CI).

Run locally with ``uv run pytest -m realdata``. Skipped if ``data/train`` is absent.
They read only the 20 training cases (the loader excludes subjects 19-23) and
never open evaluation files or annotations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from aorta_branch import config, intensity, io, preprocess
from aorta_branch import mask as mask_ops

PHASE1_CASES_CSV = io.DEFAULT_DATA_DIR.parent / "outputs" / "phase1" / "cases.csv"

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (io.DEFAULT_DATA_DIR / "train").is_dir(), reason="data/train not present"
    ),
]


def _as_saved(value: float) -> float:
    """``value`` rounded the way Phase 1 wrote it to CSV (``float_format="%.6g"``)."""
    return float(f"{value:.6g}")


def test_levels_on_raw_inputs_match_phase1_exactly():
    """``measure_levels`` is the Phase 1 measurement, unchanged.

    Given the same inputs Phase 1 used (the raw image and raw mask, cropped with
    a 35 mm margin, no clean-up, no valid mask), every case must reproduce
    ``outputs/phase1/cases.csv`` exactly, up to the CSV's 6 significant figures.
    The clean-up's effect on the levels is a separate, information-only report.
    """
    phase1 = pd.read_csv(PHASE1_CASES_CSV).set_index("case")
    cases = io.find_training_cases()
    assert len(cases) == 20

    mismatches = []
    for case in cases:
        image, mask = io.load_case(case)
        img_c, msk_c = mask_ops.crop_to_mask(image, mask, 35.0)
        lv = intensity.measure_levels(
            sitk.GetArrayFromImage(img_c),
            sitk.GetArrayFromImage(msk_c),
            mask_ops.spacing_zyx(img_c),
        )
        row = phase1.loc[case.name]
        for ours, theirs in [
            ("blood_hu", "lumen_median_hu"),
            ("tissue_hu", "tissue_median_hu"),
            ("noise_sd_hu", "noise_sd_hu"),
            ("cnr", "cnr"),
        ]:
            if _as_saved(lv[ours]) != row[theirs]:
                mismatches.append(f"{case.name} {ours}: {lv[ours]!r} vs Phase 1 {row[theirs]!r}")
    assert mismatches == []


def test_prepare_case_runs_on_every_training_case(tmp_path):
    cfg = config.load_config()
    for case in io.find_training_cases():
        prepared = preprocess.prepare_case(
            case.image_path, case.mask_path, cfg, case.name, cache_dir=tmp_path
        )
        folder = tmp_path / case.name / cfg.hash
        assert sorted(p.name for p in folder.iterdir()) == sorted(
            [
                preprocess.IMAGE_FILE,
                preprocess.AORTA_MASK_FILE,
                preprocess.VALID_MASK_FILE,
                preprocess.REPORT_FILE,
            ]
        )
        out = prepared.image
        assert out.GetSpacing() == (0.75, 0.75, 0.75)
        assert out.GetDirection() == (1, 0, 0, 0, 1, 0, 0, 0, 1)
        values = sitk.GetArrayViewFromImage(out)
        assert values.min() >= -1024 and values.max() <= 3071
        assert np.isfinite(prepared.report.levels.cutoff_hu)
        assert sitk.GetArrayViewFromImage(prepared.aorta_mask).any()
