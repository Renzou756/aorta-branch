"""Cut ends on the real training scans, marked ``realdata`` (never run in CI)."""

from __future__ import annotations

import numpy as np
import pytest

from aorta_branch import config, io, phase3

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (io.DEFAULT_DATA_DIR / "train").is_dir(), reason="data/train not present"
    ),
]


def test_every_training_case_has_two_ends_and_a_block_outside_the_mask():
    inputs = phase3.build_inputs(
        io.find_training_cases(), config.load_detect_config(config.CONTEST_START_PATH)
    )
    assert len(inputs) == 20
    for data in inputs.values():
        a, b = data.ends.ends
        assert np.linalg.norm(a.centre_mm - b.centre_mm) > 30
        assert a.n_face_voxels > 50 and b.n_face_voxels > 50
        assert not (data.ends.blocked & data.aorta).any()
        assert not (data.allowed & data.aorta).any()
