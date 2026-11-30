"""The synthetic aortas of ``tests/phantoms.py``, prepared as detection inputs (for scripts)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from aorta_branch import preprocess
from aorta_branch.config import DetectConfig, load_config
from aorta_branch.detect import DetectInput, build_input

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import phantoms  # noqa: E402

SPACINGS_MM = (0.8, 1.5)
NOISE_SD_HU = 20.0


def phantom_inputs(cfg: DetectConfig) -> tuple[dict[str, DetectInput], dict[str, np.ndarray]]:
    """Inputs and known ostia (mm), keyed by scene and voxel size."""
    inputs, known = {}, {}
    for spacing in SPACINGS_MM:
        for scene in phantoms.SCENES:
            phantom = phantoms.aorta_phantom(scene, spacing_mm=spacing, noise_sd_hu=NOISE_SD_HU)
            name = f"{scene} ({spacing} mm)"
            prepared = preprocess.prepare(phantom.image, phantom.mask, load_config(), name)
            inputs[name] = build_input(prepared, cfg)
            known[name] = np.array([b.ostium_mm for b in phantom.branches])
    return inputs, known
