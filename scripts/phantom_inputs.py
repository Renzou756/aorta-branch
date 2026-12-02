"""The synthetic aortas of ``tests/phantoms.py``, prepared as detection inputs (for scripts)."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from aorta_branch import preprocess
from aorta_branch.config import DetectConfig, load_config
from aorta_branch.detect import DetectInput, build_input
from aorta_branch.preprocess import PreparedCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import phantoms  # noqa: E402

SPACINGS_MM = (0.8, 1.5)
NOISE_SD_HU = 20.0


def phantom_prepared(
    scenes: Iterable[str] = tuple(phantoms.SCENES),
) -> tuple[dict[str, PreparedCase], dict[str, np.ndarray]]:
    """Preprocessed synthetic aortas and their known ostia (mm), keyed by scene and voxel size."""
    prepared, known = {}, {}
    for spacing in SPACINGS_MM:
        for scene in scenes:
            phantom = phantoms.aorta_phantom(scene, spacing_mm=spacing, noise_sd_hu=NOISE_SD_HU)
            name = f"{scene} ({spacing} mm)"
            prepared[name] = preprocess.prepare(phantom.image, phantom.mask, load_config(), name)
            known[name] = np.array([b.ostium_mm for b in phantom.branches])
    return prepared, known


def phantom_inputs(cfg: DetectConfig) -> tuple[dict[str, DetectInput], dict[str, np.ndarray]]:
    """Inputs and known ostia (mm), keyed by scene and voxel size."""
    prepared, known = phantom_prepared()
    return {name: build_input(case, cfg) for name, case in prepared.items()}, known
