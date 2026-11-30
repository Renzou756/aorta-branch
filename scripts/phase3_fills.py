"""Run the fill comparison: synthetic scores, sweeps and case pictures.

    uv run python scripts/phase3_fills.py

Needs ``data/``. Writes to ``outputs/phase3/``. Synthetic aortas come from
``tests/phantoms.py``, the same ones the tests use.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import phantoms
from aorta_branch import io, phase3, preprocess
from aorta_branch.config import load_config, load_detect_config
from aorta_branch.detect import build_input

#: Cases shown in the sweeps: the fine group's lowest, median and highest contrast-to-noise,
#: and the two coarse cases with normal contrast (the same five as Phase 2's comparison),
#: plus the case where the width limit drops a large branch.
SWEEP_CASES = ("subject001", "subject005", "subject007", "subject015", "subject017", "subject025")
SPACINGS_MM = (0.8, 1.5)
NOISE_SD_HU = 20.0


def main() -> None:
    cfg = load_detect_config()
    sweeps = phase3.load_fill_sweeps()
    out = phase3.DEFAULT_OUTPUT_DIR

    inputs, known = {}, {}
    for spacing in SPACINGS_MM:
        for scene in phantoms.SCENES:
            phantom = phantoms.aorta_phantom(scene, spacing_mm=spacing, noise_sd_hu=NOISE_SD_HU)
            name = f"{scene} ({spacing} mm)"
            prepared = preprocess.prepare(phantom.image, phantom.mask, load_config(), name)
            inputs[name] = build_input(prepared, cfg)
            known[name] = [b.ostium_mm for b in phantom.branches]
    table = phase3.score_table(inputs, known, cfg.fills, sweeps)
    (out / "fills").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "fills" / "synthetic_scores.csv", index=False)
    total = table.groupby(["sweep", "method", "setting"], sort=False)
    print(total[["known", "found", "missed", "false"]].sum().to_string())

    cases = phase3.build_inputs(io.find_training_cases(), cfg)
    counts = phase3.count_table(cases, cfg.fills)
    counts.to_csv(out / "fills" / "case_counts.csv", index=False)
    print(counts.to_string())
    phase3.make_case_figures(cases, cfg.fills)
    phase3.make_sweep_figures({n: cases[n] for n in SWEEP_CASES}, cfg.fills, sweeps)


if __name__ == "__main__":
    main()
