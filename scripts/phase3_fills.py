"""Settings sweeps of the fills (preview; redone for every method in PR 6).

    uv run python scripts/phase3_fills.py

Needs ``data/``. Writes to ``outputs/phase3/fill_sweep/``.
"""

from __future__ import annotations

from phantom_inputs import phantom_inputs

from aorta_branch import io, phase3
from aorta_branch.config import load_detect_config

#: Cases shown in the sweeps: the fine group's lowest, median and highest contrast-to-noise,
#: and the two coarse cases with normal contrast (the same five as Phase 2's comparison),
#: plus the case where the width limit drops a large branch.
SWEEP_CASES = ("subject001", "subject005", "subject007", "subject015", "subject017", "subject025")


def main() -> None:
    cfg = load_detect_config()
    sweeps = phase3.load_fill_sweeps()
    out = phase3.DEFAULT_OUTPUT_DIR / "fill_sweep"
    out.mkdir(parents=True, exist_ok=True)
    table = phase3.score_table(*phantom_inputs(cfg), cfg, sweeps)
    table.to_csv(out / "synthetic_scores.csv", index=False)
    total = table.groupby(["sweep", "method", "setting"], sort=False)
    print(total[["known", "found", "missed", "false"]].sum().to_string())
    cases = phase3.build_inputs(io.find_training_cases(), cfg)
    phase3.make_sweep_figures({n: cases[n] for n in SWEEP_CASES}, cfg, sweeps)


if __name__ == "__main__":
    main()
