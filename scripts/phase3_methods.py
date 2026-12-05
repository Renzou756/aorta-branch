"""Every method at its starting settings: synthetic scores, case pictures and times.

    uv run python scripts/phase3_methods.py

Needs ``data/``. Writes to ``outputs/phase3/methods/``.
"""

from __future__ import annotations

from phantom_inputs import phantom_inputs

from aorta_branch import io, phase3
from aorta_branch.config import CONTEST_START_PATH, load_detect_config


def main() -> None:
    cfg = load_detect_config(CONTEST_START_PATH)
    out = phase3.DEFAULT_OUTPUT_DIR / "methods"
    out.mkdir(parents=True, exist_ok=True)
    scores = phase3.method_scores(*phantom_inputs(cfg), cfg)
    scores.to_csv(out / "synthetic_scores.csv", index=False)
    print(scores.groupby("method", sort=False)[["known", "found", "missed", "false"]].sum())
    print(scores[(scores.missed > 0) | (scores.false > 0)].to_string())
    cases = phase3.build_inputs(io.find_training_cases(), cfg)
    counts = phase3.count_table(cases, cfg)
    counts.to_csv(out / "case_counts.csv", index=False)
    print(counts.to_string())
    phase3.make_case_figures(cases, cfg)


if __name__ == "__main__":
    main()
