"""The bone blocker off and on: synthetic scores, what it blocks, and every method's pictures.

    uv run python scripts/phase3_bone.py

Needs ``data/``. Writes to ``outputs/phase3/bone_blocker/``. A preview at starting settings:
PR 6 compares properly.
"""

from __future__ import annotations

from phantom_inputs import phantom_inputs

from aorta_branch import io, phase3
from aorta_branch.config import CONTEST_START_PATH, load_detect_config


def main() -> None:
    settings = phase3.bone_settings(load_detect_config(CONTEST_START_PATH))
    out = phase3.DEFAULT_OUTPUT_DIR / "bone_blocker"
    out.mkdir(parents=True, exist_ok=True)

    synthetic = {label: phantom_inputs(cfg) for label, cfg in settings.items()}
    known = synthetic["off"][1]
    inputs = {label: pair[0] for label, pair in synthetic.items()}
    scores = phase3.bone_scores(inputs, known, settings)
    scores.to_csv(out / "synthetic_scores.csv", index=False)
    by = ["method", "bone_blocker"]
    print(scores.groupby(by, sort=False)[["known", "found", "missed", "false"]].sum())

    cases = io.find_training_cases()
    inputs = {label: phase3.build_inputs(cases, cfg) for label, cfg in settings.items()}
    counts = phase3.make_bone_outputs(inputs, settings)
    counts.to_csv(out / "case_counts.csv", index=False)
    normal = counts[~counts.stress_test]
    print(normal.groupby(by, sort=False)[["candidates", "candidate_ml"]].sum())


if __name__ == "__main__":
    main()
