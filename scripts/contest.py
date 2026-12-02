"""Run one round of the settings contest and write its viewer pages.

    uv run python scripts/contest.py round1 --demo   # synthetic aortas only (no data/ needed)
    uv run python scripts/contest.py round1          # synthetic scores, then the training scans

Scores go to ``outputs/phase3/contest/<round>/`` (committed). Candidates, viewer pages and the
demo's scores go to the disposable cache ``data/processed/contest/`` (gitignored). Open
``index.html`` in each step's folder under ``viewer/<round>/`` there. Never run on held-out cases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phantom_inputs import phantom_prepared

from aorta_branch import contest, io, phase2, phase3
from aorta_branch.config import load_config, load_detect_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("round", help="a round in configs/contest.yaml, e.g. round1")
    parser.add_argument("--demo", action="store_true", help="synthetic aortas only")
    parser.add_argument("--steps", nargs="*", help="only these steps (e.g. oof wall_scan)")
    args = parser.parse_args()

    base = load_detect_config()
    steps = contest.load_steps(args.round, base)
    if args.steps:
        steps = {k: v for k, v in steps.items() if k.rsplit("/", 1)[-1] in args.steps}
    cache = contest.DEFAULT_CACHE_DIR / ("demo" if args.demo else "")
    pages = cache / "viewer" / args.round
    if args.demo:  # nothing from the demo is committed
        scores = cache / "scores"
    else:
        scores = Path(phase3.DEFAULT_OUTPUT_DIR) / "contest" / args.round
    scores.mkdir(parents=True, exist_ok=True)

    prepared, known = phantom_prepared()
    synthetic = contest.InputCache(prepared)
    real = None
    if not args.demo:
        cases = phase2.prepare_all(io.find_training_cases(), load_config())
        real = contest.InputCache(cases)

    for name, step in steps.items():
        file = name.replace("/", "_")
        fake = contest.run_step(step, synthetic, base, known, cache, progress=print)
        fake.to_csv(scores / f"{file}_synthetic.csv", index=False)
        print(contest.step_summary(fake).to_string())
        if real is None:
            index = contest.write_step_pages(step, synthetic, base, pages, fake, fake, cache)
        else:
            table = contest.run_step(step, real, base, None, cache, progress=print)
            table.to_csv(scores / f"{file}_scans.csv", index=False)
            index = contest.write_step_pages(step, real, base, pages, table, fake, cache)
        print("pages:", index)


if __name__ == "__main__":
    main()
