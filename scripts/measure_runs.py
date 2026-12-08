"""Measure the memory and run time of a full dashboard run on the 20 development scans.

Phase 4, PR 4 (docs/phase4_plan.md). The numbers set the app's size limits and the slow-scan
note. Each scan runs in its own fresh process (a process's peak memory never goes down), as the
app runs it: the upload's bytes held twice, the five steps, the page's HTML and the downloads
(:func:`aorta_branch.resources.measure_upload`).

- ``--cpus 2`` (default) keeps each run on 2 cores with every thread pool capped at 2, like
  Streamlit Community Cloud; ``--cpus 0`` leaves the laptop's cores free.
- ``--repeats`` runs each scan that many times; the summary takes the median of each number.
- Results are appended to ``runs.jsonl`` as they come, so a stopped run resumes where it
  left off. ``--figures`` only redraws the summary from that file.

It needs ``data/``, so it runs locally, never in CI::

    uv run python scripts/measure_runs.py                 # 2 cores, 2 repeats
    uv run python scripts/measure_runs.py --cpus 0 --repeats 1
    uv run python scripts/measure_runs.py --figures
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase4" / "measure"
MARKER = "MEASURED "
#: About 2.7 GB on Streamlit Community Cloud (the plan, section 4).
HOST_MB = 2.7 * 1024
PREDICTORS = [
    "upload_mb",
    "voxels_m",
    "voxels_resampled_m",
    "prepared_voxels_m",
    "aorta_ml",
    "noise_sd_hu",
    "cnr",
    "candidates",
]
SUMMARY = [
    "group",
    "size",
    "spacing_mm",
    *PREDICTORS,
    "branches",
    "seconds",
    "s_checked",
    "s_prepared",
    "s_found",
    "s_measured",
    "s_built",
    "s_page",
    "page_mb",
    "start_mb",
    "peak_mb",
    "sampled_peak_mb",
    "mb_checked",
    "mb_prepared",
    "mb_found",
    "mb_measured",
    "mb_built",
    "mb_page",
]


def one(ct: str, mask: str, cpus: int) -> int:
    """Child process: measure one scan and print its row on one line."""
    from aorta_branch import resources

    cores = resources.limit_cpus(cpus) if cpus > 0 else []
    row = resources.measure_upload(ct, mask)
    row["cores"] = len(cores)
    print(MARKER + json.dumps(row), flush=True)
    return 0


def measure(cpus: int, repeats: int, only: list[str] | None) -> Path:
    """Parent: run every case (or ``only``) ``repeats`` times, each in a fresh process."""
    from aorta_branch import io, resources

    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "runs.jsonl"
    done: dict[tuple[str, int], int] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            key = (r["case"], r["cpus"])
            done[key] = done.get(key, 0) + 1
    env = resources.thread_env(cpus) if cpus > 0 else None
    cases = [c for c in io.find_training_cases() if only is None or c.name in only]
    for case in cases:
        for repeat in range(done.get((case.name, cpus), 0), repeats):
            got = subprocess.run(
                [sys.executable, __file__, "--one", str(case.image_path), str(case.mask_path)]
                + ["--cpus", str(cpus)],
                capture_output=True,
                text=True,
                env=env,
            )
            rows = [ln for ln in got.stdout.splitlines() if ln.startswith(MARKER)]
            if got.returncode != 0 or not rows:
                print(f"{case.name}: failed\n{got.stderr[-2000:]}", file=sys.stderr)
                return log
            row = json.loads(rows[-1][len(MARKER) :])
            row |= {"case": case.name, "cpus": cpus, "repeat": repeat}
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"{case.name} (cpus {cpus or 'all'}, run {repeat + 1}): {row['seconds']:.1f} s, "
                f"peak {row['peak_mb']:.0f} MB",
                flush=True,
            )
    return log


def summarise(log: Path) -> None:
    """Median per case and core setting → ``runs.csv``; correlations and figures."""
    from aorta_branch import plotting, resources

    raw = pd.read_json(log, lines=True)
    raw["group"] = [
        "coarse (1.5 mm iso)" if float(s.split(" x ")[2]) >= 1.4 else "fine (0.8 mm slices)"
        for s in raw["spacing_mm"]
    ]
    numbers = [c for c in SUMMARY if c not in ("group", "size", "spacing_mm")]
    for cpus, part in raw.groupby("cpus"):
        tag = f"cpus{cpus}" if cpus else "cpusall"
        first = part.groupby("case")[["group", "size", "spacing_mm"]].first()
        median = part.groupby("case")[numbers].median()
        spread = part.groupby("case")["seconds"].agg(lambda s: s.max() - s.min())
        runs = first.join(median).assign(seconds_spread=spread).reset_index()
        runs.to_csv(OUT / f"runs_{tag}.csv", index=False, float_format="%.4g")
        rho = resources.spearman(runs, ["peak_mb", "seconds"], PREDICTORS)
        rho.to_csv(OUT / f"spearman_{tag}.csv", float_format="%.3f")
        plotting.plot_run_scatter(
            runs,
            "peak_mb",
            PREDICTORS,
            rho["peak_mb"].to_dict(),
            HOST_MB,
            OUT / f"memory_{tag}.png",
        )
        plotting.plot_run_scatter(
            runs,
            "seconds",
            PREDICTORS,
            rho["seconds"].to_dict(),
            None,
            OUT / f"time_{tag}.png",
        )
        heaviest = part.loc[part["peak_mb"].idxmax()]
        plotting.plot_memory_trace(
            heaviest["trace"],
            heaviest["trace_marks"],
            f"{heaviest['case']}: memory during one run ({tag})",
            HOST_MB,
            OUT / f"trace_{heaviest['case']}_{tag}.png",
        )
        print(f"\n{tag}: {len(runs)} cases, {OUT}")
        print(
            runs[
                [
                    "case",
                    "upload_mb",
                    "voxels_m",
                    "voxels_resampled_m",
                    "prepared_voxels_m",
                    "noise_sd_hu",
                    "candidates",
                    "seconds",
                    "peak_mb",
                ]
            ].to_string(index=False)
        )
        print(rho.round(2).to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--one", nargs=2, metavar=("CT", "MASK"), help=argparse.SUPPRESS)
    parser.add_argument("--cpus", type=int, default=2, help="cores per run (0: all)")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--case", action="append", help="only this case (repeatable)")
    parser.add_argument("--figures", action="store_true", help="only redraw the summary")
    args = parser.parse_args(argv)
    if args.one:
        return one(*args.one, args.cpus)
    log = OUT / "runs.jsonl" if args.figures else measure(args.cpus, args.repeats, args.case)
    summarise(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
