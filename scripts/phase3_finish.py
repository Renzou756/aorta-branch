"""Run the whole pipeline on every training scan (PR 7): JSON answers, tables and branch pages.

    uv run python scripts/phase3_finish.py            # all 20 training scans
    uv run python scripts/phase3_finish.py --timing 3 # also time 3 scans end to end, no cache

Writes, under ``outputs/phase3/finish/``: one JSON file per scan in ``predictions/`` (the
challenge's format), ``branches.csv`` (every candidate's measurements, kept and dropped),
``cases.csv`` (counts per scan) and, with ``--timing``, ``timing.csv``. Branch pages go to the
disposable cache, ``data/processed/contest/viewer/finish/``.

Preprocessing comes from the Phase 2 cache, so the per-scan seconds in ``cases.csv`` cover
detection and the finish only; ``--timing`` runs fresh processes on the raw files instead.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from time import perf_counter

import pandas as pd

from aorta_branch import io, phase2, pipeline, viewer
from aorta_branch.config import load_config
from aorta_branch.contest import DEFAULT_CACHE_DIR
from aorta_branch.phase3 import DEFAULT_OUTPUT_DIR, LOW_CONTRAST_CNR

OUT = DEFAULT_OUTPUT_DIR / "finish"
PAGES = DEFAULT_CACHE_DIR / "viewer" / "finish"
#: The volume floor from round 1 (plan, section 14): a candidate smaller than this is a speck.
FLOOR_UL = 8.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timing", type=int, default=0, help="time this many scans end to end")
    args = parser.parse_args()

    cases = io.find_training_cases()
    method, cfg = pipeline.final_config()
    prepared = phase2.prepare_all(cases, load_config(), verbose=True)
    rows, counts, results = [], [], {}
    for name, case in prepared.items():
        start = perf_counter()
        result = pipeline.find_branches(case, method, cfg)
        seconds = perf_counter() - start
        results[name] = result
        pipeline.write_json(result, OUT / "predictions" / f"{name}.json")
        table = pd.DataFrame(pipeline.branch_rows(result))
        rows.append(table)
        kept = table[table.kept] if len(table) else table
        counts.append(
            {
                "case": name,
                "low_contrast": result.data.levels.cnr < LOW_CONTRAST_CNR,
                "candidates": len(result.candidates),
                "kept": len(result.branches),
                "dropped_short": int((table.dropped == "short").sum()) if len(table) else 0,
                "dropped_narrow": int((table.dropped == "narrow").sum()) if len(table) else 0,
                "kept_under_floor": int((kept.volume_ul < FLOOR_UL).sum()) if len(kept) else 0,
                "seconds": round(seconds, 1),
            }
        )
        print(f"{name}: {len(result.branches)} kept of {len(result.candidates)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).round(3).to_csv(OUT / "branches.csv", index=False)
    summary = pd.DataFrame(counts)
    summary.to_csv(OUT / "cases.csv", index=False)
    print(summary.to_string(index=False))
    write_pages(results)
    if args.timing:
        time_cases(cases[:: max(1, len(cases) // args.timing)][: args.timing])
    return 0


def write_pages(results: dict[str, pipeline.CaseResult]) -> None:
    names = list(results)
    pages = {}
    for n, name in enumerate(names):
        r = results[name]
        links = {"all scans": "index.html"}
        if n > 0:
            links["previous"] = f"{names[n - 1]}.html"
        if n < len(names) - 1:
            links["next"] = f"{names[n + 1]}.html"
        stress = " (low-contrast stress test)" if r.data.levels.cnr < LOW_CONTRAST_CNR else ""
        intro = (
            f"<p class='info'>{len(r.branches)} branches kept of {len(r.candidates)} "
            f"candidates{stress}.</p>"
        )
        viewer.write_branch_page(
            PAGES / f"{name}.html", f"{name}: branches", r.data, r.branches, r.names(), links,
            intro,
        )  # fmt: skip
        pages[f"{name}: {len(r.branches)} branches{stress}"] = f"{name}.html"
    viewer.write_index(PAGES / "index.html", "The finished pipeline: branches per scan", pages)
    print(f"pages: {PAGES / 'index.html'}")


def time_cases(cases: list[io.Case]) -> None:
    """Run the pipeline from the raw files in a fresh process per scan, as a user would.

    The JSON files go to the cache: they repeat ``predictions/``.
    """
    rows = []
    for case in cases:
        out = DEFAULT_CACHE_DIR / "timing" / f"{case.name}.json"
        command = [sys.executable, "-m", "aorta_branch.pipeline", str(case.image_path),
                   str(case.mask_path), "--case-id", case.name, "--out", str(out)]  # fmt: skip
        done = subprocess.run(command, capture_output=True, text=True, check=True)
        line = done.stderr.strip().splitlines()[-1]
        seconds = float(re.search(r"in ([\d.]+) s", line).group(1))  # type: ignore[union-attr]
        memory = re.search(r"peak memory (\d+) MB", line)
        rows.append(
            {"case": case.name, "seconds": seconds, "peak_mb": memory and int(memory.group(1))}
        )
        print(line, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "timing.csv", index=False)


if __name__ == "__main__":
    raise SystemExit(main())
