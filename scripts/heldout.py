"""The one-time held-out test (docs/phase3_plan.md, section 19).

    uv run python scripts/heldout.py

Runs the frozen pipeline on the 5 annotated cases, scores it against the organisers' draft
annotations with the rules fixed in advance (:mod:`aorta_branch.evaluate`), and writes, under
``outputs/heldout/``: our predictions (``predictions/``), every pair (``pairs.csv``), per-case
and pooled numbers at 5 and 10 mm (``cases.csv``), the counts against the match distance
(``curve.csv`` and ``match_curve.png``) and the time and memory of a fresh run per case
(``timing.csv``). One 3D page per case, with the reference in red, goes to the disposable cache
(``data/processed/contest/viewer/heldout/``). The annotations themselves never leave ``data/``.

It refuses to run if ``outputs/heldout/`` already holds predictions: the test is run once.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

import pandas as pd
import SimpleITK as sitk

from aorta_branch import evaluate, io, pipeline, plotting, preprocess, viewer
from aorta_branch.phase3 import DEFAULT_OUTPUT_DIR

#: Where 3D pages and timings go (the disposable cache; the name is the contest's, kept so
#: pages already written stay where they are).
DEFAULT_CACHE_DIR = preprocess.DEFAULT_CACHE_DIR / "contest"

OUT = DEFAULT_OUTPUT_DIR.parent / "heldout"
PAGES = DEFAULT_CACHE_DIR / "viewer" / "heldout"
TIMING_CACHE = DEFAULT_CACHE_DIR / "heldout_timing"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--again", action="store_true", help="overwrite an earlier run (gives the same answers)"
    )
    args = parser.parse_args()
    if (OUT / "predictions").exists() and not args.again:
        print(f"{OUT} already holds the held-out run; pass --again to redo it.", file=sys.stderr)
        return 1

    cases = io.find_eval_cases(allow_held_out=True)
    scored: dict[str, tuple[list[evaluate.Prediction], list[evaluate.Reference]]] = {}
    labels: dict[str, sitk.Image] = {}
    pages = {}
    for case in cases:
        result = pipeline.run_files(case.image_path, case.mask_path, case.name)
        path = pipeline.write_json(result, OUT / "predictions" / f"{case.name}.json")
        ours = evaluate.predictions_from_dict(json.loads(path.read_text(encoding="utf-8")))
        folder = case.image_path.parent
        theirs = evaluate.load_references(folder / "annotations.json")
        labels[case.name] = io.load_image(folder / f"daughters{case.subject_id}_draft.nii.gz")
        scored[case.name] = (ours, theirs)
        viewer.write_branch_page(
            PAGES / f"{case.name}.html", f"{case.name}: our branches and the reference",
            result.data, result.branches, result.names(), {"all cases": "index.html"},
            f"<p class='info'>{len(ours)} branches of ours; {len(theirs)} in the draft "
            "reference (red).</p>",
            reference=theirs,
        )  # fmt: skip
        pages[f"{case.name}: {len(ours)} ours, {len(theirs)} reference"] = f"{case.name}.html"
        print(f"{case.name}: {len(ours)} ours, {len(theirs)} in the reference", flush=True)
    viewer.write_index(PAGES / "index.html", "Held-out cases: ours and the reference", pages)

    pairs = pd.DataFrame(
        [
            row
            for max_mm in (evaluate.MATCH_MM, evaluate.SECOND_MM)
            for name, (ours, theirs) in scored.items()
            for row in evaluate.score_case(name, ours, theirs, max_mm, labels[name])
        ]
    )
    pairs.round(3).to_csv(OUT / "pairs.csv", index=False)
    table = pd.concat(
        [
            evaluate.summary(pairs[pairs.match_mm == d]).assign(match_mm=d)
            for d in (evaluate.MATCH_MM, evaluate.SECOND_MM)
        ]
    )
    table.round(3).to_csv(OUT / "cases.csv", index=False)
    curve = evaluate.count_curve(scored)
    curve.round(3).to_csv(OUT / "curve.csv", index=False)
    plotting.plot_match_curve(curve, evaluate.MATCH_MM, evaluate.SECOND_MM, OUT / "match_curve.png")
    print(table.round(2).to_string(index=False))
    time_cases(cases)
    print(f"pages: {PAGES / 'index.html'}")
    return 0


def time_cases(cases: list[io.Case]) -> None:
    """A fresh process per case from the raw files; its answer must equal the scored one."""
    rows = []
    for case in cases:
        out = TIMING_CACHE / f"{case.name}.json"
        command = [sys.executable, "-m", "aorta_branch.pipeline", str(case.image_path),
                   str(case.mask_path), "--case-id", case.name, "--out", str(out)]  # fmt: skip
        done = subprocess.run(command, capture_output=True, text=True, check=True)
        line = done.stderr.strip().splitlines()[-1]
        seconds = float(re.search(r"in ([\d.]+) s", line).group(1))  # type: ignore[union-attr]
        memory = re.search(r"peak memory (\d+) MB", line)
        same = out.read_text(encoding="utf-8") == (
            OUT / "predictions" / f"{case.name}.json"
        ).read_text(encoding="utf-8")
        rows.append(
            {
                "case": case.name,
                "seconds": seconds,
                "peak_mb": memory and int(memory.group(1)),
                "same_answer": same,
            }
        )
        print(line, "(same answer)" if same else "(DIFFERENT ANSWER)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "timing.csv", index=False)


if __name__ == "__main__":
    raise SystemExit(main())
