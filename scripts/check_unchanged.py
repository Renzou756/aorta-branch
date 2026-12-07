"""Check that the pipeline still gives byte-identical results on the 20 development scans.

Phase 3 froze the algorithm. This script runs the whole pipeline (preprocessing included,
fresh, without the cache) on every development case and compares each JSON, byte for byte,
with the committed ``outputs/phase3/finish/predictions/<case>.json``. It prints one line per
case and exits non-zero on any difference or missing file. Line endings are the one thing
not compared (git may turn LF into CRLF on checkout on Windows); every other byte is.

One known exception (the user's decision, Phase 4): the committed files were made through the
Phase 2 cache, which stores the preprocessed grid's origin in float32 (NIfTI). That moves the
origin by 0.00002 mm, and one coordinate of subject 4 sits on a rounding boundary, so a fresh
run writes 1602.5 where the committed file has 1602.49. :data:`KNOWN_FRESH_DIFFERENCES` lists
it; the fresh check accepts exactly that change and nothing else. ``--cached`` needs no
exception.

It needs ``data/``, so it runs locally, never in CI. Every Phase 4 pull request reports it::

    uv run python scripts/check_unchanged.py
    uv run python scripts/check_unchanged.py --cached   # faster: reuse the Phase 2 cache
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from aorta_branch import io, pipeline

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "outputs" / "phase3" / "finish" / "predictions"
#: Line changes a fresh run makes, per case: (committed line, fresh line), each exact.
KNOWN_FRESH_DIFFERENCES: dict[str, list[tuple[str, str]]] = {
    "subject004": [("        1602.49\n", "        1602.5\n")],
}


def json_text(result: pipeline.CaseResult) -> str:
    """Exactly what :func:`aorta_branch.pipeline.write_json` writes."""
    return json.dumps(pipeline.to_json(result), indent=2) + "\n"


def matches(committed: str, got: str, allowed: list[tuple[str, str]]) -> bool:
    """Whether ``got`` equals ``committed`` after each allowed line change (each must happen,
    exactly once)."""
    for old, new in allowed:
        if committed.count(old) != 1:
            return False
        committed = committed.replace(old, new)
    return committed == got


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cached",
        action="store_true",
        help="read preprocessing from the Phase 2 cache (checks detection and the finish only)",
    )
    args = parser.parse_args(argv)

    cases = io.find_training_cases()
    failures = 0
    start = perf_counter()
    for case in cases:
        expected = EXPECTED / f"{case.name}.json"
        t = perf_counter()
        result = pipeline.run_files(
            case.image_path, case.mask_path, case.name, use_cache=args.cached
        )
        got = json_text(result)
        seconds = perf_counter() - t
        allowed = [] if args.cached else KNOWN_FRESH_DIFFERENCES.get(case.name, [])
        if not expected.exists():
            status, failures = "MISSING (no committed JSON)", failures + 1
        else:
            committed = expected.read_bytes().decode("utf-8").replace("\r\n", "\n")
            if committed == got:
                status = "identical"
            elif allowed and matches(committed, got, allowed):
                status = "identical except the known rounding change (see the script's notes)"
            else:
                status, failures = "DIFFERENT", failures + 1
        print(
            f"{case.name}  {status}  ({len(result.branches)} branches, {seconds:.1f} s)", flush=True
        )
    mode = "cached preprocessing" if args.cached else "fresh preprocessing"
    total = perf_counter() - start
    if failures:
        print(f"FAILED: {failures} of {len(cases)} cases differ ({mode}, {total:.0f} s).")
        return 1
    print(f"OK: all {len(cases)} cases match ({mode}, {total:.0f} s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
