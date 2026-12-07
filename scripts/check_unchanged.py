"""Check that the pipeline still gives byte-identical results on the 20 development scans.

Phase 3 froze the algorithm. This script runs the whole pipeline (preprocessing included,
fresh, without the cache) on every development case and compares each JSON, byte for byte,
with the committed ``outputs/phase3/finish/predictions/<case>.json``. It prints one line per
case and exits non-zero on any difference or missing file. Line endings are the one thing
not compared (git may turn LF into CRLF on checkout on Windows); every other byte is.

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


def json_text(result: pipeline.CaseResult) -> str:
    """Exactly what :func:`aorta_branch.pipeline.write_json` writes."""
    return json.dumps(pipeline.to_json(result), indent=2) + "\n"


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
        got = json_text(result).encode("utf-8")
        seconds = perf_counter() - t
        if not expected.exists():
            status, failures = "MISSING (no committed JSON)", failures + 1
        elif expected.read_bytes().replace(b"\r\n", b"\n") == got:
            status = "identical"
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
    print(f"OK: all {len(cases)} cases byte-identical ({mode}, {total:.0f} s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
