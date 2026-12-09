"""The clean-machine check CI runs after a plain install (docs/phase5_plan.md, section 8).

Two steps, with the README's run command, word for word, in between:

    python scripts/clean_machine.py write DIR    # writes DIR/CT.nii.gz and DIR/MASK.nii.gz
    cd DIR && aorta-branch CT.nii.gz MASK.nii.gz --out result.json
    python scripts/clean_machine.py check DIR/result.json

``check`` fails unless the file has every field the challenge requires, every known branch
of the synthetic aorta was found near its ostium, and nothing else was (the mask's two flat
cut ends are not branches). Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from aorta_branch import phantoms, pipeline

#: The synthetic aorta: four branches straight out, at the development scans' finer spacing.
SCENE = "straight"
SPACING_MM = 0.8
NOISE_SD_HU = 20.0

#: How close a found ostium must be to a known one (the held-out test's pairing distance).
MATCH_MM = 5.0


def _phantom() -> phantoms.AortaPhantom:
    return phantoms.aorta_phantom(SCENE, spacing_mm=SPACING_MM, noise_sd_hu=NOISE_SD_HU)


def write(folder: Path) -> None:
    phantom = _phantom()
    phantoms.write_image(phantom.image, folder / "CT.nii.gz")  # the README's file names
    phantoms.write_image(phantom.mask, folder / "MASK.nii.gz")
    print(f"Wrote a synthetic aorta with {len(phantom.branches)} branches to {folder}")


def check(result_path: Path) -> list[str]:
    data = json.loads(result_path.read_text(encoding="utf-8"))
    problems = pipeline.json_problems(data)
    if problems:
        return problems
    found = [np.asarray(d["ostium_xyz_mm"]) for d in data["daughters"]]
    known = _phantom().branches
    for b in known:
        if not any(np.linalg.norm(f - b.ostium_mm) <= MATCH_MM for f in found):
            problems.append(f"no branch found within {MATCH_MM} mm of {b.ostium_mm.round(1)}")
    if len(found) != len(known):
        problems.append(f"{len(found)} branches found, {len(known)} drawn")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("write", help="write the synthetic CT and mask").add_argument(
        "folder", type=Path
    )
    steps.add_parser("check", help="check the pipeline's JSON").add_argument("result", type=Path)
    args = parser.parse_args(argv)
    if args.step == "write":
        write(args.folder)
        return 0
    problems = check(args.result)
    for p in problems:
        print(f"::error::{p}")
    if not problems:
        print(f"OK: {args.result} has every required field and every known branch")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
