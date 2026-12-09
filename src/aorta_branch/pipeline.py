"""The whole pipeline: a CT and its aorta mask in, the aorta's branches out.

    preprocessing (Phase 2, frozen) -> detection input (cut ends, bone blocker)
    -> OOF (the contest's winner) -> the finish (trace, measure, size rules) -> named branches

The answer is written in the challenge's JSON format, one file per case. Run it on one scan:

    uv run python -m aorta_branch.pipeline CT.nii.gz MASK.nii.gz --out result.json

Settings: ``configs/detect.yaml``, frozen (version 2): OOF's settings, the user's pick in the
contest, all in that one file.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import SimpleITK as sitk

from aorta_branch import io, preprocess, resources
from aorta_branch.config import DetectConfig, load_config, load_detect_config
from aorta_branch.detect import Candidate, DetectInput, build_input
from aorta_branch.finish import Branch, finish
from aorta_branch.kernels import oof
from aorta_branch.preprocess import PreparedCase

#: Decimal places in the JSON file.
MM_DECIMALS = 2
DIRECTION_DECIMALS = 4


@dataclass(frozen=True)
class CaseResult:
    """Everything one case gives: the input, the raw candidates, and the branches."""

    case_id: str
    data: DetectInput
    candidates: list[Candidate]
    branches: list[Branch]  # kept, in the order of their names (branch_001 first)
    dropped: list[Branch]

    def names(self) -> list[str]:
        return [f"branch_{n:03d}" for n in range(1, len(self.branches) + 1)]


#: Stages :func:`find_branches` reports to its ``progress`` callback, in order.
FOUND = "found"  # OOF has found its candidates
MEASURED = "measured"  # the finish has traced and measured them


def find_branches(
    prepared: PreparedCase,
    cfg: DetectConfig,
    progress: Callable[[str], None] | None = None,
) -> CaseResult:
    """Run detection (OOF) and the finish on a preprocessed case.

    ``progress``, if given, is called with :data:`FOUND` and then :data:`MEASURED` as each stage
    ends (the dashboard ticks its steps with it). It only reports; results are the same with or
    without it.
    """
    data = build_input(prepared, cfg)
    candidates = oof(data, cfg)
    if progress is not None:
        progress(FOUND)
    measured = finish(data, candidates, cfg.finish)
    if progress is not None:
        progress(MEASURED)
    kept = [b for b in measured if b.dropped is None]
    # Named from head to foot (physical z falls towards the feet in SimpleITK's frame).
    kept.sort(key=lambda b: -float(b.ostium_mm[2]))
    return CaseResult(
        case_id=prepared.case_id,
        data=data,
        candidates=candidates,
        branches=kept,
        dropped=[b for b in measured if b.dropped is not None],
    )


def run_images(
    image: sitk.Image,
    mask: sitk.Image,
    case_id: str,
    cfg: DetectConfig | None = None,
) -> CaseResult:
    """The whole pipeline on a CT and mask already in memory (default: the frozen settings)."""
    cfg = cfg or load_detect_config()
    prepared = preprocess.prepare(image, mask, load_config(), case_id)
    return find_branches(prepared, cfg)


def run_files(
    image_path: Path | str,
    mask_path: Path | str,
    case_id: str | None = None,
    use_cache: bool = False,
) -> CaseResult:
    """The whole pipeline on a CT and mask on disk.

    With ``use_cache``, preprocessing is read from (or written to) the Phase 2 cache.
    """
    cfg = load_detect_config()
    case_id = case_id or _case_name(Path(image_path))
    if use_cache:
        prepared = preprocess.prepare_case(image_path, mask_path, load_config(), case_id)
        return find_branches(prepared, cfg)
    image, mask = io.load_image(image_path), io.load_image(mask_path)
    return run_images(image, mask, case_id, cfg)


#: Fields every daughter (branch) has in the challenge's format.
DAUGHTER_KEYS = (
    "instance_id",
    "parent_instance_id",
    "ostium_xyz_mm",
    "seed_xyz_mm",
    "radius_mm",
    "direction_xyz",
)


def to_json(result: CaseResult) -> dict[str, Any]:
    """The challenge's output format (docs/Branchseed Challenge.pdf, "Required output")."""
    return {
        "case_id": result.case_id,
        "parent": {"instance_id": "aorta"},
        "daughters": [
            {
                "instance_id": name,
                "parent_instance_id": "aorta",
                "ostium_xyz_mm": _rounded(b.ostium_mm, MM_DECIMALS),
                "seed_xyz_mm": _rounded(b.seed_mm, MM_DECIMALS),
                "radius_mm": round(float(b.radius_mm), MM_DECIMALS),
                "direction_xyz": _rounded(b.direction, DIRECTION_DECIMALS),
            }
            for name, b in zip(result.names(), result.branches, strict=True)
        ],
    }


def json_problems(data: Any) -> list[str]:
    """What is wrong with a result in the challenge's format; empty if nothing.

    Checks the required fields (``case_id``, ``parent``, and per daughter ``instance_id``,
    ``parent_instance_id``, ``ostium_xyz_mm``, ``seed_xyz_mm``, ``radius_mm``,
    ``direction_xyz``), that points have three numbers, that radii are positive and that
    directions have length 1 (to the rounding :func:`to_json` uses).
    """
    if not isinstance(data, dict):
        return ["not a JSON object"]
    problems = [f"missing {key!r}" for key in ("case_id", "parent", "daughters") if key not in data]
    if not isinstance(data.get("parent"), dict) or "instance_id" not in data["parent"]:
        problems.append("parent has no 'instance_id'")
    daughters = data.get("daughters")
    if not isinstance(daughters, list):
        return [*problems, "'daughters' is not a list"]
    for i, d in enumerate(daughters):
        where = f"daughter {i}"
        if not isinstance(d, dict):
            problems.append(f"{where}: not an object")
            continue
        for key in DAUGHTER_KEYS:
            if key not in d:
                problems.append(f"{where}: missing {key!r}")
        for key in ("ostium_xyz_mm", "seed_xyz_mm", "direction_xyz"):
            if key in d and not _three_numbers(d[key]):
                problems.append(f"{where}: {key!r} is not three numbers")
        if "radius_mm" in d and not (_is_number(d["radius_mm"]) and d["radius_mm"] > 0):
            problems.append(f"{where}: 'radius_mm' is not a positive number")
        if _three_numbers(d.get("direction_xyz")):
            length = float(np.linalg.norm(d["direction_xyz"]))
            if abs(length - 1) > 10.0 ** (1 - DIRECTION_DECIMALS):
                problems.append(f"{where}: 'direction_xyz' has length {length:.4f}, not 1")
    return problems


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _three_numbers(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(_is_number(v) for v in value)


def write_json(result: CaseResult, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_json(result), indent=2) + "\n", encoding="utf-8")
    return path


def branch_rows(result: CaseResult) -> list[dict[str, Any]]:
    """One row per candidate with every measurement, kept and dropped, for tables."""
    to_ul = result.data.spacing_mm**3
    named = dict(zip((id(b) for b in result.branches), result.names(), strict=True))
    rows = []
    for b in [*result.branches, *result.dropped]:
        rows.append(
            {
                "case": result.case_id,
                "branch": named.get(id(b), ""),
                "kept": b.dropped is None,
                "dropped": b.dropped or "",
                "ostium_x_mm": b.ostium_mm[0],
                "ostium_y_mm": b.ostium_mm[1],
                "ostium_z_mm": b.ostium_mm[2],
                "radius_mm": b.radius_mm,
                "diameter_mm": b.diameter_mm,
                "reach_mm": b.reach_mm,
                "split_mm": np.nan if b.split_mm is None else b.split_mm,
                "volume_ul": len(b.candidate.voxels) * to_ul,
            }
        )
    return rows


def _rounded(values: np.ndarray, decimals: int) -> list[float]:
    return [round(float(v), decimals) for v in values]


def _case_name(image_path: Path) -> str:
    name = image_path.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return image_path.stem


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find the branches of the aorta in one CT scan.")
    parser.add_argument("image", type=Path, help="the CT (NIfTI)")
    parser.add_argument("mask", type=Path, help="the aorta mask, same grid (NIfTI)")
    parser.add_argument("--out", type=Path, help="JSON file to write (default: print it)")
    parser.add_argument("--case-id", help="name to put in the file (default: the CT's file name)")
    args = parser.parse_args(argv)
    start = perf_counter()
    result = run_files(args.image, args.mask, args.case_id)
    seconds = perf_counter() - start
    if args.out:
        write_json(result, args.out)
    else:
        print(json.dumps(to_json(result), indent=2))
    peak = resources.peak_mb()
    memory = "" if peak is None else f", peak memory {peak:.0f} MB"
    print(
        f"{result.case_id}: {len(result.branches)} branches in {seconds:.1f} s{memory}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
