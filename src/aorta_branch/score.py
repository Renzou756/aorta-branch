"""Score candidates against known branches (synthetic aortas only)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from aorta_branch.detect import Candidate

#: A candidate this close to a known ostium has found it.
MATCH_MM = 3.0


@dataclass(frozen=True)
class Score:
    found: int
    missed: int
    false: int


def match(
    candidates: Sequence[Candidate], known_ostia_mm: np.ndarray, match_mm: float = MATCH_MM
) -> list[tuple[int, int, float]]:
    """One-to-one pairs ``(candidate, known ostium, distance mm)`` within ``match_mm``."""
    known = np.asarray(known_ostia_mm, dtype=float).reshape(-1, 3)
    if len(candidates) == 0 or len(known) == 0:
        return []
    starts = np.array([c.start_mm for c in candidates])
    distance = np.linalg.norm(starts[:, None] - known[None], axis=-1)
    # Too far is made equally bad, so it is only used when nothing better is left.
    rows, cols = linear_sum_assignment(np.where(distance <= match_mm, distance, 1e3))
    return [
        (int(r), int(c), float(distance[r, c]))
        for r, c in zip(rows, cols, strict=True)
        if distance[r, c] <= match_mm
    ]


def score(
    candidates: Sequence[Candidate], known_ostia_mm: np.ndarray, match_mm: float = MATCH_MM
) -> Score:
    """Match candidates to known ostia one-to-one; a duplicate counts as false."""
    known = len(np.asarray(known_ostia_mm, dtype=float).reshape(-1, 3))
    found = len(match(candidates, known_ostia_mm, match_mm))
    return Score(found=found, missed=known - found, false=len(candidates) - found)
