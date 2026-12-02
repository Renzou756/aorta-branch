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


#: Candidates reaching less than this far from the aorta are dropped later (the challenge's 5 mm).
LONG_MM = 5.0


@dataclass(frozen=True)
class Details:
    """A :class:`Score` with more detail, for comparing settings."""

    found: int
    missed: int
    false: int
    false_long: int  # false candidates that reach at least ``LONG_MM`` from the aorta
    error_mm: tuple[float, ...]  # distance from each found branch's start to the true ostium

    @property
    def mean_error_mm(self) -> float:
        return float(np.mean(self.error_mm)) if self.error_mm else float("nan")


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


def details(
    candidates: Sequence[Candidate],
    known_ostia_mm: np.ndarray,
    reach_mm: Sequence[float],
    long_mm: float = LONG_MM,
    match_mm: float = MATCH_MM,
) -> Details:
    """:func:`score`, plus false candidates that are long, and how far off each start is.

    Args:
        reach_mm: How far each candidate gets from the aorta (same order as ``candidates``).
    """
    pairs = match(candidates, known_ostia_mm, match_mm)
    matched = {c for c, _, _ in pairs}
    known = len(np.asarray(known_ostia_mm, dtype=float).reshape(-1, 3))
    unmatched = [n for n in range(len(candidates)) if n not in matched]
    return Details(
        found=len(pairs),
        missed=known - len(pairs),
        false=len(unmatched),
        false_long=sum(reach_mm[n] >= long_mm for n in unmatched),
        error_mm=tuple(sorted(d for _, _, d in pairs)),
    )
