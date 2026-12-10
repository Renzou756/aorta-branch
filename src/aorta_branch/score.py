"""Score candidates against known branches (synthetic aortas only).

The pairing is the held-out test's own (`evaluate.pair`: closest pairs first, one to one), so
the project has a single rule for which found point goes with which known one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from aorta_branch.detect import Candidate
from aorta_branch.evaluate import pair

#: A candidate this close to a known ostium has found it.
MATCH_MM = 3.0


@dataclass(frozen=True)
class Score:
    found: int
    missed: int
    false: int


def score(
    candidates: Sequence[Candidate], known_ostia_mm: np.ndarray, match_mm: float = MATCH_MM
) -> Score:
    """Match candidates to known ostia one-to-one; a duplicate counts as false."""
    known = np.asarray(known_ostia_mm, dtype=float).reshape(-1, 3)
    found = len(pair([c.start_mm for c in candidates], list(known), match_mm))
    return Score(found=found, missed=len(known) - found, false=len(candidates) - found)
