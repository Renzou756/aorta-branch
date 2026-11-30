"""What every branch-finding method receives and returns, so methods are interchangeable.

A method is a function that takes a :class:`DetectInput` and returns a list of
:class:`Candidate`. Methods only *find* candidates; measuring them and dropping the
ones that are too short or too thin happens afterwards, the same way for all.

Array order is ``[z, y, x]``; points in mm are ``(x, y, z)``, as in SimpleITK.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

from aorta_branch import io
from aorta_branch.config import DetectConfig
from aorta_branch.ends import AortaEnds, find_ends
from aorta_branch.preprocess import Levels, PreparedCase


@dataclass(frozen=True)
class DetectInput:
    """A preprocessed case, ready for any method. Arrays share one isotropic grid."""

    case_id: str
    image_hu: np.ndarray  # float32
    aorta: np.ndarray  # bool: the supplied mask
    allowed: np.ndarray  # bool: outside the aorta, measured, and not beyond a cut end
    levels: Levels  # this patient's blood, tissue, noise and cutoff
    ends: AortaEnds
    reference: sitk.Image  # the grid, for converting to mm

    @property
    def spacing_mm(self) -> float:
        return float(self.reference.GetSpacing()[0])

    def bright(self) -> np.ndarray:
        """Bool: allowed voxels at or above this patient's cutoff (where fills may go)."""
        return self.allowed & (self.image_hu >= self.levels.cutoff_hu)

    def to_mm(self, index_zyx: np.ndarray) -> np.ndarray:
        """Physical ``(x, y, z)`` of (possibly fractional) ``[z, y, x]`` indices."""
        return io.index_to_physical(self.reference, np.asarray(index_zyx, dtype=float)[..., ::-1])


@dataclass(frozen=True)
class Candidate:
    """One possible branch, before any measurement."""

    start_mm: np.ndarray  # rough point where it leaves the aorta
    voxels: np.ndarray  # (n, 3) ints, [z, y, x]: the voxels the method assigned to it
    score: float = 1.0  # method-specific strength; larger is stronger


def build_input(prepared: PreparedCase, cfg: DetectConfig) -> DetectInput:
    """Turn a preprocessed case into what the methods need, with the cut ends blocked."""
    aorta = sitk.GetArrayFromImage(prepared.aorta_mask) > 0
    valid = sitk.GetArrayFromImage(prepared.valid_mask) > 0
    ends = find_ends(prepared.aorta_mask, cfg.ends)
    return DetectInput(
        case_id=prepared.case_id,
        image_hu=sitk.GetArrayFromImage(prepared.image),
        aorta=aorta,
        allowed=valid & ~aorta & ~ends.blocked,
        levels=prepared.report.levels,
        ends=ends,
        reference=prepared.aorta_mask,
    )
