"""What every branch-finding method receives and returns, so methods are interchangeable.

A method is a function that takes a :class:`DetectInput` and returns a list of
:class:`Candidate`. Methods only *find* candidates; measuring them and dropping the
ones that are too short or too thin happens afterwards, the same way for all.

Array order is ``[z, y, x]``; points in mm are ``(x, y, z)``, as in SimpleITK.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import cast

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.graph import MCP_Geometric

from aorta_branch import io
from aorta_branch.bone import find_bone
from aorta_branch.config import DetectConfig
from aorta_branch.ends import AortaEnds, find_ends
from aorta_branch.preprocess import Levels, PreparedCase

#: How far from the aorta :attr:`DetectInput.travel_mm` looks.
TRAVEL_LIMIT_MM = 15.0


@dataclass(frozen=True)
class DetectInput:
    """A preprocessed case, ready for any method. Arrays share one isotropic grid."""

    case_id: str
    image_hu: np.ndarray  # float32
    aorta: np.ndarray  # bool: the supplied mask
    allowed: np.ndarray  # bool: outside the aorta, measured, not beyond a cut end, not bone
    distance_mm: np.ndarray  # float32: distance to the aorta mask (0 inside it)
    levels: Levels  # this patient's blood, tissue and noise; cutoff from the detection config
    ends: AortaEnds
    reference: sitk.Image  # the grid, for converting to mm
    bone: np.ndarray  # bool: taken out of ``allowed`` by the bone blocker (all False when off)

    @property
    def spacing_mm(self) -> float:
        return float(self.reference.GetSpacing()[0])

    def bright(self) -> np.ndarray:
        """Bool: allowed voxels at or above this patient's cutoff (where fills may go)."""
        return self.allowed & (self.image_hu >= self.levels.cutoff_hu)

    @cached_property
    def wall_voxels(self) -> np.ndarray:
        """``(n, 3)`` indices of the mask's surface voxels, end faces excluded."""
        inner = cast(np.ndarray, ndimage.binary_erosion(self.aorta, border_value=1))
        return np.argwhere(self.aorta & ~inner & ~self.ends.face)

    @cached_property
    def travel_mm(self) -> np.ndarray:
        """Distance travelled from the aorta through bright voxels (inf if not reached).

        Only voxels within ``TRAVEL_LIMIT_MM`` of the aorta are used, to keep it quick.
        """
        near = self.bright() & (self.distance_mm <= TRAVEL_LIMIT_MM)
        out = np.full(near.shape, np.inf, dtype=np.float32)
        where = np.argwhere(near | self.aorta)
        box = tuple(slice(a, b + 1) for a, b in zip(where.min(0), where.max(0), strict=True))
        out[box] = travel_distance(self.aorta[box], near[box]) * self.spacing_mm
        return out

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
    """Turn a preprocessed case into what the methods need.

    The cut ends are blocked, and so is bone if the blocker is enabled in the config.
    """
    aorta = sitk.GetArrayFromImage(prepared.aorta_mask) > 0
    valid = sitk.GetArrayFromImage(prepared.valid_mask) > 0
    image_hu = sitk.GetArrayFromImage(prepared.image)
    levels = with_cutoff(prepared.report.levels, cfg.cutoff_fraction)
    ends = find_ends(prepared.aorta_mask, cfg.ends)
    bone = np.zeros_like(aorta)
    if cfg.bone_blocker.enabled:
        spacing_mm = float(prepared.aorta_mask.GetSpacing()[0])
        bone = find_bone(image_hu, valid & ~aorta, levels, spacing_mm, cfg.bone_blocker)
    return DetectInput(
        case_id=prepared.case_id,
        image_hu=image_hu,
        aorta=aorta,
        allowed=valid & ~aorta & ~ends.blocked & ~bone,
        distance_mm=cast(np.ndarray, ndimage.distance_transform_edt(~aorta)).astype(np.float32)
        * float(prepared.aorta_mask.GetSpacing()[0]),
        levels=levels,
        ends=ends,
        reference=prepared.aorta_mask,
        bone=bone,
    )


def merge_touching(data: DetectInput, candidates: list[Candidate]) -> list[Candidate]:
    """Join candidates whose voxels touch (corners count) into one each.

    A vessel running beside the aorta can cross the thin counting layer several times and
    come out as several candidates. The joined one keeps the start and score of the piece
    that comes closest to the aorta wall, which is where the vessel leaves it; the largest
    piece wins a tie.
    """
    if len(candidates) < 2:
        return list(candidates)
    every = np.concatenate([c.voxels for c in candidates])
    low = every.min(axis=0)
    owner = np.zeros(tuple(every.max(axis=0) - low + 1), dtype=np.int32)
    for i, c in enumerate(candidates, start=1):
        owner[tuple((c.voxels - low).T)] = i
    groups, _ = cast(
        tuple[np.ndarray, int], ndimage.label(owner > 0, np.ones((3, 3, 3), dtype=bool))
    )
    group_of = [int(groups[tuple(c.voxels[0] - low)]) for c in candidates]
    nearest = [float(data.distance_mm[tuple(c.voxels.T)].min()) for c in candidates]
    out = []
    for group in dict.fromkeys(group_of):  # in the order first seen
        members = [i for i, g in enumerate(group_of) if g == group]
        if len(members) == 1:
            out.append(candidates[members[0]])
            continue
        lead = min(members, key=lambda i: (nearest[i], -len(candidates[i].voxels)))
        voxels = np.concatenate([candidates[i].voxels for i in members])
        out.append(replace(candidates[lead], voxels=voxels))
    return out


def with_cutoff(levels: Levels, fraction: float) -> Levels:
    """The same levels with the cutoff at ``tissue + fraction * (blood - tissue)``."""
    cutoff = levels.tissue_hu + fraction * (levels.blood_hu - levels.tissue_hu)
    return replace(levels, cutoff_hu=float(cutoff))


def travel_distance(aorta: np.ndarray, bright: np.ndarray) -> np.ndarray:
    """Shortest distance (voxels) from the aorta to each bright voxel through bright voxels."""
    cost = np.where(bright | aorta, 1.0, -1.0)
    edge = aorta & cast(np.ndarray, ndimage.binary_dilation(bright, np.ones((3, 3, 3), dtype=bool)))
    if not edge.any():
        return np.full(aorta.shape, np.inf)
    # Start on the aorta's surface and never travel back through the aorta.
    cost[aorta & ~edge] = -1.0
    travelled, _ = MCP_Geometric(cost).find_costs(np.argwhere(edge))
    return travelled
