"""The bone blocker: find bone, so that no method can enter it (docs/phase3_plan.md, section 9).

Bone has a hard shell, often brighter than blood, around a spongy inside that can look like
blood. So: take the very bright voxels, close the gaps in the shell, fill its inside, and keep
only large pieces, because small bright spots may be calcium in an artery wall.

Nothing here knows anatomy. "Very bright" is on the patient's own scale (0 = tissue, 1 = blood).
"""

from __future__ import annotations

from typing import cast

import numpy as np
from scipy import ndimage

from aorta_branch.config import BoneBlockerConfig
from aorta_branch.preprocess import Levels

_TOUCHING = np.ones((3, 3, 3), dtype=bool)


def find_bone(
    image_hu: np.ndarray,
    available: np.ndarray,
    levels: Levels,
    spacing_mm: float,
    cfg: BoneBlockerConfig,
) -> np.ndarray:
    """Bool ``[z, y, x]``: voxels taken for bone, all of them in ``available``.

    Args:
        available: Voxels that may be bone (measured, and outside the aorta mask).
    """
    shell_hu = levels.tissue_hu + cfg.shell_level * (levels.blood_hu - levels.tissue_hu)
    shell = available & (image_hu >= shell_hu)
    if not shell.any():
        return np.zeros_like(shell)
    bone = fill_inside(close_gaps(shell, cfg.close_mm / spacing_mm))
    bone = large_pieces(bone & available, cfg.min_piece_ml * 1000 / spacing_mm**3)
    if cfg.margin_mm > 0 and bone.any():
        bone = add_margin(bone, cfg.margin_mm / spacing_mm) & available
    return bone


def add_margin(shape: np.ndarray, margin_vox: float) -> np.ndarray:
    """The shape and everything within ``margin_vox`` of it.

    Blurring leaves a rim around bone that is dimmer than the shell but as bright as blood;
    without a margin, methods can follow that rim as if it were a vessel.
    """
    return cast(np.ndarray, ndimage.distance_transform_edt(~shape)) <= margin_vox


def close_gaps(shape: np.ndarray, gap_vox: float) -> np.ndarray:
    """Bridge gaps up to ``gap_vox`` wide: grow by half of it all round, then shrink back."""
    half = gap_vox / 2
    pad = int(np.ceil(half)) + 1
    padded = np.pad(shape, pad)  # so that shapes at the border shrink back correctly
    grown = cast(np.ndarray, ndimage.distance_transform_edt(~padded)) <= half
    back = cast(np.ndarray, ndimage.distance_transform_edt(grown)) > half
    inner = (slice(pad, -pad),) * 3
    return shape | back[inner]


def fill_inside(shape: np.ndarray) -> np.ndarray:
    """Fill what the shell encloses, in 3D and in every flat slice along the three grid axes.

    A vertebra's shell is open where vessels and nerves pass, and where the image stops, so
    it rarely encloses its inside in 3D; in many single slices it does.
    """
    out = cast(np.ndarray, ndimage.binary_fill_holes(shape))
    for axis in range(3):
        slices = zip(np.moveaxis(shape, axis, 0), np.moveaxis(out, axis, 0), strict=True)
        for source, target in slices:
            target |= ndimage.binary_fill_holes(source)
    return out


def large_pieces(shape: np.ndarray, min_voxels: float) -> np.ndarray:
    """Only the connected pieces (touching at a corner counts) of at least ``min_voxels``."""
    labels, count = cast(tuple[np.ndarray, int], ndimage.label(shape, _TOUCHING))
    if count == 0:
        return np.zeros_like(shape)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (sizes >= min_voxels)[labels]
