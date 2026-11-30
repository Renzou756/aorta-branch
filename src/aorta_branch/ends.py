"""Where the supplied aorta mask is cut off, so the cut is never mistaken for a branch.

The mask covers only part of the aorta. At each tip the real aorta usually
continues, and following bright voxels through the tip would "discover" the aorta
itself. :func:`find_ends` finds both tips and, for each, the end face (the part of
the mask surface that looks along the aorta) and a blocked zone beyond it.

Nothing here assumes the aorta is straight, runs along z, or is cut squarely: the
tips are the two points of the mask furthest apart when travelling *inside* it, and
the aorta's direction at each tip comes from a centreline that follows its bends.

Array order is ``[z, y, x]``; points in mm are ``(x, y, z)``, as in SimpleITK.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.graph import MCP_Geometric

from aorta_branch import io
from aorta_branch.config import EndsConfig
from aorta_branch.mask import spacing_zyx

#: Surface voxels within this angle of a direction count as agreeing with it.
_AGREE_DEG = 15.0

#: An end face may not be closer to side-on than this (cosine with the aorta's direction).
MIN_ALONG = 0.3

#: The mask must be at least this many times longer than its widest reach from the
#: centreline. A disc as short as it is wide gives about 2; a real aorta, far more.
_MIN_LENGTH_RADII = 3.0

#: Empty voxels added around the mask, so a mask touching the image edge has a surface there.
_PAD = 2


@dataclass(frozen=True)
class End:
    """One tip of the supplied mask."""

    centre_mm: np.ndarray  # middle of the end face
    direction: np.ndarray  # unit vector pointing out of the aorta, along it
    radius_mm: float  # widest reach of the end face from its axis
    n_face_voxels: int


@dataclass(frozen=True)
class AortaEnds:
    """Both tips, in order of decreasing physical z (so superior first in these scans)."""

    ends: tuple[End, End]
    centreline_mm: np.ndarray  # (n, 3), from ends[0] to ends[1]
    face: np.ndarray  # bool [z, y, x]: mask surface voxels on an end face
    blocked: np.ndarray  # bool [z, y, x]: outside voxels beyond an end


def find_ends(mask_image: sitk.Image, cfg: EndsConfig) -> AortaEnds:
    """Find the two cut ends of an aorta mask.

    Args:
        mask_image: One connected, isotropic piece (as preprocessing makes it).
        cfg: The ``ends`` section of the detection config.

    Raises:
        ValueError: the mask is empty, not isotropic, in several pieces, or too
            short to tell its two ends apart.
    """
    spacing = spacing_zyx(mask_image)
    if not np.allclose(spacing, spacing[0], rtol=1e-3):
        raise ValueError(f"Expected an isotropic mask, got spacing {spacing.tolist()} (z, y, x)")
    step = float(spacing[0])
    full = sitk.GetArrayFromImage(mask_image) > 0
    if not full.any():
        raise ValueError("The aorta mask is empty")

    # Work in a padded box around the mask; `offset` maps its indices back.
    where = np.argwhere(full)
    low, high = where.min(axis=0), where.max(axis=0) + 1
    box = np.pad(full[tuple(slice(a, b) for a, b in zip(low, high, strict=True))], _PAD)
    offset = low - _PAD

    inside = cast(np.ndarray, ndimage.distance_transform_edt(box)) * step
    path = _centreline(box, inside)
    normals = _outward_normals(box, cfg.surface_smoothing_mm / step)
    surface = box & ~cast(np.ndarray, ndimage.binary_erosion(box))

    radius = float(np.median(inside[tuple(path.T)]))
    widest = _distance_to_path(box, path)[box].max()
    if _length(path) < _MIN_LENGTH_RADII * widest:
        raise ValueError("The aorta mask is shorter than it is wide; its ends cannot be told apart")

    face = np.zeros_like(full)
    blocked = np.zeros_like(full)
    found: list[End] = []
    for line in (path, path[::-1]):
        outward = _direction_at_start(line, inside, step, cfg.direction_window_mm)
        piece, normal = _end_face(surface, normals, line[0], outward, radius / step, cfg)
        points = np.argwhere(piece) + offset  # on the original grid
        face[tuple(points.T)] = True
        centre = points.mean(axis=0)
        rel = (points - centre) * step
        along = rel @ normal
        reach = float(np.linalg.norm(rel - np.outer(along, normal), axis=1).max())
        # A rounded face covers only the top of the dome: block at least the aorta's width.
        reach = max(reach, radius)
        _block_beyond(blocked, centre + along.min() / step * normal, normal, reach, step, cfg)
        found.append(
            End(
                centre_mm=_to_mm(mask_image, centre),
                direction=_vector_to_mm(mask_image, normal),
                radius_mm=reach,
                n_face_voxels=len(points),
            )
        )
    blocked &= ~full

    centreline_mm = _to_mm(mask_image, path + offset)
    if found[0].centre_mm[2] < found[1].centre_mm[2]:
        found.reverse()
        centreline_mm = centreline_mm[::-1]
    return AortaEnds((found[0], found[1]), centreline_mm, face, blocked)


# --------------------------------------------------------------------------- steps


def _centreline(box: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Voxel path ``(n, 3)`` between the mask's two furthest-apart points, kept central."""
    travel = np.where(box, 1.0, -1.0)  # negative cost = impassable
    start = np.unravel_index(int(np.argmax(inside)), box.shape)
    a = _furthest(travel, box, start)
    b = _furthest(travel, box, a)
    # Voxels near the wall are expensive to pass through, so the path stays in the middle.
    cost = np.where(box, (inside.max() / np.where(box, inside, 1.0)) ** 2, -1.0)
    mcp = MCP_Geometric(cost)
    mcp.find_costs([a], [b])
    return np.asarray(mcp.traceback(b))


def _furthest(travel: np.ndarray, box: np.ndarray, start: tuple) -> tuple:
    costs, _ = MCP_Geometric(travel).find_costs([start])
    if np.isinf(costs[box]).any():
        raise ValueError("The aorta mask is in several pieces; keep only the largest first")
    return np.unravel_index(int(np.argmax(np.where(box, costs, -np.inf))), box.shape)


def _outward_normals(box: np.ndarray, sigma_vox: float) -> np.ndarray:
    """Unit vectors ``[z, y, x, 3]`` pointing from inside to outside (zero in flat regions)."""
    smooth = ndimage.gaussian_filter(box.astype(np.float32), sigma_vox)
    grad = np.stack([np.gradient(-smooth, axis=a) for a in range(3)], axis=-1)
    size = np.linalg.norm(grad, axis=-1, keepdims=True)
    return np.divide(grad, size, out=np.zeros_like(grad), where=size > 1e-6)


def _direction_at_start(
    line: np.ndarray, inside: np.ndarray, step: float, window_mm: float
) -> np.ndarray:
    """The aorta's outward direction at ``line[0]``.

    The first stretch of the line runs from the rim of the end face to the middle
    of the aorta, so one aorta radius is skipped before fitting a straight line.
    """
    steps_mm = np.linalg.norm(np.diff(line, axis=0), axis=1) * step
    along = np.concatenate([[0.0], np.cumsum(steps_mm)])
    depth = inside[tuple(line.T)]
    radius = float(np.median(depth[along <= along[-1] / 2]))
    skip = min(radius, along[-1] / 4)
    use = line[(along >= skip) & (along <= skip + window_mm)]
    axis = np.linalg.svd(use - use.mean(axis=0), full_matrices=False)[2][0]
    return axis if axis @ (use[0] - use[-1]) > 0 else -axis


def _end_face(
    surface: np.ndarray,
    normals: np.ndarray,
    tip: np.ndarray,
    outward: np.ndarray,
    radius_vox: float,
    cfg: EndsConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """The end face at a tip (bool array) and the direction it faces.

    A scan usually cuts the aorta at its own edge, whatever way the aorta is going,
    so the face can be far from square to it. The face is therefore found as the
    direction that most surface voxels near the tip agree on (a flat face is one
    direction, while the side wall spreads over many), leaning towards the aorta's
    own direction. Its extent is every connected voxel facing nearer to that
    direction than to the side wall.
    """
    distance = _distance_from(surface.shape, tip)
    vectors = normals[surface & (distance <= 3 * radius_vox)]
    along = vectors @ outward
    trials = vectors[along >= MIN_ALONG]
    if len(trials) == 0:
        raise ValueError("No end face found at a tip of the aorta mask")
    agree = (trials @ vectors.T >= np.cos(np.radians(_AGREE_DEG))).sum(axis=1)
    best = trials[int(np.argmax(agree * (trials @ outward)))]
    normal = _unit(vectors[vectors @ best >= np.cos(np.radians(_AGREE_DEG))].mean(axis=0))

    # Halfway between the face and the side wall, which is 90 degrees from the aorta.
    to_aorta = float(np.degrees(np.arccos(np.clip(normal @ outward, -1.0, 1.0))))
    limit = np.radians(min(cfg.facing_angle_deg, (90.0 - to_aorta) / 2))
    facing = np.einsum("...i,i->...", normals, normal) >= np.cos(limit)
    near = surface & (distance <= 5 * radius_vox)
    piece = _largest_piece(near & facing)

    # Smoothing rounds off the rim of a flat face, so add the surface lying in its plane.
    core = np.argwhere(piece)
    plane = float(np.median(core @ normal))
    z, y, x = np.ogrid[: surface.shape[0], : surface.shape[1], : surface.shape[2]]
    height = z * normal[0] + y * normal[1] + x * normal[2] - plane
    return _largest_piece(piece | (near & (np.abs(height) <= 1.0))), normal


def _largest_piece(binary: np.ndarray) -> np.ndarray:
    labels, count = cast(tuple[np.ndarray, int], ndimage.label(binary, np.ones((3, 3, 3))))
    if count == 0:
        return binary
    return labels == (int(np.argmax(np.bincount(labels.ravel())[1:])) + 1)


def _block_beyond(
    blocked: np.ndarray,
    centre: np.ndarray,
    normal: np.ndarray,
    reach_mm: float,
    step: float,
    cfg: EndsConfig,
) -> None:
    """Mark a short cylinder, slightly wider than the end face, beyond it (in place)."""
    half = int(np.ceil((reach_mm + cfg.blocked_margin_mm + cfg.blocked_depth_mm) / step)) + 1
    low = np.maximum(np.floor(centre).astype(int) - half, 0)
    high = np.minimum(np.floor(centre).astype(int) + half + 1, blocked.shape)
    axes = [np.arange(a, b) for a, b in zip(low, high, strict=True)]
    rel = (np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) - centre) * step
    along = rel @ normal
    lateral = np.linalg.norm(rel - along[..., None] * normal, axis=-1)
    zone = (along > 0) & (along <= cfg.blocked_depth_mm)
    zone &= lateral <= reach_mm + cfg.blocked_margin_mm
    blocked[tuple(slice(a, b) for a, b in zip(low, high, strict=True))] |= zone


# --------------------------------------------------------------------------- small helpers


def _length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _distance_from(shape: tuple[int, ...], point: np.ndarray) -> np.ndarray:
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return np.sqrt((z - point[0]) ** 2 + (y - point[1]) ** 2 + (x - point[2]) ** 2)


def _distance_to_path(box: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance (voxels) from every voxel to the nearest point of a path."""
    off_path = np.ones(box.shape, dtype=bool)
    off_path[tuple(path.T)] = False
    return cast(np.ndarray, ndimage.distance_transform_edt(off_path))


def _to_mm(image: sitk.Image, index_zyx: np.ndarray) -> np.ndarray:
    return io.index_to_physical(image, np.asarray(index_zyx, dtype=float)[..., ::-1])


def _vector_to_mm(image: sitk.Image, vector_zyx: np.ndarray) -> np.ndarray:
    """A direction on the (isotropic) grid as a physical unit vector ``(x, y, z)``."""
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    return _unit(direction @ vector_zyx[::-1])
