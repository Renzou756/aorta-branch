"""The finish: turn a method's candidates into measured branches (docs/phase3_plan.md, section 17).

For each candidate, in this order:

1. **Trace.** Slice the candidate into layers one voxel thick by how far each voxel is from the
   wall *along the candidate*, and take the middle of each layer: that is the centre line. If a
   layer falls into two real pieces, the branch splits there; the larger piece is followed.
2. **Ostium.** Extend the first part of the centre line back until it meets the aorta. The
   methods' candidates start a little way out (OOF cannot score a tube where it joins the aorta),
   so the ostium is found by following the branch back, not read off the candidate.
3. **Seed and direction.** The seed is the centre line ``seed_mm`` along from the ostium; the
   direction is a straight line fitted through the ostium and the centre line up to the seed.
4. **Radius.** Cut across the vessel at the seed and measure the area brighter than half way
   between the surrounding tissue and the vessel's own peak; radius = sqrt(area / pi). Using the
   vessel's own peak keeps small, blurred vessels from shrinking to nothing.
5. **Rules.** Drop a branch that cannot be followed ``min_reach_mm`` from the ostium, or whose
   diameter at the seed is under ``min_diameter_mm`` (the challenge's 5 mm and 2 mm), or that is
   smaller in all than ``min_volume_ul``: a speck that passes the other two only because the gap
   between the wall and the candidate's start counts as followed (the user's choice, section 17).

Everything is worked out in voxel indices ``[z, y, x]`` of the isotropic grid and turned into
physical mm (SimpleITK's convention) at the end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric

from aorta_branch import io
from aorta_branch.config import FinishConfig
from aorta_branch.detect import Candidate, DetectInput

_TOUCHING = np.ones((3, 3, 3), dtype=bool)
#: How far back the ostium search goes from the start of the centre line (mm).
OSTIUM_SEARCH_MM = 15.0
#: The first stretch of centre line whose direction is extended back to the wall (mm).
OSTIUM_FIT_MM = 3.0
#: Around the seed, the stretch of centre line that sets which way the cut across is made (mm).
SECTION_FIT_MM = 2.0
#: Where the vessel's own peak is looked for, around the seed (mm).
PEAK_SEARCH_MM = 1.5
#: Spacing of the sample points in the cut across the vessel (mm).
SECTION_STEP_MM = 0.2

#: Why a candidate was dropped.
SHORT = "short"  # cannot be followed far enough
NARROW = "narrow"  # too thin at the seed
TINY = "tiny"  # too small in all: a speck, not a vessel


@dataclass(frozen=True)
class Branch:
    """A candidate, traced and measured. Points in mm are ``(x, y, z)``, as in SimpleITK."""

    candidate: Candidate
    ostium_mm: np.ndarray
    seed_mm: np.ndarray
    direction: np.ndarray  # unit vector in mm space, from the ostium into the branch
    radius_mm: float  # at the seed
    reach_mm: float  # how far the candidate can be followed from the ostium
    split_mm: float | None  # where it first splits, along from the ostium (None: no split seen)
    measured: np.ndarray  # (n, 3) voxels of the stretch the measurements come from
    rest: np.ndarray  # (m, 3) voxels beyond it
    dropped: str | None = None  # SHORT, NARROW, TINY, or None if kept

    @property
    def diameter_mm(self) -> float:
        return 2 * self.radius_mm


@dataclass(frozen=True)
class _Trace:
    centres: np.ndarray  # (k, 3) index points along the followed piece
    along_vox: np.ndarray  # (k,) distance along the candidate from its start (voxels)
    split_vox: float | None  # along-distance of the first split, if any
    distance_vox: np.ndarray  # (n,) along-distance of every candidate voxel (inf if unreached)


def finish(data: DetectInput, candidates: list[Candidate], cfg: FinishConfig) -> list[Branch]:
    """Trace, measure and judge every candidate. Dropped ones are kept, marked with the reason."""
    return [measure(data, c, cfg) for c in candidates]


def measure(data: DetectInput, candidate: Candidate, cfg: FinishConfig) -> Branch:
    """One candidate, traced and measured, with the size rules applied."""
    s = data.spacing_mm
    tr = trace(data, candidate, (cfg.trace_mm + OSTIUM_SEARCH_MM) / s, cfg.split_share)
    ostium = find_ostium(data, tr)
    gap = float(np.linalg.norm(tr.centres[0] - ostium)) - tr.along_vox[0]
    along_mm = (tr.along_vox + gap) * s  # of each centre point, from the ostium
    voxel_mm = (tr.distance_vox + gap) * s  # of each candidate voxel
    reach = float(voxel_mm[np.isfinite(voxel_mm)].max())
    split = None if tr.split_vox is None else (tr.split_vox + gap) * s

    seed = _point_along(tr.centres, along_mm, cfg.seed_mm)
    upto = along_mm <= cfg.seed_mm
    direction = _line_direction(np.vstack([ostium, tr.centres[upto], seed]), seed - ostium)
    near = np.abs(along_mm - cfg.seed_mm) <= SECTION_FIT_MM
    axis = _line_direction(tr.centres[near], direction) if near.sum() >= 2 else direction
    radius = cross_section_radius(data, seed, axis, cfg.section_radius_mm)

    end = cfg.trace_mm if split is None else min(cfg.trace_mm, split)
    end = max(end, cfg.seed_mm)
    inside = voxel_mm <= end
    dropped = SHORT if reach < cfg.min_reach_mm else None
    if dropped is None and 2 * radius < cfg.min_diameter_mm:
        dropped = NARROW
    if dropped is None and len(candidate.voxels) * s**3 < cfg.min_volume_ul:
        dropped = TINY
    return Branch(
        candidate=candidate,
        ostium_mm=data.to_mm(ostium),
        seed_mm=data.to_mm(seed),
        direction=_to_mm_direction(data, ostium, direction),
        radius_mm=radius,
        reach_mm=reach,
        split_mm=split,
        measured=candidate.voxels[inside],
        rest=candidate.voxels[~inside],
        dropped=dropped,
    )


# --------------------------------------------------------------------------- tracing


def trace(data: DetectInput, candidate: Candidate, limit_vox: float, split_share: float) -> _Trace:
    """The candidate's centre line, from its start (the part nearest the wall) outward."""
    voxels = candidate.voxels
    low = voxels.min(axis=0) - 1
    local = voxels - low
    inside = np.zeros(tuple(local.max(axis=0) + 2), dtype=bool)
    inside[tuple(local.T)] = True
    # Start where the method says the candidate leaves the aorta. Not simply the voxels nearest
    # the wall: a vessel running beside the aorta is equally near it all along.
    start = io.physical_to_index(data.reference, candidate.start_mm)[::-1]
    gap = np.linalg.norm(voxels - start, axis=1)
    starts = local[gap <= gap.min() + 1.0]
    travelled, _ = MCP_Geometric(np.where(inside, 1.0, -1.0)).find_costs(starts)
    travelled = np.asarray(travelled, dtype=float)
    distance = travelled[tuple(local.T)]

    layer = np.floor(np.where(np.isfinite(distance), distance, np.inf) + 0.5)
    centres, along = [], []
    split = None
    previous: np.ndarray | None = None  # bool volume of the piece followed in the last layer
    for k in range(int(min(layer[np.isfinite(layer)].max(), limit_vox)) + 1):
        here = np.zeros_like(inside)
        here[tuple(local[layer == k].T)] = True
        if not here.any():
            break
        pieces, count = cast(tuple[np.ndarray, int], ndimage.label(here, _TOUCHING))
        if previous is not None:
            grown = ndimage.binary_dilation(previous, _TOUCHING)
            linked = np.unique(pieces[grown & here])
            linked = linked[linked > 0]
        else:
            linked = np.arange(1, count + 1)
        if len(linked) == 0:
            break
        sizes = ndimage.sum_labels(here, pieces, linked)
        main = int(linked[np.argmax(sizes)])
        real = (sizes >= split_share * sizes.max()).sum()
        if previous is not None and split is None and real > 1:
            split = float(travelled[here].mean())
        followed = pieces == main if previous is not None else here
        points = np.argwhere(followed)
        centres.append(points.mean(axis=0) + low)
        along.append(float(travelled[followed].mean()))
        previous = followed
    return _Trace(np.array(centres), np.array(along), split, distance)


def find_ostium(data: DetectInput, tr: _Trace) -> np.ndarray:
    """Index point where the start of the centre line, extended back, meets the aorta."""
    first = tr.centres[0]
    fit = tr.along_vox - tr.along_vox[0] <= OSTIUM_FIT_MM / data.spacing_mm
    if fit.sum() >= 2:
        out = _line_direction(tr.centres[fit], tr.centres[fit][-1] - first)
        # A line that runs nearly along the wall (a vessel lying beside the aorta) would meet
        # it far away: only accept a meeting within twice the straight distance to the wall.
        straight = float(ndimage.map_coordinates(data.distance_mm, first[:, None], order=1)[0])
        longest = min(OSTIUM_SEARCH_MM, 2 * straight + data.spacing_mm) / data.spacing_mm
        step = 0.25
        for n in range(1, int(longest / step) + 1):
            point = first - n * step * out
            index = tuple(np.round(point).astype(int))
            if not all(0 <= i < size for i, size in zip(index, data.aorta.shape, strict=True)):
                break
            if data.aorta[index]:
                return point + 0.5 * step * out  # between the last point outside and this one
    return _nearest_wall_point(data, first)


def _nearest_wall_point(data: DetectInput, point: np.ndarray) -> np.ndarray:
    """The aorta's surface point nearest ``point`` (used when the line back misses the aorta)."""
    reach = int(np.ceil(OSTIUM_SEARCH_MM / data.spacing_mm)) + 2
    low = np.maximum(np.floor(point).astype(int) - reach, 0)
    high = np.minimum(np.ceil(point).astype(int) + reach + 1, data.aorta.shape)
    box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    aorta = np.argwhere(data.aorta[box]) + low
    if len(aorta) == 0:
        return point
    nearest = aorta[np.argmin(np.linalg.norm(aorta - point, axis=1))].astype(float)
    towards = point - nearest
    length = np.linalg.norm(towards)
    return nearest + (0.5 * towards / length if length > 0 else 0)


# --------------------------------------------------------------------------- measuring


def cross_section_radius(
    data: DetectInput, seed: np.ndarray, axis: np.ndarray, look_mm: float
) -> float:
    """Radius (mm) from the bright area of a cut across the vessel at ``seed``.

    Bright means above half way between this patient's tissue and the vessel's own peak near
    the seed. Only the bright patch around that peak counts, and the aorta is left out.
    """
    s = data.spacing_mm
    across = _square_to(axis)
    steps = np.arange(-look_mm, look_mm + SECTION_STEP_MM / 2, SECTION_STEP_MM)
    a, b = np.meshgrid(steps, steps, indexing="ij")
    points = seed + (a[..., None] * across[0] + b[..., None] * across[1]) / s
    coords = points.reshape(-1, 3).T
    hu = ndimage.map_coordinates(data.image_hu, coords, order=1, mode="nearest").reshape(a.shape)
    aorta = ndimage.map_coordinates(data.aorta.astype(np.uint8), coords, order=0, mode="nearest")
    aorta = aorta.reshape(a.shape) > 0
    centre = np.hypot(a, b) <= PEAK_SEARCH_MM
    candidates = np.where(centre & ~aorta, hu, -np.inf)
    peak_at = np.unravel_index(np.argmax(candidates), hu.shape)
    peak = float(hu[peak_at])
    tissue = data.levels.tissue_hu
    if not np.isfinite(candidates[peak_at]) or peak <= tissue:
        return 0.0
    bright = (hu >= (peak + tissue) / 2) & ~aorta
    pieces, _ = cast(tuple[np.ndarray, int], ndimage.label(bright, np.ones((3, 3), dtype=bool)))
    area = float((pieces == pieces[peak_at]).sum()) * SECTION_STEP_MM**2
    return float(np.sqrt(area / np.pi))


# --------------------------------------------------------------------------- geometry


def _point_along(centres: np.ndarray, along: np.ndarray, at: float) -> np.ndarray:
    """The centre line's point ``at`` along (linear between centre points; ends held)."""
    if at <= along[0]:
        return centres[0]
    if at >= along[-1]:
        return centres[-1]
    return np.array([np.interp(at, along, centres[:, i]) for i in range(3)])


def _line_direction(points: np.ndarray, roughly: np.ndarray) -> np.ndarray:
    """Unit direction of the straight line best fitting ``points``, turned to agree with
    ``roughly``. With fewer than two distinct points, ``roughly`` itself."""
    points = np.asarray(points, dtype=float)
    spread = points - points.mean(axis=0)
    if len(points) >= 2 and np.abs(spread).max() > 1e-9:
        u = np.linalg.svd(spread, full_matrices=False)[2][0]
    else:
        u = np.asarray(roughly, dtype=float)
    norm = np.linalg.norm(u)
    if norm == 0:
        return np.array([0.0, 0.0, 1.0])
    u = u / norm
    return -u if np.dot(u, roughly) < 0 else u


def _square_to(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors square to ``axis`` and to each other (index space)."""
    axis = axis / np.linalg.norm(axis)
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    first = np.cross(axis, helper)
    first /= np.linalg.norm(first)
    return first, np.cross(axis, first)


def _to_mm_direction(data: DetectInput, at: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """A direction in index space, as a unit vector in physical mm."""
    u = data.to_mm(at + direction) - data.to_mm(at)
    return u / np.linalg.norm(u)
