"""The three flood fills: follow bright voxels out of the aorta.

* :func:`plain_fill`: everything bright and connected to the aorta, however far.
* :func:`two_step_fill`: fill a short way, block what looks like a leak, fill again further.
* :func:`wavefront_fill`: grow ripple by ripple and stop where a patch suddenly balloons.

Nothing is cut short or dropped here: a method's result is everything it follows. Measuring,
the challenge's 10 mm trace and its size limits come after a method is picked.

All three read the same yes/no picture (:meth:`DetectInput.bright`) and return
:class:`Candidate` lists.

**The skin.** Blood blurs slightly past the mask, so a fill paints a thin skin all
around the aorta and every branch is joined through it. Branches are therefore
counted ``skin_mm`` away from the mask: each separate patch there is one candidate.

Array order is ``[z, y, x]``; points in mm are ``(x, y, z)``, as in SimpleITK.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree
from skimage.segmentation import watershed

from aorta_branch.config import FillsConfig
from aorta_branch.detect import Candidate, DetectInput, travel_distance

#: Narrowest branch that counts is 2 mm wide (challenge rule). Patches smaller than its
#: cross-section are too small for a growth ratio to mean anything.
MIN_AREA_MM2 = np.pi * 1.0**2

_TOUCHING = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity

Method = Callable[[DetectInput, FillsConfig], list[Candidate]]


# --------------------------------------------------------------------------- the three fills


def plain_fill(data: DetectInput, cfg: FillsConfig) -> list[Candidate]:
    """Every bright voxel connected to the aorta, with no distance limit and no leak check."""
    return candidates_from_paint(data, fill_from_aorta(data, data.bright()), cfg.skin_mm)


def two_step_fill(data: DetectInput, cfg: FillsConfig) -> list[Candidate]:
    """Fill a short way to look for leaks, block them, then fill again with no distance limit."""
    s = cfg.two_step
    bright = data.bright()
    first = fill_from_aorta(data, bright & (data.distance_mm <= s.leak_check_mm))
    if s.leak_rule == "thick":
        # The whole fat blob that the first fill ran into, not only the part it could see:
        # otherwise the second fill would flow around the block into the rest of it.
        blobs, _ = _label(thick_parts(bright, s.thick_ball_mm / 2 / data.spacing_mm))
        met = np.unique(blobs[first])
        leak = np.isin(blobs, met[met > 0])
    else:
        leak = _big_pieces(
            first & (data.distance_mm > cfg.skin_mm), s.whole_ml * 1000 / data.spacing_mm**3
        )
    return candidates_from_paint(data, fill_from_aorta(data, bright & ~leak), cfg.skin_mm)


def wavefront_fill(data: DetectInput, cfg: FillsConfig) -> list[Candidate]:
    """Grow outward in ripples; each patch is followed until it balloons or ends.

    A patch that balloons for several ripples in a row is cut where the ballooning
    began, and what came before it is kept. A patch that becomes two is one branch
    dividing, so both halves stay with the same candidate.
    """
    w = cfg.wavefront
    box = _bounding_box(data.aorta | data.bright())
    bright = data.bright()[box]
    travelled = travel_distance(data.aorta[box], bright) * data.spacing_mm
    reached = bright & (travelled > cfg.skin_mm) & np.isfinite(travelled)
    ripple = np.zeros(bright.shape, dtype=np.int32)  # 1, 2, 3, ... outward; 0 = not reached
    ripple[reached] = 1 + ((travelled[reached] - cfg.skin_mm) / w.ripple_mm).astype(np.int32)

    area_per_voxel = data.spacing_mm**3 / w.ripple_mm
    widest_mm2 = np.pi * (w.max_width_mm / 2) ** 2
    owner = np.zeros(bright.shape, dtype=np.int32)  # which limb holds each voxel of the last ripple
    limbs: list[_Limb] = []
    last: list[np.ndarray] = []
    for number, extent in enumerate(ndimage.find_objects(ripple), start=1):
        if extent is None:
            break
        # One voxel wider than this ripple, so the previous one's touching voxels are inside.
        around = tuple(slice(max(e.start - 1, 0), e.stop + 1) for e in extent)
        origin = np.array([e.start for e in around])
        labels, count = _label(ripple[around] == number)
        parents = _parents(labels, count, owner[around])
        for part in last:
            owner[tuple(part.T)] = 0
        last = []
        for label, window in enumerate(ndimage.find_objects(labels), start=1):
            if window is None:
                continue
            voxels = np.argwhere(labels[window] == label) + [e.start for e in window]
            if number == 1:
                pieces = [(_Limb(branch=label), voxels)]
            else:
                pieces = [
                    (limbs[parent].extend(), part)
                    for parent, part in _share_out(voxels, parents[label], limbs)
                ]
            for limb, part in pieces:
                limbs.append(limb)
                area = len(part) * area_per_voxel
                part = part + origin
                if limb.accept(part, area, w.balloon_factor, w.balloon_ripples, widest_mm2):
                    owner[tuple(part.T)] = len(limbs)  # its position in `limbs`, plus one
                    last.append(part)

    kept: dict[int, list[np.ndarray]] = {}
    starts: dict[int, np.ndarray] = {}
    for limb in limbs:
        if limb.own:
            kept.setdefault(limb.branch, []).extend(limb.own)
            starts.setdefault(limb.branch, limb.own[0])
    corner = np.array([s.start for s in box])
    out = []
    for branch, parts in kept.items():
        voxels = np.unique(np.concatenate(parts), axis=0) + corner
        out.append(_candidate(data, voxels, starts[branch] + corner))
    return out


METHODS: dict[str, Method] = {
    "plain": plain_fill,
    "two_step": two_step_fill,
    "wavefront": wavefront_fill,
}


# --------------------------------------------------------------------------- shared steps


def fill_from_aorta(data: DetectInput, open_voxels: np.ndarray) -> np.ndarray:
    """The open voxels connected to the aorta (bool; the aorta itself is not included)."""
    labels, _ = _label(open_voxels | data.aorta)
    reached = np.unique(labels[data.aorta])
    return np.isin(labels, reached[reached > 0]) & open_voxels


def candidates_from_paint(
    data: DetectInput, paint: np.ndarray, skin_mm: float, gap_mm: float | None = None
) -> list[Candidate]:
    """One candidate per separate painted patch, counted ``skin_mm`` away from the mask.

    Patches joined further out (by a leak, or because two branches touch) stay
    separate: each painted voxel goes to the patch it is nearest to along the paint.

    With ``gap_mm``, paint need not touch the wall: it counts if it comes that close
    (the kernels are weak right at the wall).
    """
    if not paint.any():
        return []
    box = _bounding_box(paint)
    paint, distance = paint[box], data.distance_mm[box]
    corner = np.array([s.start for s in box])

    # A patch is a thin layer, just thick enough (a voxel's diagonal) not to fall apart.
    layer_end = max(skin_mm + np.sqrt(3) * data.spacing_mm, gap_mm or 0.0)
    patches, _ = _label(paint & (distance > skin_mm) & (distance <= layer_end))
    # Keep only patches whose own way back to the wall is short; a vessel that merely
    # passes by at this distance is not leaving the aorta here.
    if gap_mm is None:
        inner, _ = _label(paint & (distance <= layer_end))
        at_wall = np.unique(inner[paint & (distance <= 1.5 * data.spacing_mm)])
        patches[~np.isin(inner, at_wall[at_wall > 0])] = 0

    outside = paint & (distance > skin_mm)
    labels = watershed(np.zeros(paint.shape, dtype=np.uint8), patches, mask=outside, connectivity=3)
    out = []
    for label, window in enumerate(ndimage.find_objects(labels), start=1):
        if window is None:
            continue
        offset = np.array([s.start for s in window]) + corner
        voxels = np.argwhere(labels[window] == label) + offset
        start = np.argwhere(patches[window] == label) + offset
        # A vessel running beside the aorta gives a long patch; it starts where the way
        # back to the wall is shortest, not in the middle of that run.
        back = data.travel_mm[tuple(start.T)]
        if not np.isfinite(back).any():  # dimmer than the cutoff all the way
            back = data.distance_mm[tuple(start.T)]
        start = start[back <= back.min() + data.spacing_mm]
        out.append(_candidate(data, voxels, start))
    return out


def thick_parts(binary: np.ndarray, radius_vox: float) -> np.ndarray:
    """The parts of a shape that a ball of this radius fits inside (a morphological opening)."""
    depth = cast(np.ndarray, ndimage.distance_transform_edt(binary))
    core = depth > radius_vox
    if not core.any():
        return np.zeros_like(binary)
    return cast(np.ndarray, ndimage.distance_transform_edt(~core)) <= radius_vox


# --------------------------------------------------------------------------- wavefront details


@dataclass(eq=False)
class _Limb:
    """One patch being followed outward. ``own`` holds its accepted voxels, ripple by ripple."""

    branch: int
    areas: list[float] = field(default_factory=list)  # accepted ripples so far, mm^2
    own: list[np.ndarray] = field(default_factory=list)
    waiting: list[np.ndarray] = field(default_factory=list)  # ballooned, not yet a sure leak

    def extend(self) -> _Limb:
        """A continuation in the next ripple: the same history, no voxels of its own yet."""
        return _Limb(self.branch, areas=self.areas[-3:], waiting=list(self.waiting))

    def accept(
        self, voxels: np.ndarray, area: float, factor: float, patience: int, widest: float
    ) -> bool:
        """Add a ripple; False if the limb stops here (its ballooned ripples are dropped)."""
        if area > widest:
            return False
        if self.areas:
            usual = max(float(np.median(self.areas[-3:])), MIN_AREA_MM2)
            if area > factor * usual:
                self.waiting.append(voxels)
                return len(self.waiting) < patience
        # Back to normal: a bump, not a leak.
        self.own += [*self.waiting, voxels]
        self.areas.append(area)
        self.waiting = []
        return True


def _parents(labels: np.ndarray, count: int, owner: np.ndarray) -> dict[int, dict[int, np.ndarray]]:
    """For each patch, the limbs of the previous ripple it touches, with their voxels."""
    out: dict[int, dict[int, np.ndarray]] = {n: {} for n in range(1, count + 1)}
    voxels = np.argwhere(owner > 0)
    if count == 0 or len(voxels) == 0:
        return out
    shape = np.array(labels.shape)
    pairs: dict[tuple[int, int], list[np.ndarray]] = {}
    for step in np.argwhere(_TOUCHING) - 1:
        there = voxels + step
        ok = ((there >= 0) & (there < shape)).all(axis=1)
        found = labels[tuple(there[ok].T)]
        mine = owner[tuple(voxels[ok].T)]
        for patch, limb in {(int(a), int(b)) for a, b in zip(found, mine, strict=True) if a > 0}:
            pairs.setdefault((patch, limb), []).append(
                voxels[ok][(found == patch) & (mine == limb)]
            )
    for (patch, limb), parts in pairs.items():
        out[patch][limb] = np.unique(np.concatenate(parts), axis=0)
    return out


def _share_out(
    voxels: np.ndarray, parents: dict[int, np.ndarray], limbs: list[_Limb]
) -> list[tuple[int, np.ndarray]]:
    """Which limbs (positions) a patch continues; split when different branches run together."""
    by_branch: dict[int, tuple[int, np.ndarray]] = {}
    for number, touching in parents.items():
        branch = limbs[number - 1].branch
        if branch not in by_branch or len(touching) > len(by_branch[branch][1]):
            by_branch[branch] = (number - 1, touching)
    options = list(by_branch.values())
    if len(options) <= 1:  # none at all if what led here was stopped
        return [(position, voxels) for position, _ in options]
    distances = np.stack([KDTree(touching).query(voxels)[0] for _, touching in options])
    nearest = distances.argmin(axis=0)
    return [
        (position, voxels[nearest == n])
        for n, (position, _) in enumerate(options)
        if (nearest == n).any()
    ]


# --------------------------------------------------------------------------- small helpers


def _label(binary: np.ndarray) -> tuple[np.ndarray, int]:
    labels, count = cast(tuple[np.ndarray, int], ndimage.label(binary, structure=_TOUCHING))
    return labels, count


def _big_pieces(binary: np.ndarray, min_voxels: float) -> np.ndarray:
    labels, _ = _label(binary)
    sizes = np.bincount(labels.ravel())
    big = sizes > min_voxels
    big[0] = False
    return big[labels]


def _bounding_box(binary: np.ndarray) -> tuple[slice, ...]:
    out = []
    for axis in range(binary.ndim):
        others = tuple(a for a in range(binary.ndim) if a != axis)
        where = np.flatnonzero(binary.any(axis=others))
        out.append(slice(int(where[0]), int(where[-1]) + 1))
    return tuple(out)


def _candidate(data: DetectInput, voxels: np.ndarray, first_patch: np.ndarray) -> Candidate:
    """A candidate whose start is the aorta wall point nearest the middle of its first patch."""
    middle = first_patch.mean(axis=0)
    wall = data.wall_voxels
    nearest = wall[int(np.argmin(((wall - middle) ** 2).sum(axis=1)))]
    return Candidate(start_mm=data.to_mm(nearest), voxels=voxels)
