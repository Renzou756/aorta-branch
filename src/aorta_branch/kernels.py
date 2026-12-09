"""OOF, the branch-finding method: score how tube-like each voxel is, then keep the strong ones.

:func:`oof_score` is optimally oriented flux: put a sphere on the voxel and measure how
fast brightness drops through its surface, in every direction at once. It works on a scale
where this patient's tissue is 0 and blood is 1, so one setting means the same thing in
every patient. Each tube size is tried and the best score kept. The strong voxels are then
counted as candidates where they cross a thin layer just outside the aorta
(:func:`candidates_from_paint`).

Every size needs a 3x3 matrix per voxel. The matrices are made by multiplying the
image's Fourier transform (one multiplication per matrix entry), and kept only for
voxels bright enough to matter.

Array order is ``[z, y, x]``; points in mm are ``(x, y, z)``, as in SimpleITK.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import cast

import numpy as np
from scipy import fft, ndimage
from scipy.special import j1
from skimage.segmentation import watershed

from aorta_branch.config import DetectConfig
from aorta_branch.detect import Candidate, DetectInput, merge_touching

#: Brighter than this many times blood (above tissue) counts as this bright, so bone's
#: hard shell does not drown out vessels.
BRIGHT_CAP = 1.3

#: Extra voxels copied around the region, so opposite sides do not mix in the transform.
_PAD = 12

#: Voxels whose matrices are solved at once, to keep memory in check.
_CHUNK = 1_000_000

_TOUCHING = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity


# --------------------------------------------------------------------------- the method


def oof(data: DetectInput, cfg: DetectConfig) -> list[Candidate]:
    """Candidates from the OOF score."""
    return _candidates(data, cfg, oof_score, cfg.kernels.oof_threshold)


def oof_score(level: np.ndarray, want: np.ndarray, radii_vox: np.ndarray) -> np.ndarray:
    """Best OOF score over all sizes, at the wanted voxels.

    Scaled so that the middle of an ideal tube of blood, as wide as the sphere, scores 1.
    """
    best = np.zeros(int(want.sum()), dtype=np.float32)
    for radius, piece, ordered in _eigenvalues(level, want, radii_vox, oof_profile):
        # Both crosswise directions must lose brightness; the weaker one decides, so an
        # edge or a plate (which loses it one way only) scores near zero.
        score = np.maximum(-ordered[1], 0.0) / oof_ideal(radius)
        best[piece] = np.maximum(best[piece], score)
    return best


# --------------------------------------------------------------------------- shared steps


def _candidates(
    data: DetectInput,
    cfg: DetectConfig,
    score: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    threshold: float,
) -> list[Candidate]:
    k = cfg.kernels
    level = normalised(data)
    want = data.allowed & (level >= k.dim_limit)
    if not want.any():
        return []
    margin = int(np.ceil(max(k.radii_mm) / data.spacing_mm)) + _PAD
    box = _box_with_margin(want | data.aorta, margin)
    strong = np.zeros(want.shape, dtype=bool)
    values = score(level[box], want[box], np.asarray(k.radii_mm) / data.spacing_mm)
    strong[want] = values >= threshold  # `want` lies inside the box, in the same order
    found = candidates_from_paint(data, strong, k.skin_mm, gap_mm=k.gap_mm)
    return merge_touching(data, found) if k.merge_touching else found


def normalised(data: DetectInput) -> np.ndarray:
    """The image with this patient's tissue at 0 and blood at 1, capped at both ends."""
    lv = data.levels
    scaled = (data.image_hu - lv.tissue_hu) / (lv.blood_hu - lv.tissue_hu)
    return np.clip(scaled, 0.0, BRIGHT_CAP).astype(np.float32)


def _matrices(
    level: np.ndarray,
    want: np.ndarray,
    sizes: np.ndarray,
    profile: Callable[[np.ndarray, float], np.ndarray],
) -> Iterator[tuple[float, list[np.ndarray]]]:
    """For each size, the six entries ``zz, yy, xx, zy, zx, yx`` at the wanted voxels.

    Entry ``ij`` is the image filtered by ``k_i * k_j * profile(|k|, size)``.
    """
    padded = np.pad(level, _PAD, mode="edge")
    shape = tuple(fft.next_fast_len(n, real=True) for n in padded.shape)
    spectrum = cast(np.ndarray, fft.rfftn(padded, s=shape, workers=-1))
    frequency = [2 * np.pi * fft.fftfreq(n) for n in shape[:2]]
    frequency.append(2 * np.pi * fft.rfftfreq(shape[2]))
    grid = [
        f.astype(np.float32).reshape([-1 if a == axis else 1 for a in range(3)])
        for axis, f in enumerate(frequency)
    ]
    length = np.sqrt(grid[0] ** 2 + grid[1] ** 2 + grid[2] ** 2)
    inner = tuple(slice(_PAD, _PAD + n) for n in level.shape)
    for size in sizes:
        weighted = spectrum * profile(length, float(size)).astype(np.float32)
        entries = []
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            back = cast(np.ndarray, fft.irfftn(weighted * grid[i] * grid[j], s=shape, workers=-1))
            entries.append(back[inner][want])
        yield float(size), entries


def _eigenvalues(
    level: np.ndarray,
    want: np.ndarray,
    sizes: np.ndarray,
    profile: Callable[[np.ndarray, float], np.ndarray],
) -> Iterator[tuple[float, slice, np.ndarray]]:
    """For each size, the ascending eigenvalues, a manageable number of voxels at a time."""
    for size, entries in _matrices(level, want, sizes, profile):
        for first in range(0, len(entries[0]), _CHUNK):
            piece = slice(first, first + _CHUNK)
            yield size, piece, symmetric_eigenvalues(*(e[piece] for e in entries))


def oof_profile(k: np.ndarray, radius: float, sigma: float = 1.0) -> np.ndarray:
    """OOF's filter: the flux out of a sphere, per unit of its area, lightly blurred."""
    x = k * radius
    with np.errstate(divide="ignore", invalid="ignore"):
        ball = (np.sin(x) - x * np.cos(x)) / (k**3 * radius**2)
    ball = np.where(x < 1e-2, radius / 3, ball)  # the limit at k = 0
    return -ball * np.exp(-0.5 * (k * sigma) ** 2)


def oof_ideal(radius: float, sigma: float = 1.0) -> float:
    """The flux at the middle of an ideal tube of brightness 1 and the sphere's own radius."""
    k = np.linspace(1e-4, 10.0 / sigma, 4000)
    integrand = k**2 * -oof_profile(k, radius, sigma) * j1(k * radius)
    return float(radius / 2 * np.trapezoid(integrand, k))


def symmetric_eigenvalues(
    zz: np.ndarray, yy: np.ndarray, xx: np.ndarray, zy: np.ndarray, zx: np.ndarray, yx: np.ndarray
) -> np.ndarray:
    """Eigenvalues of many symmetric 3x3 matrices, ascending, shape ``(3, n)``.

    The closed-form (trigonometric) solution, much faster than a general solver.
    """
    zz, yy, xx, zy, zx, yx = (np.asarray(a, dtype=np.float64) for a in (zz, yy, xx, zy, zx, yx))
    mean = (zz + yy + xx) / 3
    off = zy**2 + zx**2 + yx**2
    a, b, c = zz - mean, yy - mean, xx - mean
    p = np.sqrt((a**2 + b**2 + c**2 + 2 * off) / 6)
    safe = np.where(p > 0, p, 1.0)
    det = a * (b * c - yx**2) - zy * (zy * c - yx * zx) + zx * (zy * yx - b * zx)
    angle = np.arccos(np.clip(det / (2 * safe**3), -1, 1)) / 3
    high = mean + 2 * p * np.cos(angle)
    low = mean + 2 * p * np.cos(angle + 2 * np.pi / 3)
    return np.stack([low, 3 * mean - high - low, high])


def _box_with_margin(binary: np.ndarray, margin: int) -> tuple[slice, ...]:
    where = np.argwhere(binary)
    low = np.maximum(where.min(axis=0) - margin, 0)
    high = np.minimum(where.max(axis=0) + margin + 1, binary.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))


# --------------------------------------------------------------------------- counting candidates


def candidates_from_paint(
    data: DetectInput, paint: np.ndarray, skin_mm: float, gap_mm: float
) -> list[Candidate]:
    """One candidate per separate painted patch, counted ``skin_mm`` away from the mask.

    Patches joined further out (because two branches touch) stay separate: each painted
    voxel goes to the patch it is nearest to along the paint. Paint need not touch the
    wall: it counts if it comes within ``gap_mm`` (OOF is weak right at the wall).
    """
    if not paint.any():
        return []
    box = _box_with_margin(paint, 0)
    paint, distance = paint[box], data.distance_mm[box]
    corner = np.array([s.start for s in box])

    # A patch is a thin layer, just thick enough (a voxel's diagonal) not to fall apart.
    layer_end = max(skin_mm + np.sqrt(3) * data.spacing_mm, gap_mm)
    patches, _ = _label(paint & (distance > skin_mm) & (distance <= layer_end))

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


def _label(binary: np.ndarray) -> tuple[np.ndarray, int]:
    labels, count = cast(tuple[np.ndarray, int], ndimage.label(binary, structure=_TOUCHING))
    return labels, count


def _candidate(data: DetectInput, voxels: np.ndarray, first_patch: np.ndarray) -> Candidate:
    """A candidate whose start is the aorta wall point nearest the middle of its first patch."""
    middle = first_patch.mean(axis=0)
    wall = data.wall_voxels
    nearest = wall[int(np.argmin(((wall - middle) ** 2).sum(axis=1)))]
    return Candidate(start_mm=data.to_mm(nearest), voxels=voxels)
