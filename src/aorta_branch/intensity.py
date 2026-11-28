"""Area 2: intensity (Hounsfield units, HU).

How bright the contrast-filled blood is in each patient, how noisy each scan
is, and how much of the tissue around the aorta is as bright as blood (which is
where false branches could come from: bone, calcium, other vessels).

Functions take numpy arrays in ``[z, y, x]`` order and the signed distance map
from :func:`aorta_branch.mask.signed_distance_mm`.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

#: HU range treated as soft tissue for the noise estimate.
SOFT_TISSUE_HU = (-50.0, 100.0)


def value_range(image: np.ndarray) -> dict:
    """Minimum, maximum, and how common the minimum is.

    A minimum shared by many voxels (often -1024, -2048 or -3024) is usually a
    fill value for the area outside the scanner's circular field of view, not
    real tissue.
    """
    vmin, vmax = int(image.min()), int(image.max())
    return {
        "hu_min": vmin,
        "hu_max": vmax,
        "hu_min_fraction": float(np.mean(image == vmin)),
    }


def lumen_stats(image: np.ndarray, signed_distance: np.ndarray, depth_mm: float = 2.0) -> dict:
    """HU of blood inside the aorta, from voxels at least ``depth_mm`` inside the mask.

    Staying away from the wall avoids partial-volume voxels that mix blood and wall.
    """
    vals = image[signed_distance <= -depth_mm].astype(float)
    p5, p25, p50, p75, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
    return {
        "lumen_n_voxels": int(vals.size),
        "lumen_mean_hu": float(vals.mean()),
        "lumen_sd_hu": float(vals.std()),
        "lumen_p5_hu": float(p5),
        "lumen_p25_hu": float(p25),
        "lumen_median_hu": float(p50),
        "lumen_p75_hu": float(p75),
        "lumen_p95_hu": float(p95),
    }


def noise_estimate(
    image: np.ndarray,
    signed_distance: np.ndarray,
    spacing: np.ndarray,
    window_mm: float = 4.0,
) -> dict:
    """Noise as the median local standard deviation over soft tissue near the aorta.

    For each voxel, compute the mean and SD of HU in a small window (about
    ``window_mm`` wide). Keep voxels outside the aorta whose local mean is soft
    tissue (-50 to 100 HU). In a uniform region the local SD is just noise;
    taking the median ignores windows that straddle an edge. No hand-drawn
    region is needed, so it is the same procedure for every case.
    """
    size = tuple(max(3, 2 * math.floor(window_mm / s / 2) + 1) for s in spacing)
    img = image.astype(np.float32)
    # scipy accepts one size per axis ("int or sequence of ints" in its docs), but
    # it ships no type hints, so pyright infers ``int`` from the default ``size=3``.
    mean = ndimage.uniform_filter(img, size)  # pyright: ignore[reportArgumentType]
    mean_sq = ndimage.uniform_filter(img * img, size)  # pyright: ignore[reportArgumentType]
    local_sd = np.sqrt(np.clip(mean_sq - mean * mean, 0, None))
    lo, hi = SOFT_TISSUE_HU
    sel = (signed_distance > 0) & (mean >= lo) & (mean <= hi)
    return {
        "noise_sd_hu": float(np.median(local_sd[sel])),
        "tissue_median_hu": float(np.median(img[sel])),
        "noise_n_voxels": int(sel.sum()),
        "noise_window_vox": "x".join(str(s) for s in size[::-1]),
    }


def peri_aortic_histogram(
    image: np.ndarray,
    signed_distance: np.ndarray,
    bright_threshold_hu: float,
    outer_mm: float = 30.0,
    bins: np.ndarray | None = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """HU histogram of the shell 0-``outer_mm`` outside the aorta, and the bright fraction.

    ``bright_threshold_hu`` is normally the patient's lumen 5th percentile, so
    "bright" means "as bright as blood". Bright voxels near the aorta are branch
    lumens, bone, calcified plaque or other contrast-filled structures.

    Returns ``(metrics, counts, bin_edges)``.
    """
    if bins is None:
        bins = np.arange(-300, 1510, 10)
    shell = (signed_distance > 0) & (signed_distance <= outer_mm)
    vals = image[shell]
    counts, edges = np.histogram(vals, bins=bins)
    metrics = {
        "shell_n_voxels": int(vals.size),
        "shell_bright_fraction": float(np.mean(vals >= bright_threshold_hu)),
        "shell_very_bright_fraction": float(np.mean(vals >= 700)),
    }
    return metrics, counts, edges


def contrast_to_noise(lumen_median_hu: float, tissue_median_hu: float, noise_sd_hu: float) -> float:
    """(Blood - soft tissue) / noise: how clearly contrast-filled vessels stand out."""
    return float((lumen_median_hu - tissue_median_hu) / noise_sd_hu)
