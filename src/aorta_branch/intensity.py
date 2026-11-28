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

from aorta_branch import mask as mask_ops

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


def lumen_stats(
    image: np.ndarray,
    signed_distance: np.ndarray,
    depth_mm: float = 2.0,
    valid: np.ndarray | None = None,
) -> dict:
    """HU of blood inside the aorta, from voxels at least ``depth_mm`` inside the mask.

    Staying away from the wall avoids partial-volume voxels that mix blood and wall.
    If a ``valid`` mask is given (Phase 2), voxels outside it are ignored. Without
    it the result is exactly the Phase 1 measurement.
    """
    sel = signed_distance <= -depth_mm
    if valid is not None:
        sel &= valid.astype(bool)
    vals = image[sel].astype(float)
    if vals.size == 0:
        raise ValueError(f"No voxels lie {depth_mm} mm or more inside the aorta mask")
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
    tissue_hu: tuple[float, float] = SOFT_TISSUE_HU,
    valid: np.ndarray | None = None,
) -> dict:
    """Noise as the median local standard deviation over soft tissue near the aorta.

    For each voxel, compute the mean and SD of HU in a small window (about
    ``window_mm`` wide). Keep voxels outside the aorta whose local mean is soft
    tissue (``tissue_hu``, -50 to 100 HU by default). In a uniform region the
    local SD is just noise; taking the median ignores windows that straddle an
    edge. No hand-drawn region is needed, so it is the same procedure for every case.

    If a ``valid`` mask is given (Phase 2), only windows made entirely of valid
    voxels are used, so replaced fill values never leak into the estimate.
    Without it the result is exactly the Phase 1 measurement.
    """
    size = tuple(max(3, 2 * math.floor(window_mm / s / 2) + 1) for s in spacing)
    img = image.astype(np.float32)
    # scipy accepts one size per axis ("int or sequence of ints" in its docs), but
    # it ships no type hints, so pyright infers ``int`` from the default ``size=3``.
    mean = ndimage.uniform_filter(img, size)  # pyright: ignore[reportArgumentType]
    mean_sq = ndimage.uniform_filter(img * img, size)  # pyright: ignore[reportArgumentType]
    local_sd = np.sqrt(np.clip(mean_sq - mean * mean, 0, None))
    lo, hi = tissue_hu
    sel = (signed_distance > 0) & (mean >= lo) & (mean <= hi)
    if valid is not None:
        valid_f = valid.astype(np.float32)
        window_valid = ndimage.uniform_filter(valid_f, size)  # pyright: ignore[reportArgumentType]
        sel &= valid.astype(bool) & (window_valid >= 1.0 - 1e-4)
    if not sel.any():
        raise ValueError("No soft-tissue voxels found outside the aorta mask")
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


def measure_levels(
    image: np.ndarray,
    mask: np.ndarray,
    spacing: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    lumen_depth_mm: float = 2.0,
    noise_window_mm: float = 4.0,
    tissue_hu: tuple[float, float] = SOFT_TISSUE_HU,
    cutoff_fraction: float = 0.5,
) -> dict:
    """The patient's own blood level, tissue level, noise, CNR and the cutoff between them.

    The same estimators as Phase 1 (``outputs/phase1/cases.csv``), in one call:

    * ``blood_hu``: median HU at least ``lumen_depth_mm`` inside the mask
      (:func:`lumen_stats`, Phase 1's ``lumen_median_hu``);
    * ``tissue_hu`` and ``noise_sd_hu``: from :func:`noise_estimate`
      (Phase 1's ``tissue_median_hu`` and ``noise_sd_hu``);
    * ``cnr``: :func:`contrast_to_noise`;
    * ``cutoff_hu = tissue + cutoff_fraction * (blood - tissue)``: recorded for
      the Phase 3 flood fill, which is where it is applied.

    With ``valid=None`` and the default settings this reproduces Phase 1 exactly.

    Args:
        image: HU values, ``[z, y, x]``.
        mask: Aorta mask on the same grid (non-zero = inside).
        spacing: Voxel spacing ``(z, y, x)`` in mm.
        valid: Optional valid-data mask; voxels where it is 0 are ignored.
    """
    sd = mask_ops.signed_distance_mm(mask > 0, spacing)
    lumen = lumen_stats(image, sd, lumen_depth_mm, valid=valid)
    noise = noise_estimate(image, sd, spacing, noise_window_mm, tissue_hu, valid=valid)
    blood = lumen["lumen_median_hu"]
    tissue = noise["tissue_median_hu"]
    if noise["noise_sd_hu"] <= 0:
        raise ValueError(
            "The image has no measurable noise in soft tissue (noise SD is 0), so the "
            "contrast-to-noise ratio is undefined. Real CT scans always have some noise."
        )
    return {
        "blood_hu": blood,
        "tissue_hu": tissue,
        "noise_sd_hu": noise["noise_sd_hu"],
        "cnr": contrast_to_noise(blood, tissue, noise["noise_sd_hu"]),
        "cutoff_hu": float(tissue + cutoff_fraction * (blood - tissue)),
        "lumen_n_voxels": lumen["lumen_n_voxels"],
        "tissue_n_voxels": noise["noise_n_voxels"],
    }
