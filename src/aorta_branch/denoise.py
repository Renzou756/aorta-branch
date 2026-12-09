"""Phase 2 step 6: denoising, as a registry of interchangeable methods.

Every method has the same signature, ``(image, noise_sd_hu, params) ->
(image, resolved_params)``, and follows three rules (docs/phase2_plan.md, section 6):

* it works on float32 and returns an image with the same size, spacing, origin
  and direction;
* spatial settings are given in **mm** and converted with the image's own
  spacing, because voxels are not cubic and differ between scans;
* intensity settings are given as multiples of the patient's measured noise SD,
  so the same config adapts to quiet and noisy scans.

``resolved_params`` records what was actually used on this scan (sigmas in HU,
voxel counts, the reach in mm along each axis), and goes into ``report.json``.

Which method is used was the user's choice, from side-by-side figures (Phase 2
PR 3): the frozen config selects anisotropic diffusion.

**Known limitation on non-cubic voxels.** Gaussian and bilateral smoothing reach
the same distance in mm along every axis. The two other methods cannot, with the
libraries used here:

* SimpleITK's anisotropic diffusion takes the spacing into account, but it
  spreads further along longer voxel sides, roughly in proportion to the square
  root of the side length (measured: twice the voxel length gave twice the
  variance). It is set up so the requested reach is exact along the finest axis;
  the reach along every axis is recorded.
* scikit-image's non-local means takes one patch size and search distance, in
  voxels, for all axes. They are converted from mm with the mean voxel size, and
  the patch size and search distance in mm along every axis are recorded.

In this dataset voxels are close to cubic (the 1.5 mm scans exactly, the fine
scans within a side ratio of about 1.3), so the difference between axes is at
most about 15%.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import SimpleITK as sitk
from skimage.restoration import denoise_nl_means

#: A denoiser: ``(image, noise_sd_hu, params) -> (image, resolved_params)``.
Denoiser = Callable[[sitk.Image, float, Mapping[str, Any]], tuple[sitk.Image, dict]]

#: Safety factor below the explicit-scheme stability limit of anisotropic diffusion.
_DIFFUSION_STABILITY_FACTOR = 0.99


def _check_params(method: str, params: Mapping[str, Any], expected: set[str]) -> None:
    unknown = sorted(set(params) - expected)
    missing = sorted(expected - set(params))
    if unknown or missing:
        raise ValueError(
            f"Denoising method {method!r} needs parameters {sorted(expected)}; "
            f"unknown: {unknown}, missing: {missing}"
        )


def _float32(image: sitk.Image) -> sitk.Image:
    return sitk.Cast(image, sitk.sitkFloat32)


def _same_grid(out: sitk.Image, reference: sitk.Image) -> sitk.Image:
    out = _float32(out)
    out.CopyInformation(reference)
    return out


# --------------------------------------------------------------------------- methods


def denoise_none(
    image: sitk.Image, noise_sd_hu: float, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """No denoising: the image is returned unchanged."""
    _check_params("none", params, set())
    return image, {}


def denoise_gaussian(
    image: sitk.Image, noise_sd_hu: float, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """Gaussian smoothing (``SmoothingRecursiveGaussian``), ``sigma_mm`` in physical mm.

    Smooths everything, edges included. It is the simple baseline the
    edge-preserving methods are compared against.
    """
    _check_params("gaussian", params, {"sigma_mm"})
    sigma = float(params["sigma_mm"])
    out = sitk.SmoothingRecursiveGaussian(_float32(image), [sigma] * image.GetDimension())
    return _same_grid(out, image), {"sigma_mm": sigma}


def denoise_bilateral(
    image: sitk.Image, noise_sd_hu: float, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """Bilateral filter: averages nearby voxels, but only those of similar brightness.

    * ``domain_sigma_mm``: how far it reaches, in physical mm.
    * ``range_sigma_k``: how different two values may be and still be averaged,
      as a multiple of the patient's noise SD (``range_sigma = k x noise_sd``).
      Differences much larger than the noise, such as blood against tissue, are
      left alone, so edges are kept.
    """
    _check_params("bilateral", params, {"domain_sigma_mm", "range_sigma_k"})
    domain = float(params["domain_sigma_mm"])
    range_sigma = float(params["range_sigma_k"]) * noise_sd_hu
    out = sitk.Bilateral(_float32(image), domain, range_sigma)
    resolved = {
        "domain_sigma_mm": domain,
        "range_sigma_k": float(params["range_sigma_k"]),
        "range_sigma_hu": range_sigma,
    }
    return _same_grid(out, image), resolved


def diffusion_schedule(spacing: tuple[float, ...], sigma_mm: float) -> dict:
    """Time step and iteration count for anisotropic diffusion reaching ``sigma_mm``.

    In flat regions (where it acts like plain diffusion), SimpleITK's diffusion
    with image spacing spreads a point by a variance of ``2 x T x spacing`` mm^2
    along each axis, where ``T`` is the total time (time step x iterations). So
    ``T = sigma_mm^2 / (2 x finest spacing)`` makes the reach exactly ``sigma_mm``
    along the finest axis, and ``sigma_mm x sqrt(spacing / finest)`` along the others.

    The time step stays below the stability limit for 3D, ``finest spacing / 2^4``.
    """
    s_min = min(spacing)
    total_time = sigma_mm**2 / (2.0 * s_min)
    max_step = _DIFFUSION_STABILITY_FACTOR * s_min / 2 ** (len(spacing) + 1)
    iterations = max(1, math.ceil(total_time / max_step))
    return {
        "time_step": total_time / iterations,
        "iterations": iterations,
        "stability_limit": s_min / 2 ** (len(spacing) + 1),
        "reach_mm_xyz": [sigma_mm * math.sqrt(s / s_min) for s in spacing],
    }


def denoise_anisotropic_diffusion(
    image: sitk.Image, noise_sd_hu: float, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """Edge-stopping diffusion (Perona-Malik, ``GradientAnisotropicDiffusion``).

    Smoothing flows freely where the image is nearly flat and is held back across
    strong edges. The gradient version is used rather than the curvature version
    (``CurvatureAnisotropicDiffusion``): curvature-driven smoothing shrinks thin,
    strongly curved structures such as 2 mm branches, and in a spacing test it
    barely smoothed at all.

    * ``sigma_mm``: how far it reaches in flat regions, exact along the finest
      axis (see :func:`diffusion_schedule` and the module note on non-cubic voxels).
    * ``conductance``: how strong an edge must be to stop the flow. SimpleITK
      measures it relative to the image's average gradient, which in CT is mostly
      noise, so it adapts to each patient's noise without further scaling.
    """
    _check_params("anisotropic_diffusion", params, {"sigma_mm", "conductance"})
    sigma = float(params["sigma_mm"])
    conductance = float(params["conductance"])
    schedule = diffusion_schedule(image.GetSpacing(), sigma)
    f = sitk.GradientAnisotropicDiffusionImageFilter()
    f.SetTimeStep(schedule["time_step"])
    f.SetNumberOfIterations(schedule["iterations"])
    f.SetConductanceParameter(conductance)
    out = f.Execute(_float32(image))
    return _same_grid(out, image), {"sigma_mm": sigma, "conductance": conductance} | schedule


def odd_voxels(length_mm: float, spacing_mm: float, minimum: int = 3) -> int:
    """The odd number of voxels closest to ``length_mm``, at least ``minimum``."""
    n = 2 * round((length_mm / spacing_mm - 1) / 2) + 1
    return max(minimum, int(n))


def denoise_nl_means_hu(
    image: sitk.Image, noise_sd_hu: float, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """Non-local means (``skimage.restoration.denoise_nl_means``, fast mode).

    Each voxel becomes a weighted average of voxels nearby whose surrounding
    patch looks similar, so repeated structure (vessel walls, tissue texture)
    is kept while noise averages out.

    * ``patch_mm``: patch width; ``search_mm``: how far to look for similar
      patches. Both are converted to voxels with the mean voxel size (see the
      module note on non-cubic voxels); the resulting mm along each axis are recorded.
    * ``h_k``: filter strength as a multiple of the noise SD (``h = k x noise_sd``).
      The noise SD is also passed as ``sigma``, as scikit-image recommends.
    """
    _check_params("nl_means", params, {"patch_mm", "search_mm", "h_k"})
    spacing = image.GetSpacing()
    mean_spacing = float(np.mean(spacing))
    patch = odd_voxels(float(params["patch_mm"]), mean_spacing)
    search = max(1, round(float(params["search_mm"]) / mean_spacing))
    h = float(params["h_k"]) * noise_sd_hu
    values = sitk.GetArrayFromImage(_float32(image))
    smoothed = denoise_nl_means(
        values, patch_size=patch, patch_distance=search, h=h, sigma=noise_sd_hu, fast_mode=True
    )
    out = sitk.GetImageFromArray(np.asarray(smoothed, dtype=np.float32))
    resolved = {
        "patch_mm": float(params["patch_mm"]),
        "search_mm": float(params["search_mm"]),
        "h_k": float(params["h_k"]),
        "h_hu": h,
        "patch_voxels": patch,
        "search_voxels": search,
        "patch_mm_xyz": [patch * s for s in spacing],
        "search_mm_xyz": [search * s for s in spacing],
    }
    return _same_grid(out, image), resolved


# --------------------------------------------------------------------------- registry

#: Registered denoising methods, by config name.
DENOISERS: dict[str, Denoiser] = {
    "none": denoise_none,
    "gaussian": denoise_gaussian,
    "bilateral": denoise_bilateral,
    "anisotropic_diffusion": denoise_anisotropic_diffusion,
    "nl_means": denoise_nl_means_hu,
}


def denoise(
    image: sitk.Image, noise_sd_hu: float, method: str, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """Run the named method with its own ``params``; returns the image and resolved params.

    Raises:
        ValueError: unknown method, or the params do not match the method's settings.
    """
    if method not in DENOISERS:
        raise ValueError(f"Unknown denoising method {method!r}; available: {sorted(DENOISERS)}")
    return DENOISERS[method](image, noise_sd_hu, params)
