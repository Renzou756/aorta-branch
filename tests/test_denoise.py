"""Tests for the denoiser registry (``aorta_branch.denoise``), on synthetic volumes only.

They check the mechanics the plan asks for: the grid is kept, ``none`` is exact,
each method lowers noise in a flat region, the edge-preserving methods keep a
step edge in place, spatial settings are in mm on any voxel shape, and intensity
settings scale with the noise. They do not say which method is best; that is the
user's visual choice in PR 3.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import SimpleITK as sitk

import phantoms
from aorta_branch import config, denoise, io, preprocess
from test_preprocess import aorta_scene

METHODS = ["gaussian", "bilateral", "anisotropic_diffusion", "nl_means"]
EDGE_PRESERVING = ["bilateral", "anisotropic_diffusion", "nl_means"]


def default_params(method: str) -> dict:
    return dict(config.load_config().denoise.params.get(method, {}))


def run(image: sitk.Image, method: str, noise_sd: float = 20.0, **overrides):
    params = default_params(method) | overrides
    return denoise.denoise(image, noise_sd, method, params)


def interior(array: np.ndarray, margin: int = 4) -> np.ndarray:
    return array[margin:-margin, margin:-margin, margin:-margin]


# --------------------------------------------------------------------------- grid and identity


@pytest.mark.parametrize("method", ["none", *METHODS])
def test_every_method_keeps_the_grid(method):
    image = phantoms.make_grid(
        (30, 28, 20),
        (0.7, 0.8, 1.2),
        (-5.0, 3.0, 50.0),
        phantoms.rotation_about_axis("x", 4.4),
        40.0,
    )
    image = phantoms.add_noise(image, 20.0, seed=1)

    out, _ = run(image, method)

    assert io.grid_mismatches(out, image, atol=0.0) == []
    assert out.GetSize() == image.GetSize()
    assert out.GetPixelID() == sitk.sitkFloat32


def test_none_is_exact_identity():
    image = phantoms.add_noise(phantoms.make_grid((20, 20, 20), fill_hu=40.0), 20.0, seed=0)
    out, resolved = denoise.denoise(image, 20.0, "none", {})
    assert np.array_equal(sitk.GetArrayFromImage(out), sitk.GetArrayFromImage(image))
    assert resolved == {}


# --------------------------------------------------------------------------- noise and edges


@pytest.mark.parametrize("method", METHODS)
def test_each_method_lowers_noise_in_a_flat_region(method):
    image = phantoms.make_grid((40, 40, 32), (0.7, 0.7, 0.8), fill_hu=40.0)
    image = phantoms.add_noise(image, 20.0, seed=2)
    before = interior(sitk.GetArrayFromImage(image)).std()

    out, _ = run(image, method, noise_sd=20.0)

    after = interior(sitk.GetArrayFromImage(out)).std()
    assert after < 0.8 * before


def half_max_position(profile: np.ndarray, low: float, high: float) -> float:
    """Continuous index where a rising profile first crosses the midpoint of low and high."""
    mid = (low + high) / 2
    i = int(np.argmax(profile >= mid))
    return (i - 1) + (mid - profile[i - 1]) / (profile[i] - profile[i - 1])


@pytest.mark.parametrize("method", EDGE_PRESERVING)
def test_edge_preserving_methods_keep_a_step_edge_in_place(method):
    """Tissue (40 HU) next to blood (400 HU): the half-way point moves at most one voxel."""
    image = phantoms.make_grid((60, 30, 24), (0.7, 0.7, 0.8), fill_hu=40.0)
    image = phantoms.add_region(image, ((30, 0, 0), (60, 30, 24)), 400.0)  # edge at x index 29.5
    image = phantoms.add_noise(image, 20.0, seed=3)

    out, _ = run(image, method, noise_sd=20.0)

    profile = interior(sitk.GetArrayFromImage(out)).mean(axis=(0, 1))  # along x, from index 4
    edge = half_max_position(profile, 40.0, 400.0) + 4
    assert abs(edge - 29.5) <= 1.0


# --------------------------------------------------------------------------- spatial settings in mm


def smooth_blob(spacing, width_mm: float = 24.0, sigma_mm: float = 1.0) -> sitk.Image:
    """A Gaussian blob of known width at the centre of a grid with the given spacing."""
    size = [int(round(width_mm / s)) + 1 for s in spacing]
    image = phantoms.make_grid(size, spacing, (0.0, 0.0, 0.0), fill_hu=0.0)
    centre = [(n - 1) * s / 2 for n, s in zip(size, spacing, strict=True)]
    xyz = phantoms.physical_coordinates(image) - np.asarray(centre)
    array = 1000.0 * np.exp(-np.sum(xyz**2, axis=-1) / (2 * sigma_mm**2))
    out = sitk.GetImageFromArray(array.astype(np.float32))
    out.CopyInformation(image)
    return out


def spread_mm2(image: sitk.Image) -> np.ndarray:
    """Variance (mm^2) of the image's mass along x, y and z."""
    array = sitk.GetArrayFromImage(image).astype(float)
    result = []
    for axis_np, axis_xyz in ((2, 0), (1, 1), (0, 2)):
        coords = np.arange(array.shape[axis_np]) * image.GetSpacing()[axis_xyz]
        profile = array.sum(axis=tuple(a for a in range(3) if a != axis_np))
        mean = (profile * coords).sum() / profile.sum()
        result.append((profile * (coords - mean) ** 2).sum() / profile.sum())
    return np.asarray(result)


def added_reach_mm(image: sitk.Image, method: str, **params) -> np.ndarray:
    """How far (sigma, mm) the method spreads a blob along x, y and z."""
    out, _ = denoise.denoise(image, 1.0, method, params)
    return np.sqrt(spread_mm2(out) - spread_mm2(image))


CUBIC = (0.5, 0.5, 0.5)
NON_CUBIC = (0.5, 0.5, 1.0)


def test_gaussian_reach_is_the_same_in_mm_on_cubic_and_non_cubic_voxels():
    for spacing in (CUBIC, NON_CUBIC):
        reach = added_reach_mm(smooth_blob(spacing), "gaussian", sigma_mm=1.0)
        assert reach == pytest.approx([1.0, 1.0, 1.0], rel=0.05)


def test_bilateral_reach_is_the_same_in_mm_on_cubic_and_non_cubic_voxels():
    # A huge range sigma turns off the edge test, leaving the spatial part alone.
    for spacing in (CUBIC, NON_CUBIC):
        reach = added_reach_mm(
            smooth_blob(spacing), "bilateral", domain_sigma_mm=1.0, range_sigma_k=1e6
        )
        assert reach == pytest.approx([1.0, 1.0, 1.0], rel=0.05)


def test_diffusion_reach_is_exact_along_the_finest_axis_and_as_recorded_elsewhere():
    """The documented limitation: on longer voxel sides diffusion reaches further."""
    for spacing in (CUBIC, NON_CUBIC):
        image = smooth_blob(spacing)
        out, resolved = denoise.denoise(
            image, 1.0, "anisotropic_diffusion", {"sigma_mm": 1.0, "conductance": 1e6}
        )
        reach = np.sqrt(spread_mm2(out) - spread_mm2(image))
        assert reach[0] == pytest.approx(1.0, rel=0.05)  # finest axis
        assert reach == pytest.approx(resolved["reach_mm_xyz"], rel=0.05)
    assert resolved["reach_mm_xyz"] == pytest.approx([1.0, 1.0, math.sqrt(2.0)])


def test_diffusion_time_step_respects_the_stability_limit():
    for spacing in ((0.625, 0.625, 0.8), (1.5, 1.5, 1.5)):
        schedule = denoise.diffusion_schedule(spacing, sigma_mm=1.0)
        assert schedule["time_step"] <= schedule["stability_limit"]
        total = schedule["time_step"] * schedule["iterations"]
        assert total == pytest.approx(1.0 / (2 * min(spacing)))


def test_nl_means_converts_mm_with_the_mean_voxel_size_and_records_the_real_extent():
    image = phantoms.add_noise(phantoms.make_grid((24, 24, 12), NON_CUBIC, fill_hu=40.0), 20, 0)
    _, resolved = run(image, "nl_means", patch_mm=3.0, search_mm=4.5)

    mean_spacing = np.mean(NON_CUBIC)  # 0.667 mm
    assert resolved["patch_voxels"] == 5  # 3.0 / 0.667 = 4.5 -> nearest odd number
    assert resolved["search_voxels"] == round(4.5 / mean_spacing)  # 7
    assert resolved["patch_mm_xyz"] == pytest.approx([2.5, 2.5, 5.0])
    assert resolved["search_mm_xyz"] == pytest.approx([3.5, 3.5, 7.0])


def test_nl_means_extent_is_the_same_in_mm_on_cubic_voxels_of_any_size():
    for s in (0.5, 0.75, 1.5):
        image = phantoms.add_noise(phantoms.make_grid((16, 16, 16), (s, s, s), fill_hu=40.0), 20, 0)
        _, resolved = run(image, "nl_means", patch_mm=3.0, search_mm=4.5)
        assert resolved["patch_mm_xyz"][0] == pytest.approx(3.0, abs=s)
        assert resolved["search_mm_xyz"][0] == pytest.approx(4.5, abs=s / 2)


def test_odd_voxels():
    assert [denoise.odd_voxels(mm, 1.0) for mm in (1.0, 3.0, 4.0, 4.9, 5.0, 7.2)] == [
        3,
        3,
        5,
        5,
        5,
        7,
    ]


# --------------------------------------------------------------------------- intensity settings


def test_intensity_settings_scale_with_the_noise():
    image = phantoms.add_noise(phantoms.make_grid((16, 16, 16), fill_hu=40.0), 20, 0)
    for noise_sd in (10.0, 40.0):
        _, bilateral = run(image, "bilateral", noise_sd=noise_sd, range_sigma_k=2.0)
        _, nlm = run(image, "nl_means", noise_sd=noise_sd, h_k=0.8)
        assert bilateral["range_sigma_hu"] == pytest.approx(2.0 * noise_sd)
        assert nlm["h_hu"] == pytest.approx(0.8 * noise_sd)


# --------------------------------------------------------------------------- parameters


@pytest.mark.parametrize("method", METHODS)
def test_unknown_or_missing_parameters_are_refused(method):
    image = phantoms.make_grid((8, 8, 8), fill_hu=40.0)
    params = default_params(method)
    with pytest.raises(ValueError, match="unknown"):
        denoise.denoise(image, 20.0, method, params | {"typo": 1})
    with pytest.raises(ValueError, match="missing"):
        denoise.denoise(image, 20.0, method, dict(list(params.items())[1:]))


def test_unknown_method_is_refused():
    image = phantoms.make_grid((8, 8, 8), fill_hu=40.0)
    with pytest.raises(ValueError, match="Unknown denoising method"):
        denoise.denoise(image, 20.0, "median", {})


@pytest.mark.parametrize("method", METHODS)
def test_prepare_runs_each_method_set_through_the_config(method):
    loaded = config.load_config()
    base = replace(loaded, denoise=replace(loaded.denoise, method="none"))
    cfg = replace(base, denoise=replace(base.denoise, method=method))
    image, mask, _, _ = aorta_scene(noise_sd=20.0)

    prepared = preprocess.prepare(image, mask, cfg, "synthetic")

    assert prepared.report.denoise.method == method
    assert prepared.report.denoise.params  # resolved settings are recorded
    if method != "none":
        assert prepared.report.config_hash != base.hash
