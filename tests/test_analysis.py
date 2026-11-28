"""Tests for the Phase 1 measurement modules, on synthetic shapes with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from aorta_branch import geometry, intensity, io, mask

# --------------------------------------------------------------------------- helpers

SPACING_XYZ = (0.5, 0.5, 1.0)  # anisotropic on purpose


def cylinder(
    radius_mm: float = 6.0,
    shape_zyx=(40, 60, 60),
    spacing_xyz=SPACING_XYZ,
    z_range=(5, 35),
    centre_mm=(15.0, 15.0),
) -> np.ndarray:
    """Boolean ``[z, y, x]`` array: a vertical cylinder filling slices ``z_range``."""
    nz, ny, nx = shape_zyx
    sx, sy, _ = spacing_xyz
    y, x = np.mgrid[:ny, :nx]
    disc = (x * sx - centre_mm[0]) ** 2 + (y * sy - centre_mm[1]) ** 2 <= radius_mm**2
    out = np.zeros(shape_zyx, dtype=bool)
    out[z_range[0] : z_range[1]] = disc
    return out


def to_image(array: np.ndarray, spacing_xyz=SPACING_XYZ, origin=(-20.0, 30.0, 100.0)) -> sitk.Image:
    image = sitk.GetImageFromArray(array.astype(np.uint8 if array.dtype == bool else array.dtype))
    image.SetSpacing(spacing_xyz)
    image.SetOrigin(origin)
    return image


def spacing_zyx() -> np.ndarray:
    return np.asarray(SPACING_XYZ)[::-1]


# --------------------------------------------------------------------------- mask helpers


def test_signed_distance_sign_and_scale():
    """Negative inside, positive outside, distances in mm along the anisotropic axis."""
    m = np.zeros((20, 5, 5), dtype=bool)
    m[:10] = True  # half-space: z < 10 inside
    sd = mask.signed_distance_mm(m, np.array([1.0, 0.5, 0.5]))
    assert sd[9, 2, 2] < 0 < sd[10, 2, 2]
    assert sd[13, 2, 2] == pytest.approx(4.0)  # 4 slices of 1 mm from the last mask slice
    assert sd[5, 2, 2] == pytest.approx(-5.0)


def test_crop_keeps_physical_coordinates():
    m = cylinder()
    img = to_image(np.where(m, 300, 40).astype(np.int16))
    msk = to_image(m)
    img_c, msk_c = mask.crop_to_mask(img, msk, margin_mm=2.0)
    assert img_c.GetSize() < img.GetSize()
    # Voxel (0, 0, 0) of the crop is the same physical point as its source voxel.
    start = np.asarray(img.TransformPhysicalPointToIndex(img_c.GetOrigin()))
    assert np.allclose(io.index_to_physical(img, start), img_c.GetOrigin())
    # And no mask voxel was lost.
    assert sitk.GetArrayViewFromImage(msk_c).sum() == m.sum()


def test_mask_summary_pieces_holes_volume():
    m = cylinder()
    m[20, 30, 30] = False  # one enclosed hole
    m[0, 0, 0] = True  # one separate speck
    s = mask.mask_summary(m.astype(np.int16), spacing_zyx())
    assert s["mask_is_binary"]
    assert s["mask_pieces"] == 2
    assert s["mask_hole_voxels"] == 1
    assert s["mask_volume_ml"] == pytest.approx(m.sum() * 0.25 / 1000)


# --------------------------------------------------------------------------- profiles and ends


def test_slice_profile_recovers_cylinder_diameter():
    r = 6.0
    prof = mask.slice_profile(to_image(cylinder(radius_mm=r)))
    assert len(prof) == 30
    assert prof.diameter_mm.to_numpy() == pytest.approx(2 * r, rel=0.03)
    assert (prof.n_pieces == 1).all()
    assert prof.cz_mm.is_monotonic_decreasing  # superior first


def test_flat_ends_and_image_edges():
    inside = mask.slice_profile(to_image(cylinder()))
    ends = mask.end_summary(inside, n_slices_total=40)
    assert ends["superior_end_area_ratio"] == pytest.approx(1.0, rel=0.01)  # flat crop plane
    assert ends["inferior_end_area_ratio"] == pytest.approx(1.0, rel=0.01)
    assert not ends["superior_end_at_image_edge"]
    assert not ends["inferior_end_at_image_edge"]

    full = mask.slice_profile(to_image(cylinder(z_range=(0, 40))))
    ends = mask.end_summary(full, n_slices_total=40)
    assert ends["superior_end_at_image_edge"] and ends["inferior_end_at_image_edge"]


def test_iliac_split_is_counted():
    m = cylinder(radius_mm=4, z_range=(15, 40))  # trunk, superior part (high z)
    m |= cylinder(radius_mm=3, z_range=(5, 15), centre_mm=(8.0, 15.0))
    m |= cylinder(radius_mm=3, z_range=(5, 15), centre_mm=(22.0, 15.0))
    ends = mask.end_summary(mask.slice_profile(to_image(m)), n_slices_total=40)
    assert ends["split_slices_lower_half"] == 10
    assert ends["split_slices_upper_half"] == 0


def test_coverage_of_straight_cylinder():
    cov = geometry.coverage(mask.slice_profile(to_image(cylinder())))
    assert cov["aorta_n_slices"] == 30
    assert cov["aorta_z_extent_mm"] == pytest.approx(29.0)
    assert cov["aorta_path_length_mm"] == pytest.approx(29.0, abs=0.01)


# --------------------------------------------------------------------------- intensity


def step_volume(lumen=300, tissue=40, noise=0.0, seed=0):
    m = cylinder(radius_mm=8, z_range=(0, 40))
    img = np.where(m, lumen, tissue).astype(float)
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, m.shape)
    return img.astype(np.float32), mask.signed_distance_mm(m, spacing_zyx())


def test_lumen_stats_reads_inside_only():
    img, sd = step_volume()
    s = intensity.lumen_stats(img, sd)
    assert s["lumen_median_hu"] == 300 and s["lumen_sd_hu"] == 0


def test_noise_estimate_recovers_known_noise():
    img, sd = step_volume(noise=20.0)
    s = intensity.noise_estimate(img, sd, spacing_zyx())
    assert s["noise_sd_hu"] == pytest.approx(20.0, rel=0.1)
    assert s["tissue_median_hu"] == pytest.approx(40.0, abs=2)


def test_peri_aortic_bright_fraction():
    img, sd = step_volume()
    shell = (sd > 0) & (sd <= 30)
    bright = shell & (np.arange(img.shape[2]) < 10)[None, None, :]  # a bright strip on one side
    img[bright] = 900
    s, counts, _ = intensity.peri_aortic_histogram(img, sd, bright_threshold_hu=250)
    assert s["shell_bright_fraction"] == pytest.approx(bright.sum() / shell.sum())
    assert s["shell_very_bright_fraction"] == pytest.approx(bright.sum() / shell.sum())
    assert counts.sum() == shell.sum()


def test_contrast_to_noise():
    assert intensity.contrast_to_noise(300, 40, 20) == pytest.approx(13.0)


# --------------------------------------------------------------------------- mask vs image


def test_edge_profile_and_fit_of_a_perfect_mask():
    img, sd = step_volume()
    edge = mask.edge_profile(img, sd)
    assert edge.loc[edge.distance_mm < -0.5, "median_hu"].eq(300).all()
    assert edge.loc[edge.distance_mm > 0.5, "median_hu"].eq(40).all()
    fit = mask.mask_fit(img, sd, spacing_zyx(), lumen_hu=300, tissue_hu=40)
    assert fit["inside_layer_lumen_frac"] == pytest.approx(1.0)
    assert fit["outside_layer_lumen_frac"] == pytest.approx(0.0)
    assert fit["outside_2to3mm_lumen_frac"] == pytest.approx(0.0)


def test_fit_detects_an_undersized_mask():
    """Lumen 3 mm wider than the mask: blood shows up 2-3 mm outside it."""
    lumen = cylinder(radius_mm=9, z_range=(0, 40))
    m = cylinder(radius_mm=6, z_range=(0, 40))
    img = np.where(lumen, 300, 40).astype(np.float32)
    sd = mask.signed_distance_mm(m, spacing_zyx())
    fit = mask.mask_fit(img, sd, spacing_zyx(), lumen_hu=300, tissue_hu=40)
    assert fit["outside_2to3mm_lumen_frac"] == pytest.approx(1.0)


def test_surface_roughness_is_a_bit_above_one_for_a_voxel_sphere():
    z, y, x = np.mgrid[:30, :30, :30]
    sphere = (x - 15) ** 2 + (y - 15) ** 2 + (z - 15) ** 2 <= 10**2
    r = mask.surface_roughness(sphere, np.ones(3))
    assert 1.0 < r["surface_roughness_ratio"] < 1.25
    assert r["surface_area_mm2"] == pytest.approx(4 * np.pi * 10**2, rel=0.15)


# --------------------------------------------------------------------------- geometry


def test_grid_info_and_branch_voxels():
    g = geometry.grid_info(to_image(np.zeros((10, 20, 30), dtype=np.int16)))
    assert (g["size_x"], g["size_y"], g["size_z"]) == (30, 20, 10)
    assert g["fov_x_mm"] == pytest.approx(15.0)
    assert g["anisotropy"] == pytest.approx(2.0)
    assert g["voxels_across_2mm_inplane"] == pytest.approx(4.0)
    assert g["voxels_across_2mm_slice"] == pytest.approx(2.0)


def test_orientation_tilt():
    image = to_image(np.zeros((4, 4, 4), dtype=np.int16))
    assert geometry.orientation_info(image)["max_tilt_deg"] == pytest.approx(0.0)
    t = np.radians(5)
    image.SetDirection([np.cos(t), -np.sin(t), 0, np.sin(t), np.cos(t), 0, 0, 0, 1])
    assert geometry.orientation_info(image)["max_tilt_deg"] == pytest.approx(5.0)


def test_header_info_agrees_with_simpleitk(tmp_path):
    image = to_image(np.zeros((6, 7, 8), dtype=np.int16))
    sitk.WriteImage(image, str(tmp_path / "a.nii.gz"))
    h = geometry.header_info(tmp_path / "a.nii.gz", io.load_image(tmp_path / "a.nii.gz"))
    assert h["dtype"] == "int16"
    assert h["sitk_vs_nifti_max_diff_mm"] < 1e-3


# --------------------------------------------------------------------------- flags


def test_flag_rules_fire_on_the_right_cases():
    from aorta_branch import phase1

    base = {
        "group": "g",
        "cnr": 10.0,
        "voxels_across_2mm_inplane": 2.5,
        "aorta_z_extent_mm": 140.0,
        "mask_largest_piece_frac": 1.0,
        "direction_orthonormalised_shift_mm": 0.0,
        "hu_min_fraction": 0.0,
        "split_slices_upper_half": 0,
    }
    rows = [
        {**base, "case": "clean"},
        {**base, "case": "dim", "cnr": 0.5},
        {**base, "case": "short", "aorta_z_extent_mm": 46.0, "hu_min_fraction": 0.2},
    ]
    flags = phase1.flag_cases(pd.DataFrame(rows))
    fired = flags[flags.level != "ok"].groupby("case")["check"].apply(set).to_dict()
    assert "clean" not in fired
    assert fired["dim"] == {"Contrast-to-noise"}
    assert fired["short"] == {"Aorta covered (mm)", "Fill value share"}
    assert phase1.worst_level(flags).to_dict() == {
        "clean": "ok",
        "dim": "problem",
        "short": "caution",
    }
