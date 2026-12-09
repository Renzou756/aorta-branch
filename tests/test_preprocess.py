"""Tests for the Phase 2 preprocessing pipeline, on synthetic volumes only.

Each test builds a small phantom (``aorta_branch.phantoms``) with known geometry and
values, and checks one mechanism: junk-value clean-up, mask clean-up, the crop,
physical coordinates through resampling, mask volume, the level estimates, and
the cache. These check that the mechanics work; they say nothing about accuracy
on real scans.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from aorta_branch import config, intensity, io, phantoms, preprocess
from aorta_branch import mask as mask_ops

TISSUE_HU = 40.0
BLOOD_HU = 400.0
TILT = phantoms.rotation_about_axis("x", 4.4)  # like subject 24


def cfg() -> config.PreprocessConfig:
    return config.load_config()


def point(image: sitk.Image, index_xyz) -> tuple[float, float, float]:
    """Physical position (mm) of a continuous voxel index."""
    x, y, z = io.index_to_physical(image, np.asarray(index_xyz, dtype=float))
    return float(x), float(y), float(z)


def aorta_scene(
    size=(60, 60, 30),
    spacing=(1.0, 1.0, 2.0),
    direction=None,
    radius_mm=8.0,
    noise_sd=2.0,
    seed=0,
) -> tuple[sitk.Image, sitk.Image, tuple, tuple]:
    """Soft tissue with a straight contrast-filled tube through the middle, and its mask.

    A little noise is always added: the level estimates need some, as in real CT.
    """
    image = phantoms.make_grid(size, spacing, (-20.0, 10.0, 100.0), direction, TISSUE_HU)
    cx, cy = (size[0] - 1) / 2, (size[1] - 1) / 2
    start = point(image, (cx, cy, 1))
    end = point(image, (cx, cy, size[2] - 2))
    image = phantoms.add_cylinder(image, start, end, radius_mm, BLOOD_HU)
    mask = phantoms.cylinder_mask(image, start, end, radius_mm)
    if noise_sd:
        image = phantoms.add_noise(image, noise_sd, seed)
    return image, mask, start, end


def add_mask_piece(mask: sitk.Image, centre_mm, radius_mm: float) -> sitk.Image:
    piece = phantoms.sphere_mask(mask, centre_mm, radius_mm)
    out = sitk.GetImageFromArray(sitk.GetArrayFromImage(mask) | sitk.GetArrayFromImage(piece))
    out.CopyInformation(mask)
    return out


# --------------------------------------------------------------------------- junk values


def test_clean_intensities_replaces_fill_clips_and_marks_valid():
    image = phantoms.make_grid((10, 10, 10), fill_hu=TISSUE_HU)
    image = phantoms.add_region(image, ((0, 0, 0), (10, 2, 10)), phantoms.FILL_VALUE_HU)
    image = phantoms.add_region(image, ((0, 2, 0), (10, 3, 10)), -2047.0)  # ring at the fill edge
    image = phantoms.add_region(image, ((0, 9, 0), (1, 10, 1)), -8192.0)  # other padding
    image = phantoms.add_region(image, ((5, 5, 5), (6, 6, 6)), 5000.0)
    image = phantoms.add_region(image, ((6, 6, 6), (7, 7, 7)), -1100.0)  # real but below range
    image = phantoms.add_region(image, ((7, 7, 7), (8, 8, 8)), -1499.0)  # just above the threshold

    clean, valid, counts = preprocess.clean_intensities(image, -1500, -1000, (-1024, 3071))
    values = sitk.GetArrayFromImage(clean)
    valid_arr = sitk.GetArrayFromImage(valid)

    assert clean.GetPixelID() == sitk.sitkFloat32
    fill = np.zeros(values.shape, dtype=bool)
    fill[:, 0:3, :] = True  # -2048 and the -2047 ring
    fill[0, 9, 0] = True  # -8192
    assert np.all(values[fill] == -1000)  # every kind of fill -> air
    assert values[5, 5, 5] == 3071 and values[6, 6, 6] == -1024 and values[7, 7, 7] == -1024
    assert values.min() >= -1024 and values.max() <= 3071
    assert np.array_equal(valid_arr, (~fill).astype(np.uint8))
    assert counts == {"fill_voxels": 301, "clipped_low_voxels": 2, "clipped_high_voxels": 1}
    assert io.grid_mismatches(clean, image) == [] and io.grid_mismatches(valid, image) == []


# --------------------------------------------------------------------------- mask clean-up


def test_keep_largest_component_keeps_the_big_blob_and_reports_the_removed_share():
    grid = phantoms.make_grid((40, 40, 40))
    big = phantoms.sphere_mask(grid, (12, 20, 20), 7.0)
    small = phantoms.sphere_mask(grid, (31, 20, 20), 3.0)
    both = add_mask_piece(big, (31, 20, 20), 3.0)

    cleaned, stats = preprocess.keep_largest_component(both, connectivity=26)

    n_big = int(sitk.GetArrayFromImage(big).sum())
    n_small = int(sitk.GetArrayFromImage(small).sum())
    assert np.array_equal(sitk.GetArrayFromImage(cleaned), sitk.GetArrayFromImage(big))
    assert stats["pieces_before"] == 2
    assert stats["removed_fraction"] == pytest.approx(n_small / (n_big + n_small))


def test_keep_largest_component_rejects_an_empty_mask():
    empty = sitk.Cast(phantoms.make_grid((5, 5, 5), fill_hu=0.0), sitk.sitkUInt8)
    with pytest.raises(ValueError, match="empty"):
        preprocess.keep_largest_component(empty)


@pytest.mark.parametrize(("piece_radius_mm", "warns"), [(1.5, False), (4.0, True)])
def test_mask_warning_fires_only_above_one_percent(piece_radius_mm, warns):
    image, mask, start, _ = aorta_scene()
    # A separate piece 20 mm to the side of the tube.
    piece_centre = (start[0] + 20.0, start[1], start[2] + 25.0)
    mask = add_mask_piece(mask, piece_centre, piece_radius_mm)

    prepared = preprocess.prepare(image, mask, cfg(), "synthetic")

    removed = prepared.report.mask.removed_fraction
    assert (removed > 0.01) == warns
    assert any("separate pieces" in w for w in prepared.report.warnings) == warns


def test_a_removed_piece_does_not_enlarge_the_crop():
    image, mask, start, _ = aorta_scene(size=(120, 60, 30))
    far_piece = point(image, (115, 30, 15))
    with_piece = add_mask_piece(mask, far_piece, 2.0)

    a = preprocess.prepare(image, mask, cfg(), "a").report.crop
    b = preprocess.prepare(image, with_piece, cfg(), "b").report.crop
    assert a == b


# --------------------------------------------------------------------------- crop


def test_crop_margin_in_mm_becomes_voxels_per_axis_on_non_cubic_spacing():
    spacing = (0.7, 0.9, 1.5)
    mask = sitk.Cast(phantoms.make_grid((60, 50, 40), spacing, fill_hu=0.0), sitk.sitkUInt8)
    mask = sitk.Cast(phantoms.add_region(mask, ((20, 20, 15), (21, 21, 16)), 1), sitk.sitkUInt8)

    start, size = mask_ops.bounding_box_with_margin(mask, margin_mm=3.0)

    pads = [math.ceil(3.0 / s) for s in spacing]  # 5, 4, 2
    assert pads == [5, 4, 2]
    assert start == [20 - 5, 20 - 4, 15 - 2]
    assert size == [1 + 2 * p for p in pads]


def test_crop_is_clamped_to_the_image():
    mask = sitk.Cast(phantoms.make_grid((30, 30, 30), (1.0, 1.0, 2.0), fill_hu=0.0), sitk.sitkUInt8)
    mask = sitk.Cast(phantoms.add_region(mask, ((1, 27, 0), (2, 28, 1)), 1), sitk.sitkUInt8)

    start, size = mask_ops.bounding_box_with_margin(mask, margin_mm=10.0)

    assert start == [0, 17, 0]
    assert size == [12, 13, 6]  # x: 0..1+10, y: 17..29 (clamped), z: 0..0+5


def test_crop_keeps_physical_coordinates():
    image, mask, _, _ = aorta_scene(direction=TILT)
    valid = sitk.Cast(mask * 0 + 1, sitk.sitkUInt8)
    img_c, msk_c, val_c, info = preprocess.crop_around_mask(image, mask, valid, 5.0)

    # Voxel (0, 0, 0) of the crop is voxel `index_start` of the original.
    assert np.allclose(img_c.GetOrigin(), point(image, info.index_start))
    assert img_c.GetDirection() == image.GetDirection()
    assert io.grid_mismatches(img_c, msk_c) == [] and io.grid_mismatches(img_c, val_c) == []


# --------------------------------------------------------------------------- coordinates


def add_gaussian_blob(image: sitk.Image, centre_mm, sigma_mm: float, peak_hu: float):
    xyz = phantoms.physical_coordinates(image)
    r2 = np.sum((xyz - np.asarray(centre_mm)) ** 2, axis=-1)
    array = sitk.GetArrayFromImage(image) + (peak_hu * np.exp(-r2 / (2 * sigma_mm**2)))
    out = sitk.GetImageFromArray(array.astype(np.float32))
    out.CopyInformation(image)
    return out


def weighted_centre(image: sitk.Image, near_mm, radius_mm: float, background_hu: float):
    xyz = phantoms.physical_coordinates(image)
    near = np.sum((xyz - np.asarray(near_mm)) ** 2, axis=-1) <= radius_mm**2
    # Not clipped at 0: zero-mean noise then averages out instead of biasing the centre.
    weight = (sitk.GetArrayFromImage(image) - background_hu) * near
    return (xyz * weight[..., None]).sum(axis=(0, 1, 2)) / weight.sum()


def test_a_point_keeps_its_physical_position_through_prepare_on_a_tilted_grid():
    image, mask, _, _ = aorta_scene(
        size=(100, 90, 40), spacing=(0.8, 0.8, 1.5), direction=TILT, radius_mm=8.0
    )
    blob = point(image, (49.5 + 31, 44.5, 20))  # about 25 mm to the side of the tube
    image = add_gaussian_blob(image, blob, sigma_mm=3.0, peak_hu=500.0)

    before = weighted_centre(image, blob, 12.0, TISSUE_HU)
    prepared = preprocess.prepare(image, mask, cfg(), "synthetic")
    after = weighted_centre(prepared.image, blob, 12.0, TISSUE_HU)

    assert np.linalg.norm(before - np.asarray(blob)) < 0.1  # the phantom itself is right
    assert np.linalg.norm(after - np.asarray(blob)) < 0.1
    assert prepared.image.GetDirection() == (1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert prepared.image.GetSpacing() == (0.75, 0.75, 0.75)


def test_output_grid_covers_the_tilted_crop_and_all_outputs_share_it():
    image, mask, _, _ = aorta_scene(direction=TILT)
    prepared = preprocess.prepare(image, mask, cfg(), "synthetic")
    crop = prepared.report.crop

    out = prepared.image
    lo = np.asarray(out.GetOrigin()) - 0.375
    hi = lo + 0.75 * np.asarray(out.GetSize())
    assert np.all(lo <= np.asarray(crop.physical_min_mm) + 1e-6)
    assert np.all(hi >= np.asarray(crop.physical_max_mm) - 1e-6)
    assert io.grid_mismatches(out, prepared.aorta_mask) == []
    assert io.grid_mismatches(out, prepared.valid_mask) == []
    # A tilted source does not fill the axis-aligned box: its corners are marked invalid.
    assert 0 < sitk.GetArrayFromImage(prepared.valid_mask).mean() < 1


def test_sphere_mask_volume_is_preserved_through_resampling():
    radius = 12.0
    image = phantoms.make_grid((60, 60, 30), (0.8, 0.8, 1.5), (0, 0, 0), TILT, TISSUE_HU)
    centre = point(image, (29.5, 29.5, 14.5))
    image = phantoms.add_sphere(image, centre, radius, BLOOD_HU)
    mask = phantoms.sphere_mask(image, centre, radius)
    image = phantoms.add_noise(image, 2.0, seed=0)

    prepared = preprocess.prepare(image, mask, cfg(), "synthetic")

    volume = sitk.GetArrayFromImage(prepared.aorta_mask).sum() * 0.75**3
    assert volume == pytest.approx(4 / 3 * math.pi * radius**3, rel=0.02)


# --------------------------------------------------------------------------- levels


def scene_arrays(noise_sd=20.0):
    image, mask, _, _ = aorta_scene(size=(70, 70, 30), spacing=(0.8, 0.8, 1.5), noise_sd=noise_sd)
    return (
        sitk.GetArrayFromImage(image),
        sitk.GetArrayFromImage(mask),
        mask_ops.spacing_zyx(image),
    )


def test_levels_are_close_to_the_known_values():
    img, msk, spacing = scene_arrays(noise_sd=20.0)
    lv = intensity.measure_levels(img, msk, spacing, cutoff_fraction=0.5)

    assert lv["blood_hu"] == pytest.approx(BLOOD_HU, abs=3)
    assert lv["tissue_hu"] == pytest.approx(TISSUE_HU, abs=3)
    assert lv["noise_sd_hu"] == pytest.approx(20.0, rel=0.1)
    assert lv["cnr"] == pytest.approx((BLOOD_HU - TISSUE_HU) / 20.0, rel=0.1)
    assert lv["cutoff_hu"] == pytest.approx(
        lv["tissue_hu"] + 0.5 * (lv["blood_hu"] - lv["tissue_hu"])
    )


def test_levels_without_a_valid_mask_are_exactly_the_phase1_estimators():
    img, msk, spacing = scene_arrays(noise_sd=20.0)
    lv = intensity.measure_levels(img, msk, spacing)

    sd = mask_ops.signed_distance_mm(msk > 0, spacing)
    lumen = intensity.lumen_stats(img, sd)
    noise = intensity.noise_estimate(img, sd, spacing)
    assert lv["blood_hu"] == lumen["lumen_median_hu"]
    assert lv["tissue_hu"] == noise["tissue_median_hu"]
    assert lv["noise_sd_hu"] == noise["noise_sd_hu"]
    assert lv["cnr"] == intensity.contrast_to_noise(
        lumen["lumen_median_hu"], noise["tissue_median_hu"], noise["noise_sd_hu"]
    )


def test_levels_ignore_invalid_voxels():
    img, msk, spacing = scene_arrays(noise_sd=20.0)
    valid = np.ones_like(msk)
    # Corrupt a third of the volume, inside and outside the tube, and mark it invalid.
    img = img.copy()
    img[:10] = 3000.0
    valid[:10] = 0

    lv = intensity.measure_levels(img, msk, spacing, valid)

    assert lv["blood_hu"] == pytest.approx(BLOOD_HU, abs=3)
    assert lv["tissue_hu"] == pytest.approx(TISSUE_HU, abs=3)
    assert lv["noise_sd_hu"] == pytest.approx(20.0, rel=0.1)


# --------------------------------------------------------------------------- denoise


def test_denoise_none_is_exact_identity():
    image, _, _, _ = aorta_scene(noise_sd=20.0)
    out, resolved = preprocess.denoise(image, 20.0, "none", {})
    assert np.array_equal(sitk.GetArrayFromImage(out), sitk.GetArrayFromImage(image))
    assert io.grid_mismatches(out, image) == [] and resolved == {}


# --------------------------------------------------------------------------- files and cache


def write_scene(folder: Path, suffix: str) -> tuple[Path, Path]:
    image, mask, _, _ = aorta_scene(noise_sd=10.0)
    image = sitk.Cast(image, sitk.sitkInt16)  # like the real scans
    return (
        phantoms.write_image(image, folder / f"orig1{suffix}"),
        phantoms.write_image(mask, folder / f"mask1{suffix}"),
    )


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_prepare_case_reads_nii_and_nii_gz_and_writes_four_files(tmp_path, suffix):
    image_path, mask_path = write_scene(tmp_path / "in", suffix)
    cache = tmp_path / "cache"

    prepared = preprocess.prepare_case(image_path, mask_path, cfg(), "synthetic", cache_dir=cache)

    folder = cache / "synthetic" / cfg().hash
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        ["image.nii.gz", "aorta_mask.nii.gz", "valid_mask.nii.gz", "report.json"]
    )
    assert prepared.report.source is not None
    # The plain SHA-256 of the file, as before io.sha256 was shared: old caches stay valid.
    expected = hashlib.sha256(image_path.read_bytes()).hexdigest()
    assert prepared.report.source.image_sha256 == expected


def test_load_prepared_round_trips(tmp_path):
    image_path, mask_path = write_scene(tmp_path / "in", ".nii.gz")
    cache = tmp_path / "cache"
    made = preprocess.prepare_case(image_path, mask_path, cfg(), "synthetic", cache_dir=cache)

    loaded = preprocess.load_prepared("synthetic", cfg(), cache)

    assert loaded.report == made.report
    for a, b in [
        (loaded.image, made.image),
        (loaded.aorta_mask, made.aorta_mask),
        (loaded.valid_mask, made.valid_mask),
    ]:
        assert io.grid_mismatches(a, b) == []
        assert np.array_equal(sitk.GetArrayFromImage(a), sitk.GetArrayFromImage(b))
    assert loaded.aorta_mask.GetPixelID() == sitk.sitkUInt8
    assert loaded.image.GetPixelID() == sitk.sitkFloat32


def test_second_call_uses_the_cache(tmp_path, monkeypatch):
    image_path, mask_path = write_scene(tmp_path / "in", ".nii.gz")
    cache = tmp_path / "cache"
    first = preprocess.prepare_case(image_path, mask_path, cfg(), "synthetic", cache_dir=cache)

    def fail(*args, **kwargs):
        raise AssertionError("prepare() ran again instead of using the cache")

    monkeypatch.setattr(preprocess, "prepare", fail)
    second = preprocess.prepare_case(image_path, mask_path, cfg(), "synthetic", cache_dir=cache)
    assert second.report == first.report


def test_changed_config_writes_a_new_folder(tmp_path):
    image_path, mask_path = write_scene(tmp_path / "in", ".nii.gz")
    cache = tmp_path / "cache"
    base = cfg()
    other = replace(base, crop=replace(base.crop, margin_mm=20.0))

    preprocess.prepare_case(image_path, mask_path, base, "synthetic", cache_dir=cache)
    preprocess.prepare_case(image_path, mask_path, other, "synthetic", cache_dir=cache)

    folders = sorted(p.name for p in (cache / "synthetic").iterdir())
    assert folders == sorted([base.hash, other.hash]) and base.hash != other.hash


def test_cache_for_different_source_files_is_refused(tmp_path):
    image_path, mask_path = write_scene(tmp_path / "in", ".nii.gz")
    other_image, other_mask = write_scene(tmp_path / "other", ".nii")
    cache = tmp_path / "cache"
    preprocess.prepare_case(image_path, mask_path, cfg(), "synthetic", cache_dir=cache)

    with pytest.raises(ValueError, match="different files"):
        preprocess.prepare_case(other_image, other_mask, cfg(), "synthetic", cache_dir=cache)


def test_mismatched_image_and_mask_grids_are_refused():
    image, mask, _, _ = aorta_scene()
    mask.SetOrigin((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="grids differ"):
        preprocess.prepare(image, mask, cfg(), "synthetic")


def test_an_image_without_noise_is_refused_clearly():
    image, mask, _, _ = aorta_scene(noise_sd=0.0)
    with pytest.raises(ValueError, match="no measurable noise"):
        preprocess.prepare(image, mask, cfg(), "synthetic")


def test_cache_save_retries_a_briefly_locked_rename(tmp_path, monkeypatch):
    """Windows can lock just-written files for a moment; the save must wait and retry."""
    image, mask, _, _ = aorta_scene(noise_sd=20.0)
    prepared = preprocess.prepare(image, mask, config.load_config(), "a")
    real_rename = Path.rename
    calls = {"n": 0}

    def flaky_rename(self, target):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("[WinError 5] Access is denied")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    monkeypatch.setattr(preprocess.time, "sleep", lambda s: None)

    folder = preprocess.save_prepared(prepared, tmp_path)

    assert calls["n"] == 3
    assert (folder / preprocess.REPORT_FILE).is_file()
    assert not list(folder.parent.glob(".tmp-*"))
