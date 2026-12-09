"""Tests for the dashboard's functions (``dashboard.py``), the pipeline's progress callback and
the byte-identical check's known exception, on synthetic volumes only."""

from __future__ import annotations

import importlib.util
import json
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from aorta_branch import config, dashboard, phantoms, pipeline, preprocess, words
from aorta_branch.dashboard import InputError

ROOT = Path(__file__).resolve().parents[1]


@cache
def phantom():
    return phantoms.aorta_phantom("straight", spacing_mm=0.8, noise_sd_hu=20.0)


def nifti_bytes(image: sitk.Image, tmp_path: Path, name: str) -> bytes:
    return phantoms.write_image(image, tmp_path / name).read_bytes()


# --------------------------------------------------------------------------- words


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ((-1, 0, 0), "Right"),
        ((1, 0, 0), "Left"),
        ((0, -1, 0), "Anterior"),
        ((0, 0, -1), "Inferior"),
        ((-0.9, 0, -0.4), "Right, slightly inferior"),
        ((0.6, -0.6, 0.3), "Left and anterior, slightly superior"),
        ((0.3, 0.9, -0.3), "Posterior, slightly left and inferior"),
        ((0.1, -0.2, 0.97), "Superior"),  # components under 0.25 are left out
    ],
)
def test_course_words_name_large_components_and_soften_middling_ones(direction, expected):
    assert words.course_words(direction) == expected


def test_course_words_take_any_length_vector():
    assert words.course_words((-9, 0, -4)) == words.course_words((-0.9, 0, -0.4))


def test_wall_words():
    assert words.wall_words("right anterolateral") == "Right anterolateral wall"


@pytest.mark.parametrize(
    ("filename", "name"),
    [("orig2.nii.gz", "orig2"), ("scan.NII", "scan"), ("a.b.nii", "a.b"), ("x.gz", "x.gz")],
)
def test_case_name_drops_the_nifti_ending(filename, name):
    assert dashboard.case_name(filename) == name


# --------------------------------------------------------------------------- inputs


def test_a_file_that_is_not_nifti_is_refused_by_name():
    with pytest.raises(InputError, match="must be NIfTI"):
        dashboard.load_upload("scan.dcm", b"123", "CT")


def test_an_empty_file_is_refused():
    with pytest.raises(InputError, match="is empty"):
        dashboard.load_upload("scan.nii", b"", "CT")


@pytest.mark.parametrize("filename", ["broken.nii", "broken.nii.gz"])
def test_an_unreadable_file_is_refused_in_plain_words(filename):
    with pytest.raises(InputError, match="could not be read"):
        dashboard.load_upload(filename, b"this is not a scan" * 50, "mask")


def test_uploads_are_read_from_a_temporary_folder_that_is_then_deleted(tmp_path, monkeypatch):
    data = nifti_bytes(phantom().image, tmp_path, "ct.nii.gz")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    image = dashboard.load_upload("ct.nii.gz", data, "CT")
    assert image.GetSize() == phantom().image.GetSize()
    assert list(scratch.iterdir()) == []


def test_mismatched_sizes_are_refused():
    ct = phantom().image
    small = sitk.RegionOfInterest(phantom().mask, [10, 10, 10], [0, 0, 0])
    with pytest.raises(InputError, match="different sizes"):
        dashboard.check_pair(ct, small)


def test_a_mask_in_another_place_is_refused():
    moved = sitk.Image(phantom().mask)
    moved.SetOrigin(tuple(o + 2.0 for o in moved.GetOrigin()))
    with pytest.raises(InputError, match="not in the same place"):
        dashboard.check_pair(phantom().image, moved)


def test_a_small_shift_preprocessing_would_refuse_is_refused_here():
    moved = sitk.Image(phantom().mask)
    moved.SetOrigin(tuple(o + 5e-4 for o in moved.GetOrigin()))
    with pytest.raises(InputError, match="not in the same place"):
        dashboard.check_pair(phantom().image, moved)


def test_an_empty_mask_is_refused():
    with pytest.raises(InputError, match="mask is empty"):
        dashboard.check_pair(phantom().image, phantom().mask * 0)


def test_a_bad_upload_never_starts_the_pipeline(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(preprocess, "prepare", lambda *a, **k: calls.append(1))
    ct = nifti_bytes(phantom().image, tmp_path, "ct.nii.gz")
    mask = nifti_bytes(phantom().mask * 0, tmp_path, "mask.nii.gz")
    with pytest.raises(InputError):
        dashboard.run_upload("ct.nii.gz", ct, "mask.nii.gz", mask)
    assert calls == []


def test_a_scan_preprocessing_cannot_measure_stops_with_its_reason():
    clean = phantoms.aorta_phantom("straight", spacing_mm=1.5)  # no noise at all
    with pytest.raises(InputError, match="cannot be prepared.*noise"):
        dashboard.run_images(clean.image, clean.mask, "clean")


# --------------------------------------------------------------------------- size limits


def test_a_scan_over_the_voxel_limit_is_refused_and_never_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(preprocess, "prepare", lambda *a, **k: calls.append(1))
    voxels = int(np.prod(phantom().image.GetSize()))
    monkeypatch.setattr(dashboard, "MAX_SCAN_VOXELS", voxels - 1)
    ct = nifti_bytes(phantom().image, tmp_path, "ct.nii.gz")
    mask = nifti_bytes(phantom().mask, tmp_path, "mask.nii.gz")
    with pytest.raises(InputError, match="CT file “ct.nii.gz” is too large for this free"):
        dashboard.run_upload("ct.nii.gz", ct, "mask.nii.gz", mask)
    assert calls == []


def test_a_small_compressed_file_claiming_a_huge_scan_is_refused_from_its_header(tmp_path):
    """The header is checked before any voxel is read: a few hundred bytes that claim
    2000 x 2000 x 2000 voxels are refused for size, not for being unreadable."""
    import gzip

    import nibabel as nib

    header = nib.Nifti1Header()
    header.set_data_shape((2000, 2000, 2000))
    header.set_data_dtype(np.int16)
    data = gzip.compress(header.binaryblock + bytes(4))
    with pytest.raises(InputError, match=r"2000 × 2000 × 2000 voxels \(8000 million"):
        dashboard.load_upload("huge.nii.gz", data, "mask")


def test_prepared_voxels_match_preparation_and_never_undercount():
    run, _ = run_straight()
    assert dashboard.prepared_voxels(phantom().mask) == run.result.data.image_hu.size
    stray = sitk.Image(phantom().mask)
    # A stray piece far from the aorta: preparation drops it, the estimate keeps it (here the
    # box already reaches the image's edges, so it can only stay the same).
    stray[0, 0, 0] = 1
    assert dashboard.prepared_voxels(stray) >= run.result.data.image_hu.size


def test_a_scan_whose_prepared_grid_is_too_large_is_refused_before_preparing(monkeypatch):
    calls = []
    monkeypatch.setattr(preprocess, "prepare", lambda *a, **k: calls.append(1))
    n = dashboard.prepared_voxels(phantom().mask)
    monkeypatch.setattr(dashboard, "MAX_PREPARED_VOXELS", n - 1)
    with pytest.raises(InputError, match="too large an area for this free server"):
        dashboard.run_images(phantom().image, phantom().mask, "straight")
    assert calls == []


def test_the_upload_cap_admits_any_int16_scan_under_the_voxel_limit():
    import tomllib

    cap_mb = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))[
        "server"
    ]["maxUploadSize"]
    largest_development_file_mb = 103.5
    assert largest_development_file_mb < cap_mb
    assert dashboard.MAX_SCAN_VOXELS * 2 / 1024**2 <= cap_mb


# --------------------------------------------------------------------------- running


@cache
def run_straight() -> tuple[dashboard.Run, list[tuple[int, float]]]:
    ticks: list[tuple[int, float]] = []
    run = dashboard.run_images(
        phantom().image, phantom().mask, "straight", lambda s, t: ticks.append((s, t))
    )
    return run, ticks


def test_the_five_steps_are_reported_in_order():
    run, ticks = run_straight()
    assert [s for s, _ in ticks] == [0, 1, 2, 3, 4]
    seconds = [t for _, t in ticks]
    assert seconds == sorted(seconds)
    assert run.seconds == seconds[-1]
    assert len(dashboard.STEPS) == 5


def test_a_run_finds_the_phantoms_branches_and_lists_them_head_to_foot():
    run, _ = run_straight()
    rows = dashboard.finding_rows(run)
    assert len(rows) == len(phantom().branches)
    z = [r["z_mm"] for r in rows]
    assert z == sorted(z, reverse=True)
    assert [r["name"] for r in rows] == [f"Branch {n}" for n in range(1, len(rows) + 1)]
    assert all(r["origin"].endswith(" wall") for r in rows)


def test_the_run_matches_the_pipeline_exactly():
    run, _ = run_straight()
    direct = pipeline.run_images(phantom().image, phantom().mask, "straight")
    assert pipeline.to_json(run.result) == pipeline.to_json(direct)


def test_the_study_line():
    run, _ = run_straight()
    size = " × ".join(str(n) for n in phantom().image.GetSize())
    assert run.study_line.startswith(f"CT angiography · {size} · 0.80 × 0.80 × 0.80 mm · ")
    assert run.study_line.endswith(" s")


def test_an_upload_runs_like_images_in_memory(tmp_path):
    ct = nifti_bytes(phantom().image, tmp_path, "ct.nii.gz")
    mask = nifti_bytes(phantom().mask, tmp_path, "mask.nii")
    run = dashboard.run_upload("my scan.nii.gz", ct, "mask.nii", mask)
    assert run.case_name == "my scan"
    straight, _ = run_straight()
    # Writing NIfTI stores the origin in float32, so positions may move by about 0.00002 mm.
    assert len(run.scene["branches"]) == len(straight.scene["branches"])
    for a, b in zip(run.scene["branches"], straight.scene["branches"], strict=True):
        for key in ("ostium", "seed", "direction"):
            assert np.allclose(a[key], b[key], atol=0.011)
        assert a["radius_mm"] == pytest.approx(b["radius_mm"], abs=0.011)


# --------------------------------------------------------------------------- the callback


def test_the_progress_callback_reports_and_changes_nothing():
    prepared = preprocess.prepare(phantom().image, phantom().mask, config.load_config(), "s")
    cfg = config.load_detect_config()
    stages: list[str] = []
    with_callback = pipeline.find_branches(prepared, cfg, progress=stages.append)
    without = pipeline.find_branches(prepared, cfg)
    assert stages == [pipeline.FOUND, pipeline.MEASURED]
    assert json.dumps(pipeline.to_json(with_callback)) == json.dumps(pipeline.to_json(without))


# --------------------------------------------------------------------------- the byte check


def load_check():
    spec = importlib.util.spec_from_file_location(
        "check_unchanged", ROOT / "scripts" / "check_unchanged.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_byte_check_allows_only_the_listed_change():
    check = load_check()
    allowed = [("        1602.49\n", "        1602.5\n")]
    committed = '{\n  "z": [\n        1602.49\n  ]\n}\n'
    assert check.matches(committed, committed.replace("1602.49", "1602.5"), allowed)
    assert not check.matches(committed, committed.replace("1602.49", "1602.51"), allowed)
    assert not check.matches(committed.replace("1602.49", "1.0"), committed, allowed)
    other = committed.replace("1602.49", "1602.5").replace("}", "} ")
    assert not check.matches(committed, other, allowed)


def test_the_known_exception_is_the_one_the_user_approved():
    check = load_check()
    assert check.KNOWN_FRESH_DIFFERENCES == {
        "subject004": [("        1602.49\n", "        1602.5\n")]
    }


def test_example_ostia_are_where_they_were_drawn():
    from aorta_branch import example

    drawn = example.build_example()
    assert len(drawn.branches) == 9
    z = [float(b.ostium_mm[2]) for b in drawn.branches]
    assert z == sorted(z, reverse=True)
    for b in drawn.branches:
        assert np.isclose(np.linalg.norm(b.direction), 1.0)
