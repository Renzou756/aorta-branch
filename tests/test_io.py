"""Tests for aorta_branch.io, on small synthetic volumes (no patient data)."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from aorta_branch import io

# --------------------------------------------------------------------------- helpers


def make_image(
    size=(6, 5, 4),
    spacing=(0.7, 0.8, 1.5),
    origin=(-10.0, 20.0, 300.0),
    direction=None,
    pixel_type=sitk.sitkInt16,
    seed=0,
) -> sitk.Image:
    """A small random image with the given geometry."""
    rng = np.random.default_rng(seed)
    array = rng.integers(-1000, 1000, size=size[::-1]).astype(np.int16)
    image = sitk.Cast(sitk.GetImageFromArray(array), pixel_type)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    if direction is not None:
        image.SetDirection(direction)
    return image


def oblique_direction(angle_deg: float = 7.0) -> tuple[float, ...]:
    """A rotation about a tilted axis, like subject 24's slightly oblique scan."""
    axis = np.array([1.0, 2.0, 3.0]) / np.linalg.norm([1.0, 2.0, 3.0])
    a = np.radians(angle_deg)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    return tuple(rot.ravel())


def write_subject(train_dir: Path, n: int, suffix: str = ".nii", seed: int | None = None) -> None:
    folder = train_dir / f"subject{n:03d}"
    folder.mkdir(parents=True)
    seed = n if seed is None else seed
    sitk.WriteImage(make_image(seed=seed), str(folder / f"orig{n}{suffix}"))
    sitk.WriteImage(make_image(seed=seed + 1000), str(folder / f"mask{n}{suffix}"))


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Fake data folder: subjects 1-2 (.nii), 3 and 19-20 (.nii.gz); eval copies of 19-20."""
    train = tmp_path / "train"
    for n in (1, 2):
        write_subject(train, n, ".nii")
    for n in (3, 19, 20):
        write_subject(train, n, ".nii.gz")
    for n in (19, 20):
        case = tmp_path / "eval" / f"case_{n}"
        case.mkdir(parents=True)
        shutil.copy(train / f"subject{n:03d}" / f"orig{n}.nii.gz", case / f"orig{n}.nii.gz")
        shutil.copy(train / f"subject{n:03d}" / f"mask{n}.nii.gz", case / f"aorta{n}.nii.gz")
        (case / "annotations.json").write_text("{}")
    return tmp_path


# --------------------------------------------------------------------------- coordinates


@pytest.mark.parametrize("direction", [None, oblique_direction()], ids=["axis-aligned", "oblique"])
def test_index_to_physical_matches_simpleitk(direction):
    image = make_image(direction=direction)
    rng = np.random.default_rng(1)
    indices = rng.uniform(-2, 8, size=(50, 3))
    expected = np.array([image.TransformContinuousIndexToPhysicalPoint(i) for i in indices])
    np.testing.assert_allclose(io.index_to_physical(image, indices), expected, atol=1e-9)


@pytest.mark.parametrize("direction", [None, oblique_direction()], ids=["axis-aligned", "oblique"])
def test_physical_to_index_round_trip(direction):
    image = make_image(direction=direction)
    indices = np.random.default_rng(2).uniform(0, 5, size=(50, 3))
    points = io.index_to_physical(image, indices)
    np.testing.assert_allclose(io.physical_to_index(image, points), indices, atol=1e-9)
    # Agrees with SimpleITK's own inverse for a single point.
    expected = image.TransformPhysicalPointToContinuousIndex(tuple(points[0]))
    np.testing.assert_allclose(io.physical_to_index(image, points[0]), expected, atol=1e-9)


def test_index_order_is_xyz_not_numpy_zyx():
    image = make_image(size=(6, 5, 4))
    array = sitk.GetArrayFromImage(image)
    assert array.shape == (4, 5, 6)  # numpy is [z, y, x]
    x, y, z = 5, 1, 3
    assert image.GetPixel(x, y, z) == array[z, y, x]
    np.testing.assert_allclose(
        io.index_to_physical(image, [x, y, z]),
        image.TransformIndexToPhysicalPoint((x, y, z)),
    )


# --------------------------------------------------------------------------- discovery


def test_training_cases_found_sorted_and_excluded(data_dir):
    cases = io.find_training_cases(data_dir)
    assert [c.subject_id for c in cases] == [1, 2, 3]
    assert cases[0].image_path.name == "orig1.nii"
    assert cases[2].mask_path.name == "mask3.nii.gz"
    assert all(c.split == "train" for c in cases)


def test_excluded_subjects_are_19_to_23_with_reason():
    assert set(io.EXCLUDED_TRAINING_SUBJECTS) == {19, 20, 21, 22, 23}
    assert all("evaluation" in reason for reason in io.EXCLUDED_TRAINING_SUBJECTS.values())


def test_exclusion_list_has_the_five_held_out_duplicates():
    assert len(io.EXCLUDED_TRAINING_SUBJECTS) == 5


def test_loader_skips_any_subject_on_the_exclusion_list(data_dir, monkeypatch):
    """Adding a subject to the list is enough to keep it out, even if its files are fine."""
    assert 2 in [c.subject_id for c in io.find_training_cases(data_dir)]
    monkeypatch.setitem(io.EXCLUDED_TRAINING_SUBJECTS, 2, "Synthetic test exclusion.")
    assert [c.subject_id for c in io.find_training_cases(data_dir)] == [1, 3]


def test_missing_mask_raises(data_dir):
    (data_dir / "train" / "subject001" / "mask1.nii").unlink()
    with pytest.raises(FileNotFoundError):
        io.find_training_cases(data_dir)


def test_overlap_guard_catches_unexcluded_duplicate(data_dir):
    # Subject 3 is not excluded; make its CT identical to an evaluation CT.
    shutil.copy(
        data_dir / "eval" / "case_19" / "orig19.nii.gz",
        data_dir / "train" / "subject003" / "orig3.nii.gz",
    )
    with pytest.raises(io.HeldOutOverlapError, match="orig3"):
        io.find_training_cases(data_dir)


def test_overlap_guard_passes_without_eval_folder(data_dir):
    shutil.rmtree(data_dir / "eval")
    assert len(io.find_training_cases(data_dir)) == 3


def test_eval_cases_need_explicit_opt_in(data_dir):
    with pytest.raises(PermissionError):
        io.find_eval_cases(data_dir)
    cases = io.find_eval_cases(data_dir, allow_held_out=True)
    assert [c.name for c in cases] == ["case_19", "case_20"]
    assert cases[0].mask_path.name == "aorta19.nii.gz"


# --------------------------------------------------------------------------- loading


def test_load_case_returns_matching_grids(data_dir):
    case = io.find_training_cases(data_dir)[0]
    image, mask = io.load_case(case)
    assert image.GetSize() == mask.GetSize() == (6, 5, 4)
    np.testing.assert_allclose(image.GetSpacing(), (0.7, 0.8, 1.5), rtol=1e-6)


def test_load_case_rejects_mismatched_grid(data_dir):
    case = io.find_training_cases(data_dir)[0]
    shifted = make_image(origin=(0.0, 0.0, 0.0), seed=5)
    sitk.WriteImage(shifted, str(case.mask_path))
    with pytest.raises(ValueError, match="origin"):
        io.load_case(case)


# ------------------------------------------------------------------ non-orthonormal transforms


def _write_rotated_nifti(path: Path, rotation_ras: np.ndarray, spacing, origin_ras, data):
    """Write a NIfTI whose only transform is an sform (code 2), like subjects 16-25."""
    import nibabel as nib

    affine = np.eye(4)
    affine[:3, :3] = rotation_ras * np.asarray(spacing)
    affine[:3, 3] = origin_ras
    nii = nib.Nifti1Image(data, affine)
    nii.set_sform(affine, code=2)
    nii.set_qform(None, code=0)
    nib.save(nii, str(path))
    return affine


def _oblique_rotation(z_degrees: float, y_degrees: float) -> np.ndarray:
    """Tilt about the z axis and then the y axis, like subject 24's few-degree tilt."""
    a, b = np.radians(z_degrees), np.radians(y_degrees)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1.0, 0], [-np.sin(b), 0, np.cos(b)]])
    return rz @ ry


def test_rounded_oblique_transform_is_loaded_and_corrected(tmp_path):
    """A rounded oblique sform that SimpleITK rejects still loads, with correct coordinates."""
    rng = np.random.default_rng(1)
    data = rng.integers(-1000, 1000, size=(20, 18, 16)).astype(np.int16)
    # Rounded coarsely enough that SimpleITK rejects it, as it does subject 24.
    rotation = np.round(_oblique_rotation(3.5, -2.7), 3)
    affine = _write_rotated_nifti(
        tmp_path / "oblique.nii.gz", rotation, (1.5, 1.5, 1.5), (100.0, -50.0, 20.0), data
    )

    image = io.load_image(tmp_path / "oblique.nii.gz")

    # Voxel values unchanged (nibabel [i, j, k] vs SimpleITK [k, j, i]).
    assert np.array_equal(sitk.GetArrayFromImage(image), data.transpose(2, 1, 0))
    # Direction is now an exact rotation.
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    assert np.allclose(direction.T @ direction, np.eye(3), atol=1e-12)
    # Every voxel lands within a tiny distance of where the file puts it (in LPS).
    idx = np.array([[0, 0, 0], [19, 17, 15], [5, 9, 3]], dtype=float)
    expected = (np.c_[idx, np.ones(3)] @ affine.T)[:, :3] * np.array([-1, -1, 1])
    got = io.index_to_physical(image, idx)
    assert np.abs(got - expected).max() < 0.2
    # The correction is recorded and is small.
    assert 0 < io.orthonormalisation_shift_mm(image) < 0.2  # fallback path was used


def test_far_from_rotation_is_refused(tmp_path):
    """A badly sheared transform is a real problem, not rounding: refuse to guess."""
    data = np.zeros((4, 4, 4), dtype=np.int16)
    sheared = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    _write_rotated_nifti(tmp_path / "sheared.nii", sheared, (1, 1, 1), (0, 0, 0), data)
    with pytest.raises(ValueError, match="nearest rotation"):
        io.load_nifti_orthonormalised(tmp_path / "sheared.nii")


def test_clean_files_are_not_flagged(tmp_path):
    image = make_image()
    sitk.WriteImage(image, str(tmp_path / "clean.nii"))
    assert io.orthonormalisation_shift_mm(io.load_image(tmp_path / "clean.nii")) == 0.0


def test_load_nifti_accepts_nifti_and_refuses_other_formats(tmp_path):
    import nibabel as nib

    data = np.zeros((4, 3, 2), dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(tmp_path / "ok.nii.gz"))
    assert io.load_nifti(tmp_path / "ok.nii.gz").shape == (4, 3, 2)

    nib.save(nib.MGHImage(data, np.eye(4)), str(tmp_path / "other.mgz"))
    with pytest.raises(TypeError, match="expected a NIfTI image"):
        io.load_nifti(tmp_path / "other.mgz")


def test_sha256_reads_the_whole_file_in_chunks(tmp_path):
    data = bytes(range(256)) * 9000  # more than one chunk
    path = tmp_path / "f.bin"
    path.write_bytes(data)
    assert io.sha256(path, chunk_size=1000) == hashlib.sha256(data).hexdigest()


def test_unit_has_length_one_and_keeps_float_precision():
    np.testing.assert_allclose(io.unit([3, 0, 4]), [0.6, 0.0, 0.8])
    assert io.unit([3, 0, 4]).dtype == np.float64
    single = io.unit(np.array([1.0, 2.0, 2.0], dtype=np.float32))
    assert single.dtype == np.float32
    assert float(np.linalg.norm(single)) == pytest.approx(1.0, abs=1e-6)
