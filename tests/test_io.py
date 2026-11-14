"""Tests for aorta_branch.io, on small synthetic volumes (no patient data)."""

from __future__ import annotations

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
