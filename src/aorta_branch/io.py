"""Finding, loading and locating the scans.

This module is the single entry point to the data on disk. It does three jobs:

1. **Discovery.** Find each training subject's CT (``origN``) and aorta mask
   (``maskN``) under ``data/train/subjectNNN/``, in either ``.nii`` or ``.nii.gz``.
2. **Protecting the held-out set.** Training subjects 19-23 are byte-identical
   copies of the five evaluation cases, so they are excluded. A checksum guard
   also refuses to run if any *other* training file matches an evaluation file.
   Evaluation cases can only be listed with an explicit opt-in, and this module
   never reads their annotations.
3. **Coordinates.** Convert between voxel indices and physical millimetres using
   the image's origin, spacing and direction matrix, exactly as SimpleITK does.

Axis-order note: SimpleITK indices and points are ``(x, y, z)``, but
``sitk.GetArrayFromImage`` returns a numpy array indexed ``[z, y, x]``. The
coordinate helpers here always take and return ``(x, y, z)``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk

#: Default data folder: ``<repo>/data``.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

#: Training subjects left out of every analysis, with the reason.
EXCLUDED_TRAINING_SUBJECTS: dict[int, str] = {
    n: f"Byte-identical copy of evaluation case_{n} (held-out test set)."
    for n in (19, 20, 21, 22, 23)
}

_NIFTI_SUFFIXES = (".nii", ".nii.gz")
_SUBJECT_DIR = re.compile(r"^subject(\d+)$")
_EVAL_DIR = re.compile(r"^case_(\d+)$")


class HeldOutOverlapError(RuntimeError):
    """A training file is identical to an evaluation file and is not excluded."""


@dataclass(frozen=True)
class Case:
    """Paths to one subject's CT and aorta mask."""

    subject_id: int
    image_path: Path
    mask_path: Path
    split: str  # "train" or "eval"

    @property
    def name(self) -> str:
        return (
            f"subject{self.subject_id:03d}" if self.split == "train" else f"case_{self.subject_id}"
        )


# --------------------------------------------------------------------------- discovery


def _find_nifti(folder: Path, stem: str) -> Path:
    """Return ``folder/stem.nii`` or ``folder/stem.nii.gz``; exactly one must exist."""
    found = [folder / f"{stem}{suffix}" for suffix in _NIFTI_SUFFIXES]
    found = [p for p in found if p.is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected exactly one of {stem}.nii / {stem}.nii.gz in {folder}")
    return found[0]


def find_training_cases(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    check_eval_overlap: bool = True,
) -> list[Case]:
    """List the training cases, sorted by subject ID, without the excluded subjects.

    Args:
        data_dir: Folder containing ``train/`` (and ``eval/`` for the overlap check).
        check_eval_overlap: Verify that no included training file is identical to
            an evaluation file (see :func:`check_no_eval_overlap`). On by default.

    Raises:
        FileNotFoundError: ``data_dir/train`` is missing, or a subject folder does
            not contain exactly one image and one mask.
        HeldOutOverlapError: an included training file duplicates an evaluation file.
    """
    train_dir = Path(data_dir) / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"No training folder at {train_dir}")

    cases = []
    for folder in sorted(train_dir.iterdir()):
        match = _SUBJECT_DIR.match(folder.name)
        if not folder.is_dir() or match is None:
            continue
        n = int(match.group(1))
        if n in EXCLUDED_TRAINING_SUBJECTS:
            continue
        cases.append(
            Case(
                subject_id=n,
                image_path=_find_nifti(folder, f"orig{n}"),
                mask_path=_find_nifti(folder, f"mask{n}"),
                split="train",
            )
        )
    cases.sort(key=lambda c: c.subject_id)

    if check_eval_overlap:
        check_no_eval_overlap(cases, Path(data_dir) / "eval")
    return cases


def find_eval_cases(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    allow_held_out: bool = False,
) -> list[Case]:
    """List the held-out evaluation cases (image and aorta mask paths only).

    The evaluation set measures accuracy *after* the method is final. It must
    never be used to tune anything, so this function refuses to run unless the
    caller passes ``allow_held_out=True``. It never returns annotation paths.
    """
    if not allow_held_out:
        raise PermissionError(
            "Evaluation cases are held out. Pass allow_held_out=True only when "
            "measuring the accuracy of a finished method."
        )
    eval_dir = Path(data_dir) / "eval"
    cases = []
    for folder in sorted(eval_dir.iterdir()):
        match = _EVAL_DIR.match(folder.name)
        if not folder.is_dir() or match is None:
            continue
        n = int(match.group(1))
        cases.append(
            Case(
                subject_id=n,
                image_path=_find_nifti(folder, f"orig{n}"),
                mask_path=_find_nifti(folder, f"aorta{n}"),
                split="eval",
            )
        )
    return sorted(cases, key=lambda c: c.subject_id)


# --------------------------------------------------------------------------- held-out guard


def _sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _eval_image_files(eval_dir: Path) -> list[Path]:
    """Image and aorta-mask files of every evaluation case (never annotations)."""
    files = []
    for folder in eval_dir.iterdir():
        match = _EVAL_DIR.match(folder.name)
        if folder.is_dir() and match is not None:
            n = match.group(1)
            for stem in (f"orig{n}", f"aorta{n}"):
                files.extend(folder / f"{stem}{s}" for s in _NIFTI_SUFFIXES)
    return [f for f in files if f.is_file()]


def check_no_eval_overlap(cases: Iterable[Case], eval_dir: Path | str) -> None:
    """Raise if any training image or mask is byte-identical to an evaluation file.

    Files are first compared by size, and only same-size pairs are hashed, so
    the check is fast. If ``eval_dir`` does not exist there is nothing to leak
    and the check passes.
    """
    eval_dir = Path(eval_dir)
    if not eval_dir.is_dir():
        return

    eval_by_size: dict[int, list[Path]] = {}
    for f in _eval_image_files(eval_dir):
        eval_by_size.setdefault(f.stat().st_size, []).append(f)

    clashes = []
    for case in cases:
        for path in (case.image_path, case.mask_path):
            candidates = eval_by_size.get(path.stat().st_size, [])
            if not candidates:
                continue
            digest = _sha256(path)
            clashes.extend(
                f"{path.name} == {c.parent.name}/{c.name}"
                for c in candidates
                if _sha256(c) == digest
            )
    if clashes:
        raise HeldOutOverlapError(
            "Training files duplicate held-out evaluation files: "
            + "; ".join(clashes)
            + ". Add these subjects to EXCLUDED_TRAINING_SUBJECTS."
        )


# --------------------------------------------------------------------------- loading


def load_image(path: Path | str) -> sitk.Image:
    """Read a NIfTI file with SimpleITK, keeping its stored pixel type."""
    return sitk.ReadImage(str(path))


def load_case(case: Case) -> tuple[sitk.Image, sitk.Image]:
    """Read a case's CT and mask, and check that they share the same grid.

    Raises:
        ValueError: the image and mask differ in size, spacing, origin or direction.
    """
    image = load_image(case.image_path)
    mask = load_image(case.mask_path)
    problems = grid_mismatches(image, mask)
    if problems:
        raise ValueError(f"{case.name}: image and mask grids differ ({', '.join(problems)})")
    return image, mask


def grid_mismatches(a: sitk.Image, b: sitk.Image, atol: float = 1e-4) -> list[str]:
    """Names of the grid properties (size, spacing, origin, direction) that differ."""
    checks = {
        "size": a.GetSize() == b.GetSize(),
        "spacing": np.allclose(a.GetSpacing(), b.GetSpacing(), atol=atol),
        "origin": np.allclose(a.GetOrigin(), b.GetOrigin(), atol=atol),
        "direction": np.allclose(a.GetDirection(), b.GetDirection(), atol=atol),
    }
    return [name for name, ok in checks.items() if not ok]


# --------------------------------------------------------------------------- coordinates


def _affine_parts(image: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(M, origin)`` such that ``point = origin + M @ index``.

    ``M = direction @ diag(spacing)``: column ``i`` is the physical step (mm)
    taken when index ``i`` increases by one.
    """
    dim = image.GetDimension()
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(dim, dim)
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    return direction * spacing, origin


def index_to_physical(image: sitk.Image, index_xyz: np.ndarray) -> np.ndarray:
    """Convert continuous voxel indices ``(x, y, z)`` to physical points in mm.

    Accepts a single index of shape ``(3,)`` or many of shape ``(N, 3)``. Matches
    ``image.TransformContinuousIndexToPhysicalPoint``.
    """
    m, origin = _affine_parts(image)
    index = np.asarray(index_xyz, dtype=float)
    return index @ m.T + origin


def physical_to_index(image: sitk.Image, point_mm: np.ndarray) -> np.ndarray:
    """Convert physical points in mm to continuous voxel indices ``(x, y, z)``.

    The exact inverse of :func:`index_to_physical`. Round the result to get the
    nearest voxel. Accepts shape ``(3,)`` or ``(N, 3)``.
    """
    m, origin = _affine_parts(image)
    point = np.asarray(point_mm, dtype=float)
    return np.linalg.solve(m, (point - origin).T).T
