"""Finding, loading and locating the scans.

This module is the single entry point to the data on disk. It does four jobs:

1. **Discovery.** Find each training subject's CT (``origN``) and aorta mask
   (``maskN``) under ``data/train/subjectNNN/``, in either ``.nii`` or ``.nii.gz``.
2. **Protecting the held-out set.** Training subjects 19-23 are byte-identical
   copies of the five evaluation cases, so they are excluded. A checksum guard
   also refuses to run if any *other* training file matches an evaluation file.
   Evaluation cases can only be listed with an explicit opt-in, and this module
   never reads their annotations.
3. **Loading.** Read scans with SimpleITK. A file whose stored rotation is very
   slightly invalid (rounded, so not exactly orthonormal) is read with nibabel
   instead and its rotation snapped to the nearest true rotation; see
   :func:`load_image`.
4. **Coordinates.** Convert between voxel indices and physical millimetres using
   the image's origin, spacing and direction matrix, exactly as SimpleITK does.

Axis-order note: SimpleITK indices and points are ``(x, y, z)``, but
``sitk.GetArrayFromImage`` returns a numpy array indexed ``[z, y, x]``. The
coordinate helpers here always take and return ``(x, y, z)``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import numpy.typing as npt
import SimpleITK as sitk
from nibabel.arrayproxy import ArrayProxy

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


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes, as hex."""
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
            digest = sha256(path)
            clashes.extend(
                f"{path.name} == {c.parent.name}/{c.name}"
                for c in candidates
                if sha256(c) == digest
            )
    if clashes:
        raise HeldOutOverlapError(
            "Training files duplicate held-out evaluation files: "
            + "; ".join(clashes)
            + ". Add these subjects to EXCLUDED_TRAINING_SUBJECTS."
        )


# --------------------------------------------------------------------------- loading


#: Metadata key set on images whose direction matrix was orthonormalised on load.
#: Its value is the largest shift that caused, in mm, over the volume's corners.
ORTHONORMALISED_KEY = "aorta_branch:direction_orthonormalised_max_shift_mm"

#: Refuse to "fix" a direction matrix further than this from a true rotation.
MAX_DIRECTION_ERROR = 1e-2

# LPS (SimpleITK) <-> RAS (NIfTI / nibabel): flip x and y.
_LPS_RAS = np.diag([-1.0, -1.0, 1.0])


# --------------------------------------------------------------------------- header only


@dataclass(frozen=True)
class HeaderGrid:
    """A file's voxel grid as its header states it."""

    size: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]

    @property
    def voxels(self) -> int:
        return math.prod(self.size)

    def voxels_at(self, spacing_mm: float) -> int:
        """Voxels the whole field would have if resampled to cubes of ``spacing_mm``."""
        pairs = zip(self.size, self.spacing_mm, strict=True)
        return math.prod(max(1, round(n * s / spacing_mm)) for n, s in pairs)


def read_header(path: Path | str) -> HeaderGrid:
    """The grid of a NIfTI file from its header alone (the voxels are not read)."""
    header = cast(Any, nib.load(str(path))).header  # a Nifti1Header; voxels stay on disk
    shape = header.get_data_shape()
    zooms = header.get_zooms()
    if len(shape) < 3:
        raise ValueError(f"{path} is not a 3D scan")
    size = (int(shape[0]), int(shape[1]), int(shape[2]))
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    return HeaderGrid(size, spacing)


# --------------------------------------------------------------------------- loading


def load_image(path: Path | str) -> sitk.Image:
    """Read a NIfTI file with SimpleITK, keeping its stored pixel type.

    SimpleITK refuses files whose direction matrix is not exactly orthonormal
    (a pure rotation). This happens when an oblique scan's transform was stored
    with rounded numbers, as in training subject 24. SimpleITK's permissive mode
    reads such files but applies the rotation wrongly (tens of mm off), so it is
    not used. Instead, :func:`load_nifti_orthonormalised` reads the file with
    nibabel and replaces the direction with the nearest true rotation. The image
    gets the :data:`ORTHONORMALISED_KEY` metadata entry recording how far that
    moved any voxel (well under a voxel for subject 24).
    """
    try:
        return sitk.ReadImage(str(path))
    except RuntimeError as err:
        if "orthonormal" not in str(err):
            raise
        return load_nifti_orthonormalised(path)


def load_nifti(path: Path | str) -> nib.Nifti1Image:
    """Open a file with nibabel and check that it is NIfTI (``.nii`` / ``.nii.gz``).

    ``nib.load`` accepts many formats and returns a generic image; this narrows it
    to a NIfTI image, whose header carries the qform, sform and scaling we read.
    NIfTI-2 files are accepted too (``Nifti2Image`` is a subclass).

    Raises:
        TypeError: the file is readable by nibabel but is not NIfTI.
    """
    image = nib.load(str(path))
    if not isinstance(image, nib.Nifti1Image):
        raise TypeError(f"{path}: expected a NIfTI image, got {type(image).__name__}")
    return image


def nearest_rotation(matrix: np.ndarray) -> np.ndarray:
    """The orthonormal matrix closest to ``matrix`` (polar decomposition via SVD)."""
    u, _, vt = np.linalg.svd(matrix)
    return u @ vt


def load_nifti_orthonormalised(path: Path | str) -> sitk.Image:
    """Read a 3D NIfTI with nibabel and build a SimpleITK image with an orthonormal direction.

    Uses the transform nibabel selects (sform if set, else qform), converts it
    from RAS to SimpleITK's LPS, splits it into spacing (column lengths) and
    direction (unit columns), and snaps the direction to the nearest rotation.
    Origin and spacing are kept exactly.

    Raises:
        ValueError: the image is not 3D, or its direction is too far from a
            rotation (more than :data:`MAX_DIRECTION_ERROR`) to be a rounding issue.
    """
    nii = load_nifti(path)
    if len(nii.shape) != 3:
        raise ValueError(f"{path}: expected a 3D image, got shape {nii.shape}")

    slope, inter = nii.header.get_slope_inter()
    identity_scaling = slope in (None, 1.0) and inter in (None, 0.0)
    # A file on disk is read through an ArrayProxy; with identity scaling, read the
    # stored values unconverted so the pixel type is kept.
    if identity_scaling and isinstance(nii.dataobj, ArrayProxy):
        data = nii.dataobj.get_unscaled()
    else:
        data = np.asanyarray(nii.dataobj)

    if nii.affine is None:
        raise ValueError(f"{path}: NIfTI file has no spatial transform")
    affine_lps = _LPS_RAS @ nii.affine[:3, :3]
    origin = _LPS_RAS @ nii.affine[:3, 3]
    spacing = np.linalg.norm(affine_lps, axis=0)
    direction_raw = affine_lps / spacing
    direction = nearest_rotation(direction_raw)
    error = float(np.abs(direction - direction_raw).max())
    if error > MAX_DIRECTION_ERROR:
        raise ValueError(
            f"{path}: direction matrix is {error:.3g} from the nearest rotation; "
            "too large to be a rounding issue, refusing to guess."
        )

    # Largest shift of any volume corner caused by the correction.
    shape = np.asarray(nii.shape)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * (shape - 1)
    shift = float(np.abs(corners @ ((direction - direction_raw) * spacing).T).max())

    # nibabel arrays are indexed [i, j, k]; SimpleITK arrays are [k, j, i].
    image = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(data, (2, 1, 0))))
    image.SetSpacing(spacing.tolist())
    image.SetOrigin(origin.tolist())
    image.SetDirection(direction.ravel().tolist())
    image.SetMetaData(ORTHONORMALISED_KEY, f"{shift:.6g}")
    return image


def orthonormalisation_shift_mm(image: sitk.Image) -> float:
    """How far (mm) :func:`load_image` moved voxels to fix the direction; 0 if untouched."""
    if image.HasMetaDataKey(ORTHONORMALISED_KEY):
        return float(image.GetMetaData(ORTHONORMALISED_KEY))
    return 0.0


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


def unit(v: npt.ArrayLike) -> np.ndarray:
    """``v`` scaled to length 1, keeping a float input's own precision."""
    a = np.asarray(v)
    if not np.issubdtype(a.dtype, np.floating):
        a = a.astype(float)
    return a / np.linalg.norm(a)


def index_to_physical(image: sitk.Image, index_xyz: npt.ArrayLike) -> np.ndarray:
    """Convert continuous voxel indices ``(x, y, z)`` to physical points in mm.

    Accepts a single index of shape ``(3,)`` or many of shape ``(N, 3)``. Matches
    ``image.TransformContinuousIndexToPhysicalPoint``.
    """
    m, origin = _affine_parts(image)
    index = np.asarray(index_xyz, dtype=float)
    return index @ m.T + origin


def physical_to_index(image: sitk.Image, point_mm: npt.ArrayLike) -> np.ndarray:
    """Convert physical points in mm to continuous voxel indices ``(x, y, z)``.

    The exact inverse of :func:`index_to_physical`. Round the result to get the
    nearest voxel. Accepts shape ``(3,)`` or ``(N, 3)``.
    """
    m, origin = _affine_parts(image)
    point = np.asarray(point_mm, dtype=float)
    return np.linalg.solve(m, (point - origin).T).T
