"""Area 1: geometry of each scan.

How big the scan is, how fine its voxels are, which way its axes point, whether
its two NIfTI transforms agree with each other and with SimpleITK, and how much
of the aorta it covers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from aorta_branch import io

#: Smallest branch diameter the challenge scores, in mm.
MIN_BRANCH_DIAMETER_MM = 2.0

# LPS (SimpleITK) to RAS (NIfTI / nibabel): flip x and y.
_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def grid_info(image: sitk.Image) -> dict:
    """Size, spacing, field of view, anisotropy and voxels across a 2 mm branch."""
    size = np.asarray(image.GetSize())
    spacing = np.asarray(image.GetSpacing())
    inplane = float(np.mean(spacing[:2]))
    return {
        "size_x": int(size[0]),
        "size_y": int(size[1]),
        "size_z": int(size[2]),
        "spacing_x": float(spacing[0]),
        "spacing_y": float(spacing[1]),
        "spacing_z": float(spacing[2]),
        "fov_x_mm": float(size[0] * spacing[0]),
        "fov_y_mm": float(size[1] * spacing[1]),
        "fov_z_mm": float(size[2] * spacing[2]),
        "anisotropy": float(spacing.max() / spacing.min()),
        "voxels_across_2mm_inplane": MIN_BRANCH_DIAMETER_MM / inplane,
        "voxels_across_2mm_slice": MIN_BRANCH_DIAMETER_MM / float(spacing[2]),
    }


def orientation_info(image: sitk.Image) -> dict:
    """Orientation code (e.g. ``LPS``) and the largest tilt of an axis away from the body axes.

    The tilt is the angle, in degrees, between each image axis and the nearest
    of the x, y, z axes; the largest of the three is reported. Zero means the
    scan grid is perfectly aligned.
    """
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    code = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(image.GetDirection())
    cosines = np.clip(np.abs(direction).max(axis=0), -1.0, 1.0)
    return {
        "orientation": code,
        "max_tilt_deg": float(np.degrees(np.arccos(cosines)).max()),
    }


def header_info(path: Path | str, image: sitk.Image) -> dict:
    """NIfTI header checks: data type, scaling, qform vs sform, and agreement with SimpleITK.

    * ``qform_code`` / ``sform_code``: 0 means that transform is not set.
    * ``qform_sform_max_diff_mm``: largest difference in where the two transforms
      put the corners of the volume (only meaningful when both codes are non-zero).
    * ``sitk_vs_nifti_max_diff_mm``: largest difference between the transform
      nibabel would choose and the one SimpleITK actually uses. Near zero means
      SimpleITK reads the coordinates the file intends.
    """
    nii = io.load_nifti(path)
    hdr = nii.header
    shape = np.asarray(nii.shape[:3])
    corners = np.array(
        [
            [i, j, k, 1.0]
            for i in (0, shape[0] - 1)
            for j in (0, shape[1] - 1)
            for k in (0, shape[2] - 1)
        ]
    ).T
    # With coded=False these return a plain 4x4 array (nibabel's type hints also
    # allow the coded=True tuple); np.asarray states that without copying.
    qform, qcode = np.asarray(hdr.get_qform(coded=False)), int(hdr["qform_code"])
    sform, scode = np.asarray(hdr.get_sform(coded=False)), int(hdr["sform_code"])
    slope, inter = hdr.get_slope_inter()

    # SimpleITK's index -> physical transform, converted to RAS for comparison.
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    sitk_affine = np.eye(4)
    sitk_affine[:3, :3] = direction * np.asarray(image.GetSpacing())
    sitk_affine[:3, 3] = image.GetOrigin()
    sitk_ras = _LPS_TO_RAS @ sitk_affine

    if nii.affine is None:
        raise ValueError(f"{path}: NIfTI file has no spatial transform")
    nifti_affine = nii.affine

    def corner_diff(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs((a @ corners) - (b @ corners)).max())

    return {
        "dtype": str(hdr.get_data_dtype()),
        "scl_slope": float(slope) if slope is not None else np.nan,
        "scl_inter": float(inter) if inter is not None else np.nan,
        "qform_code": qcode,
        "sform_code": scode,
        "qform_sform_max_diff_mm": corner_diff(qform, sform),
        "sitk_vs_nifti_max_diff_mm": corner_diff(nifti_affine, sitk_ras),
    }


def coverage(profile: pd.DataFrame) -> dict:
    """How much aorta the mask covers, from its per-slice profile (see ``mask.slice_profile``).

    * ``aorta_z_extent_mm``: head-to-foot distance between the top and bottom mask slices.
    * ``aorta_path_length_mm``: length of the line joining the slice centres, which
      also counts sideways curvature.
    """
    centres = profile[["cx_mm", "cy_mm", "cz_mm"]].to_numpy()
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    return {
        "aorta_z_extent_mm": float(centres[:, 2].max() - centres[:, 2].min()),
        "aorta_path_length_mm": float(steps.sum()),
        "aorta_n_slices": len(profile),
    }
