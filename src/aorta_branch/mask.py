"""Area 3: the supplied aorta mask, plus the cropping and distance helpers.

Everything here works on numpy arrays in SimpleITK's ``[z, y, x]`` order, with
voxel spacing passed in the same order (``spacing_zyx``) so that every distance
is in millimetres, even when voxels are not cubic.

Main pieces:

* :func:`crop_to_mask` cuts a case down to the aorta plus a margin, which keeps
  memory and run time low on the 512 x 512 scans.
* :func:`signed_distance_mm` gives every voxel its distance to the mask surface
  (negative inside, positive outside). Intensity and mask-fit metrics use it.
* :func:`mask_summary`, :func:`slice_profile`, :func:`end_summary`,
  :func:`edge_profile` and :func:`surface_roughness` are the Area 3 metrics.
"""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from skimage import measure

from aorta_branch import io

# --------------------------------------------------------------------------- helpers


def spacing_zyx(image: sitk.Image) -> np.ndarray:
    """Voxel spacing in numpy axis order ``(z, y, x)``, in mm."""
    return np.asarray(image.GetSpacing(), dtype=float)[::-1]


def bounding_box_with_margin(
    mask: sitk.Image, margin_mm: float = 35.0
) -> tuple[list[int], list[int]]:
    """Index box of the mask's non-zero voxels plus ``margin_mm`` on every side, clamped.

    The margin is converted to voxels separately for each axis using that axis's
    spacing, rounding up, so the box is at least ``margin_mm`` wide everywhere even
    when voxels are not cubic. The box never extends past the image.

    Returns:
        ``(start, size)`` as voxel indices in ``(x, y, z)`` order, the arguments
        ``sitk.RegionOfInterest`` takes.

    Raises:
        ValueError: the mask is empty.
    """
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(mask > 0, sitk.sitkUInt8))
    if not stats.HasLabel(1):
        raise ValueError("Mask is empty")
    bbox = stats.GetBoundingBox(1)  # (x0, y0, z0, sx, sy, sz)
    dim = mask.GetDimension()
    start, size = [], []
    for axis in range(dim):
        pad = math.ceil(margin_mm / mask.GetSpacing()[axis])
        lo = max(0, bbox[axis] - pad)
        hi = min(mask.GetSize()[axis], bbox[axis] + bbox[axis + dim] + pad)
        start.append(lo)
        size.append(hi - lo)
    return start, size


def crop_to_mask(
    image: sitk.Image, mask: sitk.Image, margin_mm: float = 35.0
) -> tuple[sitk.Image, sitk.Image]:
    """Crop image and mask to the mask's bounding box plus ``margin_mm`` on every side.

    The box comes from :func:`bounding_box_with_margin`. Uses
    ``sitk.RegionOfInterest``, so the cropped images keep the correct origin and
    every physical coordinate is unchanged.
    """
    start, size = bounding_box_with_margin(mask, margin_mm)
    return (
        sitk.RegionOfInterest(image, size, start),
        sitk.RegionOfInterest(mask, size, start),
    )


def _label(binary: np.ndarray, structure: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected components: ``ndimage.label`` with its usual ``(labels, count)`` return.

    Without an ``output`` argument scipy always returns this pair; its type hints
    also allow a bare count, so the result is narrowed here once.
    """
    labels, count = cast(tuple[np.ndarray, int], ndimage.label(binary, structure=structure))
    return labels, count


def signed_distance_mm(mask: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Distance in mm from each voxel to the mask surface: negative inside, positive outside.

    Inside voxels get minus the distance to the nearest background voxel, and
    outside voxels the distance to the nearest mask voxel. So the boundary lies
    between -1 and +1 voxel, and values are exact multiples of the spacing along
    each axis. Returned as float32 to save memory.
    """
    mask = mask.astype(bool)
    # With the default arguments these return one distance array; scipy's type
    # hints also allow the other return shapes, hence the casts.
    outside = cast(np.ndarray, ndimage.distance_transform_edt(~mask, sampling=spacing))
    inside = cast(np.ndarray, ndimage.distance_transform_edt(mask, sampling=spacing))
    return (outside - inside).astype(np.float32)


# --------------------------------------------------------------------------- whole-mask metrics


def mask_summary(mask: np.ndarray, spacing: np.ndarray) -> dict:
    """Is the mask binary, how many 3D pieces does it have, any holes, and its volume.

    Pieces use 26-connectivity (voxels touching at a corner count as connected).
    Holes are cavities fully enclosed by the mask in 3D.
    """
    values = np.unique(mask)
    binary = mask > 0
    labels, n_pieces = _label(binary, np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel())[1:] if n_pieces else np.array([0])
    filled = cast(np.ndarray, ndimage.binary_fill_holes(binary))  # never None without output=
    voxel_ml = float(np.prod(spacing)) / 1000.0
    return {
        "mask_values": " ".join(str(v) for v in values[:10]),
        "mask_is_binary": bool(set(values.tolist()) <= {0, 1}),
        "mask_pieces": int(n_pieces),
        "mask_largest_piece_frac": float(sizes.max() / sizes.sum()) if sizes.sum() else 0.0,
        "mask_hole_voxels": int(filled.sum() - binary.sum()),
        "mask_volume_ml": float(binary.sum() * voxel_ml),
    }


def slice_profile(mask_image: sitk.Image, min_piece_mm2: float = 10.0) -> pd.DataFrame:
    """Per axial slice: area, equivalent diameter, number of pieces and centre point.

    Slices are taken along the image's third axis, which runs head-to-foot in
    every case here (the largest tilt is a few degrees). Only slices containing
    mask are returned, ordered from superior to inferior.

    Columns: ``k`` (slice index), ``area_mm2``, ``diameter_mm`` (diameter of a
    circle with the same area), ``n_pieces`` (2D pieces at least ``min_piece_mm2``
    in area; two pieces usually means the iliac split), and the centre point
    ``cx_mm, cy_mm, cz_mm`` in physical millimetres.
    """
    arr = sitk.GetArrayViewFromImage(mask_image) > 0
    sx, sy = mask_image.GetSpacing()[:2]
    pixel_mm2 = sx * sy
    rows = []
    for k in np.flatnonzero(arr.any(axis=(1, 2))):
        sl = arr[k]
        labels, n = _label(sl, np.ones((3, 3)))
        piece_areas = np.bincount(labels.ravel())[1:] * pixel_mm2
        ys, xs = np.nonzero(sl)
        centre = io.index_to_physical(mask_image, [xs.mean(), ys.mean(), k])
        area = sl.sum() * pixel_mm2
        rows.append(
            {
                "k": int(k),
                "area_mm2": float(area),
                "diameter_mm": float(2.0 * np.sqrt(area / np.pi)),
                "n_pieces": int((piece_areas >= min_piece_mm2).sum()),
                "cx_mm": centre[0],
                "cy_mm": centre[1],
                "cz_mm": centre[2],
            }
        )
    profile = pd.DataFrame(rows)
    return profile.sort_values("cz_mm", ascending=False, ignore_index=True)  # LPS: +z = superior


def end_summary(profile: pd.DataFrame, n_slices_total: int, end_mm: float = 5.0) -> dict:
    """Describe the superior and inferior ends of the mask.

    * ``*_end_area_ratio``: mean area over the last ``end_mm`` of the mask divided
      by the median area. Near 1 means the mask stops abruptly (a flat crop plane);
      a taper gives a small ratio.
    * ``*_end_at_image_edge``: the mask reaches the first or last slice of the image,
      so the aorta continues beyond the scan.
    * ``split_slices_lower_half``: slices in the inferior half where the mask splits
      into two or more pieces, as it does below the iliac bifurcation.
    * ``split_slices_upper_half``: the same in the superior half. In scans that
      include the chest, an axial slice through the aortic arch cuts the aorta
      twice (ascending and descending), which also gives two pieces.
    """
    median_area = profile["area_mm2"].median()
    z = profile["cz_mm"].to_numpy()
    out = {}
    for name, near_end in (
        ("superior", z >= z.max() - end_mm),
        ("inferior", z <= z.min() + end_mm),
    ):
        out[f"{name}_end_area_ratio"] = float(
            profile.loc[near_end, "area_mm2"].mean() / median_area
        )
    k = profile["k"]
    k_sup, k_inf = int(k.iloc[0]), int(k.iloc[-1])
    out["superior_end_at_image_edge"] = k_sup in (0, n_slices_total - 1)
    out["inferior_end_at_image_edge"] = k_inf in (0, n_slices_total - 1)
    lower_half = z <= np.median(z)
    split = (profile["n_pieces"] >= 2).to_numpy()
    out["split_slices_lower_half"] = int((split & lower_half).sum())
    out["split_slices_upper_half"] = int((split & ~lower_half).sum())
    return out


# --------------------------------------------------------------------------- mask vs image


def edge_profile(
    image: np.ndarray,
    signed_distance: np.ndarray,
    lo_mm: float = -3.0,
    hi_mm: float = 5.0,
    step_mm: float = 0.5,
) -> pd.DataFrame:
    """Median HU in thin shells around the mask surface.

    Negative distances are inside the mask. If the mask hugs the lumen, HU
    drops from blood level to tissue level right at distance 0. If HU stays
    high for a millimetre or two outside, the mask is too tight.
    """
    edges = np.arange(lo_mm, hi_mm + step_mm / 2, step_mm)
    sel = (signed_distance >= lo_mm) & (signed_distance < hi_mm)
    d, hu = signed_distance[sel], image[sel]
    bins = np.digitize(d, edges) - 1
    rows = []
    for i in range(len(edges) - 1):
        vals = hu[bins == i]
        rows.append(
            {
                "distance_mm": float((edges[i] + edges[i + 1]) / 2),
                "median_hu": float(np.median(vals)) if vals.size else np.nan,
                "n_voxels": int(vals.size),
            }
        )
    return pd.DataFrame(rows)


def mask_fit(
    image: np.ndarray,
    signed_distance: np.ndarray,
    spacing: np.ndarray,
    lumen_hu: float,
    tissue_hu: float,
) -> dict:
    """How lumen-like the voxels just inside and just outside the mask are.

    Each value is (median HU of the band - tissue) / (lumen - tissue): 0 looks like
    soft tissue, 1 looks like blood.

    * ``inside_layer_lumen_frac``: the last voxel layer inside the mask.
    * ``outside_layer_lumen_frac``: the first voxel layer outside. Partial volume
      (a voxel that is half blood, half wall) makes this naturally somewhere
      between 0 and 1, more so for large voxels.
    * ``outside_2to3mm_lumen_frac``: 2-3 mm outside, beyond partial volume. A high
      value here means the mask genuinely misses lumen (under-segmentation).

    Bands are defined from the voxel size, so they work for 0.7 mm and 1.5 mm grids.
    """
    layer = float(np.max(spacing)) * 1.001
    span = lumen_hu - tissue_hu

    def frac(sel: np.ndarray) -> float:
        return float((np.median(image[sel]) - tissue_hu) / span) if sel.any() else np.nan

    return {
        "inside_layer_lumen_frac": frac((signed_distance < 0) & (signed_distance >= -layer)),
        "outside_layer_lumen_frac": frac((signed_distance > 0) & (signed_distance <= layer)),
        "outside_2to3mm_lumen_frac": frac((signed_distance > 2.0) & (signed_distance <= 3.0)),
    }


def surface_roughness(mask: np.ndarray, spacing: np.ndarray, sigma_vox: float = 1.0) -> dict:
    """Staircasing: surface area of the raw mask divided by that of a lightly smoothed copy.

    A smooth tube gives a ratio close to 1. Voxel steps add area, so a blocky
    mask gives a larger ratio. Smoothing is a Gaussian of ``sigma_vox`` voxels.
    """
    padded = np.pad(mask.astype(np.float32), 2)
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5, spacing=tuple(spacing))
    raw_area = measure.mesh_surface_area(verts, faces)
    smooth = ndimage.gaussian_filter(padded, sigma_vox)
    verts, faces, _, _ = measure.marching_cubes(smooth, 0.5, spacing=tuple(spacing))
    smooth_area = measure.mesh_surface_area(verts, faces)
    return {
        "surface_area_mm2": float(raw_area),
        "surface_roughness_ratio": float(raw_area / smooth_area),
    }
