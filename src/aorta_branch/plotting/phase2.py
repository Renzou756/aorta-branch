"""Phase 2 figures: each preprocessing step, the levels, denoising and the settings sweep."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from aorta_branch.plotting._common import CT_WINDOW_HU, MASK_COLOUR, save

CROP_COLOUR = "#ffd166"
REMOVED_COLOUR = "#ef233c"
VALID_COLOUR = "#4cc9f0"
TISSUE_COLOUR = "#2a6f97"
CUTOFF_COLOUR = "black"


def patient_window(blood_hu: float, tissue_hu: float) -> tuple[float, float]:
    """Display window centred on the patient's cutoff.

    It runs from half a contrast below the tissue level to half a contrast above
    the blood level, so patients with very different contrast look comparable.
    """
    contrast = blood_hu - tissue_hu
    return tissue_hu - 0.5 * contrast, blood_hu + 0.5 * contrast


def _lps(image: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """``[z, y, x]`` array of an image reoriented to LPS, and its spacing ``(z, y, x)``."""
    oriented = sitk.DICOMOrient(image, "LPS")
    return sitk.GetArrayFromImage(oriented), np.asarray(oriented.GetSpacing())[::-1]


def _extents(shape: tuple[int, ...], spacing: np.ndarray) -> dict[str, tuple]:
    """``imshow`` extents (mm) of the axial, coronal and sagittal planes of a ``[z, y, x]``."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    return {
        "axial": (0, nx * sx, ny * sy, 0),
        "coronal": (0, nx * sx, 0, nz * sz),
        "sagittal": (0, ny * sy, 0, nz * sz),
    }


Outlines = list[tuple[np.ndarray, str]]
Origin = Literal["upper", "lower"]


def _plane(
    ax: Axes,
    plane: np.ndarray,
    extent: tuple,
    origin: Origin,
    title: str,
    window: tuple[float, float] = CT_WINDOW_HU,
    outlines: Outlines | None = None,
) -> None:
    ax.imshow(
        plane,
        cmap="gray",
        vmin=window[0],
        vmax=window[1],
        extent=extent,
        origin=origin,
        interpolation="nearest",
    )
    for outline, colour in outlines or []:
        if outline.any() and not outline.all():
            ax.contour(
                outline.astype(float),
                levels=[0.5],
                colors=colour,
                linewidths=0.8,
                extent=extent,
                origin=origin,
            )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def _largest_section(section: np.ndarray) -> np.ndarray:
    """The largest connected piece of a 2D mask section.

    Where a slice cuts the aorta twice (the arch, in scans that include the
    chest), this picks one cross-section instead of a point between the two.
    """
    labels, n = _label2d(section)
    if n <= 1:
        return section
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (int(np.argmax(sizes)) + 1)


def _label2d(section: np.ndarray) -> tuple[np.ndarray, int]:
    image = sitk.ConnectedComponent(sitk.GetImageFromArray(section.astype(np.uint8)), True)
    labels = sitk.GetArrayFromImage(image)
    return labels, int(labels.max())


def _centre_indices(mask: np.ndarray) -> tuple[int, int, int]:
    """Slice indices ``(z, y, x)`` through the aorta.

    z is the mask's median slice. y (for the coronal slab) is the median of all
    mask voxels, which follows the long descending part of the aorta. x is the
    centre of the largest cross-section on slice z.
    """
    zs, ys, _ = np.nonzero(mask)
    k = int(np.median(zs))
    j = int(np.median(ys))
    section = _largest_section(mask[k])
    i = int(np.round(np.median(np.nonzero(section)[1])))
    return k, j, i


def _three_views(
    axes,
    arr: np.ndarray,
    spacing: np.ndarray,
    centre: tuple[int, int, int],
    outlines: Outlines | None = None,
    window: tuple[float, float] = CT_WINDOW_HU,
    label: str = "",
) -> None:
    """Axial, coronal and sagittal planes through ``centre`` on three axes."""
    k, j, i = centre
    ext = _extents(arr.shape, spacing)
    outlines = outlines or []
    ax_a, ax_c, ax_s = axes
    _plane(
        ax_a,
        arr[k],
        ext["axial"],
        "upper",
        f"{label}axial",
        window,
        [(m[k], c) for m, c in outlines],
    )
    _plane(
        ax_c,
        arr[:, j],
        ext["coronal"],
        "lower",
        f"{label}coronal",
        window,
        [(m[:, j], c) for m, c in outlines],
    )
    _plane(
        ax_s,
        arr[:, :, i],
        ext["sagittal"],
        "lower",
        f"{label}sagittal",
        window,
        [(m[:, :, i], c) for m, c in outlines],
    )


def _legend_below(fig: Figure, items: list[tuple[str, str]], **line_kwargs) -> None:
    handles = [Line2D([], [], color=c, label=label, **line_kwargs) for label, c in items]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncols=len(items))


# --------------------------------------------------------------------------- steps 2-4


def plot_fill_cleanup(
    image: sitk.Image,
    cleaned: sitk.Image,
    valid: sitk.Image,
    mask: sitk.Image,
    title: str,
    save_to: Path | str | None = None,
) -> Figure:
    """Step 2: an axial slice before and after the fill is replaced, with the valid-data mask."""
    raw, spacing = _lps(image)
    clean, _ = _lps(cleaned)
    val, _ = _lps(valid)
    msk, _ = _lps(mask)
    k = _centre_indices(msk > 0)[0]
    ext = _extents(raw.shape, spacing)["axial"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    _plane(
        axes[0], raw[k], ext, "upper", "before: stored values (window -2100 to 450)", (-2100, 450)
    )
    _plane(
        axes[1],
        clean[k],
        ext,
        "upper",
        "after: fill replaced with air (-1000 HU)",
        outlines=[(val[k] > 0, VALID_COLOUR)],
    )
    _plane(
        axes[2], val[k].astype(float), ext, "upper", "valid-data mask (white = real data)", (0, 1)
    )
    fig.suptitle(title)
    fig.tight_layout()
    return save(fig, save_to)


def plot_clipping(
    image: sitk.Image,
    clip_hu: tuple[float, float],
    fill_at_or_below: float,
    title: str,
    save_to: Path | str | None = None,
) -> Figure:
    """Step 2: histogram of every stored value, with the fill band and the clip range marked."""
    values = sitk.GetArrayViewFromImage(image).ravel()
    lo, hi = clip_hu
    edges = np.arange(float(values.min()) - 25, float(values.max()) + 75, 50)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.hist(values, bins=edges.tolist(), color="#555555", log=True)
    start, stop = float(edges[0]), float(edges[-1])
    if start < fill_at_or_below:
        ax.axvspan(
            start,
            fill_at_or_below,
            color=VALID_COLOUR,
            alpha=0.25,
            label=f"fill (at or below {fill_at_or_below:.0f}): becomes air, marked invalid",
        )
    ax.axvspan(
        max(start, fill_at_or_below),
        lo,
        color=CROP_COLOUR,
        alpha=0.3,
        label=f"below {lo:.0f}: clipped to {lo:.0f}",
    )
    if stop > hi:
        ax.axvspan(
            hi, stop, color=REMOVED_COLOUR, alpha=0.2, label=f"above {hi:.0f}: clipped to {hi:.0f}"
        )
    n_high = int((values > hi).sum())
    ax.set_xlabel("stored value (HU)")
    ax.set_ylabel("voxels (log scale)")
    ax.set_title(f"{title}: {n_high:,} voxels above {hi:.0f} HU", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout()
    return save(fig, save_to)


def plot_mask_cleanup(
    mask: sitk.Image, cleaned: sitk.Image, title: str, save_to: Path | str | None = None
) -> Figure:
    """Step 3: the kept piece and the removed pieces, projected front-to-back and side-on.

    Each removed piece is also ringed, so specks of a few voxels stay visible.
    """
    before, spacing = _lps(mask)
    after, _ = _lps(cleaned)
    kept = after > 0
    removed = (before > 0) & ~kept
    ext = _extents(before.shape, spacing)
    sz, sy, sx = spacing
    removed_img = sitk.GetImageFromArray(removed.astype(np.uint8))
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.ConnectedComponent(removed_img, True))
    centres = [stats.GetCentroid(label) for label in stats.GetLabels()]  # (x, y, z) in voxels
    n = len(centres)
    fig, axes = plt.subplots(1, 2, figsize=(9, 6.5))
    for ax, axis, key, (h_index, h_scale) in (
        (axes[0], 1, "coronal", (0, sx)),
        (axes[1], 2, "sagittal", (1, sy)),
    ):
        kept_p, removed_p = kept.any(axis=axis), removed.any(axis=axis)
        rgb = np.ones((*kept_p.shape, 3))
        rgb[kept_p] = (0.55, 0.55, 0.55)
        rgb[removed_p] = (0.94, 0.14, 0.24)
        ax.imshow(rgb, extent=ext[key], origin="lower", interpolation="nearest")
        for c in centres:
            ax.add_patch(
                Circle(
                    (c[h_index] * h_scale, c[2] * sz), 10, fill=False, color=REMOVED_COLOUR, lw=1.2
                )
            )
        ax.set_title(f"{key} projection", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    _legend_below(
        fig,
        [
            ("kept (largest piece)", "#8c8c8c"),
            (f"removed ({n} piece{'' if n == 1 else 's'})", REMOVED_COLOUR),
        ],
        lw=6,
    )
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, save_to)


def plot_crop_box(
    image: sitk.Image,
    mask: sitk.Image,
    index_start: list[int],
    index_size: list[int],
    title: str,
    save_to: Path | str | None = None,
) -> Figure:
    """Step 4: the crop box (cleaned mask's box plus margin) on three views of the scan."""
    box = sitk.Image(image.GetSize(), sitk.sitkUInt8)
    box.CopyInformation(image)
    ones = sitk.Image(index_size, sitk.sitkUInt8) + 1
    box = sitk.Paste(box, ones, index_size, [0, 0, 0], index_start)
    arr, spacing = _lps(image)
    msk, _ = _lps(mask)
    bx, _ = _lps(box)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    _three_views(
        axes,
        arr,
        spacing,
        _centre_indices(msk > 0),
        [(msk > 0, MASK_COLOUR), (bx > 0, CROP_COLOUR)],
    )
    _legend_below(fig, [("aorta mask", MASK_COLOUR), ("crop box", CROP_COLOUR)])
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, save_to)


# --------------------------------------------------------------------------- step 7


def plot_resample_tilt(
    image: sitk.Image,
    mask: sitk.Image,
    prepared_image: sitk.Image,
    prepared_mask: sitk.Image,
    prepared_valid: sitk.Image,
    title: str,
    save_to: Path | str | None = None,
) -> Figure:
    """Step 7 on a tilted scan: the stored grid (top) and the axis-aligned 0.75 mm output.

    In the output, the valid-data outline shows where the tilted original volume
    ends: its edges run at the tilt angle, and the corners outside it hold no data.
    """
    arr, spacing = _lps(image)
    msk, _ = _lps(mask)
    out, out_spacing = _lps(prepared_image)
    out_m, _ = _lps(prepared_mask)
    out_v, _ = _lps(prepared_valid)
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    _three_views(
        axes[0],
        arr,
        spacing,
        _centre_indices(msk > 0),
        [(msk > 0, MASK_COLOUR)],
        label="stored grid: ",
    )
    _three_views(
        axes[1],
        out,
        out_spacing,
        _centre_indices(out_m > 0),
        [(out_m > 0, MASK_COLOUR), (out_v > 0, VALID_COLOUR)],
        label="0.75 mm output: ",
    )
    _legend_below(fig, [("aorta mask", MASK_COLOUR), ("edge of the original data", VALID_COLOUR)])
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, save_to)


def _sample_axial(
    image: sitk.Image, centre_mm: tuple[float, float, float], half_width_mm: float, step_mm: float
) -> np.ndarray:
    """Nearest-neighbour samples of ``image`` on a fine axial grid around ``centre_mm``.

    Each voxel shows as a block of its true physical size, so two grids can be
    compared in the same frame whatever their spacing or direction.
    """
    n = int(round(2 * half_width_mm / step_mm))
    origin = (centre_mm[0] - half_width_mm, centre_mm[1] - half_width_mm, centre_mm[2])
    out = sitk.Resample(
        image,
        [n, n, 1],
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        origin,
        [step_mm, step_mm, step_mm],
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        -1000.0,
        sitk.sitkFloat32,
    )
    return sitk.GetArrayFromImage(out)[0]


def plot_grid_closeup(
    items: list[tuple[str, sitk.Image, Any, tuple[float, float, float]]],
    half_width_mm: float = 10.0,
    save_to: Path | str | None = None,
) -> Figure:
    """Step 7 close-up: the same small axial patch on the original grid and the 0.75 mm grid.

    ``items`` holds ``(label, original_image, prepared_case, centre_mm)``, with
    ``prepared_case`` a :class:`aorta_branch.preprocess.PreparedCase`. Each row uses
    that patient's own display window. Anterior is at the top and the patient's
    right on the left.
    """
    fig, axes = plt.subplots(len(items), 2, figsize=(8.6, 4.4 * len(items)), squeeze=False)
    ext = (-half_width_mm, half_width_mm, half_width_mm, -half_width_mm)
    for row, (label, original, prepared, centre) in zip(axes, items, strict=True):
        sp = original.GetSpacing()
        lv = prepared.report.levels
        window = patient_window(lv.blood_hu, lv.tissue_hu)
        panels = (
            (row[0], original, f"{label}: original, {sp[0]:.2f} x {sp[1]:.2f} x {sp[2]:.2f} mm"),
            (row[1], prepared.image, f"{label}: output, 0.75 mm cubes"),
        )
        for ax, img, name in panels:
            plane = _sample_axial(img, centre, half_width_mm, 0.05)
            _plane(ax, plane, ext, "upper", name, window)
    fig.suptitle(f"A {2 * half_width_mm:.0f} mm patch through the aorta: each block is one voxel")
    fig.tight_layout()
    return save(fig, save_to)


# --------------------------------------------------------------------------- step 5


def plot_level_histograms(
    items: list[tuple[str, sitk.Image, sitk.Image, Any]],
    ncols: int = 5,
    save_to: Path | str | None = None,
) -> Figure:
    """Step 5: each case's HU histogram with its measured tissue level, blood level and cutoff.

    ``items`` holds ``(label, image, valid_mask, levels)``, with ``levels`` an
    :class:`aorta_branch.preprocess.Levels`. Only valid voxels are counted.
    """
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.4 * nrows), squeeze=False)
    edges = np.arange(-300, 901, 10)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (label, image, valid, lv) in zip(axes.ravel(), items, strict=False):
        ax.axis("on")
        values = sitk.GetArrayViewFromImage(image)[sitk.GetArrayViewFromImage(valid) > 0]
        ax.hist(values, bins=edges, color="#9a9a9a", log=True)
        ax.axvline(lv.tissue_hu, color=TISSUE_COLOUR, lw=1.2)
        ax.axvline(lv.blood_hu, color=REMOVED_COLOUR, lw=1.2)
        ax.axvline(lv.cutoff_hu, color=CUTOFF_COLOUR, lw=1.2, ls="--")
        ax.set_title(f"{label}: cutoff {lv.cutoff_hu:.0f} HU", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    _legend_below(
        fig,
        [
            ("tissue level", TISSUE_COLOUR),
            ("blood level", REMOVED_COLOUR),
            ("cutoff (half-way)", CUTOFF_COLOUR),
        ],
    )
    fig.suptitle("HU histogram of each case (log scale) with its measured levels")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, save_to)


# --------------------------------------------------------------------------- step 6


def slab_and_axial(prepared: Any, slab_mm: float = 10.0) -> dict:
    """A coronal slab MIP through the aorta and an axial slice of a prepared case.

    Returns the planes (LPS display order), mask outlines and extents in mm.
    """
    arr, spacing = _lps(prepared.image)
    msk, _ = _lps(prepared.aorta_mask)
    msk = msk > 0
    k, j, _ = _centre_indices(msk)
    half = max(1, int(round(slab_mm / 2 / spacing[1])))
    lo, hi = max(0, j - half), min(arr.shape[1], j + half + 1)
    ext = _extents(arr.shape, spacing)
    return {
        "mip": arr[:, lo:hi].max(axis=1),
        "mip_outline": msk[:, lo:hi].any(axis=1),
        "axial": arr[k],
        "axial_outline": msk[k],
        "coronal_extent": ext["coronal"],
        "axial_extent": ext["axial"],
        "shape": arr.shape,
    }


def plot_denoise_comparison(
    title: str,
    by_method: Mapping[str, Any],
    slab_mm: float = 10.0,
    save_to: Path | str | None = None,
) -> Figure:
    """The checkpoint figure for one case: every denoiser side by side.

    Columns are methods. Rows: a ``slab_mm`` coronal slab MIP through the aorta;
    the same view thresholded at the patient's cutoff (white = at or above it,
    which is what the Phase 3 flood fill will see); an axial slice; and its
    thresholded version. Greyscale views use the patient's own window.
    ``by_method`` maps method name to :class:`aorta_branch.preprocess.PreparedCase`.
    """
    methods = list(by_method)
    lv = next(iter(by_method.values())).report.levels  # measured before denoising
    window = patient_window(lv.blood_hu, lv.tissue_hu)
    views = {m: slab_and_axial(p, slab_mm) for m, p in by_method.items()}
    nz, ny, nx = views[methods[0]]["shape"]
    col_w = 2.5
    heights = [nz / nx, nz / nx, ny / nx, ny / nx]
    fig, axes = plt.subplots(
        4,
        len(methods),
        figsize=(col_w * len(methods), col_w * sum(heights) + 1.3),
        height_ratios=heights,
        squeeze=False,
    )
    for col, m in enumerate(methods):
        v = views[m]
        _plane(
            axes[0, col],
            v["mip"],
            v["coronal_extent"],
            "lower",
            f"{m}\n{slab_mm:.0f} mm slab MIP",
            window,
            [(v["mip_outline"], MASK_COLOUR)],
        )
        _plane(
            axes[1, col],
            (v["mip"] >= lv.cutoff_hu).astype(float),
            v["coronal_extent"],
            "lower",
            "at or above cutoff",
            (0, 1),
        )
        _plane(
            axes[2, col],
            v["axial"],
            v["axial_extent"],
            "upper",
            "axial slice",
            window,
            [(v["axial_outline"], MASK_COLOUR)],
        )
        _plane(
            axes[3, col],
            (v["axial"] >= lv.cutoff_hu).astype(float),
            v["axial_extent"],
            "upper",
            "at or above cutoff",
            (0, 1),
        )
    fig.suptitle(
        f"{title}: blood {lv.blood_hu:.0f} HU, tissue {lv.tissue_hu:.0f} HU, "
        f"noise {lv.noise_sd_hu:.0f} HU, CNR {lv.cnr:.1f}, cutoff {lv.cutoff_hu:.0f} HU\n"
        f"display window {window[0]:.0f} to {window[1]:.0f} HU; green outline = aorta mask",
        fontsize=10,
    )
    # Keep a fixed 0.75 inch above the panels for the two-line title, whatever the height.
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_figheight()))
    return save(fig, save_to)


def plot_denoise_overview(
    rows: list[tuple[str, Mapping[str, Any]]],
    slab_mm: float = 10.0,
    title: str = "What the flood fill will see",
    save_to: Path | str | None = None,
) -> Figure:
    """Every comparison case at a glance: thresholded slab MIPs, one row per case."""
    methods = list(rows[0][1])
    views = [{m: slab_and_axial(p, slab_mm) for m, p in b.items()} for _, b in rows]
    heights = [v[methods[0]]["shape"][0] / v[methods[0]]["shape"][2] for v in views]
    col_w = 2.3
    fig, axes = plt.subplots(
        len(rows),
        len(methods),
        figsize=(col_w * len(methods), col_w * sum(heights) + 1.0),
        height_ratios=heights,
        squeeze=False,
    )
    for r, ((name, by_method), v) in enumerate(zip(rows, views, strict=True)):
        for c, m in enumerate(methods):
            cut = by_method[m].report.levels.cutoff_hu
            plane = (v[m]["mip"] >= cut).astype(float)
            _plane(axes[r, c], plane, v[m]["coronal_extent"], "lower", m if r == 0 else "", (0, 1))
        axes[r, 0].set_ylabel(name, fontsize=9)
    fig.suptitle(
        f"{title}: voxels at or above each patient's cutoff, {slab_mm:.0f} mm coronal slab"
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    return save(fig, save_to)


# --------------------------------------------------------------------------- settings sweep


def _settings_label(settings: Mapping[str, float]) -> str:
    return ", ".join(f"{k} {v:g}" for k, v in settings.items())


def plot_sweep(
    title: str,
    cells: Mapping[tuple[int, int], Any],
    row_settings: list[dict[str, float]],
    col_settings: list[dict[str, float]],
    binary: bool = True,
    slab_mm: float = 10.0,
    save_to: Path | str | None = None,
) -> Figure:
    """One denoiser over a grid of settings, on one case: the same slab MIP in every cell.

    ``cells`` maps ``(row, column)`` to a :class:`aorta_branch.preprocess.PreparedCase`.
    With ``binary`` each cell shows what the flood fill will see (white = at or
    above the cutoff); otherwise the greyscale MIP in the patient's window.
    Column labels add the voxel counts a method actually used, when it reports them.
    """
    nrows, ncols = len(row_settings), len(col_settings)
    first = cells[(0, 0)]
    lv = first.report.levels
    window = patient_window(lv.blood_hu, lv.tissue_hu)
    shape = slab_and_axial(first, slab_mm)["shape"]
    aspect = shape[0] / shape[2]
    col_w = 2.2
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(col_w * ncols + 0.6, col_w * aspect * nrows + 1.3),
        squeeze=False,
    )
    for (r, c), prepared in cells.items():
        v = slab_and_axial(prepared, slab_mm)
        ax = axes[r, c]
        if binary:
            _plane(
                ax,
                (v["mip"] >= lv.cutoff_hu).astype(float),
                v["coronal_extent"],
                "lower",
                "",
                (0, 1),
            )
        else:
            _plane(ax, v["mip"], v["coronal_extent"], "lower", "", window)
        if r == 0:
            label = _settings_label(col_settings[c])
            resolved = prepared.report.denoise.params
            if "patch_voxels" in resolved:
                label += f"\n({resolved['patch_voxels']} / {resolved['search_voxels']} voxels)"
            ax.set_title(label, fontsize=8)
        if c == 0 and row_settings[r]:
            ax.set_ylabel(_settings_label(row_settings[r]), fontsize=8)
    kind = "at or above the cutoff (what the flood fill sees)" if binary else "greyscale"
    fig.suptitle(f"{title}: {slab_mm:.0f} mm coronal slab MIP, {kind}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    return save(fig, save_to)
