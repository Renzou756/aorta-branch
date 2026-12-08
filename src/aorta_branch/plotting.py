"""Figures for the Phase 1 analysis and the Phase 2 preprocessing notebook.

Each ``plot_*`` function takes the tables produced by :mod:`aorta_branch.phase1`,
returns a matplotlib figure, and (if ``save_to`` is given) also writes it as a
PNG so the report can reuse it. The two resolution groups always get the same
two colours.

Image views are reoriented to LPS for display only, so every case is shown the
same way: axial slices with the patient's right on the viewer's left and
anterior at the top (radiological convention), coronal and sagittal views with
superior at the top.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from aorta_branch import io

GROUP_COLOURS = {
    "fine (0.8 mm slices)": "#2a6f97",
    "coarse (1.5 mm iso)": "#e07a1f",
}
CT_WINDOW_HU = (-150, 450)  # soft-tissue/contrast window for CT angiography
MASK_COLOUR = "#00e676"


def _colour(group: Hashable) -> str:
    """Colour of a resolution group (pandas hands group keys over as ``Hashable``)."""
    return GROUP_COLOURS.get(str(group), "grey")


def _group_legend(ax: Axes, **kwargs) -> None:
    handles = [Line2D([], [], color=c, lw=6, label=g) for g, c in GROUP_COLOURS.items()]
    ax.legend(handles=handles, frameon=False, **kwargs)


def _short(case: str) -> str:
    """Short axis label: the case name without the ``subject`` prefix and its first zero."""
    return case.removeprefix("subject").removeprefix("0")


def save(fig: Figure, save_to: Path | str | None) -> Figure:
    if save_to is not None:
        save_to = Path(save_to)
        save_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- Area 1


def plot_spacing(cases: pd.DataFrame, save_to: Path | str | None = None) -> Figure:
    """Figure 1: voxel spacing per case, and how many voxels span a 2 mm branch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), width_ratios=[1, 1.6])

    for group, g in cases.groupby("group"):
        ax1.scatter(g.spacing_x, g.spacing_z, s=60, color=_colour(group), alpha=0.7)
        ax1.annotate(
            f"{len(g)} cases",
            (g.spacing_x.max(), g.spacing_z.mean()),
            fontsize=8,
            xytext=(8, -12),
            textcoords="offset points",
            color=_colour(group),
        )
    lim = (0.5, 1.65)
    ax1.plot(lim, lim, ls=":", color="grey", lw=1)
    ax1.text(1.25, 1.31, "cubic voxels", color="grey", fontsize=8, rotation=38)
    ax1.set(
        xlim=lim,
        ylim=lim,
        xlabel="In-plane spacing (mm)",
        ylabel="Slice spacing (mm)",
        title="Voxel spacing",
    )
    _group_legend(ax1, loc="upper left", fontsize=8)

    d = cases.sort_values("voxels_across_2mm_inplane")
    ax2.bar(range(len(d)), d.voxels_across_2mm_inplane, color=[_colour(g) for g in d.group])
    ax2.axhline(1, color="crimson", lw=1, ls="--")
    ax2.text(len(d) - 0.5, 1.05, "1 voxel", color="crimson", ha="right", fontsize=8)
    ax2.set_xticks(range(len(d)), [_short(c) for c in d.case], fontsize=8)
    ax2.set(
        xlabel="Subject",
        ylabel="Voxels across 2 mm (in-plane)",
        title="How many voxels span the smallest scored branch (2 mm)",
    )
    fig.tight_layout()
    return save(fig, save_to)


def plot_coverage(cases: pd.DataFrame, save_to: Path | str | None = None) -> Figure:
    """Figure 2: head-to-foot length of aorta in each mask, with end markers."""
    d = cases.sort_values("aorta_z_extent_mm")
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(d))
    ax.barh(y, d.aorta_z_extent_mm, color=[_colour(g) for g in d.group], height=0.65)
    for yi, (_, r) in zip(y, d.iterrows(), strict=True):
        tags = []
        if r.superior_end_at_image_edge:
            tags.append("top cut by scan")
        if r.inferior_end_at_image_edge:
            tags.append("bottom cut by scan")
        if r.split_slices_upper_half >= 3:
            tags.append("two pieces near top (aortic arch)")
        if r.split_slices_lower_half >= 3:
            tags.append("two pieces near bottom (iliac split)")
        ax.text(r.aorta_z_extent_mm + 3, float(yi), ", ".join(tags), va="center", fontsize=8)
    ax.set_yticks(y, [_short(c) for c in d.case])
    ax.set(
        xlabel="Aorta covered by the mask, head-to-foot (mm)",
        ylabel="Subject",
        title="How much aorta each scan contains",
    )
    ax.set_xlim(0, d.aorta_z_extent_mm.max() * 1.45)
    _group_legend(ax, loc="lower right", fontsize=8)
    fig.tight_layout()
    return save(fig, save_to)


# --------------------------------------------------------------------------- Area 2


def plot_lumen_hu(cases: pd.DataFrame, save_to: Path | str | None = None) -> Figure:
    """Figure 3: blood brightness per case (box = 25-75 %, whiskers = 5-95 %)."""
    d = cases.sort_values("lumen_median_hu")
    stats = [
        {
            "med": r.lumen_median_hu,
            "q1": r.lumen_p25_hu,
            "q3": r.lumen_p75_hu,
            "whislo": r.lumen_p5_hu,
            "whishi": r.lumen_p95_hu,
            "label": _short(r.case),
        }
        for _, r in d.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    boxes = ax.bxp(stats, showfliers=False, patch_artist=True, widths=0.6)
    for patch, g in zip(boxes["boxes"], d.group, strict=True):
        patch.set_facecolor(_colour(g))
        patch.set_alpha(0.8)
    for med in boxes["medians"]:
        med.set_color("black")
    ax.set(
        xlabel="Subject (sorted by median)",
        ylabel="HU inside the aorta",
        title="Contrast-filled blood: brightness per patient",
    )
    _group_legend(ax, loc="upper left", fontsize=8)
    fig.tight_layout()
    return save(fig, save_to)


def plot_noise(cases: pd.DataFrame, save_to: Path | str | None = None) -> Figure:
    """Noise and contrast-to-noise ratio per case."""
    d = cases.sort_values("cnr")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(d))
    colours = [_colour(g) for g in d.group]
    ax1.bar(x, d.noise_sd_hu, color=colours)
    ax1.set(ylabel="Noise SD (HU)", title="Noise in soft tissue near the aorta")
    ax2.bar(x, d.cnr, color=colours)
    ax2.set(ylabel="(blood - tissue) / noise", title="Contrast-to-noise ratio")
    for ax in (ax1, ax2):
        ax.set_xticks(x, [_short(c) for c in d.case], fontsize=8)
        ax.set_xlabel("Subject (sorted by CNR)")
    _group_legend(ax1, loc="upper right", fontsize=8)
    fig.tight_layout()
    return save(fig, save_to)


def plot_peri_aortic_hu(
    hists: pd.DataFrame, cases: pd.DataFrame, save_to: Path | str | None = None
) -> Figure:
    """HU distribution of the 0-30 mm shell around the aorta, one line per case."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    groups = cases.set_index("case").group
    for case, h in hists.groupby("case"):
        centres = (h.hu_lo + h.hu_hi) / 2
        density = h["count"] / h["count"].sum() / (h.hu_hi - h.hu_lo)
        ax.plot(centres, density, color=_colour(groups[case]), lw=1, alpha=0.7)
    lo, hi = cases.lumen_p25_hu.median(), cases.lumen_p75_hu.median()
    ax.axvspan(lo, hi, color="crimson", alpha=0.12)
    ax.text(
        (lo + hi) / 2,
        ax.get_ylim()[1] * 0.5,
        "typical blood\n(median IQR)",
        ha="center",
        fontsize=8,
        color="crimson",
    )
    ax.set_yscale("log")
    ax.set(
        xlabel="HU",
        ylabel="Fraction of voxels per HU (log)",
        title="What surrounds the aorta (0-30 mm outside the mask)",
    )
    _group_legend(ax, loc="upper right", fontsize=8)
    fig.tight_layout()
    return save(fig, save_to)


# --------------------------------------------------------------------------- Area 3


def plot_diameter_profiles(
    profiles: pd.DataFrame, cases: pd.DataFrame, save_to: Path | str | None = None
) -> Figure:
    """Equivalent diameter of the mask along the aorta, from its superior end down."""
    groups = cases.set_index("case").group
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for case, p in profiles.groupby("case"):
        dist = p.cz_mm.max() - p.cz_mm
        ax.plot(dist, p.diameter_mm, color=_colour(groups[case]), lw=1, alpha=0.75)
    ax.set(
        xlabel="Distance below the top of the mask (mm)",
        ylabel="Equivalent diameter (mm)",
        title="Aorta diameter along each mask",
    )
    _group_legend(ax, loc="upper right", fontsize=8)
    fig.tight_layout()
    return save(fig, save_to)


def plot_edge_profiles(
    edges: pd.DataFrame, cases: pd.DataFrame, save_to: Path | str | None = None
) -> Figure:
    """Figure 4: HU against distance from the mask surface, raw and normalised."""
    c = cases.set_index("case")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for case, e in edges.dropna(subset=["median_hu"]).groupby("case"):
        r = c.loc[case]
        col = _colour(r.group)
        ax1.plot(e.distance_mm, e.median_hu, "-o", ms=2, color=col, lw=1, alpha=0.75)
        norm = (e.median_hu - r.tissue_median_hu) / (r.lumen_median_hu - r.tissue_median_hu)
        ax2.plot(e.distance_mm, norm, "-o", ms=2, color=col, lw=1, alpha=0.75)
    for ax in (ax1, ax2):
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("Distance from mask surface (mm)   inside <  0  > outside")
    ax1.set(ylabel="Median HU", title="HU across the mask boundary")
    ax2.axhline(1, color="grey", ls=":", lw=1)
    ax2.axhline(0, color="grey", ls=":", lw=1)
    ax2.text(4.9, 1.03, "blood", ha="right", fontsize=8, color="grey")
    ax2.text(4.9, 0.03, "soft tissue", ha="right", fontsize=8, color="grey")
    ax2.set(
        ylim=(-1.0, 1.3),
        ylabel="(HU - tissue) / (blood - tissue)",
        title="Same, normalised per patient",
    )
    low = c[c.cnr < 3].index
    if len(low):
        ax2.text(
            0.02,
            0.03,
            "Low-contrast cases (CNR < 3: "
            + ", ".join(_short(str(x)) for x in low)
            + ")\ndivide by a tiny blood-tissue gap and can run off the bottom.",
            transform=ax2.transAxes,
            fontsize=7,
            color="grey",
        )
    _group_legend(ax1, loc="upper right", fontsize=8)
    fig.tight_layout()
    return save(fig, save_to)


# --------------------------------------------------------------------------- gallery


def _display_arrays(
    image: sitk.Image, mask: sitk.Image
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image and mask as ``[z, y, x]`` arrays reoriented to LPS, plus spacing (z, y, x)."""
    img = sitk.DICOMOrient(image, "LPS")
    msk = sitk.DICOMOrient(mask, "LPS")
    return (
        sitk.GetArrayFromImage(img),
        sitk.GetArrayFromImage(msk) > 0,
        np.asarray(img.GetSpacing())[::-1],
    )


def _show(ax, plane, outline, extent, origin, title):
    ax.imshow(
        plane,
        cmap="gray",
        vmin=CT_WINDOW_HU[0],
        vmax=CT_WINDOW_HU[1],
        extent=extent,
        origin=origin,
        interpolation="nearest",
    )
    if outline.any():
        ax.contour(
            outline, levels=[0.5], colors=MASK_COLOUR, linewidths=0.8, extent=extent, origin=origin
        )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_case_views(
    image: sitk.Image, mask: sitk.Image, title: str, save_to: Path | str | None = None
) -> Figure:
    """Figure 5 (per case): axial, coronal and sagittal slices through the aorta, mask outlined."""
    arr, msk, (sz, sy, sx) = _display_arrays(image, mask)
    zs, ys, xs = np.nonzero(msk)
    k = int(np.median(zs))
    j = int(np.round(ys.mean()))
    i = int(np.round(np.median(xs[zs == k])))
    nz, ny, nx = arr.shape

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), width_ratios=[nx * sx, nx * sx, ny * sy])
    _show(axes[0], arr[k], msk[k], (0, nx * sx, ny * sy, 0), "upper", "axial (mid-aorta)")
    _show(axes[1], arr[:, j], msk[:, j], (0, nx * sx, 0, nz * sz), "lower", "coronal")
    _show(axes[2], arr[:, :, i], msk[:, :, i], (0, ny * sy, 0, nz * sz), "lower", "sagittal")
    fig.suptitle(title)
    fig.tight_layout()
    return save(fig, save_to)


def coronal_slab_mip(image: sitk.Image, mask: sitk.Image, slab_mm: float = 20.0):
    """Maximum-intensity projection of a coronal slab centred on the aorta.

    A slab MIP shows bright structures (aorta, branches, bone) that a single
    slice would cut through. Returns ``(mip, mask_outline, extent)``.
    """
    arr, msk, (sz, sy, sx) = _display_arrays(image, mask)
    j = int(np.round(np.nonzero(msk)[1].mean()))
    half = max(1, int(round(slab_mm / 2 / sy)))
    lo, hi = max(0, j - half), min(arr.shape[1], j + half + 1)
    mip = arr[:, lo:hi].max(axis=1)
    outline = msk[:, lo:hi].any(axis=1)
    nz, _, nx = arr.shape
    return mip, outline, (0, nx * sx, 0, nz * sz)


def plot_contact_sheet(
    items: list[tuple[str, np.ndarray, np.ndarray, tuple]],
    ncols: int = 5,
    save_to: Path | str | None = None,
    title: str = "Every training case: 20 mm coronal slab MIP, aorta mask outlined",
) -> Figure:
    """Figure 5 (overview): coronal slab MIPs of every case in one grid."""
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, mip, outline, extent) in zip(axes.ravel(), items, strict=False):
        _show(ax, mip, outline, extent, "lower", name)
        ax.axis("on")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return save(fig, save_to)


def make_gallery(cases: Iterable[io.Case], out_dir: Path | str, show: bool = False) -> Figure:
    """Write one three-view PNG per case into ``out_dir/gallery`` and return the contact sheet."""
    out_dir = Path(out_dir)
    items = []
    for case in cases:
        image, mask = io.load_case(case)
        fig = plot_case_views(image, mask, case.name, out_dir / "gallery" / f"{case.name}.png")
        if not show:
            plt.close(fig)
        items.append((_short(case.name), *coronal_slab_mip(image, mask)))
    return plot_contact_sheet(items, save_to=out_dir / "fig5_contact_sheet.png")


def plot_prepared_contact_sheet(
    prepared: Mapping[str, Any],
    save_to: Path | str | None = None,
    title: str = "Every training case after preprocessing: 20 mm coronal slab MIP, "
    "cleaned aorta mask outlined",
) -> Figure:
    """Phase 1's contact sheet layout, drawn from preprocessed cases.

    ``prepared`` maps case names to :class:`aorta_branch.preprocess.PreparedCase`
    (anything with ``image`` and ``aorta_mask``). The window is the same fixed CT
    window as Phase 1's figure 5, so the two sheets can be compared directly.
    """
    items = [
        (_short(name), *coronal_slab_mip(case.image, case.aorta_mask))
        for name, case in prepared.items()
    ]
    return plot_contact_sheet(items, save_to=save_to, title=title)


# --------------------------------------------------------------------------- summary (figure 6)

LEVEL_COLOURS = {
    "ok": "#f4f6f8",
    "info": "#d6e4f0",
    "caution": "#ffd98a",
    "problem": "#f28b82",
}


def plot_flag_table(flags: pd.DataFrame, save_to: Path | str | None = None) -> Figure:
    """Figure 6: one row per case, one column per check, cells coloured by flag level.

    ``flags`` is the long table from :func:`aorta_branch.phase1.flag_cases`.
    """
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from aorta_branch.phase1 import LEVELS

    checks = list(dict.fromkeys(flags["check"]))
    cases = list(dict.fromkeys(flags["case"]))
    level = flags.pivot(index="case", columns="check", values="level").loc[cases, checks]
    text = flags.pivot(index="case", columns="check", values="display").loc[cases, checks]
    groups = flags.drop_duplicates("case").set_index("case")["group"].to_dict()

    codes = level.apply(lambda col: col.map(LEVELS.index)).to_numpy()
    cmap = ListedColormap([LEVEL_COLOURS[lv] for lv in LEVELS])

    fig, ax = plt.subplots(figsize=(1.45 * len(checks) + 2.5, 0.36 * len(cases) + 1.8))
    ax.imshow(codes, cmap=cmap, vmin=0, vmax=len(LEVELS) - 1, aspect="auto")
    for i in range(len(cases)):
        for j in range(len(checks)):
            bold = level.iat[i, j] in ("caution", "problem")
            ax.text(
                j, i, text.iat[i, j], ha="center", va="center", fontsize=8,
                fontweight="bold" if bold else "normal",
            )  # fmt: skip
    ax.set_xticks(range(len(checks)), [c.replace(" (", "\n(") for c in checks], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(cases)), cases, fontsize=8)
    for tick, case in zip(ax.get_yticklabels(), cases, strict=True):
        tick.set_color(_colour(groups[case]))
    ax.set_xticks(np.arange(-0.5, len(checks)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cases)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    legend = [Patch(color=LEVEL_COLOURS[lv], label=lv) for lv in LEVELS]
    ax.legend(
        handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(LEVELS),
        frameon=False, fontsize=8,
    )  # fmt: skip
    ax.set_title("Which cases need care (case names coloured by resolution group)", pad=12)
    fig.tight_layout()
    return save(fig, save_to)


# =========================================================================== Phase 2
#
# Figures for notebooks/02_preprocessing.ipynb. They take SimpleITK images and
# PreparedCase objects. Like the Phase 1 views, images are reoriented to LPS for
# display only (the Phase 2 output grid is already LPS-aligned).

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


# --------------------------------------------------------------------------- Phase 3

FACE_COLOUR = "#ffd600"
BLOCKED_COLOUR = "#ff5252"


def plot_ends(
    inputs: Mapping[str, Any],
    save_to: Path | str | None = None,
    title: str = "Cut ends of the aorta mask",
    half_mm: float = 30.0,
    cases_per_row: int = 2,
) -> Figure:
    """Close-ups of both cut ends of each case, on coronal and sagittal slices.

    ``inputs`` maps case names to :class:`aorta_branch.detect.DetectInput`. Each
    slice goes through the middle of that end face. Space beyond the image is
    drawn black. Red is the blocked zone, which lies outside the mask.
    """
    n_rows = int(np.ceil(len(inputs) / cases_per_row))
    fig, axes = plt.subplots(
        n_rows,
        4 * cases_per_row,
        figsize=(2.1 * 4 * cases_per_row, 2.35 * n_rows + 0.6),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.ravel():
        ax.axis("off")
    for number, (name, case) in enumerate(inputs.items()):
        row, block = divmod(number, cases_per_row)
        window = patient_window(case.levels.blood_hu, case.levels.tissue_hu)
        half = int(round(half_mm / case.spacing_mm))
        for e, end in enumerate(case.ends.ends):
            index = case.reference.TransformPhysicalPointToContinuousIndex(end.centre_mm.tolist())
            x, y, z = (int(round(v)) for v in index)
            for v, view in enumerate(("coronal", "sagittal")):
                ax = axes[row, 4 * block + 2 * e + v]
                ax.axis("on")

                def cut(array: np.ndarray, fill: float = 0.0, view=view, at=(z, y, x), half=half):
                    k, j, i = at
                    plane = array[:, j, :] if view == "coronal" else array[:, :, i]
                    padded = np.pad(plane.astype(float), half, constant_values=fill)
                    c = i if view == "coronal" else j
                    return padded[k : k + 2 * half + 1, c : c + 2 * half + 1]

                _plane(
                    ax,
                    cut(case.image_hu, fill=-1000.0),
                    (-half_mm, half_mm, -half_mm, half_mm),
                    "lower",
                    f"{_short(name)} end {e + 1}, {view}",
                    window=window,
                    outlines=[
                        (cut(case.ends.blocked) > 0, BLOCKED_COLOUR),
                        (cut(case.aorta) > 0, MASK_COLOUR),
                        (cut(case.ends.face) > 0, FACE_COLOUR),
                    ],
                )
    fig.suptitle(
        f"{title}\ngreen = aorta mask, yellow = end face found, red = blocked zone beyond it",
        fontsize=12,
    )
    return save(fig, save_to)


def _projection_views(data: Any, candidates: Any) -> np.ndarray:
    """Coronal and sagittal views side by side as an RGB picture, superior at the top.

    Grey: brightest value along the line of sight, with anything much brighter than
    this patient's blood (mostly bone) hidden. Colours: one per candidate.
    Patient left is on the viewer's right in the coronal view, and anterior is on the
    left in the sagittal view.
    """
    lv = data.levels
    low, high = patient_window(lv.blood_hu, lv.tissue_hu)
    image = np.where(data.image_hu > 1.3 * lv.blood_hu, lv.tissue_hu, data.image_hu)
    labels = np.zeros(data.aorta.shape, dtype=np.uint8)
    for n, candidate in enumerate(candidates):
        labels[tuple(candidate.voxels.T)] = n % 254 + 1
    colours = np.vstack([np.zeros(3), plt.get_cmap("tab20")(np.arange(254) % 20)[:, :3]])
    views = []
    for axis in (1, 2):  # along y (coronal), along x (sagittal)
        grey = np.clip((image.max(axis=axis) - low) / (high - low), 0, 1) * 0.75
        rgb = np.repeat(grey[..., None], 3, axis=-1)
        aorta = data.aorta.any(axis=axis)
        rgb[aorta] = 0.6 * rgb[aorta] + 0.4 * np.array([0.0, 0.9, 0.46])
        flat = labels.max(axis=axis)
        rgb[flat > 0] = colours[flat[flat > 0]]
        views.append(rgb)
    gap = np.ones((views[0].shape[0], 4, 3))
    return np.hstack([views[0], gap, views[1]])[::-1]


def plot_candidate_grid(
    inputs: Mapping[str, Any],
    columns: Mapping[str, Mapping[str, Any]],
    save_to: Path | str | None = None,
    title: str = "",
) -> Figure:
    """Cases down, methods or settings across; each candidate in its own colour.

    ``columns`` maps a column title to ``{case name: candidates}``.
    """
    shapes = [data.aorta.shape for data in inputs.values()]
    heights = [nz / (ny + nx) for nz, ny, nx in shapes]
    width = 3.6
    fig, axes = plt.subplots(
        len(inputs),
        len(columns),
        figsize=(width * len(columns), width * sum(heights) + 0.35 * len(inputs) + 0.8),
        height_ratios=heights,
        squeeze=False,
        layout="constrained",
    )
    for row, (name, data) in zip(axes, inputs.items(), strict=True):
        for ax, (label, found) in zip(row, columns.items(), strict=True):
            ax.imshow(_projection_views(data, found[name]), interpolation="nearest")
            ax.set_title(f"{_short(name)}: {label} ({len(found[name])})", fontsize=8)
            ax.axis("off")
    fig.suptitle(
        f"{title}\ncoronal | sagittal; green = aorta, each candidate its own colour, "
        "(n) = number of candidates",
        fontsize=10,
    )
    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


def plot_bone(
    inputs: Mapping[str, Any], save_to: Path | str | None = None, title: str = ""
) -> Figure:
    """One axial, sagittal and coronal slice per case: aorta green, blocked bone red.

    Slices pass through the middle of the aorta; the coronal one through the middle of
    whatever was blocked, so that it shows bone.
    """
    across = 2  # cases per row
    rows = -(-len(inputs) // across)
    fig, axes = plt.subplots(
        rows, 3 * across, figsize=(15, 2.9 * rows + 0.8), squeeze=False, layout="constrained"
    )
    for ax in axes.ravel():
        ax.axis("off")
    for n, (name, data) in enumerate(inputs.items()):
        k, j, i = (int(v) for v in np.median(np.argwhere(data.aorta), axis=0))
        if data.bone.any():
            j = int(np.median(np.argwhere(data.bone)[:, 1]))
        cuts = (
            (slice(k, k + 1), slice(None), slice(None)),
            (slice(None, None, -1), slice(None), slice(i, i + 1)),
            (slice(None, None, -1), slice(j, j + 1), slice(None)),
        )
        for col, (cut, view) in enumerate(zip(cuts, ("axial", "sagittal", "coronal"), strict=True)):
            ax = axes[n // across, 3 * (n % across) + col]
            ax.imshow(np.squeeze(data.image_hu[cut]), cmap="gray", vmin=-150, vmax=700)
            for shape, colour in ((data.bone, (1, 0.1, 0.1, 0.5)), (data.aorta, (0, 1, 0, 0.35))):
                flat = np.squeeze(shape[cut])
                overlay = np.zeros((*flat.shape, 4))
                overlay[flat] = colour
                ax.imshow(overlay, interpolation="nearest")
            ax.set_title(f"{_short(name)}: {view}", fontsize=8)
    fig.suptitle(f"{title}\ngreen = aorta, red = blocked", fontsize=10)
    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=110, bbox_inches="tight")
    return fig


def plot_match_curve(
    curve: pd.DataFrame,
    chosen_mm: float,
    second_mm: float,
    save_to: Path | str | None = None,
) -> Figure:
    """Pooled counts against the match distance: reference branches found, ours matched.

    ``curve`` comes from :func:`aorta_branch.evaluate.count_curve`.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    left.plot(curve.match_mm, curve.matched, "o-", color="#1f77b4", label="matched")
    left.plot(curve.match_mm, curve.missed, "s-", color="#d62728", label="reference missed")
    left.plot(curve.match_mm, curve.not_in_reference, "^-", color="#7f7f7f",
              label="ours not in reference")  # fmt: skip
    left.set(xlabel="match distance between ostia (mm)", ylabel="branches (all cases)")
    left.legend(fontsize=8)
    right.plot(curve.match_mm, curve.recall, "o-", color="#1f77b4", label="recall")
    right.plot(curve.match_mm, curve.precision, "^-", color="#7f7f7f",
               label="precision (a lower bound: the reference is a draft)")  # fmt: skip
    right.plot(curve.match_mm, curve.f1, "s-", color="#2ca02c", label="F1")
    right.set(xlabel="match distance between ostia (mm)", ylabel="share", ylim=(0, 1.02))
    right.legend(fontsize=8)
    for ax in (left, right):
        ax.axvline(chosen_mm, color="#111", linewidth=1)
        ax.axvline(second_mm, color="#111", linewidth=1, linestyle=":")
        ax.grid(alpha=0.3)
    fig.suptitle(
        f"Held-out cases: counts against the match distance "
        f"(solid line: {chosen_mm:g} mm, fixed in advance; dotted: {second_mm:g} mm)",
        fontsize=10,
    )
    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- Phase 4: run size

#: Readable names of the run measurements (:func:`aorta_branch.resources.measure_upload`).
RUN_LABELS = {
    "upload_mb": "Upload size, CT + mask (MB)",
    "voxels_m": "Voxels in the scan (millions)",
    "voxels_resampled_m": "Voxels at 0.75 mm, from the header (millions)",
    "prepared_voxels_m": "Voxels after cropping and resampling (millions)",
    "aorta_ml": "Aorta mask volume (mL)",
    "noise_sd_hu": "Noise SD (HU)",
    "cnr": "Contrast-to-noise ratio",
    "candidates": "Candidates found",
    "peak_mb": "Peak memory (MB)",
    "seconds": "Run time (s)",
}


def plot_run_scatter(
    runs: pd.DataFrame,
    target: str,
    predictors: list[str],
    correlations: Mapping[str, float] | None = None,
    limit: float | None = None,
    save_to: Path | str | None = None,
) -> Figure:
    """One small scatter per predictor against ``target`` (memory or time), one dot per case,
    coloured by resolution group and labelled with the subject number. ``correlations``
    (Spearman's rho per predictor) go in each title; ``limit`` draws a dashed line."""
    cols = 4
    rows = -(-len(predictors) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.1 * rows), squeeze=False)
    for ax, name in zip(axes.flat, predictors, strict=False):
        for group, part in runs.groupby("group"):
            ax.scatter(part[name], part[target], s=22, color=_colour(group))
        for _, row in runs.iterrows():
            ax.annotate(
                _short(str(row["case"])),
                (row[name], row[target]),
                fontsize=7,
                xytext=(3, 2),
                textcoords="offset points",
            )
        if limit is not None:
            ax.axhline(limit, color="grey", ls="--", lw=1)
        rho = "" if correlations is None else f"\nSpearman ρ = {correlations[name]:+.2f}"
        ax.set_title(f"{RUN_LABELS.get(name, name)}{rho}", fontsize=9)
        ax.set_ylabel(RUN_LABELS.get(target, target), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(predictors) :]:
        ax.set_visible(False)
    _group_legend(axes.flat[0], fontsize=7, loc="upper left")
    fig.tight_layout()
    return save(fig, save_to)


def plot_memory_trace(
    trace: list[list[float]],
    marks: list[list[Any]],
    title: str,
    limit_mb: float | None = None,
    save_to: Path | str | None = None,
) -> Figure:
    """Memory over one run, with each step's end marked (from :class:`MemorySampler`)."""
    t = np.array([p[0] for p in trace])
    mb = np.array([p[1] for p in trace])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(t, mb, color="#2a6f97", lw=1.2)
    for name, at in marks:
        ax.axvline(at, color="grey", lw=0.6)
        ax.annotate(name, (at, ax.get_ylim()[1]), fontsize=7, rotation=90, va="top", ha="right")
    if limit_mb is not None:
        ax.axhline(limit_mb, color="#ef233c", ls="--", lw=1, label=f"{limit_mb:.0f} MB")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlabel("Seconds since the files arrived")
    ax.set_ylabel("Memory (MB)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return save(fig, save_to)
