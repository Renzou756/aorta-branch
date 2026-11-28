"""Figures for the Phase 1 analysis.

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

from collections.abc import Hashable, Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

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
) -> Figure:
    """Figure 5 (overview): coronal slab MIPs of every case in one grid."""
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, mip, outline, extent) in zip(axes.ravel(), items, strict=False):
        _show(ax, mip, outline, extent, "lower", name)
        ax.axis("on")
    fig.suptitle("Every training case: 20 mm coronal slab MIP, aorta mask outlined", y=1.0)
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
