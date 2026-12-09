"""Phase 4 figures: the app's run size (memory and run time per scan)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from aorta_branch.plotting._common import _colour, _group_legend, _short, save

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
