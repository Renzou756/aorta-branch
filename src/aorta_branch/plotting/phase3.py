"""Phase 3 figures: cut ends and the held-out matching curve."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from aorta_branch.plotting._common import MASK_COLOUR, _short, save
from aorta_branch.plotting.phase2 import _plane, patient_window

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
