"""Shared colours and helpers for every phase's figures."""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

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
