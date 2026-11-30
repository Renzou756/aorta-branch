"""Phase 3 in a few calls: build every case's input and draw the review figures.

Cases come from the Phase 2 cache (or are prepared once). Regenerate the figures with
``uv run python -m aorta_branch.phase3``.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt

from aorta_branch import io, phase2, plotting
from aorta_branch.config import DetectConfig, load_config, load_detect_config
from aorta_branch.detect import DetectInput, build_input

DEFAULT_OUTPUT_DIR = io.DEFAULT_DATA_DIR.parent / "outputs" / "phase3"

#: Scans whose blood stands out less than this many noise units are shown separately
#: (Phase 1's contrast-to-noise rule, the only "problem" in its flag table).
LOW_CONTRAST_CNR = 3.0


def build_inputs(cases: Iterable[io.Case], cfg: DetectConfig) -> dict[str, DetectInput]:
    """Detection input of every case, keyed by case name."""
    prepared = phase2.prepare_all(cases, load_config())
    return {name: build_input(case, cfg) for name, case in prepared.items()}


def split_by_contrast(
    inputs: dict[str, DetectInput],
) -> tuple[dict[str, DetectInput], dict[str, DetectInput]]:
    """(normal, low-contrast stress-test) cases."""
    low = {n: c for n, c in inputs.items() if c.levels.cnr < LOW_CONTRAST_CNR}
    return {n: c for n, c in inputs.items() if n not in low}, low


def make_ends_figures(
    inputs: dict[str, DetectInput], output_dir: Path | str = DEFAULT_OUTPUT_DIR
) -> list[Path]:
    """Figure 1: cut ends of the normal cases, and of the stress-test cases apart."""
    normal, stress = split_by_contrast(inputs)
    folder = Path(output_dir) / "figures"
    paths = []
    for group, name, title in (
        (normal, "fig1_ends.png", "Cut ends of the aorta mask"),
        (stress, "fig1_ends_stress_test.png", "Cut ends: low-contrast stress test"),
    ):
        if group:
            paths.append(folder / name)
            plt.close(plotting.plot_ends(group, save_to=paths[-1], title=title))
    return paths


def main() -> None:
    inputs = build_inputs(io.find_training_cases(), load_detect_config())
    for path in make_ends_figures(inputs):
        print(path)


if __name__ == "__main__":
    main()
