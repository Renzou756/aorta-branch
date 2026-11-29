"""Tests for the Phase 2 notebook helpers (``aorta_branch.phase2``) and its figures.

Synthetic volumes only. The figure test just checks that the checkpoint figure
renders and is saved; what it shows is judged by eye in the notebook.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import SimpleITK as sitk  # noqa: E402

import phantoms  # noqa: E402
from aorta_branch import config, phase2, plotting, preprocess  # noqa: E402
from test_preprocess import aorta_scene  # noqa: E402


def test_lowest_median_highest_picks_existing_rows():
    values = pd.Series([5.0, 1.0, 9.0, 3.0, 7.0], index=list("abcde"))
    assert phase2.lowest_median_highest(values) == ["b", "a", "c"]  # 1, 5, 9
    even = pd.Series([4.0, 1.0, 3.0, 2.0], index=list("wxyz"))
    assert phase2.lowest_median_highest(even) == ["x", "z", "w"]  # lower middle: 2


def test_with_method_changes_only_the_method():
    cfg = config.load_config()
    other = phase2.with_method(cfg, "bilateral")
    assert other.denoise.method == "bilateral"
    assert other.denoise.params == cfg.denoise.params
    assert other.crop == cfg.crop and other.hash != cfg.hash


def test_mask_centre_uses_the_larger_cross_section_when_a_slice_cuts_twice():
    grid = phantoms.make_grid((60, 40, 20), (1.0, 1.0, 2.0), (0.0, 0.0, 0.0), fill_hu=0.0)
    big = phantoms.cylinder_mask(grid, (15, 20, 0), (15, 20, 38), 8.0)
    small = phantoms.cylinder_mask(grid, (45, 20, 0), (45, 20, 38), 4.0)
    both = sitk.GetImageFromArray(sitk.GetArrayFromImage(big) | sitk.GetArrayFromImage(small))
    both.CopyInformation(grid)

    x, y, _ = phase2.mask_centre_mm(both)

    assert (x, y) == pytest.approx((15.0, 20.0), abs=0.5)  # not half-way between the two


def test_summary_table_has_one_row_per_case():
    image, mask, _, _ = aorta_scene(noise_sd=20.0)
    prepared = {"a": preprocess.prepare(image, mask, config.load_config(), "a")}
    table = phase2.summary_table(prepared)
    assert list(table["case"]) == ["a"]
    assert table.loc[0, "cutoff_hu"] == pytest.approx(prepared["a"].report.levels.cutoff_hu)
    assert table.loc[0, "group"].startswith("coarse")  # 2 mm slices in this phantom


def test_denoise_comparison_figure_renders_and_saves(tmp_path):
    image, mask, _, _ = aorta_scene(noise_sd=20.0)
    cfg = config.load_config()
    by_method = {
        m: preprocess.prepare(image, mask, phase2.with_method(cfg, m), "a")
        for m in ("none", "gaussian")
    }
    out = tmp_path / "comparison.png"

    fig = plotting.plot_denoise_comparison("synthetic", by_method, save_to=out)

    assert out.is_file() and out.stat().st_size > 0
    assert len(fig.axes) == 4 * 2
    plt.close(fig)


def test_patient_window_is_centred_on_the_cutoff():
    lo, hi = plotting.patient_window(blood_hu=400.0, tissue_hu=40.0)
    assert (lo + hi) / 2 == pytest.approx(40.0 + 0.5 * (400.0 - 40.0))
    assert np.isclose(hi - lo, 2 * (400.0 - 40.0))
