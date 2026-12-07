"""Tests for the synthetic example (``example.py``): it looks like a CT file, is repeatable, and
the pipeline finds the branches drawn into it."""

from __future__ import annotations

from functools import cache

import numpy as np
import SimpleITK as sitk

from aorta_branch import example, pipeline


@cache
def drawn():
    return example.build_example()


@cache
def result():
    return pipeline.run_images(drawn().image, drawn().mask, "example")


def test_it_is_stored_like_a_real_scan():
    image, mask = drawn().image, drawn().mask
    assert image.GetPixelID() == sitk.sitkInt16 and mask.GetPixelID() == sitk.sitkUInt8
    assert image.GetSize() == mask.GetSize()
    assert image.GetSpacing() == example.SPACING_MM == mask.GetSpacing()
    hu = sitk.GetArrayViewFromImage(image)
    assert hu.min() == example.FILL_HU  # outside the scanner's circle
    assert set(np.unique(sitk.GetArrayViewFromImage(mask)).tolist()) == {0, 1}


def test_the_same_seed_gives_the_same_scan():
    again = example.build_example()
    assert np.array_equal(
        sitk.GetArrayViewFromImage(again.image), sitk.GetArrayViewFromImage(drawn().image)
    )
    other = example.build_example(seed=1)
    assert not np.array_equal(
        sitk.GetArrayViewFromImage(other.image), sitk.GetArrayViewFromImage(drawn().image)
    )


def test_the_mask_is_the_aorta_and_cut_at_both_ends():
    mask = sitk.GetArrayViewFromImage(drawn().mask)
    assert mask[0].any() and mask[-1].any()  # reaches the bottom and top slices
    blood = sitk.GetArrayViewFromImage(drawn().image)[mask > 0]
    assert 250 < np.median(blood) < 500  # bright, as in an arterial-phase CT angiogram


def test_the_pipeline_finds_every_drawn_branch_and_nothing_else():
    found = result().branches
    assert len(found) == len(drawn().branches)
    for known in drawn().branches:
        nearest = min(np.linalg.norm(b.ostium_mm - known.ostium_mm) for b in found)
        assert nearest < 2.0
