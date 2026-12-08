"""The run-measurement helpers (Phase 4 PR 4), on synthetic files only."""

from __future__ import annotations

import time

import nibabel as nib
import numpy as np
import pytest

from aorta_branch import resources

psutil = pytest.importorskip("psutil")


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_read_header_gives_grid_without_reading_voxels(tmp_path, suffix):
    affine = np.diag([0.7, 0.7, 1.5, 1.0])
    path = tmp_path / f"scan{suffix}"
    nib.save(nib.Nifti1Image(np.zeros((20, 30, 10), np.int16), affine), path)
    grid = resources.read_header(path)
    assert grid.size == (20, 30, 10)
    assert grid.spacing_mm == pytest.approx((0.7, 0.7, 1.5))
    assert grid.voxels == 6000
    # 20 x 0.7 = 14 mm -> 19 cubes of 0.75 mm; 30 x 0.7 = 21 -> 28; 10 x 1.5 = 15 -> 20
    assert grid.voxels_at(0.75) == 19 * 28 * 20


def test_read_header_refuses_2d(tmp_path):
    path = tmp_path / "flat.nii"
    nib.save(nib.Nifti1Image(np.zeros((5, 5), np.int16), np.eye(4)), path)
    with pytest.raises(ValueError):
        resources.read_header(path)


def test_sampler_sees_a_large_allocation_in_its_step():
    with resources.MemorySampler(interval=0.005) as sampler:
        time.sleep(0.05)
        sampler.mark("quiet")
        block = np.ones(200 * 1024**2 // 8)  # 200 MB, touched
        time.sleep(0.05)
        sampler.mark("busy")
        del block
    peaks = sampler.step_peaks()
    assert peaks["busy"] - peaks["quiet"] > 150


def test_thread_env_caps_every_pool():
    env = resources.thread_env(2)
    assert all(env[name] == "2" for name in resources.THREAD_VARIABLES)


def test_spearman_ranks():
    import pandas as pd

    runs = pd.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 1000], "t": [4, 3, 2, 1]})
    rho = resources.spearman(runs, ["t"], ["a", "b"])
    assert rho.loc["a", "t"] == pytest.approx(-1.0)
    assert rho.loc["b", "t"] == pytest.approx(-1.0)
