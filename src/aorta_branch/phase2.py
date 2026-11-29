"""Phase 2 in a few calls: prepare every case, tabulate the reports, pick display cases.

The notebook ``notebooks/02_preprocessing.ipynb`` uses these so it stays thin.
Preparing a case goes through :func:`aorta_branch.preprocess.prepare_case`, so
results come from (and go to) the disposable cache in ``data/processed/``.
Nothing here chooses a setting: the config does that, and the denoiser is the
user's choice from the comparison figures.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from aorta_branch import io, phase1, preprocess
from aorta_branch.config import PreprocessConfig
from aorta_branch.preprocess import PreparedCase

DEFAULT_OUTPUT_DIR = io.DEFAULT_DATA_DIR.parent / "outputs" / "phase2"


def with_method(cfg: PreprocessConfig, method: str) -> PreprocessConfig:
    """The same config with a different denoising method (its own params are kept)."""
    return replace(cfg, denoise=replace(cfg.denoise, method=method))


def prepare_all(
    cases: Iterable[io.Case],
    cfg: PreprocessConfig,
    cache_dir: Path | str = preprocess.DEFAULT_CACHE_DIR,
    verbose: bool = False,
) -> dict[str, PreparedCase]:
    """Prepare each case with ``cfg`` (from the cache when possible), keyed by case name."""
    out = {}
    for case in cases:
        if verbose:
            print(f"preparing {case.name} ({cfg.denoise.method}) ...", flush=True)
        out[case.name] = preprocess.prepare_case(
            case.image_path, case.mask_path, cfg, case.name, cache_dir=cache_dir
        )
    return out


def summary_table(prepared: Mapping[str, PreparedCase]) -> pd.DataFrame:
    """One row per case: levels, cutoff, mask clean-up, junk values and warnings."""
    rows = []
    for name, case in prepared.items():
        r = case.report
        rows.append(
            {
                "case": name,
                "group": phase1.resolution_group(r.original_grid.spacing[2]),
                "blood_hu": r.levels.blood_hu,
                "tissue_hu": r.levels.tissue_hu,
                "noise_sd_hu": r.levels.noise_sd_hu,
                "cnr": r.levels.cnr,
                "cutoff_hu": r.levels.cutoff_hu,
                "mask_pieces": r.mask.pieces_before,
                "mask_removed_pct": 100 * r.mask.removed_fraction,
                "mask_removed_after_resample_pct": 100 * r.mask.removed_fraction_after_resample,
                "fill_in_crop_pct": 100 * r.intensity.fill_fraction_in_crop,
                "clipped_high_voxels": r.intensity.clipped_high_voxels,
                "direction_correction_mm": r.direction_correction_mm,
                "output_size": "x".join(str(n) for n in r.output_grid.size),
                "warnings": " ".join(r.warnings),
            }
        )
    return pd.DataFrame(rows)


def lowest_median_highest(values: pd.Series) -> list[Hashable]:
    """Index labels of the lowest, median and highest values (median: the middle rank).

    With an even count the lower of the two middle values is used, so the result
    is always an existing row.
    """
    ordered = values.sort_values(kind="stable")
    return [ordered.index[0], ordered.index[(len(ordered) - 1) // 2], ordered.index[-1]]


def mask_centre_mm(mask: sitk.Image) -> tuple[float, float, float]:
    """Physical point (mm) at the centre of the aorta on the mask's median axial slice.

    If that slice cuts the aorta twice (the arch), the larger cross-section is used.
    Used to centre close-up figures on the aorta.
    """
    array = sitk.GetArrayFromImage(mask) > 0
    k = int(np.median(np.nonzero(array)[0]))
    section = sitk.GetImageFromArray(array[k].astype(np.uint8))
    labels = sitk.GetArrayFromImage(sitk.ConnectedComponent(section, True))
    sizes = np.bincount(labels.ravel())[1:]
    ys, xs = np.nonzero(labels == (int(np.argmax(sizes)) + 1))
    index = (float(xs.mean()), float(ys.mean()), float(k))
    x, y, z = mask.TransformContinuousIndexToPhysicalPoint(index)
    return float(x), float(y), float(z)
