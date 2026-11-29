"""Phase 2 in a few calls: prepare every case, tabulate the reports, pick display cases.

The notebook ``notebooks/02_preprocessing.ipynb`` uses these so it stays thin.
Preparing a case goes through :func:`aorta_branch.preprocess.prepare_case`, so
results come from (and go to) the disposable cache in ``data/processed/``.
Nothing here chooses a setting: the config does that, and the denoiser is the
user's choice from the comparison figures.
"""

from __future__ import annotations

import itertools
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from aorta_branch import io, phase1, preprocess
from aorta_branch.config import DEFAULT_CONFIG_PATH, DENOISE_METHODS, PreprocessConfig
from aorta_branch.preprocess import PreparedCase

DEFAULT_OUTPUT_DIR = io.DEFAULT_DATA_DIR.parent / "outputs" / "phase2"

#: Settings swept per denoiser for the notebook (display only).
DEFAULT_SWEEP_PATH = DEFAULT_CONFIG_PATH.parent / "denoise_sweep.yaml"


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


# --------------------------------------------------------------------------- settings sweep


@dataclass(frozen=True)
class Sweep:
    """A grid of settings for one denoiser: rows x columns.

    ``rows`` holds at most one setting and its values. ``cols`` holds one or more
    settings; every combination of their values is a column.
    """

    method: str
    rows: dict[str, list[float]]
    cols: dict[str, list[float]]

    def row_settings(self) -> list[dict[str, float]]:
        return _combinations(self.rows)

    def col_settings(self) -> list[dict[str, float]]:
        return _combinations(self.cols)


def _combinations(settings: Mapping[str, list[float]]) -> list[dict[str, float]]:
    """Every combination of the listed values, in order (one empty combination if none)."""
    names = list(settings)
    return [
        dict(zip(names, values, strict=True)) for values in itertools.product(*settings.values())
    ]


def load_sweep(path: Path | str = DEFAULT_SWEEP_PATH) -> dict[str, Sweep]:
    """Read the sweep grid file (``configs/denoise_sweep.yaml``).

    Raises:
        ValueError: an unknown method, a method without ``rows`` and ``cols``, or
            more than one setting under ``rows``.
    """
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    sweeps = {}
    for method, grid in data.items():
        if method not in DENOISE_METHODS or method == "none":
            raise ValueError(f"{path}: cannot sweep {method!r}")
        if set(grid) != {"rows", "cols"}:
            raise ValueError(f"{path}: {method} needs exactly 'rows' and 'cols'")
        rows = {k: [float(v) for v in vs] for k, vs in (grid["rows"] or {}).items()}
        cols = {k: [float(v) for v in vs] for k, vs in (grid["cols"] or {}).items()}
        if len(rows) > 1:
            raise ValueError(f"{path}: {method} 'rows' may hold one setting at most")
        sweeps[method] = Sweep(method, rows, cols)
    return sweeps


def sweep_config(
    cfg: PreprocessConfig, method: str, settings: Mapping[str, float]
) -> PreprocessConfig:
    """``cfg`` using ``method`` with some of its settings replaced."""
    params = {m: dict(p) for m, p in cfg.denoise.params.items()}
    params[method] = params.get(method, {}) | dict(settings)
    return replace(cfg, denoise=replace(cfg.denoise, method=method, params=params))


def run_sweep(
    case: io.Case,
    cfg: PreprocessConfig,
    sweep: Sweep,
    cache_dir: Path | str = preprocess.DEFAULT_CACHE_DIR,
    verbose: bool = False,
) -> dict[tuple[int, int], PreparedCase]:
    """Prepare ``case`` at every point of the grid, keyed by ``(row, column)`` index.

    Every point is an ordinary config, so results are cached like any other run.
    """
    out = {}
    for r, row in enumerate(sweep.row_settings()):
        for c, col in enumerate(sweep.col_settings()):
            point = sweep_config(cfg, sweep.method, row | col)
            if verbose:
                print(f"{sweep.method} {row | col} ...", flush=True)
            out[(r, c)] = preprocess.prepare_case(
                case.image_path, case.mask_path, point, case.name, cache_dir=cache_dir
            )
    return out
