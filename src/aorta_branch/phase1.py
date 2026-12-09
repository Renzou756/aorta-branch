"""Phase 1 in one call: run every Area 1-3 measurement on each case and cache the results.

The notebook calls :func:`analyze_all`. Each case is loaded once, cropped
around the aorta, and measured by the geometry, intensity and mask modules.
Results are written to ``outputs/phase1/`` so the notebook (and the report)
can reuse them without recomputing:

* ``cases.csv``: one row per case, every scalar metric.
* ``slice_profiles.csv``: per-slice aorta area/diameter/centre for every case.
* ``edge_profiles.csv``: median HU vs distance from the mask surface.
* ``shell_histograms.csv``: HU histogram of the 0-30 mm shell around the aorta.

:func:`flag_cases` then applies a few fixed, explained rules to those numbers to
point out the cases that need care (figure 6).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd
import SimpleITK as sitk

from aorta_branch import geometry, intensity, io, mask

DEFAULT_OUTPUT_DIR = io.DEFAULT_DATA_DIR.parent / "outputs" / "phase1"


@dataclass
class CaseResult:
    row: dict
    slice_profile: pd.DataFrame
    edge_profile: pd.DataFrame
    shell_histogram: pd.DataFrame


@dataclass
class Phase1Results:
    cases: pd.DataFrame
    slice_profiles: pd.DataFrame
    edge_profiles: pd.DataFrame
    shell_histograms: pd.DataFrame


def resolution_group(spacing_z: float) -> str:
    """The two acquisition groups in this dataset, told apart by slice spacing."""
    return "fine (0.8 mm slices)" if spacing_z < 1.0 else "coarse (1.5 mm iso)"


#: How far around the aorta the intensity measurements look (mm).
MARGIN_MM = 35.0


def analyze_case(case: io.Case, margin_mm: float = MARGIN_MM) -> CaseResult:
    """Run every Phase 1 measurement on one case."""
    image, mask_img = io.load_case(case)
    row: dict = {"case": case.name, "subject_id": case.subject_id}

    # Area 1: geometry (whole image).
    row |= geometry.grid_info(image)
    row |= geometry.orientation_info(image)
    row |= geometry.header_info(case.image_path, image)
    row["mask_dtype"] = geometry.header_info(case.mask_path, mask_img)["dtype"]
    row["direction_orthonormalised_shift_mm"] = io.orthonormalisation_shift_mm(image)
    row["group"] = resolution_group(row["spacing_z"])
    row |= intensity.value_range(sitk.GetArrayViewFromImage(image))

    # Everything else works on a crop around the aorta.
    img_c, msk_c = mask.crop_to_mask(image, mask_img, margin_mm)
    img = sitk.GetArrayFromImage(img_c)
    msk = sitk.GetArrayFromImage(msk_c)
    spacing = mask.spacing_zyx(img_c)
    sd = mask.signed_distance_mm(msk > 0, spacing)

    # Area 3: the mask itself.
    profile = mask.slice_profile(mask_img)
    row |= geometry.coverage(profile)
    row |= mask.mask_summary(msk, spacing)
    row |= mask.end_summary(profile, image.GetSize()[2])
    row |= mask.surface_roughness(msk > 0, spacing)

    # Area 2: intensity.
    row |= intensity.lumen_stats(img, sd)
    row |= intensity.noise_estimate(img, sd, spacing)
    row["cnr"] = intensity.contrast_to_noise(
        row["lumen_median_hu"], row["tissue_median_hu"], row["noise_sd_hu"]
    )
    shell, counts, edges = intensity.peri_aortic_histogram(img, sd, row["lumen_p5_hu"])
    row |= shell

    # Area 3, continued: does the mask fit the bright lumen?
    edge = mask.edge_profile(img, sd)
    row |= mask.mask_fit(img, sd, spacing, row["lumen_median_hu"], row["tissue_median_hu"])

    hist = pd.DataFrame({"hu_lo": edges[:-1], "hu_hi": edges[1:], "count": counts})
    return CaseResult(
        row=row,
        slice_profile=profile.assign(case=case.name),
        edge_profile=edge.assign(case=case.name),
        shell_histogram=hist.assign(case=case.name),
    )


def analyze_all(
    cases: Iterable[io.Case],
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    recompute: bool = False,
    verbose: bool = True,
) -> Phase1Results:
    """Analyse every case, or load the cached CSVs if they exist and ``recompute`` is False."""
    output_dir = Path(output_dir)
    files = {
        "cases": output_dir / "cases.csv",
        "slice_profiles": output_dir / "slice_profiles.csv",
        "edge_profiles": output_dir / "edge_profiles.csv",
        "shell_histograms": output_dir / "shell_histograms.csv",
    }
    if not recompute and all(f.exists() for f in files.values()):
        return Phase1Results(**{k: pd.read_csv(f) for k, f in files.items()})

    results = []
    for case in cases:
        if verbose:
            print(f"analysing {case.name} ...", flush=True)
        results.append(analyze_case(case))

    out = Phase1Results(
        cases=pd.DataFrame([r.row for r in results]),
        slice_profiles=pd.concat([r.slice_profile for r in results], ignore_index=True),
        edge_profiles=pd.concat([r.edge_profile for r in results], ignore_index=True),
        shell_histograms=pd.concat([r.shell_histogram for r in results], ignore_index=True),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, f in files.items():
        df = getattr(out, key)
        df.to_csv(f, index=False, float_format="%.6g")
    return out


def summary_columns() -> list[str]:
    """A short list of the most informative columns, for display."""
    return [
        "case",
        "group",
        "spacing_x",
        "spacing_z",
        "voxels_across_2mm_inplane",
        "aorta_z_extent_mm",
        "lumen_median_hu",
        "noise_sd_hu",
        "cnr",
        "outside_2to3mm_lumen_frac",
    ]


# --------------------------------------------------------------------------- flags (figure 6)

#: Contrast-to-noise below this is a problem. Imaging's rule of thumb (the Rose
#: criterion) is that an object needs roughly 3-5 times the noise to be seen reliably.
MIN_CNR = 3.0
#: Fewer voxels than this across a 2 mm branch means it is barely resolved.
MIN_VOXELS_ACROSS_BRANCH = 2.0
#: Less aorta than this (head-to-foot, mm) is too short to hold most branch origins.
MIN_AORTA_COVERAGE_MM = 100.0
#: Largest mask piece below this share means a sizeable separate piece, not a speck.
MIN_LARGEST_PIECE_FRAC = 0.99
#: Share of voxels at the minimum value above which it is counted as a fill value.
MIN_FILL_FRACTION = 0.01
#: Two-piece slices in the upper half at or above this count mean the arch is in view.
MIN_ARCH_SLICES = 3

#: Flag levels, from least to most serious.
LEVELS = ("ok", "info", "caution", "problem")


@dataclass(frozen=True)
class Check:
    """One rule: which metric it reads, when it fires, and how serious that is."""

    name: str
    column: str
    level: str  # level when the rule fires; "ok" otherwise
    fires: Callable[[float], bool]
    reason: str
    fmt: str


FLAG_CHECKS: tuple[Check, ...] = (
    Check(
        "Contrast-to-noise",
        "cnr",
        "problem",
        lambda v: v < MIN_CNR,
        f"Blood stands less than {MIN_CNR:g}x the noise above tissue.",
        "{:.1f}",
    ),
    Check(
        "Voxels across 2 mm",
        "voxels_across_2mm_inplane",
        "caution",
        lambda v: v < MIN_VOXELS_ACROSS_BRANCH,
        "The smallest scored branch is under 2 voxels wide.",
        "{:.1f}",
    ),
    Check(
        "Aorta covered (mm)",
        "aorta_z_extent_mm",
        "caution",
        lambda v: v < MIN_AORTA_COVERAGE_MM,
        f"Under {MIN_AORTA_COVERAGE_MM:g} mm of aorta in the mask.",
        "{:.0f}",
    ),
    Check(
        "Largest mask piece",
        "mask_largest_piece_frac",
        "caution",
        lambda v: v < MIN_LARGEST_PIECE_FRAC,
        "The mask has a sizeable separate piece.",
        "{:.1%}",
    ),
    Check(
        "Direction corrected (mm)",
        "direction_orthonormalised_shift_mm",
        "caution",
        lambda v: v > 0,
        "Rounded rotation corrected on load.",
        "{:.3f}",
    ),
    Check(
        "Fill value share",
        "hu_min_fraction",
        "info",
        lambda v: v >= MIN_FILL_FRACTION,
        "Area outside the scanner's field of view is filled with a constant.",
        "{:.0%}",
    ),
    Check(
        "Arch slices (chest in view)",
        "split_slices_upper_half",
        "info",
        lambda v: v >= MIN_ARCH_SLICES,
        "The scan includes the chest, where the aortic arch is cut twice.",
        "{:.0f}",
    ),
)


def flag_cases(cases: pd.DataFrame, checks: Iterable[Check] = FLAG_CHECKS) -> pd.DataFrame:
    """Apply each check to each case.

    Returns a long table with one row per (case, check): ``case``, ``group``,
    ``check``, ``value``, ``display`` (formatted value), ``level`` (one of
    :data:`LEVELS`) and ``reason`` (filled only when the check fires).
    """
    rows = []
    for case in cases.to_dict("records"):
        for check in checks:
            value = float(case[check.column])
            fired = bool(check.fires(value))
            rows.append(
                {
                    "case": case["case"],
                    "group": case.get("group", ""),
                    "check": check.name,
                    "value": value,
                    "display": check.fmt.format(value),
                    "level": check.level if fired else "ok",
                    "reason": check.reason if fired else "",
                }
            )
    return pd.DataFrame(rows)


def worst_level(flags: pd.DataFrame) -> pd.Series:
    """The most serious flag level per case."""
    rank = flags["level"].map(LEVELS.index)
    # Grouping a Series by another Series gives a Series (pandas' hints allow a DataFrame).
    worst = cast(pd.Series, rank.groupby(flags["case"]).max())
    return worst.map(lambda i: LEVELS[i])
