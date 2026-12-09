"""Image quality for the dashboard: Phase 1's fixed rules (:data:`phase1.FLAG_CHECKS`) on one scan.

:func:`measure` computes the numbers those rules read, with the same Phase 1 functions and
settings, on the scan as uploaded (before preprocessing), so an uploaded development scan gets
exactly its Phase 1 values. :func:`assess` applies the rules unchanged: no threshold is new or
tuned here. The result is one word for the scan (Adequate, Limited or Low), a few facts, and, when
a rule of level "caution" or "problem" fires, a warning in plain language for the top of the
findings panel. "Info" rules (fill value, chest in view) describe the scan rather than a problem,
so they never warn.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import SimpleITK as sitk

from aorta_branch import geometry, intensity, io, mask, phase1

#: The crop around the aorta Phase 1 measures in (``phase1.analyze_case``'s default).
MARGIN_MM = phase1.MARGIN_MM
#: The word for the scan, by the most serious rule that fired.
LEVEL_WORDS = {"ok": "Adequate", "info": "Adequate", "caution": "Limited", "problem": "Low"}

#: What each rule means for the results, in plain language, from the measured value.
MESSAGES: dict[str, Callable[[float], str]] = {
    "cnr": lambda v: (
        f"Blood stands only {v:.1f} times the noise above the surrounding tissue, so vessels "
        "are hard to tell from tissue. Real branches may be missed, some branches found may not "
        "be real, and the 3D view may be incomplete."
    ),
    "voxels_across_2mm_inplane": lambda v: (
        f"The voxels are {2.0 / v:.2f} mm across, so a 2 mm branch is only {v:.1f} voxels wide. "
        "The thinnest branches may be missed, and their sizes are rough."
    ),
    "aorta_z_extent_mm": lambda v: (
        f"The mask covers only {v:.0f} mm of aorta, so branches that leave the aorta outside it "
        "cannot be found."
    ),
    "mask_largest_piece_frac": lambda v: (
        f"The aorta mask is in more than one piece. Only the largest ({v:.0%} of the mask) is "
        "used, so branches on the other pieces are not looked for."
    ),
    "direction_orthonormalised_shift_mm": lambda v: (
        "The scan's orientation was stored with rounding and was corrected when it was read; "
        f"points move by at most {v:.3f} mm."
    ),
}


@dataclass(frozen=True)
class Alert:
    """One rule that fired, at level "caution" or "problem"."""

    check: str
    level: str
    message: str


@dataclass(frozen=True)
class Quality:
    """The image-quality block: the word, the facts it shows, and any warnings."""

    metrics: dict[str, float]
    alerts: list[Alert]

    @property
    def measured(self) -> bool:
        """False when the numbers could not be measured (the run goes on without them)."""
        return bool(self.metrics)

    @property
    def level(self) -> str:
        """The most serious level among the warnings ("ok" when there are none)."""
        levels = [a.level for a in self.alerts] or ["ok"]
        return max(levels, key=phase1.LEVELS.index)

    @property
    def label(self) -> str:
        return LEVEL_WORDS[self.level] if self.measured else "Not measured"

    @property
    def tone(self) -> str:
        """How the panel colours the word: "ok" (good), "warn", or "off" (not measured, neutral)."""
        if not self.measured:
            return "off"
        return "ok" if self.level in ("ok", "info") else "warn"

    def facts(self) -> list[tuple[str, str]]:
        """(name, value) rows for the panel."""
        m = self.metrics
        if not self.measured:
            return []
        whole = m["mask_largest_piece_frac"] >= phase1.MIN_LARGEST_PIECE_FRAC
        return [
            ("Contrast-to-noise", _cnr_words(m["cnr"])),
            ("In-plane spacing", f"{m['spacing_inplane_mm']:.2f} mm"),
            ("Slice spacing", f"{m['spacing_z']:.2f} mm"),
            ("Aorta mask", "Continuous" if whole else "In pieces"),
        ]


def _cnr_words(cnr: float) -> str:
    if math.isfinite(cnr):
        return f"{cnr:.1f}"
    return "No noise found" if cnr == math.inf else "Not measured"


def measure(image: sitk.Image, mask_image: sitk.Image, margin_mm: float = MARGIN_MM) -> dict:
    """The numbers :data:`phase1.FLAG_CHECKS` reads, computed as ``phase1.analyze_case`` does."""
    row: dict = {}
    row |= geometry.grid_info(image)
    row["spacing_inplane_mm"] = (row["spacing_x"] + row["spacing_y"]) / 2
    row["direction_orthonormalised_shift_mm"] = io.orthonormalisation_shift_mm(image)
    row |= intensity.value_range(sitk.GetArrayViewFromImage(image))

    img_c, msk_c = mask.crop_to_mask(image, mask_image, margin_mm)
    img = sitk.GetArrayFromImage(img_c)
    msk = sitk.GetArrayFromImage(msk_c)
    spacing = mask.spacing_zyx(img_c)
    sd = mask.signed_distance_mm(msk > 0, spacing)

    profile = mask.slice_profile(mask_image)
    row |= geometry.coverage(profile)
    row |= mask.mask_summary(msk, spacing)
    row |= mask.end_summary(profile, image.GetSize()[2])

    row |= intensity.lumen_stats(img, sd)
    row |= intensity.noise_estimate(img, sd, spacing)
    if row["noise_sd_hu"] > 0:
        row["cnr"] = intensity.contrast_to_noise(
            row["lumen_median_hu"], row["tissue_median_hu"], row["noise_sd_hu"]
        )
    else:  # a noise-free scan (only drawn ones): contrast is as clear as it gets
        row["cnr"] = math.inf
    return row


def assess(metrics: dict) -> Quality:
    """Apply Phase 1's rules to one scan's numbers; warnings most serious first."""
    warnings = []
    for check in phase1.FLAG_CHECKS:
        value = float(metrics[check.column])
        if check.level in ("caution", "problem") and check.fires(value):
            warnings.append(Alert(check.name, check.level, MESSAGES[check.column](value)))
    warnings.sort(key=lambda w: -phase1.LEVELS.index(w.level))
    return Quality(metrics=dict(metrics), alerts=warnings)


def check_scan(image: sitk.Image, mask_image: sitk.Image) -> Quality:
    """Measure a scan and apply the rules. A scan the measurements fail on is "Not measured":
    quality only ever informs, so it never stops a run."""
    try:
        return assess(measure(image, mask_image))
    except (ValueError, ZeroDivisionError, KeyError, IndexError, RuntimeError):
        return Quality(metrics={}, alerts=[])
