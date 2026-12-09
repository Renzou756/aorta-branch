"""Image quality on synthetic aortas: Phase 1's rules fire, in plain language, and only then."""

from __future__ import annotations

import math
from functools import cache

import pytest

from aorta_branch import example, phantoms, phase1, quality

#: The test phantoms are 90 mm tall, under Phase 1's 100 mm coverage rule, so every phantom
#: also carries that caution; the tests below leave it out where it is not the point.
SHORT = "Aorta covered (mm)"


def scan(spacing_mm: float = 0.8, noise_sd_hu: float = 20.0) -> quality.Quality:
    p = phantoms.aorta_phantom("straight", spacing_mm=spacing_mm, noise_sd_hu=noise_sd_hu)
    return quality.check_scan(p.image, p.mask)


def others(q: quality.Quality) -> list[str]:
    return [a.check for a in q.alerts if a.check != SHORT]


@cache
def clean() -> quality.Quality:
    """The app's synthetic example: 160 mm tall, fine voxels, clear contrast."""
    drawn = example.build_example()
    return quality.check_scan(drawn.image, drawn.mask)


def test_a_clean_scan_is_adequate_with_no_warning():
    q = clean()
    assert q.label == "Adequate" and q.alerts == []
    assert q.metrics["cnr"] > phase1.MIN_CNR
    assert dict(q.facts())["Aorta mask"] == "Continuous"


def test_a_short_aorta_is_flagged():
    q = scan()
    assert q.label == "Limited" and others(q) == []
    assert "covers only 89 mm" in q.alerts[0].message


def test_weak_contrast_is_low_and_says_why():
    q = scan(noise_sd_hu=150.0)
    assert q.metrics["cnr"] < phase1.MIN_CNR
    assert q.label == "Low"
    first = q.alerts[0]
    assert first.check == "Contrast-to-noise" and first.level == "problem"
    assert f"only {q.metrics['cnr']:.1f} times the noise" in first.message
    assert "may be missed" in first.message


def test_coarse_voxels_are_limited():
    q = scan(spacing_mm=1.5)
    assert q.label == "Limited"
    assert others(q) == ["Voxels across 2 mm"]
    assert "only 1.3 voxels wide" in q.alerts[0].message


def test_warnings_come_most_serious_first():
    q = scan(spacing_mm=1.5, noise_sd_hu=200.0)
    assert [a.level for a in q.alerts] == ["problem", "caution", "caution"]
    assert q.alerts[0].check == "Contrast-to-noise"


def test_every_caution_or_problem_rule_has_a_message():
    for check in phase1.FLAG_CHECKS:
        if check.level in ("caution", "problem"):
            assert check.column in quality.MESSAGES


@pytest.mark.parametrize(
    ("column", "value", "words"),
    [
        ("aorta_z_extent_mm", 80.0, "covers only 80 mm"),
        ("mask_largest_piece_frac", 0.9, "Only the largest (90% of the mask)"),
        ("direction_orthonormalised_shift_mm", 0.056, "at most 0.056 mm"),
    ],
)
def test_each_rule_explains_itself(column, value, words):
    metrics = clean().metrics | {column: value}
    q = quality.assess(metrics)
    assert q.label == "Limited"
    assert any(words in a.message for a in q.alerts)


def test_a_noise_free_scan_never_stops_the_run():
    q = scan(noise_sd_hu=0.0)
    assert q.metrics["cnr"] == math.inf
    assert others(q) == []
    assert dict(q.facts())["Contrast-to-noise"] == "No noise found"


def test_a_scan_that_cannot_be_measured_is_not_measured():
    q = quality.Quality(metrics={}, alerts=[])
    assert q.label == "Not measured" and q.facts() == []
    assert q.tone == "off"  # never coloured like "Adequate"


def test_the_tone_follows_the_level():
    assert clean().tone == "ok"
    assert scan().tone == "warn"  # Limited
    assert scan(noise_sd_hu=150.0).tone == "warn"  # Low
