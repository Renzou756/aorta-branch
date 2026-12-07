"""The draft report and the three downloads (JSON, CSV, report), from one run's measurements.

Every sentence is built from the same numbers as the JSON, so the report cannot say anything the
measurements do not. It is a draft for a reader to check, not a clinical report: the text file
says so at the top, under "Research use only. Not for diagnostic use."

The functions take plain data (the findings rows of :func:`aorta_branch.dashboard.finding_rows`
and the number of cut ends), so they don't depend on the dashboard.
"""

from __future__ import annotations

import csv
import io as _text_io
import json
from collections.abc import Sequence
from typing import Any

from aorta_branch import pipeline
from aorta_branch.words import course_terms, signed

#: Shown once, in the header and at the top of the report file.
RUO = "Research use only. Not for diagnostic use."
#: The method's name, as the status bar and the report give it.
METHOD = "OOF tube filter"
#: The CSV's columns, in order (mm in LPS; direction is a unit vector).
CSV_COLUMNS = (
    "branch",
    "instance_id",
    "origin_wall",
    "course",
    "diameter_mm",
    "ostium_x_mm",
    "ostium_y_mm",
    "ostium_z_mm",
    "seed_x_mm",
    "seed_y_mm",
    "seed_z_mm",
    "direction_x",
    "direction_y",
    "direction_z",
)


def _adverb(word: str) -> str:
    """``"right"`` → ``"to the right"``, ``"inferior"`` → ``"inferiorly"``."""
    return f"to the {word}" if word in ("left", "right") else word + "ly"


def course_phrase(direction: Any) -> str:
    """Where a branch heads, for a sentence: ``"to the right, slightly inferiorly"``."""
    clear, slight = course_terms(direction)
    parts = [" and ".join(_adverb(w) for w in clear)] if clear else []
    if slight:
        parts.append("slightly " + " and ".join(_adverb(w) for w in slight))
    return ", ".join(parts)


def branch_sentence(row: dict[str, Any]) -> str:
    """``"Branch 3 arises from the right anterolateral wall at z 123.5 mm, measures 5.00 mm
    and courses to the right, slightly inferiorly."``"""
    wall = row["origin"][:1].lower() + row["origin"][1:]
    return (
        f"{row['name']} arises from the {wall} at z {signed(row['z_mm'], 1)} mm, "
        f"measures {row['diameter_mm']:.2f} mm and courses {course_phrase(row['direction'])}."
    )


def cut_end_sentence(n_cut_ends: int) -> str:
    """What the flat ends of the mask are (they are never branch origins)."""
    if n_cut_ends >= 2:
        return "Both ends of the mask are cut planes, not branch origins."
    if n_cut_ends == 1:
        return "One end of the mask is a cut plane, not a branch origin."
    return "Neither end of the mask was found to be a cut plane."


def report_sentences(rows: Sequence[dict[str, Any]], n_cut_ends: int) -> list[str]:
    """The draft report: one sentence per branch (superior to inferior), then the cut ends."""
    if not rows:
        return ["No branches were found.", cut_end_sentence(n_cut_ends)]
    return [branch_sentence(r) for r in rows] + [cut_end_sentence(n_cut_ends)]


def report_text(
    case_name: str,
    study_line: str,
    rows: Sequence[dict[str, Any]],
    n_cut_ends: int,
    quality_label: str,
    quality_facts: Sequence[tuple[str, str]],
    warnings: Sequence[str],
) -> str:
    """The report download, as plain text."""
    lines = [
        f"aorta-branch: draft report for {case_name}",
        RUO,
        "Generated from the measurements by software; not reviewed by a clinician.",
        "",
        study_line,
        f"Method: {METHOD}. Coordinates in mm, LPS (+x left, +y posterior, +z superior).",
        "",
        f"Image quality: {quality_label}",
        *(f"  {name}: {value}" for name, value in quality_facts),
        *(f"  Warning: {w}" for w in warnings),
        "",
        "Findings",
        *report_sentences(rows, n_cut_ends),
    ]
    return "\n".join(lines) + "\n"


def csv_text(rows: Sequence[dict[str, Any]]) -> str:
    """The CSV download: one row per branch, superior to inferior."""
    out = _text_io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for r in rows:
        writer.writerow(
            [
                r["name"],
                r["instance_id"],
                r["origin"].removesuffix(" wall"),
                r["course"],
                f"{r['diameter_mm']:.2f}",
                *(f"{v:.2f}" for v in r["ostium"]),
                *(f"{v:.2f}" for v in r["seed"]),
                *(f"{v:.4f}" for v in r["direction"]),
            ]
        )
    return out.getvalue()


def json_text(result: pipeline.CaseResult) -> str:
    """The JSON download: the challenge's output format, as the pipeline writes it."""
    return json.dumps(pipeline.to_json(result), indent=2) + "\n"
