"""Scoring predictions against reference annotations (docs/phase3_plan.md, section 19).

The rules were fixed before the held-out cases were run:

* **Pairing.** Each prediction pairs with at most one reference and each reference with at most
  one prediction, closest ostia first; a pair counts if the ostia are at most ``max_mm`` apart
  (:data:`MATCH_MM`, 5 mm; :data:`SECOND_MM`, 10 mm, is a looser second view).
* **Finding.** Matched, predictions not in the reference, references missed; precision, recall
  and F1, per case and pooled over all cases.
* **Quality** of each pair: ostium distance, seed distance, whether our seed lies inside the
  reference branch's label (nearest voxel), the angle between the directions, and the radius
  difference (ours minus theirs; references without a radius are left out).

Everything here works on physical mm (SimpleITK's LPS frame, the same as the predictions) and
on plain dicts in the challenge's JSON format, so it can be tested on synthetic aortas.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from aorta_branch import io

#: The match distance fixed before the held-out run (the user's choice), and the looser view.
MATCH_MM = 5.0
SECOND_MM = 10.0
#: Distances for the chart of counts against the match distance.
CURVE_MM = tuple(float(d) for d in range(1, 16))

#: Status of each row in the pairing table.
MATCHED = "matched"
EXTRA = "not in reference"  # ours, with no reference near it
MISSED = "missed"  # theirs, with none of ours near it


@dataclass(frozen=True)
class Reference:
    """One reference branch: the parts of an annotation that are scored."""

    instance_id: str
    label: int  # its value in the reference label image
    ostium_mm: np.ndarray
    seed_mm: np.ndarray
    direction: np.ndarray  # unit vector
    radius_mm: float | None  # None: unresolved in the reference


@dataclass(frozen=True)
class Prediction:
    instance_id: str
    ostium_mm: np.ndarray
    seed_mm: np.ndarray
    direction: np.ndarray
    radius_mm: float


# --------------------------------------------------------------------------- reading


def references_from_dict(data: Mapping[str, Any]) -> list[Reference]:
    """The reference branches in an annotations dict (``daughters`` with ostium, seed, ...)."""
    out = []
    for d in data["daughters"]:
        radius = d.get("radius_mm")
        out.append(
            Reference(
                instance_id=str(d["instance_id"]),
                label=int(d["label_value"]),
                ostium_mm=np.asarray(d["ostium_xyz_mm"], dtype=float),
                seed_mm=np.asarray(d["seed_xyz_mm"], dtype=float),
                direction=_unit(d["direction_xyz"]),
                radius_mm=None if radius is None else float(radius),
            )
        )
    return out


def load_references(path: Path | str) -> list[Reference]:
    with Path(path).open(encoding="utf-8") as f:
        return references_from_dict(json.load(f))


def predictions_from_dict(data: Mapping[str, Any]) -> list[Prediction]:
    """Our branches from a prediction in the challenge's JSON format."""
    return [
        Prediction(
            instance_id=str(d["instance_id"]),
            ostium_mm=np.asarray(d["ostium_xyz_mm"], dtype=float),
            seed_mm=np.asarray(d["seed_xyz_mm"], dtype=float),
            direction=_unit(d["direction_xyz"]),
            radius_mm=float(d["radius_mm"]),
        )
        for d in data["daughters"]
    ]


# --------------------------------------------------------------------------- pairing


def pair(
    ours: Sequence[np.ndarray], theirs: Sequence[np.ndarray], max_mm: float
) -> list[tuple[int, int, float]]:
    """One-to-one pairs ``(our index, their index, distance)``, closest first, within ``max_mm``."""
    if not len(ours) or not len(theirs):
        return []
    a, b = np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    order = np.argsort(dist, axis=None, kind="stable")
    used_a, used_b, pairs = set(), set(), []
    for flat in order:
        i, j = np.unravel_index(flat, dist.shape)
        d = float(dist[i, j])
        if d > max_mm:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(int(i))
        used_b.add(int(j))
        pairs.append((int(i), int(j), d))
    return pairs


# --------------------------------------------------------------------------- scoring


def label_at(labels: sitk.Image, point_mm: np.ndarray) -> int:
    """The label at the voxel nearest ``point_mm`` (0 outside the image)."""
    index = labels.TransformPhysicalPointToContinuousIndex([float(v) for v in point_mm])
    nearest = [int(round(v)) for v in index]
    if any(n < 0 or n >= s for n, s in zip(nearest, labels.GetSize(), strict=True)):
        return 0
    return int(labels[nearest])


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0))))


def score_case(
    case_id: str,
    ours: Sequence[Prediction],
    theirs: Sequence[Reference],
    max_mm: float = MATCH_MM,
    labels: sitk.Image | None = None,
) -> list[dict[str, Any]]:
    """One row per prediction and per unmatched reference, with the pair's measurements."""
    pairs = pair([p.ostium_mm for p in ours], [r.ostium_mm for r in theirs], max_mm)
    rows: list[dict[str, Any]] = []
    paired_refs = set()
    by_ours = {i: (j, d) for i, j, d in pairs}
    for i, p in enumerate(ours):
        row = _row(case_id, max_mm, prediction=p)
        if i in by_ours:
            j, d = by_ours[i]
            r = theirs[j]
            paired_refs.add(j)
            row.update(
                status=MATCHED,
                reference=r.instance_id,
                ostium_error_mm=d,
                seed_error_mm=float(np.linalg.norm(p.seed_mm - r.seed_mm)),
                seed_inside=None if labels is None else label_at(labels, p.seed_mm) == r.label,
                angle_deg=angle_deg(p.direction, r.direction),
                reference_radius_mm=r.radius_mm,
                radius_diff_mm=None if r.radius_mm is None else p.radius_mm - r.radius_mm,
            )
        rows.append(row)
    for j, r in enumerate(theirs):
        if j not in paired_refs:
            row = _row(case_id, max_mm)
            row.update(status=MISSED, reference=r.instance_id, reference_radius_mm=r.radius_mm)
            rows.append(row)
    return rows


def _row(case_id: str, max_mm: float, prediction: Prediction | None = None) -> dict[str, Any]:
    return {
        "case": case_id,
        "match_mm": max_mm,
        "status": EXTRA,
        "prediction": "" if prediction is None else prediction.instance_id,
        "reference": "",
        "ostium_error_mm": None,
        "seed_error_mm": None,
        "seed_inside": None,
        "angle_deg": None,
        "radius_mm": None if prediction is None else prediction.radius_mm,
        "reference_radius_mm": None,
        "radius_diff_mm": None,
    }


def counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Matched, extra and missed, with precision, recall and F1 (NaN where undefined)."""
    status = [r["status"] for r in rows]
    tp, fp, fn = status.count(MATCHED), status.count(EXTRA), status.count(MISSED)
    return {
        "predicted": tp + fp,
        "reference": tp + fn,
        "matched": tp,
        "not_in_reference": fp,
        "missed": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
    }


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per case and pooled ("all"): the counts and the pairs' median and worst measurements."""
    out = []
    groups = [*table.groupby("case", sort=True), ("all", table)]
    for case, rows in groups:
        matched = rows[rows.status == MATCHED]
        radius = matched.radius_diff_mm.dropna().astype(float)
        inside = matched.seed_inside.dropna()
        out.append(
            {
                "case": case,
                **counts(rows.to_dict("records")),
                "ostium_error_median_mm": _median(matched.ostium_error_mm),
                "ostium_error_max_mm": _max(matched.ostium_error_mm),
                "seed_error_median_mm": _median(matched.seed_error_mm),
                "seed_inside": int(inside.astype(bool).sum()),
                "seed_checked": len(inside),
                "angle_median_deg": _median(matched.angle_deg),
                "angle_max_deg": _max(matched.angle_deg),
                "radius_diff_median_mm": _median(radius),
                "radius_abs_diff_median_mm": _median(radius.abs()),
                "radius_unresolved": int(len(matched) - len(radius)),
            }
        )
    return pd.DataFrame(out)


def count_curve(
    cases: Mapping[str, tuple[Sequence[Prediction], Sequence[Reference]]],
    distances_mm: Sequence[float] = CURVE_MM,
) -> pd.DataFrame:
    """Pooled counts at each match distance."""
    out = []
    for d in distances_mm:
        rows = [r for case, (o, t) in cases.items() for r in score_case(case, o, t, d)]
        out.append({"match_mm": d, **counts(rows)})
    return pd.DataFrame(out)


def _median(values: pd.Series) -> float:
    v = values.dropna().astype(float)
    return float(v.median()) if len(v) else float("nan")


def _max(values: pd.Series) -> float:
    v = values.dropna().astype(float)
    return float(v.max()) if len(v) else float("nan")


def _unit(v: Any) -> np.ndarray:
    """:func:`io.unit`, refusing a zero direction (a reference file may hold one)."""
    if not np.any(v):
        raise ValueError("a direction must not be zero")
    return io.unit(v)
