"""The settings contest: run a step's settings, score them, save them, and record the picks.

See ``docs/phase3_plan.md``, "The contest". A **step** is one method with the settings the user
compares side by side (for example OOF at four thresholds, bone blocker off and on). Each step
starts from a base config (the starting values, or the user's earlier picks) and changes only
what the step lists.

Results are saved to a disposable cache, ``data/processed/contest/`` (gitignored), so that the
viewer shows them without running anything again. The user's picks live in the repository
(``configs/picks.yaml``), so every step can be repeated exactly.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import yaml

from aorta_branch import preprocess, viewer
from aorta_branch.config import DEFAULT_DETECT_PATH, ConfigError, DetectConfig
from aorta_branch.detect import Candidate, DetectInput, build_input
from aorta_branch.methods import METHODS
from aorta_branch.phase3 import LOW_CONTRAST_CNR, Settings, with_settings
from aorta_branch.preprocess import PreparedCase
from aorta_branch.score import LONG_MM, details

DEFAULT_CONTEST_PATH = DEFAULT_DETECT_PATH.parent / "contest.yaml"
DEFAULT_PICKS_PATH = DEFAULT_DETECT_PATH.parent / "picks.yaml"
DEFAULT_CACHE_DIR = preprocess.DEFAULT_CACHE_DIR / "contest"

#: The parts of the config that change what ``build_input`` makes (the rest only change methods).
INPUT_SETTINGS = ("cutoff_fraction", "ends", "bone_blocker")


# --------------------------------------------------------------------------- steps


@dataclass(frozen=True)
class Step:
    """One method and the settings compared side by side, in a fixed order."""

    name: str  # e.g. "round1/oof"
    method: str
    settings: tuple[Settings, ...]


def expand(vary: Sequence[Any]) -> list[dict[str, Any]]:
    """Every combination of the listed axes, the first axis changing slowest.

    An axis is either ``{path: [values]}`` (one setting) or a list of settings that go
    together, e.g. ``[{leak_rule: thick, thick_ball_mm: 8}, {leak_rule: whole, ...}]``.
    """
    axes = []
    for axis in vary:
        if isinstance(axis, Mapping):
            if len(axis) != 1:
                raise ConfigError(f"an axis {{path: [values]}} has exactly one path, got {axis}")
            ((path, values),) = axis.items()
            if not isinstance(values, list) or not values:
                raise ConfigError(f"{path}: expected a list of values, got {values!r}")
            axes.append([{path: v} for v in values])
        elif isinstance(axis, list) and axis and all(isinstance(s, Mapping) for s in axis):
            axes.append([dict(s) for s in axis])
        else:
            raise ConfigError(f"expected {{path: [values]}} or a list of settings, got {axis!r}")
    combos = [
        {k: v for part in combo for k, v in part.items()} for combo in itertools.product(*axes)
    ]
    if len({setting_id(c) for c in combos}) != len(combos):
        raise ConfigError("two combinations are the same; an axis repeats a setting")
    return combos


def load_steps(
    round_name: str, cfg: DetectConfig, path: Path | str = DEFAULT_CONTEST_PATH
) -> dict[str, Step]:
    """The steps of one round, checked against ``cfg`` (every setting must exist)."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if round_name not in data:
        raise ConfigError(f"{path}: no round {round_name!r}")
    steps = {}
    for key, value in (data[round_name] or {}).items():
        if set(value) != {"method", "vary"}:
            raise ConfigError(f"{path}: {round_name}.{key}: expected keys method and vary")
        if value["method"] not in METHODS:
            raise ConfigError(f"{path}: {round_name}.{key}: unknown method {value['method']!r}")
        settings = tuple(expand(value["vary"]))
        for s in settings:
            with_settings(cfg, s)  # an unknown setting is an error now, not after an hour
        name = f"{round_name}/{key}"
        steps[name] = Step(name, value["method"], settings)
    return steps


def setting_label(settings: Settings) -> str:
    """Short text for a panel, e.g. ``oof_threshold 0.2, bone on``."""
    words = {True: "on", False: "off"}
    parts = []
    for path, value in settings.items():
        if path == "bone_blocker.enabled":
            parts.append(f"bone {words[value]}")
        elif path == "cutoff_fraction":
            parts.append(f"cutoff {round(100 * value)}%")
        else:
            shown = words.get(value, value) if isinstance(value, bool) else value
            parts.append(f"{path.rsplit('.', 1)[-1]} {shown}")
    return ", ".join(parts) or "starting values"


def setting_id(settings: Settings) -> str:
    """A short name for a folder, the same whatever the key order."""
    text = json.dumps(dict(settings), sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


# --------------------------------------------------------------------------- running


class InputCache:
    """Detection inputs per case and per input-changing settings, built once each.

    Inputs are large (a few hundred MB per real scan), so only the ``max_variants`` most
    recently used variants (sets of input-changing settings) are kept; older ones are rebuilt
    if needed again.
    """

    def __init__(self, prepared: Mapping[str, PreparedCase], max_variants: int = 2):
        self.prepared = dict(prepared)
        self.max_variants = max_variants
        self._built: dict[tuple[str, str], DetectInput] = {}
        self._recent: list[str] = []  # variants, least recently used first

    def get(self, case: str, cfg: DetectConfig) -> DetectInput:
        plain = cfg.to_dict()
        variant = json.dumps({k: plain[k] for k in INPUT_SETTINGS}, sort_keys=True)
        if variant in self._recent:
            self._recent.remove(variant)
        self._recent.append(variant)
        for old in self._recent[: -self.max_variants]:
            self._built = {k: v for k, v in self._built.items() if k[1] != old}
        self._recent = self._recent[-self.max_variants :]
        key = (case, variant)
        if key not in self._built:
            self._built[key] = build_input(self.prepared[case], cfg)
        return self._built[key]


def reach_mm(data: DetectInput, candidate: Candidate) -> float:
    """How far the candidate gets from the aorta (mm). Straight-line, not along the vessel."""
    return float(data.distance_mm[tuple(candidate.voxels.T)].max())


def run_step(
    step: Step,
    inputs: InputCache,
    base: DetectConfig,
    known_mm: Mapping[str, np.ndarray] | None = None,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Run every setting of ``step`` on every case; one row per setting and case.

    With ``known_mm`` (synthetic aortas), rows also hold found, missed, false, long false
    and the start error. With ``cache_dir``, the candidates are saved for the viewer.
    """
    rows = []
    folder = None if cache_dir is None else Path(cache_dir) / step.name
    for n, settings in enumerate(step.settings):
        cfg = with_settings(base, settings)
        label = setting_label(settings)
        if progress:
            progress(f"{step.name}: {label} ({n + 1} of {len(step.settings)})")
        for case in inputs.prepared:
            data = inputs.get(case, cfg)
            start = perf_counter()
            found = METHODS[step.method](data, cfg)
            seconds = perf_counter() - start
            reach = [reach_mm(data, c) for c in found]
            to_ml = data.spacing_mm**3 / 1000
            row: dict[str, Any] = {
                "step": step.name,
                "method": step.method,
                "setting": label,
                "setting_id": setting_id(settings),
                "case": case,
                "candidates": len(found),
                f"candidates_{LONG_MM:g}mm": sum(r >= LONG_MM for r in reach),
                "candidate_ml": round(sum(len(c.voxels) for c in found) * to_ml, 2),
                "seconds": round(seconds, 2),
            }
            if known_mm is not None:
                d = details(found, known_mm[case], reach)
                row |= {
                    "known": d.found + d.missed,
                    "found": d.found,
                    "missed": d.missed,
                    "false": d.false,
                    f"false_{LONG_MM:g}mm": d.false_long,
                    "mean_error_mm": round(d.mean_error_mm, 2),
                }
            rows.append(row)
            if folder is not None:
                save_candidates(folder / setting_id(settings) / f"{case}.npz", found)
    if folder is not None:
        _write_index(folder, step)
    return pd.DataFrame(rows)


def step_summary(table: pd.DataFrame) -> pd.DataFrame:
    """One row per setting: totals over the cases (synthetic scores if present)."""
    columns = [
        c
        for c in ("known", "found", "missed", "false", f"false_{LONG_MM:g}mm", "candidates")
        if c in table
    ]
    rules: dict[str, str] = dict.fromkeys([*columns, "seconds"], "sum")
    if "mean_error_mm" in table:
        rules["mean_error_mm"] = "mean"
    return table.groupby("setting", sort=False).agg(rules).round(2)


# --------------------------------------------------------------------------- the cache


def save_candidates(path: Path | str, candidates: Sequence[Candidate]) -> Path:
    """Write candidates to one compressed file (voxels of all candidates, with their counts)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    voxels = [c.voxels for c in candidates]
    np.savez_compressed(
        path,
        starts=np.array([c.start_mm for c in candidates], dtype=float).reshape(-1, 3),
        scores=np.array([c.score for c in candidates], dtype=float),
        counts=np.array([len(v) for v in voxels], dtype=np.int64),
        voxels=np.concatenate(voxels).astype(np.int32) if voxels else np.zeros((0, 3), np.int32),
    )
    return path


def load_candidates(path: Path | str) -> list[Candidate]:
    with np.load(path) as f:
        parts = np.split(f["voxels"], np.cumsum(f["counts"])[:-1]) if len(f["counts"]) else []
        return [
            Candidate(start_mm=s, voxels=v, score=float(c))
            for s, v, c in zip(f["starts"], parts, f["scores"], strict=True)
        ]


def _write_index(folder: Path, step: Step) -> None:
    index = [
        {"id": setting_id(s), "label": setting_label(s), "settings": dict(s)} for s in step.settings
    ]
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"method": step.method, "settings": index}, indent=1, default=str)
    (folder / "settings.json").write_text(text, encoding="utf-8")


def load_step(
    step_name: str, case: str, cache_dir: Path | str = DEFAULT_CACHE_DIR
) -> dict[str, tuple[Settings, list[Candidate]]]:
    """Saved results of one step for one case: label -> (settings, candidates)."""
    folder = Path(cache_dir) / step_name
    index = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    return {
        item["label"]: (item["settings"], load_candidates(folder / item["id"] / f"{case}.npz"))
        for item in index["settings"]
    }


# --------------------------------------------------------------------------- viewer pages


def write_step_pages(
    step: Step,
    inputs: InputCache,
    base: DetectConfig,
    out_dir: Path | str,
    table: pd.DataFrame | None = None,
    synthetic: pd.DataFrame | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    cases: Sequence[str] | None = None,
    inline_js: bool = False,
) -> Path:
    """One viewer page per case for a step that has been run, and an index; returns the index.

    Args:
        table: The step's rows from :func:`run_step` on these cases (counts shown per page).
        synthetic: The step's rows on synthetic aortas (scores shown on every page).
    """
    folder = Path(out_dir) / step.name.replace("/", "_")
    names = list(cases if cases is not None else inputs.prepared)
    # Low-contrast scans are shown last and labelled: never used to choose anything.
    names.sort(key=lambda n: _low_contrast(inputs, n))
    pages = {name: f"{_file_name(name)}.html" for name in names}
    on_top = ""
    if synthetic is not None:
        on_top += (
            "<details><summary>Synthetic aortas, all scenes</summary>"
            f"{step_summary(synthetic).to_html()}</details>"
        )
    for n, name in enumerate(names):
        saved = load_step(step.name, name, cache_dir)
        panels = [
            viewer.Panel(label, inputs.get(name, with_settings(base, settings)), found)
            for label, (settings, found) in saved.items()
        ]
        scores = on_top
        if table is not None:
            mine = table[table.case == name].set_index("setting")
            keep = [c for c in mine.columns if c.startswith("candidate") or c in _SCORES]
            scores = (
                f"<details><summary>This scan</summary>{mine[keep].to_html()}</details>" + scores
            )
        links = {"index": "index.html"}
        if n > 0:
            links = {"previous": pages[names[n - 1]], **links}
        if n + 1 < len(names):
            links["next"] = pages[names[n + 1]]
        title = f"{step.name}: {name} ({n + 1} of {len(names)})"
        if _low_contrast(inputs, name):
            title += " - LOW-CONTRAST STRESS TEST, not for choosing"
        viewer.write_page(folder / pages[name], title, panels, scores, links, inline_js)
    shown = {
        (f"{n} (low contrast, not for choosing)" if _low_contrast(inputs, n) else n): url
        for n, url in pages.items()
    }
    return viewer.write_index(folder / "index.html", step.name, shown)


_SCORES = ("found", "missed", "false", f"false_{LONG_MM:g}mm", "mean_error_mm")


def _low_contrast(inputs: InputCache, case: str) -> bool:
    return inputs.prepared[case].report.levels.cnr < LOW_CONTRAST_CNR


def _file_name(case: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in case).strip("_")


# --------------------------------------------------------------------------- picks


def load_picks(path: Path | str = DEFAULT_PICKS_PATH) -> dict[str, Any]:
    """The user's picks so far: ``{"picks": {step: settings}, "finalists": [methods]}``."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("picks", {})
    data.setdefault("finalists", [])
    data["picks"] = data["picks"] or {}
    data["finalists"] = data["finalists"] or []
    return data


def record_pick(
    step: Step, settings: Settings, note: str = "", path: Path | str = DEFAULT_PICKS_PATH
) -> None:
    """Write down the user's choice for ``step`` (one of its own settings)."""
    if setting_id(settings) not in {setting_id(s) for s in step.settings}:
        raise ConfigError(f"{step.name}: {dict(settings)} is not one of this step's settings")
    data = load_picks(path)
    data["picks"][step.name] = {"settings": dict(settings), "note": note}
    _save_picks(data, path)


def record_finalists(methods: Sequence[str], path: Path | str = DEFAULT_PICKS_PATH) -> None:
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ConfigError(f"unknown methods {sorted(unknown)}")
    data = load_picks(path)
    data["finalists"] = list(methods)
    _save_picks(data, path)


def _save_picks(data: Mapping[str, Any], path: Path | str) -> None:
    header = "# The user's picks in the contest (docs/phase3_plan.md). Written by contest.py.\n"
    body = yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True)
    Path(path).write_text(header + body, encoding="utf-8", newline="\n")
