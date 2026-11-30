"""Phase 3 in a few calls: build every case's input, run and sweep methods, draw figures.

Cases come from the Phase 2 cache (or are prepared once). Regenerate the figures with
``uv run python -m aorta_branch.phase3``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from aorta_branch import io, phase2, plotting
from aorta_branch.config import (
    DEFAULT_DETECT_PATH,
    ConfigError,
    DetectConfig,
    FillsConfig,
    load_config,
    load_detect_config,
)
from aorta_branch.detect import Candidate, DetectInput, build_input
from aorta_branch.fills import METHODS
from aorta_branch.score import score

DEFAULT_OUTPUT_DIR = io.DEFAULT_DATA_DIR.parent / "outputs" / "phase3"

#: Settings compared for the fills (display only).
DEFAULT_SWEEP_PATH = DEFAULT_DETECT_PATH.parent / "fill_sweep.yaml"

#: Scans whose blood stands out less than this many noise units are shown separately
#: (Phase 1's contrast-to-noise rule, the only "problem" in its flag table).
LOW_CONTRAST_CNR = 3.0


def build_inputs(cases: Iterable[io.Case], cfg: DetectConfig) -> dict[str, DetectInput]:
    """Detection input of every case, keyed by case name."""
    prepared = phase2.prepare_all(cases, load_config())
    return {name: build_input(case, cfg) for name, case in prepared.items()}


def split_by_contrast(
    inputs: dict[str, DetectInput],
) -> tuple[dict[str, DetectInput], dict[str, DetectInput]]:
    """(normal, low-contrast stress-test) cases."""
    low = {n: c for n, c in inputs.items() if c.levels.cnr < LOW_CONTRAST_CNR}
    return {n: c for n, c in inputs.items() if n not in low}, low


def make_ends_figures(
    inputs: dict[str, DetectInput], output_dir: Path | str = DEFAULT_OUTPUT_DIR
) -> list[Path]:
    """Figure 1: cut ends of the normal cases, and of the stress-test cases apart."""
    normal, stress = split_by_contrast(inputs)
    folder = Path(output_dir) / "figures"
    paths = []
    for group, name, title in (
        (normal, "fig1_ends.png", "Cut ends of the aorta mask"),
        (stress, "fig1_ends_stress_test.png", "Cut ends: low-contrast stress test"),
    ):
        if group:
            paths.append(folder / name)
            plt.close(plotting.plot_ends(group, save_to=paths[-1], title=title))
    return paths


# --------------------------------------------------------------------------- settings sweeps

Settings = Mapping[str, Any]  # e.g. {"two_step.leak_rule": "thick", "two_step.thick_ball_mm": 8}
CaseCandidates = dict[str, list[Candidate]]  # by case name


@dataclass(frozen=True)
class FillSweep:
    """One comparison: these methods, each run with each of these settings."""

    methods: tuple[str, ...]
    settings: tuple[Settings, ...]


def load_fill_sweeps(path: Path | str = DEFAULT_SWEEP_PATH) -> dict[str, FillSweep]:
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    sweeps = {}
    for name, value in data.items():
        unknown = set(value["methods"]) - set(METHODS)
        if unknown:
            raise ConfigError(f"{path}: {name}: unknown methods {sorted(unknown)}")
        sweeps[name] = FillSweep(tuple(value["methods"]), tuple(value["settings"]))
    return sweeps


def with_settings(cfg: FillsConfig, settings: Settings) -> FillsConfig:
    """The same config with some values changed; unknown names are an error."""
    for name, value in settings.items():
        section, _, key = name.rpartition(".")
        target = getattr(cfg, section) if section else cfg
        if key not in {f.name for f in fields(target)}:
            raise ConfigError(f"fill sweep: unknown setting {name}")
        changed = replace(target, **{key: value})
        cfg = replace(cfg, **{section: changed}) if section else changed
    return cfg


def settings_label(settings: Settings) -> str:
    """Short text for a column title, e.g. ``thick, 8 mm ball``."""
    rule = settings.get("two_step.leak_rule")
    if rule == "thick":
        return f"thick part, {settings['two_step.thick_ball_mm']} mm ball"
    if rule == "whole":
        return f"whole piece, over {settings['two_step.whole_ml']} mL"
    if "two_step.first_reach_mm" in settings:
        first, second = (settings[f"two_step.{k}_reach_mm"] for k in ("first", "second"))
        return f"check {first} mm, fill {second} mm"
    names = {
        "skin_mm": "skin {} mm",
        "wavefront.balloon_factor": "balloon {}x",
        "wavefront.max_width_mm": "max width {} mm",
    }
    return ", ".join(names.get(k, k + " {}").format(v) for k, v in settings.items())


def run_method(inputs: Mapping[str, DetectInput], method: str, cfg: FillsConfig) -> CaseCandidates:
    return {name: METHODS[method](data, cfg) for name, data in inputs.items()}


def score_table(
    inputs: Mapping[str, DetectInput],
    known_mm: Mapping[str, np.ndarray],
    cfg: FillsConfig,
    sweeps: Mapping[str, FillSweep],
) -> pd.DataFrame:
    """Every sweep setting on synthetic aortas: found, missed and false per scene."""
    rows = []
    for sweep_name, sweep in sweeps.items():
        for method in sweep.methods:
            for settings in sweep.settings:
                found = run_method(inputs, method, with_settings(cfg, settings))
                for scene, candidates in found.items():
                    s = score(candidates, known_mm[scene])
                    rows.append(
                        {
                            "sweep": sweep_name,
                            "method": method,
                            "setting": settings_label(settings),
                            "scene": scene,
                            "known": len(known_mm[scene]),
                            "found": s.found,
                            "missed": s.missed,
                            "false": s.false,
                        }
                    )
    return pd.DataFrame(rows)


def count_table(
    inputs: Mapping[str, DetectInput], cfg: FillsConfig, methods: Iterable[str] = tuple(METHODS)
) -> pd.DataFrame:
    """Candidates and seconds per real case and method, at the config's own settings."""
    rows = []
    for name, data in inputs.items():
        row: dict[str, Any] = {"case": name}
        for method in methods:
            start = perf_counter()
            row[f"{method}_candidates"] = len(METHODS[method](data, cfg))
            row[f"{method}_seconds"] = round(perf_counter() - start, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def make_sweep_figures(
    inputs: Mapping[str, DetectInput],
    cfg: FillsConfig,
    sweeps: Mapping[str, FillSweep],
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """One picture grid per sweep and method: cases down, settings across."""
    paths = []
    for sweep_name, sweep in sweeps.items():
        for method in sweep.methods:
            columns = {
                settings_label(s): run_method(inputs, method, with_settings(cfg, s))
                for s in sweep.settings
            }
            path = Path(output_dir) / "fill_sweep" / f"{sweep_name}_{method}.png"
            title = f"{method} fill: {sweep_name} sweep (raw candidates, nothing measured yet)"
            plt.close(plotting.plot_candidate_grid(inputs, columns, save_to=path, title=title))
            paths.append(path)
    return paths


def make_case_figures(
    inputs: dict[str, DetectInput],
    cfg: FillsConfig,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Every case, all methods side by side; stress-test cases in their own figure."""
    paths = []
    normal, stress = split_by_contrast(inputs)
    names = list(normal)
    groups = {f"cases_{n + 1}": names[6 * n : 6 * n + 6] for n in range((len(names) + 5) // 6)}
    groups["cases_stress_test"] = list(stress)
    for label, members in groups.items():
        if not members:
            continue
        chosen = {n: inputs[n] for n in members}
        columns = {m: run_method(chosen, m, cfg) for m in METHODS}
        path = Path(output_dir) / "fills" / f"{label}.png"
        title = "The three fills at their starting settings (raw candidates)"
        if label == "cases_stress_test":
            title += ", low-contrast stress test"
        plt.close(plotting.plot_candidate_grid(chosen, columns, save_to=path, title=title))
        paths.append(path)
    return paths


def main() -> None:
    inputs = build_inputs(io.find_training_cases(), load_detect_config())
    for path in make_ends_figures(inputs):
        print(path)


if __name__ == "__main__":
    main()
