"""Phase 3 in a few calls: build every case's input, run and sweep methods, draw figures.

Cases come from the Phase 2 cache (or are prepared once). Regenerate the figures with
``uv run python -m aorta_branch.phase3``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from aorta_branch import io, phase2, plotting
from aorta_branch.config import (
    CONTEST_START_PATH,
    ConfigError,
    DetectConfig,
    load_config,
    load_detect_config,
)
from aorta_branch.detect import Candidate, DetectInput, build_input
from aorta_branch.methods import METHODS
from aorta_branch.score import score

DEFAULT_OUTPUT_DIR = io.DEFAULT_DATA_DIR.parent / "outputs" / "phase3"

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


# --------------------------------------------------------------------------- settings

Settings = Mapping[str, Any]  # e.g. {"fills.two_step.leak_rule": "thick"}
CaseCandidates = dict[str, list[Candidate]]  # by case name


def with_settings[T](cfg: T, settings: Settings) -> T:
    """The same config with some values changed, e.g. ``{"fills.two_step.whole_ml": 5}``."""
    for path, value in settings.items():
        cfg = _changed(cfg, path.split("."), value, path)
    return cfg


def _changed(cfg: Any, keys: list[str], value: Any, path: str) -> Any:
    if not is_dataclass(cfg) or keys[0] not in {f.name for f in fields(cfg)}:
        raise ConfigError(f"unknown setting {path}")
    if len(keys) > 1:
        value = _changed(getattr(cfg, keys[0]), keys[1:], value, path)
    return replace(cfg, **{keys[0]: value})  # type: ignore[type-var]


def run_method(inputs: Mapping[str, DetectInput], method: str, cfg: DetectConfig) -> CaseCandidates:
    return {name: METHODS[method](data, cfg) for name, data in inputs.items()}


def method_scores(
    inputs: Mapping[str, DetectInput], known_mm: Mapping[str, Any], cfg: DetectConfig
) -> pd.DataFrame:
    """Every method on synthetic aortas, at the config's own settings."""
    rows = []
    for method in METHODS:
        for scene, candidates in run_method(inputs, method, cfg).items():
            s = score(candidates, known_mm[scene])
            rows.append(
                {
                    "method": method,
                    "scene": scene,
                    "known": len(known_mm[scene]),
                    "found": s.found,
                    "missed": s.missed,
                    "false": s.false,
                }
            )
    return pd.DataFrame(rows)


def count_table(
    inputs: Mapping[str, DetectInput], cfg: DetectConfig, methods: Iterable[str] = tuple(METHODS)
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


def make_case_figures(
    inputs: dict[str, DetectInput],
    cfg: DetectConfig,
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
        path = Path(output_dir) / "methods" / f"{label}.png"
        title = "Every method at its starting settings (raw candidates)"
        if label == "cases_stress_test":
            title += ", low-contrast stress test"
        plt.close(plotting.plot_candidate_grid(chosen, columns, save_to=path, title=title))
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- bone blocker


def bone_settings(cfg: DetectConfig) -> dict[str, DetectConfig]:
    """The same config with the bone blocker off and on."""
    return {
        label: with_settings(cfg, {"bone_blocker.enabled": enabled})
        for label, enabled in (("off", False), ("on", True))
    }


def bone_scores(
    inputs: Mapping[str, Mapping[str, DetectInput]],
    known_mm: Mapping[str, Any],
    settings: Mapping[str, DetectConfig],
) -> pd.DataFrame:
    """:func:`method_scores` with the blocker off and on (``inputs`` by "off" and "on")."""
    tables = [
        method_scores(inputs[label], known_mm, cfg).assign(bone_blocker=label)
        for label, cfg in settings.items()
    ]
    return pd.concat(tables, ignore_index=True)


def make_bone_outputs(
    inputs: Mapping[str, dict[str, DetectInput]],
    settings: Mapping[str, DetectConfig],
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Pictures of what is blocked and of every method off and on; returns the counts.

    ``inputs`` holds the cases by "off" and "on". Stress-test cases get their own figures.
    """
    folder = Path(output_dir) / "bone_blocker"
    rows = []
    for group, part in (("", 0), ("_stress_test", 1)):
        cases = {label: split_by_contrast(by_case)[part] for label, by_case in inputs.items()}
        if not cases["on"]:
            continue
        note = ", low-contrast stress test" if part else ""
        plt.close(
            plotting.plot_bone(
                cases["on"],
                save_to=folder / f"blocked{group}.png",
                title=f"What the bone blocker blocks{note}",
            )
        )
        for method in METHODS:
            columns = {
                f"blocker {label}": run_method(cases[label], method, cfg)
                for label, cfg in settings.items()
            }
            plt.close(
                plotting.plot_candidate_grid(
                    cases["off"],
                    columns,
                    save_to=folder / f"{method}{group}.png",
                    title=f"{method}: bone blocker off and on{note}",
                )
            )
            for label in settings:
                for name, found in columns[f"blocker {label}"].items():
                    data = cases[label][name]
                    to_ml = data.spacing_mm**3 / 1000
                    rows.append(
                        {
                            "case": name,
                            "stress_test": bool(part),
                            "method": method,
                            "bone_blocker": label,
                            "blocked_ml": round(float(data.bone.sum()) * to_ml, 1),
                            "candidates": len(found),
                            "candidate_ml": round(sum(len(c.voxels) for c in found) * to_ml, 1),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    inputs = build_inputs(io.find_training_cases(), load_detect_config(CONTEST_START_PATH))
    for path in make_ends_figures(inputs):
        print(path)


if __name__ == "__main__":
    main()
