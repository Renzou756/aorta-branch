"""Settings files as frozen, typed configs: preprocessing (Phase 2), detection (Phase 3).

Values that may change live in the YAML file, not in code. :func:`load_config`
reads the file into a :class:`PreprocessConfig`, checking the ``version`` and that every section and
key is present and that no unknown key appears (a typo must fail loudly, not be
silently ignored). :func:`config_hash` gives each distinct config a short,
stable name, which the preprocessing cache uses as a folder name, so results
made with different settings never overwrite each other.

Phase 3's ``configs/detect.yaml`` is read the same way by :func:`load_detect_config`.
It is frozen (version 1): the final method and settings the pipeline runs.
``configs/contest_start.yaml`` keeps the starting values the contest began from (version 0).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

#: Default config file: ``<repo>/configs/preprocess.yaml``.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "preprocess.yaml"

#: Default detection config file: ``<repo>/configs/detect.yaml``.
DEFAULT_DETECT_PATH = DEFAULT_CONFIG_PATH.parent / "detect.yaml"

#: The contest's starting values: ``detect.yaml`` as it was before it was frozen.
CONTEST_START_PATH = DEFAULT_CONFIG_PATH.parent / "contest_start.yaml"

#: Detection methods the config may name (the keys of ``aorta_branch.methods.METHODS``).
DETECT_METHODS = ("plain", "two_step", "wavefront", "frangi", "oof", "wall_scan")

#: Denoising methods the config may name (docs/phase2_plan.md, section 6).
DENOISE_METHODS = ("none", "gaussian", "bilateral", "anisotropic_diffusion", "nl_means")

#: Interpolators allowed for the image (B-spline is excluded: it overshoots next to bone).
IMAGE_INTERPOLATORS = ("linear",)

#: Connectivity of mask pieces: faces (6), faces and edges (18), or also corners (26).
CONNECTIVITIES = (6, 18, 26)


class ConfigError(ValueError):
    """The config file is missing a key, has an unknown key, or has an invalid value."""


@dataclass(frozen=True)
class IntensityConfig:
    fill_at_or_below: float  # values <= this are placeholders, not measurements
    fill_replacement: float
    clip_hu: tuple[float, float]


@dataclass(frozen=True)
class MaskConfig:
    keep_largest_component: bool
    connectivity: int
    removed_fraction_warning: float


@dataclass(frozen=True)
class CropConfig:
    margin_mm: float


@dataclass(frozen=True)
class LevelsConfig:
    lumen_depth_mm: float
    noise_window_mm: float
    tissue_hu_range: tuple[float, float]
    cutoff_fraction: float


@dataclass(frozen=True)
class DenoiseConfig:
    method: str
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class ResampleConfig:
    spacing_mm: float
    image_interpolator: str
    mask_threshold: float


@dataclass(frozen=True)
class PreprocessConfig:
    version: int  # 1 = frozen at the end of Phase 2 (docs/phase2_plan.md)
    intensity: IntensityConfig
    mask: MaskConfig
    crop: CropConfig
    levels: LevelsConfig
    denoise: DenoiseConfig
    resample: ResampleConfig

    def to_dict(self) -> dict:
        """Plain nested dict (lists, not tuples), the same shape as the YAML file."""
        return _plain(self)

    @property
    def hash(self) -> str:
        return config_hash(self)


@dataclass(frozen=True)
class EndsConfig:
    surface_smoothing_mm: float
    facing_angle_deg: float
    direction_window_mm: float
    blocked_margin_mm: float
    blocked_depth_mm: float


@dataclass(frozen=True)
class BoneBlockerConfig:
    enabled: bool
    shell_level: float
    close_mm: float
    min_piece_ml: float
    margin_mm: float  # also block this far around the bone found (0 = none)


#: What the two-step fill blocks when it finds a leak.
LEAK_RULES = ("thick", "whole")


@dataclass(frozen=True)
class TwoStepConfig:
    leak_check_mm: float
    leak_rule: str
    thick_ball_mm: float
    whole_ml: float


@dataclass(frozen=True)
class WavefrontConfig:
    ripple_mm: float
    balloon_factor: float
    balloon_ripples: int
    max_width_mm: float


@dataclass(frozen=True)
class FillsConfig:
    skin_mm: float
    two_step: TwoStepConfig
    wavefront: WavefrontConfig


@dataclass(frozen=True)
class KernelsConfig:
    radii_mm: tuple[float, ...]
    gap_mm: float
    dim_limit: float
    frangi_threshold: float
    oof_threshold: float
    merge_touching: bool  # candidates that touch become one


@dataclass(frozen=True)
class WallScanConfig:
    surface_smoothing_mm: float
    ray_mm: float
    tilts_deg: tuple[float, ...]
    step_mm: float
    look_mm: float
    turn_deg: float


@dataclass(frozen=True)
class FinishConfig:
    """Turning a method's candidates into measured branches (docs/phase3_plan.md, section 17)."""

    trace_mm: float  # follow each branch this far from its ostium, or to its first split
    seed_mm: float  # the seed: this far along the branch (the challenge's 5 mm)
    min_reach_mm: float  # drop branches that cannot be followed this far
    min_diameter_mm: float  # drop branches narrower than this at the seed
    min_volume_ul: float  # drop candidates smaller than this in all (1 uL = 1 mm^3)
    split_share: float  # a side piece this big, next to the main one, is a split
    section_radius_mm: float  # how far across the vessel the width measurement looks


@dataclass(frozen=True)
class DetectConfig:
    version: int  # 0 while in development, 1 once frozen (docs/phase3_plan.md)
    method: str  # the method the pipeline runs (one of DETECT_METHODS)
    cutoff_fraction: float  # "bright" for the fills and the wall scan, 0 = tissue, 1 = blood
    ends: EndsConfig
    bone_blocker: BoneBlockerConfig
    fills: FillsConfig
    kernels: KernelsConfig
    wall_scan: WallScanConfig
    finish: FinishConfig

    def to_dict(self) -> dict:
        """Plain nested dict, the same shape as the YAML file."""
        return _plain(self)

    @property
    def hash(self) -> str:
        return config_hash(self)


_SECTIONS: dict[str, type] = {
    "intensity": IntensityConfig,
    "mask": MaskConfig,
    "crop": CropConfig,
    "levels": LevelsConfig,
    "denoise": DenoiseConfig,
    "resample": ResampleConfig,
}


# --------------------------------------------------------------------------- loading


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> PreprocessConfig:
    """Read and check a preprocessing config file (YAML)."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return config_from_dict(data, source=str(path))


def config_from_dict(data: Any, source: str = "config") -> PreprocessConfig:
    """Build a :class:`PreprocessConfig` from a nested dict, checking every key and value.

    Raises:
        ConfigError: a section or key is missing or unknown, or a value is invalid.
    """
    _check_keys(data, {"version", *_SECTIONS}, source)
    sections = {}
    for name, cls in _SECTIONS.items():
        values = data[name]
        _check_keys(values, {f.name for f in fields(cls)}, f"{source}: {name}")
        sections[name] = values
    try:
        cfg = PreprocessConfig(
            version=_version(data["version"]),
            intensity=IntensityConfig(
                fill_at_or_below=_number(sections["intensity"]["fill_at_or_below"]),
                fill_replacement=_number(sections["intensity"]["fill_replacement"]),
                clip_hu=_range(sections["intensity"]["clip_hu"]),
            ),
            mask=MaskConfig(
                keep_largest_component=_bool(sections["mask"]["keep_largest_component"]),
                connectivity=_choice(sections["mask"]["connectivity"], CONNECTIVITIES),
                removed_fraction_warning=_fraction(sections["mask"]["removed_fraction_warning"]),
            ),
            crop=CropConfig(margin_mm=_non_negative(sections["crop"]["margin_mm"])),
            levels=LevelsConfig(
                lumen_depth_mm=_non_negative(sections["levels"]["lumen_depth_mm"]),
                noise_window_mm=_positive(sections["levels"]["noise_window_mm"]),
                tissue_hu_range=_range(sections["levels"]["tissue_hu_range"]),
                cutoff_fraction=_fraction(sections["levels"]["cutoff_fraction"]),
            ),
            denoise=DenoiseConfig(
                method=_choice(sections["denoise"]["method"], DENOISE_METHODS),
                params=_params(sections["denoise"]["params"]),
            ),
            resample=ResampleConfig(
                spacing_mm=_positive(sections["resample"]["spacing_mm"]),
                image_interpolator=_choice(
                    sections["resample"]["image_interpolator"], IMAGE_INTERPOLATORS
                ),
                mask_threshold=_open_fraction(sections["resample"]["mask_threshold"]),
            ),
        )
        if cfg.intensity.fill_at_or_below >= cfg.intensity.clip_hu[0]:
            raise ConfigError(
                "intensity: fill_at_or_below must be below the low end of clip_hu, "
                "or real values would be marked as no data"
            )
    except ConfigError as err:
        raise ConfigError(f"{source}: {err}") from None
    return cfg


def load_detect_config(path: Path | str = DEFAULT_DETECT_PATH) -> DetectConfig:
    """Read and check a detection config file (YAML)."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return detect_config_from_dict(data, source=str(path))


def detect_config_from_dict(data: Any, source: str = "config") -> DetectConfig:
    """Build a :class:`DetectConfig` from a nested dict, checking every key and value.

    Raises:
        ConfigError: a section or key is missing or unknown, or a value is invalid.
    """
    _check_keys(data, {f.name for f in fields(DetectConfig)}, source)
    ends = data["ends"]
    _check_keys(ends, {f.name for f in fields(EndsConfig)}, f"{source}: ends")
    bone = data["bone_blocker"]
    _check_keys(bone, {f.name for f in fields(BoneBlockerConfig)}, f"{source}: bone_blocker")
    fills = data["fills"]
    _check_keys(fills, {f.name for f in fields(FillsConfig)}, f"{source}: fills")
    kernels = data["kernels"]
    _check_keys(kernels, {f.name for f in fields(KernelsConfig)}, f"{source}: kernels")
    scan = data["wall_scan"]
    _check_keys(scan, {f.name for f in fields(WallScanConfig)}, f"{source}: wall_scan")
    fin = data["finish"]
    _check_keys(fin, {f.name for f in fields(FinishConfig)}, f"{source}: finish")
    two, wave = fills["two_step"], fills["wavefront"]
    _check_keys(two, {f.name for f in fields(TwoStepConfig)}, f"{source}: fills.two_step")
    _check_keys(wave, {f.name for f in fields(WavefrontConfig)}, f"{source}: fills.wavefront")
    try:
        return DetectConfig(
            version=_version(data["version"], minimum=0),
            method=_choice(data["method"], DETECT_METHODS),
            cutoff_fraction=_open_fraction(data["cutoff_fraction"]),
            ends=EndsConfig(
                surface_smoothing_mm=_positive(ends["surface_smoothing_mm"]),
                facing_angle_deg=_acute_angle(ends["facing_angle_deg"]),
                direction_window_mm=_positive(ends["direction_window_mm"]),
                blocked_margin_mm=_non_negative(ends["blocked_margin_mm"]),
                blocked_depth_mm=_positive(ends["blocked_depth_mm"]),
            ),
            bone_blocker=BoneBlockerConfig(
                enabled=_bool(bone["enabled"]),
                shell_level=_positive(bone["shell_level"]),
                close_mm=_non_negative(bone["close_mm"]),
                min_piece_ml=_positive(bone["min_piece_ml"]),
                margin_mm=_non_negative(bone["margin_mm"]),
            ),
            fills=FillsConfig(
                skin_mm=_non_negative(fills["skin_mm"]),
                two_step=TwoStepConfig(
                    leak_check_mm=_positive(two["leak_check_mm"]),
                    leak_rule=_choice(two["leak_rule"], LEAK_RULES),
                    thick_ball_mm=_positive(two["thick_ball_mm"]),
                    whole_ml=_positive(two["whole_ml"]),
                ),
                wavefront=WavefrontConfig(
                    ripple_mm=_positive(wave["ripple_mm"]),
                    balloon_factor=_above_one(wave["balloon_factor"]),
                    balloon_ripples=_version(wave["balloon_ripples"], name="balloon_ripples"),
                    max_width_mm=_positive(wave["max_width_mm"]),
                ),
            ),
            kernels=KernelsConfig(
                radii_mm=_increasing(kernels["radii_mm"]),
                gap_mm=_positive(kernels["gap_mm"]),
                dim_limit=_fraction(kernels["dim_limit"]),
                frangi_threshold=_open_fraction(kernels["frangi_threshold"]),
                oof_threshold=_positive(kernels["oof_threshold"]),
                merge_touching=_bool(kernels["merge_touching"]),
            ),
            wall_scan=WallScanConfig(
                surface_smoothing_mm=_positive(scan["surface_smoothing_mm"]),
                ray_mm=_positive(scan["ray_mm"]),
                tilts_deg=_tilts(scan["tilts_deg"]),
                step_mm=_positive(scan["step_mm"]),
                look_mm=_positive(scan["look_mm"]),
                turn_deg=_acute_angle(scan["turn_deg"]),
            ),
            finish=FinishConfig(
                trace_mm=_positive(fin["trace_mm"]),
                seed_mm=_positive(fin["seed_mm"]),
                min_reach_mm=_non_negative(fin["min_reach_mm"]),
                min_diameter_mm=_non_negative(fin["min_diameter_mm"]),
                min_volume_ul=_non_negative(fin["min_volume_ul"]),
                split_share=_open_fraction(fin["split_share"]),
                section_radius_mm=_positive(fin["section_radius_mm"]),
            ),
        )
    except ConfigError as err:
        raise ConfigError(f"{source}: {err}") from None


def config_hash(cfg: PreprocessConfig | DetectConfig, length: int = 12) -> str:
    """Short SHA-256 of the canonical (sorted-key JSON) form of the config.

    Equal configs give equal hashes, whatever the key order in the file; any
    changed value gives a different hash.
    """
    canonical = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


# --------------------------------------------------------------------------- checks


def _check_keys(data: Any, expected: set[str], where: str) -> None:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping of keys, got {type(data).__name__}")
    unknown = sorted(set(data) - expected)
    missing = sorted(expected - set(data))
    problems = []
    if unknown:
        problems.append(f"unknown keys {unknown}")
    if missing:
        problems.append(f"missing keys {missing}")
    if problems:
        raise ConfigError(f"{where}: " + "; ".join(problems))


def _version(value: Any, minimum: int = 1, name: str = "version") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{name}: expected a whole number of at least {minimum}, got {value!r}")
    return value


def _increasing(value: Any) -> tuple[float, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise ConfigError(f"expected a list of numbers, got {value!r}")
    numbers = tuple(_positive(v) for v in value)
    if list(numbers) != sorted(set(numbers)):
        raise ConfigError(f"expected increasing numbers, got {value!r}")
    return numbers


def _tilts(value: Any) -> tuple[float, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise ConfigError(f"expected a list of angles, got {value!r}")
    tilts = tuple(_non_negative(v) for v in value)
    if list(tilts) != sorted(set(tilts)) or tilts[-1] >= 90:
        raise ConfigError(f"expected increasing angles below 90 degrees, got {value!r}")
    return tilts


def _above_one(value: Any) -> float:
    x = _number(value)
    if x <= 1:
        raise ConfigError(f"expected a number above 1, got {value!r}")
    return x


def _acute_angle(value: Any) -> float:
    x = _number(value)
    if not 0 < x < 90:
        raise ConfigError(f"expected an angle between 0 and 90 degrees, got {value!r}")
    return x


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"expected a number, got {value!r}")
    return float(value)


def _positive(value: Any) -> float:
    x = _number(value)
    if x <= 0:
        raise ConfigError(f"expected a positive number, got {value!r}")
    return x


def _non_negative(value: Any) -> float:
    x = _number(value)
    if x < 0:
        raise ConfigError(f"expected a number >= 0, got {value!r}")
    return x


def _fraction(value: Any) -> float:
    x = _number(value)
    if not 0 <= x <= 1:
        raise ConfigError(f"expected a fraction between 0 and 1, got {value!r}")
    return x


def _open_fraction(value: Any) -> float:
    x = _number(value)
    if not 0 < x < 1:
        raise ConfigError(f"expected a fraction strictly between 0 and 1, got {value!r}")
    return x


def _range(value: Any) -> tuple[float, float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ConfigError(f"expected [low, high], got {value!r}")
    lo, hi = _number(value[0]), _number(value[1])
    if lo >= hi:
        raise ConfigError(f"expected low < high, got {value!r}")
    return lo, hi


def _bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"expected true or false, got {value!r}")
    return value


def _choice(value: Any, allowed: tuple) -> Any:
    if isinstance(value, bool) or value not in allowed:
        raise ConfigError(f"expected one of {list(allowed)}, got {value!r}")
    return value


def _params(value: Any) -> Mapping[str, Any]:
    """Denoising settings keyed by method name, e.g. ``{"gaussian": {"sigma_mm": 0.75}}``.

    Each method's own keys are checked by that method when it runs.
    """
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"denoise params: expected a mapping, got {value!r}")
    unknown = sorted(set(value) - set(DENOISE_METHODS))
    if unknown:
        raise ConfigError(f"denoise params: unknown methods {unknown}")
    for method, settings in value.items():
        if not isinstance(settings, Mapping):
            raise ConfigError(f"denoise params: {method}: expected a mapping, got {settings!r}")
    copied = json.loads(json.dumps(value))  # deep copy, JSON-safe
    return MappingProxyType({m: MappingProxyType(p) for m, p in copied.items()})


def _plain(obj: Any) -> Any:
    """Recursively turn dataclasses, mappings and tuples into dicts and lists."""
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_plain(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- overrides

#: Settings to change, by dotted path, e.g. ``{"kernels.oof_threshold": 0.2}``.
Settings = Mapping[str, Any]


def with_settings[T](cfg: T, settings: Settings) -> T:
    """The same config with some values changed (for tests and comparisons; never the file)."""
    for path, value in settings.items():
        cfg = _changed(cfg, path.split("."), value, path)
    return cfg


def _changed(cfg: Any, keys: list[str], value: Any, path: str) -> Any:
    if not is_dataclass(cfg) or keys[0] not in {f.name for f in fields(cfg)}:
        raise ConfigError(f"unknown setting {path}")
    if len(keys) > 1:
        value = _changed(getattr(cfg, keys[0]), keys[1:], value, path)
    return replace(cfg, **{keys[0]: value})  # type: ignore[type-var]
