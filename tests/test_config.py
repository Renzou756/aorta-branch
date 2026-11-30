"""Tests for the preprocessing config loader and its hash."""

from __future__ import annotations

import copy

import pytest
import yaml

from aorta_branch import config


def default_dict() -> dict:
    with config.DEFAULT_CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_default_config_loads_with_the_locked_values():
    cfg = config.load_config()
    assert cfg.intensity.fill_at_or_below == -1500
    assert cfg.intensity.clip_hu == (-1024, 3071)
    assert cfg.mask.connectivity == 26
    assert cfg.crop.margin_mm == 35.0
    assert cfg.version == 1
    assert cfg.denoise.method == "anisotropic_diffusion"
    assert dict(cfg.denoise.params["anisotropic_diffusion"]) == {
        "sigma_mm": 1.5,
        "conductance": 0.5,
    }
    assert cfg.resample.spacing_mm == 0.75
    assert cfg.resample.mask_threshold == 0.5


def test_unknown_key_is_rejected():
    data = default_dict()
    data["crop"]["margn_mm"] = 10.0  # a typo must not pass silently
    with pytest.raises(config.ConfigError, match="unknown keys"):
        config.config_from_dict(data)


@pytest.mark.parametrize("value", [0, 1.5, "1", True])
def test_bad_version_is_rejected(value):
    data = default_dict()
    data["version"] = value
    with pytest.raises(config.ConfigError, match="version"):
        config.config_from_dict(data)


def test_missing_version_is_rejected():
    data = default_dict()
    del data["version"]
    with pytest.raises(config.ConfigError, match="missing keys"):
        config.config_from_dict(data)


def test_unknown_section_is_rejected():
    data = default_dict()
    data["extra"] = {}
    with pytest.raises(config.ConfigError, match="unknown keys"):
        config.config_from_dict(data)


def test_missing_key_is_rejected():
    data = default_dict()
    del data["resample"]["spacing_mm"]
    with pytest.raises(config.ConfigError, match="missing keys"):
        config.config_from_dict(data)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("resample", "spacing_mm", 0),
        ("resample", "image_interpolator", "bspline"),
        ("mask", "connectivity", 8),
        ("intensity", "clip_hu", [100, -100]),
        ("denoise", "method", "median"),
        ("levels", "cutoff_fraction", 1.5),
        ("intensity", "fill_at_or_below", -1024),  # would mark real values as no data
    ],
)
def test_invalid_values_are_rejected(section, key, value):
    data = default_dict()
    data[section][key] = value
    with pytest.raises(config.ConfigError):
        config.config_from_dict(data)


def test_config_is_frozen():
    cfg = config.load_config()
    with pytest.raises(AttributeError):
        cfg.crop.margin_mm = 10.0  # type: ignore[misc]


def test_hash_is_stable_and_ignores_key_order():
    data = default_dict()
    reordered = {
        k: dict(reversed(list(v.items()))) if isinstance(v, dict) else v
        for k, v in reversed(list(data.items()))
    }
    a = config.config_from_dict(data)
    b = config.config_from_dict(copy.deepcopy(reordered))
    assert config.config_hash(a) == config.config_hash(b) == config.load_config().hash
    assert len(a.hash) == 12


def test_hash_changes_when_a_value_changes():
    data = default_dict()
    before = config.config_from_dict(data).hash
    data["crop"]["margin_mm"] = 30.0
    assert config.config_from_dict(data).hash != before


def test_denoise_params_for_an_unknown_method_are_rejected():
    data = default_dict()
    data["denoise"]["params"]["median"] = {"radius_mm": 1.0}
    with pytest.raises(config.ConfigError, match="unknown methods"):
        config.config_from_dict(data)


def test_denoise_params_are_read_only():
    cfg = config.load_config()
    with pytest.raises(TypeError):
        cfg.denoise.params["gaussian"]["sigma_mm"] = 2.0  # type: ignore[index]
