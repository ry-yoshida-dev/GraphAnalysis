from dataclasses import fields, is_dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import cast

import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from graph_analysis import (
    MethodConfig,
)
from graph_analysis.metrics import CentralityConfig, CentralityMethod, KatzCentrality

from .presets import PRESETS

CONFIG: Traversable = files("graph_analysis") / "config"


def _preset_names(directory: Traversable, prefix: str = "") -> list[str]:
    names: list[str] = []
    for entry in directory.iterdir():
        if entry.is_dir():
            names += _preset_names(entry, f"{prefix}{entry.name}/")
        elif entry.name.endswith(".yaml"):
            names.append(prefix + entry.name.removesuffix(".yaml"))
    return names


def _load(name: str) -> DictConfig:
    section = OmegaConf.create((CONFIG.joinpath(*f"{name}.yaml".split("/"))).read_text())
    assert isinstance(section, DictConfig)
    return section


def _built(kind: type[object], section: DictConfig) -> object:
    settings: object = DataclassInitializer.build(kind, section)
    return cast(object, settings.build()) if isinstance(settings, MethodConfig) else settings


def _missing_keys(settings: object, section: object, path: str) -> list[str]:
    """List the fields of the settings that the section leaves out, recursively."""
    if isinstance(settings, MethodConfig):
        assert isinstance(section, dict)
        parameters = cast("dict[str, object]", section).get("parameters")
        return _missing_keys(cast(object, settings.build()), parameters, f"{path}.parameters")
    if not is_dataclass(settings) or isinstance(settings, type):
        return []
    if not isinstance(section, dict):
        return [path]
    entries = cast("dict[str, object]", section)
    missing: list[str] = []
    for entry in fields(settings):
        if not entry.init:
            continue
        if entry.name not in entries:
            missing.append(f"{path}.{entry.name}")
            continue
        missing += _missing_keys(
            cast(object, getattr(settings, entry.name)), entries[entry.name], f"{path}.{entry.name}"
        )
    return missing


def test_every_preset_is_listed() -> None:
    assert sorted(_preset_names(CONFIG)) == sorted(PRESETS)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_builds_its_settings(name: str) -> None:
    kind, expected = PRESETS[name]
    assert _built(kind, _load(name)) == expected


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_writes_every_parameter(name: str) -> None:
    kind, _ = PRESETS[name]
    section = _load(name)
    settings: object = DataclassInitializer.build(kind, section)
    assert _missing_keys(settings, OmegaConf.to_container(section), name) == []


def test_section_inside_an_application_config() -> None:
    application = OmegaConf.create({"ranking": _load("metrics/centrality/katz")})
    config = DictConfigHandler(application).build_dataclass(CentralityConfig, "ranking")
    assert config.method is CentralityMethod.KATZ
    assert config.build() == KatzCentrality()
