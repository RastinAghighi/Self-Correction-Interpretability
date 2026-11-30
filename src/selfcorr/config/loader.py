"""YAML loading with duplicate-key detection, config-directory discovery and readable validation errors."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, TypeVar, Union

import yaml
from pydantic import BaseModel, ValidationError
from yaml.constructor import ConstructorError
from yaml.resolver import BaseResolver

from ..errors import ConfigError

CONFIG_DIR_ENV = "SELFCORR_CONFIG_DIR"
REQUIRED_SUBDIRS = ("datasets", "models", "profiles", "experiments")

M = TypeVar("M", bound=BaseModel)


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys (PyYAML silently keeps the last one by default)."""


def _construct_unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            hash(key)
        except TypeError:
            raise ConstructorError(None, None, f"unhashable mapping key {key!r}", key_node.start_mark) from None
        if key in mapping:
            raise ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def load_yaml(path: Union[str, Path]) -> dict[str, Any]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if data is None:
        raise ConfigError(f"{path}: file is empty")
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)


def parse_config(path: Union[str, Path], model: type[M]) -> M:
    data = load_yaml(path)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {format_validation_error(exc)}") from exc


def repo_root_from_package() -> Path:
    """Repository root for a source/editable checkout (src/selfcorr/config/loader.py -> repo)."""
    return Path(__file__).resolve().parents[3]


def _is_config_dir(path: Path) -> bool:
    return path.is_dir() and all((path / sub).is_dir() for sub in REQUIRED_SUBDIRS)


def find_config_dir(explicit: Optional[Union[str, Path]] = None) -> Path:
    """Locate the configuration directory.

    Order: explicit argument, ``$SELFCORR_CONFIG_DIR``, the checkout containing this package, then the current
    directory and its parents (a ``configs/`` next to a ``pyproject.toml``).
    """
    if explicit is not None or os.environ.get(CONFIG_DIR_ENV):
        candidate = Path(explicit if explicit is not None else os.environ[CONFIG_DIR_ENV]).expanduser()
        if not _is_config_dir(candidate):
            raise ConfigError(
                f"{candidate} is not a selfcorr configuration directory (needs subdirectories {list(REQUIRED_SUBDIRS)})"
            )
        return candidate.resolve()
    package_configs = repo_root_from_package() / "configs"
    if _is_config_dir(package_configs):
        return package_configs.resolve()
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        if (base / "pyproject.toml").is_file() and _is_config_dir(base / "configs"):
            return (base / "configs").resolve()
    raise ConfigError(
        f"could not locate the configs/ directory; run from the repository checkout or set {CONFIG_DIR_ENV}"
    )
