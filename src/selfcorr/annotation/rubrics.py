"""Rubric version registry (Stage 5C, D-122): ``configs/annotation/rubrics.yaml``.

Each rubric version names its document and the SHA-256 of its LF-normalized text. :func:`verify_rubric` refuses a
document whose text no longer matches, so a rubric cannot change silently; a change needs a new version. Frozen
judge manifests record ``rubric_version`` + ``rubric_sha256``, and :func:`check_acceptance_rubric` refuses
acceptance annotations made under any other rubric.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Optional

import yaml

from ..config.loader import find_config_dir
from ..errors import ConfigError, SchemaError


class RubricDriftError(SchemaError):
    """A rubric document changed without a new version, or annotations use another rubric than the frozen one."""


def rubric_text_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_registry(path: Optional[Path] = None) -> dict:
    path = Path(path) if path else find_config_dir() / "annotation" / "rubrics.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ConfigError(f"{path}: schema_version must be 1")
    return data["rubrics"]


def repo_root_for(config_dir: Optional[Path] = None) -> Path:
    return Path(config_dir or find_config_dir()).parent


def verify_rubric(version: str, *, registry: Optional[dict] = None, root: Optional[Path] = None) -> str:
    """Return the verified SHA-256 of ``version``'s document."""
    reg = registry or load_registry()
    if version not in reg:
        raise RubricDriftError(f"unknown rubric version {version!r}; known {sorted(reg)}")
    entry = reg[version]
    path = (root or repo_root_for()) / entry["file"]
    actual = rubric_text_sha256(path)
    if actual != entry["sha256"]:
        raise RubricDriftError(f"{entry['file']} changed (sha256 {actual}) without a new rubric version")
    return actual


def check_acceptance_rubric(frozen_version: str, frozen_sha256: str, annotation_rubric_versions: Iterable[str], *,
                            registry: Optional[dict] = None, root: Optional[Path] = None) -> None:
    if verify_rubric(frozen_version, registry=registry, root=root) != frozen_sha256:
        raise RubricDriftError(f"rubric {frozen_version} differs from the frozen text")
    other = sorted(set(annotation_rubric_versions) - {frozen_version})
    if other:
        raise RubricDriftError(f"acceptance annotations use rubric(s) {other}, not the frozen {frozen_version}")
