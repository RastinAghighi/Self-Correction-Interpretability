"""Loader for ``configs/annotation/human_validation.yaml`` (Stage 5B)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
from pydantic import ValidationError

from ..config.loader import find_config_dir
from ..errors import ConfigError
from .external.roles import RolePolicy
from .human.assignment import AssignmentConfig, PurposeSpec, participants
from .human.tasks import TaskConfig
from .screening import ScreeningConfig


@dataclass(frozen=True)
class HumanValidationConfig:
    rubric_version: str
    assignment: AssignmentConfig
    task: TaskConfig
    screening: ScreeningConfig
    sampling: dict
    roles: RolePolicy


def load_human_validation_config(path: Optional[Path] = None) -> HumanValidationConfig:
    path = Path(path) if path else find_config_dir() / "annotation" / "human_validation.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ConfigError(f"{path}: schema_version must be 1")
    try:
        a = data["assignment"]
        rubric = data["rubric_version"]
        assignment = AssignmentConfig(
            participants=participants(int(a["participants"])), seed=a["seed"], rubric_version=rubric,
            planning_budget_per_participant=a.get("planning_budget_per_participant"),
            purposes={k: PurposeSpec(**v) for k, v in a["purposes"].items()})
        return HumanValidationConfig(
            rubric_version=rubric, assignment=assignment,
            task=TaskConfig(rubric_version=rubric, reference_condition=data["task"]["reference_condition"]),
            screening=ScreeningConfig(**data["screening"]), sampling=dict(data["sampling"]),
            roles=RolePolicy(**data["external_roles"]))
    except (KeyError, TypeError, ValidationError) as exc:
        raise ConfigError(f"{path}: invalid human-validation configuration: {exc}") from exc
