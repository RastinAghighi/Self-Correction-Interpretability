"""Run manifest: the provenance and plan of one (planned or executed) run."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, field_validator, model_validator

from ..storage.ids import canonical_json
from .base import ContractModel, Record, register_record
from .common import DatasetId, Hex40, Namespace, NonNegStrictInt, RunId, Sha256Hex, StrictBool, portable_relpath


class StageEntry(ContractModel):
    name: str
    roadmap_stage: NonNegStrictInt
    implemented: StrictBool
    status: Literal["pending", "not_implemented", "completed", "failed", "skipped"]


class GateEntry(ContractModel):
    name: str
    status: Literal["pass", "warn", "fail"]
    detail: str


class ModelRef(ContractModel):
    id: str
    role: str
    hf_repo: Optional[str]
    revision: Optional[Hex40]
    tokenizer_revision: Optional[Hex40]


class GitState(ContractModel):
    available: StrictBool
    commit: Optional[Hex40]
    dirty: Optional[StrictBool]
    branch: Optional[str]


@register_record
class RunManifest(Record):
    schema_name: Literal["run_manifest"] = "run_manifest"
    schema_version: Literal[1] = 1

    run_id: RunId
    status: Literal["planned", "running", "completed", "failed", "aborted"]
    dry_run: StrictBool
    mode: Literal["test", "pilot", "full"]
    profile_id: str
    dataset_id: DatasetId
    experiment_id: Optional[str]
    experiment_key: str = Field(min_length=1)
    resume_requested: StrictBool
    created_at: datetime
    package_version: str
    config_digest: Sha256Hex
    config_files: dict[str, Sha256Hex] = Field(min_length=1)
    subject_model: ModelRef
    annotator_model: Optional[ModelRef]
    question_budget: Optional[NonNegStrictInt]
    collection_targets: dict[str, JsonValue]
    stages: list[StageEntry] = Field(min_length=1)
    gates: list[GateEntry]
    artifact_namespace: Namespace
    artifact_root_source: Literal["argument", "environment", "default"]
    run_relpath: str
    git: GitState
    environment: dict[str, JsonValue]
    warnings: list[str] = []

    @field_validator("created_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @field_validator("run_relpath")
    @classmethod
    def _portable(cls, value: str) -> str:
        return portable_relpath(value)

    @model_validator(mode="after")
    def _check(self) -> "RunManifest":
        # Same construction as Registry.config_digest: a manifest whose file list was edited no longer verifies.
        recomputed = hashlib.sha256(canonical_json(dict(self.config_files)).encode("utf-8")).hexdigest()
        if recomputed != self.config_digest:
            raise ValueError("config_digest does not match config_files (manifest altered or inconsistent)")
        if not self.run_id.split("_")[2] == self.config_digest[:8]:
            raise ValueError("run_id does not embed the manifest's config digest prefix")
        if not self.run_relpath.startswith(f"{self.artifact_namespace}/"):
            raise ValueError("run_relpath must live inside the manifest's artifact namespace")
        if self.artifact_namespace != ("test" if self.mode == "test" else "scientific"):
            raise ValueError("test runs write to the test namespace; pilot/full runs to the scientific namespace")
        if self.dry_run and self.status != "planned":
            raise ValueError("a dry-run manifest can only have status 'planned'")
        if self.status in ("running", "completed"):
            if any(g.status == "fail" for g in self.gates):
                raise ValueError("a run with failed safety gates cannot be running or completed")
            if self.artifact_namespace == "scientific" and (self.git.commit is None or self.git.dirty is not False):
                raise ValueError("scientific runs require a clean, committed checkout")
        return self
