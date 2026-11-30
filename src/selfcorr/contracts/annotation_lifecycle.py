"""Evaluation lifecycle partitions and frozen judge configurations (Stage 5C, D-120, D-123).

:class:`EvaluationPartition` assigns every evaluation item (natural trace, intervention trace or external record)
to exactly one lifecycle role, keyed by problem group, and keeps its selection history. Problem groups never span
roles. Protected-benchmark items are ``excluded`` unless a separately reported ``protected_diagnostic`` has been
explicitly authorized *after* a judge configuration was frozen.

:class:`FreezeManifest` pins everything an independent acceptance run depends on (judge, revision, prompt, rubric
text hash, strategy, reference condition, inference settings, evaluation criteria, acceptance thresholds,
escalation policy). Its hash is recomputed and compared before acceptance or diagnostic use.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, field_validator, model_validator

from .base import ContractModel, Record, register_record
from .common import RecordProvenance, Sha256Hex
from .reasoning_source import SourceKind

LifecycleRole = Literal[
    "calibration", "prompt_development", "judge_development", "judge_selection", "threshold_tuning",
    "independent_acceptance", "rare_event_challenge", "protected_diagnostic", "excluded",
]
DEVELOPMENT_ROLES = frozenset({"calibration", "prompt_development", "judge_development", "judge_selection",
                               "threshold_tuning"})
GroupKeySource = Literal["global_dedup", "exact_normalized"]


def _aware(v: Optional[datetime]) -> Optional[datetime]:
    if v is not None and (v.tzinfo is None or v.utcoffset() is None):
        raise ValueError("timestamps must be timezone-aware")
    return v


class SelectionEvent(ContractModel):
    step: Literal["screening", "sampling", "assignment", "role_assignment", "external_roles", "authorization"]
    reference: str = Field(min_length=1)          # sample_id / plan_id / policy id / manifest id
    detail: str = ""


class PartitionEntry(ContractModel):
    item_id: str = Field(min_length=1)
    source_kind: SourceKind
    source_ids: dict[str, str] = {}               # e.g. {"trace_id": ...} or {"resource": ..., "source_record_id": ...}
    problem_group: str = Field(min_length=1)
    group_key_source: GroupKeySource
    duplicate_group_id: Optional[str] = None
    role: LifecycleRole
    protected: bool = False
    protected_sources: list[str] = []
    selection_history: list[SelectionEvent] = []


class DiagnosticAuthorization(ContractModel):
    authorized_by: str = Field(min_length=1)
    freeze_manifest_id: str = Field(pattern=r"^frz_[0-9a-f]{24}$")
    authorized_at: datetime
    note: str = Field(min_length=1)

    @field_validator("authorized_at")
    @classmethod
    def _ts(cls, v: datetime) -> datetime:
        return _aware(v)  # type: ignore[return-value]


@register_record
class EvaluationPartition(Record):
    schema_name: Literal["evaluation_partition"] = "evaluation_partition"
    schema_version: Literal[1] = 1

    partition_id: str = Field(min_length=1)
    entries: list[PartitionEntry]
    near_duplicate_protection: Literal["pending_global_dedup", "final_dedup_release"]
    dedup_release_id: Optional[str] = None
    protected_diagnostic: Optional[DiagnosticAuthorization] = None   # disabled unless explicitly authorized
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "EvaluationPartition":
        if (self.near_duplicate_protection == "final_dedup_release") != (self.dedup_release_id is not None):
            raise ValueError("a final dedup release is named exactly when near-duplicate protection is final")
        ids = [e.item_id for e in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("an item appears twice in the partition")
        roles_by_group: dict[str, set[str]] = {}
        for e in self.entries:
            if e.role != "excluded":
                roles_by_group.setdefault(e.problem_group, set()).add(e.role)
            if e.protected and e.role not in ("excluded", "protected_diagnostic"):
                raise ValueError(f"{e.item_id}: protected-benchmark items may only be excluded or diagnostic")
            if e.role == "protected_diagnostic" and not e.protected:
                raise ValueError(f"{e.item_id}: only protected-overlap items belong to the protected diagnostic")
            if e.group_key_source == "global_dedup" and e.duplicate_group_id is None:
                raise ValueError(f"{e.item_id}: a global-dedup group key needs its duplicate_group_id")
        spanning = {g: sorted(r) for g, r in roles_by_group.items() if len(r) > 1}
        if spanning:
            raise ValueError(f"problem groups span lifecycle roles: {dict(list(spanning.items())[:3])}")
        if any(e.role == "protected_diagnostic" for e in self.entries) and self.protected_diagnostic is None:
            raise ValueError("protected diagnostic items need an explicit authorization (disabled by default)")
        return self

    def role_of(self, item_id: str) -> str:
        for e in self.entries:
            if e.item_id == item_id:
                return e.role
        raise KeyError(item_id)

    def ids(self, role: str) -> list[str]:
        return [e.item_id for e in self.entries if e.role == role]


class FrozenJudge(ContractModel):
    architecture: Literal["unified", "verifier_plus_behavior", "multi_stage"]
    components: list[dict[str, JsonValue]] = Field(min_length=1)   # CandidateJudgeSpec dumps, in stage order


class FreezeComponents(ContractModel):
    judge: FrozenJudge
    prompt_template_id: str = Field(min_length=1)
    prompt_template_sha256: Sha256Hex
    rubric_version: str = Field(min_length=1)
    rubric_sha256: Sha256Hex
    strategy: Literal["full_trace", "contextual_segmented", "hybrid"]
    reference_condition: Literal["reference_free", "answer_guided", "solution_guided"]
    inference: dict[str, JsonValue]
    evaluation_config_digest: Sha256Hex
    acceptance_thresholds: dict[str, float] = Field(min_length=1)
    escalation_policy_digest: Sha256Hex
    selected_on: list[str] = Field(min_length=1)     # roles / partition ids used for selection (development only)

    @model_validator(mode="after")
    def _check(self) -> "FreezeComponents":
        if any(r in ("independent_acceptance", "protected_diagnostic", "rare_event_challenge") for r in self.selected_on):
            raise ValueError("a judge configuration cannot be selected on acceptance or diagnostic data")
        for comp in self.judge.components:
            if comp.get("backend_kind") == "local_inference" and not comp.get("model_revision"):
                raise ValueError("frozen open-weight judges need a pinned model_revision")
        return self

    def digest(self) -> str:
        from ..storage.ids import content_digest

        return content_digest(self.model_dump(mode="json"))


@register_record
class FreezeManifest(Record):
    schema_name: Literal["judge_freeze_manifest"] = "judge_freeze_manifest"
    schema_version: Literal[1] = 1

    manifest_id: str = Field(pattern=r"^frz_[0-9a-f]{24}$")
    components: FreezeComponents
    frozen_at: datetime
    provenance: RecordProvenance

    @field_validator("frozen_at")
    @classmethod
    def _ts(cls, v: datetime) -> datetime:
        return _aware(v)  # type: ignore[return-value]

    @model_validator(mode="after")
    def _check(self) -> "FreezeManifest":
        expected = "frz_" + self.components.digest()[:24]
        if self.manifest_id != expected:
            raise ValueError(f"manifest_id does not match the frozen components (expected {expected})")
        return self
