"""Coordinate-scoped retention obligations, copy verification evidence, verified subsets and dry-run retention plans
(M6-D10; D-255, D-262; refines D-149, D-164, D-227).

These records extend - never replace - the artifact-level :class:`~selfcorr.contracts.retention.RetentionRecord`:

* a :class:`RetentionObligationEvent` opens or closes ONE obligation over an exact coordinate scope (layers x
  positions) of one stored original-activation artifact; obligations are independent (closing one never closes
  another); history is append-only (a close event cites its reason and evidence, and nothing is rewritten);
* a :class:`CopyVerificationRecord` is point-in-time evidence that a copy was freshly read and verified;
* an :class:`ActivationSubsetRecord` describes a verified subset copy: exact parent provenance, explicit coverage and
  ``is_full_backup = False`` (a subset never satisfies a full-backup requirement);
* a :class:`RetentionPlan` is a DRY RUN: what would be retained, what would need a new copy, which shards are
  shared, what might be reclaimable. ``execution`` is always ``unavailable``: M6 performs no deletion of original
  activations, whatever authorization is supplied.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, field_validator, model_validator

from ..storage.ids import artifact_id, content_digest
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, Sha256Hex
from .positions import PositionSet

OBLIGATION_PURPOSES = ("pending_annotation", "pending_quality_control", "unresolved_candidate",
                       "selected_population", "classifier_corpus", "temporal_window", "sae_reservoir",
                       "research_core", "audit", "future_development")
ObligationPurpose = Literal["pending_annotation", "pending_quality_control", "unresolved_candidate",
                            "selected_population", "classifier_corpus", "temporal_window", "sae_reservoir",
                            "research_core", "audit", "future_development"]


def _aware(v: Optional[datetime]) -> Optional[datetime]:
    if v is not None and (v.tzinfo is None or v.utcoffset() is None):
        raise ValueError("timestamps must be timezone-aware")
    return v


class LayerScope(ContractModel):
    layer: NonNegStrictInt
    positions: PositionSet                     # full-sequence logical positions of the stored artifact


def scope_digest(scope: list[LayerScope]) -> str:
    return content_digest([{"layer": s.layer, "ranges": [list(r) for r in s.positions.ranges]}
                           for s in sorted(scope, key=lambda s: s.layer)])


def obligation_id(capture_manifest_id: str, logical_content_sha256: str, purpose: str, reference: str,
                  scope: list[LayerScope], policy: str) -> str:
    return artifact_id("retention_obligation", {"artifact": capture_manifest_id, "content": logical_content_sha256,
                                                "purpose": purpose, "reference": reference,
                                                "scope": scope_digest(scope), "policy": policy})


@register_record
class RetentionObligationEvent(Record):
    schema_name: Literal["retention_obligation_event"] = "retention_obligation_event"
    schema_version: Literal[1] = 1

    event: Literal["open", "close"]
    obligation_id: str = Field(pattern=r"^robl_[0-9a-f]{24}$")
    capture_manifest_id: str = Field(pattern=r"^cap_[0-9a-f]{24}$")
    logical_content_sha256: Sha256Hex
    purpose: ObligationPurpose
    reference: str = Field(min_length=1)       # population / reservoir / round / review id that creates it
    scope: list[LayerScope] = Field(min_length=1)
    all_layers_and_positions: bool = False     # scope covers every stored coordinate (e.g. pending annotation)
    at: datetime
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    closure_reason: Optional[str] = None
    closure_evidence: Optional[str] = None

    _ts = field_validator("at")(_aware)

    @model_validator(mode="after")
    def _check(self) -> "RetentionObligationEvent":
        layers = [s.layer for s in self.scope]
        if len(layers) != len(set(layers)):
            raise ValueError("each layer appears once in a scope")
        if self.obligation_id != obligation_id(self.capture_manifest_id, self.logical_content_sha256, self.purpose,
                                               self.reference, self.scope,
                                               f"{self.policy_id}/{self.policy_version}"):
            raise ValueError("obligation_id is derived from artifact, purpose, reference, scope and policy")
        if (self.event == "close") != (self.closure_reason is not None and self.closure_evidence is not None):
            raise ValueError("a close event (only) states its reason and evidence")
        return self


class LayerVerification(ContractModel):
    layer: NonNegStrictInt
    stored: PositionSet
    content_sha256: Optional[Sha256Hex] = None
    blocks: NonNegStrictInt


def copy_verification_id(data: dict) -> str:
    payload = {k: (v.isoformat() if isinstance(v, datetime) else
                   [x.model_dump(mode="json") for x in v] if k == "layers" else v) for k, v in data.items()}
    return artifact_id("copy_verification", payload)


@register_record
class CopyVerificationRecord(Record):
    schema_name: Literal["copy_verification"] = "copy_verification"
    schema_version: Literal[1] = 1

    verification_id: str = Field(pattern=r"^cverif_[0-9a-f]{24}$")
    method: str = Field(min_length=1)
    store_id: str = Field(min_length=1)
    store_role: str = Field(min_length=1)
    failure_domain: Optional[str] = None       # as declared by the store, never inferred
    capture_manifest_id: str = Field(pattern=r"^cap_[0-9a-f]{24}$")
    storage_record_id: str = Field(pattern=r"^astor_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    logical_content_sha256: Sha256Hex
    representation: str
    source_record_id: Optional[str] = None
    layers: list[LayerVerification]
    blocks_verified: NonNegStrictInt
    physical_bytes_read: NonNegStrictInt
    peak_payload_bytes: NonNegStrictInt
    shards: list[str]
    same_physical_files_as_source: bool
    compared_with_source_record: bool
    # M6.1 (D-269): independence from the source is established explicitly, never inferred from an omitted check
    source_independence: Literal["checked_distinct", "same_files", "not_checked"] = "not_checked"
    policy_state_sha256: Optional[Sha256Hex] = None
    verified_at: datetime
    verified_by: str = Field(min_length=1)
    validity: Literal["point_in_time"] = "point_in_time"

    _ts = field_validator("verified_at")(_aware)

    @model_validator(mode="after")
    def _check(self) -> "CopyVerificationRecord":
        data = {k: getattr(self, k) for k in type(self).model_fields
                if k not in ("verification_id", "schema_name", "schema_version", "validity")}
        if self.verification_id != copy_verification_id(data):
            raise ValueError("verification_id is derived from the complete verification content")
        if (self.source_independence == "same_files") != self.same_physical_files_as_source:
            raise ValueError("source_independence and same_physical_files_as_source disagree")
        return self

    def stored_positions(self, layer: int) -> PositionSet:
        return next((x.stored for x in self.layers if x.layer == layer), PositionSet.empty())

    @property
    def is_full_copy_evidence(self) -> bool:
        return self.representation in ("original_write", "verified_copy", "repack")


@register_record
class ActivationSubsetRecord(Record):
    schema_name: Literal["activation_subset"] = "activation_subset"
    schema_version: Literal[1] = 1

    subset_id: str = Field(pattern=r"^asub_[0-9a-f]{24}$")
    parent_store_id: str = Field(min_length=1)
    parent_storage_record_id: str = Field(pattern=r"^astor_[0-9a-f]{24}$")
    capture_manifest_id: str = Field(pattern=r"^cap_[0-9a-f]{24}$")
    parent_logical_content_sha256: Sha256Hex
    subset_store_id: str = Field(min_length=1)
    subset_storage_record_id: str = Field(pattern=r"^astor_[0-9a-f]{24}$")
    subset_logical_content_sha256: Sha256Hex
    scope: list[LayerScope] = Field(min_length=1)
    verification_id: str = Field(pattern=r"^cverif_[0-9a-f]{24}$")
    source_rows_verified: NonNegStrictInt
    is_full_backup: Literal[False] = False
    plan_id: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "ActivationSubsetRecord":
        if self.subset_id != artifact_id("activation_subset", {
                "parent": self.parent_storage_record_id, "content": self.parent_logical_content_sha256,
                "scope": scope_digest(self.scope), "store": self.subset_store_id}):
            raise ValueError("subset_id is derived from parent, scope and destination store")
        if self.subset_logical_content_sha256 == self.parent_logical_content_sha256:
            raise ValueError("a subset with the parent's full logical content is a copy, not a subset")
        return self


class ShardDisposition(ContractModel):
    shard_id: str
    store_id: str
    bytes: NonNegStrictInt
    traces: list[str]
    classification: Literal["fully_unobligated", "contains_obligated_coordinates", "contains_unresolved_data",
                            "contains_protected_artifact", "unknown"]


class ArtifactPlan(ContractModel):
    capture_manifest_id: str
    trace_id: Optional[str] = None
    logical_content_sha256: Sha256Hex
    stored_coordinates: NonNegStrictInt
    retained_coordinates: NonNegStrictInt
    unobligated_coordinates: NonNegStrictInt
    active_obligations: list[str]
    protections: list[str]                          # reasons nothing may be released
    verified_full_copies: list[str]                 # verification ids of OTHER verified full copies
    release_class: Literal["none", "redundant_copy_candidate", "last_recoverable_copy_review_candidate"]
    required_new_copy: Optional[list[LayerScope]] = None   # subset to preserve before any release of the rest
    required_new_copy_bytes_estimate: Optional[int] = None
    details: dict[str, JsonValue] = {}              # M6.1: rejected verifications, durable subset, shards, record


@register_record
class RetentionPlan(Record):
    schema_name: Literal["retention_plan"] = "retention_plan"
    schema_version: Literal[1] = 1

    plan_id: str = Field(pattern=r"^rplan_[0-9a-f]{24}$")
    created_at: datetime
    policy_state_sha256: Sha256Hex                  # digest of every obligation event considered
    artifacts: list[ArtifactPlan]
    shards: list[ShardDisposition]
    temporary_storage_bytes_estimate: NonNegStrictInt
    potential_reclaimable_bytes_estimate: NonNegStrictInt
    estimates_note: str = ("estimates are arithmetic over recorded block sizes; nothing was measured on a real "
                           "provider and nothing is reclaimed")
    execution: Literal["unavailable"] = "unavailable"
    notes: list[str] = []

    _ts = field_validator("created_at")(_aware)


@register_record
class ReleaseSimulation(Record):
    """Non-destructive evaluation of a proposed release (M6: always ends without execution)."""

    schema_name: Literal["release_simulation"] = "release_simulation"
    schema_version: Literal[1] = 1

    plan_id: str = Field(pattern=r"^rplan_[0-9a-f]{24}$")
    capture_manifest_id: str
    requested_scope: Literal["working_copy", "last_recoverable_copy"]
    eligible_for_owner_review: bool
    denial_reasons: list[str]
    executed: Literal[False] = False
    details: dict[str, JsonValue] = {}
