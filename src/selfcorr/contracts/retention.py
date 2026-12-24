"""Multi-role retention, review and release authorization (M1; D-149).

One stored artifact (normally an activation index) serves many scientific uses at once. A :class:`RetentionRecord`
lists every retention requirement with its own status. The states are deliberately separate:

1. **active requirements** keep the artifact; satisfying one never satisfies another;
2. **eligible for review** - no requirement is active. This is *only* eligibility for a human/policy review;
3. **review decision** - an explicit ``retain``, ``archive`` or ``release_authorized`` decision with identity,
   policy version and rationale. Completing every requirement never authorizes deletion by itself;
4. **backup / archive evidence** - required where the policy says so. Exact token ids or the theoretical ability to
   replay are *not* a backup of original activations (they are irreplaceable);
5. **deletion outcome** - what actually happened, recorded separately from the authorization.

Records are immutable; a change is a new ``record_version`` that must preserve the earlier requirements, decisions
and outcome (:func:`check_retention_history`). Nothing here deletes, archives or compacts anything (M5/M6).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Optional

from pydantic import Field, StringConstraints, field_validator, model_validator

from ..errors import SchemaError
from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .common import PosStrictInt, RecordProvenance, Sha256Hex

# Extensible purpose vocabulary ("probe_training:P1", "sae_training", "future:<label>"); no new tensor copy per use.
RetentionPurpose = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*(:[A-Za-z0-9_.-]+)?$")]
KNOWN_RETENTION_PURPOSES = (
    "pending_annotation", "pending_quality_control", "eligible_collection_reserve", "probe_training",
    "development_validation", "final_evaluation", "natural_distribution_analysis", "temporal_context",
    "rare_event_analysis", "reproducibility", "sae_training", "future_investigation",
)


def _aware(v: Optional[datetime]) -> Optional[datetime]:
    if v is not None and (v.tzinfo is None or v.utcoffset() is None):
        raise ValueError("timestamps must be timezone-aware")
    return v


class RetentionRequirement(ContractModel):
    requirement_id: str = Field(min_length=1)
    purpose: RetentionPurpose
    research_role: Optional[str] = None
    status: Literal["active", "satisfied", "withdrawn"]
    opened_at: datetime
    closed_at: Optional[datetime] = None
    closure_evidence: Optional[str] = None
    policy_version: str = Field(min_length=1)

    _ts = field_validator("opened_at", "closed_at")(_aware)

    @model_validator(mode="after")
    def _check(self) -> "RetentionRequirement":
        if (self.status == "active") != (self.closed_at is None):
            raise ValueError("an active requirement has no closing time; a closed one has")
        if self.status != "active" and not self.closure_evidence:
            raise ValueError("closing a requirement cites its evidence (e.g. the completed training run)")
        if self.closed_at is not None and self.closed_at < self.opened_at:
            raise ValueError("a requirement cannot close before it opened")
        return self


class BackupEvidence(ContractModel):
    kind: Literal["verified_archive_copy", "verified_backup_copy", "replay_capability", "token_ids_only"]
    location_ref: str = Field(min_length=1)          # provider-independent reference
    copy_sha256: Optional[Sha256Hex] = None
    verified_at: Optional[datetime] = None
    verified_by: Optional[str] = None

    _ts = field_validator("verified_at")(_aware)

    def is_verified_original_copy(self, artifact_sha256: Optional[str], *, at: Optional[datetime] = None,
                                  artifact_location_ref: Optional[str] = None) -> bool:
        """A verified copy of *this* artifact (matching checksum), verified no later than ``at`` and stored somewhere
        other than the artifact itself. Token ids and replay capability never qualify."""
        return (self.kind in ("verified_archive_copy", "verified_backup_copy") and self.verified_at is not None
                and bool(self.verified_by) and artifact_sha256 is not None and self.copy_sha256 == artifact_sha256
                and (at is None or self.verified_at <= at)
                and (artifact_location_ref is None or self.location_ref != artifact_location_ref))


class RetentionDecision(ContractModel):
    decision_id: str = Field(min_length=1)
    kind: Literal["retain", "archive", "release_authorized"]
    decided_by: str = Field(min_length=1)            # explicit identity of the authorizing person or body
    decided_at: datetime
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    backup_evidence: list[BackupEvidence] = []
    # Release decisions say what they release: a working copy (a verified copy remains elsewhere) or the last
    # recoverable copy. Destroying the last recoverable original-activation copy needs a separate owner-approved
    # policy that does not exist; such a release is always rejected for original activations (D-164).
    release_scope: Optional[Literal["working_copy", "last_recoverable_copy"]] = None

    _ts = field_validator("decided_at")(_aware)

    @model_validator(mode="after")
    def _scope(self) -> "RetentionDecision":
        if (self.kind == "release_authorized") != (self.release_scope is not None):
            raise ValueError("a release authorization (only) states its release scope")
        return self


class DeletionOutcome(ContractModel):
    decision_id: str = Field(min_length=1)
    status: Literal["executed", "failed"]
    recorded_at: datetime
    executed_by: str = Field(min_length=1)
    detail: str = ""

    _ts = field_validator("recorded_at")(_aware)


def _applicable_at(r: "RetentionRequirement", t: datetime) -> bool:
    """The requirement existed and was open at time ``t``."""
    return r.opened_at <= t and (r.closed_at is None or r.closed_at > t)


def retention_record_id(artifact_id_: str, record_version: int) -> str:
    return artifact_id("retention_record", {"artifact": artifact_id_, "version": int(record_version)})


@register_record
class RetentionRecord(Record):
    schema_name: Literal["retention_record"] = "retention_record"
    schema_version: Literal[1] = 1

    retention_record_id: str = Field(pattern=r"^ret_[0-9a-f]{24}$")
    artifact_kind: Literal["activation_index", "capture_manifest", "reasoning_trace", "other"]
    artifact_id: str = Field(min_length=1)
    artifact_sha256: Optional[Sha256Hex] = None
    artifact_location_ref: Optional[str] = None      # where this copy lives (provider-independent reference)
    activation_origin: Optional[Literal["original_generation", "replay", "reconstructed", "unknown_historical"]] = None
    record_version: PosStrictInt
    previous_record_id: Optional[str] = Field(default=None, pattern=r"^ret_[0-9a-f]{24}$")
    backup_required_for_release: bool
    requirements: list[RetentionRequirement] = []
    decisions: list[RetentionDecision] = []
    deletion: Optional[DeletionOutcome] = None
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "RetentionRecord":
        if self.retention_record_id != retention_record_id(self.artifact_id, self.record_version):
            raise ValueError("retention_record_id must be derived from the artifact and the record version")
        if (self.record_version == 1) != (self.previous_record_id is None):
            raise ValueError("version 1 has no predecessor; later versions name theirs")
        ids = [r.requirement_id for r in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate requirement id")
        dids = [d.decision_id for d in self.decisions]
        if len(dids) != len(set(dids)):
            raise ValueError("duplicate decision id")
        if [d.decided_at for d in self.decisions] != sorted(d.decided_at for d in self.decisions):
            raise ValueError("decisions are recorded in chronological order (append-only history)")
        if self.activation_origin == "original_generation" and not self.backup_required_for_release:
            raise ValueError("original activations are irreplaceable: release always requires verified backup "
                             "or archive evidence")
        original = self.activation_origin == "original_generation"
        for d in self.decisions:
            verified = [e for e in d.backup_evidence if e.is_verified_original_copy(
                self.artifact_sha256, at=d.decided_at, artifact_location_ref=self.artifact_location_ref)]
            if d.kind == "release_authorized":
                applicable = [r.requirement_id for r in self.requirements if _applicable_at(r, d.decided_at)]
                if applicable:
                    raise ValueError(f"release cannot be authorized while requirements {applicable} are active")
                if original and d.release_scope == "last_recoverable_copy":
                    raise ValueError("destroying the last recoverable original-activation copy has no approved policy")
                if self.backup_required_for_release and not verified:
                    if any(e.kind in ("replay_capability", "token_ids_only") for e in d.backup_evidence):
                        raise ValueError("replay capability or stored token ids are not a backup of original "
                                         "activations")
                    if any(e.verified_at is not None and e.verified_at > d.decided_at for e in d.backup_evidence):
                        raise ValueError("backup verification postdates the authorization that relies on it")
                    raise ValueError("release requires verified backup or archive evidence matching the artifact "
                                     "checksum, verified before the authorization")
            if d.kind == "archive" and not verified:
                raise ValueError("an archive decision records verified archive evidence of this artifact")
        if self.deletion is not None:
            last = self.decisions[-1] if self.decisions else None
            if last is None or last.kind != "release_authorized" or last.decision_id != self.deletion.decision_id:
                raise ValueError("a deletion outcome requires the latest decision to be an explicit release "
                                 "authorization, and must cite it")
            if self.deletion.recorded_at < last.decided_at:
                raise ValueError("deletion cannot precede its authorization")
            if self.authorization_state(at=self.deletion.recorded_at) != "current":
                raise ValueError("the release authorization was stale when the deletion was recorded (a retention "
                                 "requirement was opened or active after it); a new review and authorization are "
                                 "required")
        return self

    def authorization_state(self, *, at: Optional[datetime] = None) -> str:
        """``none`` | ``superseded`` (a later retain/archive decision) | ``stale`` (an obligation opened after the
        authorization, or is active at ``at``) | ``current``. Only a current authorization may be executed."""
        releases = [d for d in self.decisions if d.kind == "release_authorized" and (at is None or d.decided_at <= at)]
        if not releases:
            return "none"
        auth = releases[-1]
        later = [d for d in self.decisions if d.decided_at > auth.decided_at and (at is None or d.decided_at <= at)]
        if later:
            return "superseded"
        for r in self.requirements:
            if r.opened_at > auth.decided_at and (at is None or r.opened_at <= at):
                return "stale"
            if at is not None and _applicable_at(r, at):
                return "stale"
            if at is None and r.status == "active":
                return "stale"
        return "current"

    # -- derived states ----------------------------------------------------------------------------------------
    @property
    def active_requirements(self) -> list[RetentionRequirement]:
        return [r for r in self.requirements if r.status == "active"]

    @property
    def eligible_for_review(self) -> bool:
        """No active requirement remains. This permits a review; it authorizes nothing."""
        return not self.active_requirements

    @property
    def current_decision(self) -> Optional[RetentionDecision]:
        return self.decisions[-1] if self.decisions else None

    @property
    def release_authorized(self) -> bool:
        """A *current* (executable) release authorization. Historical authorizations remain in ``decisions``."""
        return self.authorization_state() == "current"

    @property
    def deleted(self) -> bool:
        return self.deletion is not None and self.deletion.status == "executed"


def check_retention_history(previous: RetentionRecord, current: RetentionRecord) -> None:
    """A new version keeps the artifact, chains to its predecessor and never rewrites history: earlier requirements
    remain (closed ones stay closed), earlier decisions are a prefix of the new ones, an outcome is never removed."""
    if current.artifact_id != previous.artifact_id or current.artifact_kind != previous.artifact_kind:
        raise SchemaError("retention history changes artifact")
    if current.previous_record_id != previous.retention_record_id or current.record_version != \
            previous.record_version + 1:
        raise SchemaError("retention record versions must chain")
    if previous.artifact_sha256 is not None and current.artifact_sha256 != previous.artifact_sha256:
        raise SchemaError("artifact checksum changed between retention versions")
    if previous.activation_origin is not None and current.activation_origin != previous.activation_origin:
        raise SchemaError("activation origin cannot change between retention versions")
    if previous.artifact_location_ref is not None and current.artifact_location_ref != previous.artifact_location_ref:
        raise SchemaError("artifact location cannot change under the same retention record history")
    new = {r.requirement_id: r for r in current.requirements}
    for r in previous.requirements:
        n = new.get(r.requirement_id)
        if n is None:
            raise SchemaError(f"requirement {r.requirement_id} was removed from the history")
        if r.status != "active" and n != r:
            raise SchemaError(f"closed requirement {r.requirement_id} was modified")
        if r.status == "active" and (n.purpose, n.research_role, n.opened_at, n.policy_version) != \
                (r.purpose, r.research_role, r.opened_at, r.policy_version):
            raise SchemaError(f"requirement {r.requirement_id} changed identity or meaning")
    if current.decisions[:len(previous.decisions)] != previous.decisions:
        raise SchemaError("earlier retention decisions were altered or removed")
    if previous.deletion is not None and current.deletion != previous.deletion:
        raise SchemaError("a recorded deletion outcome cannot be changed")
    if current.backup_required_for_release is False and previous.backup_required_for_release:
        raise SchemaError("the backup requirement cannot be relaxed retroactively")
