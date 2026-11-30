"""Role separation for external annotation records (D-112): calibration, judge development and independent
evaluation are *problem-group disjoint*, and protected evaluation data is restricted.

Rules, applied per problem group (normalized-problem hash, shared across resources, so the same MATH problem in
PRM800K and ProcessBench lands in one role):

1. A group is *protected* when any of its records declares a protected source split
   (``declared_protected_overlap``) or its key is in the caller's protected problem keys (from the protected
   evaluation datasets). Policy ``exclude`` drops such groups; ``independent_evaluation_only`` allows them only
   in independent evaluation (never in calibration or judge development).
2. Otherwise a resource reservation applies (ProcessBench -> independent evaluation). Conflicting reservations
   exclude the group.
3. Otherwise the group's role comes from a salted hash and the configured fractions (deterministic).
4. Per record: a domain outside ``allowed_domains`` is excluded; calibration examples must be human-annotated
   when ``calibration_requires_human`` is set (automatic ones are excluded, not moved).

Overlap with discovery problems is reported, not hidden. Exact normalized matches only: near-duplicates need the
global deduplication run (not executed in Stage 5B).
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Literal, Optional, Sequence

from pydantic import Field, model_validator

from ...contracts.base import ContractModel
from ...contracts.external_annotation import ExternalAnnotationRecord
from ...errors import LeakageError
from ...storage.ids import content_digest

Role = Literal["calibration", "judge_development", "independent_evaluation", "excluded"]
ActiveRole = Literal["calibration", "judge_development", "independent_evaluation"]
DEVELOPMENT_ROLES = frozenset({"calibration", "judge_development"})


class RolePolicy(ContractModel):
    policy_id: str = Field(min_length=1)
    salt: str = Field(min_length=1)
    fractions: dict[ActiveRole, float]
    reserved: dict[str, ActiveRole] = {}
    protected_overlap: Literal["exclude", "independent_evaluation_only"]
    allowed_domains: Optional[list[str]] = None
    calibration_requires_human: bool = True

    @model_validator(mode="after")
    def _check(self) -> "RolePolicy":
        if any(v < 0 for v in self.fractions.values()) or abs(sum(self.fractions.values()) - 1.0) > 1e-9:
            raise ValueError("role fractions must be non-negative and sum to 1")
        return self

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


class RoleEntry(ContractModel):
    external_record_id: str
    resource: str
    problem_group_key: str
    role: Role
    reasons: list[str] = []


class RolePartition(ContractModel):
    policy_id: str
    policy_digest: str
    entries: list[RoleEntry]

    def role_of(self, external_record_id: str) -> str:
        for e in self.entries:
            if e.external_record_id == external_record_id:
                return e.role
        raise KeyError(external_record_id)

    def ids(self, role: str) -> list[str]:
        return [e.external_record_id for e in self.entries if e.role == role]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.entries:
            out[e.role] = out.get(e.role, 0) + 1
        return out


def _hashed_role(policy: RolePolicy, key: str) -> str:
    x = int(hashlib.sha256(f"{policy.salt}|{key}".encode()).hexdigest()[:15], 16) / float(16 ** 15)
    acc = 0.0
    for role in ("calibration", "judge_development", "independent_evaluation"):
        acc += policy.fractions.get(role, 0.0)  # type: ignore[arg-type]
        if x < acc:
            return role
    return "independent_evaluation"


def assign_roles(records: Sequence[ExternalAnnotationRecord], policy: RolePolicy, *,
                 protected_group_keys: Iterable[str] = (), discovery_group_keys: Iterable[str] = ()) -> RolePartition:
    protected_keys, discovery_keys = set(protected_group_keys), set(discovery_group_keys)
    groups: dict[str, list[ExternalAnnotationRecord]] = {}
    for r in records:
        groups.setdefault(r.problem_group_key, []).append(r)
    entries = []
    for key in sorted(groups):
        members = groups[key]
        declared = sorted({d for r in members for d in r.declared_protected_overlap})
        protected = bool(declared) or key in protected_keys
        reasons = []
        if declared:
            reasons.append("declared_protected_source:" + ",".join(declared))
        if key in protected_keys:
            reasons.append("matches_protected_problem")
        reserved = {policy.reserved[r.source.resource] for r in members if r.source.resource in policy.reserved}
        if protected:
            role = "excluded" if policy.protected_overlap == "exclude" else "independent_evaluation"
            if role == "independent_evaluation" and reserved - {"independent_evaluation"}:
                role, reasons = "excluded", reasons + ["protected group reserved for development"]
        elif len(reserved) > 1:
            role, reasons = "excluded", reasons + [f"conflicting reservations {sorted(reserved)}"]
        elif reserved:
            role, reasons = next(iter(reserved)), reasons + ["resource_reservation"]
        else:
            role, reasons = _hashed_role(policy, key), reasons + ["salted_group_hash"]
        if key in discovery_keys:
            reasons.append("overlaps_discovery_problem")
        for r in members:
            rrole, rreasons = role, list(reasons)
            if policy.allowed_domains is not None and r.domain not in policy.allowed_domains:
                rrole, rreasons = "excluded", rreasons + [f"domain {r.domain!r} not allowed"]
            elif rrole == "calibration" and policy.calibration_requires_human and r.annotation_method != "human":
                rrole, rreasons = "excluded", rreasons + ["calibration requires human annotation"]
            entries.append(RoleEntry(external_record_id=r.external_record_id, resource=r.source.resource,
                                     problem_group_key=key, role=rrole, reasons=rreasons))
    partition = RolePartition(policy_id=policy.policy_id, policy_digest=policy.digest(), entries=entries)
    check_role_isolation(partition, protected_group_keys=protected_keys, records=records, policy=policy)
    return partition


def check_role_isolation(partition: RolePartition, *, protected_group_keys: Iterable[str] = (),
                         records: Sequence[ExternalAnnotationRecord] = (), policy: Optional[RolePolicy] = None) -> None:
    """Raise :class:`LeakageError` if a problem group spans active roles or protected data reaches development."""
    by_group: dict[str, set[str]] = {}
    for e in partition.entries:
        if e.role != "excluded":
            by_group.setdefault(e.problem_group_key, set()).add(e.role)
    spanning = {k: sorted(v) for k, v in by_group.items() if len(v) > 1}
    if spanning:
        raise LeakageError(f"problem groups span roles: {dict(list(spanning.items())[:3])}")
    protected = set(protected_group_keys) | {r.problem_group_key for r in records if r.declared_protected_overlap}
    bad = [e.external_record_id for e in partition.entries if e.problem_group_key in protected and e.role in DEVELOPMENT_ROLES]
    if bad:
        raise LeakageError(f"protected evaluation problems assigned to development roles: {bad[:3]}")
    if policy is not None and policy.protected_overlap == "exclude":
        bad = [e.external_record_id for e in partition.entries if e.problem_group_key in protected and e.role != "excluded"]
        if bad:
            raise LeakageError(f"protected problems not excluded under policy 'exclude': {bad[:3]}")


def require_role(partition: RolePartition, record_ids: Iterable[str], allowed: Iterable[str], use: str) -> None:
    """Gate a use (few-shot examples, prompt development, acceptance testing) on the records' roles."""
    allowed = set(allowed)
    bad = [(i, partition.role_of(i)) for i in record_ids if partition.role_of(i) not in allowed]
    if bad:
        raise LeakageError(f"{use} may only use roles {sorted(allowed)}; refused {bad[:3]}")


def require_development_use(partition: RolePartition, record_ids: Iterable[str], use: str = "judge development") -> None:
    require_role(partition, record_ids, DEVELOPMENT_ROLES, use)


def require_independent_evaluation(partition: RolePartition, record_ids: Iterable[str]) -> None:
    require_role(partition, record_ids, {"independent_evaluation"}, "independent evaluation")
