"""Collection protocols and assignments from the validated master pool (M3; D-138, D-139, D-141, D-183, D-187).

The revised pipeline never reads a cleaned dataset, a dataset split or an experiment key. Natural-generation work is
identified by a :class:`CollectionProtocol` (one bound master-pool release and role manifest, one generation policy,
one seed policy) and one :class:`~selfcorr.contracts.collection.CollectionAssignment` per canonical question, built
only from a :class:`~selfcorr.roles.access.ValidatedMasterPool`.

* exactly one assignment per (protocol, canonical question): a question serving the compatible training and
  natural-training-reservoir roles gets ONE assignment whose ``covered_roles`` lists both (D-138);
* protected, excluded and ineligible questions are never assigned (the pool views already refuse them; checked again);
* every assignment is re-checked against the pool views and :func:`check_protocol_release_binding` is called whenever
  assignments are created or loaded (D-183): a protocol never continues on another release;
* candidate order is predetermined by a seeded, outcome-blind permutation fixed before generation (its digest is
  recorded); the scientific ordering/stratification policy is M6 and not decided here.
"""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, Literal, Optional, Sequence

from pydantic import Field, model_serializer, model_validator

from ..contracts.base import ContractModel
from ..contracts.collection import (CandidateOrdering, CollectionAssignment, CollectionRound, GenerationPolicyRef,
                                    check_protocol_release_binding, check_single_accepted_generation,
                                    collection_assignment_id)
from ..contracts.common import RecordProvenance
from ..contracts.purpose import POPULATION_ORIGINS, ExecutionIdentity, omit_unset_execution
from ..contracts.roles import RESEARCH_ROLES, roles_compatible
from ..errors import SchemaError
from ..storage.ids import content_digest
from .sampling import SeedPolicy

# Roles that receive natural collection (D-139). Protected-external and excluded questions never do.
NATURAL_COLLECTION_ROLES = tuple(sorted(set(RESEARCH_ROLES) - {"excluded", "protected_external_evaluation"}))


class CollectionProtocol(ContractModel):
    """One natural-collection protocol: bound to exactly one release and role manifest (D-183)."""

    protocol_id: str = Field(min_length=1)
    protocol_version: str = Field(min_length=1)
    status: Literal["test", "draft", "approved"]
    dedup_release_id: str = Field(min_length=1)
    role_manifest_id: str = Field(min_length=1)
    release_kind: Literal["scientific", "infrastructure_test"]
    generation_policy: GenerationPolicyRef
    seed_policy: SeedPolicy
    roles: tuple[str, ...]                                     # research roles collected under this protocol
    ordering_policy_id: str = Field(min_length=1)
    ordering_policy_version: str = Field(min_length=1)
    ordering_seed: int = Field(ge=0)
    technical_retry_limit: Optional[int] = Field(default=None, ge=1)    # provisional (D-160); None = unset
    # M3.1 (C1, D-199): the authoritative collection-history storage this protocol is bound to - the random id of a
    # ``natural.CollectionAuthority`` created before the protocol. A store under any other root has another id, so
    # the protocol's acceptance and attempt history cannot be silently redirected. Required to execute; part of the
    # protocol digest.
    storage_authority_id: Optional[str] = Field(default=None, pattern=r"^cauth_[0-9a-f]{32}$")
    execution: Optional[ExecutionIdentity] = None       # TV-I2.1: purpose and input origin of every assignment

    _omit = model_serializer(mode="wrap")(omit_unset_execution)

    @model_validator(mode="after")
    def _check(self) -> "CollectionProtocol":
        bad = [r for r in self.roles if r not in NATURAL_COLLECTION_ROLES]
        if bad or not self.roles or list(self.roles) != sorted(set(self.roles)):
            raise ValueError(f"protocol roles must be a sorted set of natural-collection roles; refused: {bad}")
        if self.status == "approved" and (self.release_kind != "scientific" or self.seed_policy.status != "approved"
                                          or self.generation_policy.backend != "hf_transformers"):
            raise ValueError("an approved protocol binds a scientific release, an approved seed policy and the "
                             "Transformers backend")
        if self.release_kind == "infrastructure_test" and self.status == "approved":
            raise ValueError("an infrastructure-test release never carries an approved protocol")
        return self

    @property
    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def _round(index: int = 0) -> CollectionRound:
    return CollectionRound(round_id=f"round-{index}", kind="initial" if index == 0 else "adaptive", index=index)


def candidate_order(protocol: CollectionProtocol, question_ids: Sequence[str]) -> tuple[list[str], str]:
    """Seeded, outcome-blind permutation of the sorted candidate ids (``random.Random`` seeded from a SHA-256 of the
    ordering policy and protocol; never Python's ``hash()``). Returns (order, sha256 of the order)."""
    key = "\x1f".join([protocol.ordering_policy_id, protocol.ordering_policy_version, protocol.protocol_id,
                       str(protocol.ordering_seed)])
    rng = random.Random(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big"))
    order = sorted(question_ids)
    rng.shuffle(order)
    return order, hashlib.sha256("\n".join(order).encode("utf-8")).hexdigest()


def _primary_role(roles: Iterable[str]) -> str:
    roles = sorted(roles)
    return "training" if "training" in roles else roles[0]


def check_assignment_against_pool(assignment: CollectionAssignment, pool) -> None:
    """The :func:`check_assignment_against_manifest` rules, evaluated on the pool's frozen views (the pool keeps no
    mutable manifest): same release and manifest, assigned role(s), leakage group, eligible and unprotected."""
    if assignment.dedup_release_id != pool.release_id or assignment.role_manifest_id != pool.manifest_id:
        raise SchemaError(f"{assignment.assignment_id}: references another release or role manifest than the pool")
    q = pool.question(assignment.canonical_question_id)
    for role in assignment.covered_roles or [assignment.research_role]:
        if role not in q.roles:
            raise SchemaError(f"{q.canonical_question_id} is not assigned role {role!r} (pool roles {list(q.roles)})")
    if q.leakage_group_id != assignment.leakage_group_id:
        raise SchemaError(f"{assignment.assignment_id}: leakage group differs from the pool")
    if q.protected or q.pool_status != "eligible":
        raise SchemaError(f"{q.canonical_question_id}: protected or ineligible questions are never generated")


def build_assignments(pool, protocol: CollectionProtocol, provenance: RecordProvenance, *,
                      question_ids: Optional[Sequence[str]] = None) -> list[CollectionAssignment]:
    """One assignment per eligible canonical question holding any protocol role (optionally restricted to
    ``question_ids``, e.g. a bounded fixture subset). Deterministic; independent of call order and of the pool's
    iteration order."""
    from ..roles.access import ValidatedMasterPool

    if not isinstance(pool, ValidatedMasterPool):
        raise SchemaError("assignments are built only from a ValidatedMasterPool")
    if (pool.release_id, pool.manifest_id) != (protocol.dedup_release_id, protocol.role_manifest_id):
        raise SchemaError(f"protocol {protocol.protocol_id} is bound to {protocol.dedup_release_id} / "
                          f"{protocol.role_manifest_id}, not to this pool ({pool.release_id} / {pool.manifest_id}); "
                          "cross-release continuation is unsupported (D-183)")
    if pool.release_kind != protocol.release_kind:
        raise SchemaError(f"protocol declares a {protocol.release_kind} release; the pool is {pool.release_kind}")
    if pool.release_kind == "infrastructure_test" and provenance.namespace != "test":
        raise SchemaError("an infrastructure-test release only yields test-namespace assignments")
    if provenance.namespace != "test" and protocol.execution is None:
        raise SchemaError("a protocol outside the test namespace states its execution purpose and input origin")
    if protocol.execution is not None and protocol.execution.input_origin not in POPULATION_ORIGINS:
        raise SchemaError(f"natural collection does not read {protocol.execution.input_origin} input")
    wanted = set(question_ids) if question_ids is not None else None
    candidates: dict[str, tuple[str, ...]] = {}
    for role in protocol.roles:
        for q in pool.iter_questions(role):
            if wanted is not None and q.canonical_question_id not in wanted:
                continue
            if q.protected or q.pool_status != "eligible":
                raise SchemaError(f"{q.canonical_question_id}: protected/ineligible question under role {role!r}")
            # the protocol's roles held by this question, plus any role compatible with them (D-138): one natural
            # generation serves e.g. training and natural_training_reservoir together
            mine = {r for r in q.roles if r in protocol.roles}
            covered = tuple(sorted(mine | {r for r in q.roles if r in NATURAL_COLLECTION_ROLES and
                                           any(r != m and roles_compatible(r, m) for m in mine)}))
            candidates[q.canonical_question_id] = covered
    if wanted is not None and set(candidates) != wanted:
        raise SchemaError(f"requested questions not collectable under this protocol: {sorted(wanted - set(candidates))}")
    order, order_sha = candidate_order(protocol, list(candidates))
    out: list[CollectionAssignment] = []
    for position, cq in enumerate(order):
        covered = candidates[cq]
        for a in covered:
            for b in covered:
                if not roles_compatible(a, b):
                    raise SchemaError(f"{cq}: roles {a!r} and {b!r} cannot share one natural generation (D-138)")
        role = _primary_role(covered)
        cov = list(covered) if len(covered) > 1 else []
        round_ = _round(0)
        q = pool.question(cq)
        aid = collection_assignment_id(protocol.protocol_id, cq, pool.manifest_id, round_.round_id,
                                       research_role=role, generation_policy=protocol.generation_policy,
                                       covered_roles=cov, execution=protocol.execution)
        a = CollectionAssignment(
            assignment_id=aid, protocol_id=protocol.protocol_id, canonical_question_id=cq,
            leakage_group_id=q.leakage_group_id, research_role=role, dedup_release_id=pool.release_id,
            role_manifest_id=pool.manifest_id, round=round_,
            ordering=CandidateOrdering(policy_id=protocol.ordering_policy_id,
                                       policy_version=protocol.ordering_policy_version, seed=protocol.ordering_seed,
                                       ordering_sha256=order_sha, position=position),
            generation_policy=protocol.generation_policy, technical_retry_limit=protocol.technical_retry_limit,
            covered_roles=cov, execution=protocol.execution, provenance=provenance)
        check_assignment_against_pool(a, pool)
        out.append(a)
    validate_assignments(out, pool)
    return out


def validate_assignments(assignments: Sequence[CollectionAssignment], pool=None) -> None:
    """Called at creation and on every load/resume: release binding (D-183), one assignment per question and
    protocol, and (when a pool is given) agreement with the pool views."""
    check_protocol_release_binding(assignments)
    check_single_accepted_generation(assignments, [])
    if pool is not None:
        for a in assignments:
            check_assignment_against_pool(a, pool)

