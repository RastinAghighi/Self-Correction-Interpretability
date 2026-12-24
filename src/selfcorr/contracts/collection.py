"""Collection assignment and generation-attempt contracts (M1; D-140, D-141).

Identities (all distinct kinds):

* canonical question ``cq_…`` - what is asked (``contracts/pool.py``);
* collection assignment ``coll_…`` - the decision to collect one natural generation for that question in one
  research role, under one collection protocol, round and predetermined candidate-order position;
* generation attempt ``att_…`` - one execution of an assignment (attempt 1, 2, …). Failed attempts stay recorded;
* reasoning trace ``rtrace_…`` - the output of one completed attempt (``contracts/reasoning_trace.py``);
* capture manifest ``cap_…`` - what activations that attempt captured (``contracts/capture.py``).

Technical retries: a retry is a new attempt of the same assignment, allowed only after the previous attempt failed
for a declared *objective technical* reason. Outcome-dependent reasons (no self-correction, wrong answer,
truncation, judge disagreement, …) are not technical failures and are rejected. A contract can require and validate
the *declared* reason; it cannot prove the true motivation. Execution and audit controls (M3/M6) must enforce that.

Recording an attempt is separate from accepting it into the primary corpus: ``acceptance`` is its own state.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal, Optional, Sequence

from pydantic import Field, JsonValue, model_serializer, model_validator

from ..errors import SchemaError
from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .common import (NonNegStrictInt, PosStrictInt, RecordProvenance, SamplingParams, Sha256Hex,
                     ensure_scientific_model_pins)
from .pool import CQ_PATTERN, DREL_PATTERN, LG_PATTERN
from .purpose import ExecutionIdentity, check_execution_scope, omit_unset_execution, scope_of
from .roles import (ROLE_MF_PATTERN, TRAINING_COLLECTION_ROLES, ResearchRole, RoleAssignmentManifest,
                    roles_compatible)
from .trace import Termination

COLL_PATTERN = r"^coll_[0-9a-f]{24}$"
ATT_PATTERN = r"^att_[0-9a-f]{24}$"

# Declared objective technical failure reasons that permit a retry.
OBJECTIVE_FAILURE_REASONS = frozenset({
    "out_of_memory", "runtime_exception", "hardware_fault", "process_interrupted", "infrastructure_timeout",
    "capture_failure", "storage_write_failure", "checksum_failure", "context_limit_misconfiguration",
})
# Reasons that depend on the scientific outcome. Recognized only so they can be rejected explicitly.
OUTCOME_DEPENDENT_REASONS = frozenset({
    "no_self_correction", "undesired_behavior", "incorrect_final_answer", "correct_final_answer", "truncated",
    "too_long", "too_short", "judge_disagreement", "low_quality_reasoning", "population_quota",
})


class CollectionRound(ContractModel):
    round_id: str = Field(min_length=1)
    kind: Literal["initial", "adaptive"]
    index: NonNegStrictInt

    @model_validator(mode="after")
    def _check(self) -> "CollectionRound":
        if (self.kind == "initial") != (self.index == 0):
            raise ValueError("round 0 is the initial round; later rounds are adaptive")
        return self


class CandidateOrdering(ContractModel):
    """Provenance of the predetermined (randomized or stratified) candidate order. The algorithm is M6."""

    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    seed: Optional[NonNegStrictInt] = None
    ordering_sha256: Optional[Sha256Hex] = None       # digest of the full order, fixed before generation
    position: NonNegStrictInt                          # this assignment's place in that order


class GenerationPolicyRef(ContractModel):
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_revision: Optional[str]
    tokenizer_revision: Optional[str]
    prompt_template_id: str = Field(min_length=1)
    prompt_template_sha256: Optional[Sha256Hex] = None
    sampling: SamplingParams
    standard_boundary_tokens: Optional[PosStrictInt] = None   # operational cap (D-020 OPEN); unset in drafts
    backend: Literal["hf_transformers", "scripted_fixture"]   # vLLM is not an approved subject backend (D-143)
    capture_policy_id: Optional[str] = None
    # M3 (D-187, D-190): a preassigned extended-generation boundary (outcome-blind, fixed before generation) and the
    # execution-engine identity, so an engine change is never invisible under an unchanged policy identity.
    extended_boundary_tokens: Optional[PosStrictInt] = None
    execution_engine: Optional[str] = None

    @model_validator(mode="after")
    def _check_boundaries(self) -> "GenerationPolicyRef":
        if self.extended_boundary_tokens is not None:
            if self.standard_boundary_tokens is None or self.extended_boundary_tokens <= self.standard_boundary_tokens:
                raise ValueError("an extended boundary continues a declared, smaller standard boundary")
            if self.sampling.max_new_tokens != self.extended_boundary_tokens:
                raise ValueError("an extension-assigned policy generates up to its extended boundary "
                                 "(sampling.max_new_tokens == extended_boundary_tokens)")
        elif self.standard_boundary_tokens is not None and self.execution_engine is not None and \
                self.sampling.max_new_tokens != self.standard_boundary_tokens:
            raise ValueError("without an extension the generation cap is the standard boundary")
        return self


# Fields added after M1; omitted from the identity payload while unset so existing identities are unchanged.
_POLICY_FIELDS_ADDED_M3 = ("extended_boundary_tokens", "execution_engine")


def _policy_identity(policy: "GenerationPolicyRef") -> dict:
    data = policy.model_dump(mode="json")
    return {k: v for k, v in data.items() if not (k in _POLICY_FIELDS_ADDED_M3 and v is None)}


def collection_assignment_id(protocol_id: str, canonical_question_id: str, role_manifest_id: str,
                             round_id: str, *, research_role: str, generation_policy: "GenerationPolicyRef",
                             covered_roles: Sequence[str] = (),
                             execution: Optional[ExecutionIdentity] = None) -> str:
    """M1.1: also binds the research role and the complete generation policy (model and tokenizer revisions,
    sampling, boundary, backend, capture policy), so neither can change under an unchanged identifier.
    M3: also binds the compatible roles one natural generation serves (``covered_roles``), when declared.
    TV-I2.1: also binds the execution purpose and the input origin, when declared (earlier ids are unchanged)."""
    payload = {"protocol": protocol_id, "question": canonical_question_id, "role_manifest": role_manifest_id,
               "round": round_id, "role": research_role, "generation_policy": _policy_identity(generation_policy)}
    if covered_roles:
        payload["covered_roles"] = sorted(covered_roles)
    if execution is not None:
        payload["execution"] = execution.model_dump(mode="json")
    return artifact_id("collection_assignment", payload)


@register_record
class CollectionAssignment(Record):
    schema_name: Literal["collection_assignment"] = "collection_assignment"
    schema_version: Literal[1] = 1

    assignment_id: str = Field(pattern=COLL_PATTERN)
    protocol_id: str = Field(min_length=1)            # governing collection protocol (one accepted generation each)
    canonical_question_id: str = Field(pattern=CQ_PATTERN)
    leakage_group_id: str = Field(pattern=LG_PATTERN)
    research_role: ResearchRole
    dedup_release_id: str = Field(pattern=DREL_PATTERN)
    role_manifest_id: str = Field(pattern=ROLE_MF_PATTERN)
    round: CollectionRound
    ordering: CandidateOrdering
    generation_policy: GenerationPolicyRef
    max_accepted_generations: Literal[1] = 1
    technical_retry_limit: Optional[PosStrictInt] = None   # provisional; unset until approved
    # M3 (D-138 compatible overlap): every research role of the manifest that this ONE natural generation serves
    # (e.g. training + natural_training_reservoir). Empty = only ``research_role`` (M1 records).
    covered_roles: list[ResearchRole] = []
    # TV-I2.1 (P1, P2): what this execution is for and where its input comes from. ``None``: recorded before it existed.
    execution: Optional[ExecutionIdentity] = None
    provenance: RecordProvenance

    _omit = model_serializer(mode="wrap")(omit_unset_execution)

    @model_validator(mode="after")
    def _check(self) -> "CollectionAssignment":
        check_execution_scope(self.execution, self.provenance)
        technical = self.execution is not None and self.execution.purpose == "technical_validation"
        if technical and (self.research_role != "excluded" or self.covered_roles):
            raise ValueError("a technical validation serves no research role (research_role 'excluded')")
        if self.covered_roles:
            if self.covered_roles != sorted(set(self.covered_roles)) or self.research_role not in self.covered_roles:
                raise ValueError("covered_roles is a sorted set that includes research_role")
            bad = [(a, b) for a in self.covered_roles for b in self.covered_roles if not roles_compatible(a, b)]
            if bad:
                raise ValueError(f"one natural generation cannot serve incompatible roles {bad[0]} (D-138)")
        expected = collection_assignment_id(self.protocol_id, self.canonical_question_id, self.role_manifest_id,
                                            self.round.round_id, research_role=self.research_role,
                                            generation_policy=self.generation_policy,
                                            covered_roles=self.covered_roles, execution=self.execution)
        if self.assignment_id != expected:
            raise ValueError(f"assignment_id must be derived from protocol, question, manifest and round ({expected})")
        if self.research_role == "protected_external_evaluation" or (self.research_role == "excluded" and not technical):
            raise ValueError(f"no natural collection is assigned for role {self.research_role!r}")
        if self.round.kind == "adaptive" and self.research_role not in TRAINING_COLLECTION_ROLES:
            raise ValueError("adaptive collection rounds may only add training-eligible assignments")
        if self.generation_policy.backend == "scripted_fixture" and not self.provenance.synthetic:
            raise ValueError("scripted fixtures are test-only")
        ensure_scientific_model_pins(self.provenance.namespace, model_revision=self.generation_policy.model_revision,
                                     tokenizer_revision=self.generation_policy.tokenizer_revision)
        return self


# -- generation attempts --------------------------------------------------------------------------------------------


class TechnicalFailure(ContractModel):
    reason_code: str = Field(min_length=1)
    detail: str = ""

    @model_validator(mode="after")
    def _check(self) -> "TechnicalFailure":
        if self.reason_code in OUTCOME_DEPENDENT_REASONS:
            raise ValueError(f"{self.reason_code!r} depends on the reasoning outcome: not a technical failure")
        if self.reason_code not in OBJECTIVE_FAILURE_REASONS:
            raise ValueError(f"unknown failure reason {self.reason_code!r}; objective reasons: "
                             f"{sorted(OBJECTIVE_FAILURE_REASONS)}")
        return self


class RetryDeclaration(ContractModel):
    previous_attempt_id: str = Field(pattern=ATT_PATTERN)
    reason: TechnicalFailure                          # the objective failure of the previous attempt
    retry_policy_id: str = Field(min_length=1)
    outcome_independent: Literal[True] = True         # declared; audited at runtime (M3/M6)


class ExecutionRecord(ContractModel):
    backend: Literal["hf_transformers", "scripted_fixture"]
    device: Optional[str] = None
    precision: Optional[str] = None
    attn_implementation: Optional[str] = None
    batch_size: Optional[PosStrictInt] = None
    batch_row: Optional[NonNegStrictInt] = None
    seed: NonNegStrictInt
    rng_scope: Literal["per_question_stream", "request", "batch", "unknown"]
    rng_stream_id: Optional[str] = None
    library_versions: dict[str, str] = {}
    extra: dict[str, JsonValue] = {}

    @model_validator(mode="after")
    def _check(self) -> "ExecutionRecord":
        if self.batch_row is not None and self.batch_size is not None and self.batch_row >= self.batch_size:
            raise ValueError("batch_row must index the batch")
        if self.rng_scope == "per_question_stream" and not self.rng_stream_id:
            raise ValueError("a per-question RNG stream is identified")
        return self


class AttemptAcceptance(ContractModel):
    """Inclusion in the primary corpus is a decision, separate from the attempt having run."""

    status: Literal["not_decided", "accepted", "not_accepted"] = "not_decided"
    policy_id: Optional[str] = None
    reason: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "AttemptAcceptance":
        if self.status != "not_decided" and not self.policy_id:
            raise ValueError("an acceptance decision cites its policy")
        if self.status == "not_accepted" and not self.reason:
            raise ValueError("a rejected attempt states why")
        return self


def generation_attempt_id(assignment_id: str, attempt_number: int) -> str:
    return artifact_id("generation_attempt", {"assignment": assignment_id, "attempt": int(attempt_number)})


@register_record
class GenerationAttempt(Record):
    schema_name: Literal["generation_attempt"] = "generation_attempt"
    schema_version: Literal[1] = 1

    attempt_id: str = Field(pattern=ATT_PATTERN)
    assignment_id: str = Field(pattern=COLL_PATTERN)
    canonical_question_id: str = Field(pattern=CQ_PATTERN)
    attempt_number: PosStrictInt
    retry: Optional[RetryDeclaration] = None
    model_revision: Optional[str]
    tokenizer_revision: Optional[str]
    execution: ExecutionRecord
    capture_policy_id: Optional[str] = None           # declared before execution
    capture_plan_sha256: Optional[Sha256Hex] = None   # digest of policy + expected layers, fixed before execution
    status: Literal["planned", "running", "failed_technical", "completed"]
    failure: Optional[TechnicalFailure] = None
    termination: Optional[Termination] = None
    emitted_generated_tokens: Optional[NonNegStrictInt] = None
    processed_generated_tokens: Optional[NonNegStrictInt] = None
    trace_id: Optional[str] = Field(default=None, pattern=r"^rtrace_[0-9a-f]{24}$")
    capture_manifest_ids: list[str] = []
    acceptance: AttemptAcceptance = AttemptAcceptance()
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "GenerationAttempt":
        if self.attempt_id != generation_attempt_id(self.assignment_id, self.attempt_number):
            raise ValueError("attempt_id must be derived from the assignment and the attempt number")
        if (self.attempt_number == 1) != (self.retry is None):
            raise ValueError("attempt 1 is not a retry; every later attempt carries a retry declaration")
        if self.retry is not None and self.retry.previous_attempt_id != generation_attempt_id(
                self.assignment_id, self.attempt_number - 1):
            raise ValueError("a retry follows the immediately preceding attempt of the same assignment")
        if (self.status == "failed_technical") != (self.failure is not None):
            raise ValueError("a technical failure reason is recorded exactly for failed attempts")
        if self.status == "completed":
            if self.trace_id is None or self.termination is None or self.emitted_generated_tokens is None:
                raise ValueError("a completed attempt names its trace, termination and generated length")
            if self.termination == "error":
                raise ValueError("an errored generation is a failed_technical attempt, not a completed one")
        elif self.trace_id is not None:
            raise ValueError("only completed attempts produce a reasoning trace")
        if self.processed_generated_tokens is not None and self.emitted_generated_tokens is not None and \
                self.processed_generated_tokens > self.emitted_generated_tokens:
            raise ValueError("processed generated tokens cannot exceed emitted tokens")
        if self.acceptance.status == "accepted" and self.status != "completed":
            raise ValueError("only a completed attempt can be accepted")
        if (self.capture_policy_id is None) != (self.capture_plan_sha256 is None):
            raise ValueError("a capture policy is declared together with its plan digest")
        ensure_scientific_model_pins(self.provenance.namespace, model_revision=self.model_revision,
                                     tokenizer_revision=self.tokenizer_revision)
        return self


# -- cross-record validators ----------------------------------------------------------------------------------------


def check_attempt_history(assignment: CollectionAssignment, attempts: Sequence[GenerationAttempt]) -> None:
    """Attempts 1..n of one assignment are all present; each retry follows a technical failure; a completed
    attempt is never followed by another attempt (no resampling of finished generations); at most one acceptance."""
    own = sorted(attempts, key=lambda a: a.attempt_number)
    if any(a.assignment_id != assignment.assignment_id for a in own):
        raise SchemaError("attempts of another assignment were supplied")
    if any(a.canonical_question_id != assignment.canonical_question_id for a in own):
        raise SchemaError("attempt and assignment name different canonical questions")
    if assignment.execution is not None and any(scope_of(a) != scope_of(assignment) for a in own):
        raise SchemaError("an attempt belongs to another namespace than its assignment (a retry keeps the purpose)")
    numbers = [a.attempt_number for a in own]
    if numbers != list(range(1, len(own) + 1)):
        raise SchemaError(f"attempt history must be complete and contiguous from 1, got {numbers} "
                          "(failed attempts are never dropped)")
    for prev, nxt in zip(own, own[1:]):
        if prev.status != "failed_technical":
            raise SchemaError(f"attempt {nxt.attempt_number} retries attempt {prev.attempt_number}, which did not fail "
                              f"technically ({prev.status}); outcome-dependent resampling is not a retry")
        if nxt.retry is None or nxt.retry.reason.reason_code != prev.failure.reason_code:  # type: ignore[union-attr]
            raise SchemaError(f"attempt {nxt.attempt_number}: the retry reason must match the recorded failure")
    accepted = [a for a in own if a.acceptance.status == "accepted"]
    if len(accepted) > 1:
        raise SchemaError(f"{assignment.assignment_id}: several accepted attempts")
    for a in own:
        if a.model_revision != assignment.generation_policy.model_revision or \
                a.tokenizer_revision != assignment.generation_policy.tokenizer_revision:
            raise SchemaError(f"attempt {a.attempt_number}: model/tokenizer revision differs from the assignment")
    if assignment.technical_retry_limit is not None and len(own) > assignment.technical_retry_limit + 1:
        raise SchemaError("more attempts than the declared technical retry limit allows")


def check_single_accepted_generation(assignments: Sequence[CollectionAssignment],
                                     attempts: Sequence[GenerationAttempt]) -> None:
    """One assignment and at most one accepted natural generation per canonical question and protocol."""
    per_question: dict[tuple[str, str], list[str]] = defaultdict(list)
    for a in assignments:
        per_question[(a.protocol_id, a.canonical_question_id)].append(a.assignment_id)
    dup = {k: v for k, v in per_question.items() if len(v) > 1}
    if dup:
        raise SchemaError(f"several collection assignments for the same question and protocol: {dup}")
    protocol_of = {a.assignment_id: (a.protocol_id, a.canonical_question_id) for a in assignments}
    accepted: dict[tuple[str, str], list[str]] = defaultdict(list)
    for att in attempts:
        if att.acceptance.status == "accepted":
            key = protocol_of.get(att.assignment_id)
            if key is None:
                raise SchemaError(f"{att.attempt_id}: accepted attempt without a known assignment")
            accepted[key].append(att.attempt_id)
    multiple = {k: v for k, v in accepted.items() if len(v) > 1}
    if multiple:
        raise SchemaError(f"several accepted scientific generations for one canonical question: {multiple}")


def check_protocol_release_binding(assignments: Sequence[CollectionAssignment]) -> None:
    """M2.1 (D-183): a collection protocol stays bound to one approved master-pool release. Assignments of the same
    protocol that reference different releases are rejected: canonical and leakage-group identities are
    membership-derived, so switching releases could silently reset generation history, frozen evaluation, group
    restrictions and lifecycle exposure. A cross-release migration needs a separately validated reconciliation (not
    implemented). M3 must call this when creating assignments and accepting generations."""
    bound: dict[str, str] = {}
    for a in assignments:
        other = bound.setdefault(a.protocol_id, a.dedup_release_id)
        if other != a.dedup_release_id:
            raise SchemaError(f"collection protocol {a.protocol_id!r} references releases {other} and "
                              f"{a.dedup_release_id}: unsupported cross-release continuation (D-183)")


def check_assignment_against_manifest(assignment: CollectionAssignment, manifest: RoleAssignmentManifest) -> None:
    if assignment.role_manifest_id != manifest.manifest_id or assignment.dedup_release_id != manifest.dedup_release_id:
        raise SchemaError("collection assignment references a different role manifest or dedup release")
    roles = manifest.roles_of(assignment.canonical_question_id)
    if assignment.research_role not in roles:
        raise SchemaError(f"{assignment.canonical_question_id} is not assigned role {assignment.research_role!r} "
                          f"(manifest roles {list(roles)})")
    extra = sorted(set(assignment.covered_roles) - set(roles))
    if extra:
        raise SchemaError(f"{assignment.canonical_question_id}: covered roles {extra} are not assigned by the manifest")
    group = next(a.leakage_group_id for a in manifest.assignments
                 if assignment.canonical_question_id in a.canonical_question_ids)
    if group != assignment.leakage_group_id:
        raise SchemaError("collection assignment names a different leakage group than the manifest")
