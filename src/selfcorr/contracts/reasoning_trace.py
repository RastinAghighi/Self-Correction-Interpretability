"""Revised reasoning-trace contract (M1; D-141, D-144, D-145, D-158).

``ReasoningTrace`` is the trace contract of the target architecture. It is introduced **additively**: the legacy
writer keeps producing :class:`~selfcorr.contracts.trace.GenerationTrace` v2 until the coordinated M3 writer
migration, and v2 records stay readable unchanged. :func:`from_legacy_generation_trace` is the explicit,
deterministic compatibility adapter.

What a ReasoningTrace adds to the v2 fields:

* ``binding`` - canonical question, collection assignment, generation attempt, research role, role-assignment
  manifest and dedup release (all ``None`` for historical records: never fabricated);
* ``trace_origin`` - ``revised_pipeline`` or ``legacy_migration``; identity basis follows it;
* ``generation_kind`` - natural, intervention-generated, or unknown (historical);
* token accounting - emitted vs processed generated tokens and the state of the terminal token;
* ``views`` - standard-boundary and extended-generation annotation views over the same token sequence;
* ``activation_capture`` and ``capture_manifest_ids`` - whether original activations were captured, and where the
  capture manifests are. Exact token ids never imply that original activations exist.

Schema v2 (M4, D-210): ``activation_capture`` also states the outcome of an attempted capture -
``partially_captured`` (manifest ``incomplete``), ``capture_failed`` (``failed``) and ``no_expected_coordinates``
(``not_applicable``: a legitimately empty expected scope, e.g. immediate EOS). ``captured`` means a complete
policy-relative capture. Capture manifests are listed exactly for these attempted-capture states, so a trace whose
capture failed still references its failure evidence without claiming activations. v1 records are upgraded
unchanged (they only use ``captured`` / ``not_captured`` / ``unknown``).

``primary_corpus_blockers`` lists the contract-level reasons a trace cannot enter the primary corpus. An empty list
is necessary, not sufficient: annotation, eligibility and acceptance are decided later (M6).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..errors import SchemaError
from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_migration, register_record
from .collection import ATT_PATTERN, COLL_PATTERN
from .common import (DatasetId, NonNegStrictInt, PosStrictInt, Precision, ProblemId, RecordProvenance,
                     SamplingParams, Sha256Hex, StrictBool, TokenId, ensure_scientific_model_pins)
from .pool import CQ_PATTERN, DREL_PATTERN, LG_PATTERN
from .roles import ROLE_MF_PATTERN, ResearchRole
from .trace import GenerationTrace, SeedScope, Termination, check_generation_consistency

RTRACE_PATTERN = r"^rtrace_[0-9a-f]{24}$"
# Attempted-capture states (manifests listed exactly for these; v2, D-210).
CAPTURE_ATTEMPTED = frozenset({"captured", "partially_captured", "capture_failed", "no_expected_coordinates"})


def reasoning_trace_id(attempt_id: str) -> str:
    """One trace per generation attempt; deterministic and independent of storage."""
    return artifact_id("reasoning_trace", {"attempt": attempt_id})


class TraceBinding(ContractModel):
    canonical_question_id: str = Field(pattern=CQ_PATTERN)
    leakage_group_id: str = Field(pattern=LG_PATTERN)
    collection_assignment_id: str = Field(pattern=COLL_PATTERN)
    attempt_id: str = Field(pattern=ATT_PATTERN)
    research_role: ResearchRole
    role_manifest_id: str = Field(pattern=ROLE_MF_PATTERN)
    dedup_release_id: str = Field(pattern=DREL_PATTERN)


class LegacyTraceContext(ContractModel):
    """Historical slot-architecture fields carried over verbatim. A historical ``dataset_split`` is NOT a research-
    role assignment, and ``experiment_id`` is not a collection assignment."""

    legacy_schema_version: PosStrictInt
    experiment_id: Optional[str] = None
    dataset_id: Optional[DatasetId] = None
    dataset_revision: Optional[str] = None
    dataset_split: Optional[str] = None
    duplicate_group_id: Optional[str] = None


class TraceView(ContractModel):
    """An annotation view over the generated tokens ``[0, generated_token_end)``."""

    view_id: str = Field(min_length=1)
    kind: Literal["standard_boundary", "extended"]
    generated_token_end: NonNegStrictInt
    processed_generated_tokens: Optional[NonNegStrictInt] = None   # inside this view; None = unknown
    boundary_policy_id: Optional[str] = None                       # operational cap identity (D-020 OPEN)
    # M3 (D-191): how the view ends. ``processed_generated_tokens`` counts what had been processed when the view's
    # boundary was reached; ``processed_after_boundary`` counts view tokens processed only later, by the natural
    # continuation of the same execution (normally the boundary token of a standard view that was extended).
    termination: Optional[Termination] = None
    right_censored: Optional[StrictBool] = None        # True: the boundary cut an unfinished generation
    processed_after_boundary: Optional[NonNegStrictInt] = None

    @model_validator(mode="after")
    def _check(self) -> "TraceView":
        if self.processed_generated_tokens is not None and self.processed_generated_tokens > self.generated_token_end:
            raise ValueError("a view cannot process more tokens than it contains")
        if self.processed_after_boundary is not None and (
                self.processed_generated_tokens is None or
                self.processed_generated_tokens + self.processed_after_boundary > self.generated_token_end):
            raise ValueError("tokens processed after the boundary are counted within the view's own tokens")
        if self.right_censored is not None and self.termination is not None and \
                self.right_censored != (self.termination in ("max_new_tokens", "context_limit")):
            raise ValueError("a view is right-censored exactly when a generation cap or context limit ended it")
        return self


TerminalTokenState = Literal[
    "emitted_not_processed",                       # standard case: the last emitted token was never fed back
    "processed_in_active_trajectory",              # e.g. continued by an extended-generation view
    "processed_only_by_inactive_row_execution",    # computed after termination in a batch: excluded (Q2)
    "no_generated_tokens",
    "unknown",
]


@register_record
class ReasoningTrace(Record):
    schema_name: Literal["reasoning_trace"] = "reasoning_trace"
    schema_version: Literal[2] = 2

    trace_id: str = Field(pattern=r"^(rtrace|trace)_[0-9a-f]{24}$")
    trace_origin: Literal["revised_pipeline", "legacy_migration"]
    binding: Optional[TraceBinding] = None
    legacy_context: Optional[LegacyTraceContext] = None
    problem_id: ProblemId                           # source record whose original wording was rendered
    # "controlled" (TV-I2.1): fed or prefilled ids of a technical or synthetic execution, never a natural generation
    generation_kind: Literal["natural", "intervention", "controlled", "unknown"]
    intervention_context_ids: list[str] = []        # contracts/intervention.py (residual) contexts
    token_intervention_source_ref: Optional[str] = None   # ReasoningSource / InterventionProvenance (token-level)
    # -- model, prompt and execution provenance (as GenerationTrace v2) -------------------------------------------
    model_id: str = Field(min_length=1)
    model_revision: Optional[str]
    tokenizer_revision: Optional[str]
    prompt_template_id: str = Field(min_length=1)
    prompt_template_sha256: Optional[Sha256Hex] = None
    prompt_text: Optional[str] = None
    prompt_token_ids: list[TokenId] = Field(min_length=1)
    generated_token_ids: list[TokenId]
    generated_text: str
    sampling: SamplingParams
    effective_sampling: dict[str, JsonValue] = {}
    seed: NonNegStrictInt
    effective_seed: Optional[NonNegStrictInt] = None
    seed_scope: Optional[SeedScope] = None
    sample_index: NonNegStrictInt = 0
    backend: Literal["vllm", "hf_transformers", "scripted_fixture"]
    precision: Precision
    device: Optional[str] = None
    batch_size: Optional[PosStrictInt] = None
    max_context_tokens: Optional[PosStrictInt] = None
    generation_length: NonNegStrictInt
    termination: Termination
    eos_emitted: StrictBool = False
    stop_reason: Optional[str] = None
    truncated: StrictBool
    runtime_seconds: Optional[float] = Field(default=None, ge=0)
    error: Optional[str] = None
    library_versions: dict[str, str] = {}
    synthetic_fixture_id: Optional[str] = None
    # -- emitted vs processed -------------------------------------------------------------------------------------
    processed_generated_tokens: Optional[NonNegStrictInt] = None   # active scientific trajectory; None = unknown
    terminal_token: TerminalTokenState
    views: list[TraceView] = Field(min_length=1)
    # -- activations ---------------------------------------------------------------------------------------------
    activation_capture: Literal["captured", "partially_captured", "capture_failed", "no_expected_coordinates",
                                "not_captured", "unknown"]
    capture_manifest_ids: list[str] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ReasoningTrace":
        check_generation_consistency(self)
        revised = self.trace_origin == "revised_pipeline"
        if revised:
            if self.binding is None:
                raise ValueError("a revised-pipeline trace is bound to its question, assignment and attempt")
            if self.legacy_context is not None:
                raise ValueError("legacy context belongs to migrated historical traces only")
            if self.trace_id != reasoning_trace_id(self.binding.attempt_id):
                raise ValueError("a revised-pipeline trace id is derived from its attempt id")
            if self.backend == "vllm":
                raise ValueError("vLLM is not an approved subject-model backend (D-143)")
            if self.generation_kind == "unknown":
                raise ValueError("a revised-pipeline trace knows whether it is natural or intervention-generated")
        else:
            if self.binding is not None:
                raise ValueError("historical traces carry no binding: it cannot be established retroactively")
            if self.legacy_context is None or not self.trace_id.startswith("trace_"):
                raise ValueError("a migrated trace keeps its historical trace id and legacy context")
            if self.activation_capture in CAPTURE_ATTEMPTED or self.capture_manifest_ids:
                raise ValueError("original activation capture cannot be asserted for a migrated historical trace")
        if (self.generation_kind == "intervention") != bool(self.intervention_context_ids or
                                                            self.token_intervention_source_ref):
            raise ValueError("intervention-generated traces (only) reference their intervention provenance")
        n = self.generation_length
        if self.processed_generated_tokens is not None and self.processed_generated_tokens > n:
            raise ValueError("processed generated tokens cannot exceed emitted tokens")
        expected_terminal = _terminal_state(n, self.processed_generated_tokens)
        if expected_terminal is not None and self.terminal_token not in expected_terminal:
            raise ValueError(f"terminal_token {self.terminal_token!r} contradicts the token accounting "
                             f"(processed {self.processed_generated_tokens} of {n})")
        ids = [v.view_id for v in self.views]
        if len(ids) != len(set(ids)):
            raise ValueError("view ids must be unique")
        standard = [v for v in self.views if v.kind == "standard_boundary"]
        if len(standard) != 1:
            raise ValueError("exactly one standard-boundary view")
        for v in self.views:
            if v.generated_token_end > n:
                raise ValueError(f"view {v.view_id} extends beyond the generated tokens")
            if v.kind == "extended" and v.generated_token_end < standard[0].generated_token_end:
                raise ValueError("an extended view continues the standard boundary; it cannot end before it")
        if (self.activation_capture in CAPTURE_ATTEMPTED) != bool(self.capture_manifest_ids):
            raise ValueError("capture manifests are listed exactly when an original capture was attempted")
        if self.generation_kind == "controlled" and self.provenance.namespace == "scientific":
            raise ValueError("a controlled feed is technical input; it never becomes a scientific trace")
        if self.provenance.namespace != "test":
            ensure_scientific_model_pins(self.provenance.namespace, model_revision=self.model_revision,
                                         tokenizer_revision=self.tokenizer_revision)
            if revised and self.generation_kind == "natural" and self.activation_capture not in CAPTURE_ATTEMPTED:
                raise ValueError("scientific natural generation captures original activations simultaneously "
                                 "(D-144); uncaptured activations cannot be recovered later (a failed or partial "
                                 "capture is recorded as such, D-208)")
            if revised and self.backend != "hf_transformers":
                raise ValueError("scientific subject-model generation uses Hugging Face Transformers (D-143)")
        return self


def _terminal_state(emitted: int, processed: Optional[int]) -> Optional[set[str]]:
    if emitted == 0:
        return {"no_generated_tokens"}
    if processed is None:
        return {"unknown", "processed_only_by_inactive_row_execution", "emitted_not_processed",
                "processed_in_active_trajectory"}
    if processed == emitted:
        return {"processed_in_active_trajectory"}
    if processed == emitted - 1:
        return {"emitted_not_processed", "processed_only_by_inactive_row_execution"}
    return None  # partial processing (e.g. a failed capture-bearing run) is legal; no terminal claim is checked


@register_migration("reasoning_trace", 1)
def _reasoning_trace_v1_to_v2(data: dict) -> dict:
    """v1 used only captured / not_captured / unknown, which keep their meaning in v2."""
    data["schema_version"] = 2
    return data


# -- compatibility adapter ------------------------------------------------------------------------------------------


def from_legacy_generation_trace(trace: GenerationTrace) -> ReasoningTrace:
    """Deterministic conversion of a historical v2 record (v1 records are first upgraded by the loader).

    Preserved verbatim: trace id, token ids, text, model/tokenizer/prompt/sampling/execution provenance and the
    record provenance. Marked unknown, never inferred: canonical question, assignment, attempt, research role,
    natural-vs-intervention origin, processed-token accounting and activation capture. The single standard view is
    the complete stored generation, which the record itself establishes.
    """
    data = trace.model_dump(mode="json")
    legacy = LegacyTraceContext(
        legacy_schema_version=trace.schema_version, experiment_id=trace.experiment_id, dataset_id=trace.dataset_id,
        dataset_revision=trace.dataset_revision, dataset_split=trace.dataset_split,
        duplicate_group_id=trace.duplicate_group_id)
    carried = {k: data[k] for k in (
        "trace_id", "problem_id", "model_id", "model_revision", "tokenizer_revision", "prompt_template_id",
        "prompt_template_sha256", "prompt_text", "prompt_token_ids", "generated_token_ids", "generated_text",
        "sampling", "effective_sampling", "seed", "effective_seed", "seed_scope", "sample_index", "backend",
        "precision", "device", "batch_size", "max_context_tokens", "generation_length", "termination",
        "eos_emitted", "stop_reason", "truncated", "runtime_seconds", "error", "library_versions",
        "synthetic_fixture_id", "provenance")}
    return ReasoningTrace.model_validate({
        **carried,
        "trace_origin": "legacy_migration",
        "binding": None,
        "legacy_context": legacy.model_dump(mode="json"),
        "generation_kind": "unknown",
        "processed_generated_tokens": None,
        "terminal_token": "no_generated_tokens" if trace.generation_length == 0 else "unknown",
        "views": [{"view_id": "standard", "kind": "standard_boundary",
                   "generated_token_end": trace.generation_length, "processed_generated_tokens": None,
                   "boundary_policy_id": None}],
        "activation_capture": "unknown",
        "capture_manifest_ids": [],
    })


# -- eligibility at the contract level ------------------------------------------------------------------------------


def primary_corpus_blockers(trace: ReasoningTrace) -> list[str]:
    """Contract-level reasons a trace cannot enter the primary classifier corpus. Empty is necessary, not
    sufficient: annotation, alignment, capture completeness and acceptance are evaluated later (M6), and the purpose,
    which a trace alone cannot show, by :func:`selfcorr.authorization.eligibility.scientific_blockers`."""
    out = []
    if trace.trace_origin != "revised_pipeline":
        out.append("historical trace: canonical question, assignment and attempt provenance are unknown")
    if trace.provenance.namespace != "scientific" or trace.provenance.synthetic:
        out.append("not a scientific-namespace record")
    if trace.generation_kind != "natural":
        out.append(f"generation kind is {trace.generation_kind}, not natural")
    if trace.activation_capture != "captured":
        out.append(f"original activation capture is {trace.activation_capture}")
    if trace.backend != "hf_transformers":
        out.append(f"backend {trace.backend} is not the approved subject-model backend")
    if trace.binding is not None and trace.binding.research_role not in ("training", "natural_training_reservoir",
                                                                         "development_validation",
                                                                         "balanced_final_evaluation",
                                                                         "natural_calibration",
                                                                         "natural_final_evaluation",
                                                                         "independent_confirmation"):
        out.append(f"research role {trace.binding.research_role} does not use the classifier corpus")
    return out


def require_scientific_binding(trace: ReasoningTrace, operation: str) -> TraceBinding:
    """Fail explicitly when a new scientific operation needs provenance a historical record does not have."""
    if trace.binding is None:
        raise SchemaError(f"{operation} needs canonical question, collection assignment and attempt provenance; "
                          f"trace {trace.trace_id} is a {trace.trace_origin} record without it")
    return trace.binding


# -- historical provenance enrichment (M1.1, D-163) ------------------------------------------------------------------

# Facts a supplemental claim can never establish for a historical trace: execution and activation history.
FORBIDDEN_HISTORICAL_FACTS = frozenset({
    "attempt_id", "collection_assignment_id", "binding", "research_role", "role_manifest_id", "seed_state",
    "rng_state", "sampling_state", "processed_generated_tokens", "terminal_token", "activation_capture",
    "capture_manifest_ids", "activation_origin", "original_activation", "primary_corpus_eligible",
})


class ClaimVerification(ContractModel):
    method: Literal["source_record_identity", "exact_prompt_text_match", "human_review", "rule"]
    evidence_refs: list[str] = Field(min_length=1)
    verified_by: str = Field(min_length=1)
    verified_at: datetime
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> "ClaimVerification":
        if self.verified_at.tzinfo is None or self.verified_at.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return self


@register_record
class HistoricalProvenanceClaim(Record):
    """Supplemental, independently verified provenance about a historical trace. The historical record itself stays
    immutable; the claim never asserts execution history, sampling state, processed tokens, activation capture or
    corpus eligibility, and a canonical-question association does not mean the revised protocol generated it."""

    schema_name: Literal["historical_provenance_claim"] = "historical_provenance_claim"
    schema_version: Literal[1] = 1

    claim_id: str = Field(pattern=r"^hclaim_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=r"^trace_[0-9a-f]{24}$")          # historical (legacy) identity only
    claim_kind: Literal["canonical_question_association", "source_membership_association",
                        "leakage_group_association", "historical_metadata"]
    status: Literal["verified", "disputed", "unverified"]
    canonical_question_id: Optional[str] = Field(default=None, pattern=CQ_PATTERN)
    source_record_id: Optional[ProblemId] = None
    leakage_group_id: Optional[str] = Field(default=None, pattern=LG_PATTERN)
    dedup_release_id: Optional[str] = Field(default=None, pattern=DREL_PATTERN)
    metadata: dict[str, JsonValue] = {}
    verification: Optional[ClaimVerification] = None
    dispute_reason: Optional[str] = None
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "HistoricalProvenanceClaim":
        needs = {"canonical_question_association": ("canonical_question_id", "dedup_release_id"),
                 "source_membership_association": ("source_record_id",),
                 "leakage_group_association": ("leakage_group_id", "dedup_release_id"),
                 "historical_metadata": ()}[self.claim_kind]
        missing = [f for f in needs if getattr(self, f) is None]
        if missing:
            raise ValueError(f"{self.claim_kind} claims name {missing}")
        if self.claim_kind == "historical_metadata" and not self.metadata:
            raise ValueError("a historical-metadata claim carries the metadata it asserts")
        forbidden = sorted(set(self.metadata) & FORBIDDEN_HISTORICAL_FACTS)
        if forbidden:
            raise ValueError(f"historical claims cannot assert execution or activation history {forbidden}")
        if (self.status == "verified") != (self.verification is not None):
            raise ValueError("verification evidence is given exactly for verified claims")
        if (self.status == "disputed") != bool(self.dispute_reason):
            raise ValueError("disputed claims (only) state the dispute")
        if self.claim_id != artifact_id("historical_claim", {
                "trace": self.trace_id, "kind": self.claim_kind, "question": self.canonical_question_id,
                "source": self.source_record_id, "group": self.leakage_group_id, "release": self.dedup_release_id,
                "metadata": self.metadata, "status": self.status,
                "verification": None if self.verification is None else self.verification.model_dump(mode="json")}):
            raise ValueError("claim_id must be derived from the complete claim")
        return self


def check_historical_claim(claim: HistoricalProvenanceClaim, trace: ReasoningTrace, *,
                           question=None, group=None) -> None:
    """A verified claim must be consistent with the historical record and the cited release records."""
    if trace.trace_origin != "legacy_migration" or trace.trace_id != claim.trace_id:
        raise SchemaError("historical claims apply to migrated historical traces with the same identity")
    if claim.status != "verified":
        return
    if claim.claim_kind == "source_membership_association" and claim.source_record_id != trace.problem_id:
        raise SchemaError("the claimed source record is not the trace's rendered source record")
    if claim.claim_kind == "canonical_question_association":
        if question is None or question.canonical_question_id != claim.canonical_question_id or \
                question.dedup_release_id != claim.dedup_release_id:
            raise SchemaError("the cited canonical question (of the cited release) must be supplied")
        if claim.verification.method == "source_record_identity" and \
                trace.problem_id not in {m.source_record_id for m in question.members}:
            raise SchemaError("source-record identity does not support the association: the trace's source record "
                              "is not a member of the canonical question")
    if claim.claim_kind == "leakage_group_association":
        if group is None or group.leakage_group_id != claim.leakage_group_id or \
                group.dedup_release_id != claim.dedup_release_id:
            raise SchemaError("the cited leakage group (of the cited release) must be supplied")


def historical_view(trace: ReasoningTrace, claims) -> dict:
    """The historical trace plus its supplemental claims. Execution and activation facts stay as recorded
    (unknown), and corpus eligibility is unchanged by any claim."""
    own = [c for c in claims if c.trace_id == trace.trace_id]
    return {"trace_id": trace.trace_id, "trace_origin": trace.trace_origin,
            "verified_claims": {c.claim_kind: c.claim_id for c in own if c.status == "verified"},
            "disputed_claims": [c.claim_id for c in own if c.status == "disputed"],
            "execution_binding": None, "activation_capture": trace.activation_capture,
            "primary_corpus_blockers": primary_corpus_blockers(trace)}
