"""Original-activation capture, activation index and completeness contracts (M1; D-144 to D-148).

Nothing here captures or stores tensors (M4/M5). The contracts make four facts independent and explicit:

1. **Capture completeness** (:class:`CaptureManifest`) - relative to the *declared capture policy*: which
   (layer, logical position) coordinates were expected, which were captured, and which are unexpectedly missing.
2. **Storage integrity** and 3. **publication state** (:class:`ActivationIndex`) - whether stored blocks verify and
   whether the artifact is staged, committed, published or withdrawn.
4. **Scientific eligibility** (:class:`ScientificEligibilityAssessment`) - decided after annotation (M6); absent
   means *unknown*, never eligible.

Position vocabulary (logical full-sequence coordinates; prompt length ``P``, emitted generated tokens ``G``,
processed generated tokens ``Gp``):

* processed positions ``[0, P + Gp)`` - tokens actually fed through the model during the active scientific
  trajectory (prompt in the prefill, generated tokens ``0..Gp-1`` in decode steps);
* emitted-but-unprocessed positions ``[P + Gp, P + G)`` - normally the single terminal token;
* policy-selected (expected) positions - what the physical capture policy selects inside its scope;
* captured positions, per layer; unexpectedly missing = expected - captured, each with a declared failure;
* execution exclusions - computations that physically happened but are not scientific activations (inactive-row
  post-termination forwards, artificial padding, other documented exclusions; Q2). They never enter the expected
  set, and positions the capture policy did not select are *not selected*, not missing.

The physical capture policy and a later training-position policy are different :class:`PositionPolicy` purposes:
one all-token capture can serve fixed-interval and causal-boundary training configurations without copying data
(:func:`resolve_training_positions`).
"""

from __future__ import annotations

import re

from collections import defaultdict
from fractions import Fraction
from typing import Any, Literal, Optional, Sequence

from pydantic import Field, JsonValue, model_validator

from ..errors import SchemaError
from ..storage.ids import artifact_id, content_digest
from .base import ContractModel, Record, register_migration, register_record
from .collection import ATT_PATTERN
from .common import HookSite, NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex, ensure_scientific_model_pins
from .intervention import ICTX_PATTERN, InterventionCaptureContext
from .positions import PositionSet

CAP_PATTERN = r"^cap_[0-9a-f]{24}$"
TensorDtype = Literal["bfloat16", "float16", "float32"]
ContainerDtype = Literal["bfloat16", "float16", "float32", "uint16", "int16", "uint32", "int32", "raw_bytes"]
_BITS = {"bfloat16": 16, "float16": 16, "float32": 32, "uint16": 16, "int16": 16, "uint32": 32, "int32": 32}
_EXACT_WIDENING = {("bfloat16", "float32"), ("float16", "float32")}
ActivationOrigin = Literal["original_generation", "replay", "reconstructed", "unknown_historical"]
CapturePoint = Literal["natural", "pre_intervention", "post_intervention", "replay", "reconstruction"]


# -- position policies ----------------------------------------------------------------------------------------------


class PositionPolicy(ContractModel):
    """A position-selection policy. ``purpose`` separates the physical capture policy from training selection."""

    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    purpose: Literal["physical_capture", "training_selection"]
    kind: Literal["every_processed_token", "fixed_interval", "causal_step_boundary", "explicit_positions"]
    scope: Literal["generated_processed", "prompt_and_generated_processed"] = "generated_processed"
    interval_tokens: Optional[PosStrictInt] = None
    interval_offset: Optional[NonNegStrictInt] = None   # first selected index within the scope
    boundary_detector_id: Optional[str] = None          # prefix-only detector (Q3); algorithm deferred to M6
    layers: Optional[list[NonNegStrictInt]] = None      # None = every layer of the model
    hook_site: HookSite = "resid_post"
    status: Literal["draft", "test", "approved"]
    # What the capture is declared to serve (M1.1). Only "primary_layer_sweep" can satisfy the approved all-layer
    # resid_post sweep; diagnostic or specialized subsets stay policy-relative but serve other operations.
    scientific_scope: Literal["primary_layer_sweep", "diagnostic", "specialized", "unspecified"] = "unspecified"

    @model_validator(mode="after")
    def _check(self) -> "PositionPolicy":
        if (self.kind == "fixed_interval") != (self.interval_tokens is not None):
            raise ValueError("interval_tokens is given exactly for fixed_interval policies")
        if self.interval_offset is not None and self.kind != "fixed_interval":
            raise ValueError("interval_offset applies to fixed_interval policies only")
        if (self.kind == "causal_step_boundary") != bool(self.boundary_detector_id):
            raise ValueError("a causal step-boundary policy names its prefix-only boundary detector")
        if self.layers is not None and (not self.layers or self.layers != sorted(set(self.layers))):
            raise ValueError("layers must be a non-empty sorted list of unique indices (or None for all)")
        if self.scientific_scope == "primary_layer_sweep" and (self.layers is not None or
                                                                self.purpose != "physical_capture"):
            raise ValueError("the primary layer sweep is a physical capture of every decoder layer (layers=None)")
        return self

    @property
    def deterministic(self) -> bool:
        """Selection is recomputable from the processed positions alone."""
        return self.kind in ("every_processed_token", "fixed_interval")


def scope_positions(policy: PositionPolicy, prompt_tokens: int, processed_generated: int) -> PositionSet:
    start = 0 if policy.scope == "prompt_and_generated_processed" else prompt_tokens
    return PositionSet.span(start, prompt_tokens + processed_generated)


def select_positions(policy: PositionPolicy, prompt_tokens: int, processed_generated: int) -> Optional[PositionSet]:
    """Positions a deterministic policy selects; ``None`` for detector- or list-declared policies."""
    scope = scope_positions(policy, prompt_tokens, processed_generated)
    if policy.kind == "every_processed_token":
        return scope
    if policy.kind == "fixed_interval":
        base = scope.ranges[0][0] if scope.ranges else 0
        k, o = policy.interval_tokens, policy.interval_offset or 0
        return PositionSet.of(p for p in scope.iter_positions() if (p - base) >= o and (p - base - o) % k == 0)
    return None


def capture_plan_digest(policy: PositionPolicy, layers: Sequence[int], num_layers: int, hidden_size: int) -> str:
    """Fixed before execution (recorded in the GenerationAttempt) so the expected set cannot be redefined later."""
    return content_digest({"policy": policy.model_dump(mode="json"), "layers": list(layers),
                           "num_layers": num_layers, "hidden_size": hidden_size})


# -- capture manifest -----------------------------------------------------------------------------------------------


class ExecutionExclusion(ContractModel):
    reason: Literal["emitted_not_processed", "post_termination_inactive_row", "artificial_padding",
                    "other_documented"]
    logical_positions: PositionSet = PositionSet()
    physical_computations: Optional[NonNegStrictInt] = None   # forwards that ran (overhead accounting)
    note: str = ""

    @model_validator(mode="after")
    def _check(self) -> "ExecutionExclusion":
        if self.reason == "artificial_padding" and not self.logical_positions.is_empty:
            raise ValueError("artificial padding has no logical position")
        if self.reason in ("post_termination_inactive_row", "artificial_padding") and self.physical_computations is None:
            raise ValueError("excluded computations record how many forwards physically ran (Q2 overhead)")
        if self.reason == "other_documented" and not self.note:
            raise ValueError("other exclusions are documented")
        if self.reason == "emitted_not_processed" and self.physical_computations not in (None, 0):
            raise ValueError("an emitted-but-unprocessed token had no forward computation")
        return self


class CaptureFailure(ContractModel):
    positions: PositionSet
    reason: str = Field(min_length=1)
    # M4.1 (C4.2): structured reference to the manifest's ``observation_failures[i]`` that explains these missing
    # coordinates (None only for historical records and for ``missing_without_failure_evidence``)
    observation_failure: Optional[NonNegStrictInt] = None


# M4 (D-208, D-209; corrected in M4.1 C1/C4): how an observation failure relates to the generation it observed.
#   isolated_capture_only - one of the explicitly classified capture-side failures in ISOLATED_FAILURE_RULES, raised
#                           by read-only observation code whose cause is confined to the capture infrastructure; the
#                           model forward completed unchanged; generation continues with a component disabled;
#   unclassified          - anything else (arbitrary observer exception, hook exception interrupting the forward,
#                           unexplained decoder-invocation anomaly, device/OOM error, attach or cleanup failure):
#                           generation integrity is NOT established by it.
FailureClassification = Literal["isolated_capture_only", "unclassified"]
FailureStage = Literal["attach", "before_forward", "hook", "model_forward", "after_forward", "finalization",
                     "cleanup"]

# The ONE shared isolation policy (M4.1 C4.1): runtime classification (activations.capture), record validation
# (ObservationFailureRecord) and acceptance (generation.natural) all use this table. reason -> (stages, component
# disabled). A missing or duplicate decoder-hook invocation is deliberately absent (M4.1 C1): its cause cannot be shown
# to be confined to observation, so it is unclassified.
ISOLATED_FAILURE_RULES: dict[str, tuple[frozenset, str]] = {
    "sink_capacity_exhausted": (frozenset({"hook"}), "capture"),   # reservation refused before any allocation
    "sink_write_rejected": (frozenset({"hook"}), "layer"),         # the sink explicitly refused one write
    "staged_data_modified": (frozenset({"finalization"}), "capture"),  # the sink's OWN copy changed (checksum)
}
ISOLATED_REASONS = frozenset(ISOLATED_FAILURE_RULES)
FORWARD_STAGES = frozenset({"before_forward", "hook", "model_forward", "after_forward", "finalization"})
# whether the model forward returned, implied by where the failure happened (None: no forward / not applicable)
_STAGE_MODEL_COMPLETED = {"before_forward": False, "model_forward": False, "after_forward": True,
                          "finalization": True, "attach": None, "cleanup": None}
_FORWARD_ID = re.compile(r"^(?P<session>.+)#(?P<index>\d+)$")


class LayerPositions(ContractModel):
    layer: NonNegStrictInt
    positions: PositionSet

    @model_validator(mode="after")
    def _check(self) -> "LayerPositions":
        if self.positions.is_empty:
            raise ValueError("a per-layer failure scope names its positions")
        return self


def forward_session(forward_id: str) -> Optional[str]:
    m = _FORWARD_ID.match(forward_id)
    return m.group("session") if m else None


class ObservationFailureRecord(ContractModel):
    """Evidence of one observation failure (M4, D-209; M4.1 C4): location, exact per-layer scope of the expected
    coordinates it made missing (``missing``; ``layers``/``positions`` are its unions, kept for readability), forward
    identity and whether the model forward completed. A failure that affected no expected coordinate has an empty
    scope. ``isolated_capture_only`` is accepted only in the combinations of :data:`ISOLATED_FAILURE_RULES`."""

    classification: FailureClassification
    stage: FailureStage
    reason: str = Field(min_length=1)               # objective code, e.g. sink_capacity_exhausted
    forward_id: Optional[str] = None                # session#index; None for attach/cleanup failures
    forward_index: Optional[NonNegStrictInt] = None
    execution_phases: list[Literal["prompt_prefill", "standard", "continuation"]] = []
    layers: list[NonNegStrictInt] = []
    positions: PositionSet = PositionSet()
    missing: list[LayerPositions] = []              # exact scope per layer (sorted by layer, unique)
    attempts: PosStrictInt = 1                      # operation attempts made (M4 never retries: 1)
    model_forward_completed: Optional[bool] = None  # None: not applicable (attach/cleanup)
    component_disabled: Literal["none", "layer", "capture"] = "none"
    quarantined_coordinates: NonNegStrictInt = 0    # observed vectors withheld from coverage (kept in-process)
    quarantined: list[LayerPositions] = []          # their exact per-layer scope (M4.1 C5)
    error: str = ""

    @model_validator(mode="after")
    def _check(self) -> "ObservationFailureRecord":
        if (self.forward_id is None) != (self.forward_index is None):
            raise ValueError("a forward is identified by id and index together")
        if self.forward_id is not None:
            m = _FORWARD_ID.match(self.forward_id)
            if m is None or int(m.group("index")) != self.forward_index:
                raise ValueError(f"forward id {self.forward_id!r} does not name forward index {self.forward_index}")
        if (self.stage in FORWARD_STAGES) != (self.forward_id is not None):
            raise ValueError(f"a {self.stage} failure {'needs' if self.stage in FORWARD_STAGES else 'has no'} "
                             "forward identity")
        for name, scope in (("missing", self.missing), ("quarantined", self.quarantined)):
            if [x.layer for x in scope] != sorted({x.layer for x in scope}):
                raise ValueError(f"{name} scope is sorted by layer, one entry per layer")
        if self.layers != [x.layer for x in self.missing]:
            raise ValueError("failure layers are exactly the layers of its missing-coordinate scope")
        union = PositionSet.empty()
        for x in self.missing:
            union = union.union(x.positions)
        if self.positions != union:
            raise ValueError("failure positions are exactly the union of its per-layer scope")
        if self.quarantined and sum(x.positions.count for x in self.quarantined) != self.quarantined_coordinates:
            raise ValueError("quarantined scope does not match the quarantined coordinate count")
        implied = (self.classification == "isolated_capture_only") if self.stage == "hook" \
            else _STAGE_MODEL_COMPLETED[self.stage]
        if self.model_forward_completed != implied:
            raise ValueError(f"a {self.classification} {self.stage} failure implies model_forward_completed="
                             f"{implied}, not {self.model_forward_completed}")
        if self.classification == "isolated_capture_only":
            rule = ISOLATED_FAILURE_RULES.get(self.reason)
            if rule is None:
                raise ValueError(f"{self.reason!r} is not an isolated capture-only failure reason "
                                 f"({sorted(ISOLATED_REASONS)})")
            stages, disabled = rule
            if self.stage not in stages:
                raise ValueError(f"{self.reason} cannot arise at stage {self.stage} (only {sorted(stages)})")
            if self.component_disabled != disabled:
                raise ValueError(f"{self.reason} disables the {disabled}, not {self.component_disabled!r}")
            if not self.missing:
                raise ValueError("an isolated failure makes at least the coordinate it failed on missing")
            if disabled == "layer" and len(self.layers) != 1:
                raise ValueError("a layer-disabling failure is scoped to exactly one layer")
        elif self.component_disabled != "none":
            raise ValueError("an unclassified failure interrupts or invalidates; it never disables a component")
        return self


class LayerCoverage(ContractModel):
    layer: NonNegStrictInt
    captured: PositionSet
    failures: list[CaptureFailure] = []

    @property
    def missing(self) -> PositionSet:
        out = PositionSet.empty()
        for f in self.failures:
            out = out.union(f.positions)
        return out


class ExecutionLayout(ContractModel):
    """Physical execution coordinates: provenance and debugging only, never the scientific identity."""

    batch_size: Optional[PosStrictInt] = None
    batch_row: Optional[NonNegStrictInt] = None
    left_padding: Optional[NonNegStrictInt] = None
    cache_offset: Optional[int] = None


def capture_manifest_id(trace_id: str, attempt_id: Optional[str], origin: str, capture_point: str,
                        intervention_context_id: Optional[str], application_index: Optional[int],
                        plan_sha256: str) -> str:
    return artifact_id("capture_manifest", {"trace": trace_id, "attempt": attempt_id, "origin": origin,
                                            "point": capture_point, "context": intervention_context_id,
                                            "index": application_index, "plan": plan_sha256})


@register_record
class CaptureManifest(Record):
    """Schema v2 (M4, D-210): ``captured_dtype`` is ``None`` exactly when no captured coordinate exists and no eligible
    tensor dtype was observed (``dtype_source='not_observed'``): a legitimately empty expected scope or a total
    capture failure. Any captured coordinate requires the observed dtype. ``observation_failures`` carries the
    structured failure evidence. v1 records (always with a dtype) are upgraded unchanged."""

    schema_name: Literal["capture_manifest"] = "capture_manifest"
    schema_version: Literal[2] = 2

    capture_manifest_id: str = Field(pattern=CAP_PATTERN)
    trace_id: str = Field(pattern=r"^(rtrace|trace)_[0-9a-f]{24}$")
    attempt_id: Optional[str] = Field(default=None, pattern=ATT_PATTERN)
    model_id: str = Field(min_length=1)
    model_revision: Optional[str]
    tokenizer_revision: Optional[str] = None
    num_layers: PosStrictInt
    hidden_size: PosStrictInt
    activation_origin: ActivationOrigin
    capture_point: CapturePoint
    intervention_context_id: Optional[str] = Field(default=None, pattern=ICTX_PATTERN)
    capture_application_index: Optional[NonNegStrictInt] = None   # operation a pre/post capture is relative to
    replay_validation_ref: Optional[str] = None
    policy: PositionPolicy
    capture_plan_sha256: Sha256Hex
    expected_layers: list[NonNegStrictInt]
    prompt_token_count: PosStrictInt
    emitted_generated_tokens: NonNegStrictInt
    processed_generated_tokens: NonNegStrictInt
    expected_positions: PositionSet
    selection_record_ref: Optional[str] = None     # detector / explicit-list output for non-deterministic policies
    # Independent verification of that selection record is runtime work (M4/M6); until then it stays "unverified".
    selection_record_status: Optional[Literal["unverified", "verified"]] = None
    layers: list[LayerCoverage]
    exclusions: list[ExecutionExclusion] = []
    captured_dtype: Optional[TensorDtype]
    dtype_source: Literal["observed_tensor", "declared", "not_observed"]
    execution_layout: Optional[ExecutionLayout] = None
    capture_status: Literal["complete", "incomplete", "failed", "not_applicable"]
    observation_failures: list[ObservationFailureRecord] = []
    details: dict[str, JsonValue] = {}
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "CaptureManifest":
        self._check_origin()
        self._check_plan()
        self._check_positions()
        self._check_coverage()
        self._check_dtype()
        self._check_failures()
        expected_id = capture_manifest_id(self.trace_id, self.attempt_id, self.activation_origin, self.capture_point,
                                          self.intervention_context_id, self.capture_application_index,
                                          self.capture_plan_sha256)
        if self.capture_manifest_id != expected_id:
            raise ValueError(f"capture_manifest_id must be derived from trace, attempt and capture context "
                             f"({expected_id})")
        ensure_scientific_model_pins(self.provenance.namespace, model_revision=self.model_revision,
                                     tokenizer_revision=self.tokenizer_revision)
        return self

    def _check_origin(self) -> None:
        o, cp = self.activation_origin, self.capture_point
        if o == "original_generation":
            if cp not in ("natural", "pre_intervention", "post_intervention"):
                raise ValueError(f"original-generation activations cannot have capture point {cp!r}")
            if self.attempt_id is None:
                raise ValueError("original-generation activations name their generation attempt")
            if self.dtype_source not in ("observed_tensor", "not_observed"):
                raise ValueError("the native dtype of original activations is observed from the tensor, "
                                 "never assumed from the weight dtype")
        elif o == "replay" and cp != "replay":
            raise ValueError("replay-derived activations have capture point 'replay'")
        elif o == "reconstructed" and cp != "reconstruction":
            raise ValueError("reconstructed activations have capture point 'reconstruction'")
        elif o == "unknown_historical" and cp != "natural":
            raise ValueError("unknown historical activations carry no intervention or replay claim")
        if cp in ("pre_intervention", "post_intervention"):
            if self.intervention_context_id is None or self.capture_application_index is None:
                raise ValueError("intervention captures name their context and operation")
        elif self.intervention_context_id is not None or self.capture_application_index is not None:
            raise ValueError("only pre/post-intervention captures reference an intervention operation")
        if o == "replay" and self.replay_validation_ref is None and self.provenance.namespace != "test":
            raise ValueError("scientific replay-derived activations cite their separate validation")

    def _check_plan(self) -> None:
        if self.policy.purpose != "physical_capture":
            raise ValueError("a capture manifest is governed by a physical_capture policy")
        layers = self.policy.layers if self.policy.layers is not None else list(range(self.num_layers))
        if self.expected_layers != layers:
            raise ValueError(f"expected_layers {self.expected_layers} differ from the policy's layers {layers}")
        if any(L >= self.num_layers for L in self.expected_layers):
            raise ValueError(f"layer index out of range for a {self.num_layers}-layer model")
        if self.capture_plan_sha256 != capture_plan_digest(self.policy, self.expected_layers, self.num_layers,
                                                           self.hidden_size):
            raise ValueError("capture_plan_sha256 does not match the policy, layers and model dimensions")

    def _check_positions(self) -> None:
        P, G, Gp = self.prompt_token_count, self.emitted_generated_tokens, self.processed_generated_tokens
        if Gp > G:
            raise ValueError("processed generated tokens cannot exceed emitted tokens")
        scope = scope_positions(self.policy, P, Gp)
        if not self.expected_positions.issubset(scope):
            raise ValueError("expected positions must be processed positions inside the policy scope "
                             "(emitted-but-unprocessed, post-termination and padding positions are never expected)")
        recomputed = select_positions(self.policy, P, Gp)
        if recomputed is not None and recomputed != self.expected_positions:
            raise ValueError("expected positions differ from what the capture policy selects; the expected set "
                             "cannot be redefined after capture")
        if recomputed is None and not self.selection_record_ref:
            raise ValueError("a detector- or list-declared expected set references its selection record")
        if (self.selection_record_ref is None) != (self.selection_record_status is None):
            raise ValueError("a selection record is referenced together with its verification status")
        unprocessed = PositionSet.span(P + Gp, P + G)
        declared = [e for e in self.exclusions if e.reason == "emitted_not_processed"]
        if unprocessed.is_empty:
            if declared:
                raise ValueError("no emitted-but-unprocessed token exists")
        elif len(declared) != 1 or declared[0].logical_positions != unprocessed:
            raise ValueError(f"emitted-but-unprocessed positions {unprocessed.ranges} must be recorded explicitly")
        processed = PositionSet.span(0, P + Gp)
        for e in self.exclusions:
            if not e.logical_positions.isdisjoint(self.expected_positions):
                raise ValueError(f"{e.reason} positions overlap the expected capture set")
            if e.reason == "post_termination_inactive_row" and not e.logical_positions.isdisjoint(processed):
                raise ValueError("post-termination computations lie outside the active trajectory")

    def _check_coverage(self) -> None:
        got = [c.layer for c in self.layers]
        if got != self.expected_layers:
            raise ValueError(f"layer coverage {got} must list every expected layer once, in order")
        for c in self.layers:
            if not c.captured.issubset(self.expected_positions):
                raise ValueError(f"layer {c.layer}: captured positions outside the expected set (padding, "
                                 "post-termination or unselected positions are not primary activations)")
            missing = c.missing
            if not missing.isdisjoint(c.captured):
                raise ValueError(f"layer {c.layer}: a position cannot be both captured and failed")
            if c.captured.union(missing) != self.expected_positions:
                raise ValueError(f"layer {c.layer}: every expected position is captured or has a declared failure")
            for f in c.failures:
                if f.positions.is_empty:
                    raise ValueError("a failure names its positions")
        if self.capture_status != completeness_status(self):
            raise ValueError(f"capture_status {self.capture_status!r} contradicts the coverage "
                             f"({completeness_status(self)!r})")

    def _check_dtype(self) -> None:
        captured = captured_coordinate_count(self)
        if (self.captured_dtype is None) != (self.dtype_source == "not_observed"):
            raise ValueError("captured_dtype is absent exactly when no tensor dtype was observed (not_observed)")
        if self.captured_dtype is None and captured:
            raise ValueError("captured coordinates exist: their observed tensor dtype is required (never omitted, "
                             "never assumed from the weight dtype)")

    def _check_failures(self) -> None:
        fails = self.observation_failures
        for f in fails:
            if not set(f.layers) <= set(self.expected_layers):
                raise ValueError(f"observation failure names layers {f.layers} outside the expected layers")
            if not f.positions.issubset(self.expected_positions):
                raise ValueError("observation failure positions lie outside the expected set")
        if fails and self.activation_origin != "original_generation":
            raise ValueError("observation-failure evidence describes an original execution")
        sessions = {forward_session(f.forward_id) for f in fails if f.forward_id is not None}
        if len(sessions) > 1:
            raise ValueError(f"observation failures name forwards of several sessions {sorted(sessions)}")
        # M4.1 C4.2: exact, structured attribution - every coverage failure that references a record carries the
        # record's reason, and per (record, layer) the referenced positions equal the record's own scope exactly
        attributed: dict[tuple[int, int], PositionSet] = {}
        for c in self.layers:
            for cf in c.failures:
                i = cf.observation_failure
                if i is None:
                    if fails and cf.reason != "missing_without_failure_evidence":
                        raise ValueError(f"layer {c.layer}: missing coordinates ({cf.reason}) reference no "
                                         "observation failure")
                    continue
                if i >= len(fails):
                    raise ValueError(f"layer {c.layer}: references observation failure {i}, which does not exist")
                if cf.reason != fails[i].reason:
                    raise ValueError(f"layer {c.layer}: missing-coordinate reason {cf.reason!r} differs from "
                                     f"observation failure {i} ({fails[i].reason!r})")
                key = (i, c.layer)
                prev = attributed.get(key, PositionSet.empty())
                if not prev.isdisjoint(cf.positions):
                    raise ValueError(f"layer {c.layer}: coordinates attributed twice to failure {i}")
                attributed[key] = prev.union(cf.positions)
        for i, f in enumerate(fails):
            scope = {x.layer: x.positions for x in f.missing}
            mine = {L: ps for (j, L), ps in attributed.items() if j == i}
            if scope != mine:
                raise ValueError(f"observation failure {i} ({f.reason}): its per-layer scope differs from the "
                                 "missing coordinates attributed to it")


def expected_coordinate_count(m: CaptureManifest) -> int:
    return len(m.expected_layers) * m.expected_positions.count


def captured_coordinate_count(m: CaptureManifest) -> int:
    return sum(c.captured.count for c in m.layers)


def completeness_status(m: CaptureManifest) -> str:
    expected = expected_coordinate_count(m)
    if expected == 0:
        return "not_applicable"
    captured = captured_coordinate_count(m)
    if captured == expected:
        return "complete"
    return "failed" if captured == 0 else "incomplete"


def completeness(m: CaptureManifest) -> dict[str, Any]:
    """Per-layer and aggregate completeness against the declared expected set. ``None`` when nothing was expected
    (never a misleading 100 %)."""
    expected = m.expected_positions.count
    per_layer = {c.layer: (None if expected == 0 else Fraction(c.captured.count, expected)) for c in m.layers}
    total = expected_coordinate_count(m)
    return {"status": completeness_status(m), "expected_coordinates": total,
            "captured_coordinates": captured_coordinate_count(m),
            "aggregate": None if total == 0 else Fraction(captured_coordinate_count(m), total),
            "per_layer": per_layer}


# -- training-position resolution against a capture -----------------------------------------------------------------


def resolve_training_positions(m: CaptureManifest, layer: int, requested: PositionSet) -> dict[str, PositionSet]:
    """Split training positions requested at ``layer`` by availability in an existing capture (no copies)."""
    coverage = next((c for c in m.layers if c.layer == layer), None)
    processed = PositionSet.span(0, m.prompt_token_count + m.processed_generated_tokens)
    not_processed = requested.difference(processed)
    rest = requested.intersection(processed)
    if coverage is None:
        return {"available": PositionSet.empty(), "not_selected_by_capture_policy": rest,
                "unexpectedly_missing": PositionSet.empty(), "not_processed": not_processed}
    return {"available": rest.intersection(coverage.captured),
            "not_selected_by_capture_policy": rest.difference(m.expected_positions),
            "unexpectedly_missing": rest.intersection(coverage.missing),
            "not_processed": not_processed}


# -- activation coordinates ----------------------------------------------------------------------------------------


class PhysicalCoordinate(ContractModel):
    batch_row: Optional[NonNegStrictInt] = None
    tensor_position: Optional[NonNegStrictInt] = None
    cache_position: Optional[NonNegStrictInt] = None


class ActivationCoordinate(ContractModel):
    """The scientific identity of one activation vector. Physical coordinates are provenance only."""

    capture_manifest_id: str = Field(pattern=CAP_PATTERN)
    trace_id: str
    attempt_id: Optional[str]
    activation_origin: ActivationOrigin
    capture_point: CapturePoint
    layer: NonNegStrictInt
    logical_position: NonNegStrictInt
    generated_position: Optional[NonNegStrictInt]   # None for prompt positions
    phase: Literal["prefill", "decode"]
    physical: Optional[PhysicalCoordinate] = None

    @property
    def coordinate_id(self) -> str:
        return artifact_id("activation_coordinate", {
            "manifest": self.capture_manifest_id, "trace": self.trace_id, "attempt": self.attempt_id,
            "origin": self.activation_origin, "point": self.capture_point, "layer": self.layer,
            "position": self.logical_position})


def activation_coordinate(m: CaptureManifest, layer: int, logical_position: int,
                          physical: Optional[PhysicalCoordinate] = None) -> ActivationCoordinate:
    coverage = next((c for c in m.layers if c.layer == layer), None)
    if layer >= m.num_layers or coverage is None:
        raise SchemaError(f"layer {layer} is not captured by {m.capture_manifest_id}")
    if logical_position not in coverage.captured:
        raise SchemaError(f"position {logical_position} at layer {layer} was not captured")
    P = m.prompt_token_count
    return ActivationCoordinate(
        capture_manifest_id=m.capture_manifest_id, trace_id=m.trace_id, attempt_id=m.attempt_id,
        activation_origin=m.activation_origin, capture_point=m.capture_point, layer=layer,
        logical_position=logical_position, generated_position=logical_position - P if logical_position >= P else None,
        phase="prefill" if logical_position < P else "decode", physical=physical)


# -- storage index --------------------------------------------------------------------------------------------------


class StoredEncoding(ContractModel):
    """How the logical tensor dtype is represented physically. Bit reinterpretation (e.g. bf16 stored as uint16 bit
    patterns) is lossless byte-level encoding; a numeric cast is a value conversion."""

    logical_dtype: TensorDtype
    container_dtype: ContainerDtype
    conversion: Literal["none", "bit_reinterpretation", "numeric_cast"]
    compression: Optional[str] = None               # lossless codec id; unset = none (no format selected, D-041)

    @model_validator(mode="after")
    def _check(self) -> "StoredEncoding":
        if self.conversion == "none" and self.container_dtype != self.logical_dtype:
            raise ValueError("conversion 'none' stores the logical dtype itself")
        if self.conversion == "bit_reinterpretation" and self.container_dtype != "raw_bytes" and \
                _BITS[self.container_dtype] != _BITS[self.logical_dtype]:
            raise ValueError("bit reinterpretation needs a container of the same bit width")
        if self.conversion == "numeric_cast" and self.container_dtype in ("raw_bytes",):
            raise ValueError("a numeric cast targets a numeric dtype")
        return self

    @property
    def lossless(self) -> bool:
        if self.conversion in ("none", "bit_reinterpretation"):
            return True
        return (self.logical_dtype, self.container_dtype) in _EXACT_WIDENING

    @property
    def preserves_native_bits(self) -> bool:
        return self.conversion in ("none", "bit_reinterpretation")


class ShardRef(ContractModel):
    shard_id: str = Field(min_length=1)
    provider_ref: str = Field(min_length=1)         # provider-independent reference, resolved by the M5 adapter
    format_tag: str = Field(min_length=1)           # benchmark candidate tag; no production format is selected
    sha256: Optional[Sha256Hex] = None


class ActivationBlock(ContractModel):
    block_id: str = Field(min_length=1)
    layer: NonNegStrictInt
    positions: PositionSet
    shape: list[PosStrictInt] = Field(min_length=2, max_length=2)
    shard_id: str = Field(min_length=1)
    locator: dict[str, JsonValue] = {}              # format-specific (tensor name, offsets, chunk keys …)
    sha256: Optional[Sha256Hex] = None
    integrity: Literal["not_verified", "verified", "corrupted", "missing"] = "not_verified"

    @model_validator(mode="after")
    def _check(self) -> "ActivationBlock":
        if self.positions.is_empty:
            raise ValueError("a block stores at least one position")
        if self.shape[0] != self.positions.count:
            raise ValueError("block shape[0] must equal the number of stored positions")
        if self.integrity == "verified" and self.sha256 is None:
            raise ValueError("a verified block has a checksum")
        return self


def activation_index_id(capture_manifest_id: str, encoding: StoredEncoding, shards: Sequence[ShardRef],
                        blocks: Sequence[ActivationBlock]) -> str:
    """Binds block contents (layer, positions, shape, shard, locator, checksum) - not the mutable integrity state."""
    rows = sorted(content_digest(b.model_dump(mode="json", exclude={"integrity"})) for b in blocks)
    return artifact_id("activation_index", {"manifest": capture_manifest_id,
                                            "encoding": encoding.model_dump(mode="json"),
                                            "shards": sorted(content_digest(s.model_dump(mode="json")) for s in shards),
                                            "blocks": rows})


@register_record
class ActivationIndex(Record):
    schema_name: Literal["activation_index"] = "activation_index"
    schema_version: Literal[1] = 1

    index_id: str = Field(pattern=r"^aidx_[0-9a-f]{24}$")
    capture_manifest_id: str = Field(pattern=CAP_PATTERN)
    trace_id: str
    attempt_id: Optional[str] = None
    activation_origin: ActivationOrigin
    hidden_size: PosStrictInt
    encoding: StoredEncoding
    shards: list[ShardRef] = []
    blocks: list[ActivationBlock] = []
    integrity: Literal["not_verified", "verified", "corrupted", "incomplete_artifact"]
    publication: Literal["staged", "committed", "published", "withdrawn"]
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ActivationIndex":
        if self.index_id != activation_index_id(self.capture_manifest_id, self.encoding, self.shards, self.blocks):
            raise ValueError("index_id must be derived from the manifest, encoding, shards and block contents")
        if self.activation_origin == "original_generation" and not self.encoding.preserves_native_bits:
            raise ValueError("original activations are stored losslessly in their native dtype bits "
                             "(no numeric conversion, D-148)")
        shard_ids = [s.shard_id for s in self.shards]
        if len(shard_ids) != len(set(shard_ids)):
            raise ValueError("duplicate shard id")
        block_ids = [b.block_id for b in self.blocks]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("duplicate block id")
        by_layer: dict[int, PositionSet] = defaultdict(PositionSet.empty)
        for b in self.blocks:
            if b.shard_id not in shard_ids:
                raise ValueError(f"block {b.block_id} references unknown shard {b.shard_id}")
            if b.shape[1] != self.hidden_size:
                raise ValueError(f"block {b.block_id}: hidden dimension {b.shape[1]} != {self.hidden_size}")
            if not by_layer[b.layer].isdisjoint(b.positions):
                raise ValueError(f"layer {b.layer}: two blocks store the same logical coordinate")
            by_layer[b.layer] = by_layer[b.layer].union(b.positions)
        block_states = {b.integrity for b in self.blocks}
        if self.integrity == "verified" and (block_states - {"verified"} or any(s.sha256 is None for s in self.shards)):
            raise ValueError("a verified index has verified blocks and checksummed shards")
        if self.integrity != "corrupted" and "corrupted" in block_states:
            raise ValueError("a corrupted block makes the index corrupted")
        if self.publication in ("committed", "published") and any(b.sha256 is None for b in self.blocks):
            raise ValueError("committed and published artifacts carry block checksums")
        return self

    def coverage(self) -> dict[int, PositionSet]:
        out: dict[int, PositionSet] = defaultdict(PositionSet.empty)
        for b in self.blocks:
            out[b.layer] = out[b.layer].union(b.positions)
        return dict(out)


@register_record
class ScientificEligibilityAssessment(Record):
    """Supervised-use eligibility of a capture, decided after annotation (M6). Absent record = unknown."""

    schema_name: Literal["scientific_eligibility_assessment"] = "scientific_eligibility_assessment"
    schema_version: Literal[1] = 1

    assessment_id: str = Field(pattern=r"^elig_[0-9a-f]{24}$")
    capture_manifest_id: str = Field(pattern=CAP_PATTERN)
    status: Literal["eligible", "partially_eligible", "ineligible"]
    per_task: dict[str, Literal["eligible", "ineligible", "not_applicable"]] = {}
    reasons: list[str] = []
    policy_id: str = Field(min_length=1)
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ScientificEligibilityAssessment":
        if self.status != "eligible" and not self.reasons:
            raise ValueError("partial or ineligible assessments state why")
        if self.assessment_id != eligibility_assessment_id(self.capture_manifest_id, self.policy_id, self.status,
                                                           self.per_task):
            raise ValueError("assessment_id must be derived from the manifest, policy and verdict")
        return self


def eligibility_assessment_id(capture_manifest_id: str, policy_id: str, status: str, per_task: dict) -> str:
    return artifact_id("eligibility_assessment", {"manifest": capture_manifest_id, "policy": policy_id,
                                                  "status": status, "per_task": dict(sorted(per_task.items()))})


def capture_validation_pending(manifest: CaptureManifest) -> list[str]:
    """Validations a contract cannot complete; the capture is not scientifically validated while any remain."""
    out = []
    if manifest.selection_record_status == "unverified":
        out.append("detector/list selection record not independently verified (runtime check, M4/M6)")
    if manifest.activation_origin != "original_generation":
        out.append(f"activation origin {manifest.activation_origin} is not original generation")
    if manifest.dtype_source == "declared":
        out.append("dtype declared, not observed from the tensor")
    elif manifest.dtype_source == "not_observed":
        out.append("no eligible tensor was observed (no captured dtype)")
    if manifest.observation_failures:
        out.append(f"{len(manifest.observation_failures)} recorded observation failure(s)")
    return out


def primary_sweep_status(manifest: CaptureManifest, model_cfg) -> dict[str, Any]:
    """Whether a capture can serve the approved primary layer-wise sweep (all decoder layers at resid_post). This is
    separate from policy-relative completeness: a complete subset capture is still not a primary sweep."""
    reasons = []
    if manifest.policy.scientific_scope != "primary_layer_sweep":
        reasons.append(f"declared scope is {manifest.policy.scientific_scope}, not primary_layer_sweep")
    arch = getattr(model_cfg, "architecture", None)
    if arch is None or manifest.expected_layers != list(range(arch.num_hidden_layers)):
        reasons.append("not every decoder layer of the model is expected")
    if manifest.policy.hook_site != "resid_post":
        reasons.append("hook site is not resid_post")
    if completeness_status(manifest) != "complete":
        reasons.append(f"capture is {completeness_status(manifest)}")
    reasons += capture_validation_pending(manifest)
    return {"satisfies_primary_sweep": not reasons, "reasons": reasons}


def activation_status(manifest: CaptureManifest, index: Optional[ActivationIndex] = None,
                      eligibility: Optional[ScientificEligibilityAssessment] = None) -> dict[str, Any]:
    """The independent validation dimensions; there is deliberately no combined 'valid' flag."""
    if index is not None and index.capture_manifest_id != manifest.capture_manifest_id:
        raise SchemaError("index belongs to another capture manifest")
    if eligibility is not None and eligibility.capture_manifest_id != manifest.capture_manifest_id:
        raise SchemaError("eligibility assessment belongs to another capture manifest")
    return {
        "capture_completeness": completeness(manifest)["status"],
        "storage_integrity": index.integrity if index is not None else "not_stored",
        "publication": index.publication if index is not None else "not_stored",
        "activation_origin": manifest.activation_origin,
        "scientific_eligibility": eligibility.status if eligibility is not None else "unknown",
    }


# -- cross-record validators ----------------------------------------------------------------------------------------


def check_manifest_against_attempt(manifest: CaptureManifest, attempt) -> None:
    """The expected set comes from the capture plan declared in the attempt *before* execution."""
    if manifest.attempt_id != attempt.attempt_id:
        raise SchemaError("capture manifest names a different attempt")
    if attempt.capture_plan_sha256 is None:
        raise SchemaError(f"{attempt.attempt_id} declared no capture plan")
    if manifest.capture_plan_sha256 != attempt.capture_plan_sha256 or manifest.policy.policy_id != \
            attempt.capture_policy_id:
        raise SchemaError("the capture policy differs from the plan declared before execution "
                          "(the expected set cannot be redefined to hide missing activations)")
    if manifest.capture_manifest_id not in attempt.capture_manifest_ids:
        raise SchemaError("the attempt does not list this capture manifest")
    if manifest.model_revision != attempt.model_revision or manifest.tokenizer_revision != attempt.tokenizer_revision:
        raise SchemaError("model or tokenizer revision differs from the attempt")
    if (manifest.provenance.namespace, manifest.provenance.synthetic) != \
            (attempt.provenance.namespace, attempt.provenance.synthetic):
        raise SchemaError("capture manifest and attempt belong to different namespaces")
    original = manifest.activation_origin == "original_generation"
    for name in ("emitted_generated_tokens", "processed_generated_tokens"):
        expected = getattr(attempt, name)
        if expected is None:
            if original:   # an absent value is never a wildcard for original activations
                raise SchemaError(f"the attempt does not record {name}; original-capture accounting cannot be checked")
        elif getattr(manifest, name) != expected:
            raise SchemaError(f"{name} differs from the attempt")
    if original and attempt.status == "completed" and attempt.trace_id != manifest.trace_id:
        raise SchemaError("the completed attempt names a different trace")


def check_manifest_against_trace(manifest: CaptureManifest, trace) -> None:
    """Original-generation activations belong to a revised-pipeline trace that lists them, with matching token
    accounting; nothing can be declared original for a historical (migrated) trace."""
    if manifest.trace_id != trace.trace_id:
        raise SchemaError("capture manifest names a different trace")
    if manifest.prompt_token_count != len(trace.prompt_token_ids) or \
            manifest.emitted_generated_tokens != trace.generation_length:
        raise SchemaError("token counts differ from the trace")
    if trace.processed_generated_tokens is None:
        if manifest.activation_origin == "original_generation":
            raise SchemaError("the trace does not record processed tokens; original-capture accounting cannot be checked")
    elif manifest.processed_generated_tokens != trace.processed_generated_tokens:
        raise SchemaError("processed-token accounting differs from the trace")
    if manifest.model_id != trace.model_id or manifest.model_revision != trace.model_revision or \
            manifest.tokenizer_revision != trace.tokenizer_revision:
        raise SchemaError("model identity, model revision or tokenizer revision differs from the trace")
    if (manifest.provenance.namespace, manifest.provenance.synthetic) != \
            (trace.provenance.namespace, trace.provenance.synthetic):
        raise SchemaError("capture manifest and trace belong to different namespaces")
    if manifest.activation_origin == "original_generation":
        if trace.trace_origin != "revised_pipeline" or trace.binding is None:
            raise SchemaError("original-generation activations require a revised-pipeline trace with provenance")
        if manifest.attempt_id != trace.binding.attempt_id:
            raise SchemaError("capture attempt differs from the trace's attempt")
        if manifest.capture_manifest_id not in trace.capture_manifest_ids:
            raise SchemaError("the trace does not list this capture manifest")
        if manifest.capture_point == "natural" and trace.generation_kind not in ("natural", "controlled"):
            raise SchemaError("an intervention-generated trace has no natural-capture activations")
        # v2 (D-210; v1 traces are upgraded on load and never claimed a non-complete capture as captured)
        if trace.activation_capture != TRACE_CAPTURE_STATE[manifest.capture_status]:
            raise SchemaError(f"trace activation_capture {trace.activation_capture!r} contradicts the capture status "
                              f"{manifest.capture_status!r} (an incomplete capture is never presented as captured)")


def check_manifest_against_model(manifest: CaptureManifest, model_cfg) -> None:
    """Dimensions come from the referenced model configuration (32 x 4096 for the pinned subject model)."""
    arch = model_cfg.architecture
    if arch is None or manifest.model_id != model_cfg.id:
        raise SchemaError("manifest model does not match the configuration")
    if manifest.num_layers != arch.num_hidden_layers or manifest.hidden_size != arch.hidden_size:
        raise SchemaError(f"manifest dimensions {manifest.num_layers}x{manifest.hidden_size} differ from "
                          f"{model_cfg.id} ({arch.num_hidden_layers}x{arch.hidden_size})")
    if manifest.model_revision != model_cfg.revision or manifest.tokenizer_revision != model_cfg.tokenizer_revision:
        raise SchemaError("manifest model or tokenizer revision differs from the pinned configuration")


def check_manifest_against_context(manifest: CaptureManifest, context: InterventionCaptureContext) -> None:
    if manifest.intervention_context_id != context.context_id or manifest.attempt_id != context.attempt_id:
        raise SchemaError("capture manifest and intervention context do not match")
    idx = manifest.capture_application_index
    if idx is None or not any(o.application_index == idx for o in context.operations):
        raise SchemaError("capture refers to an operation that is not in the context")
    if not any(cp.capture_point == manifest.capture_point and cp.application_index == idx
               for cp in context.capture_points):
        raise SchemaError("the context does not declare this capture point")


def check_index_against_manifest(index: ActivationIndex, manifest: CaptureManifest) -> None:
    """Stored coverage equals the captured coverage (no extra or silently dropped coordinates)."""
    if index.capture_manifest_id != manifest.capture_manifest_id or index.trace_id != manifest.trace_id or \
            index.attempt_id != manifest.attempt_id or index.activation_origin != manifest.activation_origin:
        raise SchemaError("activation index and capture manifest disagree on identity or origin")
    if manifest.captured_dtype is None:
        raise SchemaError("the capture manifest observed no tensor; no activation index can store its coordinates")
    if index.encoding.logical_dtype != manifest.captured_dtype:
        raise SchemaError(f"stored logical dtype {index.encoding.logical_dtype} differs from the captured dtype "
                          f"{manifest.captured_dtype}")
    if index.hidden_size != manifest.hidden_size:
        raise SchemaError("hidden size differs between index and manifest")
    if (index.provenance.namespace, index.provenance.synthetic) !=             (manifest.provenance.namespace, manifest.provenance.synthetic):
        raise SchemaError("activation index and capture manifest belong to different namespaces")
    stored = index.coverage()
    for c in manifest.layers:
        if stored.get(c.layer, PositionSet.empty()) != c.captured:
            raise SchemaError(f"layer {c.layer}: stored coordinates differ from captured coordinates")
    extra = sorted(set(stored) - {c.layer for c in manifest.layers})
    if extra:
        raise SchemaError(f"stored layers {extra} were not captured")


def check_no_duplicate_coordinates(manifests: Sequence[CaptureManifest]) -> None:
    """Two captures of the same (trace, attempt, origin, capture context) may not both claim a coordinate."""
    groups: dict[tuple, list[CaptureManifest]] = defaultdict(list)
    for m in manifests:
        groups[(m.trace_id, m.attempt_id, m.activation_origin, m.capture_point, m.intervention_context_id,
                m.capture_application_index)].append(m)
    for key, ms in groups.items():
        seen: dict[int, PositionSet] = defaultdict(PositionSet.empty)
        for m in ms:
            for c in m.layers:
                if not seen[c.layer].isdisjoint(c.captured):
                    raise SchemaError(f"duplicate activation coordinates at layer {c.layer} for {key}")
                seen[c.layer] = seen[c.layer].union(c.captured)


# Trace-level summary of a natural original capture (ReasoningTrace v2, D-210).
def forward_index_of_position(prompt_tokens: int, logical_position: int) -> int:
    """M3 decoding-session convention (D-203): the prefill is forward 0 and processes ``[0, P)``; decode forward
    ``k + 1`` processes generated token ``k`` at logical ``P + k``. One session runs one attempt's forwards."""
    return 0 if logical_position < prompt_tokens else logical_position - prompt_tokens + 1


def failure_forward_problems(m: CaptureManifest) -> list[str]:
    """Consistency of failure attribution with the forward in which each failure occurred (M4.1 C4.2): a failure
    explains only coordinates of its own or later forwards, and every expected coordinate of a later forward at a
    component disabled by an isolated failure is missing and attributed to a disabling failure (never captured)."""
    out: list[str] = []
    P = m.prompt_token_count
    fails = m.observation_failures
    captured = {c.layer: c.captured for c in m.layers}
    attributed = {(c.layer, p): cf.observation_failure for c in m.layers for cf in c.failures
                  for p in cf.positions.iter_positions()}
    for i, f in enumerate(fails):
        if f.forward_index is None:
            continue
        # M5 (M4.1 deferred case B): a forward-local failure is bound to a forward that existed, in its phase, and
        # claims neither historical nor (unless it disabled a component) future coordinates
        if f.forward_index > m.processed_generated_tokens:
            out.append(f"observation failure {i} names forward {f.forward_index}, but only forwards 0.."
                       f"{m.processed_generated_tokens} were processed")
        if f.execution_phases and ("prompt_prefill" in f.execution_phases) != (f.forward_index == 0):
            out.append(f"observation failure {i}: execution phases {f.execution_phases} contradict forward "
                       f"{f.forward_index} (the prompt prefill is forward 0, and only forward 0)")
        for x in f.missing:
            early = [p for p in x.positions.iter_positions() if forward_index_of_position(P, p) < f.forward_index]
            if early:
                out.append(f"observation failure {i} at forward {f.forward_index} claims layer {x.layer} positions "
                           f"{early[:5]} of earlier forwards")
            if f.component_disabled == "none":
                late = [p for p in x.positions.iter_positions() if forward_index_of_position(P, p) > f.forward_index]
                if late:
                    out.append(f"observation failure {i} at forward {f.forward_index} disabled no component but "
                               f"claims layer {x.layer} positions {late[:5]} of later forwards")
        if f.component_disabled == "none":
            continue
        disabled = list(m.expected_layers) if f.component_disabled == "capture" else list(f.layers)
        for p in m.expected_positions.iter_positions():
            fwd = forward_index_of_position(P, p)
            if fwd <= f.forward_index:
                continue
            for L in disabled:
                if p in captured.get(L, PositionSet.empty()):
                    out.append(f"layer {L} position {p} (forward {fwd}) is captured after failure {i} disabled "
                               f"the {f.component_disabled} at forward {f.forward_index}")
                    continue
                j = attributed.get((L, p))
                if j is None or fails[j].component_disabled == "none" or (fails[j].forward_index or 0) >= fwd:
                    out.append(f"layer {L} position {p} (forward {fwd}): missing after failure {i} disabled the "
                               f"{f.component_disabled}, but not attributed to a disabling failure")
    return out


TRACE_CAPTURE_STATE = {"complete": "captured", "incomplete": "partially_captured", "failed": "capture_failed",
                       "not_applicable": "no_expected_coordinates"}


@register_migration("capture_manifest", 1)
def _capture_manifest_v1_to_v2(data: dict) -> dict:
    """v1 records always carry an observed or declared dtype and no failure evidence: valid v2 records as-is."""
    data["schema_version"] = 2
    return data
