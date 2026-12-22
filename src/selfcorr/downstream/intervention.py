"""Intervention capture compatibility: activation states, causal feasibility and comparison semantics (M7-D11;
D-297; reuses :class:`~selfcorr.contracts.intervention.InterventionCaptureContext`, D-151).

* **States.** :func:`activation_state` classifies a capture manifest as ``natural``, ``pre_intervention`` or
  ``post_intervention`` (or replay / reconstruction) relative to an application index, listing the PRIOR operations
  whose effects a pre-intervention activation may already contain. Only ``natural`` original-generation captures
  without an intervention context are natural; :func:`~selfcorr.downstream.retrieval.check_natural_original` keeps
  everything else out of natural supervised and natural SAE populations.
* **Execution order.** :func:`check_execution_order` requires application indices to follow the forward order
  (earlier processed token first; within one token, lower layer first).
* **Causal feasibility.** :func:`causal_feasibility` states whether a trigger is available before an operation in a
  standard forward: an earlier layer of the same token, a pre-operation score at the same location, or any
  information for a LATER token are feasible; a later-layer detector for the same token needs recomputation or an
  extra forward, which is never authorized silently; a trigger after the operation's token is impossible. Retrospective
  annotation and offline-oracle triggers are never deployable inference triggers (D-298).
* **Comparisons.** :func:`check_comparison` distinguishes immediate pre/post differences, matched-prefix comparisons
  (identical processed token prefix required - equal indices are not equal prefixes), free-running trajectories
  after divergence (descriptive only, no matched counterfactual claim) and separately identified teacher-forced or
  replay analyses.

Nothing here executes, schedules or selects an intervention, coefficient, threshold, timing or layer.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

from pydantic import Field

from ..contracts.base import ContractModel
from ..contracts.common import NonNegStrictInt
from ..errors import SafetyGateError
from .readiness import require_m7_operation


class InterventionRefused(SafetyGateError):
    pass


class ActivationState(ContractModel):
    kind: Literal["natural", "pre_intervention", "post_intervention", "replay", "reconstruction"]
    natural: bool
    application_index: Optional[NonNegStrictInt] = None
    operation_id: Optional[str] = None
    prior_operation_ids: list[str] = []
    affected_by_prior_operations: bool = False
    note: str = ""


def activation_state(manifest, context=None) -> ActivationState:
    point = manifest.capture_point
    if point in ("replay", "reconstruction") or manifest.activation_origin != "original_generation":
        return ActivationState(kind="replay" if point == "replay" else "reconstruction", natural=False,
                               note=f"origin {manifest.activation_origin}: never an original natural activation")
    if point == "natural":
        if manifest.intervention_context_id is not None:
            raise InterventionRefused("a natural capture never carries an intervention context")
        return ActivationState(kind="natural", natural=True)
    if context is None or context.context_id != manifest.intervention_context_id:
        raise InterventionRefused("a pre/post-intervention capture is interpreted only with ITS intervention context")
    if context.attempt_id != manifest.attempt_id:
        raise InterventionRefused("the intervention context belongs to another generation attempt")
    k = manifest.capture_application_index
    if k is None:
        raise InterventionRefused("a pre/post-intervention capture names the operation it is relative to")
    op = context.operation(k)
    ordered = sorted(context.operations, key=lambda o: o.application_index)
    problems = _order_problems(ordered)
    if problems:                                # prior-operation state is defined only for a forward-ordered schedule
        raise InterventionRefused("; ".join(problems))
    prior = [o.operation_id for o in ordered if o.application_index < k]
    if point == "post_intervention":
        prior = prior + [op.operation_id]
    return ActivationState(kind=point, natural=False, application_index=k, operation_id=op.operation_id,
                           prior_operation_ids=prior, affected_by_prior_operations=bool(prior),
                           note="pre-intervention relative to this operation may already contain earlier operations"
                           if point == "pre_intervention" and prior else "")


def _first(op) -> int:
    """First FULL-SEQUENCE position the operation acts on (operations use logical full-sequence coordinates)."""
    if op.logical_positions.is_empty:
        raise InterventionRefused(f"operation {op.operation_id} acts on no position")
    return op.logical_positions.ranges[0][0]


def _last(op) -> int:
    return op.logical_positions.ranges[-1][1] - 1


def _order_problems(ops) -> list[str]:
    problems = []
    latest = None                               # (point, op) of the latest point of all earlier operations
    for b in ops:
        start = (_first(b), b.layer)
        if latest is not None and start < latest[0]:
            a = latest[1]
            problems.append(f"operation {b.application_index} ({b.operation_id}, token {_first(b)}, layer {b.layer}) "
                            f"executes before (token {latest[0][0]}, layer {latest[0][1]}) of operation "
                            f"{a.application_index} ({a.operation_id}) in a forward pass: interleaved or reversed "
                            "schedules are refused")
        end = (_last(b), b.layer)
        if latest is None or end > latest[0]:
            latest = (end, b)
    return problems


def check_execution_order(context) -> list[str]:
    """Application order must be the forward execution order over EVERY (token position, layer) point (M7.1 C9,
    D-313): each operation's first point is at or after the last point of every earlier operation (equal only at the
    same location). Interleaved schedules, whose positions alternate in the forward pass, are refused conservatively
    (no per-point decomposition is inferred)."""
    require_m7_operation("offline_intervention_provenance", provenance=context.provenance)
    ops = sorted(context.operations, key=lambda o: o.application_index)
    for o in ops:
        _first(o)
    problems = _order_problems(ops)
    if problems:
        raise InterventionRefused("; ".join(problems))
    return [o.operation_id for o in ops]


class TriggerSpec(ContractModel):
    """Trigger evidence in GENERATED-only coordinates (``generated_position`` = the token whose processing produces
    it); the operation's full-sequence positions are converted with the trace's explicit prompt length."""

    trigger_id: str = Field(min_length=1)
    source: Literal["prefix_available", "online_detector", "separate_model", "retrospective_annotation",
                    "offline_oracle"]
    layer: Optional[NonNegStrictInt] = None           # detector layer (None for token-level / external information)
    generated_position: NonNegStrictInt               # token whose processing produces the trigger evidence
    evaluated: Literal["pre_operation", "post_operation", "after_forward"] = "after_forward"
    detection_cost_ref: Optional[str] = None          # measured detector cost evidence, when it exists
    provenance: str = ""


class Feasibility(ContractModel):
    status: Literal["same_forward_earlier_layer", "same_location_pre_operation", "later_token",
                    "requires_recomputation", "causally_impossible"]
    feasible_in_standard_forward: bool
    requires_additional_execution: bool
    deployable_trigger: bool
    reason: str


def causal_feasibility(trigger: TriggerSpec, op, *, prompt_token_count: int) -> Feasibility:
    p = trigger.generated_position
    q = _first(op) - int(prompt_token_count)
    if q < 0:
        raise InterventionRefused("the operation acts on prompt positions: no generated-token trigger precedes it")
    deployable = trigger.source in ("prefix_available", "online_detector", "separate_model")
    why = "" if deployable else (f"{trigger.source}: retrospective/offline evidence is not available to an online "
                                 "system and is never a free deployable trigger")
    if p > q:
        return Feasibility(status="causally_impossible", feasible_in_standard_forward=False,
                           requires_additional_execution=False, deployable_trigger=False,
                           reason=f"trigger evidence from token {p} cannot act on token {q}. {why}".strip())
    if p < q:
        return Feasibility(status="later_token", feasible_in_standard_forward=True,
                           requires_additional_execution=False, deployable_trigger=deployable,
                           reason=f"evidence from token {p} influences the later token {q}. {why}".strip())
    L = trigger.layer
    if L is None or trigger.evaluated == "after_forward":
        return Feasibility(status="requires_recomputation", feasible_in_standard_forward=False,
                           requires_additional_execution=True, deployable_trigger=False,
                           reason="evidence available only after the forward of the same token requires recomputing "
                                  f"that token (never authorized silently). {why}".strip())
    if L < op.layer:
        return Feasibility(status="same_forward_earlier_layer", feasible_in_standard_forward=True,
                           requires_additional_execution=False, deployable_trigger=deployable,
                           reason=f"layer {L} precedes layer {op.layer} in the same forward. {why}".strip())
    if L == op.layer and trigger.evaluated == "pre_operation":
        return Feasibility(status="same_location_pre_operation", feasible_in_standard_forward=True,
                           requires_additional_execution=False, deployable_trigger=deployable,
                           reason=f"pre-operation score at the operation's own location. {why}".strip())
    return Feasibility(status="requires_recomputation", feasible_in_standard_forward=False,
                       requires_additional_execution=True, deployable_trigger=False,
                       reason=f"a layer-{L} detector cannot ordinarily act on layer {op.layer} of the same token in one "
                              f"standard forward (needs recomputation / an extra forward). {why}".strip())


class ComparisonEvidence(ContractModel):
    kind: Literal["immediate_pre_post", "matched_prefix", "free_running", "teacher_forced_replay"]
    established: bool
    matched_counterfactual: bool
    diverged_at: Optional[int] = None
    reason: str


def check_comparison(kind: str, *, natural_tokens: Sequence[int], intervention_tokens: Sequence[int],
                     position: int, replay_ref: Optional[str] = None, same_operation: bool = False
                     ) -> ComparisonEvidence:
    """Comparison semantics at generated position ``position`` (activations there processed tokens ``0..position``)."""
    a, b = list(natural_tokens), list(intervention_tokens)
    div = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    if div is None and len(a) != len(b):
        div = min(len(a), len(b))
    if kind == "immediate_pre_post":
        return ComparisonEvidence(kind=kind, established=same_operation, matched_counterfactual=False,
                                  reason="pre/post of ONE operation at one location" if same_operation else
                                  "immediate pre/post comparison needs the same attempt and operation")
    if kind == "matched_prefix":
        ok = len(a) > position and len(b) > position and a[:position + 1] == b[:position + 1]
        return ComparisonEvidence(kind=kind, established=ok, matched_counterfactual=ok, diverged_at=div,
                                  reason="identical processed prefix" if ok else
                                  f"processed prefixes differ (first divergence at {div}): equal token indices do not "
                                  "establish identical semantic prefixes")
    if kind == "free_running":
        return ComparisonEvidence(kind=kind, established=True, matched_counterfactual=False, diverged_at=div,
                                  reason="free-running trajectories: descriptive only after divergence; no matched "
                                  "counterfactual activation claim")
    if kind == "teacher_forced_replay":
        return ComparisonEvidence(kind=kind, established=replay_ref is not None, matched_counterfactual=False,
                                  reason="separately identified replay/teacher-forced analysis (never an original "
                                  "activation)" if replay_ref else "a teacher-forced analysis names its replay record")
    raise InterventionRefused(f"unknown comparison kind {kind!r}")
