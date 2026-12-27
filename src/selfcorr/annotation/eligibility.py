"""Eligibility of reasoning traces and annotations for distinct research roles (Stage 5C, D-119, D-131).

The roles are evaluated separately; none implies another:

=================================  ==============================================================================
``natural_discovery_population``   counts toward the pooled collection planning (D-139; the seven-experiment quotas were retired in M2): natural
                                   discovery traces only (D-005, D-036, D-118).
``primary_probe_training``         activation examples for the primary P1–P5 probes: a ``TraceAnnotation`` of a
                                   natural discovery trace with verified original-token alignment (and timing in
                                   tokens). Intervention traces are excluded unless a future, separately recorded
                                   protocol changes this code; external text never qualifies.
``original_token_ids``             the exact prompt and generated token ids of the original generation are stored
                                   (any ``GenerationTrace``; never external records, whose ids do not exist).
``annotation_token_alignment``     the annotation's evidence and timing are aligned to those original ids.
``technical_activation_replay``    the stored sequence can be teacher-forced through the pinned subject model:
                                   original ids plus 40-hex model and tokenizer pins; ``pending_validation`` until
                                   replay parity is established (D-043, D-090; not implemented yet).
``supplementary_intervention``     supplementary mechanistic analysis of intervention traces: complete original
                                   ids, verified model/tokenizer provenance matching the trace, complete
                                   intervention metadata whose inserted ids match the stored ids, and replay
                                   validation (``pending_validation`` until it exists). Not permanently prohibited;
                                   never mixed into the primary population.
=================================  ==============================================================================

Statuses: ``eligible``, ``pending_validation`` (all record-level requirements met, an empirical validation still
missing), ``ineligible`` (reasons listed) and ``not_applicable``. Nothing here extracts activations or replays
sequences.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Union

from ..contracts.reasoning_source import ReasoningSource
from ..contracts.semantic_annotation import SemanticAnnotation
from ..contracts.trace import GenerationTrace
from ..contracts.trace_annotation import TraceAnnotation
from ..errors import SafetyGateError, SchemaError

ROLES = ("natural_discovery_population", "primary_probe_training", "original_token_ids", "annotation_token_alignment",
         "technical_activation_replay", "supplementary_intervention")
_PIN = re.compile(r"^[0-9a-f]{40}$")


class EligibilityError(SafetyGateError):
    """An annotation or trace would enter a research role whose requirements it does not meet."""


@dataclass
class EligibilityReport:
    eligible: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class RoleStatus:
    status: str                       # eligible | pending_validation | ineligible | not_applicable
    reasons: list[str] = field(default_factory=list)


def _alignment_problems(ann) -> list[str]:
    if not isinstance(ann, TraceAnnotation):
        return ["semantic annotation without original token coordinates"]
    out = []
    if ann.status != "annotated":
        out.append(f"annotation status {ann.status}")
    if ann.coordinates.token_alignment_status != "verified":
        out.append(f"token alignment {ann.coordinates.token_alignment_status}")
    for e in ann.events:
        if e.timing is not None and not e.timing.has_tokens:
            out.append(f"{e.event_id}: timing without token coordinates")
        for sp in e.evidence:
            if sp.resolved and sp.token_alignment == "unavailable":
                out.append(f"{e.event_id}: resolved evidence without token coordinates")
    return out


def activation_eligibility(ann: Union[TraceAnnotation, SemanticAnnotation], source: ReasoningSource,
                           trace: Optional[GenerationTrace] = None) -> EligibilityReport:
    """Primary probe-training eligibility (unchanged Stage 5C semantics)."""
    if not isinstance(ann, TraceAnnotation):
        return EligibilityReport(False, ["semantic annotation without original token coordinates"])
    reasons: list[str] = []
    if source.source_kind != "natural_discovery":
        reasons.append(f"{source.source_kind} reasoning is not natural discovery generation")
    if source.trace_id != ann.trace_id:
        reasons.append("reasoning source names a different trace")
    reasons += _alignment_problems(ann)
    if trace is not None:
        from .pipeline import validate_against_trace

        try:
            validate_against_trace(ann, trace)
        except SchemaError as exc:
            reasons.append(str(exc))
    return EligibilityReport(not reasons, reasons)


def require_activation_eligible(ann, source: ReasoningSource, trace: Optional[GenerationTrace] = None) -> None:
    report = activation_eligibility(ann, source, trace)
    if not report.eligible:
        raise EligibilityError("not eligible for activation extraction / probe training: " + "; ".join(report.reasons))


def _replay_requirements(trace: Optional[GenerationTrace]) -> list[str]:
    if trace is None:
        return ["no generation record with original token ids"]
    out = []
    if not trace.prompt_token_ids or trace.generation_length != len(trace.generated_token_ids):
        out.append("incomplete original token sequence")
    for name in ("model_revision", "tokenizer_revision"):
        if not (getattr(trace, name) and _PIN.match(getattr(trace, name))):
            out.append(f"{name} is not a pinned 40-hex revision")
    if trace.backend == "scripted_fixture":
        out.append("scripted fixture, not a real model generation")
    return out


def _intervention_requirements(trace: GenerationTrace, source: ReasoningSource) -> list[str]:
    from .interventions import check_inserted_tokens

    iv = source.intervention
    out = []
    if iv is None:
        return ["no intervention provenance"]
    if not iv.inserted_token_spans or any(sp.token_ids is None for sp in iv.inserted_token_spans):
        out.append("inserted token positions with their token ids are required")
    if iv.generation_budget_tokens is None:
        out.append("generation budget not recorded")
    if not iv.implementation_revision:
        out.append("intervention implementation revision not recorded")
    if iv.model_revision != trace.model_revision or iv.tokenizer_revision != trace.tokenizer_revision:
        out.append("intervention model/tokenizer provenance does not match the trace")
    try:
        check_inserted_tokens(trace, iv)
    except SchemaError as exc:
        out.append(str(exc))
    return out


def eligibility_profile(source: ReasoningSource, *, trace: Optional[GenerationTrace] = None, annotation=None,
                        replay_validated: bool = False) -> dict[str, RoleStatus]:
    """Per-role eligibility. ``replay_validated`` may only be set from a recorded replay-parity validation
    (``configs/annotation/validation_status.yaml``: ``pretrained_replay_parity``); it is never inferred."""
    kind = source.source_kind
    if trace is not None and source.trace_id != trace.trace_id:
        raise SchemaError("the reasoning source names a different trace")
    prof: dict[str, RoleStatus] = {}
    prof["natural_discovery_population"] = RoleStatus("eligible") if kind == "natural_discovery" else RoleStatus(
        "ineligible", [f"{kind} reasoning never counts toward the natural discovery population (D-118)"])
    if kind == "external":
        reason = "external text has no original generation token ids (none are fabricated)"
        for r in ROLES[1:5]:
            prof[r] = RoleStatus("ineligible", [reason])
        prof["supplementary_intervention"] = RoleStatus("not_applicable")
        return prof
    if annotation is None:
        prof["primary_probe_training"] = RoleStatus("ineligible", ["no annotation"])
        prof["annotation_token_alignment"] = RoleStatus("ineligible", ["no annotation"])
    else:
        if kind == "natural_discovery":
            rep = activation_eligibility(annotation, source, trace)
            prof["primary_probe_training"] = RoleStatus("eligible" if rep.eligible else "ineligible", rep.reasons)
        else:
            prof["primary_probe_training"] = RoleStatus(
                "ineligible", ["intervention traces are excluded from primary probe training unless a future, "
                               "separately recorded protocol authorizes it (D-131)"])
        probs = _alignment_problems(annotation)
        prof["annotation_token_alignment"] = RoleStatus("eligible" if not probs else "ineligible", probs)
    prof["original_token_ids"] = RoleStatus("eligible") if trace is not None and trace.generated_token_ids is not None \
        else RoleStatus("ineligible", ["no generation record with original token ids"])
    replay = _replay_requirements(trace)
    if replay:
        prof["technical_activation_replay"] = RoleStatus("ineligible", replay)
    else:
        prof["technical_activation_replay"] = RoleStatus("eligible") if replay_validated else RoleStatus(
            "pending_validation", ["replay parity with the pinned model has not been validated (D-043, D-090)"])
    if kind != "intervention":
        prof["supplementary_intervention"] = RoleStatus("not_applicable")
    else:
        reqs = replay + (_intervention_requirements(trace, source) if trace is not None else [])
        if reqs:
            prof["supplementary_intervention"] = RoleStatus("ineligible", reqs)
        elif replay_validated:
            prof["supplementary_intervention"] = RoleStatus("eligible", ["supplementary analysis only; reported "
                                                                         "separately from the natural population"])
        else:
            prof["supplementary_intervention"] = RoleStatus("pending_validation",
                                                            ["replay validation required before analysis"])
    return prof
