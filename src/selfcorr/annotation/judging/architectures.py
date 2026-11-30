"""Three *experimental* judge architectures (Stage 5C, D-124); none is a production design.

1. ``unified``: one judge produces the complete structured annotation.
2. ``verifier_plus_behavior``: a structured judge produces the annotation, and a specialized validity verifier
   (a PRM, critic or reference-guided verifier) checks it step by step. Disagreements become escalation flags.
   The verifier never adds or removes events, because PRMs cannot express our taxonomy.
3. ``multi_stage``: stages run in order. A stage's escalation triggers decide whether the next (stronger or
   specialized) stage runs, or whether the item goes to human or frontier-manual review. Disagreement between
   stages is a trigger, not a vote.

Each architecture takes callables (item → annotation; item → verdicts), so scripted fixtures, manual exchange
and future inference backends plug in identically. Every response is kept in the decision record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ...contracts.common import RecordProvenance
from ..escalation import AnnotationDecision, EscalationPolicy, build_decision, evaluate_triggers, step_state
from ..evaluation.agreement import structured_agreement
from .verifiers import StepVerdicts, cross_check

Annotator = Callable[[Any], Any]
Verifier = Callable[[Any], StepVerdicts]


@dataclass
class Stage:
    name: str
    annotator: Annotator
    verifier: Optional[Verifier] = None


@dataclass
class SystemResult:
    architecture: str
    annotations: list = field(default_factory=list)
    verdicts: list[StepVerdicts] = field(default_factory=list)
    decision: Optional[AnnotationDecision] = None

    @property
    def accepted(self):
        if self.decision is None or self.decision.accepted_annotation_id is None:
            return None
        return next(a for a in self.annotations if a is not None and a.annotation_id == self.decision.accepted_annotation_id)


def _run_stage(i: int, stage: Stage, item, policy: EscalationPolicy, previous: Sequence,
               result: SystemResult) -> dict:
    ann = stage.annotator(item)
    result.annotations.append(ann)
    flags: list[str] = []
    if stage.verifier is not None and ann is not None and ann.status == "annotated":
        v = stage.verifier(item)
        result.verdicts.append(v)
        flags = cross_check(v, ann)
    distance = None
    prev = [a for a in previous if a is not None and a.status == "annotated"]
    if prev and ann is not None and ann.status == "annotated":
        f1 = structured_agreement(prev[-1], ann)["event_f1"]
        distance = None if f1 is None else 1 - f1
    fired = evaluate_triggers(ann, policy, extra_flags=flags, interpretation_distance=distance)
    state, route = step_state(ann, fired)
    return {"stage": i, "annotation_id": None if ann is None else ann.annotation_id, "state": state,
            "triggers": [f.model_dump() for f in fired], "route": route}


def run_unified(item, subject_id: str, annotator: Annotator, policy: EscalationPolicy, *,
                provenance: RecordProvenance) -> SystemResult:
    res = SystemResult("unified")
    step = _run_stage(0, Stage("unified", annotator), item, policy, [], res)
    res.decision = build_decision(subject_id, [step], policy, provenance=provenance, exhausted=True)
    return res


def run_verifier_plus_behavior(item, subject_id: str, annotator: Annotator, verifier: Verifier,
                               policy: EscalationPolicy, *, provenance: RecordProvenance) -> SystemResult:
    res = SystemResult("verifier_plus_behavior")
    step = _run_stage(0, Stage("behavior+verifier", annotator, verifier), item, policy, [], res)
    res.decision = build_decision(subject_id, [step], policy, provenance=provenance, exhausted=True)
    return res


def run_multi_stage(item, subject_id: str, stages: Sequence[Stage], policy: EscalationPolicy, *,
                    provenance: RecordProvenance) -> SystemResult:
    """Runs the next stage only when the current stage is escalated to ``specialized_judge``. Human or
    frontier-manual routes stop the automatic pipeline. Running out of stages leaves the item unresolved for
    human review."""
    if not stages:
        raise ValueError("multi-stage systems need at least one stage")
    res = SystemResult("multi_stage")
    steps = []
    for i, stage in enumerate(stages):
        step = _run_stage(i, stage, item, policy, res.annotations[:], res)
        steps.append(step)
        if not (step["state"] == "escalated" and step["route"] == "specialized_judge"):
            break
    exhausted = len(steps) == len(stages)
    res.decision = build_decision(subject_id, steps, policy, provenance=provenance, exhausted=exhausted)
    return res
