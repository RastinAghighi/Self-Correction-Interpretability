"""Escalation, abstention and annotation quality control (Stage 5C, D-128).

A :class:`EscalationPolicy` lists triggers, each enabled or not, with a route. Triggers that need a numeric
threshold refuse to run while it is unset, so production thresholds stay unset until reviewed. :func:`decide`
returns one explicit state:

* ``accepted``: no enabled trigger fired;
* ``escalated``: routed to ``human_review``, ``frontier_manual`` (operator-run manual exchange) or a
  ``specialized_judge`` stage;
* ``abstained``: the judge abstained and abstention is not escalated;
* ``unresolved``: escalation was exhausted without a resolution;
* ``failed``: no valid response.

All original responses are kept (``stage_annotation_ids``) with the decision history. Disagreement between
judges or runs is an escalation trigger, **never** a majority vote: no code path picks the most frequent answer as
truth. Random audits of accepted annotations are seeded; the audit rate is unset by default (a readiness blocker),
and escalation effectiveness must be measured empirically (D-128).
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Literal, Optional, Sequence

from pydantic import Field, model_validator

from ..contracts.base import ContractModel, Record, register_record
from ..contracts.common import RecordProvenance, Sha256Hex
from ..errors import ConfigError
from ..storage.ids import content_digest

Route = Literal["human_review", "frontier_manual", "specialized_judge", "none"]
DecisionState = Literal["accepted", "escalated", "abstained", "unresolved", "failed"]
TRIGGERS = ("invalid_response", "unresolved_evidence", "mathematical_uncertainty", "verifier_disagreement",
            "multiple_interpretations", "context_overflow", "rare_category", "abstention")
THRESHOLD_TRIGGERS = frozenset({"multiple_interpretations"})


class TriggerSpec(ContractModel):
    enabled: bool
    route: Route = "human_review"
    threshold: Optional[float] = None       # only for threshold triggers; unset = refuses to run when enabled


class EscalationPolicy(ContractModel):
    policy_id: str = Field(min_length=1)
    triggers: dict[str, TriggerSpec]
    rare_kinds: list[str] = []
    random_audit_rate: Optional[float] = Field(default=None, ge=0, le=1)
    audit_seed: int = 0

    @model_validator(mode="after")
    def _check(self) -> "EscalationPolicy":
        unknown = set(self.triggers) - set(TRIGGERS)
        if unknown:
            raise ValueError(f"unknown triggers {sorted(unknown)}")
        for name, t in self.triggers.items():
            if t.threshold is not None and name not in THRESHOLD_TRIGGERS:
                raise ValueError(f"{name} takes no threshold")
        return self

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    def require_runnable(self) -> None:
        unset = [n for n, t in self.triggers.items() if t.enabled and n in THRESHOLD_TRIGGERS and t.threshold is None]
        if unset:
            raise ConfigError(f"enabled triggers {unset} have no reviewed threshold (production thresholds unset)")


class FiredTrigger(ContractModel):
    trigger: str
    route: Route
    detail: str = ""


class DecisionStep(ContractModel):
    stage: int = Field(ge=0)
    annotation_id: Optional[str] = None
    state: DecisionState
    triggers: list[FiredTrigger] = []
    route: Route = "none"


@register_record
class AnnotationDecision(Record):
    schema_name: Literal["annotation_decision"] = "annotation_decision"
    schema_version: Literal[1] = 1

    decision_id: str = Field(pattern=r"^dec_[0-9a-f]{24}$")
    subject_id: str = Field(min_length=1)
    policy_id: str
    policy_digest: Sha256Hex
    stage_annotation_ids: list[str] = []          # every response, in order; nothing discarded
    history: list[DecisionStep] = Field(min_length=1)
    final_state: DecisionState
    final_route: Route
    accepted_annotation_id: Optional[str] = None
    audit_selected: bool = False
    decided_at: Optional[datetime] = None
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "AnnotationDecision":
        if self.history[-1].state != self.final_state:
            raise ValueError("final_state must equal the last history state")
        if (self.final_state == "accepted") != (self.accepted_annotation_id is not None):
            raise ValueError("an accepted decision names the accepted annotation (and only then)")
        if self.accepted_annotation_id is not None and self.accepted_annotation_id not in self.stage_annotation_ids:
            raise ValueError("the accepted annotation must be one of the stage responses")
        if self.audit_selected and self.final_state != "accepted":
            raise ValueError("random audits sample accepted annotations")
        return self


def _fired(policy: EscalationPolicy, name: str, detail: str) -> Optional[FiredTrigger]:
    t = policy.triggers.get(name)
    return FiredTrigger(trigger=name, route=t.route, detail=detail) if t and t.enabled else None


def evaluate_triggers(annotation, policy: EscalationPolicy, *, extra_flags: Sequence[str] = (),
                      interpretation_distance: Optional[float] = None) -> list[FiredTrigger]:
    """Triggers fired by one stage's annotation (a TraceAnnotation or SemanticAnnotation, or None if no response)."""
    policy.require_runnable()
    out: list[Optional[FiredTrigger]] = []
    if annotation is None or annotation.status == "failed":
        out.append(_fired(policy, "invalid_response", "no valid structured response"))
    else:
        if annotation.status == "deferred":
            out.append(_fired(policy, "context_overflow", annotation.status_reason or "deferred"))
        if annotation.status == "abstained":
            out.append(_fired(policy, "abstention", annotation.status_reason or "abstained"))
        codes = {f.code for f in annotation.review_flags}
        if "unresolved_evidence" in codes:
            out.append(_fired(policy, "unresolved_evidence", "evidence could not be resolved exactly"))
        unc = [e.event_id for e in annotation.events
               if e.kind in ("uncertain_validity", "uncertain") or e.commitment == "uncertain"]
        if unc:
            out.append(_fired(policy, "mathematical_uncertainty", f"uncertain events {unc}"))
        rare = [e.event_id for e in annotation.events if e.kind in policy.rare_kinds]
        if rare:
            out.append(_fired(policy, "rare_category", f"rare-category events {rare}"))
    if any(f.startswith("verifier_") for f in extra_flags):
        out.append(_fired(policy, "verifier_disagreement", ", ".join(sorted(set(extra_flags)))))
    t = policy.triggers.get("multiple_interpretations")
    if interpretation_distance is not None and t and t.enabled and interpretation_distance > t.threshold:  # type: ignore[operator]
        out.append(_fired(policy, "multiple_interpretations", f"distance {interpretation_distance:.3f} > {t.threshold}"))
    return [f for f in out if f is not None]


def step_state(annotation, fired: Sequence[FiredTrigger]) -> tuple[str, str]:
    if fired:
        routes = [f.route for f in fired]
        for r in ("human_review", "frontier_manual", "specialized_judge"):
            if r in routes:
                return "escalated", r
        return "escalated", routes[0]
    if annotation is None or annotation.status == "failed":
        return "failed", "none"
    if annotation.status == "abstained":
        return "abstained", "none"
    if annotation.status == "deferred":
        return "unresolved", "none"
    return "accepted", "none"


def audit_selected(decision_key: str, policy: EscalationPolicy) -> bool:
    if policy.random_audit_rate is None:
        return False
    x = int(hashlib.sha256(f"{policy.audit_seed}:{decision_key}".encode()).hexdigest()[:15], 16) / float(16 ** 15)
    return x < policy.random_audit_rate


def build_decision(subject_id: str, steps: Sequence[dict], policy: EscalationPolicy, *, provenance: RecordProvenance,
                   exhausted: bool = False) -> AnnotationDecision:
    """``steps``: dicts with stage, annotation_id, state, triggers, route (from the stages actually run). When the
    last step is still ``escalated`` and no further stage exists (``exhausted``), the final state is
    ``unresolved`` with the open route kept (a human must resolve it)."""
    history = [dict(s) for s in steps]
    last = history[-1]
    final_state, final_route = last["state"], last["route"]
    if final_state == "escalated" and exhausted and final_route == "specialized_judge":
        history.append({"stage": last["stage"], "annotation_id": last.get("annotation_id"), "state": "unresolved",
                        "triggers": [], "route": "human_review"})
        final_state, final_route = "unresolved", "human_review"
    ids = [s["annotation_id"] for s in steps if s.get("annotation_id")]
    accepted = last["annotation_id"] if final_state == "accepted" else None
    key = content_digest({"subject": subject_id, "ids": ids, "policy": policy.digest()})
    return AnnotationDecision.model_validate({
        "decision_id": "dec_" + key[:24], "subject_id": subject_id, "policy_id": policy.policy_id,
        "policy_digest": policy.digest(), "stage_annotation_ids": ids, "history": history,
        "final_state": final_state, "final_route": final_route, "accepted_annotation_id": accepted,
        "audit_selected": final_state == "accepted" and audit_selected(key, policy),
        "provenance": provenance.model_dump(mode="json")})


def load_escalation_policy(path=None) -> EscalationPolicy:
    """``configs/annotation/escalation.yaml`` (development policy; thresholds and audit rate unset)."""
    from pathlib import Path

    import yaml

    from ..config.loader import find_config_dir

    path = Path(path) if path else find_config_dir() / "annotation" / "escalation.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.pop("schema_version", None) != 1:
        raise ConfigError(f"{path}: schema_version must be 1")
    return EscalationPolicy(**data)
