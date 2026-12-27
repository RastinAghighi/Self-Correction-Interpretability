"""Human assignment, adjudication and judge-acceptance lifecycle for accepted revised traces (M6-D2; D-247).

Reuses the validated Stage 5B machinery unchanged (deterministic paired/shared assignment, blind tasks, human
annotation validation with exact token alignment, disagreement detection and adjudication). This module adds:

* :func:`sample_items` - human sample items from accepted revised traces (unit = trace id, group = leakage group,
  no legacy problem id);
* :func:`plan_human_workflow` - an :class:`~selfcorr.contracts.human_validation.AssignmentPlan` plus a
  :class:`HumanWorkflowPlanRecord` that records the PROVISIONAL planning numbers (e.g. 5 domain-trained members x
  300 assignments; never a statement of statistical sufficiency), the blinding statement, and the role rules:
  items of protected/independent-confirmation roles never enter human development work, and acceptance items share
  no leakage group with calibration, reliability or development (enforced by the planner);
* :func:`blind_tasks` - one participant's queue rendered blind from revised traces (no judge output, no labels);
* adjudicated outcomes enter the annotation history with :func:`selfcorr.annotation.revised.record_adjudicated`.

Execution of a real human campaign is a scientific operation and is refused in M6
(:func:`selfcorr.research.readiness.require_m6_operation`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence

from pydantic import Field, JsonValue

from ..contracts.base import Record, register_record
from ..contracts.common import NonNegStrictInt, RecordProvenance, Sha256Hex
from ..contracts.human_validation import AssignmentPlan, SampleItem
from ..errors import ConfigError, LeakageError
from ..storage.ids import artifact_id
from .human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments
from .human.tasks import ItemContext, assert_blind, build_task

NEVER_HUMAN_DEVELOPMENT_ROLES = frozenset({"protected_external_evaluation", "independent_confirmation"})
PLANNING_NOTE = ("planning numbers are provisional workload figures (owner decision), not statements of statistical "
                 "sufficiency")


@register_record
class HumanWorkflowPlanRecord(Record):
    schema_name: Literal["human_workflow_plan"] = "human_workflow_plan"
    schema_version: Literal[1] = 1

    workflow_id: str = Field(pattern=r"^hwplan_[0-9a-f]{24}$")
    assignment_plan_id: str = Field(pattern=r"^aplan_[0-9a-f]{24}$")
    assignment_config_sha256: Sha256Hex
    participants: NonNegStrictInt
    assignments_per_participant: NonNegStrictInt
    purposes: dict[str, JsonValue]
    roles_by_purpose: dict[str, list[str]]
    blinding: str
    planning_provisional: Literal[True] = True
    planning_note: str = PLANNING_NOTE
    execution: Literal["refused_in_m6"] = "refused_in_m6"
    provenance: RecordProvenance


def sample_items(subjects: Sequence, *, reason: str, start_rank: int = 0) -> list[SampleItem]:
    out = []
    for i, s in enumerate(subjects):
        r = s.revised_subject
        if r.research_role in NEVER_HUMAN_DEVELOPMENT_ROLES:
            raise LeakageError(f"{s.trace_id}: role {r.research_role} never enters human development work")
        out.append(SampleItem(unit_id=s.trace_id, problem_id=None, group_id=r.leakage_group_id,
                              source_kind="natural_discovery", selection_reasons=[reason], rank=start_rank + i))
    return out


PURPOSE_LIFECYCLE = {"calibration": "calibration", "development": "judge_development",
                     "judge_development": "judge_development", "acceptance": "independent_acceptance",
                     "rare_event": "rare_event_challenge", "rare_event_acceptance": "rare_event_challenge"}


def check_purpose_separation(subjects_by_purpose: Mapping[str, Sequence]) -> None:
    """M6.1 (D-270, reusing Stage 5 / D-161): every human purpose is a lifecycle role; a subject whose research role
    is prohibited with it is refused (e.g. development work on final-evaluation traces, acceptance work on training
    traces; an ``undecided`` pair is only PLANNED - execution is refused in M6 - and is visible in the plan's
    ``roles_by_purpose``), and one leakage group never serves two purposes (blind calibration, judge development, rare-event and
    independent acceptance stay separate from each other and from classifier evaluation)."""
    from ..contracts.roles import lifecycle_compatibility

    owner: dict = {}
    for purpose, subjects in subjects_by_purpose.items():
        lr = PURPOSE_LIFECYCLE.get(purpose)
        if lr is None:
            raise ConfigError(f"unknown human purpose {purpose!r}; known {sorted(PURPOSE_LIFECYCLE)}")
        for s in subjects:
            r = s.revised_subject
            if lifecycle_compatibility(lr, r.research_role) == "prohibited":
                raise LeakageError(f"{s.trace_id}: {purpose} ({lr}) is prohibited for research role "
                                   f"{r.research_role} (D-161)")
            other = owner.setdefault(r.leakage_group_id, purpose)
            if other != purpose:
                raise LeakageError(f"{r.leakage_group_id}: one leakage group in two human purposes ({other}, "
                                   f"{purpose})")


def plan_human_workflow(subjects_by_purpose: Mapping[str, Sequence], *, n_participants: int,
                        purposes: Mapping[str, tuple[str, int]], seed: int, rubric_version: str,
                        provenance: RecordProvenance) -> tuple[AssignmentPlan, HumanWorkflowPlanRecord]:
    """``purposes[name] = (mode, per_participant)``, e.g. ``{"calibration": ("shared", 40), "development":
    ("paired", 140), "acceptance": ("paired", 120)}`` gives 300 assignments per participant."""
    if not purposes:
        raise ConfigError("purposes and their sizes are explicit (owner decision; no default)")
    people = participants(n_participants, prefix="P")
    per = sum(n for _, n in purposes.values())
    cfg = AssignmentConfig(participants=people,
                           purposes={k: PurposeSpec(mode=m, per_participant=n) for k, (m, n) in purposes.items()},
                           planning_budget_per_participant=per, seed=seed, rubric_version=rubric_version)
    pools = {k: sample_items(v, reason=f"human_{k}") for k, v in subjects_by_purpose.items()}
    plan = plan_assignments(cfg, pools, provenance=provenance)
    check_purpose_separation(subjects_by_purpose)
    roles = {k: sorted({s.revised_subject.research_role for s in v}) for k, v in subjects_by_purpose.items()}
    rec = HumanWorkflowPlanRecord(
        workflow_id=artifact_id("human_workflow_plan", {"plan": plan.plan_id, "config": cfg.digest()}),
        assignment_plan_id=plan.plan_id, assignment_config_sha256=cfg.digest(), participants=len(people),
        assignments_per_participant=per,
        purposes={k: {"mode": m, "per_participant": n} for k, (m, n) in sorted(purposes.items())},
        roles_by_purpose=roles,
        blinding="tasks show the problem, the trace segments and the configured reference only; no judge output, "
                 "label, population or other participant's work (assert_blind)",
        provenance=provenance)
    return plan, rec


@dataclass(frozen=True)
class _RevisedSource:
    """Source descriptor of an accepted revised trace for the human submission path (natural discovery)."""

    source_kind: str = "natural_discovery"


def revised_item(subject, final_answer, reference=None) -> ItemContext:
    """Human-task item context of an accepted revised trace (the subject view is the trace)."""
    return ItemContext(trace=subject, source=_RevisedSource(), final_answer=final_answer, reference=reference)


def blind_tasks(plan: AssignmentPlan, participant_id: str, subjects: Mapping[str, object], *, config,
                references: Optional[Mapping[str, object]] = None) -> list[dict]:
    out = []
    for a in plan.for_participant(participant_id):
        s = subjects[a.item_id]
        task = build_task(a, s, problem_text=s.problem_text, config=config,
                          reference=(references or {}).get(a.item_id))
        d = task.model_dump(mode="json")
        assert_blind(d)
        out.append(d)
    return out
