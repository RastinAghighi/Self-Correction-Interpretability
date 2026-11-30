"""Deterministic human assignment planning (D-115).

Purposes and modes:

* ``shared`` (calibration, reliability): every participant annotates the same ``per_participant`` items;
  unique items = per_participant, assignments = participants x per_participant.
* ``paired`` (development, acceptance, rare-event audit): every item is annotated independently by exactly two
  different participants; unique items = participants x per_participant / 2.

Paired items are dealt to the two currently least-loaded participants, preferring the pair that has worked together
least (seeded tie-break), so workloads stay exactly balanced and pairings spread across the team. Item pools come
from sample sets; purposes never share items, and acceptance items share no problem group with calibration,
reliability or development items.

The per-participant budget (provisionally ~200) is a planning number recorded in the plan, never a statement of
statistical sufficiency; a plan whose per-participant total differs from it only carries a warning.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from typing import Literal, Mapping, Optional, Sequence

from pydantic import Field, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import RecordProvenance
from ...contracts.human_validation import AssignmentPlan, SampleItem
from ...errors import ConfigError, LeakageError
from ...storage.ids import artifact_id, content_digest

PURPOSE_ORDER = ("calibration", "reliability", "development", "acceptance", "rare_event_audit")


class PurposeSpec(ContractModel):
    mode: Literal["shared", "paired"]
    per_participant: int = Field(ge=0)


class AssignmentConfig(ContractModel):
    participants: list[str] = Field(min_length=1)
    purposes: dict[Literal["calibration", "reliability", "development", "acceptance", "rare_event_audit"], PurposeSpec]
    planning_budget_per_participant: Optional[int] = Field(default=None, ge=0)
    seed: int = Field(ge=0)
    rubric_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "AssignmentConfig":
        if len(set(self.participants)) != len(self.participants):
            raise ValueError("participant ids must be unique")
        for name, spec in self.purposes.items():
            if spec.mode == "paired":
                if len(self.participants) < 2 and spec.per_participant:
                    raise ValueError(f"{name}: paired annotation needs at least two participants")
                if (len(self.participants) * spec.per_participant) % 2:
                    raise ValueError(f"{name}: participants x per_participant must be even for paired annotation")
        return self

    def unique_items(self, purpose: str) -> int:
        spec = self.purposes[purpose]  # type: ignore[index]
        return spec.per_participant if spec.mode == "shared" else len(self.participants) * spec.per_participant // 2

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def participants(n: int, prefix: str = "P") -> list[str]:
    """Pseudonymous participant ids P01, P02, ... (never names)."""
    return [f"{prefix}{i:02d}" for i in range(1, n + 1)]


def _tie(seed: int, *parts: str) -> str:
    return hashlib.sha256(":".join((str(seed), *parts)).encode("utf-8")).hexdigest()


def plan_assignments(config: AssignmentConfig, pools: Mapping[str, Sequence[SampleItem]], *,
                     provenance: RecordProvenance) -> AssignmentPlan:
    """``pools[purpose]`` is an ordered item list (e.g. a sample set's items); the first ``unique_items`` are used."""
    people = list(config.participants)
    used_units: dict[str, str] = {}
    groups_by_purpose: dict[str, set[str]] = {}
    chosen: dict[str, list[SampleItem]] = {}
    for purpose in PURPOSE_ORDER:
        if purpose not in config.purposes:
            continue
        need = config.unique_items(purpose)
        pool = list(pools.get(purpose, ()))
        if len(pool) < need:
            raise ConfigError(f"{purpose}: needs {need} unique items, pool has {len(pool)}")
        items = pool[:need]
        for it in items:
            if it.unit_id in used_units:
                raise LeakageError(f"item {it.unit_id} is in both {used_units[it.unit_id]} and {purpose}")
            used_units[it.unit_id] = purpose
        groups_by_purpose[purpose] = {it.group_id for it in items}
        chosen[purpose] = items
    acc = groups_by_purpose.get("acceptance", set())
    for other in ("calibration", "reliability", "development"):
        shared = acc & groups_by_purpose.get(other, set())
        if shared:
            raise LeakageError(f"acceptance shares problem groups with {other}: {sorted(shared)[:3]}")

    rows: list[dict] = []
    load = {p: 0 for p in people}
    together = {pair: 0 for pair in combinations(sorted(people), 2)}
    summary = {}
    for purpose, items in chosen.items():
        spec = config.purposes[purpose]  # type: ignore[index]
        per_item: list[tuple[SampleItem, list[str]]] = []
        if spec.mode == "shared":
            per_item = [(it, list(people)) for it in items]
        else:
            plan_load = {p: 0 for p in people}
            for it in items:
                pair = min(combinations(sorted(people), 2),
                           key=lambda pr: (plan_load[pr[0]] + plan_load[pr[1]], max(plan_load[pr[0]], plan_load[pr[1]]),
                                           together[pr], _tie(config.seed, purpose, it.unit_id, *pr)))
                for p in pair:
                    plan_load[p] += 1
                together[pair] += 1
                per_item.append((it, list(pair)))
            if len(set(plan_load.values())) > 1:
                raise ConfigError(f"{purpose}: could not balance the paired workload {plan_load}")  # pragma: no cover
        for it, who in per_item:
            for p in who:
                rows.append({"participant_id": p, "purpose": purpose, "item_id": it.unit_id, "group_id": it.group_id})
        summary[purpose] = {"mode": spec.mode, "per_participant": spec.per_participant,
                            "assignments": sum(len(w) for _, w in per_item), "unique_items": len(per_item),
                            "annotators_per_item": len(people) if spec.mode == "shared" else 2}
    plan_digest = config.digest()
    plan_id = artifact_id("assignment_plan", {"config": plan_digest,
                                              "items": {k: [i.unit_id for i in v] for k, v in chosen.items()}})
    # Queue order: purposes in PURPOSE_ORDER (calibration first); seeded order within a purpose.
    assignments = []
    for p in people:
        mine = [r for r in rows if r["participant_id"] == p]
        mine.sort(key=lambda r: (PURPOSE_ORDER.index(r["purpose"]), _tie(config.seed, p, r["item_id"])))
        for pos, r in enumerate(mine):
            load[p] += 1
            assignments.append({**r, "position": pos, "assignment_id": artifact_id(
                "assignment", {"plan_id": plan_id, "participant_id": p, "item_id": r["item_id"], "purpose": r["purpose"]})})
    warnings = []
    budget = config.planning_budget_per_participant
    totals = sorted(set(load.values()))
    if budget is not None and totals != [budget]:
        warnings.append(f"per-participant totals {totals} differ from the provisional planning budget {budget}")
    return AssignmentPlan.model_validate({
        "plan_id": plan_id, "config_digest": plan_digest, "seed": config.seed, "participants": people,
        "planning_budget_per_participant": budget, "rubric_version": config.rubric_version, "summary": summary,
        "assignments": assignments, "warnings": warnings, "provenance": provenance.model_dump(mode="json")})


def annotators_of(plan: AssignmentPlan, item_id: str) -> list[str]:
    return sorted({a.participant_id for a in plan.assignments if a.item_id == item_id})
