"""Stage 5B deterministic assignment planning: shared vs paired counts, flexible participant numbers, workload
balance, independence of paired annotators and purpose isolation."""

from __future__ import annotations

from collections import Counter

import pytest

from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, annotators_of, participants, plan_assignments
from selfcorr.annotation.validation_config import load_human_validation_config
from selfcorr.contracts.human_validation import AssignmentPlan, SampleItem
from selfcorr.errors import ConfigError, LeakageError, SchemaError
from selfcorr.testing.annotation_fixtures import provenance_record

P = provenance_record()


def _pool(prefix: str, n: int, group_prefix: str | None = None) -> list[SampleItem]:
    return [SampleItem(unit_id=f"{prefix}{i}", group_id=f"{group_prefix or prefix}g{i}", source_kind="natural_discovery",
                       selection_reasons=["test"], rank=i) for i in range(n)]


def _pools(cfg: AssignmentConfig) -> dict:
    return {p: _pool(p[:3], cfg.unique_items(p)) for p in cfg.purposes}


def test_illustrative_seven_participant_allocation():
    cfg = load_human_validation_config().assignment
    assert cfg.participants == participants(7) and cfg.planning_budget_per_participant == 200
    plan = plan_assignments(cfg, _pools(cfg), provenance=P)
    s = plan.summary
    assert {k: (v.assignments, v.unique_items) for k, v in s.items()} == {
        "calibration": (140, 20), "reliability": (140, 20), "development": (280, 140),
        "acceptance": (700, 350), "rare_event_audit": (140, 70)}
    assert sum(v.assignments for v in s.values()) == 1400
    assert sum(v.unique_items for v in s.values()) == 600
    assert Counter(a.participant_id for a in plan.assignments) == {p: 200 for p in participants(7)}
    assert plan.warnings == []
    for purpose in ("development", "acceptance", "rare_event_audit"):
        per_item = Counter(a.item_id for a in plan.assignments if a.purpose == purpose)
        assert set(per_item.values()) == {2}                       # exactly two independent annotators
    for purpose in ("calibration", "reliability"):
        assert set(Counter(a.item_id for a in plan.assignments if a.purpose == purpose).values()) == {7}
    # calibration comes first in every queue
    for p in participants(7):
        q = plan.for_participant(p)
        assert [a.purpose for a in q[:20]] == ["calibration"] * 20 and [a.position for a in q] == list(range(200))


def test_pairings_spread_across_the_team():
    cfg = load_human_validation_config().assignment
    plan = plan_assignments(cfg, _pools(cfg), provenance=P)
    pairs = Counter(tuple(annotators_of(plan, item)) for item in {a.item_id for a in plan.assignments
                                                                if a.purpose == "acceptance"})
    assert len(pairs) == 21 and max(pairs.values()) - min(pairs.values()) <= 2   # all C(7,2) pairs, near-balanced


@pytest.mark.parametrize("n_people, dev, acc", [(2, 10, 10), (3, 4, 6), (4, 3, 5), (10, 7, 20)])
def test_flexible_participant_counts(n_people, dev, acc):
    cfg = AssignmentConfig(participants=participants(n_people), seed=1, rubric_version="rubric-dev-v1",
                           purposes={"calibration": PurposeSpec(mode="shared", per_participant=2),
                                     "development": PurposeSpec(mode="paired", per_participant=dev),
                                     "acceptance": PurposeSpec(mode="paired", per_participant=acc)})
    plan = plan_assignments(cfg, _pools(cfg), provenance=P)
    assert set(Counter(a.participant_id for a in plan.assignments).values()) == {2 + dev + acc}
    assert plan.summary["acceptance"].unique_items == n_people * acc // 2


def test_plans_are_deterministic_and_seed_dependent():
    cfg = load_human_validation_config().assignment
    a = plan_assignments(cfg, _pools(cfg), provenance=P)
    b = plan_assignments(cfg, _pools(cfg), provenance=P)
    c = plan_assignments(cfg.model_copy(update={"seed": 1}), _pools(cfg), provenance=P)
    assert a == b and a.assignments != c.assignments
    assert AssignmentPlan.from_json(a.to_json()) == a


def test_budget_is_a_planning_number_not_a_requirement():
    cfg = AssignmentConfig(participants=participants(4), seed=0, rubric_version="r", planning_budget_per_participant=200,
                           purposes={"acceptance": PurposeSpec(mode="paired", per_participant=10)})
    plan = plan_assignments(cfg, _pools(cfg), provenance=P)
    assert plan.warnings and "provisional planning budget" in plan.warnings[0]


def test_invalid_configurations_and_short_pools():
    with pytest.raises(ValueError, match="even"):
        AssignmentConfig(participants=participants(3), seed=0, rubric_version="r",
                         purposes={"acceptance": PurposeSpec(mode="paired", per_participant=1)})
    with pytest.raises(ValueError, match="two participants"):
        AssignmentConfig(participants=participants(1), seed=0, rubric_version="r",
                         purposes={"acceptance": PurposeSpec(mode="paired", per_participant=2)})
    cfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="r",
                           purposes={"acceptance": PurposeSpec(mode="paired", per_participant=4)})
    with pytest.raises(ConfigError, match="pool has"):
        plan_assignments(cfg, {"acceptance": _pool("a", 3)}, provenance=P)


def test_purposes_are_isolated():
    cfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="r",
                           purposes={"development": PurposeSpec(mode="paired", per_participant=2),
                                     "acceptance": PurposeSpec(mode="paired", per_participant=2)})
    shared_unit = {"development": _pool("x", 2), "acceptance": _pool("x", 2)}
    with pytest.raises(LeakageError, match="both"):
        plan_assignments(cfg, shared_unit, provenance=P)
    shared_group = {"development": _pool("d", 2, group_prefix="same"), "acceptance": _pool("a", 2, group_prefix="same")}
    with pytest.raises(LeakageError, match="problem groups"):
        plan_assignments(cfg, shared_group, provenance=P)


def test_plan_contract_rejects_tampered_counts():
    cfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="r",
                           purposes={"acceptance": PurposeSpec(mode="paired", per_participant=2)})
    data = plan_assignments(cfg, _pools(cfg), provenance=P).to_dict()
    data["summary"]["acceptance"]["unique_items"] = 4
    with pytest.raises(SchemaError, match="summary counts"):
        AssignmentPlan.from_dict(data)
    data = plan_assignments(cfg, _pools(cfg), provenance=P).to_dict()
    data["assignments"][1]["item_id"] = data["assignments"][0]["item_id"]
    data["assignments"][1]["participant_id"] = data["assignments"][0]["participant_id"]
    with pytest.raises(SchemaError):
        AssignmentPlan.from_dict(data)
