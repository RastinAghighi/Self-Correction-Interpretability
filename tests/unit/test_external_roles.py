"""Stage 5B role separation for external records: problem-group leakage across resources, protected-evaluation
isolation, reservations and use gates."""

from __future__ import annotations

import pytest

from selfcorr.annotation.external import AdapterContext, prm800k, processbench, reasoningflow
from selfcorr.annotation.external.common import problem_group_key
from selfcorr.annotation.external.roles import (
    RoleEntry,
    RolePartition,
    RolePolicy,
    assign_roles,
    check_role_isolation,
    require_development_use,
    require_independent_evaluation,
)
from selfcorr.annotation.validation_config import load_human_validation_config
from selfcorr.errors import LeakageError
from selfcorr.testing import external_fixtures as xf
from selfcorr.testing.annotation_fixtures import provenance_record


def _policy(**over) -> RolePolicy:
    data = {"policy_id": "t", "salt": "s", "fractions": {"calibration": 0.3, "judge_development": 0.4,
                                                          "independent_evaluation": 0.3},
            "reserved": {"processbench": "independent_evaluation"}, "protected_overlap": "exclude",
            "allowed_domains": ["math", "aime2024"], "calibration_requires_human": True, **over}
    return RolePolicy(**data)


@pytest.fixture
def records(tmp_path):
    ctx = AdapterContext.create(provenance_record())
    prm = list(prm800k.iter_records(ctx, xf.write_jsonl(tmp_path / "p2.jsonl", [xf.prm800k_phase2_row()]), "phase2_train"))
    pb = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "o.json", xf.processbench_rows()), "olympiadbench"))
    rf = list(reasoningflow.iter_records(ctx, xf.write_jsonl(tmp_path / "rf.jsonl", [
        xf.reasoningflow_row(human=True), xf.reasoningflow_row(human=False, doc_id="x")]), "test"))
    return prm, pb, rf


def test_same_problem_across_resources_shares_one_role(records):
    prm, pb, rf = records
    assert prm[0].problem_group_key == pb[0].problem_group_key        # same MATH-style problem in both sources
    part = assign_roles([*prm, *pb, *rf], _policy())
    assert part.role_of(prm[0].external_record_id) == part.role_of(pb[0].external_record_id) == "independent_evaluation"
    assert "resource_reservation" in next(e for e in part.entries if e.external_record_id == prm[0].external_record_id).reasons
    check_role_isolation(part)


def test_protected_overlap_is_excluded_or_evaluation_only(records):
    prm, pb, rf = records
    protected = {problem_group_key(rf[0].problem_text)}
    part = assign_roles([*prm, *pb, *rf], _policy(), protected_group_keys=protected)
    assert {part.role_of(r.external_record_id) for r in rf} == {"excluded"}
    part2 = assign_roles([*prm, *pb, *rf], _policy(protected_overlap="independent_evaluation_only"),
                         protected_group_keys=protected)
    assert {part2.role_of(r.external_record_id) for r in rf} == {"independent_evaluation"}


def test_declared_protected_sources_never_reach_development(tmp_path):
    ctx = AdapterContext.create(provenance_record())
    recs = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "g.json", xf.processbench_rows()), "gsm8k"))
    assert all(r.declared_protected_overlap == ["gsm8k"] for r in recs)
    part = assign_roles(recs, _policy(reserved={}, fractions={"calibration": 1.0, "judge_development": 0.0,
                                                              "independent_evaluation": 0.0}))
    assert set(part.counts()) == {"excluded"}


def test_calibration_requires_human_and_domain_filter(records):
    *_, rf = records
    part = assign_roles(rf, _policy(fractions={"calibration": 1.0, "judge_development": 0.0,
                                               "independent_evaluation": 0.0}))
    human, auto = rf
    assert part.role_of(human.external_record_id) == "calibration"
    assert part.role_of(auto.external_record_id) == "excluded"
    part = assign_roles(rf, _policy(allowed_domains=["math"]))
    assert set(part.counts()) == {"excluded"}                         # aime2024 is not in the allow-list


def test_group_spanning_roles_is_detected():
    entries = [RoleEntry(external_record_id="a", resource="prm800k", problem_group_key="k", role="calibration"),
               RoleEntry(external_record_id="b", resource="reasoningflow", problem_group_key="k",
                         role="independent_evaluation")]
    with pytest.raises(LeakageError, match="span roles"):
        check_role_isolation(RolePartition(policy_id="x", policy_digest="0" * 64, entries=entries))


def test_use_gates_protect_independent_evaluation(records):
    prm, pb, rf = records
    part = assign_roles([*prm, *pb, *rf], _policy())
    ev = part.ids("independent_evaluation")
    with pytest.raises(LeakageError, match="judge development"):
        require_development_use(part, ev)
    require_independent_evaluation(part, ev)
    dev = part.ids("calibration") + part.ids("judge_development")
    if dev:
        with pytest.raises(LeakageError):
            require_independent_evaluation(part, dev)


def test_role_assignment_is_deterministic_and_config_loads(records):
    prm, pb, rf = records
    a = assign_roles([*prm, *pb, *rf], _policy())
    b = assign_roles(list(reversed([*prm, *pb, *rf])), _policy())
    assert sorted(a.entries, key=lambda e: e.external_record_id) == sorted(b.entries, key=lambda e: e.external_record_id)
    cfg = load_human_validation_config()
    assert cfg.roles.protected_overlap == "exclude" and cfg.roles.reserved == {"processbench": "independent_evaluation"}
