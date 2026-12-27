"""TV-I1.2: qualification corrections R6 and R7, and the unqualified hybrid reference candidate (RP1-RP12)."""

from __future__ import annotations

import dataclasses
import itertools
import json
import re

import pytest

from selfcorr.errors import SchemaError
from selfcorr.testing import tv_fixtures as T
from selfcorr.testing import tv_reference_fixtures as X
from selfcorr.validation.technical import evidence as E
from selfcorr.validation.technical import fixture as F
from selfcorr.validation.technical import numerics as N
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical import reference as R
from tests.unit.test_repo_hygiene import REPO_ROOT

ISOLATED_PLAN = "00ae0db271d87b895dcf75b514f24c30452727dceda57503e2485bdf1a11735e"        # accepted with TV-I1.1
LONG = {"tv1-alg-4", "tv1-num-4", "tv1-com-4", "tv1-pro-4", "tv1-lng-3", "tv1-lng-4"}


@pytest.fixture(scope="module")
def manifest():
    return F.load_manifest()


@pytest.fixture(scope="module")
def plan(manifest):
    return P.build_plan(manifest)


@pytest.fixture(scope="module")
def hybrid(manifest):
    return P.build_plan(manifest, reference_policy=R.HYBRID)


@pytest.fixture(scope="module")
def mini(needs_models, tmp_path_factory):
    return T.mini_run(tmp_path_factory.mktemp("tv12") / "store")


def reports(plan):
    return {k: E.Check(check=k[3:].partition("@")[0], area=s.area, cell=s.cell, synthetic=False, detail="stated",
                       status="inapplicable" if s.inapplicable else "pass")
            for k, s in E.qualification_scope(plan).items()}


@pytest.fixture
def judge(manifest, plan):
    def rule(change=None, **kw):
        by = reports(plan)
        for k, v in (change or {}).items():
            by[k] = by[k].model_copy(update={"status": v})
        return E.qualification(plan, manifest, list(by.values()), **kw)
    return rule


# -- R6: the claimed scope ------------------------------------------------------------------------------------------------------


def test_an_omitted_scope_is_the_planned_one_and_an_empty_scope_supports_nothing(judge):
    everything = judge()
    assert everything.verdict == "full" and len(everything.supported_cells) == 28
    assert judge(claimed_cells=everything.supported_cells).verdict == "full"
    for empty in ([], (), iter(())):
        v = judge(claimed_cells=empty)
        assert v.verdict == "none" and v.supported_cells == []
        assert v.reasons == ["the claimed scope is empty", "no planned cell is supported"]


@pytest.mark.parametrize("claimed, reason", [
    (["1024x1"], "claimed without supporting evidence: ['1024x1']"),
    (["512x1", "1024x1"], "claimed without supporting evidence: ['1024x1']"),
    (["512x1", "512x1"], "claimed more than once: ['512x1']"), ([""], "claimed without supporting evidence: ['']")])
def test_unsupported_mixed_and_repeated_claims(judge, claimed, reason):
    v = judge(claimed_cells=claimed)
    assert v.verdict == "none" and v.supported_cells == [] and v.reasons[0] == reason


def test_a_claim_narrows_and_never_adds(judge):
    v = judge(claimed_cells=["2048x2", "512x1"])
    assert v.verdict == "restricted" and set(v.supported_cells) == {"512x1", "2048x2"}
    v = judge(claimed_cells=["512x1"])                 # legitimate: exactly one supported cell
    assert v.verdict == "restricted" and v.supported_cells == ["512x1"] and v.unsupported_cells["512x2"] == ["not claimed"]
    broken = {"A5:activation_numerics@2048x2": "fail"}
    assert judge(broken, claimed_cells=["2048x2"]).verdict == "none"         # every claimed cell failed
    assert judge(broken, claimed_cells=["512x1"]).verdict == "restricted"
    assert judge({"A1:environment": "fail"}, claimed_cells=["512x1"]).verdict == "none"          # shared defect
    with pytest.raises(SchemaError, match="not one string"):
        judge(claimed_cells="512x1")


def test_no_positive_verdict_can_be_built_without_a_supported_cell(judge, plan):
    base = dict(plan_sha256=plan.plan_sha256)
    for bad in ({"verdict": "full"}, {"verdict": "restricted"}, {"verdict": "none"},
                {"verdict": "none", "supported_cells": ["512x1"], "reasons": ["x"]},
                {"verdict": "full", "supported_cells": ["512x1"], "reasons": ["x"]},
                {"verdict": "restricted", "supported_cells": ["512x1", "512x1"]},
                {"verdict": "restricted", "supported_cells": ["512x1"], "unsupported_cells": {"512x1": ["x"]}}):
        with pytest.raises(ValueError):
            E.QualificationVerdict(**base, **bad)
    cells = judge().supported_cells
    for n, change in itertools.product((0, 1, 2, 28), (None, {f"A4:same_forward_bits@{cells[0]}": "fail"})):
        v = judge(change, claimed_cells=cells[:n])
        assert (v.verdict == "none") == (not v.supported_cells)


# -- R7: reconciliation references --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("blank", ["", " ", "\t\n"])
def test_a_blank_reference_is_refused(judge, blank):
    kw = dict(category="F3", severity=0, summary="bits differ")
    with pytest.raises(ValueError, match="names nothing"):
        E.Incident(**kw, resolved_by=blank)
    with pytest.raises(ValueError, match="names nothing"):                   # a copy skips validation; the rule does not
        judge(incidents=[E.Incident(**kw).model_copy(update={"resolved_by": blank})])


@pytest.mark.parametrize("reference", [None, "reconciliation-1", "xrec_" + "0" * 24, "xrec_" + "a" * 24 + " for F3",
                                       "resolved by the owner for 512x1"])
@pytest.mark.parametrize("kind", [dict(severity=0), dict(severity=1), dict(severity=2),
                                  dict(severity=3, blocking_rule="E4 is mandatory")])
def test_no_reference_lifts_a_blocking_incident(judge, reference, kind):
    shared = E.Incident(category="F3", summary="bits differ", resolved_by=reference, **kind)
    v = judge(incidents=[shared])
    assert shared.blocks and v.verdict == "none" and v.reasons[0].startswith("F3 scientific integrity: unresolved")
    assert (reference is None) or repr(reference) in v.reasons[0]            # kept for the report
    v = judge(incidents=[shared.model_copy(update={"cells": ("4096x8",)})])
    assert v.verdict == "restricted" and list(v.unsupported_cells) == ["4096x8"]


def test_a_signed_decision_record_is_no_reference_and_diagnostics_stay_diagnostics(judge):
    with pytest.raises(ValueError):                    # even a structured record is not accepted here
        E.Incident(category="F3", severity=0, summary="x", resolved_by={"reconciliation_id": "xrec_" + "0" * 24})
    note = E.Incident(category="F12", severity=3, summary="slow")
    noted = E.Incident(category="F12", severity=3, summary="slow", resolved_by="ticket 4")
    assert not note.blocks and not noted.blocks and judge(incidents=[note, noted]).verdict == "full"


def test_a_synthetic_report_stays_ineligible_with_a_reference(manifest, plan):
    checks = [c.model_copy(update={"synthetic": True}) for c in reports(plan).values()]
    v = E.qualification(plan, manifest, checks, incidents=[
        E.Incident(category="F3", severity=0, summary="x", resolved_by="reconciliation-1")])
    assert v.verdict == "none" and "synthetic" in v.reasons[0] and v.authorizes_scientific_operation is False


# -- RP3, RP4, RP9, RP12: identities and eligibility --------------------------------------------------------------------------


def test_the_isolated_policy_and_plan_keep_their_accepted_identity(manifest, plan, hybrid):
    assert plan.plan_sha256 == ISOLATED_PLAN and plan.reference_policy is None
    assert R.CHECKPOINTS.sha256 == "4ddc5deb8365c97759cf48af3ce88222747e3b65736fa6e1d69b4e63333c562e"
    assert N.LIMITS.sha256 == "33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d"
    assert plan.fixture_sha256 == hybrid.fixture_sha256 and plan.limits_sha256 == hybrid.limits_sha256
    assert hybrid.plan_sha256 != plan.plan_sha256 and hybrid.checkpoint_policy_sha256 == R.HYBRID.sha256
    old = {k: v for k, v in plan.model_dump(mode="json").items() if k != "reference_policy"}
    assert P.TechnicalPlan.model_validate(old) == plan                       # a plan written before this field existed
    P.check_plan(hybrid, manifest)


def test_every_policy_change_gives_another_plan_and_only_the_approved_ones_are_accepted(manifest, hybrid):
    seen = {hybrid.plan_sha256}
    for change in ({"min_assigned_cap": 4096}, {"min_assigned_cap": 16384},
                   {"isolated": R.CheckpointPolicy(random=3)}, {"isolated": R.CheckpointPolicy(early=(0, 1))}):
        policy = R.HybridReferencePolicy(**change)
        other = P.build_plan(manifest, reference_policy=policy)
        assert policy.sha256 != R.HYBRID.sha256 and other.plan_sha256 not in seen
        seen.add(other.plan_sha256)
        with pytest.raises(SchemaError, match="nobody approved"):
            P.check_plan(other, manifest)
    for frozen in ({"status": "qualified"}, {"population": "controlled"}, {"version": "tv-hybrid-reference/2"},
                   {"sentinels": "all"}, {"boundaries": "per layer"}):
        with pytest.raises(ValueError):
            R.HybridReferencePolicy(**frozen)
    with pytest.raises(ValueError, match="without its policy"):              # no relabelling either way
        P.TechnicalPlan(**{**hybrid.model_dump(), "reference_policy": None})
    with pytest.raises(ValueError, match="does not match its digest"):
        P.TechnicalPlan(**{**hybrid.model_dump(), "checkpoint_policy_sha256": R.CHECKPOINTS.sha256})


def test_eligibility_follows_the_assigned_cap_and_nothing_else():
    assert [R.HYBRID.applies(c, natural=True) for c in (8191, 8192, 8193)] == [False, True, True]
    assert not R.HYBRID.applies(36_864, natural=False)
    early = R.HYBRID.select(100, cap=8192, seed=1, sequence_id="s", boundaries={"block_transition": [32, 64, 96]})
    assert early["sentinels"] == [32, 64, 96]          # an early end changes the positions, not the method
    with pytest.raises(SchemaError, match="keeps the isolated-prefix policy"):
        R.HYBRID.select(100, cap=8191, seed=1, sequence_id="s")


def test_only_long_natural_references_change(plan, hybrid):
    a, b = ({c.case_id: c for c in x.cases} for x in (plan, hybrid))
    new = set(b) - set(a)
    assert new == {f"complete-causal-{i}" for i in LONG} and not set(a) - set(b)
    assert {k for k in a if a[k] != b[k]} == {f"cache-free-{i}" for i in LONG}
    for i in LONG:
        natural, whole = b[f"natural-{i}"], b[f"complete-causal-{i}"]
        assert natural.sampled_tokens >= 8192 and natural.partition == whole.partition == "qualification"
        assert whole.reference_forwards == 1 and \
            whole.reference_tokens == natural.natural_prompt_tokens + natural.sampled_tokens - 1
        assert whole.compare_with == (f"natural-{i}", f"cache-free-{i}")     # A-C and B-C, both direct
    assert all(c.sampled_tokens < 8192 for c in plan.group("natural") if c.case_id[8:] not in LONG)


def test_candidate_evidence_qualifies_nothing(manifest, plan, hybrid):
    v = E.qualification(hybrid, manifest, list(reports(hybrid).values()))    # every check passed and is not synthetic
    assert v.verdict == "none" and v.reasons == ["the reference method tv-hybrid-reference/1 is an unqualified candidate"]
    scope, old = E.qualification_scope(hybrid), E.qualification_scope(plan)
    assert set(scope) - set(old) == {"A5:complete_causal_reference"} and scope["A5:complete_causal_reference"].requirement == "required"
    blockers, before = P.admission_blockers(manifest, hybrid), P.admission_blockers(manifest, plan)
    assert set(before) < set(blockers) and any("RP11" in b for b in blockers)


# -- RP6, RP7: selection -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("boundaries, chosen", [
    ([], []), ([32], [32]), ([32, 64], [32, 64]), ([32, 64, 96], [32, 64, 96]), ([1, 2, 3, 4], [1, 2, 4]),
    ([5, 9, 11, 40, 41], [5, 11, 41]), ([4, 4, 3, 3, 9, 9], [3, 4, 9]), (range(32, 8192, 32), [32, 4096, 8160])])
def test_first_middle_and_last_boundary(boundaries, chosen):
    assert R.HYBRID.pick(boundaries) == chosen and R.HYBRID.pick(reversed(list(boundaries))) == chosen


def mini_select(processed, boundaries, *, cap=40, policy=X.MINI_HYBRID, **kw):
    if not isinstance(boundaries, dict):
        boundaries = {"block_transition": boundaries}
    return policy.select(processed, cap=cap, seed=kw.pop("seed", 1), sequence_id="s", boundaries=boundaries, **kw)


def test_boundaries_outside_the_processed_range_are_never_observations():
    s = mini_select(20, [-3, 0, 1, 10, 19, 20, 38, 39, 40, 99])
    assert s["eligible_boundaries"] == [1, 10, 19] == s["sentinels"]
    assert {(u["index"], u["reason"]) for u in s["unreached"]} >= {(20, "block_transition"), (38, "block_transition")}
    assert max(r["index"] for r in s["required"]) == 19 and max(u["index"] for u in s["unreached"]) < 39
    last = next(r for r in s["required"] if r["index"] == 19)
    assert "last_processed" in last["reasons"] and "isolated_prefix" in last["methods"]


def test_empty_and_single_position_realisations():
    none, one = mini_select(0, [4, 8]), mini_select(1, [4, 8])
    assert none["selected"] == none["required"] == none["sentinels"] == []
    assert [r["index"] for r in one["required"]] == [0] and one["sentinels"] == []
    assert R.hybrid_coverage(none, {}, sequence_id="s").status == "not_applicable"
    assert X.MINI_HYBRID.bound(5, 8)[1] == (1, 12)
    assert R.HybridReferencePolicy(min_assigned_cap=1).bound(5, 1) == ((0, 0), (0, 0))


def test_coincident_layers_and_events_share_one_budget_and_keep_their_reasons():
    s = mini_select(39, {"block_transition": [4, 4, 8, 12], "shard_transition": [8, 8]},
                    events={"before_removal": [7], "extension": [7, 8]})
    assert s["sentinels"] == [4, 8, 12]
    by = {r["index"]: r["reasons"] for r in s["required"]}
    assert by[7] == ["before_removal", "block_transition", "early", "extension", "shard_transition"]
    assert by[8] == ["block_transition", "extension", "shard_transition"]
    twice = mini_select(39, {"block_transition": [4, 8, 12]})
    assert [c["index"] for c in twice["selected"] if "block_transition" in c["reasons"]] == [3, 4, 7, 8, 11, 12]


def test_mandatory_isolated_checkpoints_stay_isolated():
    s = R.HYBRID.select(8191, cap=8192, seed=3, sequence_id="s", boundaries={"block_transition": range(32, 8191, 32)},
                        events={"before_removal": [499], "after_removal": [500], "extension": [4000, 4001]})
    isolated = {c["index"]: c["reasons"] for c in s["selected"]}
    assert {0, 1, 2, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8190, 499, 500, 4000, 4001} <= set(isolated)
    assert sum(r == ["random"] for r in isolated.values()) == 4
    assert {31, 32, 4095, 4096, 8159, 8160} <= set(isolated)
    required = {r["index"]: r["methods"] for r in s["required"]}
    assert all(required[i] == list(R.METHODS) for i in isolated)
    rest = {i for b in s["eligible_boundaries"] for i in (b - 1, b)} - set(isolated)
    assert len(rest) > 480 and all(required[i] == ["same_forward", "storage", "complete_causal"] for i in rest)
    assert s == R.HYBRID.select(8191, cap=8192, seed=3, sequence_id="s", boundaries={
        "block_transition": reversed(range(32, 8191, 32))}, events={"extension": [4001, 4000], "after_removal": [500],
                                                                    "before_removal": [499]})
    other = R.HYBRID.select(8191, cap=8192, seed=4, sequence_id="s", boundaries={})
    assert {c["index"] for c in other["selected"]} != set(isolated)


def test_storage_boundaries_and_events_cannot_be_confused():
    with pytest.raises(SchemaError, match="given apart"):
        mini_select(9, {"extension": [4]})
    with pytest.raises(SchemaError, match="given apart"):
        mini_select(9, [4], events={"block_transition": [4]})
    with pytest.raises(SchemaError, match="sentinel rule"):
        R.HYBRID.bound(5, 8192, {"shard_transition": [4]})


# -- bounds --------------------------------------------------------------------------------------------------------------------------


def test_the_hybrid_bound_holds_for_every_length_and_every_irregular_set_of_boundaries():
    policy = R.HybridReferencePolicy(min_assigned_cap=1)
    for cap, prompt in itertools.product((2, 6, 9), (1, 7)):
        limit = sum(policy.bound(prompt, cap), R.ReferenceWork(0, 0))
        for mask in range(2 ** (cap - 2)):             # every subset of the possible boundaries
            opened = [b + 1 for b in range(cap - 2) if mask >> b & 1]
            for processed, seed in itertools.product(range(cap), range(2)):
                s = mini_select(processed, opened, cap=cap, policy=policy, seed=seed)
                got = R.reference_work(prompt, s["selected"]) + R.ReferenceWork(bool(processed), prompt + processed)
                if processed:
                    assert got.forwards <= limit.forwards and got.tokens <= limit.tokens


@pytest.mark.parametrize("cap", [37, 150, 700])
def test_the_bound_holds_with_events_and_the_sentinels_stay_within_six(cap):
    import random

    rng = random.Random(cap)
    for trial in range(60):
        opened = rng.sample(range(1, cap), rng.randint(0, cap - 1))
        moved = [rng.randrange(cap) for _ in range(2)]
        planned = {"extension": [cap // 2 - 1, cap // 2]}
        processed, seed = rng.randint(1, cap - 1), rng.randrange(5)
        s = mini_select(processed, opened, cap=cap, seed=seed, events={**planned, "after_removal": moved})
        without = mini_select(processed, [], cap=cap, seed=seed, events={**planned, "after_removal": moved})
        assert len(s["sentinels"]) <= 3 and len(s["selected"]) <= len(without["selected"]) + 6
        isolated, whole = X.MINI_HYBRID.bound(9, cap, planned, unplaced=2)
        got = R.reference_work(9, s["selected"])
        assert got.forwards <= isolated.forwards and got.tokens <= isolated.tokens
        assert whole == (1, 9 + cap - 1) and 9 + processed <= whole.tokens
        ceiling = R.CHECKPOINTS.every_prefix(9, cap - 1)                     # the isolated policy, blocks anywhere
        old = R.reference_work(9, R.select_checkpoints(processed, cap=cap, seed=seed, sequence_id="s", events={
            **planned, "block_transition": [i for b in opened for i in (b - 1, b)]})["selected"])
        assert old.forwards <= ceiling.forwards and old.tokens <= ceiling.tokens


def test_every_prefix_by_hand():
    assert R.CHECKPOINTS.every_prefix(10, 3) == (3, 11 + 12 + 13) and R.CHECKPOINTS.every_prefix(10, 0) == (0, 0)
    for bad in ((0, 3), (4, -1)):
        with pytest.raises(SchemaError):
            R.CHECKPOINTS.every_prefix(*bad)


def test_workload_of_both_methods(manifest, plan, hybrid):
    c = P.reference_comparison(manifest)
    old, new = c["isolated_prefix"], c["hybrid_candidate"]
    assert old["plan_sha256"] == plan.plan_sha256 and new["plan_sha256"] == hybrid.plan_sha256
    assert old["regular_boundaries"]["total"] == {"forwards": 8_346, "tokens": 72_809_876}
    assert new["regular_boundaries"]["total"] == {"forwards": 3_331, "tokens": 10_280_078}
    for view in ("regular_boundaries", "any_boundaries"):                    # controlled work is untouched (RP9)
        assert old[view]["parts"]["cache_free controlled"] == new[view]["parts"]["cache_free controlled"]
    for x in (old, new):
        assert x["unknown_in_the_regular_figure"] == ["storage boundaries at unplanned positions"]
        assert all(x["regular_boundaries"]["total"][k] < x["any_boundaries"]["total"][k] for k in ("forwards", "tokens"))
        assert sum(p["tokens"] for p in x["any_boundaries"]["parts"].values()) == x["any_boundaries"]["total"]["tokens"]
    # long hybrid cases cost the same wherever blocks close; by hand for the longest one
    for part in ("isolated_prefix", "complete_causal"):
        key = f"cache_free natural, hybrid {part}"
        assert new["regular_boundaries"]["parts"][key] == new["any_boundaries"]["parts"][key]
    row = c["eligible_cases"]["tv1-lng-4"]
    fixed = [0, 1, 2, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383]
    assert row["isolated_bound"] == {"forwards": 29, "tokens": sum(
        4096 + i + 1 for i in [*fixed, *range(32_766 - 12, 32_767)])}
    assert row["complete_forward"] == {"forwards": 1, "tokens": 4096 + 32_767} and set(c["eligible_cases"]) == LONG
    assert row["memory_if_everything_is_kept"] == {"known_bytes": 36_863 * (33 * 8192 + 2 * 128_256),
                                                   "unknown": ["attention workspace, temporaries and allocator"]}
    for r in c["eligible_cases"].values():
        real = r["selection_at_full_length_with_regular_blocks"]["hybrid_isolated_part"]
        assert r["of_which_sentinels"]["forwards"] == 6 and real["tokens"] <= r["isolated_bound"]["tokens"]
    est, before = P.reconcile(hybrid), P.reconcile(plan)
    assert {k: e.known_total for k, e in est.items()} == {k: e.known_total for k, e in before.items()}


def test_future_calibration_is_apart_and_unauthorized(manifest, hybrid):
    f = P.equivalence_calibration(hybrid)
    assert len(f["sequences"]) == 15 and f["total"] == {"forwards": 30, "tokens": 2 * sum(f["sequences"].values())}
    assert "not authorized" in f["status"] and f["gpu_seconds"] is None and not any("qual" in k for k in f["sequences"])
    assert P.equivalence_calibration(P.build_plan(manifest))["total"] == f["total"]


# -- RP1, RP2, RP5, RP8: coverage of a stored miniature run --------------------------------------------------------------------


@pytest.fixture(scope="module")
def covered(mini):
    return X.hybrid_run(mini)


def test_the_stored_mini_run_is_completely_covered(mini, covered):
    found, chosen, evidence = covered
    assert [r.status for r in found] == ["complete"] * 3 and not any(r.qualifies for r in found)
    boundaries = X.storage_boundaries(mini)
    assert boundaries[mini.facts[0].sequence_id]["block_transition"] == [4, 8, 12]
    for r, f in zip(found, mini.facts):
        for row in r.rows:
            o = row.outcomes
            assert set(o.model_dump()) == set(R.METHODS)
            if row.index < f.processed_generated:
                assert o["same_forward"] == o["storage"] == o["complete_causal"] == "verified"
                assert o["isolated_prefix"] in ("verified", "not_applicable")
            else:
                assert set(o.values()) == {"not_reached"}
    problems, work = X.hybrid_work_problems(mini, chosen)
    assert problems == [] and work["mini-ari-1"]["realized"]["forwards"] <= work["mini-ari-1"]["bound"]["forwards"]


def many():
    """A selection whose fourth boundary (index 16) is no sentinel."""
    s = mini_select(39, [4, 8, 16, 20, 30])
    assert s["sentinels"] == [4, 16, 30]
    evidence = {m: {r["index"]: "verified" for r in s["required"] if m in r["methods"]} for m in R.METHODS}
    return s, evidence


def test_no_method_stands_in_for_another():
    s, good = many()
    ok = R.hybrid_coverage(s, good, sequence_id="s", policy=X.MINI_HYBRID)
    assert ok.status == "complete"
    row = next(r for r in ok.rows if "block_transition" in r.reasons and r.outcomes["isolated_prefix"] == "not_applicable")
    for method in R.METHODS:
        less = R.hybrid_coverage(s, {k: v for k, v in good.items() if k != method}, sequence_id="s")
        assert less.status == "incomplete" and all(f" {method}: missing" in p for p in less.problems)
    gap = {**good, "complete_causal": {k: v for k, v in good["complete_causal"].items() if k != row.index}}
    assert R.hybrid_coverage(s, gap, sequence_id="s").problems == (f"index {row.index} complete_causal: missing",)
    for outcome, status in (("blocked", "incomplete"), ("investigate", "investigate"), ("failed", "failed")):
        bad = {**good, "complete_causal": {**good["complete_causal"], row.index: outcome}}
        assert R.hybrid_coverage(s, bad, sequence_id="s").status == status
    with pytest.raises(SchemaError, match="unknown reference methods"):
        R.hybrid_coverage(s, {"causal_theory": {}}, sequence_id="s")


def test_an_outcome_for_an_unreached_position_is_an_error():
    s = mini_select(10, [4, 20])
    good = {m: {r["index"]: "verified" for r in s["required"] if m in r["methods"]} for m in R.METHODS}
    assert R.hybrid_coverage(s, good, sequence_id="s").status == "complete"
    good["complete_causal"][20] = "verified"
    bad = R.hybrid_coverage(s, good, sequence_id="s")
    assert bad.status == "failed" and "never processed" in bad.problems[0]


def test_a_complete_reference_fills_no_missing_original(mini):
    f = mini.facts[0]
    q = len(f.prompt_ids) + 4                          # opens a block, so it is always required
    gone = dataclasses.replace(mini, fetch=lambda s, L, p: None if (s, L, p) == (f.sequence_id, 2, q) else mini.fetch(s, L, p))
    found, _, evidence = X.hybrid_run(gone)
    got = evidence[f.sequence_id]
    assert {got[m][4] for m in R.METHODS} == {"missing"} and found[0].status == "incomplete"
    whole = R.complete_causal_reference(mini.model, f)
    own = X.cached_state(X.World("m", mini.model, mini.facts, mini.seen, gone), f, q)
    assert own.blocks[2] is None and whole.state(q).blocks[2] is not None and whole.origin == R.REFERENCE_ORIGIN
    rows = X.compare_states(whole.state(q), own)
    assert [r["layer"] for r in rows if r.get("missing")] == [2] and N.worst(r["zone"] for r in rows) == "undefined"
    assert [r.index for r in found[0].rows if "missing" in r.outcomes.values()] == [4]


def test_storage_and_same_forward_outcomes_are_told_apart(mini):
    f, out = mini.facts[0], {}
    key = (f.sequence_id, 0)
    twice = {**mini.stored, key: [*mini.stored[key], mini.stored[key][0]]}
    R.verify_coordinates(mini.seen, mini.facts, mini.fetch, twice, num_layers=4, outcomes=out)
    assert out[(*key, mini.stored[key][0])] == ("verified", "failed") and len(out) == 112
    assert sum(v == ("verified", "verified") for v in out.values()) == 111


# -- RP5, RP10: three paths ------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["float32", "bfloat16"])
def paths(needs_models, request, tmp_path_factory):
    ws = X.worlds(tmp_path_factory.mktemp("paths"), request.param)
    return request.param, ws, {w.name: X.compare_paths(w) for w in ws}


def test_three_paths_are_compared_directly_at_every_layer(paths):
    dtype, ws, rows = paths
    for w in ws:
        got = X.digest_rows(rows[w.name])
        assert list(got) and set(got) == {"A-B", "A-C", "B-C"}
        assert got["A-C"]["positions"] == sum(len(f.logical_ids) for f in w.facts)
        for pair, d in got.items():
            assert d["layers"] == [0, 1, 2, 3] and d["sequences"] == len(w.facts)
            assert d["zones"]["fail"] == d["zones"]["undefined"] == 0
            if dtype == "float32":                     # BF16 rounding may need investigation and is reported as such
                assert d["zones"]["investigate"] == 0 and d["worst"]["relative_l2"] < 1e-5
    layers = {r["layer"] for v in rows.values() for r in v}
    assert layers == {0, 1, 2, 3, "raw final output", "normalized final", "logits"}
    assert [w.facts[0].processed_generated for w in ws] == [13, 69, 19, 0]
    single = rows[ws[3].name]                          # nothing generated was processed: prompt positions only
    assert all(r["prompt"] for r in single) and {r["position"] for r in single} == {0, 1, 2}


def test_the_complete_input_is_the_processed_sequence(paths):
    _, ws, _ = paths
    for f in ws[0].facts:
        c = R.complete_causal_reference(ws[0].model, f)
        assert c.ids == f.prompt_ids + f.emitted_ids[:-1] and c.problems(f, 4) == []
        assert N.same_bits(c.blocks[3], c.norm_input) and not N.same_bits(c.norm_input, c.norm_output)
        assert c.state(0).method == "complete_causal" and R.cache_free_state(ws[0].model, [1, 2]).method == "isolated_prefix"
        for q in (-1, len(c.ids)):                     # the terminal token has no state
            with pytest.raises(SchemaError, match="outside the processed sequence"):
                c.state(q)


def test_every_defect_of_a_complete_reference_is_detected(paths):
    _, ws, _ = paths
    found = X.reference_faults(ws[0])
    assert len(found) == 11 and all(found.values()), found


# -- suffix invariance ----------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_models")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_later_tokens_do_not_change_earlier_states(dtype):
    s = X.suffix_report(dtype)
    same = s["equal_shape"]
    assert same["zones"]["green"] == sum(same["zones"].values()) > 1000 and same["layers"] == [0, 1, 2, 3]
    assert s["prefix_lengths"] == [1, 3, 12, 64]
    assert s["changed_shape_diagnostic"]["zones"]["fail"] == 0
    assert s["future_leak_control"]["detected"]
    model, _ = X.model_of(dtype)
    last = [r for r in X.suffix_rows(model, [4, 5, 6], [9, 9], [8, 1]) if r["position"] == 2]
    assert last and N.worst(r["zone"] for r in last) == "green"
    a, b = (R.complete_causal_reference(model, R.SequenceFacts("a", (4, 5, x), (0,), 1)) for x in (9, 8))
    assert not N.same_bits(a.blocks[3][2], b.blocks[3][2])                   # different contents really reach the model


# -- report ------------------------------------------------------------------------------------------------------------------------------


def test_the_report_maps_every_requirement_to_existing_tests():
    text = (REPO_ROOT / "docs/TV_I1_2_HYBRID_REFERENCE_REPORT.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| (R[67]|RP\d+) \| (.+) \|$", text, re.M))
    assert set(rows) == {"R6", "R7", *(f"RP{i}" for i in range(1, 13))}
    sources = "".join(p.read_text(encoding="utf-8") for p in (REPO_ROOT / "tests/unit").glob("test_tv_*.py"))
    named = set(re.findall(r"`(test_\w+)`", text))
    assert len(named) > 20 and not [n for n in named if f"def {n}(" not in sources]
    for digest in (ISOLATED_PLAN, R.HYBRID.sha256, R.CHECKPOINTS.sha256, N.LIMITS.sha256):
        assert digest in text
    assert P.build_plan(F.load_manifest(), reference_policy=R.HYBRID).plan_sha256 in text


def test_the_comparison_is_plain_json(manifest):
    assert json.loads(json.dumps(P.reference_comparison(manifest), allow_nan=False))["reduction_percent"]
