"""TV-I1.1 corrections R1-R5, safeguards A1-A4 and the near-zero rule G4. Hand-written cases; no pretrained file."""

from __future__ import annotations

import dataclasses
import itertools
import math
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import tv_fixtures as T
from selfcorr.validation.technical import evidence as E
from selfcorr.validation.technical import fixture as F
from selfcorr.validation.technical import numerics as N
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical import reference as R

NAN, INF = float("nan"), float("inf")


@pytest.fixture(scope="module")
def manifest():
    return F.load_manifest()


@pytest.fixture(scope="module")
def plan(manifest):
    return P.build_plan(manifest)


@pytest.fixture(scope="module")
def run(needs_models, tmp_path_factory):
    return T.mini_run(tmp_path_factory.mktemp("tv11") / "store")


# -- R1: qualification membership ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reported(plan):
    """One report of every planned check with its only acceptable outcome, as a real run would file it."""
    return {k: E.Check(check=k[3:].partition("@")[0], area=s.area, cell=s.cell, synthetic=False, detail="stated",
                       status="inapplicable" if s.inapplicable else "pass")
            for k, s in E.qualification_scope(plan).items()}


@pytest.fixture
def judge(manifest, plan, reported):
    def run_rule(change=None, drop=(), extra=(), **kw):
        by = {**reported, **{k: reported[k].model_copy(update={"status": v}) for k, v in (change or {}).items()}}
        return E.qualification(plan, manifest, [c for k, c in by.items() if k not in drop] + list(extra), **kw)
    return run_rule


def test_all_mandatory_checks_give_a_full_verdict_that_authorizes_nothing(judge, reported):
    assert all(k == c.check_id for k, c in reported.items())
    v = judge()
    assert v.verdict == "full" and len(v.supported_cells) == 28 and not (v.reasons or v.diagnostics)
    assert v.authorizes_scientific_operation is False


@pytest.mark.parametrize("status", ["inapplicable", "fail", "incomplete", "blocked", "not_run"])
def test_a_passing_check_never_covers_for_another_mandatory_one(judge, status):
    v = judge({"A4:hidden_states_short": status})
    assert v.verdict == "none" and v.supported_cells == [] and v.reasons[0].startswith(f"A4:hidden_states_short: {status}")


def test_missing_duplicate_conflicting_and_unplanned_reports(judge, reported):
    one = reported["A4:hidden_states_short"]
    assert "A4:hidden_states_short: missing" in judge(drop=["A4:hidden_states_short"]).reasons
    area = judge(drop=[k for k, c in reported.items() if c.area == "A6"])
    assert area.verdict == "none" and len(area.reasons) > 20
    assert "reported twice" in judge(extra=[one]).reasons[0]
    assert "conflicting outcomes" in judge(extra=[one.model_copy(update={"status": "fail"})]).reasons[0]
    odd = one.model_copy(update={"check": "something_else"})
    assert judge(extra=[odd]).reasons == ["A4:something_else: not part of the planned scope"]
    cell = one.model_copy(update={"check": "same_forward_bits", "cell": "1024x1"})
    assert judge(extra=[cell]).verdict == "none"
    assert E.Check(check="x", area="A1", status="pass").check_id != E.Check(check="x", area="A2", status="pass").check_id


def test_cells_are_derived_from_their_own_evidence(judge):
    v = judge({"A5:activation_numerics@2048x4": "fail"})
    assert v.verdict == "restricted" and "2048x4" not in v.supported_cells and len(v.supported_cells) == 27
    assert v.unsupported_cells == {"2048x4": ["A5:activation_numerics@2048x4: fail"]}
    v = judge(drop=["A4:same_forward_bits@2048x4"], claimed_cells=["512x1", "2048x4"])
    assert v.verdict == "none" and "claimed without supporting evidence: ['2048x4']" in v.reasons
    assert judge(claimed_cells=["1024x1"]).verdict == "none"
    v = judge(claimed_cells=["512x1", "512x2"])
    assert v.verdict == "restricted" and v.supported_cells == ["512x1", "512x2"]
    v = judge({"A5:activation_numerics@2048x1": "fail"})                     # the reference of its context
    assert v.verdict == "restricted" and not [c for c in v.supported_cells if c.startswith("2048x")]


def test_optional_target_and_shared_defects(judge):
    v = judge({f"{a}:{n}@512x32": "not_run" for a, n in E.PER_CELL})
    assert v.verdict == "full" and list(v.unsupported_cells) == ["512x32"]   # an optional cell nobody ran
    v = judge({"A6:writer:block-1m": "fail"})
    assert v.verdict == "full" and v.diagnostics == ["A6:writer:block-1m: fail"]
    assert judge({"A3:edge:near_maximum_context": "not_run"}).verdict == "restricted"            # target, not optional
    assert judge({"A4:same_forward_bits": "fail"}).verdict == "none"         # shared integrity


def test_incidents_block_their_scope(judge):
    shared = E.Incident(category="F3", severity=0, summary="bits differ")
    local = E.Incident(category="F4", severity=2, summary="investigate", cells=("4096x8",))
    assert judge(incidents=[shared]).verdict == "none"
    v = judge(incidents=[local])
    assert v.verdict == "restricted" and "4096x8" in v.unsupported_cells
    assert judge(incidents=[local.model_copy(update={"cells": ("4096x8", "unknown")})]).verdict == "none"
    # TV-I1.2 (R7): a reference alone resolved this incident before; it is a claim and lifts nothing
    assert judge(incidents=[shared.model_copy(update={"resolved_by": "reconciliation-1"})]).verdict == "none"
    assert judge(incidents=[E.Incident(category="F12", severity=3, summary="slow")]).verdict == "full"


def test_only_predetermined_checks_are_inapplicable(judge):
    k = "A4:original_activations:immediate_eos"
    assert "no processed generated position" in E.INAPPLICABLE[k]
    v = judge({k: "pass"})                             # a non-empty result for an empty expected set
    assert v.verdict == "none" and v.reasons == [f"{k}: pass"]


def test_synthetic_checks_and_altered_plans_qualify_nothing(judge, manifest, plan, reported):
    one = reported["A1:environment"].model_copy(update={"synthetic": True})
    v = judge(drop=["A1:environment"], extra=[one])
    assert v.verdict == "none" and "synthetic" in v.reasons[0]
    less = [c for c in plan.cases if c.case_id != "recovery-low_disk"]
    short = P.TechnicalPlan(fixture_sha256=plan.fixture_sha256, limits_sha256=plan.limits_sha256, cases=less,
                            plan_sha256=P._digest(plan.fixture_sha256, plan.limits_sha256, less))
    with pytest.raises(SchemaError, match="departs"):  # the scope cannot be reduced through the plan
        E.qualification(short, manifest, list(reported.values()))


# -- R2: coordinate inventories ------------------------------------------------------------------------------------------------


ROW = torch.tensor([[[1.0, 2.0]]]) if find_spec("torch") else None


def _verify(stored, *, facts=None, fetch=None, layers=1, seen=None):
    facts = facts or [R.SequenceFacts("a", (7,), (8, 9), 2)]                 # one processed generated token: position 1
    seen = seen or [SimpleNamespace(blocks={L: ROW * (10 * f + L + 1) for L in range(layers)}) for f in range(2)]
    good = lambda s, L, p: seen[1].blocks[L][0, 0] if (s, p) == ("a", 1) else None       # noqa: E731
    return R.verify_coordinates(seen, facts, fetch or good, stored, num_layers=layers)


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("stored, why", [
    ({("a", 0): [1, 1]}, "stored more than once"),     # reviewed case A
    ({}, "no stored inventory"),                       # reviewed case B
    ({("a", 0): []}, "missing from the inventory"), ({("a", 0): [0, 1]}, "unexpected positions [0]"),
    ({("a", 0): [1, 2]}, "unexpected positions [2]"),  # the emitted, unprocessed terminal token
    ({("a", 0): [1, -1]}, "unexpected positions [-1]"), ({("a", 0): [1], ("a", 1): [1]}, "stored but not expected"),
    ({("a", 0): [1], ("b", 0): []}, "stored but not expected")])
def test_a_wrong_inventory_is_reported_although_every_fetch_succeeds(stored, why):
    rep = _verify(stored)
    assert why in " ".join(rep.problems) and rep.status == "fail"
    assert _verify({("a", 0): [1]}).status == "pass"


@pytest.mark.usefixtures("needs_torch")
def test_verified_counts_need_inventory_and_payload():
    assert _verify({}).verified == _verify({("a", 0): [1, 1]}).verified == 0
    gone = _verify({("a", 0): [1]}, fetch=lambda *k: None)
    assert gone.verified == 0 and "although the inventory declares it" in gone.problems[0]
    layer = _verify({("a", 0): [1]}, layers=2)
    assert layer.problems == ["a layer 1: no stored inventory"] and (layer.expected, layer.verified) == (2, 1)


@pytest.mark.parametrize("payload, why", [
    (ROW[0, 0] * 5, "bits differ"), (ROW[0, 0, :1], "shape"), (ROW[0, 0].to(torch.float64), "dtype")]
    if find_spec("torch") else [])
def test_wrong_payloads(payload, why):
    rep = _verify({("a", 0): [1]}, fetch=lambda s, L, p: payload if p == 1 else None)
    assert why in rep.problems[0] and rep.status == "fail"


@pytest.mark.usefixtures("needs_torch")
def test_a_reader_that_returns_an_unprocessed_token_or_a_repeated_identity():
    rep = _verify({("a", 0): [1]}, fetch=lambda s, L, p: ROW[0, 0] * 11)
    assert "never processed" in rep.problems[0]
    twice = [R.SequenceFacts("a", (7,), (8, 9), 2)] * 2
    rep = _verify({("a", 0): [1]}, facts=twice)
    assert "expected 2 times" in rep.problems[0] and rep.status == "fail"
    assert "did not observe" in rep.problems[-1]       # a truncated observation is a finding, not a crash


@pytest.mark.usefixtures("needs_torch")
def test_an_empty_expected_set_is_not_a_verified_one():
    empty = [R.SequenceFacts("a", (7,), (8,), 1)]
    rep = _verify({}, facts=empty, fetch=lambda *k: None)
    assert (rep.expected, rep.verified, rep.status) == (0, 0, "not_applicable")
    assert _verify({("a", 0): [1]}, facts=empty, fetch=lambda *k: None).status == "fail"


def test_the_stored_inventory_keeps_the_multiplicity_of_blocks(run):
    assert sum(map(len, run.stored.values())) == 112
    assert all(v == sorted(set(v)) for v in run.stored.values())


# -- R3: reference workload -----------------------------------------------------------------------------------------------------


def _work(processed, cap, prompt, *, seed=1, sid="s", events=None):
    return R.reference_work(prompt, R.select_checkpoints(processed, cap=cap, seed=seed, sequence_id=sid,
                                                         events=events)["selected"])


def test_the_reviewed_discrepancy_and_its_bound(manifest, plan):
    kw = dict(seed=manifest.checkpoint_seed, sid="tv1-ari-2")
    events = R.CHECKPOINTS.planned_events(128, block_rows=P.BLOCK_ROWS)
    assert events == {"block_transition": [31, 32, 63, 64, 95, 96]}
    assert _work(127, 128, 109, **kw) == (13, 1916) and _work(127, 128, 109, events=events, **kw) == (17, 2634)
    case = next(c for c in plan.cases if c.case_id == "cache-free-tv1-ari-2")
    assert (case.reference_forwards, case.reference_tokens) == R.CHECKPOINTS.bound(109, 128, events, unplaced=2) == \
        (19, 3360)


def test_the_bound_holds_for_every_length_seed_and_event_subset_of_a_small_domain():
    policy = R.CHECKPOINTS
    for cap, rows, prompt in itertools.product(range(1, 23), (2, 3, 5), (1, 9)):
        planned = policy.planned_events(cap, block_rows=rows, shard_rows=2 * rows, standard_boundary=cap // 2 or None)
        plain, more = policy.bound(prompt, cap, planned), policy.bound(prompt, cap, planned, unplaced=2)
        for processed, seed in itertools.product(range(cap), range(3)):
            for names in ((), ("block_transition",), tuple(planned)):
                got = _work(processed, cap, prompt, seed=seed, events={k: planned[k] for k in names if k in planned})
                assert got.forwards <= plain.forwards and got.tokens <= plain.tokens
            for i in range(0, cap, 4):                 # one event at an unplanned place
                got = _work(processed, cap, prompt, seed=seed, events={**planned, "after_removal": [i, i + 1]})
                assert got.forwards <= more.forwards and got.tokens <= more.tokens


def test_neither_a_longer_execution_nor_a_further_event_lowers_the_cost():
    """Checked instead of assumed: why the largest length and all planned events are the case to price."""
    for seed, rows in itertools.product(range(6), (3, 32)):
        events = R.CHECKPOINTS.planned_events(140, block_rows=rows)
        costs = [_work(n, 140, 7, seed=seed, events=events) for n in range(140)]
        assert all(a.tokens < b.tokens and a.forwards <= b.forwards for a, b in zip(costs, costs[1:]))
        for n in (1, 5, 31, 64, 128, 139):
            without = _work(n, 140, 7, seed=seed)
            for i in range(0, 139, 5):
                more = _work(n, 140, 7, seed=seed, events={"after_removal": [i]})
                assert more.tokens >= without.tokens and more.forwards >= without.forwards


def test_overlapping_events_change_the_random_selection_and_keep_all_reasons():
    def randoms(events):
        s = R.select_checkpoints(60, cap=61, seed=1, sequence_id="s", events=events)["selected"]
        return {c["index"] for c in s if c["reasons"] == ["random"]}, {c["index"]: c["reasons"] for c in s}

    plain, _ = randoms(None)
    hit = sorted(plain)[0]
    moved, reasons = randoms({"block_transition": [hit], "shard_transition": [hit], "extension": [hit, 31]})
    assert moved != plain and len(moved) == len(plain) == 4
    assert reasons[hit] == ["block_transition", "extension", "shard_transition"]
    assert reasons[31] == ["early", "extension"]


def test_many_block_and_shard_transitions_at_the_largest_cap():
    e = R.CHECKPOINTS.planned_events(32768, block_rows=32, shard_rows=64)
    assert len(e["block_transition"]) == 2 * 1023 and set(e["shard_transition"]) < set(e["block_transition"])
    got = _work(32767, 32768, 4096, events=e)
    limit = R.CHECKPOINTS.bound(4096, 32768, e)
    assert limit.tokens * 0.998 < got.tokens <= limit.tokens and got.forwards <= limit.forwards
    assert R.CHECKPOINTS.bound(5, 1) == (0, 0) == _work(0, 1, 5)
    assert _work(0, 100, 5, events=e) == (0, 0)        # an immediate end of sequence


def test_the_selection_refuses_what_the_policy_does_not_know():
    with pytest.raises(SchemaError, match="outside the checkpoint policy"):
        R.select_checkpoints(3, cap=9, seed=1, sequence_id="s", events={"surprise": [1]})
    for processed, cap in ((9, 9), (-1, 9), (0, 0)):
        with pytest.raises(SchemaError):
            R.select_checkpoints(processed, cap=cap, seed=1, sequence_id="s")


def test_removal_events_cover_every_survivor_of_every_case():
    events = P.removal_events()
    assert set(events) == set(range(8))
    # "middle": row 1 leaves after 16 tokens; rows 2 and 3 move up
    assert {14} <= set(events[2]["before_removal"]) and 15 in events[2]["row_change"] and 16 in events[3]["next_after_removal"]
    assert "row_change" not in events[0]


def test_controlled_references_recompute_every_sequence(plan):
    by = {c.case_id: c for c in plan.cases}
    assert by["cache-free-removal-cal"].reference_sequences == 8 and by["cache-free-pad-cal-128"].reference_sequences == 2
    assert by["cache-free-batch-cal-512-rows3to4"].reference_sequences == 2
    for c in plan.group("cache_free"):
        assert c.reference_forwards >= 9 * c.reference_sequences             # more than the former three forwards
    one = by["cache-free-pad-cal-512"]
    events = R.CHECKPOINTS.planned_events(65, block_rows=32)
    assert (one.reference_forwards, one.reference_tokens) == R.CHECKPOINTS.bound(512, 65, events)
    for cell in (c for c in plan.group("batch") if c.settings["profile"] == "synchronous_capture" and c.settings["batch"] > 1):
        refs = [by[i] for i in cell.compare_with if by[i].group == "cache_free"]
        assert sum(r.reference_sequences for r in refs) >= cell.settings["batch"] - 1
    assert "extension" in R.CHECKPOINTS.planned_events(65, standard_boundary=32) and by["cache-free-extension-cal"]


def test_reference_totals_count_runs_and_stay_unknown(manifest, plan):
    est = P.reference_estimates(plan)
    assert est["reference_tokens"].known_total == 72_809_876 and est["reference_forwards"].known_total == 8_346
    assert est["reference_tokens"].unknown and est["reference_tokens"].fits is None
    # TV-I1.3 (RC1): the unknown has a finite ceiling; what blocks is that nothing enforces its assumptions yet
    assert any(b.startswith("reference work: its ceiling assumes") for b in P.admission_blockers(manifest, plan))
    k = next(i for i, c in enumerate(plan.cases) if c.group == "cache_free")
    cases = [c.model_copy(update={"warmups": 1, "repetitions": 3}) if i == k else c for i, c in enumerate(plan.cases)]
    more = P.reference_estimates(plan.model_copy(update={"cases": cases}))["reference_tokens"].known_total
    assert more == est["reference_tokens"].known_total + 3 * plan.cases[k].reference_tokens


def test_the_realized_mini_run_stays_within_the_declared_bound(run):
    _, marks = T.cache_free_rows(run, 7)
    problems, text = T.reference_work_problems(run, marks)
    assert problems == [] and "at most" in text


# -- R4: sealed outcomes --------------------------------------------------------------------------------------------------------


def test_outcomes_are_snapshots_in_both_directions():
    box = F.PartitionedOutcomes(T.mini_manifest(), "a" * 64)
    given = {"zone": "fail", "worst": [0.4]}
    box.record("mini-num-1", given)
    box.record("mini-ari-1", {"rows": [1]})
    with pytest.raises(SafetyGateError, match="sealed"):
        box.qualification("a" * 64)
    with pytest.raises(SafetyGateError, match="incomplete"):
        box.close_calibration()
    box.record("mini-alg-1", {"rows": [2]})
    given["zone"], given["worst"][0] = "pass", 0.0
    box.calibration()["mini-ari-1"]["rows"].append(9)
    assert box.calibration()["mini-ari-1"] == {"rows": [1]}
    box.close_calibration()
    for _ in range(3):                                 # repeated reading is allowed and changes nothing
        got = box.qualification("a" * 64)
        assert got == {"mini-num-1": {"zone": "fail", "worst": [0.4]}}
        got["mini-num-1"]["zone"] = "pass"
        got["mini-num-1"]["worst"].clear()
    with pytest.raises(SchemaError, match="never replaced"):
        box.record("mini-num-1", {"zone": "pass"})
    with pytest.raises(SchemaError, match="never replaced"):
        box.record("mini-ari-1", {})


def test_criteria_and_partitions_cannot_be_reassigned():
    box = F.PartitionedOutcomes(T.mini_manifest(), "a" * 64)
    with pytest.raises(AttributeError):
        box.frozen_criteria_sha256 = "b" * 64
    with pytest.raises(AttributeError):
        box.partitions = {}
    with pytest.raises(TypeError):
        box.partitions["mini-num-1"] = "calibration"
    for k in ("mini-ari-1", "mini-alg-1"):
        box.record(k, 1)
    box.close_calibration()
    with pytest.raises(SafetyGateError, match="criteria changed"):
        box.qualification("b" * 64)
    assert box.qualification("a" * 64) == {}


# -- R5: generation cap ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("emitted, cap, boundary, problems", [
    ((4, 9), 4, None, []), ((4, 9), 2, None, []), ((4, 5), 2, None, []), ((9,), 1, None, []),
    ((4, 5, 9), 2, None, ["more than its cap"]),       # the reviewed case
    ((4, 5, 6), 2, None, ["more than its cap"]), ((4, 5), 3, None, ["without an end-of-sequence"]),
    ((9, 4, 9), 5, None, ["after its end-of-sequence"]), ((4, 9, 5), 5, None, ["after its end-of-sequence"]),
    ((9, 9, 9), 2, None, ["more than its cap", "after its end-of-sequence"]), ((), 2, None, ["nothing was emitted"]),
    ((4,), 0, None, ["not a positive integer"]), ((4,), -1, None, ["not a positive integer"]),
    ((4,), True, None, ["not a positive integer"]), ((4,), 1.0, None, ["not a positive integer"]),
    ((4, 5, 6, 7), 4, 2, []), ((4, 5, 9), 4, 2, []),   # beyond the standard VIEW of an extended execution
    ((4, 5, 6, 7, 8), 4, 2, ["more than its cap"]), ((4, 5), 4, 2, ["without an end-of-sequence"]),
    ((4, 5), 2, 3, ["standard boundary"])])
def test_cap_and_end_of_sequence_are_judged_separately(emitted, cap, boundary, problems):
    got = R.termination_problems([R.SequenceFacts("a", (1,), emitted, cap, boundary)], [9])
    assert len(got) == len(problems) and all(w in g for w, g in zip(problems, got)), got


# -- A1: cache comparison ----------------------------------------------------------------------------------------------------------


def test_a_truncated_cache_observation_never_passes(run):
    i = next(k for k, o in enumerate(run.seen) if o.cache_before is not None)
    o = run.seen[i]

    def check(**kw):
        seen = [dataclasses.replace(x, **kw) if k == i else x for k, x in enumerate(run.seen)]
        return R.check_execution(seen, run.facts, eos_ids=[run.eos], num_layers=run.num_layers)

    assert check() == []
    (k0, v0), *rest = o.cache_before
    (p0, q0), *old = o.previous_cache_after
    cases = {"after not observed": (dict(cache_before=None), "after the removal were not observed"),
             "nothing observed": (dict(cache_before=None, previous_cache_after=None), "were not observed"),
             "empty": (dict(cache_before=[]), "cover 0 of 4 layers"),
             "layer after": (dict(cache_before=o.cache_before[:-1]), "cover 3 of 4 layers"),
             "layer before": (dict(previous_cache_after=o.previous_cache_after[:-1]), "cover 3 of 4 layers"),
             "extra layer": (dict(cache_before=[*o.cache_before, (k0, v0)]), "cover 5 of 4 layers"),
             "component": (dict(cache_before=[(k0,), *rest]), "not both observed"),
             "no value": (dict(cache_before=[(k0, None), *rest]), "not both observed"),
             "row after": (dict(cache_before=[(k0[:1], v0), *rest]), "expected 2 rows"),
             "row before": (dict(previous_cache_after=[(p0[:2], q0), *old]), "expected 3 rows"),
             "column": (dict(cache_before=[(k0, v0[:, :, :-1]), *rest]), "columns"),
             "dtype": (dict(cache_before=[(k0.to(torch.float64), v0), *rest]), "dtype"),
             "heads": (dict(cache_before=[(k0[:, :1], v0), *rest]), "shape"),
             "swapped rows": (dict(cache_before=[(k0.flip(0), v0), *rest]), "bits differ")}
    for name, (kw, why) in cases.items():
        assert any(why in p for p in check(**kw)), name


# -- A2: cross-trace retrieval ----------------------------------------------------------------------------------------------------


def test_cross_trace_retrieval_needs_two_observed_traces(plan):
    case = next(c for c in plan.cases if c.case_id == "read-matched_cross_trace")
    assert len(set(case.depends_on)) == len(set(case.fallback_from)) == 2
    a = P.StorageTrace("cap-a", "seq-a", 64, (("s1", "s2"),) * 2)
    b = P.StorageTrace("cap-b", "seq-b", 64, (("s3", "s4"),) * 2)
    src, other = case.depends_on
    assert P.storage_source(case, {src: [a], other: [b]}) == case.depends_on
    fallback = dict(zip(case.fallback_from, ([a], [b])))
    empty = b._replace(positions=0, layer_shards=())
    same_shard = b._replace(layer_shards=a.layer_shards)
    for second in ([], [empty], [same_shard], [a], [b._replace(sequence_id="seq-a")]):
        assert P.storage_source(case, {src: [a], other: second, **fallback}) == case.fallback_from
        with pytest.raises(SchemaError, match="neither source"):
            P.storage_source(case, {src: [a], other: second})


def test_a_short_natural_trace_establishes_no_transition(plan):
    case = next(c for c in plan.cases if c.case_id == "writer-c_sync")
    short = P.StorageTrace("cap-a", "seq-a", 20, (("s1",),) * 2)
    one_shard = short._replace(positions=40, layer_shards=(("s1", "s1"),) * 2)
    full = short._replace(positions=64, layer_shards=(("s1", "s2"),) * 2)
    assert len(P.storage_claim_problems(case.storage_claims, [short])) == 2
    assert [p.split(":")[0] for p in P.storage_claim_problems(case.storage_claims, [one_shard])] == ["shard_transition"]
    assert P.storage_source(case, {case.depends_on[0]: [short], case.fallback_from[0]: [full]}) == case.fallback_from
    # the controlled fallback crosses both boundaries by construction: 64 positions, 32 rows a block, 8 MiB a shard
    assert P.SHORT_STEPS > P.BLOCK_ROWS and P.SHORT_STEPS * P.POSITION_BYTES > 8 * 2**20


# -- A3: controlled prefix and natural prompt -------------------------------------------------------------------------------------


def test_a_controlled_prefix_is_no_natural_prompt(plan):
    natural = [c for c in plan.cases if c.natural_prompt_tokens]
    controlled = [c for c in plan.cases if c.controlled_prefix_tokens]
    assert not {c.case_id for c in natural} & {c.case_id for c in controlled}
    assert max(c.natural_prompt_tokens / c.sequences for c in natural) <= 4096
    assert max(c.controlled_prefix_tokens / c.sequences for c in controlled) == 36_736 == 36_864 - 128
    notes = P.resource_notes(plan)
    assert notes["natural_prompt_tokens_bound"] == 34_934 and notes["controlled_prefix_tokens"] == 1_618_108
    assert notes["natural_prompt_tokens_bound"] + notes["controlled_prefix_tokens"] == 1_653_042         # as before
    c = next(c for c in plan.cases if c.case_id == "natural-tv1-lng-4").model_dump()
    for change in ({"natural_prompt_tokens": 4097}, {"controlled_prefix_tokens": 5}, {"sampled_tokens": 32_769}):
        with pytest.raises(ValueError):
            P.PlannedCase(**{**c, **change})
    d = next(c for c in plan.cases if c.case_id == "batch-cal-36864-b1").model_dump()
    for change in ({"natural_prompt_tokens": 1}, {"controlled_prefix_tokens": 36_737}, {"content_sha256": None}):
        with pytest.raises(ValueError):
            P.PlannedCase(**{**d, **change})


def test_controlled_content_comes_from_its_own_partition(manifest, plan):
    kinds = {p: {c.content_sha256 for c in plan.cases if c.partition == p and c.evidence == "controlled_feed"}
             for p in ("calibration", "qualification")}
    assert all(len(v) == 1 for v in kinds.values()) and kinds["calibration"] != kinds["qualification"]
    k = next(i for i, c in enumerate(plan.cases) if c.case_id == "padding-qual-half")
    other = [c.model_copy(update={"content_sha256": min(kinds["calibration"])}) if i == k else c
             for i, c in enumerate(plan.cases)]
    renamed = P.TechnicalPlan(fixture_sha256=plan.fixture_sha256, limits_sha256=plan.limits_sha256, cases=other,
                              plan_sha256=P._digest(plan.fixture_sha256, plan.limits_sha256, other))
    with pytest.raises(SchemaError, match="padding-qual-half"):
        P.check_plan(renamed, manifest)


def test_the_metadata_allowance_is_no_bound(plan):
    storage = P.resource_notes(plan)["storage"]
    assert storage["metadata_planning_allowance_bytes"] == 10 * 2**30 and storage["verified_metadata_bound_bytes"] is None
    est = P.reconcile(plan)["storage_bytes"]
    assert est.fits is None and est.known_total == 60_182_716_160 and len(est.unknown) == 1


# -- A4 and G4: parameters -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("green, fail, up", [(NAN, 1, False), (0, NAN, False), (0, INF, False), (-INF, 1, False),
                                             (2, 1, False), (0.5, 0.9, True)])
def test_malformed_limits_are_refused(green, fail, up):
    with pytest.raises(ValueError):
        N.Limit(green=green, fail=fail, higher_is_better=up)


@pytest.mark.parametrize("change", [
    {"relative_l2": {"green": -0.1, "fail": 0.1}}, {"raw_tv": {"green": 0.5, "fail": 1.5}},
    {"cosine": {"green": 1.5, "fail": 0.9, "higher_is_better": True}}, {"cosine": {"green": 0.1, "fail": 0.9}},
    {"normalized_peak": {"green": 0.9, "fail": 0.1, "higher_is_better": True}},
    {"reference_rms_floor": -1e-9}, {"reference_rms_floor": NAN}, {"reference_rms_floor": INF}])
def test_limits_outside_their_domain_are_refused(change, manifest):
    with pytest.raises(ValueError):
        N.Limits.model_validate(change)
    if "reference_rms_floor" in change:                # a copy skips validation; building a plan does not
        with pytest.raises(ValueError):
            P.build_plan(manifest, N.LIMITS.model_copy(update=change))


def test_the_approved_limits_are_unchanged():
    d = N.LIMITS.model_dump()
    assert {k: (v["green"], v["fail"]) for k, v in d.items() if isinstance(v, dict)} == {
        "relative_l2": (0.005, 0.02), "cosine": (0.99998, 0.9998), "normalized_peak": (0.10, 0.50),
        "raw_tv": (0.005, 0.02), "transformed_tv": (0.01, 0.03)}
    assert N.LIMITS.reference_rms_floor == 1e-8 and N.Limit(green=0, fail=0).zone(0.0) == "green"


GOOD = dict(seconds_per_token_inference=0.01, seconds_per_token_with_capture=0.014, removable_fraction=0.5,
            near_term_tokens=1000, implementation_seconds=0.0, testing_seconds=0.0, qualification_seconds=0.0,
            maintenance_and_delay_seconds=0.0)


@pytest.mark.parametrize("name", list(GOOD))
def test_malformed_measurements_are_refused_even_when_others_are_missing(name):
    for bad in (NAN, INF, -1, True, "1"):
        with pytest.raises(SchemaError, match=name):
            P.async_transfer_decision(**{name: bad})
    assert P.async_transfer_decision(**{**GOOD, name: None})["decision"] == "undecided"
    assert P.async_transfer_decision(**{**GOOD, name: 0})["decision"] in ("investigate", "not_worthwhile")


@pytest.mark.usefixtures("needs_torch")
def test_fraction_count_and_occupancy_domains():
    for bad in ({"removable_fraction": 1.01}, {"near_term_tokens": 1.5}):
        with pytest.raises(SchemaError):
            P.async_transfer_decision(**{**GOOD, **bad})
    for peak, device in ((1, 0), (-1, 10)):
        with pytest.raises(SchemaError):
            P.occupancy_zone(peak, device)
    for t, top in ((0, 0.9), (NAN, 0.9), (1, 0), (1, 1.1)):
        with pytest.raises(SchemaError):
            R.nucleus_scores(torch.zeros(3), temperature=t, top_p=top)


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("width", [4, 64, 4096])
def test_the_reference_rms_floor_uses_the_actual_width(width):
    def zone(rms):
        x = torch.zeros(width, dtype=torch.float64)
        x[0] = rms * math.sqrt(width)                  # exact: the square root is a power of two
        c = N.compare_activation(x, x)
        assert c.reference_rms == rms and c.reference_norm == rms * math.sqrt(width) and c.relative_l2 == 0.0
        return c.zone

    assert [zone(math.nextafter(1e-8, 0)), zone(1e-8), zone(math.nextafter(1e-8, 1))] == \
        ["investigate", "investigate", "green"]
    if width == 4096:
        assert 1e-8 * math.sqrt(width) == pytest.approx(6.4e-7)


@pytest.mark.usefixtures("needs_torch")
def test_the_floor_excuses_nothing():
    x = torch.full((4,), 1e-9, dtype=torch.float64)
    assert N.compare_activation(x, 2 * x).zone == "fail" and N.compare_activation(x, 2 * x).relative_l2 == pytest.approx(1)
    zero = torch.zeros(4, dtype=torch.float64)
    assert N.compare_activation(zero, zero).zone == "undefined" == N.compare_activation(zero, x).zone
    assert N.compare_activation(x, zero).zone == "fail"
    assert N.compare_activation(x, x * NAN).zone == "fail"


# -- traceability amendment -----------------------------------------------------------------------------------------------------


def test_the_amendment_keeps_all_conditions_and_names_existing_tests():
    import re
    from collections import Counter

    from tests.unit.test_repo_hygiene import REPO_ROOT

    old = dict(re.findall(r"^\| ((?:D1\.|[RCNBSHV])\d+) \| ([a-z]+) \| ",
                          (REPO_ROOT / "docs/TV_I1_TECHNICAL_VALIDATION_REPORT.md").read_text(encoding="utf-8"), re.M))
    text = (REPO_ROOT / "docs/TV_I1_1_CORRECTIVE_REVIEW_REPORT.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| ((?:D1\.|[RCNBSHV])\d+) \| ([a-z]+) \| ([a-z]+) \| (.+) \|$", text, re.M)
    assert len(old) == 148 and len({r[0] for r in rows}) == len(rows) > 20
    assert all(old[ident] == before for ident, before, _, _ in rows)
    counts = Counter({**old, **{ident: now for ident, _, now, _ in rows}}.values())
    assert ", ".join(f"{counts[k]} {k}" for k in ("offline", "partial", "planned", "conditional", "gap")) in text
    named = set(re.findall(r"`(test_\w+)`", text))
    assert named and all(callable(globals().get(name)) for name in named), named - set(globals())
