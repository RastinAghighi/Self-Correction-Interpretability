"""M7-D9..D12 (D-295..D-298) and the M7 readiness boundary: temporal windows and read-only coverage planning, SAE
membership consumption, intervention capture provenance and causal feasibility, computational instrumentation, and
refusal of every scientific operation. Real M5/M6 artifacts (random-weight tiny CPU model) where activations are
involved."""

from __future__ import annotations

import dataclasses
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.contracts.intervention import InterventionCaptureContext, InterventionOperation, intervention_context_id
from selfcorr.contracts.positions import PositionSet
from selfcorr.activations.store.retention_plan import ObligationLedger
from selfcorr.downstream import instrumentation as I
from selfcorr.downstream import intervention as V
from selfcorr.downstream import readiness as R
from selfcorr.downstream import sae as SA
from selfcorr.downstream import temporal as TP
from selfcorr.downstream.retrieval import ActivationRetriever, StrictRetrievalRefused, request_for
from selfcorr.errors import SafetyGateError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.research.reservoir import build_complete_trace_core, build_reservoir, frame_item

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m7_fixtures as m7

    PROV = m7.PROV


@pytest.fixture(scope="module")
def world(needs_models, tmp_path_factory):
    return m7.real_world(tmp_path_factory.mktemp("m7cons"), tiny_tokenizer(), intervals={1: 3})


@pytest.fixture(scope="module")
def train(world):
    return m7.observations_for(world, world.pop("trace_balanced_training", "training"))


# ===================================================================================== temporal (D9)
def test_prospective_windows_are_exact_and_never_padded(world, train):
    rep = m7.representation(world, [1, 3])
    ret = ActivationRetriever(m7.bindings(world), rep)
    o = next(x for x in train.observations if x.generated_position >= 3)
    a = world.anchors[o.trace_id]
    w = TP.window_positions(o, TP.WindowSpec(kind="token_window", length=3), a)
    assert w == [o.generated_position - 2, o.generated_position - 1, o.generated_position]
    got = TP.fetch_window(ret, o, TP.WindowSpec(kind="token_window", length=3), a).x
    for j, q in enumerate(w):
        single = ret.fetch([request_for(o, key=f"q{q}", generated_position=q)]).x[0]
        assert torch.equal(got[j], single)
    first = next(x for x in train.observations if x.generated_position == 0)
    with pytest.raises(TP.WindowUnavailable, match="prompt"):
        TP.window_positions(first, TP.WindowSpec(kind="token_window", length=2), world.anchors[first.trace_id])
    with pytest.raises(TP.WindowUnavailable, match="descriptive only"):
        TP.window_positions(o, TP.WindowSpec(kind="event_relative", length=2), a)
    with pytest.raises(TP.WindowUnavailable, match="not the observation's own"):
        other = next(t for t in world.anchors if t != o.trace_id)
        TP.window_positions(o, TP.WindowSpec(kind="token_window", length=1), world.anchors[other])
    assert TP.window_positions(o, TP.WindowSpec(kind="boundary_window", length=2), a)[-1] == o.generated_position
    d = TP.descriptive_event_window(2, [-3, 0, 1, 50], processed_generated_tokens=10)
    assert d["prospective"] is False and d["unavailable"] == [-1, 52]


def test_boundary_window_uses_the_traces_own_sparse_boundaries(world):
    t = world.subs[1].trace_id                                   # fixed-interval (3) anchor set
    a = world.anchors[t]
    pos = a.anchors.positions()
    assert len(pos) >= 2 and all(b - a_ == 3 for a_, b in zip(pos, pos[1:]))
    fake = SimpleNamespace(generated_position=pos[-1], anchor_set_id=a.anchor_set_id, trace_id=t,
                           processed_generated_tokens=world.by_trace[t].processed_generated_tokens)
    w = TP.window_positions(fake, TP.WindowSpec(kind="boundary_window", length=min(3, len(pos))), a)
    assert w == pos[-min(3, len(pos)):]
    with pytest.raises(TP.WindowUnavailable, match="boundaries precede"):
        TP.window_positions(fake, TP.WindowSpec(kind="boundary_window", length=len(pos) + 1), a)


def test_read_only_coverage_planning_uses_union_accounting(world, train, tmp_path):
    led = ObligationLedger(tmp_path / "led")
    before = led.state_digest()
    single = TP.requirement_from_observations("single", train, [1])
    multi = TP.requirement_from_observations("multi", train, [1, 3])
    win = TP.requirement_from_observations("win", train, [1], window=TP.WindowSpec(kind="token_window", length=4),
                                           anchor_sets=world.anchors)
    traj = TP.requirement_complete_trajectories("traj", [world.recs[o.trace_id] for o in train.observations[:1]], [1])
    sources = {r.capture_manifest_id: TP.coverage_source(r, world.vers[t]) for t, r in world.recs.items()}
    n = len(train.observations)
    scope = {cap: {1: PositionSet.span(0, 10 ** 6)} for cap in sources}               # layer 1 retained, layer 3 not
    rep = TP.plan_coverage([single, multi, win, traj], sources, provenance=PROV, proposed_scope=scope, ledger=led)
    r = {x.requirement_id: x for x in rep.requirements}
    assert r["single"].complete_items == n and r["single"].by_status["verified"] == n
    assert r["multi"].complete_items == 0 and r["multi"].outside_scope == n              # layer 3 outside scope
    assert r["win"].unconstructible_items > 0                                           # windows crossing the prompt
    assert rep.summed_requirement_coordinates > rep.union_coordinates                    # overlap never double-counted
    assert rep.overlap_coordinates == rep.summed_requirement_coordinates - rep.union_coordinates
    assert rep.union_outside_scope == n and rep.additional_logical_bytes == n * 64 * 4
    assert rep.ledger_state_before == rep.ledger_state_after == before and rep.read_only
    unverified = {c: TP.coverage_source(world.recs[t]) for t, c in
                  ((t, world.recs[t].capture_manifest_id) for t in world.recs)}
    rep2 = TP.plan_coverage([single], {next(iter(unverified)): next(iter(unverified.values()))}, provenance=PROV)
    assert rep2.union_by_status["stored_unverified"] + rep2.union_by_status["unknown"] == n
    assert rep2.additional_logical_bytes_status == "not_applicable"


# ===================================================================================== SAE (D10)
def _frame(world):
    by = {a.assignment_id: a for a in world.asg}
    train = [s for s in world.subs if s.revised_subject.research_role == "training"]
    layers = [x.layer for x in world.recs[train[0].trace_id].layers]
    return [frame_item(s, world.vers[s.trace_id], layers, assignment=by[s.revised_subject.collection_assignment_id])
            for s in train], layers


def test_reservoir_consumption_preserves_order_identity_and_raw_values(world):
    from selfcorr.testing import m6_fixtures as mf

    frame, layers = _frame(world)
    res = build_reservoir(frame, capacity=7, salt="m7", layers=layers, provenance=PROV,
                          lifecycle_exposure=world.exposure,
                          definition=mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, layers,
                                                         frame="available_positions"))
    refs = SA.reservoir_references(res)
    assert [r.key for r in refs] == [f"{e.trace_id}@{e.position}" for e in res.entries]
    rep = m7.representation(world, [0, 2])
    view = SA.sae_view(res, refs, rep, provenance=PROV)
    assert view.sampling_unit == "token_position" and view.normalization == "none"
    assert view.inclusion_probability == res.inclusion_probability
    ret = ActivationRetriever(m7.bindings(world), rep)
    st = SA.sae_stream(view, refs, ret, source=res, batch_size=3)        # M7.1 (C5): source re-validated
    batches = list(st.batches())
    assert all(b.labels is None and b.weights is None for b in batches)
    assert [k for b in batches for k in b.keys] == [r.key for r in refs]
    x = torch.cat([b.x for b in batches])
    direct = ActivationRetriever(m7.bindings(world), rep).fetch([SA.sae_request(r) for r in refs]).x
    assert torch.equal(x, direct) and x.dtype == torch.float32
    st.require_complete()
    with pytest.raises(SA.SaeConsumptionRefused):
        SA.sae_stream(view, refs[:-1], ret, source=res, batch_size=3)
    with pytest.raises(SA.SaeConsumptionRefused, match="mixture"):
        SA.combine_memberships(view, view)
    with pytest.raises(SA.SaeConsumptionRefused, match="not layers"):
        SA.sae_view(res, refs, m7.representation(world, [0, 2]).model_copy(update={"layers": (0, 5)}),
                    provenance=PROV)


def test_complete_trace_core_consumption(world):
    from selfcorr.testing import m6_fixtures as mf

    frame, layers = _frame(world)
    definition = mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, layers)
    real = build_complete_trace_core(frame, capacity=2, salt="m7", layers=layers, provenance=PROV,
                                     lifecycle_exposure=world.exposure, definition=definition)
    assert not real.members and real.exclusions.get("excluded_incomplete_trace")     # budget-truncated traces
    # The random-weight model never terminates naturally within the budget: to exercise CONSUMPTION of a core over
    # real stored artifacts the frame items are marked complete here (fixture-only; core eligibility is M6's).
    core = build_complete_trace_core([dataclasses.replace(f, complete_trace=True) for f in frame], capacity=2,
                                     salt="m7", layers=layers, provenance=PROV, lifecycle_exposure=world.exposure,
                                     definition=definition)
    assert len(core.members) == 2
    refs = SA.core_references(core, world.recs)
    for m in core.members:
        got = [r.generated_position for r in refs if r.trace_id == m.trace_id]
        assert got == list(range(m.processed_positions))                         # complete ordered trajectory
    rep = m7.representation(world, [3])
    view = SA.sae_view(core, refs, rep, provenance=PROV)
    assert view.sampling_unit == "trace" and view.members == 2
    x = torch.cat([b.x for b in SA.sae_stream(view, refs, ActivationRetriever(m7.bindings(world), rep),
                                              source=core, batch_size=4).batches()])     # M7.1 (C5)
    assert x.shape == (len(refs), 1, 64)
    wrong = {**world.recs}
    t = core.members[0].trace_id
    wrong[t] = world.recs[next(x for x in world.recs if x != t)]
    with pytest.raises(SA.SaeConsumptionRefused):
        SA.core_references(core, wrong)
    res_refs = [r for r in refs[:3]]
    assert SA.membership_overlap(refs, res_refs)["shared_coordinates"] == 3


# ===================================================================================== intervention (D11)
ATT = "att_" + "1" * 24
P = 10


def _op(i, layer, gen_pos, name):
    return InterventionOperation(application_index=i, operation_id=name, operation_kind="residual_addition",
                                 layer=layer, logical_positions=PositionSet.of([P + gen_pos]))


def _ctx(ops):
    return InterventionCaptureContext(context_id=intervention_context_id(ATT, ops), attempt_id=ATT,
                                      execution_kind="intervention", operations=ops, provenance=PROV)


def test_activation_states_and_execution_order(world):
    m = next(iter(world.mans.values()))
    assert V.activation_state(m).kind == "natural" and V.activation_state(m).natural
    ctx = _ctx([_op(0, 1, 3, "a"), _op(1, 2, 3, "b"), _op(2, 0, 4, "c")])
    assert V.check_execution_order(ctx) == ["a", "b", "c"]
    pre = SimpleNamespace(capture_point="pre_intervention", activation_origin="original_generation",
                          intervention_context_id=ctx.context_id, attempt_id=ATT, capture_application_index=1)
    s = V.activation_state(pre, ctx)
    assert not s.natural and s.prior_operation_ids == ["a"] and s.affected_by_prior_operations
    post = SimpleNamespace(**{**pre.__dict__, "capture_point": "post_intervention"})
    assert V.activation_state(post, ctx).prior_operation_ids == ["a", "b"]
    with pytest.raises(V.InterventionRefused, match="ITS intervention context"):
        V.activation_state(pre, None)
    bad = _ctx([_op(0, 2, 3, "a"), _op(1, 1, 3, "b")])               # lower layer applied later, same token
    with pytest.raises(V.InterventionRefused, match="executes before"):
        V.check_execution_order(bad)
    replay = SimpleNamespace(capture_point="replay", activation_origin="replay", intervention_context_id=None)
    assert V.activation_state(replay).natural is False


def test_causal_feasibility_and_comparison_semantics():
    op = _op(0, 2, 5, "a")
    f = lambda **k: V.causal_feasibility(V.TriggerSpec(trigger_id="t", **k), op, prompt_token_count=P).status
    assert f(source="online_detector", layer=1, generated_position=5, evaluated="pre_operation") == \
        "same_forward_earlier_layer"
    assert f(source="online_detector", layer=2, generated_position=5, evaluated="pre_operation") == \
        "same_location_pre_operation"
    assert f(source="online_detector", layer=3, generated_position=5, evaluated="pre_operation") == \
        "requires_recomputation"
    assert f(source="online_detector", layer=3, generated_position=4) == "later_token"
    assert f(source="online_detector", layer=None, generated_position=5) == "requires_recomputation"
    assert f(source="online_detector", layer=0, generated_position=6) == "causally_impossible"
    oracle = V.causal_feasibility(V.TriggerSpec(trigger_id="o", source="retrospective_annotation", layer=1,
                                                generated_position=4), op, prompt_token_count=P)
    assert oracle.status == "later_token" and not oracle.deployable_trigger
    with pytest.raises(V.InterventionRefused, match="prompt"):
        V.causal_feasibility(V.TriggerSpec(trigger_id="t", source="online_detector", generated_position=0), op,
                             prompt_token_count=P + 6)
    same = V.check_comparison("matched_prefix", natural_tokens=[1, 2, 3, 4], intervention_tokens=[1, 2, 3, 9],
                              position=2)
    diff = V.check_comparison("matched_prefix", natural_tokens=[1, 2, 3, 4], intervention_tokens=[1, 7, 3, 4],
                              position=2)
    assert same.established and same.matched_counterfactual
    assert not diff.established and diff.diverged_at == 1
    free = V.check_comparison("free_running", natural_tokens=[1, 2], intervention_tokens=[1, 3, 4], position=2)
    assert free.established and not free.matched_counterfactual
    assert not V.check_comparison("teacher_forced_replay", natural_tokens=[], intervention_tokens=[],
                                  position=0).established


# ===================================================================================== instrumentation (D12)
def _m(key, v, status="measured", unit="seconds", cat="model_execution", quantity="q", **kw):
    kw.setdefault("method", "perf_counter" if status == "measured" else None)
    if status == "estimated":
        kw.setdefault("assumptions", ["linear scaling"])
        kw["method"] = kw["method"] or "extrapolation"
    return I.Measured(measurement_key=key, quantity=quantity, status=status, value=v, unit=unit, category=cat,
                      scope="s", **kw)


def test_measurement_status_and_aggregation():
    with pytest.raises(ValueError, match="never zero"):
        _m("a", 0.0, "unknown")
    with pytest.raises(ValueError, match="method and assumptions"):
        I.Measured(measurement_key="e", quantity="q", status="estimated", value=1.0, unit="s",
                   category="model_execution", scope="s")
    with pytest.raises(ValueError, match="synchronization"):
        _m("g", 1.0, device_kind="gpu")
    agg = lambda vs: I.aggregate(vs, key="t", quantity="q", scope="s")
    assert agg([_m("a", 1.0), _m("b", 2.0)]).value == 3.0
    u = agg([_m("a", 1.0), _m("b", None, "unknown")])
    assert u.status == "unknown" and u.value is None
    assert agg([_m("a", 1.0), _m("b", 2.0, "estimated")]).status == "estimated"
    with pytest.raises(I.InstrumentationRefused, match="duplicate"):
        agg([_m("a", 1.0), _m("a", 1.0)])
    with pytest.raises(I.InstrumentationRefused, match="units"):
        agg([_m("a", 1.0), _m("b", 1.0, unit="tokens")])
    with pytest.raises(I.InstrumentationRefused, match="categories"):
        agg([_m("a", 1.0), _m("b", 1.0, cat="annotation")])
    with pytest.raises(I.InstrumentationRefused, match="not-applicable"):
        agg([_m("a", 1.0), _m("b", None, "not_applicable")])
    spans = [I.TimedSpan(name="outer", start_ns=0, end_ns=100), I.TimedSpan(name="inner", start_ns=10, end_ns=40),
             I.TimedSpan(name="later", start_ns=150, end_ns=160)]
    assert I.elapsed_union(spans) == 110
    with pytest.raises(I.InstrumentationRefused, match="overlapping"):
        I.naive_sum(spans)
    assert I.naive_sum([spans[0], spans[2]]) == 110
    with pytest.raises(I.InstrumentationRefused, match="not deployment overhead"):
        I.deployment_overhead([_m("cap", 1.0, cat="activation_capture")])
    assert I.deployment_overhead([_m("d", 1.0, cat="detector_evaluation")])


def _cond(cond, lat, tok, workload="fixed_workload", cfg="c" * 64, pop="pop"):
    # M7.1 (C10.1): a fixed workload declares its workload identity
    return I.ConditionMeasurement(condition=cond, workload=workload, population_id=pop, config_sha256=cfg,
                                  workload_id="wl-1" if workload == "fixed_workload" else None,
                                  # M7.2 (R3): each role names the D-157 quantity it measures
                                  # M7.3 (F1): and states what its value totals
                                  latency=lat if isinstance(lat, I.Measured) else _m(
                                      cond + "l", lat, quantity="wall_clock_latency",
                                      aggregation_basis="population_total"),
                                  generated_tokens=_m(cond + "t", tok, unit="tokens", method="counter",
                                                      quantity="generated_tokens",
                                                      aggregation_basis="population_total"))


def test_overhead_cost_effectiveness_compute_matching_and_pareto():
    o = I.overhead(_cond("baseline", 2.0, 100.0), _cond("detector_only", 2.5, 100.0))
    assert o["absolute_latency_change"].value == pytest.approx(0.5)
    assert o["relative_latency_overhead"].value == pytest.approx(0.25)
    assert "identical workload" in o["interpretation"]
    # M7.1 (C10.1): differing token counts are not a fixed workload; zero denominators shown on free-running data
    z = I.overhead(_cond("baseline", 0.0, 0.0, workload="free_running"),
                   _cond("detector_only", 1.0, 5.0, workload="free_running"))
    assert z["relative_latency_overhead"].status == "undefined" and z["relative_token_change"].status == "undefined"
    unk = I.overhead(_cond("baseline", _m("u", None, "unknown", method="perf_counter", quantity="wall_clock_latency"),
                           1.0),
                     _cond("detector_only", 1.0, 1.0))
    assert unk["absolute_latency_change"].status == "unknown"
    with pytest.raises(I.InstrumentationRefused, match="incompatible"):
        I.overhead(_cond("baseline", 1.0, 1.0), _cond("detector_only", 1.0, 1.0, workload="free_running"))
    with pytest.raises(I.InstrumentationRefused, match="configuration"):
        I.overhead(_cond("baseline", 1.0, 1.0), _cond("detector_only", 1.0, 1.0, cfg="d" * 64))
    fr = I.overhead(_cond("baseline", 1.0, 1.0, workload="free_running"),
                    _cond("detector_plus_intervention", 1.0, 2.0, workload="free_running"))
    assert "behavioural" in fr["interpretation"]

    def out(c, correct, cost, status="measured"):              # M7.1 (C10.4): paired outcomes carry pairing evidence
        return I.EvaluationOutcome(condition=c, question_ids_sha256="q" * 64, evaluated=10, correct=correct,
                                   cost=_m(c, cost, status, unit="gpu_hours", cat="model_execution"), paired=True,
                                   pairing_sha256="p" * 64, cost_basis="population_total")   # M7.2 (R3)
    assert I.incremental_cost_per_correct(out("b", 5, 10.0), out("t", 7, 14.0)).value == pytest.approx(2.0)
    assert I.incremental_cost_per_correct(out("b", 5, 10.0), out("t", 5, 14.0)).status == "no_improvement"
    assert I.incremental_cost_per_correct(out("b", 5, 10.0), out("t", 4, 14.0)).status == "regression"
    assert I.incremental_cost_per_correct(out("b", 5, 10.0), out("t", 7, 8.0)).status == \
        "cost_saving_improvement"
    assert I.incremental_cost_per_correct(out("b", 5, 10.0), out("t", 7, None, "unknown")).status == "unknown"

    def budget(c, tokens, forwards, attempts=1):
        cnt = lambda k, v, u: _m(c + k, v, unit=u, method="counter")
        return I.ComputeBudget(condition=c, strategy="baseline", realized_tokens=cnt("t", tokens, "tokens"),
                               prompt_tokens=cnt("p", 50.0, "tokens"), attempts=attempts,
                               model_forwards=cnt("f", forwards, "forwards"),
                               additional_operations=cnt("o", 0.0, "count"), latency=_m(c + "l", 1.0),
                               config_sha256="c" * 64, population_id="pop")
    m = I.check_compute_matched(budget("a", 100.0, 101.0), budget("b", 100.0, 151.0, attempts=2),
                                criterion="realized_tokens")
    assert m["matched_on_criterion"] and "model_forwards" in m["not_established"] and "attempts differ" in \
        m["not_established"]
    assert not I.check_compute_matched(budget("a", 100.0, 101.0), budget("b", 100.0, 151.0),
                                       criterion="model_forwards")["matched_on_criterion"]
    acc = I.Measured(measurement_key="acc", quantity="accuracy", status="measured", value=0.5, unit="ratio",
                     category="research_evaluation", scope="s", method="counter")
    p = I.ParetoObservation(condition="b", population_id="pop", config_sha256="c" * 64,
                            metrics={"accuracy": acc, "q": _m("lat", 1.0)})
    assert set(p.metrics) == {"accuracy", "q"} and not hasattr(I, "pareto_frontier")


def test_generation_and_retrieval_counters_from_real_records(world, train):
    trace = next(t for t in world.store.traces() if t.trace_id == train.observations[0].trace_id)
    ms = [m for m in world.store.measurements()]
    cs = {c.quantity: c for c in I.generation_counters(trace, ms)}
    assert cs["processed_generated_positions"].value == trace.processed_generated_tokens
    assert cs["emitted_generated_tokens"].value == trace.generation_length
    assert cs["end_to_end_duration"].status == "unknown"                     # never per-sequence from batch timings
    assert all(isinstance(c, I.Measured) for c in cs.values())
    adapted = [I.from_compute_measurement(m) for m in ms]
    assert adapted and all(a.status in ("measured", "estimated", "unknown") for a in adapted)
    rep = m7.representation(world, [1])
    ret = ActivationRetriever(m7.bindings(world), rep, max_cache_bytes=1 << 16, instrument=True)
    ret.fetch([request_for(o) for o in train.observations])
    rc = {c.quantity: c for c in I.retrieval_counters(ret.counters, key="r")}
    assert rc["requested_logical_bytes"].value == len(train.observations) * 64 * 4
    assert rc["decoded_bytes"].value >= rc["requested_logical_bytes"].value
    assert rc["read_amplification"].value >= 1.0 and rc["batch_construction_time"].status == "measured"


# ===================================================================================== readiness
@pytest.mark.usefixtures("needs_numpy")
def test_scientific_operations_and_non_synthetic_inputs_are_refused():
    for op in R.M7_REFUSED_SCIENTIFIC:
        with pytest.raises(R.M7Refused, match="scientific operation refused"):
            R.require_m7_operation(op, provenance=PROV)
        r = R.m7_readiness(op)
        assert r["ready"] is False and not any(r["levels"].values()) and r["blockers"]
    for op in R.M7_ENGINEERING:
        R.require_m7_operation(op, provenance=PROV)
        with pytest.raises(R.M7Refused):
            R.require_m7_operation(op, namespace="scientific", synthetic=False)
        for flag in ("pretrained", "gpu", "paid_service"):
            with pytest.raises(R.M7Refused):
                R.require_m7_operation(op, provenance=PROV, **{flag: True})
        assert R.m7_readiness(op)["levels"]["owner_authorized"] is False
    with pytest.raises(R.M7Refused):
        R.require_m7_operation("anything_else", provenance=PROV)
    with pytest.raises(R.M7Refused, match="export"):
        R.refuse_scientific_export(object())
    assert issubclass(R.M7Refused, SafetyGateError)


def test_entry_points_enforce_readiness_themselves(world, train):
    sci = PROV.model_copy(update={"namespace": "scientific", "synthetic": False})
    from selfcorr.downstream.observations import dataset_view
    from selfcorr.downstream.ordering import SEQUENTIAL
    from selfcorr.downstream.weighting import TRACE_BALANCED
    rep = m7.representation(world, [1])
    with pytest.raises(SafetyGateError):
        dataset_view(train, rep, weighting=TRACE_BALANCED, ordering=SEQUENTIAL, provenance=sci)
    with pytest.raises(SafetyGateError):
        TP.plan_coverage([], {}, provenance=sci)
    with pytest.raises(StrictRetrievalRefused):
        ActivationRetriever(m7.bindings(world), rep).fetch([request_for(train.observations[0],
                                                                        generated_position=10 ** 6)])
