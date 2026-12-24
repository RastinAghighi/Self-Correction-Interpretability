"""M8 independent scientific invariants (D-325, areas D4.4, D4.5 and D4.8).

Expected values are computed here with plain Python arithmetic from the inputs, never with a second call of the code
under test. Coordinates, causal windows, SAE selection and collection accounting are checked over real storage in
tests/end_to_end/test_m8_integrated.py. Nothing is fitted or steered."""

from __future__ import annotations

import math
import random
from datetime import timedelta
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.downstream import contrastive as K
from selfcorr.downstream import coordinates as C
from selfcorr.downstream import instrumentation as I
from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import streaming as S
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import dataset_view, view_observations
from selfcorr.errors import SafetyGateError

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m7_fixtures as m7

    PROV = m7.PROV

TRACES = {"A": [(0, 1), (3, 0)], "B": [(0, 0), (1, 0), (2, 1), (7, 1), (9, 0)], "C": [(4, 1)]}
VALUES = {("A", 0): (1.0, 5.0, 2.0), ("A", 3): (3.0, 5.0, 4.0), ("B", 0): (-2.0, 5.0, 0.5), ("B", 1): (0.0, 5.0, 8.0),
          ("B", 2): (4.0, 5.0, -1.0), ("B", 7): (6.0, 5.0, 3.0), ("B", 9): (2.0, 5.0, 1.0), ("C", 4): (10.0, 5.0, 6.0)}


def tid(n):
    return "rtrace_" + m7._hex(n)


NAME = {tid(n): n for n in TRACES} if find_spec("numpy") else {}


def world(traces=TRACES, *, role="training", kind="trace_balanced_training", tag="m8", dtype="float32"):
    obs = m7.synthetic_observation_set(traces, role=role, kind=kind, tag=tag)
    rep = m7.synthetic_representation(hidden=3, dtype=dtype)
    ret = m7.VirtualRetriever(rep, lambda t, p: torch.tensor([VALUES[(NAME[t], p)]], dtype=getattr(torch, dtype)))
    return obs, rep, ret


def view_of(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.SEQUENTIAL, **kw):
    return dataset_view(obs, rep, weighting=weighting, ordering=ordering, provenance=PROV, **kw)


def table(v, obs):
    return W.weights_for(view_observations(v, obs), v.weighting, membership_sha256=v.membership_sha256)


def stream(v, obs, ret, size=3):
    return S.stream_view(v, obs, ret, batch_size=size, weights=table(v, obs))


# ------------------------------------------------------------------------------------------------ D4.4 weights
@pytest.mark.usefixtures("needs_numpy")
def test_each_trace_contributes_one_whatever_its_length_and_filtering_recounts():
    obs, rep, _ = world()
    t = table(view_of(obs, rep), obs)
    for o in obs.observations:
        assert t.weights[o.observation_id] == pytest.approx(1 / len(TRACES[NAME[o.trace_id]]))
    # one eligible position fewer in B: its remaining ones weigh 1/4, the others are untouched, the sum stays 1
    fewer = {**TRACES, "B": TRACES["B"][:-1]}
    obs2, rep2, _ = world(fewer, tag="m8b")
    t2 = table(view_of(obs2, rep2), obs2)
    assert {t2.weights[o.observation_id] for o in obs2.observations if NAME[o.trace_id] == "B"} == {0.25}
    for x, tr in ((t, TRACES), (t2, fewer)):
        assert math.fsum(x.weights.values()) == pytest.approx(len(tr)) and x.denominator == len(tr)


def _auroc(rows):
    """Weighted probability that a positive outranks a negative (ties one half), by enumeration."""
    pos, neg = [r for r in rows if r[1]], [r for r in rows if not r[1]]
    num = math.fsum(wp * wn * ((sp > sn) + 0.5 * (sp == sn)) for sp, _, wp in pos for sn, _, wn in neg)
    return num / math.fsum(p[2] * n[2] for p in pos for n in neg)


@pytest.mark.usefixtures("needs_numpy")
def test_trace_and_position_balanced_metrics_differ_exactly_as_defined():
    obs, rep, _ = world(role="development_validation", kind="development_validation", tag="ev")
    score = {("A", 0): .9, ("A", 3): .2, ("B", 0): .5, ("B", 1): .8, ("B", 2): .4, ("B", 7): .5, ("B", 9): .1,
             ("C", 4): .3}
    sc = {o.observation_id: score[(NAME[o.trace_id], o.generated_position)] for o in obs.observations}
    rows = [(score[(n, p)], y, len(v), n) for n, v in TRACES.items() for p, y in v]
    want = {"position_balanced": _auroc([(s, y, 1.0) for s, y, _, _ in rows]),
            "trace_balanced_global": _auroc([(s, y, 1 / n) for s, y, n, _ in rows]),
            "mean_of_trace_metrics": (_auroc([(s, y, 1.0) for s, y, _, n in rows if n == "A"])
                                      + _auroc([(s, y, 1.0) for s, y, _, n in rows if n == "B"])) / 2}
    assert len({round(v, 9) for v in want.values()}) == 3
    for agg, value in want.items():
        v = view_of(obs, rep, W.POSITION_UNIFORM if agg == "position_balanced" else W.TRACE_BALANCED)
        spec = W.freeze_evaluation_spec(v, metric="auroc", aggregation=agg, spec_version="m8", frozen_at=m7.T0,
                                        provenance=PROV)
        r = W.evaluate(spec, v, view_observations(v, obs), sc, results_examined_at=m7.T0 + timedelta(hours=1))
        assert r.value == pytest.approx(value), agg
        assert r.undefined_traces == ([tid("C")] if agg == "mean_of_trace_metrics" else [])     # one class only


# ------------------------------------------------------------------------------------------------ D4.5 mathematics
def _moments():
    rows = [(VALUES[(n, p)], 1 / len(v)) for n, v in TRACES.items() for p, _ in v]
    mean = [math.fsum(w * x[d] for x, w in rows) / 3 for d in range(3)]
    var = [math.fsum(w * (x[d] - mean[d]) ** 2 for x, w in rows) / 3 for d in range(3)]
    return mean, var


SAFE = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9)


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("size", [1, 3, 8])
def test_normalization_statistics_are_trace_weighted_and_batching_free(dtype, size):
    obs, rep, ret = world(dtype=dtype)
    v = view_of(obs, rep)
    art = N.fit_normalization(stream(v, obs, ret, size), view=v, obs_set=obs, kind="standardize", provenance=PROV,
                              safeguard=SAFE)
    mean, var = _moments()
    assert art.mean == pytest.approx(mean) and art.variance == pytest.approx(var, abs=1e-12)
    assert art.constant_dimensions == [1]                               # zero variance: explicit, never divided by 0
    x = torch.tensor([[[2.0, 5.0, 1.0]]])
    z = N.apply_normalization(x, art, representation_id=rep.representation_id)[0, 0].tolist()
    assert z[0] == pytest.approx((2.0 - mean[0]) / math.sqrt(var[0])) and all(map(math.isfinite, z))
    assert z[2] == pytest.approx((1.0 - mean[2]) / math.sqrt(var[2])) and z[1] == 0.0


@pytest.mark.usefixtures("needs_torch")
def test_only_the_training_population_can_be_fitted():
    for role, kind in (("development_validation", "development_validation"),
                       ("natural_final_evaluation", "natural_final_evaluation"),
                       ("natural_calibration", "natural_calibration")):
        obs, rep, ret = world(role=role, kind=kind, tag=role[:4])
        v = view_of(obs, rep)
        with pytest.raises(SafetyGateError):
            N.fit_normalization(stream(v, obs, ret), view=v, obs_set=obs, kind="standardize", provenance=PROV,
                                safeguard=SAFE)
        with pytest.raises(SafetyGateError):
            K.build_contrastive_population(v, obs, provenance=PROV)


@pytest.mark.usefixtures("needs_torch")
def test_scores_displacements_and_controls_in_original_coordinates():
    obs, rep, ret = world()
    v = view_of(obs, rep)
    art = N.fit_normalization(stream(v, obs, ret), view=v, obs_set=obs, kind="standardize", provenance=PROV,
                              safeguard=SAFE)
    mean, var = _moments()
    w_z, b = [2.0, 0.0, -1.0], 0.7
    s = C.linear_score(w_z, b, representation=rep, provenance=PROV, normalization=art)
    o = C.score_to_original(s, art)
    # w_x = w_z / sigma and b_x = b - sum(w_z mu / sigma): the same decision for any input
    for d in (0, 2):
        assert o.coefficients[d] == pytest.approx(w_z[d] / math.sqrt(var[d]))
    assert o.intercept == pytest.approx(b - math.fsum(w_z[d] * mean[d] / math.sqrt(var[d]) for d in (0, 2)))
    rng = random.Random(8)
    xs = [[rng.uniform(-9, 9), 5.0, rng.uniform(-9, 9)] for _ in range(20)]
    for x, got in zip(xs, C.evaluate_score(o, torch.tensor(xs, dtype=torch.float64)[:, None, :])):
        assert got == pytest.approx(b + math.fsum(w_z[d] * (x[d] - mean[d]) / math.sqrt(var[d]) for d in (0, 2)))
    # a displacement scales the other way (delta_x = sigma delta_z); a direction is not a displacement
    dz = [1.0, 0.0, 1.0]
    dx = C.displacement_to_original(dz, art, representation=rep, provenance=PROV)
    assert [dx.vector[0], dx.vector[2]] == pytest.approx([math.sqrt(var[0]), math.sqrt(var[2])])
    n = math.sqrt(math.fsum(a * a for a in dx.vector))
    opp, rnd = C.opposite_control(dx, representation=rep), C.random_control(dx, seed=1, representation=rep)
    assert opp.vector == pytest.approx([-a for a in dx.vector])
    assert math.sqrt(math.fsum(a * a for a in rnd.vector)) == pytest.approx(n)
    x = [1.0, -2.0, 3.0]
    k = math.fsum(a * c for a, c in zip(x, dx.vector)) / n ** 2
    ab = C.directional_ablation(torch.tensor([x], dtype=torch.float64), dx)[0].tolist()
    assert ab == pytest.approx([a - k * c for a, c in zip(x, dx.vector)])


@pytest.mark.usefixtures("needs_torch")
def test_contrastive_direction_is_positive_minus_negative_with_equal_traces():
    obs, rep, ret = world()
    v = view_of(obs, rep)
    pop = K.build_contrastive_population(v, obs, provenance=PROV)
    d = K.contrastive_direction(pop, obs, S.stream_view(v, obs, ret, batch_size=3))

    def mean(label):
        per = [[VALUES[(n, p)] for p, y in t if y == label] for n, t in TRACES.items()]
        per = [x for x in per if x]                                     # traces that have this class
        return [math.fsum(math.fsum(r[i] for r in x) / len(x) for x in per) / len(per) for i in range(3)]

    p, q = mean(1), mean(0)
    assert d.positive_mean == pytest.approx(p) and d.negative_mean == pytest.approx(q)
    assert d.vector == pytest.approx([a - b for a, b in zip(p, q)])
    assert d.l2_norm == pytest.approx(math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(p, q))))


# ------------------------------------------------------------------------------------------------ D4.8 compute
def _m(key, v, unit, quantity="q", status="measured", basis="population_total", **kw):
    return I.Measured(measurement_key=key, quantity=quantity, status=status, value=v, unit=unit,
                      category="model_execution", scope="s", method=None if status == "unknown" else "counter",
                      aggregation_basis=basis, **kw)


def _budget(name, tokens, basis="population_total", forwards=10.0):
    return I.ComputeBudget(condition=name, strategy="baseline", realized_tokens=_m(name + "t", tokens, "tokens",
                                                                                  basis=basis),
                           prompt_tokens=_m(name + "p", 1.0, "tokens"), attempts=1,
                           model_forwards=_m(name + "f", forwards, "forwards"),
                           additional_operations=_m(name + "o", 0.0, "count"), latency=_m(name + "l", 1.0, "seconds"),
                           config_sha256="c" * 64, population_id="pop")


def test_equal_tokens_are_never_equal_compute_and_the_known_limit_is_visible():
    m = I.check_compute_matched(_budget("a", 100.0), _budget("b", 100.0, forwards=90.0), criterion="realized_tokens")
    assert m["matched_on_criterion"] and "model_forwards" in m["not_established"]
    assert "not equal total compute" in m["note"]
    # KNOWN LIMITATION (owner decision D-325, deferred): the aggregation basis is not compared. A per-trace mean and
    # a population total of the same size "match"; no readiness gate consumes this result (checked below).
    other = next(b for b in I.AGGREGATION_BASES if b != "population_total")
    k = I.check_compute_matched(_budget("a", 100.0), _budget("b", 100.0, basis=other),
                                criterion="realized_tokens")
    assert k["matched_on_criterion"]
    from selfcorr.contracts.operation_readiness import OPERATION_GATES
    assert not any("compute_matched" in r.requirement_id for g in OPERATION_GATES.values()
                   for r in (*g.requirements, *g.results))


def test_cost_arithmetic_and_incomparable_evidence():
    def cond(role, seconds, wl="w1", tokens=50.0):
        return I.ConditionMeasurement(condition=role, workload="fixed_workload", workload_id=wl, population_id="p",
                                      config_sha256="c" * 64,
                                      latency=_m(role + "l", seconds, "seconds", "wall_clock_latency"),
                                      generated_tokens=_m(role + "t", tokens, "tokens", "generated_tokens"))
    o = I.overhead(cond("baseline", 8.0), cond("detector_only", 10.0))
    assert o["absolute_latency_change"].value == 2.0 and o["relative_latency_overhead"].value == 0.25
    with pytest.raises(I.InstrumentationRefused):
        I.overhead(cond("baseline", 8.0), cond("detector_only", 10.0, wl="w2"))

    def out(name, correct, cost, currency="USD", pair="p" * 64):
        return I.EvaluationOutcome(condition=name, question_ids_sha256="q" * 64, evaluated=10, correct=correct,
                                   cost=_m(name, cost, currency, "monetary_cost", currency=currency,
                                           price_source="synthetic"), cost_basis="population_total",
                                   paired=pair is not None, pairing_sha256=pair)
    ce = I.incremental_cost_per_correct
    assert ce(out("b", 5, 10.0), out("t", 7, 13.0)).value == 1.5                       # (13 - 10) / (7 - 5)
    assert ce(out("b", 5, 10.0), out("t", 7, 13.0, "EUR")).status == "incompatible"
    assert ce(out("b", 5, 10.0), out("t", 7, 13.0, pair=None)).value is None
    spans = [I.TimedSpan(name="a", start_ns=0, end_ns=10), I.TimedSpan(name="b", start_ns=4, end_ns=12)]
    assert I.elapsed_union(spans) == 12
    with pytest.raises(I.InstrumentationRefused):
        I.naive_sum(spans)
