"""M7.2 targeted regressions R3 (computational measurement compatibility) and R4 (pipeline-owned payload lifetimes).

Synthetic measurements and virtual retrievers producing real CPU PyTorch tensors. Every refusal is paired with the
legitimate path it must not break. Offline only: no pretrained model, no GPU, no scientific data, no benchmark.
R1 and R2 need real M5 storage records and are exercised in ``tests/end_to_end/test_m72_integrated.py``.
"""

from __future__ import annotations

import weakref
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.downstream import instrumentation as I
from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import streaming as S
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import dataset_view, view_observations
from selfcorr.downstream.retrieval import StrictRetrievalRefused
from selfcorr.errors import ConfigError

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m7_fixtures as m7

    PROV = m7.PROV

SAFE = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9)


# ===================================================================================== R3 measurements
def _m(key, v, unit="seconds", quantity="wall_clock_latency", cat="detector_evaluation", **kw):
    kw.setdefault("method", "perf_counter" if unit in I.TIME_UNITS else "counter")
    kw.setdefault("device_kind", "cpu")
    status = kw.pop("status", "measured" if v is not None else "unknown")
    return I.Measured(measurement_key=key, quantity=quantity, status=status, value=v, unit=unit, category=cat,
                      scope="s", **kw)


def _cond(c, lat=1.0, tok=10.0, *, wl="fixed_workload", lat_kw=None, tok_kw=None, cfg="a" * 64, **extra):
    return I.ConditionMeasurement(condition=c, workload=wl, workload_id="wl-1" if wl == "fixed_workload" else None,
                                  population_id="pop", config_sha256=cfg,          # M7.3 (F1): aggregation bases
                                  latency=_m(c + "l", lat, **{"aggregation_basis": "population_total",
                                                              **(lat_kw or {})}),
                                  generated_tokens=_m(c + "t", tok, "tokens", "generated_tokens",
                                                      **{"aggregation_basis": "population_total", **(tok_kw or {})}),
                                  **extra)


HW_A, HW_B = {"cpu": "cpu-A", "gpu_count": 0}, {"cpu": "cpu-B", "gpu_count": 0}


def test_r3_legitimate_fixed_and_free_running_comparisons():
    o = I.overhead(_cond("baseline", lat_kw={"hardware": HW_A}), _cond("detector_only", 1.5,
                                                                       lat_kw={"hardware": HW_A}))
    assert "identical workload" in o["interpretation"] and o["absolute_latency_change"].value == pytest.approx(0.5)
    assert o["execution_evidence"] == {"status": "consistent", "gaps": []}
    fr = I.overhead(_cond("baseline", 1.0, 10.0, wl="free_running"),
                    _cond("detector_plus_intervention", 1.4, 13.0, wl="free_running"))
    assert "behavioural" in fr["interpretation"] and fr["relative_token_change"].value == pytest.approx(0.3)
    # missing (not contradictory) evidence is reported, never invented
    gap = I.overhead(_cond("baseline", lat_kw={"hardware": HW_A}), _cond("detector_only", 1.5))
    assert gap["execution_evidence"]["status"] == "incomplete" and "hardware" in gap["execution_evidence"]["gaps"][0]
    seq = I.overhead(_cond("detector_only"), _cond("detector_plus_intervention", 1.2))
    assert seq["absolute_latency_change"].value == pytest.approx(0.2)


def test_r3_contradictory_execution_evidence_is_refused():
    with pytest.raises(I.InstrumentationRefused, match="latency measurements state different hardware"):
        I.overhead(_cond("baseline", lat_kw={"hardware": HW_A}), _cond("detector_only", 1.5,
                                                                       lat_kw={"hardware": HW_B}))
    with pytest.raises(I.InstrumentationRefused, match="contradicts the condition"):
        I.overhead(_cond("baseline"), _cond("detector_only", 1.5, lat_kw={"config_sha256": "b" * 64}))
    with pytest.raises(I.InstrumentationRefused, match="measurements state different hardware"):
        I.overhead(_cond("baseline"), _cond("detector_only", 1.5, lat_kw={"hardware": HW_A},
                                            tok_kw={"hardware": HW_B}))
    with pytest.raises(I.InstrumentationRefused, match="device_kind"):
        I.overhead(_cond("baseline"), _cond("detector_only", 1.5, lat_kw={"device_kind": "unknown"}))
    with pytest.raises(I.InstrumentationRefused, match="synchronization"):
        I.overhead(_cond("baseline", lat_kw={"synchronization": "none"}),
                   _cond("detector_only", 1.5, lat_kw={"synchronization": "barrier"}))
    with pytest.raises(I.InstrumentationRefused, match="timing boundaries"):
        I.overhead(_cond("baseline", lat_kw={"timing_boundary": "decode"}),
                   _cond("detector_only", 1.5, lat_kw={"timing_boundary": "end_to_end"}))
    for a, b in (("baseline", "baseline"), ("detector_only", "baseline")):
        with pytest.raises(I.InstrumentationRefused, match="not a permitted overhead comparison"):
            I.overhead(_cond(a), _cond(b, 1.5))


def test_r3_incompatible_quantities_and_units_are_refused():
    forwards = {"quantity": "model_forwards", "unit": "forwards"}
    with pytest.raises(I.InstrumentationRefused, match="not generated tokens"):
        I.overhead(_cond("baseline"), I.ConditionMeasurement(
            condition="detector_only", workload="fixed_workload", workload_id="wl-1", population_id="pop",
            config_sha256="a" * 64, latency=_m("dl", 1.5),
            generated_tokens=_m("dt", 10.0, forwards["unit"], forwards["quantity"])))
    with pytest.raises(I.InstrumentationRefused, match="not generated tokens"):       # equal value, other unit
        I.overhead(_cond("baseline"), I.ConditionMeasurement(
            condition="detector_only", workload="fixed_workload", workload_id="wl-1", population_id="pop",
            config_sha256="a" * 64, latency=_m("dl", 1.5), generated_tokens=_m("dt", 10.0, "count",
                                                                               "generated_tokens")))
    with pytest.raises(I.InstrumentationRefused, match="not a time quantity"):
        I.overhead(_cond("baseline"), _cond("detector_only", 1.5, lat_kw={"quantity": "peak_cpu_memory",
                                                                          "unit": "bytes"}))
    with pytest.raises(I.InstrumentationRefused, match="not a time quantity"):
        I.overhead(_cond("baseline"), _cond("detector_only", 1.5, lat_kw={"quantity": "storage_write_throughput",
                                                                          "unit": "bytes_per_second"}))
    with pytest.raises(I.InstrumentationRefused, match="latency quantities differ"):
        I.overhead(_cond("baseline"), _cond("detector_only", 1.5, lat_kw={"quantity": "decode_duration"}))
    cnt = lambda k, q, u: _m(k, 3.0, u, q, method="counter")  # noqa: E731
    with pytest.raises(I.InstrumentationRefused, match="extra_forwards"):
        I.overhead(_cond("baseline", extra_forwards=cnt("bf", "model_forwards", "forwards")),
                   _cond("detector_only", 1.5, extra_forwards=cnt("df", "intervention_frequency", "count")))
    with pytest.raises(I.InstrumentationRefused, match="not a count"):
        I.overhead(_cond("baseline", extra_forwards=_m("bf", 3.0)), _cond("detector_only", 1.5,
                                                                          extra_forwards=_m("df", 3.0)))
    ok = I.overhead(_cond("baseline", extra_forwards=cnt("bf", "model_forwards", "forwards")),
                    _cond("detector_only", 1.5, extra_forwards=cnt("df", "model_forwards", "forwards")))
    assert ok["absolute_latency_change"].status == "defined"


def test_r3_research_and_unresolved_expenditure_stay_excluded():
    for cat in ("activation_capture", "unresolved"):
        with pytest.raises(I.InstrumentationRefused, match="not inference-time"):
            I.overhead(_cond("baseline", wl="free_running", lat_kw={"cat": cat}),
                       _cond("detector_only", 2.0, wl="free_running", lat_kw={"cat": cat}))


def _out(c, correct, v, *, basis="population_total", quantity="gpu_execution_time", unit="gpu_seconds",
         pairing="p" * 64, **kw):
    cost = _m(c + "c", v, unit, quantity, cat="model_execution", **kw)
    return I.EvaluationOutcome(condition=c, question_ids_sha256="q" * 64, evaluated=10, correct=correct, cost=cost,
                               cost_basis=basis, paired=pairing is not None, pairing_sha256=pairing)


def test_r3_cost_aggregation_basis_and_quantity():
    r = I.incremental_cost_per_correct(_out("b", 4, 4.0, basis="per_question"), _out("t", 6, 6.0))
    assert r.status == "incompatible" and "aggregation bases" in r.reason and r.value is None
    r = I.incremental_cost_per_correct(_out("b", 4, 40.0), _out("t", 6, 0.6, basis="per_token"))
    assert r.status == "incompatible" and r.delta_cost is None
    for basis in ("per_question", "per_batch", "rate", None):
        r = I.incremental_cost_per_correct(_out("b", 4, 4.0, basis=basis), _out("t", 6, 6.0, basis=basis))
        assert r.status == "incompatible" and "paired evaluation population" in r.reason
    r = I.incremental_cost_per_correct(_out("b", 4, 40.0, quantity="wall_clock_latency", unit="seconds"),
                                       _out("t", 6, 60.0, quantity="decode_duration", unit="seconds"))
    assert r.status == "incompatible" and "sharing a unit" in r.reason
    r = I.incremental_cost_per_correct(_out("b", 4, 4.0, quantity="peak_cpu_memory", unit="bytes"),
                                       _out("t", 6, 6.0, quantity="peak_cpu_memory", unit="bytes"))
    assert r.status == "incompatible" and "peak" in r.reason
    with pytest.raises(I.InstrumentationRefused, match="peak"):
        I.aggregate([_m("a", 1.0, "bytes", "peak_cpu_memory"), _m("b", 2.0, "bytes", "peak_cpu_memory")],
                    key="k", quantity="peak_cpu_memory", scope="s")


def test_r3_valid_cost_effectiveness_outcomes_preserved():
    ok = I.incremental_cost_per_correct(_out("b", 4, 40.0), _out("t", 6, 60.0))
    assert ok.status == "defined" and ok.value == pytest.approx(10.0) and ok.unit == "gpu_seconds per additional correct"
    assert I.incremental_cost_per_correct(_out("b", 4, 40.0), _out("t", 6, 30.0)).status == "cost_saving_improvement"
    assert I.incremental_cost_per_correct(_out("b", 4, 40.0), _out("t", 4, 50.0)).status == "no_improvement"
    assert I.incremental_cost_per_correct(_out("b", 4, 40.0), _out("t", 3, 50.0)).status == "regression"
    assert I.incremental_cost_per_correct(_out("b", 4, 40.0), _out("t", 6, None)).status == "unknown"
    assert I.incremental_cost_per_correct(_out("b", 4, 40.0), _out("t", 6, 60.0, pairing="r" * 64)).status == \
        "unpaired"
    money = lambda c, k, v, cur: _out(c, k, v, quantity="monetary_cost", unit=cur, currency=cur,  # noqa: E731
                                      price_source="fixture price list", status="estimated", method="estimated",
                                      assumptions=["fixture"])
    usd = I.incremental_cost_per_correct(money("b", 4, 10.0, "USD"), money("t", 6, 14.0, "USD"))
    assert usd.status == "defined" and usd.value == pytest.approx(2.0) and usd.unit == "USD per additional correct"
    assert I.incremental_cost_per_correct(money("b", 4, 10.0, "USD"), money("t", 6, 14.0, "CAD")).status == \
        "incompatible"


# ===================================================================================== R4 lifetimes
class Probe:
    """Wraps a retriever. At the START of each fetch - before the next payload is allocated - it records which of the
    previously watched tensors are still alive. Weak references only: the probe owns nothing."""

    def __init__(self, inner):
        self.inner, self.rep, self.counters = inner, inner.rep, inner.counters
        self.max_cache_bytes = getattr(inner, "max_cache_bytes", 0)
        self.mode = getattr(inner, "mode", "strict")
        self.watch, self.alive = [], []

    def fetch(self, requests):
        self.alive.append([n for n, r in self.watch if r() is not None])
        self.watch = [(n, r) for n, r in self.watch if n.startswith("caller")]       # caller-owned keep watching
        res = self.inner.fetch(requests)
        if res.x is not None:
            self.watch.append(("fetched", weakref.ref(res.x)))
        return res


TRACES = {f"T{i}": [(p, p % 2) for p in range(4)] for i in range(3)}       # 12 references: batches of 5, 5, 2
VALUE = lambda t, p: torch.full((1, 4), float(p) + float(sum(map(ord, t)) % 7), dtype=torch.float32)  # noqa: E731


def _tid(name):                                       # the fixture's trace id of a named synthetic trace
    obs = m7.synthetic_observation_set({name: [(0, 0)]}, tag="id")
    return obs.observations[0].trace_id


def _world(comp="native", tag="r4", unavailable=()):
    obs = m7.synthetic_observation_set(TRACES, tag=f"{tag}{comp}")
    rep = m7.synthetic_representation(hidden=4)
    rep = type(rep).model_validate({**rep.model_dump(), "computation_dtype": comp})
    return obs, rep, m7.VirtualRetriever(rep, VALUE, unavailable=unavailable)


def _view(obs, rep, normalization=None):
    return dataset_view(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.SEQUENTIAL, provenance=PROV,
                        normalization=normalization)


def _fitted(obs, rep, inner, kind="standardize"):
    v = _view(obs, rep)
    w = W.weights_for(view_observations(v, obs), v.weighting, membership_sha256=v.membership_sha256)
    art = N.fit_normalization(S.stream_view(v, obs, inner, batch_size=5, weights=w), view=v, obs_set=obs,
                              kind=kind, provenance=PROV, safeguard=SAFE)
    return _view(obs, rep, art), art


def _iterate(comp="native", normalized=False, *, retain=False, stop_after=None, unavailable=()):
    obs, rep, inner = _world(comp, unavailable=unavailable)
    v, art = _fitted(obs, rep, inner) if normalized else (_view(obs, rep), None)
    probe = Probe(inner)
    st = S.stream_view(v, obs, probe, batch_size=5, normalization=art)
    kept, sizes = [], []
    gen = st.batches()
    i = -1
    for b in gen:               # no enumerate(): its cached result tuple would keep the caller's previous batch alive
        i += 1
        sizes.append((len(b.keys), b.x.numel(), b.x.element_size(), b.x.dtype))
        probe.watch.append(("caller" if retain else "delivered", weakref.ref(b.x)))
        if retain:
            kept.append((b, b.x.clone()))
        del b                                                           # the caller releases its own reference
        if stop_after is not None and i + 1 == stop_after:
            break
    gen.close()
    return st, probe, kept, sizes, art


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("comp,normalized", [("native", False), ("float64", False), ("native", True)])
def test_r4_no_pipeline_reference_survives_into_the_next_fetch(comp, normalized):
    st, probe, _, sizes, _ = _iterate(comp, normalized)
    assert [n for n, *_ in sizes] == [5, 5, 2]                                     # full, full, final partial
    assert probe.alive == [[], [], []]                     # previous fetched AND delivered tensors released
    width = 8 if (normalized or comp == "float64") else 4
    for rows, numel, size, dtype in sizes:                                         # independent element measure
        assert numel == rows * 1 * 4 and size == width
    assert st.peak_delivered_batch_bytes == 5 * 4 * width == st.payload["delivered_batch_bytes"]
    assert st.require_complete().delivered == 12


@pytest.mark.usefixtures("needs_torch")
def test_r4_caller_retained_batches_stay_valid_and_unchanged():
    st, probe, kept, _, art = _iterate("native", True, retain=True)
    assert all(names == [f"caller"] * len(names) for names in probe.alive)       # alive only because the caller holds
    assert [len(x) for x in probe.alive] == [0, 1, 2]
    ptrs = {b.x.data_ptr() for b, _ in kept}
    assert len(ptrs) == 3                                                          # no reuse of a delivered buffer
    mean = torch.tensor(art.mean, dtype=torch.float64).reshape(1, 1, -1)
    std = torch.tensor(art.effective_scale, dtype=torch.float64).reshape(1, 1, -1)
    obs = _world("native")[0]
    pos = {o.observation_id: o.generated_position for o in obs.observations}
    for b, snap in kept:
        assert torch.equal(b.x, snap)                                              # never overwritten later
        raw = torch.stack([VALUE(t, pos[k]) for t, k in zip(b.trace_ids, b.keys)]).double()
        assert torch.allclose(b.x, (raw - mean) / std)


@pytest.mark.usefixtures("needs_torch")
def test_r4_early_termination_and_failure_release_references():
    st, probe, _, _, _ = _iterate("float64", stop_after=1)
    assert probe.alive == [[]] and st.completion().status == "partial" and st.completion().delivered == 5
    obs, rep, inner = _world("native", tag="fail", unavailable=[(_tid("T1"), 3)])
    probe = Probe(inner)
    st = S.stream_view(_view(obs, rep), obs, probe, batch_size=5)
    seen = []
    with pytest.raises(StrictRetrievalRefused):
        for b in st.batches():
            seen.append(weakref.ref(b.x))
            del b
    assert st.completion().status == "failed" and st.completion().delivered == 5
    assert all(r() is None for r in seen)                                          # nothing held after failure


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("comp,kind,cache", [("native", None, 0), ("float64", None, 0), ("native", "standardize", 0),
                                             ("float64", "standardize", 0), ("native", "identity", 0),
                                             ("native", None, 4096)])
def test_r4_pipeline_bound_is_the_max_over_sequential_phases(comp, kind, cache):
    rep = m7.synthetic_representation(hidden=4, layers=(0, 1))
    rep = type(rep).model_validate({**rep.model_dump(), "computation_dtype": comp})
    p = S.payload_accounting(rep, 5, transform_dtype="float64" if kind else None, transform_kind=kind,
                             max_cache_bytes=cache)
    e = 5 * 2 * 4
    native, cw = e * 4, e * (8 if comp == "float64" else 4)
    if kind is None:
        transform = 0
    else:
        copy = 0 if cw == e * 8 else e * 8
        transform = cw + copy + (0 if kind == "identity" else 2 * e * 8)
    conversion = native + cw if comp == "float64" else 0
    assert p["phase_bytes"] == {"fetch": native, "conversion": conversion, "transform": transform}
    assert p["pipeline_peak_bound_bytes"] == max(native, conversion, transform) + cache
    assert p["previous_batch_pipeline_owned_bytes"] == 0
    assert p["delivered_batch_bytes"] == e * (8 if kind else (8 if comp == "float64" else 4))


@pytest.mark.usefixtures("needs_torch")
def test_r4_delivered_bound_exact_limit_preserved():
    obs, rep, inner = _world("float64", tag="lim")
    exact = 5 * 4 * 8
    assert sum(1 for _ in S.stream_view(_view(obs, rep), obs, inner, batch_size=5,
                                        max_batch_payload_bytes=exact).batches()) == 3
    with pytest.raises(ConfigError, match="before any read"):
        S.stream_view(_view(obs, rep), obs, inner, batch_size=5, max_batch_payload_bytes=exact - 1)
