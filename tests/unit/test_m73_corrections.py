"""M7.3 targeted regressions F1 (aggregation-basis compatibility of overhead) and F2 (payload lifetimes inside one
fetch).

F1: D-157 ``ComputeMeasurement`` records through the public adapter, and synthetic measurements. F2: real CPU PyTorch
tensors behind an in-memory source; live payload is measured from OUTSIDE the retriever by
``m7_fixtures.PayloadProbe`` (weak storage references, aliases counted once, clones separately) and compared with
hand-computed byte counts. Real M5 storage is exercised in ``tests/end_to_end/test_m73_integrated.py``. Offline only.
"""

from __future__ import annotations

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.activations.store.backend import CorruptActivationData
from selfcorr.contracts.compute import ComputeMeasurement, HardwareConfig
from selfcorr.contracts.positions import PositionSet
from selfcorr.downstream import instrumentation as I
from selfcorr.downstream import streaming as S
from selfcorr.downstream.representation import RepresentationSpec
from selfcorr.downstream.retrieval import ActivationRetriever, RetrievalRequest, StrictRetrievalRefused
from selfcorr.storage.ids import artifact_id

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m7_fixtures as m7

TOTAL, PER_Q = "population_total", "per_question"


# ============================================================================================ F1 aggregation bases
def _cm(sid, value, scope, metric="classifier_monitoring_overhead", **kw):
    d = dict(cost_scope="inference_time", subject_kind="run", subject_id=sid, metric=metric, quantity="measured",
             value=value, unit="seconds", timing_method="perf_counter", measurement_scope=scope,
             hardware=HardwareConfig(cpu="cpu-A", gpu_count=0), execution_config_sha256="a" * 64, provenance=m7.PROV)
    d.update(kw)
    return ComputeMeasurement(measurement_id=artifact_id("compute_measurement", {
        "subject": ["run", sid], "metric": metric, "scope": d["cost_scope"], "measurement_scope": scope}), **d)


def _tok(key, value=400.0, basis=TOTAL, **kw):
    return I.counter(key, "generated_tokens", value, "tokens", "model_execution", "generated tokens",
                     aggregation_basis=basis, **kw)


def _lat(key, value, basis, scope="full generation", **kw):
    return I.Measured(**{**dict(measurement_key=key, quantity="wall_clock_latency", status="measured", value=value,
                                unit="seconds", category="model_execution", scope=scope, method="perf_counter",
                                instrumentation="timer", device_kind="cpu", aggregation_basis=basis), **kw})


def _cond(name, latency, tokens=None, workload="fixed_workload", **kw):
    return I.ConditionMeasurement(condition=name, workload=workload, population_id="pop", config_sha256="a" * 64,
                                  workload_id="wl" if workload == "fixed_workload" else None, latency=latency,
                                  generated_tokens=tokens or _tok(name + "t"), **kw)


def _pair(b0, b1, *, t0=TOTAL, t1=TOTAL, workload="fixed_workload", v=(4.0, 6.0), tok=(400.0, 400.0), kw0=None,
          kw1=None):
    return (_cond("baseline", _lat("b", v[0], b0, **(kw0 or {})), _tok("bt", tok[0], t0), workload),
            _cond("detector_only", _lat("d", v[1], b1, **(kw1 or {})), _tok("dt", tok[1], t1), workload))


@pytest.mark.usefixtures("needs_numpy")
def test_f1_reviewer_example_through_d157_records_and_the_public_adapter():
    """4 s mean per question versus 6 s total over 10 questions: (6 - 40) / 40 = -0.85, never +0.5."""
    per_q, total = _cm("b", 4.0, "mean per question"), _cm("d", 6.0, "total over 10 questions")
    before = per_q.model_dump(mode="json"), total.model_dump(mode="json")
    # free text alone establishes nothing: the bases are missing, and the text is not parsed
    a, b = I.from_compute_measurement(per_q), I.from_compute_measurement(total)
    assert a.aggregation_basis is None and b.aggregation_basis is None
    with pytest.raises(I.InstrumentationRefused, match="aggregation basis not stated"):
        I.overhead(_cond("baseline", a), _cond("detector_only", b))
    # stated bases: explicitly incompatible, in both directions, no conversion
    a = I.from_compute_measurement(per_q, aggregation_basis=PER_Q)
    b = I.from_compute_measurement(total, aggregation_basis=TOTAL)
    with pytest.raises(I.InstrumentationRefused, match="different aggregation bases .per_question / population_total"):
        I.overhead(_cond("baseline", a), _cond("detector_only", b))
    with pytest.raises(I.InstrumentationRefused, match="different aggregation bases .population_total / per_question"):
        I.overhead(_cond("baseline", b), _cond("detector_only", a))
    assert (a.scope, b.scope) == ("mean per question", "total over 10 questions")      # evidence stays available
    assert a.provenance == "run:b" and a.environment["d157_cost_scope"] == "inference_time"
    assert before == (per_q.model_dump(mode="json"), total.model_dump(mode="json"))     # records unchanged
    # the comparable measurement (40 s total) gives the true direction
    forty = I.from_compute_measurement(_cm("b40", 40.0, "total over 10 questions"), aggregation_basis=TOTAL)
    o = I.overhead(_cond("baseline", forty), _cond("detector_only", b))
    assert o["relative_latency_overhead"].value == pytest.approx(-0.85)
    with pytest.raises(ValidationError):
        I.from_compute_measurement(per_q, aggregation_basis="mean per question")        # a closed vocabulary


@pytest.mark.parametrize("b0,b1", [(PER_Q, TOTAL), (TOTAL, PER_Q), ("per_batch", PER_Q), ("per_token", TOTAL),
                                   ("per_attempt", PER_Q)])
@pytest.mark.parametrize("workload", ["fixed_workload", "free_running"])
def test_f1_different_latency_bases_are_refused(b0, b1, workload):
    for v in ((4.0, 6.0), (4.0, 4.0)):                                 # equal numbers do not help
        with pytest.raises(I.InstrumentationRefused, match="latency: different aggregation bases"):
            I.overhead(*_pair(b0, b1, workload=workload, v=v))


def test_f1_generated_token_bases():
    for workload in ("fixed_workload", "free_running"):                # equal values, incompatible bases
        with pytest.raises(I.InstrumentationRefused, match="generated_tokens: different aggregation bases"):
            I.overhead(*_pair(TOTAL, TOTAL, t0=TOTAL, t1=PER_Q, workload=workload))
        with pytest.raises(I.InstrumentationRefused, match="generated_tokens: aggregation basis not stated"):
            I.overhead(*_pair(TOTAL, TOTAL, t1=None, workload=workload))
    with pytest.raises(I.InstrumentationRefused, match="per_token does not apply"):
        I.overhead(*_pair(TOTAL, TOTAL, t0="per_token", t1="per_token"))


def test_f1_missing_or_inapplicable_latency_basis_is_never_read_as_a_total():
    for b0, b1 in ((None, None), (None, TOTAL), (TOTAL, None)):        # identical scope text, units, ids, hashes
        with pytest.raises(I.InstrumentationRefused, match="latency: aggregation basis not stated"):
            I.overhead(*_pair(b0, b1))
    with pytest.raises(I.InstrumentationRefused, match="rate does not apply"):
        I.overhead(*_pair("rate", "rate"))


@pytest.mark.usefixtures("needs_numpy")
def test_f1_incompatible_timing_scope_under_identical_outer_identities():
    dec, full = {"scope": "decode steps only"}, {"scope": "prefill and decode"}
    with pytest.raises(I.InstrumentationRefused, match="measurement scopes differ"):
        I.overhead(*_pair(TOTAL, TOTAL, kw0=dec, kw1=full))
    with pytest.raises(I.InstrumentationRefused, match="measurement scopes differ"):       # through D-157 records
        I.overhead(*[_cond(n, I.from_compute_measurement(_cm(n, 4.0, s), aggregation_basis=TOTAL))
                     for n, s in (("baseline", "decode steps only"), ("detector_only", "prefill and decode"))])
    # different wording with one stated timing boundary on both sides is comparable
    tb = {"timing_boundary": "end_to_end"}
    o = I.overhead(*_pair(TOTAL, TOTAL, kw0={"scope": "baseline run", **tb}, kw1={"scope": "detector run", **tb}))
    assert o["absolute_latency_change"].value == pytest.approx(2.0)


@pytest.mark.parametrize("basis", [TOTAL, PER_Q, "per_attempt", "per_batch", "per_token"])
def test_f1_equal_applicable_bases_stay_comparable(basis):
    fixed = I.overhead(*_pair(basis, basis))
    assert fixed["absolute_latency_change"].value == pytest.approx(2.0)
    assert fixed["relative_latency_overhead"].value == pytest.approx(0.5)
    assert "identical workload" in fixed["interpretation"] and fixed["execution_evidence"]["status"] == "consistent"
    free = I.overhead(*_pair(basis, basis, t0=PER_Q, t1=PER_Q, workload="free_running", tok=(40.0, 52.0)))
    assert free["relative_token_change"].value == pytest.approx(0.3) and "behavioural" in free["interpretation"]


def test_f1_unknown_values_stay_unknown_and_optional_counters():
    unk = _lat("b", None, None, status="unknown", scope="total (1 unknown component(s))")
    o = I.overhead(_cond("baseline", unk), _cond("detector_only", _lat("d", 6.0, TOTAL)))
    assert o["absolute_latency_change"].status == o["relative_latency_overhead"].status == "unknown"
    fw = lambda k, b: I.counter(k, "model_forwards", 5.0, "forwards", "model_execution", "s",  # noqa: E731
                                aggregation_basis=b)
    run = lambda a, b: I.overhead(_cond("baseline", _lat("b", 4.0, TOTAL), extra_forwards=fw("bf", a)),  # noqa: E731
                                  _cond("detector_only", _lat("d", 6.0, TOTAL), extra_forwards=fw("df", b)))
    with pytest.raises(I.InstrumentationRefused, match="extra_forwards: different aggregation bases"):
        run(TOTAL, PER_Q)
    assert run(TOTAL, TOTAL)["execution_evidence"]["status"] == "consistent"
    assert "extra_forwards" in run(TOTAL, None)["execution_evidence"]["gaps"][0]           # reported, not invented


def test_f1_earlier_protections_hold_with_matching_bases():
    for cat in ("activation_capture", "unresolved"):
        with pytest.raises(I.InstrumentationRefused, match="not inference-time"):
            I.overhead(*_pair(TOTAL, TOTAL, kw0={"category": cat}, kw1={"category": cat}))
    with pytest.raises(I.InstrumentationRefused, match="different hardware"):
        I.overhead(*_pair(TOTAL, TOTAL, kw0={"hardware": {"cpu": "A"}}, kw1={"hardware": {"cpu": "B"}}))
    with pytest.raises(I.InstrumentationRefused, match="contradicts the condition"):
        I.overhead(*_pair(TOTAL, TOTAL, kw1={"config_sha256": "b" * 64}))
    with pytest.raises(I.InstrumentationRefused, match="not a time quantity"):
        I.overhead(*_pair(TOTAL, TOTAL, kw1={"quantity": "peak_cpu_memory", "unit": "bytes"}))
    with pytest.raises(I.InstrumentationRefused, match="identical generated-token"):
        I.overhead(*_pair(TOTAL, TOTAL, tok=(400.0, 401.0)))


def test_f1_cost_effectiveness_keeps_its_population_total_rule():
    def out(c, correct, value, stated, basis=TOTAL):
        return I.EvaluationOutcome(condition=c, question_ids_sha256="q" * 64, evaluated=10, correct=correct,
                                   cost=_lat(c, value, stated), cost_basis=basis, paired=True,
                                   pairing_sha256="p" * 64)
    for stated in (None, TOTAL):                                     # the basis on the measurement stays optional here
        r = I.incremental_cost_per_correct(out("b", 4, 40.0, stated), out("t", 6, 60.0, stated))
        assert r.status == "defined" and r.value == pytest.approx(10.0)
    r = I.incremental_cost_per_correct(out("b", 4, 4.0, PER_Q), out("t", 6, 60.0, TOTAL))      # contradiction
    assert r.status == "incompatible" and r.value is None and "states aggregation basis per_question" in r.reason
    r = I.incremental_cost_per_correct(out("b", 4, 4.0, PER_Q, PER_Q), out("t", 6, 6.0, PER_Q, PER_Q))
    assert r.status == "incompatible" and "paired evaluation population" in r.reason


# ============================================================================================ F2 within one fetch
def block_source(values, *, rows_per_block=1, prompt=2, layer=0, dtype="float32", computation="native"):
    """One bound in-memory source whose physical blocks are real CPU tensors (``values``: [positions, hidden]).
    ``read_block`` allocates a fresh tensor per read, like the M5 reader. Returns (bindings, representation, requests)."""
    n, hidden = values.shape
    blocks = [SimpleNamespace(block_id=f"b{a}", layer=layer, locator={"length": 1},
                              positions=PositionSet.of(range(prompt + a, prompt + min(a + rows_per_block, n))))
              for a in range(0, n, rows_per_block)]
    stored = PositionSet.of(range(prompt, prompt + n))
    rec = SimpleNamespace(capture_manifest_id="cap", storage_record_id="srec", trace_id="t", attempt_id="att",
                          prompt_token_count=prompt, processed_generated_tokens=n, hidden_size=hidden,
                          encoding=SimpleNamespace(logical_dtype=dtype),
                          representation=SimpleNamespace(kind="original_write", source_record_id=None),
                          layers=[SimpleNamespace(layer=layer, stored=stored, captured=stored)])

    def read_block(_cap, block_id):
        a = int(block_id[1:])
        return values[a:a + rows_per_block].clone()

    b = SimpleNamespace(trace_id="t", record=rec, manifest=SimpleNamespace(model_id="synthetic", model_revision=None,
                                                                          num_layers=4),
                        verification=SimpleNamespace(verification_id="ver", stored_positions=lambda _L: stored),
                        reader=SimpleNamespace(index=lambda _c: SimpleNamespace(blocks=blocks), read_block=read_block))
    rep = RepresentationSpec(model_id="synthetic", num_layers=4, hidden_size=hidden, layers=(layer,),
                             source_dtype=dtype, computation_dtype=computation)
    reqs = [RetrievalRequest(key=f"k{p}", trace_id="t", generated_position=p, capture_manifest_id="cap",
                             storage_record_id="srec", verification_id="ver") for p in range(n)]
    return {"t": b}, rep, reqs


# 12 bytes per float32 row
VALUES = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 7 if find_spec("torch") else None


def _fetch(values=VALUES, *, mode="strict", cache=0, **kw):
    bind, rep, reqs = block_source(values, **kw)
    ret = ActivationRetriever(bind, rep, mode=mode, max_cache_bytes=cache)
    with m7.PayloadProbe(ret) as p:
        res = ret.fetch(reqs)
    return res, ret, p, rep


@pytest.mark.usefixtures("needs_torch")
def test_f2_probe_is_alias_aware_and_sees_storage_held_by_a_view():
    ret = SimpleNamespace(bindings={}, _cache={})
    with m7.PayloadProbe(ret) as p:
        base = torch.zeros(4, 3)
        row = base[1]                                                 # a view: no new storage
        assert p.live_bytes() == 48
        del base
        assert p.live_bytes() == 48                                   # the 12-byte view keeps all 48 bytes alive
        copy = row.clone()
        assert p.live_bytes() == 60
        del row
        assert p.live_bytes() == 12 and copy.numel() == 3
    assert p.peak == 60


@pytest.mark.usefixtures("needs_torch")
def test_f21_previous_block_is_released_before_the_next_read():
    """Reviewer's example: 24-byte batch and two 12-byte blocks; 48 bytes were live, 36 reported."""
    res, ret, p, _ = _fetch(VALUES[:2])
    assert len(p.reads) == 2 and all(r["unintended"] == [] for r in p.reads)
    assert [r["live_before"] for r in p.reads] == [24, 24]            # only the output batch
    assert p.peak == ret.counters.peak_live_payload_bytes == 24 + 12
    assert torch.equal(res.x[:, 0], VALUES[:2])


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", ["strict", "diagnostic"])
def test_f21_a_row_view_does_not_keep_a_wide_block_alive(mode):
    vals = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    bind, rep, reqs = block_source(vals, rows_per_block=4)            # 48-byte blocks, one 12-byte row taken of each
    ret = ActivationRetriever(bind, rep, mode=mode)
    with m7.PayloadProbe(ret) as p:
        res = ret.fetch([reqs[5], reqs[2]])                           # logical order differs from physical order
    assert len(p.reads) == 2 and all(not r["unintended"] for r in p.reads)
    assert p.peak <= ret.counters.peak_live_payload_bytes == 24 + 48
    assert torch.equal(res.x[:, 0], vals[[5, 2]])


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("cache,owned", [(12, [0, 1, 1, 1]), (24, [0, 1, 2, 2]), (1 << 10, [0, 1, 2, 3])])
def test_f21_only_cache_owned_blocks_survive_with_caching(cache, owned):
    res, ret, p, _ = _fetch(cache=cache)
    assert [len(r["cache_owned"]) for r in p.reads] == owned and all(not r["unintended"] for r in p.reads)
    assert ret._cache_bytes <= cache
    assert p.peak == ret.counters.peak_live_payload_bytes == 48 + 12 * owned[-1] + 12
    assert torch.equal(res.x[:, 0], VALUES)


@pytest.mark.usefixtures("needs_torch")
def test_f21_a_fully_cached_fetch_reports_the_cache_payload():
    bind, rep, reqs = block_source(VALUES)
    ret = ActivationRetriever(bind, rep, max_cache_bytes=48)
    ret.fetch(reqs[:1]), ret.fetch(reqs[1:2]), ret.fetch(reqs[2:3]), ret.fetch(reqs[3:])
    assert ret.counters.peak_live_payload_bytes == 12 + 48
    ret.fetch(reqs)                                                   # 48-byte batch next to 48 cached bytes, no read
    assert ret.counters.blocks_read == 4 and ret.counters.peak_live_payload_bytes == 96


@pytest.mark.usefixtures("needs_torch")
def test_f21_release_after_a_corrupt_block_and_earlier_results_stay_valid():
    bind, rep, reqs = block_source(VALUES)
    inner = bind["t"].reader.read_block

    def corrupt_second(cap, block_id):
        if block_id == "b1":
            raise CorruptActivationData("block b1: logical checksum mismatch")
        return inner(cap, block_id)
    bind["t"].reader.read_block = corrupt_second
    diag = ActivationRetriever(bind, rep, mode="diagnostic")
    first = diag.fetch(reqs[2:])
    snap = first.x.clone()
    with m7.PayloadProbe(diag) as p:
        res = diag.fetch(reqs)
    assert res.x is None and list(res.status) == [("k1", 0)] and res.status[("k1", 0)].startswith("corrupt")
    assert set(res.partial) == {("k0", 0), ("k2", 0), ("k3", 0)}
    assert all(torch.equal(res.partial[(f"k{i}", 0)], VALUES[i]) for i in (0, 2, 3))
    assert len(p.reads) == 4 and all(not r["unintended"] for r in p.reads)
    assert torch.equal(first.x, snap)                                 # a caller-owned earlier result is untouched
    with pytest.raises(StrictRetrievalRefused):
        ActivationRetriever(bind, rep).fetch(reqs)


# rows, assembled / converted tensor: hand-computed bytes for 4 rows x 3 elements, one 4-row block
@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("dtype,comp,block,strict_peak,diag_peak", [
    ("float32", "native", 48, 48 + 48, 48 + 48), ("float32", "float32", 48, 48 + 48, 48 + 48),
    ("float32", "float64", 48, 48 + 96, 48 + 96), ("float16", "float32", 24, 24 + 48, 24 + 48),
    ("bfloat16", "float32", 24, 24 + 48, 24 + 48), ("float16", "float64", 24, 24 + 96, 24 + 96)])
def test_f22_diagnostic_and_strict_conversion_payload(dtype, comp, block, strict_peak, diag_peak):
    vals = VALUES.to(getattr(torch, dtype))
    got = {}
    for mode, peak in (("strict", strict_peak), ("diagnostic", diag_peak)):
        res, ret, p, rep = _fetch(vals, mode=mode, rows_per_block=4, dtype=dtype, computation=comp)
        got[mode] = res.x
        assert p.peak == ret.counters.peak_live_payload_bytes == peak
        bound = S.payload_accounting(rep, 4, retriever_mode=mode)["pipeline_peak_bound_bytes"]
        assert p.peak <= bound + block                                # the bound excludes one uncached block
        assert res.complete and res.x.dtype == rep.torch_dtype() and torch.equal(res.x[:, 0], vals.to(res.x.dtype))
        if mode == "diagnostic":
            assert bound == peak
            for i in range(4):                                        # native, separately owned evidence rows
                row = res.partial[(f"k{i}", 0)]
                assert row.dtype == vals.dtype and torch.equal(row, vals[i])
                assert row.untyped_storage().nbytes() == block // 4
            res.x.zero_()                                             # the evidence never aliases the result
            assert torch.equal(res.partial[("k3", 0)], vals[3])
        else:
            assert res.partial == {}
            got[mode] = res.x.clone()


@pytest.mark.usefixtures("needs_torch")
def test_f22_conversion_is_identical_in_both_modes_for_special_values():
    v = torch.tensor([[0.0, -0.0, float("inf")], [float("-inf"), 6e-8, 65504.0]], dtype=torch.float16)
    a, b = (_fetch(v, mode=m, dtype="float16", computation="float64")[0].x for m in ("strict", "diagnostic"))
    assert torch.equal(a.view(torch.int64), b.view(torch.int64))      # bit-identical, signed zero included
    n = torch.tensor([[float("nan"), 1.0, 2.0]], dtype=torch.float16)
    assert bool(_fetch(n, mode="diagnostic", dtype="float16", computation="float32")[0].x[0, 0, 0].isnan())


@pytest.mark.usefixtures("needs_torch")
def test_f22_incomplete_diagnostic_request_keeps_partial_evidence():
    bind, rep, reqs = block_source(VALUES, computation="float64")
    beyond = RetrievalRequest(**{**reqs[0].__dict__, "key": "beyond", "generated_position": 9})
    ret = ActivationRetriever(bind, rep, mode="diagnostic")
    with m7.PayloadProbe(ret) as p:
        res = ret.fetch([*reqs, beyond])
    assert res.x is None and res.status[("beyond", 0)].startswith("not_processed")
    assert all(torch.equal(res.partial[(f"k{i}", 0)], VALUES[i]) for i in range(4))
    assert p.peak == 48 + 12 <= ret.counters.peak_live_payload_bytes   # rows and one block: nothing assembled
    assert p.live_bytes() == 48                                       # only the four returned native rows
    with pytest.raises(StrictRetrievalRefused):
        ActivationRetriever(bind, rep).fetch([*reqs, beyond])


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("comp,phases", [("native", {"fetch": 96, "conversion": 0, "transform": 0}),
                                         ("float64", {"fetch": 48, "conversion": 144, "transform": 0})])
def test_f22_pipeline_accounting_of_the_diagnostic_mode(comp, phases):
    _, rep, _ = block_source(VALUES, computation=comp)
    p = S.payload_accounting(rep, 4, retriever_mode="diagnostic", max_cache_bytes=100)
    assert p["phase_bytes"] == phases and p["pipeline_peak_bound_bytes"] == max(phases.values()) + 100
    assert p["delivered_batch_bytes"] == (96 if comp == "float64" else 48)             # delivered semantics unchanged
    assert any("uncached decoded block" in x for x in p["excluded"])
