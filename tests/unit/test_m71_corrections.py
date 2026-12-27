"""M7.1 targeted regressions (C1, C2, C4, C7-C10) on synthetic observation sets and virtual retrievers.

Every refusal is paired with the legitimate path it must not break. Offline only: no pretrained model, no GPU,
no scientific data, no training, no steering.
"""

from __future__ import annotations

import math
from datetime import timedelta
from importlib.util import find_spec

import pytest
from pydantic import ValidationError

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.contracts.compute import ComputeMeasurement
from selfcorr.contracts.cost_entry import CostEntry
from selfcorr.contracts.intervention import InterventionCaptureContext, InterventionOperation, intervention_context_id
from selfcorr.contracts.positions import PositionSet
from selfcorr.downstream import contrastive as K
from selfcorr.downstream import coordinates as C
from selfcorr.downstream import instrumentation as I
from selfcorr.downstream import intervention as V
from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import streaming as S
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import (DatasetView, ObservationRefused, ObservationSet, check_view_members,
                                              dataset_view, view_observations)
from selfcorr.errors import ConfigError
from selfcorr.storage.ids import artifact_id

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m7_fixtures as m7

    PROV = m7.PROV
    LATER = m7.T0 + timedelta(hours=1)

SAFE = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9)
TR = {"A": [(0, 1), (1, 0), (2, 1)], "B": [(0, 0), (1, 1)], "C": [(0, 1), (1, 0), (2, 0), (3, 1)]}


def syn(traces=TR, *, role="training", kind="trace_balanced_training", task="P2", tag="s", hidden=1):
    obs = m7.synthetic_observation_set(traces, role=role, kind=kind, task=task, tag=tag)
    rep = m7.synthetic_representation(hidden=hidden)
    val = lambda t, p: torch.full((1, hidden), float(p) + (len(t) % 5), dtype=torch.float32)  # noqa: E731
    return obs, rep, m7.VirtualRetriever(rep, val)


def view(obs, rep, w=W.TRACE_BALANCED, normalization=None):
    return dataset_view(obs, rep, weighting=w, ordering=Ord.SEQUENTIAL, provenance=PROV, normalization=normalization)


def table(v, obs, policy=None):
    return W.weights_for(view_observations(v, obs), policy or v.weighting, membership_sha256=v.membership_sha256)


def dev(tag="d"):
    return syn(tag=tag, role="development_validation", kind="development_validation")


def spec_for(v, metric="auroc"):
    return W.freeze_evaluation_spec(v, metric=metric, aggregation="position_balanced", spec_version="r",
                                    frozen_at=m7.T0, provenance=PROV)


# ===================================================================================== C1 identity and membership
@pytest.mark.usefixtures("needs_numpy")
def test_evaluate_requires_exact_frozen_membership():
    obs, rep, _ = dev("c1")
    v = view(obs, rep, W.POSITION_UNIFORM)
    spec = spec_for(v)
    members = view_observations(v, obs)
    scores = {o.observation_id: float(o.label) for o in members}
    ok = W.evaluate(spec, v, list(reversed(members)), scores, results_examined_at=LATER)    # order is irrelevant
    assert ok.included_observations == v.count and ok.value == 1.0
    foreign, _r, _ = syn(tag="c1f", role="natural_final_evaluation", kind="natural_final_evaluation")
    with pytest.raises(ObservationRefused):                                                  # foreign population
        W.evaluate(spec, v, foreign.observations, {o.observation_id: 0.0 for o in foreign.observations},
                   results_examined_at=LATER)
    with pytest.raises(ObservationRefused, match="missing or additional"):                  # subset
        W.evaluate(spec, v, members[:4], {o.observation_id: 0.0 for o in members[:4]}, results_examined_at=LATER)
    with pytest.raises(ObservationRefused, match="duplicate"):
        W.evaluate(spec, v, members + members[:1], scores, results_examined_at=LATER)
    swapped = members[:-1] + [members[-1].model_copy(update={"label": 1 - members[-1].label})]
    with pytest.raises(ObservationRefused, match="substituted"):                             # same id, other content
        W.evaluate(spec, v, swapped, scores, results_examined_at=LATER)
    for bad in (math.nan, math.inf):
        with pytest.raises(ConfigError, match="non-finite"):
            W.evaluate(spec, v, members, {**scores, members[0].observation_id: bad}, results_examined_at=LATER)
    with pytest.raises(ConfigError, match="exactly the view membership"):
        W.evaluate(spec, v, members, {**scores, "extra": 0.0}, results_examined_at=LATER)


@pytest.mark.usefixtures("needs_torch")
def test_purpose_kind_and_population_identity_are_protected():
    fin, rep, _ = syn(tag="c1b", role="natural_final_evaluation", kind="natural_final_evaluation")
    fv = view(fin, rep, W.POSITION_UNIFORM)
    d = fv.model_dump()
    with pytest.raises(ValidationError, match="purpose"):
        DatasetView(**{**d, "purpose": "training"})
    with pytest.raises(ValidationError):                               # kind and purpose changed together: id differs
        DatasetView(**{**d, "purpose": "training", "population_kind": "natural_training"})
    od = fin.model_dump()
    with pytest.raises(ValidationError):                               # observation-set kind tamper
        ObservationSet(**{**od, "population_kind": "natural_calibration"})
    with pytest.raises(ValidationError, match="research roles"):       # role inconsistent with kind
        m7.synthetic_observation_set(TR, role="training", kind="natural_final_evaluation", tag="x")
    with pytest.raises(K.ContrastiveRefused, match="training views only"):
        K.build_contrastive_population(fv, fin, provenance=PROV)
    tr, rep2, ret = syn(tag="c1t")
    tv = view(tr, rep2)
    with pytest.raises(N.NormalizationRefused, match="training"):      # a training view of another observation set
        N.fit_normalization(S.stream_view(tv, tr, ret, batch_size=2, weights=table(tv, tr)), view=tv,
                            obs_set=fin, kind="standardize", provenance=PROV, safeguard=SAFE)
    assert check_view_members(tv, tr.observations) and fv.view_id != tv.view_id


# ===================================================================================== C2 statistical completeness
@pytest.mark.usefixtures("needs_torch")
def test_weight_table_must_be_the_views_policy_over_its_membership():
    obs, rep, ret = syn(tag="c21")
    v = view(obs, rep)
    good = table(v, obs)
    assert W.check_weights(good, v, obs.observations) == good
    with pytest.raises(W.UnapprovedWeighting, match="declares"):
        S.stream_view(v, obs, ret, batch_size=2, weights=table(v, obs, W.POSITION_UNIFORM))
    k = next(iter(good.weights))
    for upd in ({"weights": {**good.weights, k: 5.0}}, {"n_by_trace": {t: n + 1 for t, n in good.n_by_trace.items()}},
                {"denominator": good.denominator + 1}, {"traces": good.traces + 1}):
        with pytest.raises(W.UnapprovedWeighting, match="differs"):
            S.stream_view(v, obs, ret, batch_size=2, weights=good.model_copy(update=upd))
    art = N.fit_normalization(S.stream_view(v, obs, ret, batch_size=2, weights=good), view=v, obs_set=obs,
                              kind="standardize", provenance=PROV, safeguard=SAFE)
    assert art.count == v.count and art.sum_weights == pytest.approx(len(TR)) and art.weights_sha256


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("kind", ["identity", "mean_center", "standardize"])
def test_fits_need_a_fresh_stream_and_one_complete_pass(kind):
    obs, rep, ret = syn(tag="c22" + kind)
    v = view(obs, rep)
    fit = lambda st: N.fit_normalization(st, view=v, obs_set=obs, kind=kind, provenance=PROV,  # noqa: E731
                                         safeguard=SAFE if kind == "standardize" else None)
    partial = S.stream_view(v, obs, ret, batch_size=2, weights=table(v, obs))
    next(partial.batches())
    with pytest.raises(S.StreamRefused, match="not fresh"):
        fit(partial)
    done = S.stream_view(v, obs, ret, batch_size=2, weights=table(v, obs))
    for _ in done.batches():
        pass
    with pytest.raises(S.StreamRefused, match="not fresh"):
        fit(done)
    with pytest.raises(S.StreamRefused, match="already consumed"):
        done.batches()
    art = fit(S.stream_view(v, obs, ret, batch_size=2, weights=table(v, obs)))
    assert art.count == v.count


@pytest.mark.usefixtures("needs_torch")
def test_contrastive_requires_its_own_fresh_view_stream():
    obs, rep, ret = syn(tag="c23")
    v = view(obs, rep)
    fit = lambda k: N.fit_normalization(S.stream_view(v, obs, ret, batch_size=2, weights=table(v, obs)),  # noqa
                                        view=v, obs_set=obs, kind=k, provenance=PROV,
                                        safeguard=SAFE if k == "standardize" else None)
    a, b = fit("standardize"), fit("mean_center")
    pop = K.build_contrastive_population(v, obs, provenance=PROV)
    part = S.stream_view(v, obs, ret, batch_size=2)
    next(part.batches())
    with pytest.raises(S.StreamRefused, match="not fresh"):
        K.contrastive_direction(pop, obs, part)
    with pytest.raises(K.ContrastiveRefused):                                  # normalized stream, raw population
        K.contrastive_direction(pop, obs, S.stream_view(view(obs, rep, normalization=a), obs, ret, batch_size=2,
                                                        normalization=a))
    pa = K.build_contrastive_population(view(obs, rep, normalization=a), obs, provenance=PROV, normalization=a)
    with pytest.raises(K.ContrastiveRefused):                                  # artifact B for population A
        K.contrastive_direction(pa, obs, S.stream_view(view(obs, rep, normalization=b), obs, ret, batch_size=2,
                                                       normalization=b))
    with pytest.raises(K.ContrastiveRefused, match="twice"):                   # loss weights never double-weight
        K.contrastive_direction(pop, obs, S.stream_view(v, obs, ret, batch_size=2, weights=table(v, obs)))
    other, _r, _ = syn(tag="c23o")                                             # dimensionally identical, unrelated
    with pytest.raises(K.ContrastiveRefused):
        K.contrastive_direction(pop, obs, S.stream_view(view(other, rep), other, ret, batch_size=2))
    d = K.contrastive_direction(pop, obs, S.stream_view(v, obs, ret, batch_size=2))
    da = K.contrastive_direction(pa, obs, S.stream_view(view(obs, rep, normalization=a), obs, ret, batch_size=2,
                                                        normalization=a))
    assert d.coordinate_space == "original_resid_post" and da.coordinate_space == f"normalized:{a.normalization_id}"


@pytest.mark.usefixtures("needs_torch")
def test_normalization_task_horizon_compatibility_and_heldout_application():
    obs, rep, ret = syn(tag="c23c", task="P2")
    v = view(obs, rep)
    art = N.fit_normalization(S.stream_view(v, obs, ret, batch_size=2, weights=table(v, obs)), view=v, obs_set=obs,
                              kind="standardize", provenance=PROV, safeguard=SAFE)
    held, _r, _ = syn(tag="c23h", task="P2", role="development_validation", kind="development_validation")
    hv = view(held, rep, W.POSITION_UNIFORM, normalization=art)               # held-out: frozen training stats
    xs = [b.x for b in S.stream_view(hv, held, ret, batch_size=2, normalization=art).batches()]
    assert sum(len(x) for x in xs) == hv.count and xs[0].dtype == torch.float64
    other, _r2, _ = syn(tag="c23p4", task="P4", role="development_validation", kind="development_validation")
    with pytest.raises(ObservationRefused, match="fitted for P2"):
        view(other, rep, W.POSITION_UNIFORM, normalization=art)
    rep2 = m7.synthetic_representation(hidden=1, layers=(1,))
    with pytest.raises(ObservationRefused, match="another representation"):
        view(held, rep2, W.POSITION_UNIFORM, normalization=art)


# ===================================================================================== C4 payload accounting
@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("norm,comp", [(False, "native"), (False, "float64"), (True, "native")])
def test_payload_bound_is_the_delivered_tensor_exact_limit(norm, comp):
    obs, _rep, _ = syn(tag=f"c4{norm}{comp}", hidden=4)
    rep = m7.synthetic_representation(hidden=4, dtype="float32").model_copy(update={"computation_dtype": comp})
    rep = type(rep).model_validate(rep.model_dump())
    ret = m7.VirtualRetriever(rep, lambda t, p: torch.full((1, 4), float(p) + 1.0, dtype=torch.float32))
    v = view(obs, rep)
    art = None
    if norm:
        art = N.fit_normalization(S.stream_view(v, obs, ret, batch_size=3, weights=table(v, obs)), view=v,
                                  obs_set=obs, kind="standardize", provenance=PROV, safeguard=SAFE)
    nv = view(obs, rep, normalization=art)
    width = 8 if (norm or comp == "float64") else 4
    exact = 3 * 1 * 4 * width
    with pytest.raises(ConfigError, match="refused before any read"):
        S.stream_view(nv, obs, ret, batch_size=3, normalization=art, max_batch_payload_bytes=exact - 1)
    st = S.stream_view(nv, obs, ret, batch_size=3, normalization=art, max_batch_payload_bytes=exact)
    measured = [b.x.numel() * b.x.element_size() for b in st.batches()]       # independent measurement
    assert max(measured) == exact == st.payload["delivered_batch_bytes"]
    assert st.payload["native_batch_bytes"] == 3 * 4 * 4
    assert st.completion().counters["peak_delivered_batch_bytes"] == exact
    if norm:
        assert st.payload["transform_workspace_bytes"] == 2 * exact


# ===================================================================================== C7 diagnostics
@pytest.mark.usefixtures("needs_numpy")
def test_diagnostics_are_readable_multivalued_weighted_and_integrity_checked():
    obs, rep, _ = syn(tag="c7")
    from selfcorr.downstream.observations import AuditMetadata, Covariate, observation_set_id_of
    meta = []
    for i, o in enumerate(obs.observations):
        types = [["arithmetic"], ["logical", "arithmetic"], [], None][i % 4]
        meta.append(AuditMetadata(observation_id=o.observation_id, covariates=[Covariate(
            name="subtype:active_error_types", value=types, availability="retrospective" if types is not None
            else "unavailable", source="x")]))
    d = obs.model_dump()
    d["metadata"] = [m.model_dump() for m in meta]
    d["observation_set_id"] = observation_set_id_of({**d, "metadata": meta})
    o2 = ObservationSet(**d)
    pop = K.build_contrastive_population(view(o2, rep), o2, provenance=PROV)
    bal = K.balance_diagnostics(pop, o2, provenance=PROV)
    c = next(x for x in bal.covariates if x.name == "subtype:active_error_types")
    cats = {**(c.positive.categories or {}), **(c.negative.categories or {})}
    assert {"arithmetic", "logical", "<none>"} <= set(cats) and c.positive.multi_valued
    assert (c.positive.unknown + c.negative.unknown) == sum(1 for i in range(len(meta)) if i % 4 == 3)
    assert set(c.positive.weighted_categories) == set(c.positive.categories)
    K.check_reviewable(pop, bal, o2)
    for forged in (bal.model_copy(update={"covariates": []}), bal.model_copy(update={"structural": {}})):
        with pytest.raises(K.ContrastiveRefused, match="integrity"):
            K.check_reviewable(pop, forged, o2)
    other_pop = K.build_contrastive_population(view(obs, rep), obs, provenance=PROV)
    with pytest.raises(K.ContrastiveRefused, match="another"):
        K.check_reviewable(other_pop, bal, obs)


# ===================================================================================== C8 dimensions
@pytest.mark.usefixtures("needs_torch")
def test_displacements_have_exact_dimension_and_controls_keep_the_reference():
    r3 = m7.synthetic_representation(hidden=3)
    with pytest.raises(C.CoordinateRefused, match="dimension mismatch"):
        C.sae_decoder_displacement([1.0, 0.0], object_kind="decoder_vector", representation=r3, provenance=PROV,
                                   source_artifact_id="x")
    r0 = m7.synthetic_representation(hidden=2, layers=(0,))
    r1 = m7.synthetic_representation(hidden=2, layers=(1,))
    d = C.sae_decoder_displacement([1.0, 2.0], object_kind="decoder_vector", representation=r0, provenance=PROV,
                                   source_artifact_id="x")
    for fn in (lambda r: C.opposite_control(d, representation=r), lambda r: C.random_control(d, seed=1,
                                                                                             representation=r)):
        with pytest.raises(C.CoordinateRefused, match="reference"):
            fn(r1)
        ctl = fn(r0)
        assert (ctl.layer, ctl.model_id, ctl.representation_id, len(ctl.vector)) == \
            (d.layer, d.model_id, d.representation_id, 2)
    with pytest.raises(C.CoordinateRefused, match="width"):
        C.directional_ablation(torch.zeros(4, 3), d)


# ===================================================================================== C9 execution order
def _ctx(spec):
    att = "att_" + "1" * 24
    ops = [InterventionOperation(application_index=i, operation_id=n, operation_kind="residual_addition", layer=L,
                                 logical_positions=PositionSet.of(p)) for i, (n, L, p) in enumerate(spec)]
    return InterventionCaptureContext(context_id=intervention_context_id(att, ops), attempt_id=att,
                                      execution_kind="intervention", operations=ops, provenance=PROV)


@pytest.mark.usefixtures("needs_numpy")
def test_execution_order_covers_every_position_and_layer():
    for bad in ([("a", 0, [5, 7]), ("b", 0, [6])], [("a", 0, [5, 6]), ("b", 1, [5])],
                [("a", 1, [5]), ("b", 0, [5])], [("a", 0, [5]), ("b", 2, [6]), ("c", 1, [6, 7])]):
        with pytest.raises(V.InterventionRefused, match="interleaved or reversed"):
            V.check_execution_order(_ctx(bad))
    for good in ([("a", 0, [5]), ("b", 1, [5]), ("c", 0, [6, 7])], [("a", 0, [5, 6]), ("b", 0, [6])],
                 [("a", 0, [5, 6, 7]), ("b", 0, [9])]):
        assert V.check_execution_order(_ctx(good)) == [n for n, _, _ in good]


# ===================================================================================== C10 instrumentation
def _m(key, v, unit="seconds", cat="detector_evaluation", **kw):
    kw.setdefault("method", "perf_counter" if unit == "seconds" else "counter")
    return I.Measured(measurement_key=key, quantity=kw.pop("quantity", "q"), status="measured", value=v, unit=unit,
                      category=cat, scope="s", device_kind="cpu", **kw)


def _cond(c, lat, tok, wl="fixed_workload", cat="detector_evaluation", wid="wl-1"):
    return I.ConditionMeasurement(condition=c, workload=wl, population_id="pop", config_sha256="a" * 64,
                                  workload_id=wid if wl == "fixed_workload" else None,
                                  # M7.2 (R3): each role names the D-157 quantity it measures
                                  # M7.3 (F1): and states what its value totals
                                  latency=_m(c + "l", lat, cat=cat, quantity="wall_clock_latency",
                                             aggregation_basis="population_total"),
                                  generated_tokens=_m(c + "t", tok, "tokens", quantity="generated_tokens",
                                                      aggregation_basis="population_total"))


def test_overhead_enforces_workload_identity_and_categories():
    o = I.overhead(_cond("baseline", 1.0, 10.0), _cond("detector_only", 1.5, 10.0))
    assert "identical workload" in o["interpretation"] and o["absolute_latency_change"].value == pytest.approx(0.5)
    with pytest.raises(I.InstrumentationRefused, match="identical generated-token"):
        I.overhead(_cond("baseline", 1.0, 10.0), _cond("detector_only", 1.5, 20.0))
    with pytest.raises(I.InstrumentationRefused, match="workload identity"):
        I.overhead(_cond("baseline", 1.0, 10.0), _cond("detector_only", 1.5, 10.0, wid="wl-2"))
    with pytest.raises(I.InstrumentationRefused, match="workload identity"):
        I.overhead(_cond("baseline", 1.0, 10.0, wid=None), _cond("detector_only", 1.5, 10.0, wid=None))
    for cat in ("activation_capture", "unresolved"):
        with pytest.raises(I.InstrumentationRefused, match="not inference-time"):
            I.overhead(_cond("baseline", 1.0, 10.0, "free_running", cat), _cond("detector_only", 2.0, 10.0,
                                                                              "free_running", cat))
    with pytest.raises(I.InstrumentationRefused, match="unresolved purpose"):
        I.deployment_overhead([_m("u", 1.0, cat="unresolved")])


def _cm(sid, metric, unit, *, value=None, cost=None, scope="inference_time", subject="run", quantity="measured",
        **kw):
    d = dict(cost_scope=scope, subject_kind=subject, subject_id=sid, metric=metric, quantity=quantity, value=value,
             unit=unit, measurement_scope="synthetic run", cost=cost, provenance=PROV, **kw)
    mid = artifact_id("compute_measurement", {"subject": [subject, sid], "metric": metric, "scope": scope,
                                              "measurement_scope": "synthetic run"})
    return ComputeMeasurement(measurement_id=mid, **d)


@pytest.mark.usefixtures("needs_numpy")
def test_d157_adaptation_preserves_currency_evidence_and_purpose():
    usd = _cm("r1", "monetary_cost", "currency", quantity="estimated", estimation_basis="fixture price",
              cost=CostEntry(kind="estimated", amount=10.0, currency="USD", price_source="fixture price list"))
    cad = _cm("r2", "monetary_cost", "currency", quantity="estimated", estimation_basis="fixture price",
              cost=CostEntry(kind="estimated", amount=10.0, currency="CAD", price_source="fixture price list"))
    a, b = I.from_compute_measurement(usd), I.from_compute_measurement(cad)
    assert (a.unit, a.currency, a.price_source, a.estimation_basis, a.subject) == \
        ("USD", "USD", "fixture price list", "fixture price", "run:r1")
    with pytest.raises(I.InstrumentationRefused, match="different currencies"):
        I.aggregate([a, b], key="t", quantity="monetary_cost", scope="s")
    usd2 = I.from_compute_measurement(_cm("r3", "monetary_cost", "currency", quantity="estimated",
                                          estimation_basis="fixture price",
                                          cost=CostEntry(kind="estimated", amount=5.0, currency="USD",
                                                         price_source="other list")))
    tot = I.aggregate([a, usd2], key="t", quantity="monetary_cost", scope="s")
    assert tot.value == 15.0 and tot.currency == "USD" and tot.environment["price_sources"] == \
        ["fixture price list", "other list"]
    with pytest.raises(I.InstrumentationRefused, match="duplicate"):
        I.aggregate([a, a], key="t", quantity="monetary_cost", scope="s")
    ratio = [I.from_compute_measurement(_cm(f"r{i}", "intervention_overhead", "ratio", value=0.5,
                                            timing_method="perf_counter")) for i in (4, 5)]
    with pytest.raises(I.InstrumentationRefused, match="non-additive"):
        I.aggregate(ratio, key="t", quantity="intervention_overhead", scope="s")
    # purpose classification (refined D-302)
    assert ratio[0].category == "intervention_application"
    dev_ = I.from_compute_measurement(_cm("r6", "intervention_overhead", "seconds", value=1.0,
                                          scope="research_development", timing_method="perf_counter"))
    assert dev_.category == "intervention_development" and dev_.scope_kind == "research_development"
    amb = I.from_compute_measurement(_cm("r7", "wall_clock_latency", "seconds", value=1.0,
                                         timing_method="perf_counter"))
    assert amb.category == "unresolved" and amb.environment["d157_cost_scope"] == "inference_time"
    gen = I.from_compute_measurement(_cm("r8", "generated_tokens", "tokens", value=3.0))
    assert gen.scope_kind == "research_development"


def test_outcomes_bounds_and_pairing_evidence():
    cost = lambda v: _m("c" + str(v), v, "gpu_seconds", "model_execution")  # noqa: E731
    with pytest.raises(ValidationError, match="exceed"):
        I.EvaluationOutcome(condition="b", question_ids_sha256="q" * 64, evaluated=10, correct=12, cost=cost(1.0))
    with pytest.raises(ValidationError, match="pairing"):
        I.EvaluationOutcome(condition="b", question_ids_sha256="q" * 64, evaluated=10, correct=1, cost=cost(1.0),
                            paired=True)
    out = lambda c, k, v, p=None: I.EvaluationOutcome(  # noqa: E731
        condition=c, question_ids_sha256="q" * 64, evaluated=10, correct=k, cost=cost(v), paired=p is not None,
        pairing_sha256=p, cost_basis="population_total")                          # M7.2 (R3)
    assert I.incremental_cost_per_correct(out("b", 5, 10.0), out("t", 7, 14.0)).status == "unpaired"
    assert I.incremental_cost_per_correct(out("b", 5, 10.0, "p" * 64), out("t", 7, 14.0, "r" * 64)).status == \
        "unpaired"
    ok = I.incremental_cost_per_correct(out("b", 5, 10.0, "p" * 64), out("t", 7, 14.0, "p" * 64))
    assert ok.status == "defined" and ok.value == pytest.approx(2.0)
    assert I.incremental_cost_per_correct(out("b", 5, 10.0, "p" * 64), out("t", 5, 14.0, "p" * 64)).status == \
        "no_improvement"
