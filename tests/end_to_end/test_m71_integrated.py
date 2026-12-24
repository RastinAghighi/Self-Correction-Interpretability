"""M7.1 integrated end-to-end (offline, groups A-F through public interfaces).

Real chain on a random-weight tiny CPU model (M4 capture, M5 storage and verification, M6 annotation, eligibility,
populations, retained subsets, core and reservoir) plus the M6 SCRIPTED multi-task chain for P1-P5 observation sets
and diagnostics. Fault injection into the reader's cached index is stated where used (controlled, in memory; the
published index on disk is never changed). Nothing here is scientific evidence; production remains NO-GO.
"""

from __future__ import annotations

import dataclasses
from datetime import timedelta

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.store.reader import ActivationReader
from selfcorr.contracts.intervention import InterventionCaptureContext, InterventionOperation, intervention_context_id
from selfcorr.contracts.positions import PositionSet
from selfcorr.downstream import contrastive as K
from selfcorr.downstream import coordinates as C
from selfcorr.downstream import instrumentation as I
from selfcorr.downstream import intervention as V
from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import readiness as R
from selfcorr.downstream import sae as SA
from selfcorr.downstream import streaming as S
from selfcorr.downstream import temporal as TP
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import (ObservationRefused, build_observation_set, dataset_view,
                                              view_observations)
from selfcorr.downstream.retrieval import ActivationRetriever, RetrievalRefused, StrictRetrievalRefused, request_for
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.research.reservoir import build_complete_trace_core, build_reservoir, frame_item
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing import m7_fixtures as m7

PROV = m7.PROV
SAFE = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9)
LATER = m7.T0 + timedelta(hours=1)
SUB_LAYERS = [0, 1, 2]                       # the retained subset of assignment 3 keeps layers 0-2 (a proper subset)


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def world(tmp_path_factory, tok):
    return m7.real_world(tmp_path_factory.mktemp("m71"), tok, subsets={3: {L: None for L in SUB_LAYERS}})


@pytest.fixture(scope="module")
def tasks(tmp_path_factory, tok):
    return m7.scripted_task_world(tmp_path_factory.mktemp("m71t"), tok)


def _view(obs, rep, w=W.TRACE_BALANCED, normalization=None):
    return dataset_view(obs, rep, weighting=w, ordering=Ord.SEQUENTIAL, provenance=PROV, normalization=normalization)


def _weights(v, obs):
    return W.weights_for(view_observations(v, obs), v.weighting, membership_sha256=v.membership_sha256)


def _full(world, obs):
    return next(o for o in obs.observations if world.stores[o.trace_id] is world.act)


# ===================================================================================== A identity and evaluation
def test_a_population_identity_and_exact_evaluation_membership(world):
    dev = m7.observations_for(world, world.pop("development_validation", "development_validation"))
    fin = m7.observations_for(world, world.pop("natural_final_evaluation", "natural_final_evaluation"))
    rep = m7.representation(world, [0])
    v = _view(dev, rep, W.POSITION_UNIFORM)
    assert v.purpose == "development" and v.task == "P2" and v.research_roles == ["development_validation"]
    spec = W.freeze_evaluation_spec(v, metric="weighted_mean", aggregation="position_balanced", spec_version="a",
                                    frozen_at=m7.T0, provenance=PROV)
    members = view_observations(v, dev)
    sc = {o.observation_id: float(o.generated_position) for o in members}
    rep_ = W.evaluate(spec, v, members, sc, results_examined_at=LATER)
    assert rep_.included_observations == v.count
    with pytest.raises(ObservationRefused):
        W.evaluate(spec, v, fin.observations, {o.observation_id: 0.0 for o in fin.observations},
                   results_examined_at=LATER)
    with pytest.raises(ObservationRefused):
        W.evaluate(spec, v, members[1:], {o.observation_id: 0.0 for o in members[1:]}, results_examined_at=LATER)
    with pytest.raises(R.M7Refused):                                     # final scientific evaluation stays refused
        fv = _view(fin, rep, W.POSITION_UNIFORM)
        W.evaluate(W.freeze_evaluation_spec(fv, metric="weighted_mean", aggregation="position_balanced",
                                            spec_version="a", frozen_at=m7.T0, provenance=PROV), fv,
                   view_observations(fv, fin), {o.observation_id: 0.0 for o in fin.observations},
                   results_examined_at=LATER)
    with pytest.raises(ValueError, match="purpose"):
        type(v).model_validate({**v.model_dump(), "purpose": "training"})


# ===================================================================================== B exact physical delivery
def test_b_exact_delivery_missing_duplicate_and_immutable_index(world):
    train = m7.observations_for(world, world.pop("trace_balanced_training", "training"))
    rep = m7.representation(world, [0, 1])
    o = _full(world, train)
    truth = ActivationRetriever(m7.bindings(world, [o.trace_id]), rep).fetch([request_for(o)]).x
    b = m7.bindings(world, [o.trace_id])
    rd = b[o.trace_id].reader
    n = len(rd.index(o.capture_manifest_id).blocks)
    rd.index(o.capture_manifest_id).blocks.clear()                            # the accessor returns a copy
    assert len(rd.index(o.capture_manifest_id).blocks) == n
    assert torch.equal(ActivationRetriever(b, rep).fetch([request_for(o)]).x, truth)
    # controlled fault injection into the reader's CACHED index (in memory only): one layer-0 block missing
    idx = rd._cache[o.capture_manifest_id][1]
    blk = next(x for x in idx.blocks if x.layer == 0 and o.full_sequence_position in x.positions)
    idx.blocks.remove(blk)
    strict = ActivationRetriever(b, rep)
    with pytest.raises(StrictRetrievalRefused, match="without a successful physical delivery"):
        strict.fetch([request_for(o)])
    assert strict.counters.failed_coordinates == 1 and strict.counters.retrieved_coordinates == 0
    diag = ActivationRetriever(b, rep, mode="diagnostic").fetch([request_for(o)])
    assert diag.x is None and diag.status[(o.observation_id, 0)].startswith("not_delivered")
    assert torch.equal(diag.partial[(o.observation_id, 1)], truth[0, 1])        # verified rows kept, no garbage
    idx.blocks.append(blk)
    idx.blocks.append(blk)                                                     # duplicate physical delivery
    with pytest.raises(RetrievalRefused, match="more than one physical block"):
        ActivationRetriever(b, rep, mode="diagnostic").fetch([request_for(o)])


# ===================================================================================== C streaming and payload
def test_c_fresh_passes_weights_and_payload_on_real_storage(world):
    train = m7.observations_for(world, world.pop("trace_balanced_training", "training"))
    rep = m7.representation(world, [0, 1])
    v = _view(train, rep)
    ret = lambda: ActivationRetriever(m7.bindings(world), rep)  # noqa: E731
    with pytest.raises(W.UnapprovedWeighting):
        S.stream_view(v, train, ret(), batch_size=4, weights=W.weights_for(
            view_observations(v, train), W.POSITION_UNIFORM, membership_sha256=v.membership_sha256))
    used = S.stream_view(v, train, ret(), batch_size=4, weights=_weights(v, train))
    next(used.batches())
    with pytest.raises(S.StreamRefused, match="not fresh"):
        N.fit_normalization(used, view=v, obs_set=train, kind="standardize", provenance=PROV, safeguard=SAFE)
    art = N.fit_normalization(S.stream_view(v, train, ret(), batch_size=4, weights=_weights(v, train)), view=v,
                              obs_set=train, kind="standardize", provenance=PROV, safeguard=SAFE)
    assert art.count == v.count and art.sum_weights == pytest.approx(len({o.trace_id for o in train.observations}))
    nv = _view(train, rep, normalization=art)
    exact = 4 * 2 * rep.hidden_size * 8                                         # float64 normalized delivery
    with pytest.raises(Exception, match="refused before any read"):
        S.stream_view(nv, train, ret(), batch_size=4, normalization=art, max_batch_payload_bytes=exact - 1)
    st = S.stream_view(nv, train, ret(), batch_size=4, normalization=art, max_batch_payload_bytes=exact)
    peak = max(b.x.numel() * b.x.element_size() for b in st.batches())
    assert peak == exact and st.payload["native_batch_bytes"] == exact // 2     # float32 source
    dev = m7.observations_for(world, world.pop("development_validation", "development_validation"))
    dv = _view(dev, rep, W.POSITION_UNIFORM, normalization=art)                 # held-out applies frozen stats
    assert sum(len(b.keys) for b in S.stream_view(dv, dev, ret(), batch_size=4, normalization=art).batches()) \
        == dv.count


# ===================================================================================== D tasks and diagnostics
def test_d_p1_to_p5_observation_sets_diagnostics_and_contrastive(tasks):
    rep = m7.synthetic_representation(hidden=2)
    seen = {}
    for task, h in m7.TASKS:
        obs = build_observation_set(tasks.pop("natural_training", "training", task, h), tasks.eligs.values(),
                                    anchor_sets=tasks.anchors, subjects=tasks.by_trace, provenance=PROV)
        assert obs.task == task and obs.horizon_tokens == h and obs.observations
        names = {c.name for m in obs.metadata for c in m.covariates}
        assert any(n.startswith("subtype:") for n in names)
        v = _view(obs, rep)
        assert (v.task, v.horizon_tokens) == (task, h)
        labels = {o.label for o in obs.observations}
        if labels != {0, 1}:                                                   # conditional tasks: one class here
            with pytest.raises((K.ContrastiveRefused, ValueError)):
                K.build_contrastive_population(v, obs, provenance=PROV)
            seen[task] = "one_class"
            continue
        pop = K.build_contrastive_population(v, obs, provenance=PROV)
        bal = K.balance_diagnostics(pop, obs, provenance=PROV)
        K.check_reviewable(pop, bal, obs)
        cov = {c.name: c for c in bal.covariates}
        for c in cov.values():                                                 # no opaque 16-hex digest categories
            for k in list((c.positive.categories or {})) + list((c.negative.categories or {})):
                assert not (len(k) == 16 and all(ch in "0123456789abcdef" for ch in k))
        if task == "P2":
            et = cov["subtype:active_error_types"]
            cats = {**(et.positive.categories or {}), **(et.negative.categories or {})}
            assert et.positive.multi_valued or et.negative.multi_valued
            assert set(cats) - {"<none>"}, "readable error categories from the authoritative evidence"
        with pytest.raises(K.ContrastiveRefused):
            K.check_reviewable(pop, bal.model_copy(update={"covariates": bal.covariates[:1]}), obs)
        seen[task] = "two_class"
    assert set(seen) == {"P1", "P2", "P3", "P4", "P5"} and "two_class" in seen.values()


# ===================================================================================== E SAE, subsets, coverage
def test_e_sae_membership_subsets_and_coverage_evidence(world):
    by = {a.assignment_id: a for a in world.asg}
    tsub = [s for s in world.subs if s.revised_subject.research_role == "training"]
    frame = [frame_item(s, world.vers[s.trace_id], SUB_LAYERS, assignment=by[s.revised_subject.collection_assignment_id])
             for s in tsub]
    defin = lambda **k: mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, SUB_LAYERS, **k)  # noqa
    core = build_complete_trace_core([dataclasses.replace(f, complete_trace=True) for f in frame], capacity=2,
                                     salt="e", layers=SUB_LAYERS, provenance=PROV, lifecycle_exposure=world.exposure,
                                     definition=defin())
    res = build_reservoir(frame, capacity=1000, salt="e", layers=SUB_LAYERS, provenance=PROV,
                          lifecycle_exposure=world.exposure, definition=defin(frame="available_positions"))
    srep = m7.representation(world, [1])
    core_refs, res_refs = SA.core_references(core, world.recs), SA.reservoir_references(res)
    with pytest.raises(SA.SaeConsumptionRefused, match="added or omitted"):
        SA.sae_view(core, core_refs[:-1], srep, provenance=PROV)
    with pytest.raises(SA.SaeConsumptionRefused):                             # reordered
        SA.sae_view(res, list(reversed(res_refs)), srep, provenance=PROV)
    with pytest.raises(SA.SaeConsumptionRefused):                             # substituted evidence
        SA.sae_view(res, [dataclasses.replace(res_refs[0], verification_id="cverif_" + "0" * 24)] + res_refs[1:],
                    srep, provenance=PROV)
    with pytest.raises(SA.SaeConsumptionRefused, match="own coordinate"):
        dataclasses.replace(core_refs[0], generated_position=core_refs[0].generated_position + 1)
    rv = SA.sae_view(res, res_refs, srep, provenance=PROV)
    with pytest.raises(SA.SaeConsumptionRefused):                             # another membership record
        SA.sae_stream(rv, res_refs, ActivationRetriever(m7.bindings(world), srep), source=core, batch_size=8)
    sub_t = next(t for t in world.stores if world.stores[t] is not world.act)
    assert any(r.trace_id == sub_t for r in res_refs)
    x = torch.cat([b.x for b in SA.sae_stream(rv, res_refs, ActivationRetriever(m7.bindings(world), srep),
                                              source=res, batch_size=8).batches()])
    direct = ActivationRetriever(m7.bindings(world), srep).fetch([SA.sae_request(r) for r in res_refs]).x
    assert torch.equal(x, direct) and x.shape[0] == len(res_refs)             # legitimate subset consumed raw
    with pytest.raises(SA.SaeConsumptionRefused, match="mixture"):
        SA.combine_memberships(core_refs, res_refs)
    # coverage: foreign checkpoint refused; the subset's own source-linked checkpoint counts
    full = sorted(t for t in world.stores if world.stores[t] is world.act)
    with pytest.raises(TP.CoverageEvidenceRefused, match="not evidence about this record"):
        TP.coverage_source(world.recs[full[0]], world.vers[full[1]])
    srec = ActivationReader(world.subset_store, strict=True).record(world.recs[sub_t].capture_manifest_id)
    src = TP.coverage_source(srec, world.vers[sub_t])
    assert src.original_record_id == world.recs[sub_t].storage_record_id and src.verified is not None
    with pytest.raises(TP.CoverageEvidenceRefused):                           # original record + subset checkpoint
        TP.coverage_source(world.recs[sub_t], world.vers[sub_t])
    req = TP.requirement_complete_trajectories("x", [world.recs[full[0]]], [0])
    with pytest.raises(TP.CoverageEvidenceRefused, match="mapped under"):
        TP.plan_coverage([req], {world.recs[full[0]].capture_manifest_id:
                                 TP.coverage_source(world.recs[full[1]], world.vers[full[1]])}, provenance=PROV)
    ok = TP.plan_coverage([req], {world.recs[full[0]].capture_manifest_id:
                                  TP.coverage_source(world.recs[full[0]], world.vers[full[0]])}, provenance=PROV)
    assert ok.union_by_status["verified"] > 0


# ===================================================================================== F steering, order, D-302
def test_f_controls_ordering_and_computational_comparison(world):
    rep0, rep1 = m7.representation(world, [0]), m7.representation(world, [1])
    d = C.sae_decoder_displacement([1.0] * rep0.hidden_size, object_kind="decoder_vector", representation=rep0,
                                   provenance=PROV, source_artifact_id="x")
    with pytest.raises(C.CoordinateRefused):
        C.opposite_control(d, representation=rep1)
    with pytest.raises(C.CoordinateRefused, match="dimension"):
        C.sae_decoder_displacement([1.0] * (rep0.hidden_size - 1), object_kind="decoder_vector",
                                   representation=rep0, provenance=PROV, source_artifact_id="x")
    t, man = next(iter(world.mans.items()))
    ops = [InterventionOperation(application_index=0, operation_id="a", operation_kind="residual_addition", layer=0,
                                 logical_positions=PositionSet.of([5, 7])),
           InterventionOperation(application_index=1, operation_id="b", operation_kind="residual_addition", layer=0,
                                 logical_positions=PositionSet.of([6]))]
    ctx = InterventionCaptureContext(context_id=intervention_context_id(man.attempt_id, ops), attempt_id=man.attempt_id,
                                     execution_kind="intervention", operations=ops, provenance=PROV)
    with pytest.raises(V.InterventionRefused, match="interleaved"):
        V.check_execution_order(ctx)
    # real D-157 records: research categories, purpose preserved, refused as deployment overhead
    adapted = [I.from_compute_measurement(x) for x in world.store.measurements()]
    assert adapted and all(a.environment["d157_cost_scope"] in ("inference_time", "research_development")
                           for a in adapted)
    research = [a for a in adapted if a.scope_kind == "research_development"]
    assert research
    with pytest.raises(I.InstrumentationRefused):
        I.deployment_overhead(research[:1])
    lat = [a for a in research if a.quantity == "activation_capture_overhead"]
    assert lat                                              # real capture timings of the fixture collection
    c = lambda n: I.ConditionMeasurement(condition=n, workload="free_running", population_id="p",  # noqa: E731
                                         config_sha256="a" * 64, latency=lat[0],
                                         generated_tokens=I.counter(n, "t", 1.0, "tokens", "model_execution", "s"))
    with pytest.raises(I.InstrumentationRefused, match="not inference-time"):
        I.overhead(c("baseline"), c("detector_only"))
    nonadd = [a for a in adapted if a.quantity == "storage_write_throughput"]
    assert len(nonadd) >= 2 and not I.is_additive(nonadd[0].unit)
    with pytest.raises(I.InstrumentationRefused, match="non-additive"):
        I.aggregate(nonadd[:2], key="n", quantity="storage_write_throughput", scope="s")
    for op in ("activation_steering", "sae_training", "final_scientific_evaluation", "pretrained_execution"):
        with pytest.raises(R.M7Refused):
            R.require_m7_operation(op, provenance=PROV)
