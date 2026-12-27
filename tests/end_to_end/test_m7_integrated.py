"""M7 integrated scenarios A-F (§17): the real offline chain - natural generation with original M4 capture on a
random-weight tiny CPU model, M5 storage and streaming verification, M6 scripted-judge annotation and authoritative
fixture selection, causal anchors, task eligibility and frozen populations - consumed through the M7 public APIs.

Random-weight text has no semantics: the scripted judge marks one committed (censored) error per trace so P2 has
both classes. Nothing here says anything about pretrained-model behaviour; every artifact is synthetic test-namespace
evidence and every scientific operation stays refused.
"""

from __future__ import annotations

import dataclasses
import os
from datetime import timedelta

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.store import LocalActivationStore
from selfcorr.activations.store.copying import verified_copy
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.retention_plan import ObligationLedger
from selfcorr.activations.store.streaming_verify import verify_surviving_copy
from selfcorr.config.registry import Registry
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
from selfcorr.downstream.observations import (ObservationRefused, common_layer_coverage, dataset_view,
                                              view_observations)
from selfcorr.downstream.representation import concatenate
from selfcorr.downstream.retrieval import (ActivationRetriever, RetrievalRefused, StrictRetrievalRefused,
                                           bind_source, check_natural_original, request_for)
from selfcorr.errors import SafetyGateError
from selfcorr.generation.models import build_tiny_model, tiny_tokenizer
from selfcorr.research.reservoir import (build_complete_trace_core, build_reservoir, frame_item,
                                         publish_sae_selection)
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing import m7_fixtures as m7

PROV = m7.PROV
SAFE = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9)
ATOL = 1e-5                                  # tiny-CPU fp32 fixture tolerance (cached batched vs cache-free)


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def world(tmp_path_factory, tok):
    return m7.real_world(tmp_path_factory.mktemp("m7a"), tok, intervals={1: 3, 4: 2})


def _view(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.SEQUENTIAL, comparison=None, normalization=None):
    return dataset_view(obs, rep, weighting=weighting, ordering=ordering, provenance=PROV, comparison=comparison,
                        normalization=normalization)


def _weights(view, obs, comparison=None):
    return W.weights_for(view_observations(view, obs, comparison), view.weighting,
                         membership_sha256=view.membership_sha256)


# ================================================================================== A: supervised consumption
def test_a_supervised_dataset_consumption(world, tok):
    pop = world.pop("trace_balanced_training", "training")
    obs = m7.observations_for(world, pop)
    assert obs.population_id == pop.population_id and obs.population_membership_sha256 == pop.membership_sha256
    assert obs.counts["positives"] and obs.counts["negatives"]
    rep = m7.representation(world, [2])
    view = _view(obs, rep, ordering=Ord.permutation(11))
    table = _weights(view, obs)
    ret = ActivationRetriever(m7.bindings(world), rep, max_cache_bytes=1 << 20, instrument=True)
    st = S.stream_view(view, obs, ret, batch_size=5, weights=table)
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)          # independent reference
    ref = {}
    for t, s in world.by_trace.items():
        ids = list(s.prompt_token_ids) + list(s.generated_token_ids[:s.processed_generated_tokens])
        with torch.inference_mode():
            ref[t] = model(input_ids=torch.tensor([ids]), use_cache=False, output_hidden_states=True).hidden_states
    by = obs.by_id()
    delivered = []
    for b in st.batches():
        assert set(vars(b)) == {"index", "offset", "keys", "trace_ids", "x", "labels", "weights"}
        assert b.x.shape[1:] == (1, 64)                       # X carries activations only (no audit metadata)
        for j, k in enumerate(b.keys):
            o = by[k]
            P = len(world.by_trace[o.trace_id].prompt_token_ids)
            assert torch.allclose(b.x[j, 0], ref[o.trace_id][2 + 1][0, P + o.generated_position], atol=ATOL)
            assert int(b.labels[j]) == o.label and b.trace_ids[j] == o.trace_id
            assert float(b.weights[j]) == pytest.approx(1.0 / table.n_by_trace[o.trace_id])
        delivered += b.keys
    assert sorted(delivered) == sorted(by) and len(delivered) == len(set(delivered))      # no duplicate / omission
    assert delivered == Ord.order_ids(sorted(by), view.ordering, population_id=view.population_id)
    st.require_complete()
    # training-only preprocessing: fitted once on the training view, frozen for development consumption
    fit = lambda: N.fit_normalization(S.stream_view(view, obs, ActivationRetriever(m7.bindings(world), rep),
                                                    batch_size=5, weights=table), view=view, obs_set=obs,
                                      kind="standardize", provenance=PROV, safeguard=SAFE)
    art = fit()
    assert art.normalization_id == fit().normalization_id and art.population_id == pop.population_id
    dev = m7.observations_for(world, world.pop("development_validation", "development_validation"))
    dview = _view(dev, rep, W.POSITION_UNIFORM, normalization=art)
    raw = ActivationRetriever(m7.bindings(world), rep).fetch([request_for(o) for o in view_observations(dview, dev)])
    z = torch.cat([b.x for b in S.stream_view(dview, dev, ActivationRetriever(m7.bindings(world), rep),
                                              batch_size=4, normalization=art).batches()])
    mu, sc = torch.tensor(art.mean, dtype=torch.float64), torch.tensor(art.effective_scale, dtype=torch.float64)
    assert torch.allclose(z.reshape(len(z), -1), (raw.x.double().reshape(len(z), -1) - mu) / sc)
    with pytest.raises(N.NormalizationRefused, match="training views only"):
        N.fit_normalization(S.stream_view(_view(dev, rep, W.POSITION_UNIFORM), dev,
                                          ActivationRetriever(m7.bindings(world), rep), batch_size=4),
                            view=_view(dev, rep, W.POSITION_UNIFORM), obs_set=dev, kind="standardize",
                            provenance=PROV, safeguard=SAFE)
    with pytest.raises(S.StreamRefused, match="normalization"):
        S.stream_view(dview, dev, ActivationRetriever(m7.bindings(world), rep), batch_size=4)
    # unavailable evidence is explicit: uncertain anchors excluded and counted; an unbound trace is refused
    cells = [world.eligs[m.trace_id].cell("P2", None) for m in pop.members]
    assert len(obs.observations) == sum(c.positive.count + c.negative.count for c in cells)
    for st_ in ("uncertain", "censored", "ineligible", "unresolved", "activation_unavailable"):
        assert obs.exclusions.get(st_, 0) == sum(c.count(st_) for c in cells)
    t0 = obs.observations[0].trace_id
    partial = ActivationRetriever(m7.bindings(world, [t for t in world.recs if t != t0]), rep)
    with pytest.raises(StrictRetrievalRefused) as e:
        partial.fetch([request_for(obs.observations[0])])
    assert "no bound verified source" in next(iter(e.value.status.values()))
    # measurement accounting: generation counters from the real traces and the stored D-157 measurements
    traces = {t.trace_id: t for t in world.store.traces()}
    gens = [c for t in pop.members for c in I.generation_counters(traces[t.trace_id])]
    tot = I.aggregate([c for c in gens if c.quantity == "processed_generated_positions"], key="pp",
                      quantity="processed_generated_positions", scope="training population")
    assert tot.value == sum(traces[m.trace_id].processed_generated_tokens for m in pop.members)
    lat = I.aggregate([c for c in gens if c.quantity == "end_to_end_duration"], key="lat",
                      quantity="end_to_end_duration", scope="training population")
    assert lat.status == "unknown"
    rc = {c.quantity: c for c in I.retrieval_counters(ret.counters, key="a")}
    assert rc["retrieved_coordinates"].value == len(by) and rc["unavailable_coordinates"].value == 0
    assert all(I.from_compute_measurement(m).category in I.RESEARCH_CATEGORIES + I.INFERENCE_CATEGORIES
               for m in world.store.measurements())


# ================================================================================== B: matched layers
@pytest.fixture(scope="module")
def bworld(tmp_path_factory, tok):
    # Deterministic fixture assignment order (training assignments are indices 1, 3, 4, 5): trace 3 has a retained
    # subset WITHOUT layer 2, trace 1 a subset with layer 3 only at generated positions 0..4, the others the full
    # original. Eligibility requires layer 0 only. (The kinds are re-derived from the evidence below.)
    subsets = {3: {0: None, 1: None, 3: None}, 1: {0: None, 1: None, 2: None, 3: list(range(5))}}
    return m7.real_world(tmp_path_factory.mktemp("m7b"), tok, required_layers=[0], subsets=subsets)


def test_b_matched_layers_missingness_and_corruption(bworld, tmp_path):
    w = bworld
    pop = w.pop("trace_balanced_training", "training")
    obs = m7.observations_for(w, pop)
    frozen = (obs.membership_sha256, pop.membership_sha256)
    kinds = {}
    for t in {o.trace_id for o in obs.observations}:
        layers = {x.layer for x in w.vers[t].layers}
        kinds[t] = "no_layer_2" if 2 not in layers else ("partial_3" if w.stores[t] is not w.act else "full")
    assert set(kinds.values()) == {"no_layer_2", "partial_3", "full"}, kinds
    cv = common_layer_coverage(obs, w.vers, [3, 0, 2, 1], provenance=PROV)
    assert cv.layers == [0, 1, 2, 3]
    exp_excl = [o.observation_id for o in obs.observations if kinds[o.trace_id] == "no_layer_2" or (
        kinds[o.trace_id] == "partial_3" and o.generated_position >= 5)]
    assert sorted(x.observation_id for x in cv.excluded) == sorted(exp_excl)
    assert cv.missing_by_layer["2"] == sum(kinds[o.trace_id] == "no_layer_2" for o in obs.observations)
    assert cv.affected["trace_count"] == len({by.trace_id for by in obs.observations if by.observation_id in
                                              set(exp_excl)})
    assert cv.affected["question_count"] == len({o.canonical_question_id for o in obs.observations
                                                 if o.observation_id in set(exp_excl)})
    assert len(cv.common_ids) + len(cv.excluded) == len(obs.observations)
    assert cv.intended_membership_sha256 == obs.membership_sha256
    # one comparison membership for every representation inside it; layer order is the declared order
    stack = m7.representation(w, [3, 1])
    l1 = m7.representation(w, [1])
    assert stack.layers == (3, 1)
    v_stack = _view(obs, stack, comparison=cv)
    v_one = _view(obs, l1, comparison=cv)
    assert v_stack.membership_sha256 == v_one.membership_sha256 == cv.common_membership_sha256
    with pytest.raises(ObservationRefused, match="not inside the comparison layers"):
        _view(obs, m7.representation(w, [1]), comparison=common_layer_coverage(obs, w.vers, [0, 3],
                                                                               provenance=PROV))
    os_ = view_observations(v_stack, obs, cv)
    xs = ActivationRetriever(m7.bindings(w), stack).fetch([request_for(o) for o in os_]).x
    parts = [ActivationRetriever(m7.bindings(w), m7.representation(w, [L])).fetch(
        [request_for(o) for o in os_]).x for L in (3, 1)]
    assert torch.equal(concatenate(xs, stack), torch.cat([p.reshape(len(os_), -1) for p in parts], dim=1))
    # strict refusal of an incomplete required membership (no comparison view): nothing partial is delivered
    full_rep = m7.representation(w, [0, 1, 2, 3])
    v_all = _view(obs, full_rep)
    st = S.stream_view(v_all, obs, ActivationRetriever(m7.bindings(w), full_rep), batch_size=len(obs.observations))
    with pytest.raises(StrictRetrievalRefused):
        list(st.batches())
    assert st.completion().status == "failed" and st.completion().delivered == 0
    assert (obs.membership_sha256, pop.membership_sha256) == frozen                 # population never changed
    # isolated corruption in a temporary COPIED store
    t = next(t for t, k in kinds.items() if k == "full")
    rec = w.recs[t]
    dst = LocalActivationStore(tmp_path / "copy", create=True, role="backup", failure_domain="disk-B")
    verified_copy(w.act, dst, rec.capture_manifest_id, provenance=PROV)
    cver = verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="m7b", expected=rec, source_store=w.act)
    assert cver.verification_id != w.vers[t].verification_id
    with pytest.raises(RetrievalRefused):         # the observation is bound to its OWN checkpoint, not the copy's
        ActivationRetriever({t: bind_source(dst, rec.capture_manifest_id, verification=cver, manifest=w.mans[t])},
                            l1).fetch([request_for(next(o for o in os_ if o.trace_id == t))])
    req = dataclasses.replace(request_for(next(o for o in os_ if o.trace_id == t)),
                              storage_record_id=cver.storage_record_id, verification_id=cver.verification_id)
    idx = ActivationReader(dst, strict=True).index(rec.capture_manifest_id)
    blk = next(b for b in idx.blocks if b.layer == 1 and (rec.prompt_token_count + req.generated_position)
               in b.positions)
    shard = dst.shard_path(blk.shard_id)
    os.chmod(shard, 0o666)
    data = bytearray(shard.read_bytes())
    data[int(blk.locator["offset"]) + 1] ^= 0xFF
    shard.write_bytes(bytes(data))
    with pytest.raises(StrictRetrievalRefused):
        ActivationRetriever({t: bind_source(dst, rec.capture_manifest_id, verification=cver, manifest=w.mans[t])},
                            l1).fetch([req])
    diag = ActivationRetriever({t: bind_source(dst, rec.capture_manifest_id, verification=cver, manifest=w.mans[t],
                                               strict=False)}, l1, mode="diagnostic")
    res = diag.fetch([req])
    assert res.x is None and any(v.startswith("corrupt") for v in res.status.values())
    assert shard.exists()                                                     # evidence preserved, never deleted
    good = ActivationRetriever(m7.bindings(w, [t]), l1).fetch([dataclasses.replace(req, storage_record_id=w.vers[
        t].storage_record_id, verification_id=w.vers[t].verification_id)])
    assert good.x is not None                                                 # the original is untouched


# ================================================================================== C: streaming / weighting
def test_c_streaming_weighting_and_normalization(world):
    pop = world.pop("trace_balanced_training", "training")
    obs = m7.observations_for(world, pop)
    n = {}
    for o in obs.observations:
        n[o.trace_id] = n.get(o.trace_id, 0) + 1
    assert max(n.values()) >= 2 * min(n.values()), n                     # substantially different counts
    rep = m7.representation(world, [1])
    view = _view(obs, rep, ordering=Ord.permutation(3))
    table = _weights(view, obs)
    per_trace = {}
    for o in obs.observations:
        per_trace[o.trace_id] = per_trace.get(o.trace_id, 0.0) + table.weight(o.observation_id)
    assert all(v == pytest.approx(1.0) for v in per_trace.values())        # each trace has total influence 1
    keys_by_bs, objectives, arts = {}, {}, {}
    for bs in (1, 3, 7, len(obs.observations)):
        ret = ActivationRetriever(m7.bindings(world), rep, max_cache_bytes=4096)
        st = S.stream_view(view, obs, ret, batch_size=bs, weights=table)
        acc = W.ObjectiveAccumulator(table)
        keys = []
        for b in st.batches():
            acc.add(b.keys, b.x.double().reshape(len(b.keys), -1).pow(2).sum(1).tolist())
            keys += b.keys
        keys_by_bs[bs] = keys
        objectives[bs] = acc.value()
        arts[bs] = N.fit_normalization(S.stream_view(view, obs, ActivationRetriever(m7.bindings(world), rep),
                                                     batch_size=bs, weights=table), view=view, obs_set=obs,
                                       kind="standardize", provenance=PROV, safeguard=SAFE)
    assert len({tuple(k) for k in keys_by_bs.values()}) == 1                # deterministic logical delivery
    tr = [obs.by_id()[k].trace_id for k in keys_by_bs[1]]
    assert any(a != b for a, b in zip(tr, tr[1:])) and len(set(tr)) > 1     # traces interleaved
    assert len(set(round(v, 9) for v in objectives.values())) == 1          # objective independent of batching
    for a in arts.values():
        assert a.mean == pytest.approx(arts[1].mean, abs=1e-9) and a.variance == pytest.approx(arts[1].variance,
                                                                                                abs=1e-9)
    # independent small reference: direct fetch + explicit two-pass weighted statistics
    os_ = view_observations(view, obs)
    X = ActivationRetriever(m7.bindings(world), rep).fetch([request_for(o) for o in os_]).x.double().reshape(
        len(os_), -1)
    wv = torch.tensor([table.weight(o.observation_id) for o in os_], dtype=torch.float64)
    mu = (wv[:, None] * X).sum(0) / wv.sum()
    var = (wv[:, None] * (X - mu) ** 2).sum(0) / wv.sum()
    assert torch.allclose(torch.tensor(arts[1].mean, dtype=torch.float64), mu)
    assert torch.allclose(torch.tensor(arts[1].variance, dtype=torch.float64), var)
    ref_obj = float((wv * X.pow(2).sum(1)).sum() / len(per_trace))
    assert objectives[1] == pytest.approx(ref_obj)
    # interrupted consumption and exact resume
    st = S.stream_view(view, obs, ActivationRetriever(m7.bindings(world), rep), batch_size=3, weights=table)
    it = st.batches()
    head = [k for _ in range(2) for k in next(it).keys]
    cp = st.checkpoint()
    it.close()
    st2 = S.stream_view(view, obs, ActivationRetriever(m7.bindings(world), rep), batch_size=3, weights=table)
    assert head + [k for b in st2.batches(resume=cp) for k in b.keys] == keys_by_bs[1]
    with pytest.raises(S.StreamRefused):
        list(S.stream_view(_view(obs, rep, ordering=Ord.permutation(4)), obs,
                           ActivationRetriever(m7.bindings(world), rep), batch_size=3).batches(resume=cp))
    # primary evaluation aggregation metadata (development view, frozen before examination)
    dev = m7.observations_for(world, world.pop("development_validation", "development_validation"))
    dv = _view(dev, rep, W.POSITION_UNIFORM)
    dos = view_observations(dv, dev)
    scores = dict(zip([o.observation_id for o in dos], ActivationRetriever(m7.bindings(world), rep).fetch(
        [request_for(o) for o in dos]).x[:, 0, 0].tolist()))
    spec = W.freeze_evaluation_spec(dv, metric="auroc", aggregation="trace_balanced_global", spec_version="m7-c",
                                    frozen_at=m7.T0, provenance=PROV)
    r = W.evaluate(spec, dv, dos, scores, results_examined_at=m7.T0 + timedelta(minutes=1))
    assert r.included_traces == len({o.trace_id for o in dos}) and r.included_observations == len(dos)
    assert spec.weighting == W.TRACE_BALANCED and r.aggregation == "trace_balanced_global"
    # constant and near-constant dimensions over the SAME frozen membership (synthetic values, virtual source)
    vrep = m7.synthetic_representation(hidden=3)
    step = 0.0078125                                                       # one float32 ulp at 1e5
    vret = m7.VirtualRetriever(vrep, lambda t, p: torch.tensor([[7.0, 1e5 + step * (p % 2), float(p)]]))
    vview = _view(obs, vrep)
    near = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-6)          # fixture floors only
    va = N.fit_normalization(S.stream_view(vview, obs, vret, batch_size=4, weights=_weights(vview, obs)),
                             view=vview, obs_set=obs, kind="standardize", provenance=PROV, safeguard=near)
    assert va.constant_dimensions == [0] and va.variance[0] == 0.0 and va.mean[0] == 7.0
    assert 0 < va.variance[1] and 1 in va.floored_dimensions and 2 not in va.floored_dimensions
    assert va.effective_scale[1] == pytest.approx(1e-6 * va.mean[1])


# ================================================================================== D: contrastive + coordinates
def test_d_contrastive_directions_and_coordinate_mathematics():
    tr = {"A": [(0, 1), (1, 1), (2, 1), (3, 0)], "B": [(0, 0), (1, 1)], "C": [(0, 0), (1, 0), (2, 0)]}
    g = torch.Generator().manual_seed(1)
    vals = {}
    for name, items in tr.items():
        for p, y in items:
            vals[("rtrace_" + m7._hex(name), p)] = (torch.randn(2, generator=g) * torch.tensor([2.0, 10.0]) +
                                                    torch.tensor([1.0, 3.0]) + y * torch.tensor([1.0, -4.0]))
    obs = m7.synthetic_observation_set(tr, tag="d")
    rep = m7.synthetic_representation(hidden=2)
    src = lambda: m7.VirtualRetriever(rep, lambda t, p: vals[(t, p)].float().reshape(1, 2))
    raw_view = _view(obs, rep)
    table = _weights(raw_view, obs)
    art = N.fit_normalization(S.stream_view(raw_view, obs, src(), batch_size=3, weights=table), view=raw_view,
                              obs_set=obs, kind="standardize", provenance=PROV, safeguard=SAFE)
    # original-space contrast
    pop_x = K.build_contrastive_population(raw_view, obs, provenance=PROV)
    d_x = K.contrastive_direction(pop_x, obs, S.stream_view(raw_view, obs, src(), batch_size=2))
    by = obs.by_id()
    wc = K.within_class_weights(pop_x, obs)
    for ids, mean in ((pop_x.positive_ids, d_x.positive_mean), (pop_x.negative_ids, d_x.negative_mean)):
        ref = sum(wc[i] * vals[(by[i].trace_id, by[i].generated_position)].double() for i in ids) / \
            sum(wc[i] for i in ids)
        assert mean == pytest.approx(ref.tolist())
    assert d_x.vector == pytest.approx([a - b for a, b in zip(d_x.positive_mean, d_x.negative_mean)])  # sign
    bal = K.balance_diagnostics(pop_x, obs, provenance=PROV)
    K.check_reviewable(pop_x, bal, obs)                        # M7.1 (C7)
    assert bal.structural["positive"]["traces"] == 2 and bal.structural["negative"]["traces"] == 3
    # normalized-space contrast, converted back: D d_z == d_x exactly (affine standardization)
    nview = _view(obs, rep, normalization=art)
    pop_z = K.build_contrastive_population(nview, obs, provenance=PROV, normalization=art)
    assert pop_z.contrastive_id != pop_x.contrastive_id and pop_z.positive_ids == pop_x.positive_ids
    d_z = K.contrastive_direction(pop_z, obs, S.stream_view(nview, obs, src(), batch_size=2, normalization=art))
    with pytest.raises(C.CoordinateRefused, match="normalized space"):
        C.contrastive_displacement(d_z, representation=rep)
    back = C.displacement_to_original(d_z.vector, art, representation=rep, provenance=PROV)
    assert back.vector == pytest.approx(d_x.vector, rel=1e-9)
    assert C.contrastive_displacement(d_x, representation=rep).vector == pytest.approx(d_x.vector)
    # artificial normalized-space score -> original coefficients and intercept; equal scores on real features
    sz = C.linear_score([0.7, -1.3], 0.2, representation=rep, provenance=PROV, normalization=art)
    sx = C.score_to_original(sz, art)
    X = torch.stack([vals[(o.trace_id, o.generated_position)] for o in obs.observations]).float().reshape(-1, 1, 2)
    Z = N.apply_normalization(X, art, representation_id=rep.representation_id)
    assert C.evaluate_score(sz, Z) == pytest.approx(C.evaluate_score(sx, X), abs=1e-9)
    # the score direction (w_x = D^-1 w_z) and the displacement of the same normalized vector (D w_z) differ
    grad = C.score_gradient_displacement(sx, representation=rep)
    disp = C.displacement_to_original([0.7, -1.3], art, representation=rep, provenance=PROV)
    assert grad.vector != pytest.approx(disp.vector) and grad.kind != disp.kind
    other = N.fit_normalization(S.stream_view(raw_view, obs, src(), batch_size=1, weights=table), view=raw_view,
                                obs_set=obs, kind="mean_center", provenance=PROV)
    with pytest.raises(C.CoordinateRefused, match="incorrect normalization"):
        C.score_to_original(sz, other)
    with pytest.raises(C.CoordinateRefused, match="normalized-space"):
        C.score_gradient_displacement(sz, representation=rep)
    with pytest.raises(R.M7Refused):
        R.require_m7_operation("classifier_training", provenance=PROV)


# ================================================================================== E: temporal + SAE
def test_e_temporal_coverage_and_sae(world, tmp_path):
    pop = world.pop("trace_balanced_training", "training")
    obs = m7.observations_for(world, pop)
    rep = m7.representation(world, [0, 3])
    ret = ActivationRetriever(m7.bindings(world), rep)
    o = max(obs.observations, key=lambda x: x.generated_position)
    a = world.anchors[o.trace_id]
    one = ret.fetch([request_for(o)]).x[0]
    tw = TP.fetch_window(ret, o, TP.WindowSpec(kind="token_window", length=3), a).x
    assert torch.equal(tw[-1], one) and tw.shape == (3, 2, 64)                   # anchor is the last row
    sparse = {world.subs[i].trace_id for i in (1, 4)}                       # fixed-interval anchor sets
    allobs = obs.observations + m7.observations_for(world, world.pop("development_validation",
                                                                     "development_validation")).observations
    so = next(x for x in allobs if x.trace_id in sparse and x.generated_position in
              world.anchors[x.trace_id].anchors.positions()[1:])
    bw = TP.window_positions(so, TP.WindowSpec(kind="boundary_window", length=2), world.anchors[so.trace_id])
    assert bw[-1] == so.generated_position and bw[1] - bw[0] > 1               # consecutive BOUNDARIES, gaps kept
    first = min(obs.observations, key=lambda x: x.generated_position)
    with pytest.raises(TP.WindowUnavailable):
        TP.fetch_window(ret, first, TP.WindowSpec(kind="token_window", length=first.generated_position + 2), a)
    # SAE memberships over the same verified originals, published with their OWN protections
    by = {x.assignment_id: x for x in world.asg}
    train = [s for s in world.subs if s.revised_subject.research_role == "training"]
    layers = [x.layer for x in world.recs[train[0].trace_id].layers]
    frame = [frame_item(s, world.vers[s.trace_id], layers, assignment=by[s.revised_subject.collection_assignment_id])
             for s in train]
    res = build_reservoir(frame, capacity=9, salt="e", layers=layers, provenance=PROV,
                          lifecycle_exposure=world.exposure,
                          definition=mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, layers,
                                                         frame="available_positions"))
    # tiny random-weight traces never terminate naturally: frame items are marked complete for CONSUMPTION only
    core = build_complete_trace_core([dataclasses.replace(f, complete_trace=True) for f in frame], capacity=1,
                                     salt="e", layers=layers, provenance=PROV, lifecycle_exposure=world.exposure,
                                     definition=mf.frame_definition(world.root / "pool",
                                                                    world.env.protocol.protocol_id, layers))
    led = ObligationLedger(tmp_path / "ledger")
    publish_sae_selection(core, directory=tmp_path / "sel", ledger=led, verifications_by_trace=world.vers)
    publish_sae_selection(res, directory=tmp_path / "sel", ledger=led, records_by_trace=world.recs,
                          verifications_by_trace=world.vers)
    core_refs, res_refs = SA.core_references(core, world.recs), SA.reservoir_references(res)
    ov = SA.membership_overlap(core_refs, res_refs)
    with pytest.raises(SA.SaeConsumptionRefused):
        SA.combine_memberships(core_refs, res_refs)
    srep = m7.representation(world, [1])
    cv = SA.sae_view(core, core_refs, srep, provenance=PROV)
    rv = SA.sae_view(res, res_refs, srep, provenance=PROV)
    assert cv.view_id != rv.view_id and cv.sampling_unit != rv.sampling_unit
    xc = torch.cat([b.x for b in SA.sae_stream(cv, core_refs, ActivationRetriever(m7.bindings(world), srep),
                                                source=core, batch_size=4).batches()])     # M7.1 (C5)
    xr = torch.cat([b.x for b in SA.sae_stream(rv, res_refs, ActivationRetriever(m7.bindings(world), srep),
                                                source=res, batch_size=4).batches()])
    shared = {r.key for r in core_refs} & {r.key for r in res_refs}
    ci = {r.key: i for i, r in enumerate(core_refs)}
    for i, r in enumerate(res_refs):                                            # shared physical originals
        if r.key in shared:
            assert torch.equal(xr[i], xc[ci[r.key]])
    assert len(xc) == len(core_refs) and len(xr) == len(res_refs) and ov["shared_coordinates"] == len(shared)
    # read-only coverage planning against the protections actually in the ledger
    before = led.state_digest()
    caps = sorted({r.capture_manifest_id for r in world.recs.values()})
    scope = TP.scope_from_obligations(led, caps)
    sources = {r.capture_manifest_id: TP.coverage_source(r, world.vers[t]) for t, r in world.recs.items()}
    reqs = [TP.requirement_from_core(core, world.recs), TP.requirement_from_reservoir(res),
            TP.requirement_from_observations("p2-anchor-l1", obs, [1]),
            TP.requirement_from_observations("p2-window-l1", obs, [1], window=TP.WindowSpec(kind="token_window",
                                                                                               length=4),
                                             anchor_sets=world.anchors)]
    future = TP.CoverageRequirement(requirement_id="future-unprocessed", kind="single_anchor", layers=[1], items=[
        TP.RequiredItem(item_id="x", trace_id=o.trace_id, capture_manifest_id=o.capture_manifest_id,
                        generated_positions=[o.processed_generated_tokens], prompt_token_count=o.prompt_token_count)])
    rep_cov = TP.plan_coverage(reqs + [future], sources, provenance=PROV, proposed_scope=scope, ledger=led)
    r = {x.requirement_id: x for x in rep_cov.requirements}
    assert r[f"core:{core.core_id}"].outside_scope == 0 and r[f"reservoir:{res.reservoir_id}"].outside_scope == 0
    assert r["future-unprocessed"].by_status["never_captured"] == 1 and r["future-unprocessed"].complete_items == 0
    assert r["p2-window-l1"].unconstructible_items > 0
    assert rep_cov.overlap_coordinates == rep_cov.summed_requirement_coordinates - rep_cov.union_coordinates > 0
    assert rep_cov.ledger_state_before == rep_cov.ledger_state_after == before == led.state_digest()
    assert rep_cov.read_only and rep_cov.additional_logical_bytes is not None   # planning only; nothing stored
    assert sorted(p.name for p in (tmp_path / "sel").iterdir()) == sorted([f"{core.core_id}.json",
                                                                           f"{res.reservoir_id}.json"])


# ================================================================================== F: intervention + compute
def test_f_intervention_and_computational_provenance(world):
    t, m = next(iter(world.mans.items()))
    assert V.activation_state(m).natural
    check_natural_original(m)
    att = m.attempt_id
    P = world.recs[t].prompt_token_count
    ops = [InterventionOperation(application_index=i, operation_id=n, operation_kind="residual_addition", layer=L,
                                 logical_positions=PositionSet.of([P + g])) for i, (n, L, g) in
           enumerate([("add-l1", 1, 4), ("add-l3", 3, 4), ("add-next", 0, 5)])]
    ctx = InterventionCaptureContext(context_id=intervention_context_id(att, ops), attempt_id=att,
                                     execution_kind="intervention", operations=ops, provenance=PROV)
    assert V.check_execution_order(ctx) == ["add-l1", "add-l3", "add-next"]
    pre = m.model_construct(**{**dict(m), "capture_point": "pre_intervention", "intervention_context_id":
                               ctx.context_id, "capture_application_index": 2})
    st = V.activation_state(pre, ctx)
    assert st.prior_operation_ids == ["add-l1", "add-l3"] and not st.natural
    with pytest.raises(RetrievalRefused):
        check_natural_original(pre)                       # never enters natural supervised or SAE populations
    T = lambda **k: V.causal_feasibility(V.TriggerSpec(trigger_id="t", **k), ops[1], prompt_token_count=P)
    assert T(source="online_detector", layer=1, generated_position=4, evaluated="pre_operation").status == \
        "same_forward_earlier_layer"
    assert T(source="online_detector", layer=3, generated_position=4).status == "requires_recomputation"
    assert T(source="online_detector", layer=0, generated_position=5).status == "causally_impossible"
    orc = T(source="offline_oracle", layer=0, generated_position=3)
    onl = T(source="online_detector", layer=0, generated_position=3)
    assert orc.status == onl.status == "later_token" and not orc.deployable_trigger and onl.deployable_trigger
    gen = list(world.by_trace[t].generated_token_ids)
    div = list(gen[:3]) + [gen[3] + 1] + list(gen[4:])
    assert not V.check_comparison("matched_prefix", natural_tokens=gen, intervention_tokens=div,
                                  position=4).established
    assert V.check_comparison("matched_prefix", natural_tokens=gen, intervention_tokens=div, position=2).established
    assert not V.check_comparison("free_running", natural_tokens=gen, intervention_tokens=div,
                                  position=6).matched_counterfactual
    # research vs deployment expenditure from the REAL stored measurements
    adapted = [I.from_compute_measurement(x) for x in world.store.measurements()]
    research = [x for x in adapted if x.scope_kind == "research_development"]
    assert research
    with pytest.raises(I.InstrumentationRefused, match="not deployment overhead"):
        I.deployment_overhead(research[:1])
    meas = lambda k, v, u="seconds", cat="detector_evaluation", q="q": I.Measured(    # M7.2 (R3): quantity
        measurement_key=k, quantity=q, status="measured", value=v, unit=u, category=cat, scope="s",
        aggregation_basis="population_total",                                        # M7.3 (F1)
        method="perf_counter" if u == "seconds" else "counter", device_kind="cpu")
    cond = lambda c, lat, tok, wl: I.ConditionMeasurement(condition=c, workload=wl, population_id="pop",
                                                          workload_id="wl" if wl == "fixed_workload" else None,  # M7.1
                                                          config_sha256="a" * 64,
                                                          latency=meas(c + "l", lat, q="wall_clock_latency"),
                                                          generated_tokens=meas(c + "t", tok, "tokens",
                                                                                q="generated_tokens"))  # M7.2 (R3)
    fixed = I.overhead(cond("baseline", 1.0, 100.0, "fixed_workload"), cond("detector_only", 1.2, 100.0,
                                                                              "fixed_workload"))
    free = I.overhead(cond("baseline", 1.0, 100.0, "free_running"), cond("detector_plus_intervention", 1.5, 130.0,
                                                                         "free_running"))
    assert fixed["absolute_token_change"].value == 0 and "direct" in fixed["interpretation"]
    assert free["relative_token_change"].value == pytest.approx(0.3) and "behavioural" in free["interpretation"]
    outc = lambda c, k, cost: I.EvaluationOutcome(condition=c, question_ids_sha256="b" * 64, evaluated=20, correct=k,
                                                  cost=meas(c + "c", cost, "gpu_seconds", "model_execution"),
                                                  paired=True, pairing_sha256="c" * 64,   # M7.1 (C10.4)
                                                  cost_basis="population_total")         # M7.2 (R3)
    ce = I.incremental_cost_per_correct(outc("base", 10, 100.0), outc("int", 12, 130.0))
    assert ce.status == "defined" and ce.value == pytest.approx(15.0)
    # scientific production refusal
    for op in ("activation_steering", "sae_training", "final_scientific_evaluation", "pretrained_execution",
               "activation_release_execution"):
        with pytest.raises(R.M7Refused):
            R.require_m7_operation(op, provenance=PROV)
    with pytest.raises(SafetyGateError):
        R.refuse_scientific_export(ce, purpose="cost-effectiveness result")
