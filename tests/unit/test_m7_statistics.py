"""M7-D3/D5/D6/D7/D8 (D-289, D-291..D-294): streaming, trace-balanced weighting and evaluation semantics,
training-only normalization with variance safeguards, contrastive populations and score / displacement coordinate
mathematics. Synthetic observation sets and computed-on-demand synthetic vectors (never model outputs); expected
values are written out by hand."""

from __future__ import annotations

import math
from datetime import timedelta
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.downstream import coordinates as C
from selfcorr.downstream import contrastive as K
from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import streaming as S
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import dataset_view, view_observations
from selfcorr.downstream.representation import concatenate, split_concatenated
from selfcorr.errors import ConfigError, SafetyGateError

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m7_fixtures as m7

    PROV = m7.PROV

SAFE = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9)


def make(traces, values_by_name, *, hidden, role="training", kind="trace_balanced_training", layers=(0,), tag="s"):
    obs = m7.synthetic_observation_set(traces, role=role, kind=kind, tag=tag)
    name_of = {"rtrace_" + m7._hex(n): n for n in traces}
    rep = m7.synthetic_representation(hidden=hidden, layers=layers)
    vals = {}
    for o in obs.observations:
        v = values_by_name[(name_of[o.trace_id], o.generated_position)]
        vals[(o.trace_id, o.generated_position)] = v
    ret = m7.VirtualRetriever(rep, lambda t, p: torch.tensor(vals[(t, p)], dtype=torch.float32).reshape(
        len(layers), hidden))
    return obs, rep, ret


def view_of(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.SEQUENTIAL, normalization=None):
    return dataset_view(obs, rep, weighting=weighting, ordering=ordering, provenance=PROV,
                        normalization=normalization)


def weights(view, obs):
    return W.weights_for(view_observations(view, obs), view.weighting, membership_sha256=view.membership_sha256)


# ===================================================================================== weighting (D5)
@pytest.mark.usefixtures("needs_numpy")
def test_trace_balanced_weights_and_global_objective():
    obs, rep, _ = make({"A": [(0, 1)], "B": [(0, 0), (1, 0), (2, 1)]},
                       {("A", 0): [0.0], ("B", 0): [0.0], ("B", 1): [0.0], ("B", 2): [0.0]}, hidden=1)
    v = view_of(obs, rep)
    t = weights(v, obs)
    ws = sorted(t.weights.values())
    assert ws == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1.0]) and t.denominator == 2.0 and t.traces == 2
    acc = W.ObjectiveAccumulator(t)
    ids = [o.observation_id for o in view_observations(v, obs)]
    acc.add(ids[:2], [1.0, 1.0])
    with pytest.raises(ConfigError, match="incomplete pass"):
        acc.value()
    with pytest.raises(ConfigError, match="twice"):
        acc.add(ids[:1], [1.0])
    acc.add(ids[2:], [1.0, 1.0])
    assert acc.value() == pytest.approx(1.0)                 # each trace contributes total weight 1, T = 2
    acc2 = W.ObjectiveAccumulator(t)                          # batch partitioning never changes the objective
    for i, l in zip(ids, [2.0, 4.0, 6.0, 8.0]):
        acc2.add([i], [l])
    a = {o.observation_id: o.trace_id for o in obs.observations}
    expect = sum(l * (1.0 if a[i] == "rtrace_" + m7._hex("A") else 1 / 3) for i, l in zip(ids, [2., 4., 6., 8.])) / 2
    assert acc2.value() == pytest.approx(expect)
    pu = weights(view_of(obs, rep, W.POSITION_UNIFORM), obs)
    assert set(pu.weights.values()) == {1.0} and pu.denominator == 4.0


def test_unapproved_weightings_and_double_weighting_are_refused():
    for k in W.UNAPPROVED:
        with pytest.raises(W.UnapprovedWeighting):
            W.check_weighting(W.PolicyRef(policy_id=k, policy_version="v0", provisional=True))
    with pytest.raises(SafetyGateError):
        W.effective_influence("uniform_trace_then_within_trace", W.TRACE_BALANCED)
    assert "trace" in W.effective_influence("full_pass", W.TRACE_BALANCED)


@pytest.mark.usefixtures("needs_numpy")
def test_evaluation_aggregations_and_freezing():
    obs, rep, _ = make({"A": [(0, 1), (1, 0)], "B": [(0, 1), (1, 1), (2, 0), (3, 0)], "C": [(0, 0)]},
                       {k: [0.0] for k in [("A", 0), ("A", 1), ("B", 0), ("B", 1), ("B", 2), ("B", 3), ("C", 0)]},
                       hidden=1, role="development_validation", kind="development_validation")
    v = view_of(obs, rep, W.POSITION_UNIFORM)
    os_ = view_observations(v, obs)
    sc = {o.observation_id: float(o.label) for o in os_}        # perfect separation
    t0 = m7.T0
    spec = W.freeze_evaluation_spec(v, metric="auroc", aggregation="mean_of_trace_metrics", spec_version="t",
                                    frozen_at=t0, provenance=PROV)
    r = W.evaluate(spec, v, os_, sc, results_examined_at=t0 + timedelta(hours=1))
    assert r.value == 1.0 and r.undefined_traces == ["rtrace_" + m7._hex("C")]        # listed, never zeroed
    g = W.evaluate(W.freeze_evaluation_spec(v, metric="auroc", aggregation="trace_balanced_global", spec_version="t",
                                            frozen_at=t0, provenance=PROV), v, os_, sc,
                   results_examined_at=t0 + timedelta(hours=1))
    assert g.value == 1.0
    with pytest.raises(SafetyGateError, match="before results"):
        W.evaluate(spec, v, os_, sc, results_examined_at=t0 - timedelta(seconds=1))
    with pytest.raises(ConfigError, match="exactly"):
        W.evaluate(spec, v, os_, dict(list(sc.items())[1:]), results_examined_at=t0 + timedelta(hours=1))
    fin, rep2, _ = make({"A": [(0, 1)]}, {("A", 0): [0.0]}, hidden=1, role="natural_final_evaluation",
                        kind="natural_final_evaluation", tag="fin")
    fv = view_of(fin, rep2, W.POSITION_UNIFORM)
    fspec = W.freeze_evaluation_spec(fv, metric="auroc", aggregation="position_balanced", spec_version="t",
                                     frozen_at=t0, provenance=PROV)
    with pytest.raises(SafetyGateError):
        W.evaluate(fspec, fv, view_observations(fv, fin), {o.observation_id: 0.0 for o in fin.observations},
                   results_examined_at=t0 + timedelta(hours=1))


# ===================================================================================== streaming (D3)
def _stream(obs, rep, ret, bs=2, ordering=Ord.SEQUENTIAL, **kw):
    v = view_of(obs, rep, ordering=ordering)
    return v, S.stream_view(v, obs, ret, batch_size=bs, weights=weights(v, obs), **kw)


def _ten():
    tr = {f"T{i}": [(p, p % 2) for p in range(i + 1)] for i in range(4)}
    vals = {(n, p): [float(i * 10 + p)] for i, n in enumerate(tr) for p, _ in tr[n]}
    return tr, vals


@pytest.mark.usefixtures("needs_torch")
def test_deterministic_ordering_resume_and_identity():
    tr, vals = _ten()
    obs, rep, ret = make(tr, vals, hidden=1)
    _v, a = _stream(obs, rep, ret, ordering=Ord.permutation(5))
    _v, b = _stream(obs, rep, m7.VirtualRetriever(rep, ret.value), ordering=Ord.permutation(5))
    ka = [k for x in a.batches() for k in x.keys]
    kb = [k for x in b.batches() for k in x.keys]
    assert ka == kb and sorted(ka) == sorted(o.observation_id for o in obs.observations)
    _v, c = _stream(obs, rep, m7.VirtualRetriever(rep, ret.value), ordering=Ord.permutation(6))
    assert [k for x in c.batches() for k in x.keys] != ka
    assert a.require_complete().status == "complete"
    # interruption and exact resumption
    _v, d = _stream(obs, rep, m7.VirtualRetriever(rep, ret.value), ordering=Ord.permutation(5))
    it = d.batches()
    first = [next(it), next(it)]
    cp = d.checkpoint()
    it.close()
    with pytest.raises(S.StreamRefused):
        d.require_complete()
    _v, e = _stream(obs, rep, m7.VirtualRetriever(rep, ret.value), ordering=Ord.permutation(5))
    rest = list(e.batches(resume=cp))
    assert [k for x in first for k in x.keys] + [k for x in rest for k in x.keys] == ka
    assert e.require_complete().delivered == len(ka)
    # a checkpoint is never inherited by a changed stream
    _v, f = _stream(obs, rep, m7.VirtualRetriever(rep, ret.value), bs=3, ordering=Ord.permutation(5))
    with pytest.raises(S.StreamRefused, match="another stream identity"):
        list(f.batches(resume=cp))
    with pytest.raises(ConfigError):
        Ord.order_ids(["a"], Ord.OrderingSpec(kind="buffer_shuffle", seed=1), population_id="p")


@pytest.mark.usefixtures("needs_torch")
def test_unavailable_reference_fails_the_stream_and_payload_bound():
    tr, vals = _ten()
    obs, rep, ret = make(tr, vals, hidden=1)
    o = obs.observations[3]
    bad = m7.VirtualRetriever(rep, ret.value, unavailable=[(o.trace_id, o.generated_position)])
    _v, s = _stream(obs, rep, bad)
    with pytest.raises(Exception):
        list(s.batches())
    c = s.completion()
    assert c.status == "failed" and c.delivered < c.total and c.error
    with pytest.raises(S.StreamRefused):
        s.require_complete()
    with pytest.raises(ConfigError, match="declared bound"):
        _stream(obs, rep, ret, bs=8, max_batch_payload_bytes=8 * 4 - 1)


# ===================================================================================== normalization (D6)
@pytest.mark.usefixtures("needs_torch")
def test_trace_balanced_standardization_and_safeguards():
    # dim0: constant (zero); dim1: near-constant at a large offset (float32-representable step 0.125 at 1e6);
    # dim2: ordinary. Fixture floors: absolute 1e-6, relative 1e-6 (never production values).
    near = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-6)
    tr = {"A": [(0, 1)], "B": [(0, 0), (1, 0), (2, 1)]}
    vals = {("A", 0): [0.0, 1e6, 0.0], ("B", 0): [0.0, 1e6, 3.0], ("B", 1): [0.0, 1e6 + 0.125, 3.0],
            ("B", 2): [0.0, 1e6, 3.0]}
    assert float(torch.tensor(1e6 + 0.125, dtype=torch.float32)) != 1e6          # genuinely not constant
    obs, rep, ret = make(tr, vals, hidden=3)
    v, s = _stream(obs, rep, ret, bs=3)
    art = N.fit_normalization(s, view=v, obs_set=obs, kind="standardize", provenance=PROV, safeguard=near)
    assert art.mean[2] == pytest.approx(1.5)                 # mean of trace means (0 and 3), not 2.25
    assert art.variance[2] == pytest.approx(2.25)
    assert art.mean[0] == 0.0 and art.variance[0] == 0.0 and 0 in art.constant_dimensions
    assert 0 in art.floored_dimensions and art.effective_scale[0] == near.absolute_floor   # never divided by zero
    w = [1.0, 1 / 3, 1 / 3, 1 / 3]                                    # trace-balanced weights, sum 2
    x1 = [1e6, 1e6, 1e6 + 0.125, 1e6]
    mu1 = sum(a * b for a, b in zip(w, x1)) / 2
    var1 = sum(a * (b - mu1) ** 2 for a, b in zip(w, x1)) / 2
    assert art.mean[1] == pytest.approx(mu1, abs=1e-9) and art.variance[1] == pytest.approx(var1, rel=1e-9)
    assert 1 not in art.constant_dimensions and 1 in art.floored_dimensions      # sd ~0.047 < floor ~1.0
    assert art.effective_scale[1] == pytest.approx(near.relative_floor * mu1)
    assert 2 not in art.floored_dimensions and art.effective_scale[2] == pytest.approx(1.5)
    z = N.apply_normalization(torch.tensor([[[0.0, 1e6, 1.5]]]), art, representation_id=rep.representation_id)
    assert z.dtype == torch.float64 and torch.isfinite(z).all() and abs(float(z[0, 0, 2])) < 1e-12
    assert float(z[0, 0, 0]) == 0.0
    coarse = N.fit_normalization(_stream(obs, rep, m7.VirtualRetriever(rep, ret.value), bs=3)[1], view=v,
                                 obs_set=obs, kind="standardize", provenance=PROV, safeguard=SAFE)
    assert 1 not in coarse.floored_dimensions                 # floor 1e-3 < sd: the policy decides, not a default
    # batch partitioning does not change the statistics
    _v, s1 = _stream(obs, rep, m7.VirtualRetriever(rep, ret.value), bs=1)
    art1 = N.fit_normalization(s1, view=v, obs_set=obs, kind="standardize", provenance=PROV, safeguard=near)
    assert art1.mean == pytest.approx(art.mean) and art1.variance == pytest.approx(art.variance, abs=1e-12)
    assert art1.normalization_id != art.normalization_id     # the stream identity (batch size) is recorded
    with pytest.raises(ConfigError, match="SafeguardPolicy"):
        N.fit_normalization(_stream(obs, rep, m7.VirtualRetriever(rep, ret.value))[1], view=v, obs_set=obs,
                            kind="standardize", provenance=PROV)
    with pytest.raises(N.NormalizationRefused, match="another representation"):
        N.apply_normalization(torch.zeros(1, 1, 3), art, representation_id="drep_" + "0" * 24)
    mc = N.fit_normalization(_stream(obs, rep, m7.VirtualRetriever(rep, ret.value))[1], view=v, obs_set=obs,
                             kind="mean_center", provenance=PROV)
    assert set(mc.effective_scale) == {1.0}


@pytest.mark.usefixtures("needs_torch")
def test_large_offset_moments_are_stable_and_mergeable():
    g = torch.Generator().manual_seed(0)
    x = (1e6 + torch.randn(1000, 4, generator=g, dtype=torch.float64))
    w = torch.rand(1000, generator=g, dtype=torch.float64) + 0.1
    whole = N.WeightedMoments(4)
    whole.update(x, w)
    parts = [N.WeightedMoments(4) for _ in range(3)]
    for k, (a, b) in enumerate([(0, 7), (7, 500), (500, 1000)]):
        parts[k].update(x[a:b], w[a:b])
    parts[0].merge(parts[1])
    parts[0].merge(parts[2])
    mu = (w[:, None] * x).sum(0) / w.sum()
    var = (w[:, None] * (x - mu) ** 2).sum(0) / w.sum()
    assert torch.allclose(whole.mean, mu) and torch.allclose(parts[0].mean, mu)
    assert torch.allclose(whole.variance(), var, rtol=1e-9) and torch.allclose(parts[0].variance(), var, rtol=1e-9)
    with pytest.raises(N.NormalizationRefused):
        N.WeightedMoments(1).update(torch.tensor([[float("nan")]]), torch.tensor([1.0]))
    with pytest.raises(N.NormalizationRefused):
        N.WeightedMoments(1).update(torch.tensor([[1.0]]), torch.tensor([0.0]))


@pytest.mark.usefixtures("needs_torch")
def test_normalization_is_never_fitted_outside_training():
    for role, kind in (("development_validation", "development_validation"),
                       ("natural_calibration", "natural_calibration"),
                       ("natural_final_evaluation", "natural_final_evaluation")):
        obs, rep, ret = make({"A": [(0, 1), (1, 0)]}, {("A", 0): [1.0], ("A", 1): [2.0]}, hidden=1, role=role,
                             kind=kind, tag=role)
        v = view_of(obs, rep, W.POSITION_UNIFORM)
        s = S.stream_view(v, obs, ret, batch_size=2, weights=weights(v, obs))
        with pytest.raises(N.NormalizationRefused, match="training views only"):
            N.fit_normalization(s, view=v, obs_set=obs, kind="standardize", provenance=PROV, safeguard=SAFE)
    # M7.1 (C1): a training-kind set carrying a non-training role is now refused when the observation set is built
    with pytest.raises(ValueError, match="research roles"):
        make({"A": [(0, 1)]}, {("A", 0): [1.0]}, hidden=1, role="development_validation", tag="mixed")


# ===================================================================================== coordinates (D8)
def _sigma_2_10():
    """A training view whose 2-d statistics are exactly mu = (1, 3), sigma = (2, 10)."""
    vals = {("A", 0): [-1.0, -7.0], ("A", 1): [3.0, 13.0]}
    obs, rep, ret = make({"A": [(0, 0), (1, 1)]}, vals, hidden=2, tag="sigma")
    v, s = _stream(obs, rep, ret)
    art = N.fit_normalization(s, view=v, obs_set=obs, kind="standardize", provenance=PROV, safeguard=SAFE)
    assert art.mean == [1.0, 3.0] and art.effective_scale == [2.0, 10.0]
    return obs, rep, art


@pytest.mark.usefixtures("needs_torch")
def test_score_conversion_numerical_example():
    _obs, rep, art = _sigma_2_10()
    sz = C.linear_score([1.0, 1.0], 0.5, representation=rep, provenance=PROV, normalization=art)
    sx = C.score_to_original(sz, art)
    assert sx.coefficients == pytest.approx([0.5, 0.1])
    assert sx.intercept == pytest.approx(0.5 - (0.5 * 1 + 0.1 * 3))
    x = torch.tensor([[[4.0, -2.0]], [[1.0, 3.0]]])
    z = N.apply_normalization(x, art, representation_id=rep.representation_id)
    assert C.evaluate_score(sz, z) == pytest.approx(C.evaluate_score(sx, x))
    with pytest.raises(C.CoordinateRefused, match="normalized-space coefficients"):
        C.score_gradient_displacement(sz, representation=rep)
    g = C.score_gradient_displacement(sx, representation=rep)
    assert g.vector == pytest.approx([0.5, 0.1])
    wrong = art.model_copy(update={"normalization_id": "dnorm_" + "0" * 24})
    with pytest.raises(C.CoordinateRefused, match="incorrect normalization"):
        C.score_to_original(sz, wrong)
    A = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
    c = torch.tensor([1.0, -1.0], dtype=torch.float64)
    wz = torch.tensor([1.0, 2.0], dtype=torch.float64)
    wx, bx = C.affine_score_conversion(A, c, wz, 0.25)
    xx = torch.tensor([0.3, -0.7], dtype=torch.float64)
    assert float(wx @ xx + bx) == pytest.approx(float(wz @ (A @ xx + c) + 0.25))


@pytest.mark.usefixtures("needs_torch")
def test_displacement_conversion_controls_and_ablation():
    _obs, rep, art = _sigma_2_10()
    d = C.displacement_to_original([1.0, 1.0], art, representation=rep, provenance=PROV)
    assert d.vector == pytest.approx([2.0, 10.0])               # delta_x = D delta_z, not D^-1
    assert d.vector != pytest.approx(C.score_to_original(
        C.linear_score([1.0, 1.0], 0.0, representation=rep, provenance=PROV, normalization=art), art).coefficients)
    r1 = C.random_control(d, seed=3, representation=rep)
    r2 = C.random_control(d, seed=3, representation=rep)
    assert r1.vector == r2.vector and math.isclose(r1.l2_norm, d.l2_norm) and r1.reference_id == d.displacement_id
    assert C.random_control(d, seed=4, representation=rep).vector != r1.vector
    op = C.opposite_control(d, representation=rep)
    assert op.vector == pytest.approx([-2.0, -10.0]) and op.sign == -1
    x = torch.tensor([[1.0, 5.0]])
    ab = C.directional_ablation(x, d)
    u = torch.tensor(d.vector, dtype=torch.float64) / d.l2_norm
    assert float(ab[0] @ u) == pytest.approx(0.0, abs=1e-12)
    assert not torch.allclose(ab, x.double() - torch.tensor(d.vector, dtype=torch.float64))
    with pytest.raises(C.CoordinateRefused, match="zero-norm"):
        C.displacement_to_original([0.0, 0.0], art, representation=rep, provenance=PROV)
    with pytest.raises(C.CoordinateRefused, match="not a residual-stream displacement"):
        C.sae_decoder_displacement([1.0, 0.0], object_kind="encoder_direction", representation=rep,
                                   provenance=PROV, source_artifact_id="x")
    assert C.sae_decoder_displacement([1.0, 0.0], object_kind="decoder_vector", representation=rep,
                                      provenance=PROV, source_artifact_id="x").kind == "sae_decoder_vector"
    stack = m7.synthetic_representation(hidden=2, layers=(0, 2))
    with pytest.raises(C.CoordinateRefused, match="combined-layer"):
        C.sae_decoder_displacement([1.0, 0.0, 0.0, 1.0], object_kind="decoder_vector", representation=stack,
                                   provenance=PROV, source_artifact_id="x")


@pytest.mark.usefixtures("needs_torch")
def test_combined_layer_order_is_explicit():
    stack = m7.synthetic_representation(hidden=2, layers=(2, 0))
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    f = concatenate(x, stack)
    assert f.tolist() == [[1.0, 2.0, 3.0, 4.0]]
    parts = split_concatenated(f[0], stack)
    assert {k: v.tolist() for k, v in parts.items()} == {2: [1.0, 2.0], 0: [3.0, 4.0]}
    with pytest.raises(ValueError):
        m7.synthetic_representation(hidden=2, layers=(0, 0))


# ===================================================================================== contrastive (D7)
@pytest.mark.usefixtures("needs_torch")
def test_within_class_trace_balanced_direction_and_diagnostics():
    tr = {"A": [(0, 1), (1, 1), (2, 1), (3, 0)], "B": [(0, 1), (1, 0)]}
    vals = {("A", 0): [10.0], ("A", 1): [10.0], ("A", 2): [10.0], ("A", 3): [0.0], ("B", 0): [2.0], ("B", 1): [4.0]}
    obs, rep, ret = make(tr, vals, hidden=1, tag="ctr")
    v = view_of(obs, rep)
    pop = K.build_contrastive_population(v, obs, provenance=PROV)
    assert pop.counts == {"positives": 4, "negatives": 2, "positive_traces": 2, "negative_traces": 2}
    s = S.stream_view(v, obs, ret, batch_size=2)
    d = K.contrastive_direction(pop, obs, s)
    assert d.positive_mean == [6.0] and d.negative_mean == [2.0] and d.vector == [4.0]    # trace A not dominant
    bal = K.balance_diagnostics(pop, obs, provenance=PROV)
    K.check_reviewable(pop, bal, obs)                          # M7.1 (C7): recomputed against the observation set
    with pytest.raises(K.ContrastiveRefused):
        K.check_reviewable(pop, None, obs)
    tl = next(c for c in bal.covariates if c.name == "trajectory_length")
    assert tl.availability == "retrospective"
    with pytest.raises(K.ContrastiveRefused, match="retrospective"):
        K.build_contrastive_population(v, obs, provenance=PROV, matched_ids=[],
                                       matching_policy=W.PolicyRef(policy_id="m", policy_version="1",
                                                                   provisional=True,
                                                                   params={"criteria": ["trajectory_length"]}))
    one, rep1, _r = make({"A": [(0, 1)]}, {("A", 0): [1.0]}, hidden=1, tag="one")
    with pytest.raises(K.ContrastiveRefused, match="empty class"):
        K.build_contrastive_population(view_of(one, rep1), one, provenance=PROV)
    dev, rep2, _r = make(tr, vals, hidden=1, role="development_validation", kind="development_validation",
                         tag="cdev")
    with pytest.raises(K.ContrastiveRefused, match="training views only"):
        K.build_contrastive_population(view_of(dev, rep2, W.POSITION_UNIFORM), dev, provenance=PROV)
    tampered = d.model_dump()
    tampered["vector"] = [5.0]
    with pytest.raises(ValueError, match="derived from the content"):
        K.ContrastiveDirection(**tampered)
    same, rep3, ret3 = make({"A": [(0, 1), (1, 0)]}, {("A", 0): [1.0], ("A", 1): [1.0]}, hidden=1, tag="zero")
    v3 = view_of(same, rep3)
    with pytest.raises(K.ContrastiveRefused, match="zero"):
        K.contrastive_direction(K.build_contrastive_population(v3, same, provenance=PROV), same,
                                S.stream_view(v3, same, ret3, batch_size=2))
