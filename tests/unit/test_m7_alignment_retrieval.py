"""M7-D1/D2 (D-287, D-288): observation identity and verified original-coordinate retrieval on REAL M5 artifacts
(random-weight tiny CPU model, original capture during batched generation with left padding, M5 storage, M6
verification checkpoints, eligibility and populations).

Independent references: the expected vectors come from the TEST'S OWN forward hooks on the decoder blocks of a
separately built copy of the same tiny model, run cache-free over ``prompt + generated[:processed]`` with no padding;
the expected index is computed here by plain list arithmetic, never by a production coordinate helper. fp32 tolerance
``ATOL`` is a tiny-CPU fixture tolerance (cached batched decode vs cache-free recompute), not a production tolerance.
"""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.store import LocalActivationStore
from selfcorr.activations.store.copying import verified_copy
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.streaming_verify import verify_surviving_copy
from selfcorr.activations.store.subset import positions_scope, subset_copy
from selfcorr.config.registry import Registry
from selfcorr.contracts.positions import PositionSet
from selfcorr.downstream.observations import ObservationRefused, ScientificObservation, common_layer_coverage
from selfcorr.downstream.retrieval import (ActivationRetriever, RetrievalRefused, RetrievalRequest,
                                           StrictRetrievalRefused, bind_source, request_for)
from selfcorr.generation.models import build_tiny_model, tiny_tokenizer
from selfcorr.testing import m7_fixtures as m7

ATOL = 1e-5


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tok = tiny_tokenizer()
    return m7.real_world(tmp_path_factory.mktemp("m7align"), tok)


@pytest.fixture(scope="module")
def reference(world):
    """Independent hooks on a separately built model: trace -> (ids, {layer: [seq, hidden] block outputs}, logits)."""
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), world.tok)
    out = {}
    for t, s in world.by_trace.items():
        ids = list(s.prompt_token_ids) + list(s.generated_token_ids[:s.processed_generated_tokens])
        got, hooks = {}, []
        for L, block in enumerate(model.model.layers):
            def hook(_m, _i, o, L=L):
                got[L] = (o[0] if isinstance(o, tuple) else o)[0].detach().clone()
            hooks.append(block.register_forward_hook(hook))
        try:
            with torch.inference_mode():
                res = model(input_ids=torch.tensor([ids]), use_cache=False, output_hidden_states=True)
        finally:
            for h in hooks:
                h.remove()
        out[t] = (ids, got, res.logits[0].clone(), [h[0].clone() for h in res.hidden_states], model)
    return out


@pytest.fixture(scope="module")
def train(world):
    pop = world.pop("trace_balanced_training", "training")
    return pop, m7.observations_for(world, pop)


def _ret(world, layers, **kw):
    return ActivationRetriever(m7.bindings(world), m7.representation(world, layers), **kw)


def test_observation_identity_is_layer_independent_and_coordinates_are_explicit(world, train):
    pop, obs = train
    assert obs.counts["positives"] > 0 and obs.counts["negatives"] > 0
    assert obs.counts["population_members"] == len(pop.members)
    for o in obs.observations:
        s = world.by_trace[o.trace_id]
        assert o.prompt_token_count == len(s.prompt_token_ids)
        assert o.full_sequence_position == len(s.prompt_token_ids) + o.generated_position
        assert o.generated_position < s.processed_generated_tokens
        assert o.verification_id == world.vers[o.trace_id].verification_id
    # one observation serves every layer: the representations differ, the observation ids do not
    ids = [o.observation_id for o in obs.observations]
    r1, r3 = m7.representation(world, [1]), m7.representation(world, [3])
    assert r1.representation_id != r3.representation_id
    assert ids == [o.observation_id for o in m7.observations_for(world, pop).observations]
    # leakage: the observation's feature path exposes no label; uncertain anchors stay excluded, never relabelled
    assert set(obs.exclusions) <= {"uncertain", "censored", "ineligible", "unresolved", "activation_unavailable"} | {
        k for k in obs.exclusions if k.startswith("activation_unavailable:")}
    meta = obs.metadata[0]
    assert meta.get("trajectory_length").availability == "retrospective"
    assert meta.get("prefix_position").availability == "prefix"
    assert meta.get("difficulty").availability == "unavailable" and meta.get("difficulty").value is None


def test_single_and_multi_layer_values_equal_independent_hooks_at_exact_offsets(world, train, reference):
    _pop, obs = train
    dev = m7.observations_for(world, world.pop("development_validation", "development_validation"))
    os_ = obs.observations + dev.observations                          # both prompt lengths of the padded batch
    res = _ret(world, [0, 1, 2, 3]).fetch([request_for(o) for o in os_])
    assert res.x.shape == (len(os_), 4, 64) and res.x.dtype == torch.float32
    prompts = set()
    for i, o in enumerate(os_):
        ids, hooks, *_ = reference[o.trace_id]
        P = len(world.by_trace[o.trace_id].prompt_token_ids)
        prompts.add(P)
        idx = P + o.generated_position                                  # independent arithmetic
        assert ids[idx] == world.by_trace[o.trace_id].generated_token_ids[o.generated_position]
        for L in range(4):
            assert torch.allclose(res.x[i, L], hooks[L][idx], atol=ATOL)
            if idx - 1 >= 0:
                assert not torch.allclose(res.x[i, L], hooks[L][idx - 1], atol=1e-3)        # off-by-one below
            if idx + 1 < len(ids):
                assert not torch.allclose(res.x[i, L], hooks[L][idx + 1], atol=1e-3)        # off-by-one above
            if L:
                assert not torch.allclose(res.x[i, L], hooks[L - 1][idx], atol=1e-3)        # incorrect layer
    assert len(prompts) > 1, "fixture assumption: variable prompt lengths (left padding in the batch)"
    assert len({len(s.prompt_token_ids) for s in world.subs}) > 1


def test_state_predicts_the_next_token_and_last_layer_is_pre_final_norm(world, train, reference):
    _pop, obs = train
    res = _ret(world, [3]).fetch([request_for(o) for o in obs.observations])
    for i, o in enumerate(obs.observations):
        ids, hooks, logits, hidden, model = reference[o.trace_id]
        idx = len(world.by_trace[o.trace_id].prompt_token_ids) + o.generated_position
        x = res.x[i, 0]
        assert not torch.allclose(x, hidden[-1][idx], atol=1e-3), "post-final-norm state retrieved"
        with torch.inference_mode():
            lg = model.lm_head(model.model.norm(x[None]))[0]
        assert torch.allclose(lg, logits[idx], atol=1e-4)               # logits for generated token p + 1
        assert not torch.allclose(lg, logits[idx - 1], atol=1e-3)       # not the state that predicted token p


def test_off_by_one_prompt_and_generated_positions_are_refused(world, train):
    _pop, obs = train
    o = obs.observations[0]
    with pytest.raises(ValueError, match="prompt_token_count \\+ generated_position"):
        ScientificObservation(**{**o.model_dump(), "full_sequence_position": o.full_sequence_position + 1})
    ret = _ret(world, [1])
    bad = RetrievalRequest(**{**request_for(o).__dict__, "prompt_token_count": o.prompt_token_count - 1})
    with pytest.raises(RetrievalRefused, match="shifted coordinates"):
        ret.fetch([bad])
    s = world.by_trace[o.trace_id]
    n = s.processed_generated_tokens
    assert s.generation_length > n or s.termination == "max_new_tokens"
    term = RetrievalRequest(**{**request_for(o).__dict__, "generated_position": n, "key": "terminal"})
    with pytest.raises(StrictRetrievalRefused) as e:                    # emitted-but-unprocessed / beyond trajectory
        ret.fetch([term])
    assert "not_processed" in next(iter(e.value.status.values()))
    neg = RetrievalRequest(**{**request_for(o).__dict__, "generated_position": -1, "key": "prompt"})
    with pytest.raises(StrictRetrievalRefused):
        ret.fetch([neg])


def test_incorrect_trace_artifact_checkpoint_and_capture_point_are_refused(world, train):
    _pop, obs = train
    o = obs.observations[0]
    other = next(t for t in world.recs if t != o.trace_id)
    ret = _ret(world, [1])
    swapped = RetrievalRequest(**{**request_for(o).__dict__, "trace_id": other})
    with pytest.raises(RetrievalRefused, match="another capture or storage artifact"):
        ret.fetch([swapped])
    stale = RetrievalRequest(**{**request_for(o).__dict__, "verification_id": "cverif_" + "1" * 24})
    with pytest.raises(RetrievalRefused, match="bound to verification"):
        ret.fetch([stale])
    rec = world.recs[o.trace_id]
    with pytest.raises(RetrievalRefused, match="another"):
        bind_source(world.act, rec.capture_manifest_id, verification=world.vers[other],
                    manifest=world.mans[o.trace_id])
    with pytest.raises(RetrievalRefused, match="capture"):
        bind_source(world.act, rec.capture_manifest_id, verification=world.vers[o.trace_id],
                    manifest=world.mans[other])
    # an intervention-state manifest is never natural (checked before any binding)
    m = world.mans[o.trace_id]
    post = m.model_construct(**{**dict(m), "capture_point": "post_intervention"})
    from selfcorr.downstream.retrieval import check_natural_original
    with pytest.raises(RetrievalRefused, match="not a natural activation"):
        check_natural_original(post)
    syn = m7.mf.Availability(o.trace_id, {}).verification()        # a synthetic checkpoint never authorizes a read
    with pytest.raises(RetrievalRefused):
        bind_source(world.act, rec.capture_manifest_id, verification=syn, manifest=m)


def test_retained_subset_reads_only_its_scope_and_unlinked_subset_is_refused(world, train, tmp_path):
    _pop, obs = train
    o = obs.observations[0]
    rec = world.recs[o.trace_id]
    P = rec.prompt_token_count
    sub = LocalActivationStore(tmp_path / "subset", create=True, role="retention_subset", failure_domain="disk-C")
    keep = PositionSet.of([P + o.generated_position])
    subset_copy(world.act, sub, rec.capture_manifest_id, positions_scope([1, 3], keep), provenance=m7.PROV,
                verified_by="m7")
    srec = ActivationReader(sub, strict=True).record(rec.capture_manifest_id)
    sv = verify_surviving_copy(sub, rec.capture_manifest_id, verified_by="m7", expected=srec, source_store=world.act)
    b = bind_source(sub, rec.capture_manifest_id, verification=sv, manifest=world.mans[o.trace_id])
    rep = m7.representation(world, [1, 3])
    req = RetrievalRequest(**{**request_for(o).__dict__, "storage_record_id": srec.storage_record_id,
                              "verification_id": sv.verification_id})
    got = ActivationRetriever({o.trace_id: b}, rep).fetch([req]).x
    full = _ret(world, [1, 3]).fetch([request_for(o)]).x
    assert torch.equal(got, full)                                         # bit-identical native values
    other = RetrievalRequest(**{**req.__dict__, "generated_position": o.generated_position + 1, "key": "outside"})
    diag = ActivationRetriever({o.trace_id: b}, rep, mode="diagnostic").fetch([req, other])
    assert diag.x is None and set(diag.status) == {("outside", 1), ("outside", 3)}
    assert (o.observation_id, 1) in diag.partial
    with pytest.raises(StrictRetrievalRefused):
        ActivationRetriever({o.trace_id: b}, m7.representation(world, [0])).fetch([req])
    unlinked = verify_surviving_copy(sub, rec.capture_manifest_id, verified_by="m7")
    with pytest.raises(RetrievalRefused, match="source-linked"):
        bind_source(sub, rec.capture_manifest_id, verification=unlinked, manifest=world.mans[o.trace_id])


def test_corrupt_and_missing_payload_in_a_copied_store_refuse_strict_results(world, train, tmp_path):
    _pop, obs = train
    o = obs.observations[0]
    rec = world.recs[o.trace_id]
    dst = LocalActivationStore(tmp_path / "copy", create=True, role="backup", failure_domain="disk-B")
    verified_copy(world.act, dst, rec.capture_manifest_id, provenance=m7.PROV)
    crec = ActivationReader(dst, strict=True).record(rec.capture_manifest_id)
    cv = verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="m7", expected=rec, source_store=world.act)
    req = RetrievalRequest(**{**request_for(o).__dict__, "storage_record_id": crec.storage_record_id,
                              "verification_id": cv.verification_id})
    rep = m7.representation(world, [0, 1, 2, 3])
    good = ActivationRetriever({o.trace_id: bind_source(dst, rec.capture_manifest_id, verification=cv,
                                                        manifest=world.mans[o.trace_id])}, rep).fetch([req]).x
    assert torch.equal(good, _ret(world, [0, 1, 2, 3]).fetch([request_for(o)]).x)
    idx = ActivationReader(dst, strict=True).index(rec.capture_manifest_id)
    blk = next(b for b in idx.blocks if b.layer == 2 and (rec.prompt_token_count + o.generated_position) in b.positions)
    shard = dst.shard_path(blk.shard_id)
    data = bytearray(shard.read_bytes())
    data[int(blk.locator["offset"]) + 3] ^= 0xFF
    os.chmod(shard, 0o666)
    shard.write_bytes(bytes(data))
    strict = ActivationRetriever({o.trace_id: bind_source(dst, rec.capture_manifest_id, verification=cv,
                                                          manifest=world.mans[o.trace_id])}, rep)
    with pytest.raises(StrictRetrievalRefused) as e:                     # point-in-time checkpoint: read-time check
        strict.fetch([req])
    assert any("corrupt" in v for v in e.value.status.values())
    diag = ActivationRetriever({o.trace_id: bind_source(dst, rec.capture_manifest_id, verification=cv,
                                                        manifest=world.mans[o.trace_id], strict=False)}, rep,
                               mode="diagnostic").fetch([req])
    assert diag.x is None and diag.status[(o.observation_id, 2)].startswith("corrupt")
    assert (o.observation_id, 0) in diag.partial and (o.observation_id, 2) not in diag.partial
    shard.unlink()
    with pytest.raises(Exception):
        strict.fetch([req])
    # the original store is untouched
    assert torch.equal(_ret(world, [2]).fetch([request_for(o)]).x[0, 0], good[0, 2])


def test_matched_layer_coverage_refuses_another_checkpoint(world, train):
    _pop, obs = train
    cv = common_layer_coverage(obs, world.vers, [0, 3], provenance=m7.PROV)
    assert cv.common_ids == [o.observation_id for o in obs.observations] and not cv.excluded
    t = obs.observations[0].trace_id
    other = verify_surviving_copy(world.act, world.recs[t].capture_manifest_id, verified_by="later")
    with pytest.raises(ObservationRefused, match="not the checkpoint"):
        common_layer_coverage(obs, {**world.vers, t: other}, [0], provenance=m7.PROV)
