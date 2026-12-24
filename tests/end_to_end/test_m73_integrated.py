"""M7.3 integrated end-to-end (offline): real M5 storage -> streaming verification checkpoint -> bound retriever ->
several physical blocks -> diagnostic or strict retrieval -> wider computation dtype -> independent payload measurement.

The chain is the random-weight tiny CPU model world of the M7 tests; storage reads and checksum verification are the
real ones. Lifetimes are observed by ``m7_fixtures.PayloadProbe`` around the real reader, outside the implementation.
Nothing here is scientific evidence; production remains NO-GO.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.store.reader import ActivationReader
from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import streaming as S
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import dataset_view, view_observations
from selfcorr.downstream.retrieval import ActivationRetriever, RetrievalRequest, request_for
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.research.eligibility import STREAMING_METHODS
from selfcorr.testing import m7_fixtures as m7

LAYERS, BLOCK_ROWS, BATCH = [0, 2], 2, 8
HIDDEN = 64
ROW = HIDDEN * 4                                                         # one float32 row
BLOCK, NATIVE = BLOCK_ROWS * ROW, BATCH * len(LAYERS) * ROW


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return m7.real_world(tmp_path_factory.mktemp("m73"), tiny_tokenizer(), block_rows=BLOCK_ROWS)


@pytest.fixture(scope="module")
def train(world):
    return m7.observations_for(world, world.pop("trace_balanced_training", "training"))


def _truth(world, obs):
    """Independent reference: the M5 reader's own per-position reads, bypassing the retriever."""
    out = []
    for o in obs:
        rec = world.recs[o.trace_id]
        full = rec.prompt_token_count + o.generated_position
        rd = ActivationReader(world.stores[o.trace_id], strict=True)
        out.append(torch.stack([rd.read(rec.capture_manifest_id, L, [full]).rows[full] for L in LAYERS]))
    return torch.stack(out)


@pytest.mark.parametrize("mode", ["strict", "diagnostic"])
@pytest.mark.parametrize("comp", ["native", "float64"])
@pytest.mark.parametrize("cache", [0, 2 * BLOCK])
def test_real_storage_payload_lifetimes_and_values(world, train, mode, comp, cache):
    obs = list(train.observations[:BATCH])[::-1]                         # logical order is not the physical order
    rep = m7.representation(world, LAYERS, computation_dtype=comp)
    assert rep.hidden_size == HIDDEN and rep.source_dtype == "float32"
    assert all(v.method in STREAMING_METHODS for v in world.vers.values())
    ret = ActivationRetriever(m7.bindings(world), rep, mode=mode, max_cache_bytes=cache)
    with m7.PayloadProbe(ret) as p:
        res = ret.fetch([request_for(o) for o in obs])
    assert len(p.reads) >= 4 and all(not r["unintended"] for r in p.reads)
    assert any(r["cache_owned"] for r in p.reads) == bool(cache)
    truth = _truth(world, obs)
    assert res.keys == [o.observation_id for o in obs] and torch.equal(res.x, truth.to(res.x.dtype))
    assert res.x.dtype == (torch.float64 if comp == "float64" else torch.float32)
    second = 2 * NATIVE if comp == "float64" else (NATIVE if mode == "diagnostic" else 0)
    expected = max(NATIVE + BLOCK, NATIVE + second) + cache              # hand-computed simultaneous payload
    assert p.peak == expected == ret.counters.peak_live_payload_bytes
    bound = S.payload_accounting(rep, BATCH, retriever_mode=mode, max_cache_bytes=cache)["pipeline_peak_bound_bytes"]
    assert bound <= p.peak <= bound + BLOCK
    if mode == "diagnostic":
        for i, o in enumerate(obs):
            for j, L in enumerate(LAYERS):
                row = res.partial[(o.observation_id, L)]
                assert row.dtype == torch.float32 and torch.equal(row, truth[i, j])


def test_real_storage_incomplete_diagnostic_request(world, train):
    obs = list(train.observations[:4])
    rep = m7.representation(world, LAYERS, computation_dtype="float64")
    n = world.recs[obs[0].trace_id].processed_generated_tokens
    bad = RetrievalRequest(**{**request_for(obs[0]).__dict__, "key": "beyond", "generated_position": n})
    ret = ActivationRetriever(m7.bindings(world), rep, mode="diagnostic")
    with m7.PayloadProbe(ret) as p:
        res = ret.fetch([*[request_for(o) for o in obs], bad])
    assert res.x is None and set(res.status) == {("beyond", L) for L in LAYERS}
    truth = _truth(world, obs)
    assert all(torch.equal(res.partial[(o.observation_id, L)], truth[i, j]) for i, o in enumerate(obs)
               for j, L in enumerate(LAYERS))
    assert all(not r["unintended"] for r in p.reads) and p.live_bytes() == 4 * len(LAYERS) * ROW


@pytest.mark.parametrize("normalized", [False, True])
def test_real_diagnostic_stream_stays_within_its_accounting(world, train, normalized):
    rep = m7.representation(world, LAYERS, computation_dtype="float64")

    def view(art=None):
        return dataset_view(train, rep, weighting=W.TRACE_BALANCED, ordering=Ord.permutation(3), provenance=m7.PROV,
                            normalization=art)
    art = None
    if normalized:
        v = view()
        w = W.weights_for(view_observations(v, train), v.weighting, membership_sha256=v.membership_sha256)
        art = N.fit_normalization(S.stream_view(v, train, ActivationRetriever(m7.bindings(world), rep), batch_size=4,
                                                weights=w), view=v, obs_set=train, kind="standardize",
                                  provenance=m7.PROV,
                                  safeguard=N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9))
    got = {}
    for mode in ("strict", "diagnostic"):
        ret = ActivationRetriever(m7.bindings(world), rep, mode=mode)
        st = S.stream_view(view(art), train, ret, batch_size=4, normalization=art,
                           max_batch_payload_bytes=4 * len(LAYERS) * HIDDEN * 8)       # delivered bound unchanged
        rows, extra = {}, 0
        with m7.PayloadProbe(ret) as p:
            for b in st.batches():
                rows.update({k: b.x[i].tolist() for i, k in enumerate(b.keys)})
                del b
            extra = 0 if art is None else 2 * len(LAYERS) * HIDDEN * 8                 # the artifact's mean and scale
            assert p.live_bytes() <= extra                                             # nothing pipeline-owned remains
        assert st.require_complete().delivered == len(train.observations)
        assert all(not r["unintended"] for r in p.reads)
        assert ret.counters.peak_live_payload_bytes <= st.payload["pipeline_peak_bound_bytes"] + BLOCK
        assert p.peak <= st.payload["pipeline_peak_bound_bytes"] + BLOCK + extra
        got[mode] = rows
    assert got["strict"] == got["diagnostic"]
