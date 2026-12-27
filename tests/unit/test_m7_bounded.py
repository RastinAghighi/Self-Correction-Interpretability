"""M7-D3 (D-289) bounded resources: the live activation payload of a stream is bounded by the batch payload plus
the declared block-cache bound plus one decoded block, independent of the population size; consumption never
materializes the corpus."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import streaming as S
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import dataset_view, view_observations
from selfcorr.downstream.retrieval import ActivationRetriever, request_for
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.testing import m7_fixtures as m7


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return m7.real_world(tmp_path_factory.mktemp("m7bound"), tiny_tokenizer(), block_rows=3)


def test_real_retrieval_payload_is_bounded_by_batch_cache_and_one_block(world):
    obs = m7.observations_for(world, world.pop("trace_balanced_training", "training"))
    rep = m7.representation(world, [0, 2])
    width = 4 * 64                                                     # float32 x hidden
    max_block = 3 * width                                              # block_rows rows of one layer
    for cache in (0, 2 * max_block, 64 * max_block):
        for bs in (1, 4):
            ret = ActivationRetriever(m7.bindings(world), rep, max_cache_bytes=cache)
            v = dataset_view(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.permutation(1), provenance=m7.PROV)
            st = S.stream_view(v, obs, ret, batch_size=bs, max_batch_payload_bytes=bs * 2 * width)
            for _ in st.batches():
                pass
            st.require_complete()
            assert ret._cache_bytes <= cache
            assert ret.counters.peak_live_payload_bytes <= bs * 2 * width + cache + max_block
            if cache >= 64 * max_block:                                # the whole working set fits: reuse
                assert ret.counters.block_cache_hits > 0
                assert ret.counters.blocks_read <= len({(o.trace_id, L) for o in obs.observations
                                                        for L in rep.layers}) * 10
    many = ActivationRetriever(m7.bindings(world), rep).fetch([request_for(o) for o in obs.observations])
    assert many.x.shape[0] == len(obs.observations)


def test_large_virtual_population_streams_with_constant_payload():
    n_traces, per = 400, 50                                          # 20 000 observations
    tr = {f"t{i}": [(p, int(p % 7 == 0)) for p in range(per)] for i in range(n_traces)}
    obs = m7.synthetic_observation_set(tr, tag="big")
    rep = m7.synthetic_representation(hidden=16)
    base = torch.arange(16, dtype=torch.float32)
    ret = m7.VirtualRetriever(rep, lambda t, p: (base + p).reshape(1, 16))
    v = dataset_view(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.permutation(9), provenance=m7.PROV)
    table = W.weights_for(view_observations(v, obs), W.TRACE_BALANCED, membership_sha256=v.membership_sha256)
    st = S.stream_view(v, obs, ret, batch_size=256, weights=table, max_batch_payload_bytes=256 * 16 * 4)
    art = N.fit_normalization(st, view=v, obs_set=obs, kind="standardize", provenance=m7.PROV,
                              safeguard=N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=0.0))
    assert ret.peak_batch_bytes <= 256 * 16 * 4 and art.count == n_traces * per
    assert art.mean == pytest.approx([float(i) + (per - 1) / 2 for i in range(16)])
