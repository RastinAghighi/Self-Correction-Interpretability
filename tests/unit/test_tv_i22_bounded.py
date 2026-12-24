"""TV-I2.2: the bounded validator against the full-retention implementation, which stays the oracle."""

from __future__ import annotations

import gc

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import tv_reference_fixtures as RX
from selfcorr.validation.technical import bounded as B
from selfcorr.validation.technical import compare as K
from selfcorr.validation.technical import numerics as N
from selfcorr.validation.technical import reference as R

ROOM = 1 << 26
DTYPES = ("float32", "bfloat16")


@pytest.fixture(scope="module", params=DTYPES)
def world(request):
    model, _ = RX.model_of(request.param)
    ids = [(37 * i + 11) % 200 for i in range(60)]
    facts = R.SequenceFacts("s", tuple(ids[:20]), (*ids[20:], 3), 41)
    return model, facts, R.complete_causal_reference(model, facts)


def forward(model, ids, positions, method="complete_causal", **kw):
    return B.bounded_forward(model, ids, positions, method=method, **{"max_held_bytes": ROOM, **kw})


def test_selected_states_are_the_bits_of_the_oracle(world):
    model, f, oracle = world
    got = forward(model, f.logical_ids, [0, 5, 19, 40, 59])
    for p in got.positions:
        a, b = got.state(p), oracle.state(p)
        assert sorted(a.blocks) == sorted(b.blocks) == list(range(4))
        for x, y in [(a.blocks[L], b.blocks[L]) for L in a.blocks] + [
                (a.norm_input, b.norm_input), (a.norm_output, b.norm_output), (a.logits, b.logits)]:
            assert N.same_bits(x, y)
        assert N.same_bits(*(R.nucleus_scores(s.logits, temperature=0.6, top_p=0.95) for s in (a, b)))
        assert not N.same_bits(a.blocks[3], a.norm_output)                       # raw block 31, not the final RMSNorm


def test_an_isolated_prefix_is_the_oracles_and_ends_at_its_position(world):
    model, f, _ = world
    for n in (1, 21, 60):
        a, b = forward(model, f.logical_ids[:n], [n - 1], "isolated_prefix").state(n - 1), R.cache_free_state(
            model, f.logical_ids[:n])
        assert all(N.same_bits(a.blocks[L], b.blocks[L]) for L in range(4)) and N.same_bits(a.logits, b.logits)
    with pytest.raises(SchemaError, match="ends at the position"):
        forward(model, f.logical_ids, [58], "isolated_prefix")


def test_metrics_and_classes_equal_those_of_the_oracle(world):
    """Complete against isolated states: every metric of every layer, bounded and with full retention."""
    model, f, oracle = world
    t = K.Distribution(0.6, 0.95)
    c = forward(model, f.logical_ids, [19, 33, 59])
    for p in c.positions:
        prefix = f.logical_ids[:p + 1]
        mine = K.compare_states(c.state(p), forward(model, prefix, [p], "isolated_prefix").state(p), t)
        full = RX.compare_states(oracle.state(p), R.cache_free_state(model, prefix))
        keys = (*N.ACTIVATION_METRICS, "zone", "raw_tv", "transformed_tv", "logit_max_abs")
        assert [(str(r["layer"]), *(r.get(k) for k in keys)) for r in mine] == \
            [(str(r["layer"]), *(r.get(k) for k in keys)) for r in full]


def test_the_suffix_control_equals_the_oracle_and_finds_a_leak(world):
    model, f, oracle = world
    ids, shared = f.logical_ids, 40
    other = (*ids[:shared], *((t + 1) % 200 for t in ids[shared:]))
    d = R.complete_causal_reference(model, R.SequenceFacts("d", other[:20], (*other[20:], 3), 41))
    with B.Spill(shared, max_bytes=ROOM) as disk:
        forward(model, ids, [59], visit=disk.write)
        same = K.LayerComparison(disk)
        forward(model, other, [shared - 1], "changed_suffix", visit=same)
        folder = disk._path(0).parent
        assert folder.exists() and disk.bytes == 5 * shared * 64 * next(model.parameters()).element_size()
        # a state that depends on the future: position 39 of the second sequence replaced by a later one
        leaky = K.LayerComparison(disk)
        forward(model, other, [shared - 1], "changed_suffix",
                visit=lambda L, v: leaky(L, v if L != 2 else _shifted(v, shared)))
    assert not folder.exists()
    want = [N.compare_activation(oracle.blocks[L][:shared], d.blocks[L][:shared]).zone for L in range(4)]
    assert set(want) == {"green"} == {same.tally.zone} and same.layers == 5
    assert leaky.tally.zone == "fail"


def _shifted(v, shared):
    out = v.clone()
    out[shared - 1] = v[shared]
    return out


def test_selective_logits_need_their_own_proof(world):
    model, f, _ = world
    assert B.selective_logits_problems(model, f.logical_ids, [0, 5, 59], max_held_bytes=ROOM) == []
    # a head that behaves differently for a reduced input is found, whatever the size of the difference
    h = model.lm_head.register_forward_hook(lambda m, a, o: o + 1e-3 * (o.shape[1] == 3))
    try:
        assert len(B.selective_logits_problems(model, f.logical_ids, [0, 5, 59], max_held_bytes=ROOM)) == 3
    finally:
        h.remove()


# -- lifetimes ----------------------------------------------------------------------------------------------------------------


def test_only_the_input_of_a_block_is_alive_and_nothing_afterwards(world):
    model, f, _ = world
    before, seen = B._hooks(model), []
    got = forward(model, f.logical_ids, [59], visit=lambda L, v: seen.append((L, tuple(v.shape))))
    assert got.peak_live_layers == 2 and B._hooks(model) == before
    assert seen == [*((L, (60, 64)) for L in range(4)), ("normalized final", (60, 64))]
    assert got.held_bytes == B.selected_bytes(model, 1)
    for t in (*got.blocks.values(), got.logits, got.norm_input, got.norm_output):   # owned: no view of a whole layer
        assert t.untyped_storage().nbytes() == t.numel() * t.element_size()


@pytest.mark.parametrize("keep", [lambda v: v[3:4], lambda v: (lambda: v), lambda v: v.detach().view(-1)])
def test_a_retained_view_closure_or_alias_is_found(world, keep):
    model, f, _ = world
    held, before = [], B._hooks(model)
    with pytest.raises(B.RetentionError, match="still in memory"):
        forward(model, f.logical_ids, [59], visit=lambda L, v: held.append(keep(v)))
    assert B._hooks(model) == before
    held.clear()
    gc.collect()
    assert forward(model, f.logical_ids, [59]).peak_live_layers == 2                    # and no state is left over


@pytest.mark.parametrize("where", [0, 3, "normalized final"])
def test_a_failure_in_the_middle_leaves_no_hook_and_no_state(world, where):
    model, f, _ = world
    before = B._hooks(model)

    def visit(L, v):
        if L == where:
            raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        forward(model, f.logical_ids, [59], visit=visit)
    assert B._hooks(model) == before
    assert N.same_bits(forward(model, f.logical_ids, [59]).logits[0], R.complete_causal_reference(model, f).logits[59])


def test_a_wrong_dtype_shape_or_layer_is_refused(world):
    model, f, _ = world
    for change in (lambda o: o.double(), lambda o: o[:, 1:]):
        h = model.model.layers[1].register_forward_hook(lambda m, a, o: change(o))
        try:
            with pytest.raises((SchemaError, RuntimeError, ValueError)):
                forward(model, f.logical_ids, [59])
        finally:
            h.remove()
    with pytest.raises(SafetyGateError, match="nothing ran"):
        forward(model, f.logical_ids, [1, 2, 3], max_held_bytes=100)
    for bad in ([], [3, 3], [5, 2], [60], [-1]):
        with pytest.raises(SchemaError):
            forward(model, f.logical_ids, bad)


def test_an_unregistered_model_runs_nothing(world):
    import copy

    model, f, _ = world
    with pytest.raises(SafetyGateError):
        forward(copy.deepcopy(model), f.logical_ids, [59])


def test_built_in_hidden_states_agree_and_a_norm_free_final_state_is_found(world):
    model, f, _ = world
    assert B.hidden_state_digest_problems(model, f.logical_ids) == []
    norm = model.model.norm
    orig = norm.forward
    norm.forward = lambda x: x
    try:
        assert any("the final norm had no effect" in p for p in B.hidden_state_digest_problems(model, f.logical_ids))
    finally:
        norm.forward = orig
