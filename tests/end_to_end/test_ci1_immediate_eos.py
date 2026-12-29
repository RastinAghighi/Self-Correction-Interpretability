"""CI-1: a question whose first emitted token is the end-of-sequence id, through the same chain as M8 workflow A from generation
to populations: real sampling, capture, storage, verification and eligibility; scripted judge; random-weight tiny model.

The end-of-sequence id is taken from what the model emitted before for the same questions and seeds; no seed is searched for."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")
pytest.importorskip("numpy", reason="stored tensors are encoded with it")

from selfcorr.activations.store.reader import ActivationReader  # noqa: E402
from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.contracts.activation_storage import ActivationStorageRecord  # noqa: E402
from selfcorr.generation.models import tiny_tokenizer  # noqa: E402
from selfcorr.testing import m7_fixtures as m7  # noqa: E402

LAYERS = range(4)


def problems(world):
    """Every accepted trace against what its own tokens imply. ``not_applicable`` counts only where nothing was processed."""
    out = []
    for t, s in world.by_trace.items():
        r, m, P, n = world.recs[t], world.mans[t], len(s.prompt_token_ids), len(s.generated_token_ids)
        want = list(range(P, P + n - 1))
        state = "complete" if want else "not_applicable"
        if s.processed_generated_tokens != n - 1 or m.expected_positions.positions() != want:
            out.append((t, "expected"))
        if sorted(m.expected_layers) != list(LAYERS) or {x.layer: x.stored.positions() for x in r.layers} != dict.fromkeys(LAYERS, want):
            out.append((t, "stored"))
        if (m.capture_status, r.capture_evidence.capture_status, r.storage_status) != (state,) * 3:
            out.append((t, "status"))
    return out


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    never = Registry.load().model("tiny_llama_4l").architecture.vocab_size
    probe = m7.real_world(tmp_path_factory.mktemp("probe"), tiny_tokenizer(), eos_token_id=never)
    first = probe.subs[0].generated_token_ids[0]
    return probe, m7.real_world(tmp_path_factory.mktemp("empty"), tiny_tokenizer(), eos_token_id=first), first


def test_an_immediate_end_is_emitted_and_never_processed(worlds):
    probe, w, eos = worlds
    assert [a.assignment_id for a in w.asg] == [a.assignment_id for a in probe.asg]          # the same questions and seeds
    s = w.subs[0]
    t, P = s.trace, len(s.prompt_token_ids)
    assert (t.generated_token_ids, t.termination, t.processed_generated_tokens) == ([eos], "eos", 0)
    m, r = w.mans[t.trace_id], w.recs[t.trace_id]
    assert m.expected_positions.is_empty and (m.capture_status, r.storage_status) == ("not_applicable",) * 2
    assert [(x.reason, x.logical_positions.positions()) for x in m.exclusions if not x.logical_positions.is_empty] == [("emitted_not_processed", [P])]
    assert m.captured_dtype is None and r.index_id is None and r.encoding is None and all(x.stored.is_empty for x in r.layers)
    v = w.vers[t.trace_id]
    assert v.blocks_verified == 0 and v.shards == []
    # the reader gives nothing for the position of the emitted token, in no layer
    reader = ActivationReader(w.act, strict=False)
    assert all(not reader.read(r.capture_manifest_id, L, [P]).rows for L in LAYERS)


def test_the_other_questions_stay_complete_beside_it(worlds):
    probe, w, _ = worlds
    assert problems(probe) == problems(w) == []
    empty = [t for t, s in w.by_trace.items() if not s.processed_generated_tokens]
    assert w.subs[0].trace_id in empty and len(empty) < len(w.subs) == 8
    assert not any(s.processed_generated_tokens == 0 for s in probe.subs)
    # downstream: no coordinate, no member of a population, no observation
    for t in empty:
        e = w.eligs[t]
        assert not e.cells and w.anchors[t].anchors.is_empty and e.capture_status == "not_applicable"
        assert e.scope == "not_annotated" or (e.scope == "auxiliary_partial" and "storage not_applicable" in e.reason)
    members, seen, considered = set(), set(), 0
    for kind, role in (("trace_balanced_training", "training"), ("development_validation",) * 2, ("natural_final_evaluation",) * 2):
        if any(e.research_role == role and e.scope != "not_annotated" for e in w.eligs.values()):
            p = w.pop(kind, role)
            members |= {m.trace_id for m in p.members}
            considered += p.counts["considered"]
            if p.members:
                seen |= {o.trace_id for o in m7.observations_for(w, p).observations}
    assert members and not members & set(empty) and considered >= len(members) + 1
    assert seen and not seen & set(empty)


def test_missing_storage_does_not_pass_as_an_empty_scope(worlds):
    """One stored position less, a processed trace reported as empty, and a capture that failed completely. The last one also
    has the storage status ``not_applicable`` (nothing captured), so that status alone never says that nothing was expected."""
    probe, w, _ = worlds
    t = next(x for x, s in w.by_trace.items() if s.processed_generated_tokens)
    r, empty = w.recs[t], w.recs[w.subs[0].trace_id]
    try:
        x = r.layers[2]
        fewer = x.model_copy(update={"stored": type(x.stored).of(x.stored.positions()[:-1])})
        w.recs[t] = r.model_copy(update={"layers": [*r.layers[:2], fewer, *r.layers[3:]]})
        assert problems(w) == [(t, "stored")]
        with pytest.raises(ValueError):                # and the record itself cannot say so
            ActivationStorageRecord.model_validate(w.recs[t].model_dump(mode="json"))
        w.recs[t] = r.model_copy(update={"layers": empty.layers, "storage_status": "not_applicable"})
        assert problems(w) == [(t, "stored"), (t, "status")]
    finally:
        w.recs[t] = r
    assert problems(w) == []


def test_a_capture_that_failed_completely_is_no_empty_scope(tmp_path):
    from selfcorr.testing.capture_fixtures import manifest_for, requests, run_capture, tiny
    from selfcorr.testing.storage_fixtures import capture_config, manifest_sha256, new_store, provenance_model, storage_sink

    model, tok = tiny()
    cfg = capture_config(scope="generated_processed")
    sink = storage_sink(new_store(tmp_path / "st"), cfg)
    sink._reject = lambda c: True                      # INJECTED: no vector is accepted
    run = run_capture(model, tok, requests([[5, 6, 7]], cap=6), config=cfg, sink=sink, eos=[10 ** 6])
    m = manifest_for(run.outcomes[0])
    r = sink.finalize_completed(m, manifest_sha256(m), provenance_model())
    assert r.storage_status == "not_applicable" and run.outcomes[0].processed_generated_tokens == 5
    assert m.expected_positions.positions() == [3, 4, 5, 6, 7] and m.capture_status == r.capture_evidence.capture_status == "failed"
