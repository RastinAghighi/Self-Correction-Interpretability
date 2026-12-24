"""M5 groups E-F: storage-backed M4 capture (bitwise equality with the in-memory reference sink, bounded memory,
storage failures isolated from generation, asynchronous failure provenance) and the two deferred M4.1 edge cases."""

from __future__ import annotations

import time

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.capture import CaptureConfig, CaptureIntegrityError, validate_capture
from selfcorr.activations.store import FaultPoints
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.transfer import SimulatedAsyncTransfer
from selfcorr.contracts.activation_storage import storage_failure_problems
from selfcorr.contracts.capture import failure_forward_problems, forward_index_of_position
from selfcorr.testing.capture_fixtures import manifest_for, requests, run_capture, tiny
from selfcorr.testing.generation_fixtures import capture_policy
from selfcorr.testing.storage_fixtures import (capture_config, manifest_sha256, new_store, provenance_model,
                                               reference_run, reference_vectors, storage_config, storage_sink,
                                               stored_run)

NEVER_EOS = [10 ** 6]


@pytest.fixture(scope="module")
def model_tok():
    return tiny()


def _assert_equal_to_reference(run, ref, reader=None, records=()):
    vecs = reference_vectors(ref)
    for o, r in zip(run.outcomes, ref.outcomes):
        assert o.generated_token_ids == r.generated_token_ids and o.rng_state_digest == r.rng_state_digest
    for (att, L, p), v in vecs.items():
        o = next(x for x in run.outcomes if x.sequence_id == att)
        got = o.capture.vector(L, p)
        assert got.dtype == v.dtype and torch.equal(got.view(torch.uint8), v.view(torch.uint8))
    for rec in records:
        for x in rec.layers:
            res = reader.read(rec.capture_manifest_id, x.layer, x.stored.iter_positions())
            for p in res.positions:
                v = vecs[(rec.attempt_id, x.layer, p)]
                assert torch.equal(res.rows[p].view(torch.uint8), v.view(torch.uint8))


@pytest.mark.parametrize("over", [dict(), dict(writer="async"), dict(writer="async", transfer="simulated_async"),
                                  dict(container="bits", codec="zlib:6"), dict(codec="shuffle-zlib:1", block_rows=1),
                                  dict(block_rows=64, shard_max_bytes=1 << 20)])
def test_storage_backed_capture_is_bitwise_the_reference(tmp_path, model_tok, over):
    model, tok = model_tok
    store = new_store(tmp_path / "st")
    ref = reference_run(model=model, tok=tok)
    run, sink, manifests, recs = stored_run(store, model=model, tok=tok, scfg=storage_config(**over))
    assert sink.stats()["vectors"] == 0                     # every vector moved to durable storage
    for o, m, rec in zip(run.outcomes, manifests, recs):
        validate_capture(o.capture, m)
        assert m.details["storage"] == "local_activation_store" and rec.storage_status == "complete"
        assert rec.capture_evidence.sha256 == manifest_sha256(m) and rec.capture_manifest_id == m.capture_manifest_id
    _assert_equal_to_reference(run, ref, ActivationReader(store, strict=True), recs)


def test_in_memory_manifest_is_unchanged_by_m5(model_tok):
    model, tok = model_tok
    ref = reference_run(model=model, tok=tok)
    m = manifest_for(ref.outcome(0))
    assert m.details["storage"] == "in_process_only"
    assert m.details["storage_note"] == "tensors held in process memory only; no durable activation artifact (M5)"
    assert "session_failures_without_sequence_effect" not in m.details


def test_storage_keeps_resident_memory_bounded_where_the_in_memory_sink_overflows(tmp_path, model_tok):
    model, tok = model_tok
    cfg = CaptureConfig(policy=capture_policy(scope="prompt_and_generated_processed"), max_vectors=40,
                        max_bytes=1 << 30)
    total = sum(len(p) + 6 for p in ([5, 6, 7], [8, 9, 10, 11])) * 4
    assert total > 40
    mem = reference_run(model=model, tok=tok, cfg=cfg)
    assert any(o.capture.observation == "isolated_failure" for o in mem.outcomes)   # capacity exceeded in memory
    store = new_store(tmp_path / "st")
    run, sink, manifests, recs = stored_run(store, model=model, tok=tok, cfg=cfg, scfg=storage_config(block_rows=2))
    st = sink.stats()
    assert st["peak_vectors"] <= 40 and st["vectors"] == 0
    assert all(m.capture_status == "complete" for m in manifests)
    assert all(r.storage_status == "complete" for r in recs)
    _assert_equal_to_reference(run, reference_run(model=model, tok=tok), ActivationReader(store), recs)


def test_permanent_storage_failure_never_changes_generation(tmp_path, model_tok):
    model, tok = model_tok
    n = {"k": 0}

    def disk_full(**_):
        n["k"] += 1
        if n["k"] == 4:
            raise OSError(28, "No space left on device")

    store = new_store(tmp_path / "st", faults=FaultPoints({"before_block_write": disk_full}))
    ref = reference_run(model=model, tok=tok)
    run, sink, manifests, recs = stored_run(store, model=model, tok=tok)
    for o, r, m in zip(run.outcomes, ref.outcomes, manifests):
        assert o.generated_token_ids == r.generated_token_ids and o.termination == r.termination
        assert o.capture.observation == "complete" and m.capture_status == "complete"   # capture is independent
        validate_capture(o.capture, m)
    assert sink.stats()["vectors"] == 0                     # unstored vectors released (recorded, not kept)
    assert {r.storage_status for r in recs} <= {"partial", "failed"}
    for rec in recs:
        assert len(rec.storage_failures) == 1
        f = rec.storage_failures[0]
        assert f.classification == "storage_io" and f.component_disabled == "storage" and f.isolated_from_generation
        assert storage_failure_problems(f, rec.prompt_token_count) == []
        reader = ActivationReader(store)
        for x in rec.layers:
            unstored = x.captured.difference(x.stored)
            res = reader.read(rec.capture_manifest_id, x.layer, unstored.iter_positions())
            assert set(res.status.values()) <= {"not_stored"} and not res.rows      # never zero-filled
    vecs = reference_vectors(ref)
    reader = ActivationReader(store, strict=True)
    for rec in recs:                                         # what WAS stored is exact
        for x in rec.layers:
            res = reader.read(rec.capture_manifest_id, x.layer, x.stored.iter_positions())
            assert all(torch.equal(res.rows[p], vecs[(rec.attempt_id, x.layer, p)]) for p in res.positions)


def test_async_failure_detected_later_names_its_source_forwards(tmp_path, model_tok):
    """A write of data produced at an early forward fails while generation continues; the failure is detected at a
    later boundary. Its evidence separates source forwards (affected) from the detection forward and the disabled
    scope (M4.1 deferred case B for storage)."""
    model, tok = model_tok

    def slow_fail(**_):
        time.sleep(0.3)
        raise OSError(5, "I/O error")

    store = new_store(tmp_path / "st", faults=FaultPoints({"before_block_write": slow_fail}))
    run, sink, manifests, recs = stored_run(store, model=model, tok=tok, cap=12, eos=NEVER_EOS,
                                            scfg=storage_config(writer="async", block_rows=2, max_pending_blocks=64))
    assert all(o.termination != "error" for o in run.outcomes)
    seen_later = False
    for rec in recs:
        for f in rec.storage_failures:
            assert storage_failure_problems(f, rec.prompt_token_count) == []
            det = f.detection.forward_index
            if f.source_forwards and det is not None and det > max(f.source_forwards):
                seen_later = True
            P = rec.prompt_token_count
            for x in f.disabled_scope:
                assert all(forward_index_of_position(P, p) >= det for p in x.positions.iter_positions())
    assert seen_later


def test_unclassified_storage_failure_interrupts_generation(tmp_path, model_tok):
    model, tok = model_tok

    def bug(**_):
        raise ValueError("unexpected bug in the storage path")

    store = new_store(tmp_path / "st", faults=FaultPoints({"after_block_fsync": bug}))
    run, sink, _ms, _recs = stored_run(store, model=model, tok=tok, catch=True, finalize=False)
    assert all(o.termination == "error" for o in run.outcomes)
    assert all(o.capture.observation == "failed" for o in run.outcomes)
    f = run.outcomes[0].capture.failures[-1]
    assert f["classification"] == "unclassified" and f["reason"] in ("storage_unclassified_failure",)
    assert not f["missing"]                                 # finalized coordinates are never claimed missing
    ev = run.outcomes[0].capture.evidence()
    rec = sink.finalize_interrupted(run.outcomes[0].sequence_id, ev, run.outcomes[0].capture.hidden_size,
                                    provenance_model())
    assert rec.capture_evidence.kind == "interrupted_attempt_evidence" and not rec.views


def test_source_modified_during_async_transfer_is_never_stored(tmp_path, model_tok):
    model, tok = model_tok
    hits = {"n": 0}

    def mutate(buf):
        hits["n"] += 1
        if hits["n"] == 2:
            with torch.inference_mode():                    # the sink's copies are inference tensors
                buf.source_rows()[0].add_(1)

    store = new_store(tmp_path / "st")
    eng = SimulatedAsyncTransfer(before_copy=mutate)
    run, sink, _ms, _recs = stored_run(store, model=model, tok=tok, finalize=False, transfer_engine=eng,
                                       scfg=storage_config(transfer="simulated_async", writer="async"))
    failures = [f for f in sink._failures if f["classification"] == "transfer_integrity"]
    assert len(failures) == 1 and failures[0]["component_disabled"] == "none"
    o = next(o for o in run.outcomes if any(k[1] == o.sequence_id for k in sink.verify()))
    with pytest.raises(CaptureIntegrityError, match="changed after finalization"):
        validate_capture(o.capture, manifest_for(o))         # the modified copy is detected, never stored as original


# -- M4.1 deferred case A ----------------------------------------------------------------------------------------------

def _edge_a(model, tok, sink=None):
    pol = capture_policy("fixed_interval", scope="prompt_and_generated_processed", interval_tokens=2)
    A = requests([[5, 6, 7], [8, 9, 10, 11]], cap=7)[0].sequence_id
    cfg = CaptureConfig(policy=pol)
    if sink is None:
        from selfcorr.activations.capture import BoundedCaptureSink

        sink = BoundedCaptureSink(max_vectors=cfg.max_vectors, max_bytes=cfg.max_bytes,
                                  reject=lambda c: c.attempt_id == A and c.forward_index == 6)
    else:
        sink._reject = lambda c: c.attempt_id == A and c.forward_index == 6
    return run_capture(model, tok, requests([[5, 6, 7], [8, 9, 10, 11]], cap=7), config=cfg, sink=sink,
                       eos=NEVER_EOS), A


@pytest.mark.parametrize("storage", [False, True])
def test_batch_failure_does_not_touch_an_unaffected_sequence(tmp_path, model_tok, storage):
    model, tok = model_tok
    sink = None
    if storage:
        pol = capture_policy("fixed_interval", scope="prompt_and_generated_processed", interval_tokens=2)
        sink = storage_sink(new_store(tmp_path / "st"), CaptureConfig(policy=pol))
    run, A = _edge_a(model, tok, sink)
    a, b = run.outcomes
    assert a.sequence_id == A and a.processed_generated_tokens == 6
    ma, mb = manifest_for(a), manifest_for(b)
    assert a.capture.observation == "isolated_failure" and ma.capture_status == "incomplete"
    assert {f.forward_index for f in ma.observation_failures} == {6}
    assert b.capture.observation == "complete" and mb.capture_status == "complete"
    assert mb.observation_failures == [] and all(not c.failures for c in mb.layers)   # no nonexistent missing coords
    ctx = mb.details["session_failures_without_sequence_effect"]
    assert ctx and all(x["forward_index"] == 6 for x in ctx)
    validate_capture(a.capture, ma)
    validate_capture(b.capture, mb)
    assert failure_forward_problems(ma) == [] and failure_forward_problems(mb) == []
    if storage:
        recs = [sink.finalize_completed(m, manifest_sha256(m), provenance_model()) for m in (ma, mb)]
        assert [r.storage_status for r in recs] == ["complete", "complete"]   # storage relative to CAPTURED


# -- M4.1 deferred case B -----------------------------------------------------------------------------------------------

def test_forward_local_failure_cannot_claim_other_forwards(model_tok):
    model, tok = model_tok
    run, _A = _edge_a(model, tok)
    m = manifest_for(run.outcomes[0])
    f = m.observation_failures[0]
    assert f.forward_index == 6 and f.component_disabled == "layer"

    def with_failure(**upd):
        return m.model_copy(update={"observation_failures": [f.model_copy(update=upd)] +
                                    list(m.observation_failures[1:])})

    assert any("only forwards 0..6" in x for x in failure_forward_problems(with_failure(forward_index=9)))
    assert any("contradict forward" in x
               for x in failure_forward_problems(with_failure(execution_phases=["prompt_prefill"])))
    assert any("later forwards" in x
               for x in failure_forward_problems(with_failure(component_disabled="none", forward_index=4,
                                                              execution_phases=["continuation"])))
    assert any("earlier forwards" in x
               for x in failure_forward_problems(with_failure(forward_index=6, missing=[
                   type(f.missing[0])(layer=f.missing[0].layer, positions=type(f.missing[0].positions).of([2]))])))
