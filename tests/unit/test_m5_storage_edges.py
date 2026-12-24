"""M5 groups E-G (continued): further integrity fault injection (unsafe references, wrong dtype/shape, internally
checksummed but inconsistent metadata, corrupted backups, stale availability evidence), copy interruption by a real
process termination, and storage-backed capture across execution shapes (compaction, immediate EOS, standard/extended
views, long traces over many blocks and shards, partial capture stored completely)."""

from __future__ import annotations

import subprocess
import sys

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.capture import BoundedCaptureSink, CaptureConfig, validate_capture
from selfcorr.activations.store import ActivationStoreError, CorruptActivationData, LocalActivationStore
from selfcorr.activations.store.artifact import load_block
from selfcorr.activations.store.copying import CopyRefused, backup_evidence, verified_copy, verify_copy
from selfcorr.activations.store.reader import ActivationReader, assess_availability
from selfcorr.activations.store.recovery import check_recovery_clean, recover_store
from selfcorr.contracts.activation_storage import ActivationStorageRecord, storage_record_id
from selfcorr.testing.capture_fixtures import manifest_for, requests, run_capture, run_session, tiny
from selfcorr.testing.generation_fixtures import capture_policy
from selfcorr.testing.storage_fixtures import (CRASH_EXIT, capture_config, manifest_sha256, new_store,
                                               provenance_model, reference_run, reference_vectors, storage_config,
                                               storage_sink, stored_run)


@pytest.fixture(scope="module")
def model_tok():
    return tiny()


@pytest.fixture()
def stored(tmp_path, model_tok):
    model, tok = model_tok
    store = new_store(tmp_path / "st")
    run, sink, ms, recs = stored_run(store, model=model, tok=tok)
    return store, run, sink, ms, recs


# -- E: integrity ------------------------------------------------------------------------------------------------------

def test_unsafe_references_are_refused(stored):
    store = stored[0]
    for bad in ("../x", "shard_../../etc", "C:/x", "shard_" + "g" * 32):
        with pytest.raises(ActivationStoreError):
            store.shard_path(bad)
    with pytest.raises(ActivationStoreError):
        store.index_path("../aidx_" + "0" * 24)
    with pytest.raises(ActivationStoreError):
        store.record_path("cap_../../x")
    with pytest.raises(ActivationStoreError, match="another store"):
        store.resolve_shard_ref("astore_" + "f" * 32 + ":shards/" + store.published_shards()[0] + ".shard")


def test_wrong_dtype_shape_and_encoding_are_detected(stored):
    store, _run, _sink, _ms, recs = stored
    idx = store.read_index(recs[0].index_id)[0]
    b = idx.blocks[0]
    with pytest.raises(CorruptActivationData, match="shape|length"):
        load_block(store, b, idx.encoding, idx.hidden_size + 1)                   # wrong hidden dimension
    other = "bfloat16" if idx.encoding.logical_dtype != "bfloat16" else "float32"
    with pytest.raises(CorruptActivationData):                                    # wrong dtype
        load_block(store, b, idx.encoding.model_copy(update={"logical_dtype": other, "container_dtype": other}),
                   idx.hidden_size)
    with pytest.raises(CorruptActivationData):
        load_block(store, b.model_copy(update={"shape": [b.positions.count + 1, idx.hidden_size]}), idx.encoding,
                   idx.hidden_size)


def test_internally_checksummed_but_inconsistent_metadata_is_refused(stored):
    """Cross-trace substitution: record A re-pointed at trace B's index, with every digest re-derived so that the
    record itself is self-consistent. Readers still refuse it (identity, not checksums, is inconsistent)."""
    store, _run, _sink, ms, recs = stored
    a, b = recs
    data = a.to_dict()
    data.update(index_id=b.index_id, index_sha256=b.index_sha256)
    data["storage_record_id"] = storage_record_id(data)
    forged = ActivationStorageRecord.from_dict(data)
    path = store.record_path(a.capture_manifest_id)
    path.unlink()                                          # test-only replacement of the published record
    store.publish_record(forged)
    with pytest.raises(CorruptActivationData, match="does not match its storage record"):
        ActivationReader(store).read(a.capture_manifest_id, 0, [0])


def test_corrupted_backup_is_detected_and_yields_no_evidence(tmp_path, stored):
    src, _run, _sink, _ms, recs = stored
    bak = new_store(tmp_path / "bak", role="backup")
    rec = recs[0]
    verified_copy(src, bak, rec.capture_manifest_id, provenance=provenance_model())
    idx = bak.read_index(bak.read_record(rec.capture_manifest_id)[0].index_id)[0]
    p = bak.shard_path(idx.blocks[0].shard_id)
    data = bytearray(p.read_bytes())
    data[idx.blocks[0].locator["offset"]] ^= 0x80
    p.write_bytes(bytes(data))
    with pytest.raises(CorruptActivationData):
        verify_copy(src, bak, rec.capture_manifest_id)
    with pytest.raises(CorruptActivationData):
        backup_evidence(src, bak, rec.capture_manifest_id, verified_by="owner")


def test_availability_is_a_current_assessment_that_goes_stale(stored):
    store, _run, _sink, ms, recs = stored
    rec = recs[0]
    a = assess_availability(store, rec.capture_manifest_id)
    assert a.available and a.blocks_verified and a.is_stale(store) is None
    assert a.is_stale(store, max_age_s=0.0, now=a.checked_at + 1) is not None
    idx = store.read_index(rec.index_id)[0]
    p = store.shard_path(idx.blocks[-1].shard_id)
    data = bytearray(p.read_bytes())
    data[idx.blocks[-1].locator["offset"]] ^= 0x01
    p.write_bytes(bytes(data))
    assert a.is_stale(store) is not None                   # earlier evidence no longer describes the data
    now = assess_availability(store, rec.capture_manifest_id)
    assert not now.available and now.problems
    # the historical capture manifest still says complete: a different fact from current availability
    assert ms[0].capture_status == "complete" and rec.storage_status == "complete"


def test_released_vector_evidence_is_still_validated(stored):
    _store, run, sink, ms, _recs = stored
    o = run.outcome(0)
    validate_capture(o.capture, ms[0])                    # released vectors accounted through verified blocks
    job = next(j for j in sink._jobs[o.sequence_id] if j.status == "durable")
    job.row_sha256[0] = "0" * 64                          # tampered evidence for a released vector
    assert job.keys[0] in sink.verify()


# -- F: copy interruption by a real process termination ------------------------------------------------------------------

@pytest.mark.parametrize("hit", [1, 3])
def test_process_crash_during_copy_preserves_the_source_and_recovers(tmp_path, stored, hit):
    src, run, _sink, _ms, recs = stored
    rec = recs[0]
    before = {p.relative_to(src.root).as_posix(): p.read_bytes() for p in src.root.rglob("*") if p.is_file()}
    dst_root = tmp_path / "copy"
    new_store(dst_root, role="backup")
    proc = subprocess.run([sys.executable, "-m", "selfcorr.testing.storage_fixtures", str(dst_root),
                           "copy_after_block_commit", str(hit), "copy", str(src.root), rec.capture_manifest_id],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == CRASH_EXIT, proc.stderr[-2000:]
    dst = LocalActivationStore(dst_root)
    assert dst.read_record(rec.capture_manifest_id) is None          # nothing visible after the interruption
    recover_store(dst)
    assert check_recovery_clean(dst) == []
    out = verified_copy(src, dst, rec.capture_manifest_id, provenance=provenance_model(), block_rows=2)
    assert out.logical_content_sha256 == rec.logical_content_sha256
    verify_copy(src, dst, rec.capture_manifest_id)
    after = {p.relative_to(src.root).as_posix(): p.read_bytes() for p in src.root.rglob("*") if p.is_file()}
    assert after == before                                            # no loss or change of the source artifact


def test_conflicting_copy_destination_is_refused(tmp_path, stored):
    src, _run, _sink, _ms, recs = stored
    dst = new_store(tmp_path / "dst", role="backup")
    a = recs[0]
    out = verified_copy(src, dst, a.capture_manifest_id, provenance=provenance_model())
    data = out.to_dict()
    data["logical_content_sha256"] = "1" * 64
    dst.record_path(a.capture_manifest_id).unlink()                   # test-only: plant a different artifact
    dst.record_path(a.capture_manifest_id).write_text(__import__("json").dumps(data), encoding="utf-8")
    with pytest.raises((CopyRefused, ActivationStoreError)):
        verified_copy(src, dst, a.capture_manifest_id, provenance=provenance_model())


# -- G: execution shapes ---------------------------------------------------------------------------------------------------

def test_compaction_variable_prompts_views_and_long_traces(tmp_path, model_tok):
    model, tok = model_tok
    prompts = [[5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15]]
    reqs = requests(prompts, cap=24, standard=10)
    probe = run_session(model, tok, reqs)
    eos = [probe.outcome(1).generated_token_ids[4]]                  # one row ends early: dynamic compaction
    cfg = capture_config()
    ref = run_capture(model, tok, requests(prompts, cap=24, standard=10), config=cfg, eos=eos)
    store = new_store(tmp_path / "st")
    sink = storage_sink(store, cfg, storage_config(block_rows=4, shard_max_bytes=2048))
    run = run_capture(model, tok, requests(prompts, cap=24, standard=10), config=cfg, sink=sink, eos=eos)
    assert len({o.processed_generated_tokens for o in run.outcomes}) > 1
    assert len(store.published_shards()) > 2                         # a trace spans several shards
    vecs = reference_vectors(ref)
    reader = ActivationReader(store, strict=True)
    for o, r in zip(run.outcomes, ref.outcomes):
        assert o.generated_token_ids == r.generated_token_ids
        m = manifest_for(o)
        validate_capture(o.capture, m)
        rec = sink.finalize_completed(m, manifest_sha256(m), provenance_model())
        assert rec.storage_status == "complete" and "standard" in rec.views
        idx = store.read_index(rec.index_id)[0]
        assert len({b.shard_id for b in idx.blocks}) >= 1 and len(idx.blocks) > len(rec.layers)
        lo, hi = rec.views["standard"]
        res = reader.read(m.capture_manifest_id, 2, range(lo, hi + 3), view="standard")
        assert all(res.status[p] == "outside_view" for p in range(hi, hi + 3))
        assert all(torch.equal(res.rows[p], vecs[(o.sequence_id, 2, p)]) for p in res.available())


def test_immediate_eos_gives_a_not_applicable_storage_record(tmp_path, model_tok):
    model, tok = model_tok
    reqs = requests([[70, 71, 72, 73]], cap=6)
    first = run_session(model, tok, reqs).outcome(0).generated_token_ids[0]
    store = new_store(tmp_path / "st")
    run, sink, ms, recs = stored_run(store, model=model, tok=tok, prompts=[[70, 71, 72, 73]],
                                     cfg=capture_config(scope="generated_processed"), eos=[first])
    assert ms[0].capture_status == "not_applicable"
    assert recs[0].storage_status == "not_applicable" and recs[0].index_id is None and recs[0].encoding is None


def test_partial_capture_is_stored_completely_relative_to_captured(tmp_path, model_tok):
    model, tok = model_tok
    cfg = capture_config()
    store = new_store(tmp_path / "st")
    sink = storage_sink(store, cfg)
    sink._reject = lambda c: c.layer == 2 and c.forward_index >= 3          # INJECTED isolated layer rejection
    run = run_capture(model, tok, requests([[5, 6, 7], [8, 9, 10, 11]], cap=6), config=cfg, sink=sink,
                      eos=[10 ** 6])
    for o in run.outcomes:
        m = manifest_for(o)
        rec = sink.finalize_completed(m, manifest_sha256(m), provenance_model())
        assert m.capture_status == "incomplete" and o.capture.observation == "isolated_failure"
        assert rec.storage_status == "complete"                # every CAPTURED coordinate is stored
        assert rec.capture_evidence.capture_status == "incomplete"
