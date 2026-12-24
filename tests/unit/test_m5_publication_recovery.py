"""M5 group G: staged -> validated -> immutable publication, idempotent re-publication, conflicts, and crash recovery.

Two kinds of tests, kept apart on purpose:
* ``test_simulated_*`` raise an exception at a publication boundary inside the process (exception simulation);
* ``test_process_crash_*`` terminate a real child process with ``os._exit`` at the boundary (no cleanup, no
  ``finally``), then recover in the parent and compare every recovered row bit for bit with the in-memory reference.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.store import FaultPoints, PublicationConflict
from selfcorr.activations.store.artifact import load_block
from selfcorr.activations.store.backend import LocalActivationStore
from selfcorr.activations.store.reader import ActivationReader, ArtifactUnavailable
from selfcorr.activations.store.recovery import check_recovery_clean, recover_store, republish_trace
from selfcorr.contracts.capture import CaptureManifest
from selfcorr.testing.storage_fixtures import (CRASH_EXIT, manifest_sha256, new_store, provenance_model,
                                               reference_run, reference_vectors, stored_run)


class Boom(Exception):
    pass


@pytest.fixture(scope="module")
def reference():
    return reference_vectors(reference_run())


def _check_blocks_against_reference(store: LocalActivationStore, reference) -> int:
    n = 0
    for sid in store.published_shards():
        size = store.shard_manifest(sid).size_bytes
        for rec in store.journal(sid):
            rows = load_block(store, rec.block, rec.encoding, rec.hidden_size, shard_size=size)
            for p, row in zip(rec.block.positions.iter_positions(), rows):
                v = reference[(rec.attempt_id, rec.block.layer, p)]
                assert torch.equal(row.view(torch.uint8), v.view(torch.uint8))
                n += 1
    return n


# -- exception simulation -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("point", ["after_index_publish", "after_record_publish"])
def test_simulated_failure_then_idempotent_republication(tmp_path, point, reference):
    hits = {"n": 0}

    def fail_once(**_):
        hits["n"] += 1
        if hits["n"] == 1:
            raise Boom(point)

    store = new_store(tmp_path / "st", faults=FaultPoints({point: fail_once}))
    run, sink, _ms, _recs = stored_run(store, finalize=False)
    from selfcorr.testing.capture_fixtures import manifest_for

    m = manifest_for(run.outcome(0))
    with pytest.raises(Boom):
        sink.finalize_completed(m, manifest_sha256(m), provenance_model())
    reader = ActivationReader(store)
    if point == "after_index_publish":
        with pytest.raises(ArtifactUnavailable):           # index without record: invisible
            reader.metadata(m.capture_manifest_id)
    rec = sink.finalize_completed(m, manifest_sha256(m), provenance_model())   # retry: identical, idempotent
    again = sink.finalize_completed(m, manifest_sha256(m), provenance_model())
    assert rec.storage_record_id == again.storage_record_id and rec.storage_status == "complete"
    assert len(list(store.records())) == 1
    assert ActivationReader(store).metadata(m.capture_manifest_id)["storage_status"] == "complete"


def test_conflicting_committed_originals_are_never_overwritten(tmp_path):
    store = new_store(tmp_path / "st")
    _run, sink, ms, recs = stored_run(store)
    before = store.record_path(ms[0].capture_manifest_id).read_bytes()
    other = recs[0].model_copy(update={"details": {"tampered": True}})
    with pytest.raises(PublicationConflict):
        store.publish_record(other)
    assert store.record_path(ms[0].capture_manifest_id).read_bytes() == before
    sid = store.published_shards()[0]
    rec = store.journal(sid)[0]
    forged = rec.model_copy(update={"session_id": "forged"})
    with pytest.raises(PublicationConflict):
        store.commit_block(forged)                          # same sequence, different content: refused
    with pytest.raises(PublicationConflict):
        republish_trace(store, ms[0], "0" * 64, provenance_model())   # other capture evidence: preserved


def test_readers_never_see_staged_or_unrecorded_data(tmp_path):
    store = new_store(tmp_path / "st")
    run, sink, _ms, _recs = stored_run(store, finalize=False)
    from selfcorr.testing.capture_fixtures import manifest_for

    m = manifest_for(run.outcome(0))
    assert store.published_shards()                         # shards are published at session close ...
    with pytest.raises(ArtifactUnavailable):                # ... but nothing is visible without the record
        ActivationReader(store).read(m.capture_manifest_id, 0, [0])


# -- real process termination ---------------------------------------------------------------------------------------

POINTS = [("mid_block_write", 3, "sync"), ("after_block_fsync", 3, "sync"), ("after_commit_record", 3, "sync"),
          ("mid_block_write", 5, "async"), ("after_commit_record", 4, "async"), ("after_shard_link", 1, "sync"),
          ("after_shard_manifest", 1, "sync"), ("after_index_publish", 1, "sync"),
          ("after_record_publish", 1, "sync")]


@pytest.mark.parametrize("point,hit,writer", POINTS)
def test_process_crash_recovers_only_verified_originals(tmp_path, point, hit, writer, reference):
    root = tmp_path / "st"
    new_store(root)
    proc = subprocess.run([sys.executable, "-m", "selfcorr.testing.storage_fixtures", str(root), point, str(hit),
                           writer], capture_output=True, text=True, timeout=300)
    assert proc.returncode == CRASH_EXIT, proc.stderr[-2000:]
    store = LocalActivationStore(root)
    mdir = root.parent / "st.manifests"
    manifests = [CaptureManifest.from_dict(json.loads(p.read_text(encoding="utf-8")))
                 for p in sorted(mdir.glob("*.json"))] if mdir.is_dir() else []
    visible = list(store.records())
    for m in manifests:                                     # only fully published records are visible
        if m.capture_manifest_id not in visible:
            with pytest.raises(ArtifactUnavailable):
                ActivationReader(store).metadata(m.capture_manifest_id)
    committed_before = sum(len(store.journal(s)) for s in set(store.published_shards()) | set(store.staging_shards()))
    rep = recover_store(store)
    assert check_recovery_clean(store) == []
    assert not recover_store(store).changed()               # idempotent
    assert rep.unverifiable_blocks == [] and not rep.conflicts
    recovered = _check_blocks_against_reference(store, reference)
    assert recovered > 0 or committed_before == 0
    if point == "mid_block_write":
        assert rep.quarantined                               # the torn staging file is preserved, never published
    for m in manifests:
        rec = republish_trace(store, m, manifest_sha256(m), provenance_model())
        res = ActivationReader(store, strict=True)
        for x in rec.layers:
            out = res.read(m.capture_manifest_id, x.layer, x.stored.iter_positions())
            assert all(torch.equal(out.rows[p], reference[(m.attempt_id, x.layer, p)]) for p in out.positions)
            if rec.storage_status != "complete":
                assert rec.storage_failures[0].reason == "process_interrupted_before_commit"
                assert not rec.storage_failures[0].isolated_from_generation
        assert republish_trace(store, m, manifest_sha256(m), provenance_model()).storage_record_id == \
            rec.storage_record_id
    assert not recover_store(store).changed()
