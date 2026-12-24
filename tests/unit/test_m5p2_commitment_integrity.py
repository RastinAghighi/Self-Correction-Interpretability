"""M5-P2 C1: commitment authority. Ordinary exceptions around block and group commitment never destroy, hide or
downgrade committed original data (C1.4 items 1-12; section 15 group A).

Every assertion checks the AUTHORITATIVE evidence - journal records and the payload bytes they reference - not merely
exception types. The same scenarios run against the original M5-P1 code in ``scripts/m5p2_fault_reproduction.py``
(where they destroy committed bytes); here they must not.
"""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.activations.store import FaultPoints
from selfcorr.activations.store.artifact import blocks_from_journal, load_block, reconcile_blocks
from selfcorr.activations.store.backend import ActivationStoreError, LocalActivationStore, PublicationConflict
from selfcorr.activations.store.encoding import bits_equal, native_encoding, sha256
from selfcorr.activations.store.reader import ActivationReader, ArtifactUnavailable
from selfcorr.activations.store.recovery import check_recovery_clean, recover_store, republish_trace
from selfcorr.activations.store.sink import StorageRecordDeferred
from selfcorr.activations.store.writer import (ACCOUNTED, BlockWriter, StorageUnclassifiedFailure, UNCERTAIN)
from selfcorr.contracts.activation_storage import BlockLocator
from selfcorr.testing.storage_fixtures import (CRASH_EXIT, capture_config, manifest_sha256, new_store,
                                               provenance_model, reference_run, reference_vectors, storage_config,
                                               stored_run, verified_jobs)

A, B, C = "per_block", "group_payload", "group_commit"


class Boom(RuntimeError):
    """An ordinary, unexpected exception (unclassified)."""


def _writer(store, mode, pool, faults=None, **kw) -> BlockWriter:
    enc = native_encoding("bfloat16")
    grouped = mode != A
    return BlockWriter(store, lambda d: enc, sync_mode=mode, faults=faults or FaultPoints(), pool=pool,
                       group_blocks=kw.pop("group_blocks", 4 if grouped else 1),
                       group_logical_bytes=kw.pop("group_logical_bytes", 1 << 20) if grouped else None,
                       shard_max_bytes=kw.pop("shard_max_bytes", 1 << 20),
                       on_done=lambda j: j.buffer.release() if j.buffer.state in ("durable", "quarantined") else None,
                       **kw)


def _raise_at(point: str, hit: int, exc=Boom) -> FaultPoints:
    n = {"k": 0}

    def fn(**_):
        n["k"] += 1
        if n["k"] == hit:
            raise exc(f"injected at {point}#{hit}")
    return FaultPoints({point: fn})


def _run(w, jobs) -> list[str]:
    errors = []
    for j in jobs:
        try:
            w.submit(j)
        except Exception as exc:  # noqa: BLE001 - the scenario under test raises on purpose
            errors.append(type(exc).__name__)
    for step in (w.drain, lambda: w.finish_session("s"), w.close):
        try:
            step()
        except Exception as exc:  # noqa: BLE001
            errors.append(type(exc).__name__)
    return errors


def _evidence(root) -> dict:
    """block id -> (record, the bytes at its range verify against the record's physical checksum, file kind)."""
    store = LocalActivationStore(root)
    out = {}
    shard_ids = set(store.published_shards()) | set(store.staging_shards())
    jdir = root / "journal"
    shard_ids |= {p.name for p in jdir.iterdir()} if jdir.is_dir() else set()
    for sid in shard_ids:
        path = store.shard_path(sid) if store.shard_path(sid).exists() else store.staging_path(sid)
        for rec in store.journal(sid):
            loc = BlockLocator.model_validate(rec.block.locator)
            ok = False
            if path.exists():
                with open(path, "rb") as fh:
                    fh.seek(loc.offset)
                    data = fh.read(loc.length)
                ok = len(data) == loc.length and sha256(data) == loc.physical_sha256
            out[rec.block.block_id] = (rec, ok, "published" if path == store.shard_path(sid) else "staging")
    return out


def _manifest_ids(store) -> set:
    return {e.block_id for s in store.published_shards() for e in store.shard_manifest(s).blocks}


def _assert_committed_intact(root, jobs, sources):
    """Every journal-committed block: bytes verify, the job is durable or (uncertain) preserved, and the rows read
    back bit for bit; nothing a writer reported as failed is journal-committed."""
    ev = _evidence(root)
    assert ev and all(ok for _rec, ok, _k in ev.values()), "a journal-committed block's bytes were destroyed"
    store = LocalActivationStore(root)
    by_block = {j.block.block_id: (j, src) for j, src in zip(jobs, sources) if j.block is not None}
    for bid, (rec, _ok, kind) in ev.items():
        job, src = by_block[bid]
        assert job.status in ("durable", "uncertain"), f"committed block {bid} reported {job.status}"
        if kind == "published":
            assert bid in _manifest_ids(store)
            rows = load_block(store, rec.block, rec.encoding, rec.hidden_size)
            assert all(bits_equal(rows[i], src[i]) for i in range(src.shape[0]))
    assert not [j for j in jobs if j.status == "failed" and j.block is not None and j.block.block_id in ev]
    return ev


# -- 1/2: exceptions after commitment ----------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("exc", [Boom, OSError])
@pytest.mark.parametrize("mode,point,hit,committed", [(A, "after_commit_record", 3, 3),
                                                      (B, "after_commit_record", 3, 3),
                                                      (C, "after_group_commit", 1, 4)])
def test_exception_after_commitment_keeps_every_committed_block(tmp_path, mode, point, hit, committed, exc):
    store = new_store(tmp_path / "st")
    jobs, pool, src = verified_jobs(8)
    w = _writer(store, mode, pool, _raise_at(point, hit, exc))
    errors = _run(w, jobs)
    assert errors and w.state == ("failed" if exc is OSError else "failed_unclassified")
    ev = _assert_committed_intact(store.root, jobs, src)
    assert len(ev) == committed and sum(j.status == "durable" for j in jobs) == committed
    assert all(j.commit_state == ACCOUNTED for j in jobs if j.status == "durable")
    assert store.staging_shards() == [] and _manifest_ids(store) == set(ev)
    rep = recover_store(store)
    assert not rep.conflicts and not rep.changed() and check_recovery_clean(store) == []


# -- 3/9: partial in-memory group accounting ---------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", [B, C])
def test_partial_group_accounting_preserves_later_members(tmp_path, mode):
    """Bookkeeping fails for the 2nd member of a group; the later members (committed by the journal, not yet
    registered in memory) must be accounted, not truncated (C1.4 items 3 and 9)."""
    store = new_store(tmp_path / "st")
    jobs, pool, src = verified_jobs(8)
    w = _writer(store, mode, pool)
    orig, n = w._account, {"k": 0}

    def account(p):
        n["k"] += 1
        if n["k"] == 2:
            raise Boom("bookkeeping failed between members")
        return orig(p)
    w._account = account
    _run(w, jobs)
    ev = _assert_committed_intact(store.root, jobs, src)
    if mode == C:                                    # the whole first group is committed by one record
        assert len(ev) == 4 and [j.status for j in jobs[:4]] == ["durable"] * 4
    else:                                            # per-block records: members after the failure were not attempted
        assert len(ev) == 2 and [j.status for j in jobs[:2]] == ["durable"] * 2
    assert w.stats["reconciliations"] == 1 and store.staging_shards() == []


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", [A, C])
def test_exception_in_completion_callback_never_downgrades(tmp_path, mode):
    store = new_store(tmp_path / "st")
    jobs, pool, src = verified_jobs(8)
    w = _writer(store, mode, pool)
    n = {"k": 0}

    def on_done(job):
        if job.buffer.state in ("durable", "quarantined"):
            job.buffer.release()
        if job.status == "durable":
            n["k"] += 1
            if n["k"] == 3:
                raise OSError(5, "accounting failed")
    w.on_done = on_done
    _run(w, jobs)
    ev = _assert_committed_intact(store.root, jobs, src)
    assert len(ev) >= 3 and all(jobs[i].status == "durable" for i in range(3))


# -- 4: exception followed by cleanup ----------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", [A, B, C])
def test_cleanup_after_a_post_commit_exception_never_truncates(tmp_path, mode):
    store = new_store(tmp_path / "st")
    jobs, pool, src = verified_jobs(8)
    point = "after_group_commit" if mode == C else "after_commit_record"
    w = _writer(store, mode, pool, _raise_at(point, 2 if mode == C else 6, OSError))
    for j in jobs:
        try:
            w.submit(j)
        except Exception:  # noqa: BLE001
            pass
    before = {bid: ok for bid, (_r, ok, _k) in _evidence(store.root).items()}
    for _ in range(2):                               # repeated cleanup is harmless
        w.drain()
        w.finish_session("s")
        w.close()
    after = _assert_committed_intact(store.root, jobs, src)
    assert set(after) == set(before) and len(after) == (8 if mode == C else 6)
    sizes = [store.shard_manifest(s).size_bytes for s in store.published_shards()]
    assert sum(sizes) == len(after) * 1024           # committed bytes exactly, never-committed tail dropped


def test_protected_bytes_cannot_be_truncated(tmp_path):
    store = new_store(tmp_path / "st")
    shard = store.open_staging_shard(store.new_shard_id())
    shard.append(b"x" * 100)
    shard.protected_end = 100                        # a publication was attempted for these bytes
    with pytest.raises(ActivationStoreError, match="protected end"):
        shard.truncate(10)
    shard.sealed = "uncertain"
    with pytest.raises(ActivationStoreError, match="sealed"):
        shard.truncate(100)
    with pytest.raises(ActivationStoreError, match="sealed"):
        shard.append(b"y")
    shard.close()


# -- 5/7: retry and uncertain publication outcomes ----------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", [A, C])
def test_ambiguous_publication_is_reconciled_from_the_journal(tmp_path, mode):
    """The record IS published but the caller sees an error: the block is committed (durable), never failed."""
    store = new_store(tmp_path / "st")
    jobs, pool, src = verified_jobs(8)
    name = "commit_group" if mode == C else "commit_block"
    orig, n = getattr(store, name), {"k": 0}

    def ambiguous(rec, *a, **kw):
        out = orig(rec, *a, **kw)
        n["k"] += 1
        if n["k"] == 1:
            raise OSError(5, "link succeeded, error reported")
        return out
    setattr(store, name, ambiguous)
    _run(_writer(store, mode, pool), jobs)
    ev = _assert_committed_intact(store.root, jobs, src)
    assert len(ev) == (4 if mode == C else 1)
    sid = next(iter(ev.values()))[0].shard_id
    if mode == A:                                    # exact retry of the ambiguous publication: idempotent
        assert store.commit_block(store.journal(sid)[0]) is False
    else:
        from selfcorr.contracts.activation_storage import GroupCommitRecord
        g = GroupCommitRecord.model_validate(json.loads(next(store.journal_dir(sid).glob("group-*")).read_bytes()))
        assert store.commit_group(g) is False
    assert len(store.journal(sid)) == len(ev)       # nothing duplicated


@pytest.mark.usefixtures("needs_torch")
def test_exact_retry_is_idempotent_and_conflicting_retry_is_refused(tmp_path):
    from selfcorr.contracts.activation_storage import GroupCommitRecord, commit_id_of, group_id_of

    store = new_store(tmp_path / "st")
    jobs, pool, _src = verified_jobs(4)
    _run(_writer(store, C, pool), jobs)
    sid = store.published_shards()[0]
    jfile = next(store.journal_dir(sid).glob("group-*.json"))
    before = jfile.read_bytes()
    g = GroupCommitRecord.model_validate(json.loads(before))
    assert store.commit_group(g) is False            # identical: idempotent
    data = json.loads(before)
    data["records"][0]["session_id"] = "forged"
    data["records"][0]["commit_id"] = commit_id_of(data["records"][0])
    data["group_id"] = group_id_of(data)
    with pytest.raises(PublicationConflict):         # different content for the same group slot: refused
        store.commit_group(GroupCommitRecord.model_validate(data))
    assert jfile.read_bytes() == before
    # a per-block file claiming a group-held sequence makes the journal fail closed (never "resolved")
    (store.journal_dir(sid) / "00000000.json").write_text(json.dumps(data["records"][0]), encoding="utf-8")
    with pytest.raises(ActivationStoreError, match="committed twice"):
        store.journal(sid)


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", [A, C])
def test_uncertain_outcome_seals_preserves_and_defers_to_recovery(tmp_path, mode):
    """The journal cannot be read after a post-publication exception: the outcome is uncertain. The shard is sealed
    (no truncation, no publication), the jobs are ``uncertain`` (never failed, never durable-and-published), and
    recovery publishes exactly the committed blocks."""
    store = new_store(tmp_path / "st")
    jobs, pool, src = verified_jobs(8)
    point = "after_group_commit" if mode == C else "after_commit_record"
    w = _writer(store, mode, pool, _raise_at(point, 1, OSError))

    def unreadable(*_a, **_k):
        raise ActivationStoreError("journal unreadable (injected)")
    store.journal_lookup = unreadable
    _run(w, jobs)
    (sid,) = store.staging_shards()
    staged = store.staging_path(sid).read_bytes()
    ev = _evidence(store.root)
    expect = 4 if mode == C else 1
    assert len(ev) == expect and all(ok for _r, ok, _k in ev.values())
    assert [j.status for j in jobs[:expect]] == ["uncertain"] * expect
    assert all(j.commit_state == UNCERTAIN for j in jobs[:expect])
    assert all(j.buffer.state == "released" for j in jobs[:expect])        # payload preserved on disk, not in memory
    assert store.published_shards() == [] and sid in w.unpublished and w.stats["shards_sealed"] == 1
    assert len(staged) >= expect * 1024                                     # nothing truncated
    del store.journal_lookup
    rep = recover_store(LocalActivationStore(store.root))
    assert rep.blocks_recovered == expect and not rep.conflicts
    store2 = LocalActivationStore(store.root)
    blocks, enc, hidden = blocks_from_journal(store2, attempt_id=jobs[0].attempt_id)
    assert len(blocks) == expect
    for b in blocks:
        i = next(k for k, j in enumerate(jobs) if j.positions == b.positions)
        assert all(bits_equal(r, s) for r, s in zip(load_block(store2, b, enc, hidden), src[i]))


@pytest.mark.usefixtures("needs_torch")
def test_conflicting_record_at_the_sequence_is_never_overwritten(tmp_path):
    """Another record already holds the sequence (a conflicting publication): the writer refuses it, seals the
    shard and reports the block uncertain; the existing record and the payload are preserved."""
    store = new_store(tmp_path / "st")
    jobs, pool, _src = verified_jobs(2)
    orig = store.commit_block
    held: dict = {}

    def conflicting(rec):
        from selfcorr.contracts.activation_storage import commit_id_of
        data = rec.model_dump(mode="json")
        data["session_id"] = "someone-else"
        data.pop("commit_id")
        other = type(rec).model_validate({**data, "commit_id": commit_id_of(data)})
        orig(other)
        held["rec"] = other
        return orig(rec)                             # raises PublicationConflict
    store.commit_block = conflicting
    w = _writer(store, A, pool)
    _run(w, jobs)
    (sid,) = store.staging_shards()
    assert jobs[0].status == "uncertain" and w.state == "failed" and w.unpublished
    assert store.journal(sid)[0].commit_id == held["rec"].commit_id       # the existing record is untouched


# -- 6/10/11: recovery, duplicates, completeness through the sink -------------------------------------------------------

@pytest.fixture(scope="module")
def ref():
    return reference_vectors(reference_run())


@pytest.mark.usefixtures("needs_models")
@pytest.mark.parametrize("sync_mode", [A, C])
def test_post_commit_exception_in_capture_storage_is_never_a_loss(tmp_path, ref, sync_mode):
    """Through the storage-backed sink: an ordinary (classified) exception right after commitment disables storage
    for LATER vectors only; every committed block is stored, readable bit for bit, and the record never claims more
    (or less) than what is durably stored (items 6, 10, 11)."""
    point = "after_group_commit" if sync_mode == C else "after_commit_record"
    store = new_store(tmp_path / "st", faults=_raise_at(point, 2, OSError))
    scfg = storage_config(sync_mode=sync_mode, **({"sync_group_blocks": 4} if sync_mode == C else {}))
    _run_, sink, ms, recs = stored_run(store, scfg=scfg)
    reader = ActivationReader(store, strict=True)
    committed = {(r.attempt_id, r.block.layer, p) for s in store.published_shards() for r in store.journal(s)
                 for p in r.block.positions.iter_positions()}
    stored = set()
    for m, rec in zip(ms, recs):
        assert rec.storage_status in ("partial", "failed", "complete")
        for x in rec.layers:
            res = reader.read(m.capture_manifest_id, x.layer, x.stored.iter_positions())
            for p in res.positions:
                assert bits_equal(res.rows[p], ref[(m.attempt_id, x.layer, p)])
                stored.add((m.attempt_id, x.layer, p))
        if rec.storage_status != "complete":
            assert rec.storage_failures and all(f.isolated_from_generation for f in rec.storage_failures)
    assert stored == committed                       # no false completeness, nothing committed hidden
    keys = [(m.attempt_id, b.layer, p) for m in ms
            for b in reconcile_blocks(blocks_from_journal(store, attempt_id=m.attempt_id)[0])
            for p in b.positions.iter_positions()]
    assert len(keys) == len(set(keys))               # no duplicate coordinates
    assert not recover_store(store).changed() and check_recovery_clean(store) == []


@pytest.mark.usefixtures("needs_models")
def test_unpublishable_committed_blocks_defer_the_record_to_recovery(tmp_path, ref):
    """Shard publication fails twice (also the idempotent retry): committed blocks are neither claimed stored nor
    downgraded into failures - the trace record is deferred and later built by recovery from the journal."""
    n = {"k": 0}

    def link_fails(**_):
        n["k"] += 1
        if n["k"] <= 2:
            raise OSError(5, "publication failed")
    store = new_store(tmp_path / "st", faults=FaultPoints({"after_shard_link": link_fails}))
    run, sink, _ms, _recs = stored_run(store, scfg=storage_config(sync_mode=C, sync_group_blocks=4,
                                                                  shard_max_bytes=1 << 20), finalize=False)
    from selfcorr.testing.capture_fixtures import manifest_for
    ms = [manifest_for(o) for o in run.outcomes]
    deferred = 0
    for m in ms:
        try:
            sink.finalize_completed(m, manifest_sha256(m), provenance_model())
        except StorageRecordDeferred:
            deferred += 1
            with pytest.raises(ArtifactUnavailable):
                ActivationReader(store).metadata(m.capture_manifest_id)
    assert deferred >= 1 and sink.writer.stats["publication_retries"] >= 1
    store.faults = FaultPoints()
    rep = recover_store(store)
    assert not rep.conflicts and check_recovery_clean(store) == []
    for m in ms:
        rec = republish_trace(store, m, manifest_sha256(m), provenance_model())
        res = ActivationReader(store, strict=True)
        for x in rec.layers:
            out = res.read(m.capture_manifest_id, x.layer, x.stored.iter_positions())
            assert all(bits_equal(out.rows[p], ref[(m.attempt_id, x.layer, p)]) for p in out.positions)
        assert republish_trace(store, m, manifest_sha256(m), provenance_model()).storage_record_id == \
            rec.storage_record_id


@pytest.mark.usefixtures("needs_torch")
def test_unclassified_post_commit_exception_fails_closed_in_sync_mode(tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, src = verified_jobs(4)
    w = _writer(store, C, pool, _raise_at("after_group_commit", 1, Boom))
    for j in jobs[:3]:
        w.submit(j)
    with pytest.raises(StorageUnclassifiedFailure):
        w.submit(jobs[3])                           # the 4th block closes the group: the failure surfaces here
    assert w.state == "failed_unclassified" and all(j.status == "durable" for j in jobs)
    w.close()
    _assert_committed_intact(store.root, jobs, src)


@pytest.mark.usefixtures("needs_torch")
def test_recovery_reports_a_manifest_that_omits_a_committed_block(tmp_path):
    """The M5-P1 failure mode (a published manifest silently omitting journal-committed blocks) is now detected."""
    store = new_store(tmp_path / "st")
    jobs, pool, _src = verified_jobs(4)
    _run(_writer(store, A, pool), jobs)
    sid = store.published_shards()[0]
    mpath = store.shard_manifest_path(sid)
    data = json.loads(mpath.read_bytes())
    data["blocks"] = data["blocks"][:2]              # test-only tampering with an immutable manifest
    mpath.unlink()
    mpath.write_text(json.dumps(data), encoding="utf-8")
    rep = recover_store(store)
    assert len(rep.conflicts) == 2 and all("missing from its published manifest" in c for c in rep.conflicts)


# -- 12: process termination after authoritative publication (sink level, supported mode C) -------------------------

@pytest.mark.usefixtures("needs_models")
@pytest.mark.parametrize("point,hit", [("after_group_commit", 1), ("after_group_commit", 3),
                                       ("group_journal_tmp_written", 2), ("after_shard_link", 1)])
def test_process_kill_with_group_commit_recovers_only_verified_originals(tmp_path, ref, point, hit):
    root = tmp_path / "st"
    new_store(root)
    proc = subprocess.run([sys.executable, "-m", "selfcorr.testing.storage_fixtures", str(root), point, str(hit),
                           "sync:group_commit"], capture_output=True, text=True, timeout=300)
    assert proc.returncode == CRASH_EXIT, proc.stderr[-2000:]
    store = LocalActivationStore(root)
    from selfcorr.contracts.capture import CaptureManifest
    mdir = root.parent / "st.manifests"
    manifests = [CaptureManifest.from_dict(json.loads(p.read_text(encoding="utf-8")))
                 for p in sorted(mdir.glob("*.json"))] if mdir.is_dir() else []
    rep = recover_store(store)
    assert check_recovery_clean(store) == [] and not rep.conflicts and rep.unverifiable_blocks == []
    assert not recover_store(store).changed()
    for m in manifests:
        rec = republish_trace(store, m, manifest_sha256(m), provenance_model())
        res = ActivationReader(store, strict=True)
        for x in rec.layers:
            out = res.read(m.capture_manifest_id, x.layer, x.stored.iter_positions())
            assert all(torch.equal(out.rows[p], ref[(m.attempt_id, x.layer, p)]) for p in out.positions)
            if rec.storage_status != "complete":
                assert rec.storage_failures[0].reason == "process_interrupted_before_commit"
