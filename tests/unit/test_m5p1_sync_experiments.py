"""M5-P1 (ported in M5-P2): grouped synchronization (modes B and C) against the unchanged per-block reference (A).

These tests establish what the grouped modes preserve (native bits, coverage, logical content, verification, buffer
ownership, fail-closed recovery) and what they change (the pending-commitment window). M5-P2 changes, each documented
in docs/M5_P2_STORAGE_OPTIMIZATION_REPORT.md: the modes are named ``group_payload`` (B, diagnostic) and
``group_commit`` (C, supported) instead of ``experimental_*``; one writer class serves every mode; the supported
backend reads ``activation_group_commit/1`` journals itself (the M5-P1 ``GroupJournalStore`` is gone) and refuses the
experimental and any unknown format; the byte bound is split into logical and physical bounds. Real process
termination (``os._exit``) is used for every commitment boundary in
``test_process_crash_*``; everything else is in-process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.activations.store import FaultPoints
from selfcorr.activations.store import benchmark as bm
from selfcorr.activations.store.artifact import blocks_from_journal, build_and_publish, load_block
from selfcorr.activations.store.backend import ActivationStoreError, LocalActivationStore
from selfcorr.activations.store.encoding import bits_equal, native_encoding
from selfcorr.activations.store.writer import BlockWriter
from selfcorr.activations.store.reader import ActivationReader, ArtifactUnavailable
from selfcorr.activations.store.recovery import check_recovery_clean, recover_store
from selfcorr.activations.store.sink import STORAGE_IMPLEMENTATION, CaptureStorageConfig
from selfcorr.activations.store.sync_experiments import (CRASH_EXIT, SyncCase, logical_signature, verify_corpus,
                                                         write_case)
from selfcorr.contracts.activation_storage import (CaptureEvidenceRef, GroupCommitRecord, commit_id_of, group_file_name,
                                                   group_id_of)
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.reasoning_trace import reasoning_trace_id
from selfcorr.errors import ConfigError
from selfcorr.storage.ids import content_digest
from selfcorr.testing.capture_fixtures import manifest_for, requests, run_capture, tiny
from selfcorr.testing.storage_fixtures import (capture_config, manifest_sha256, new_store, provenance_model,
                                               reference_run, reference_vectors, storage_config, storage_sink)

B, C = "group_payload", "group_commit"
GroupJournalStore = LocalActivationStore          # M5-P2: the supported backend reads group journals
SMALL = dict(traces=2, layers=2, positions=32, hidden=64, block_rows=8, shard_max_bytes=8 << 10)  # 16 x 1 KiB blocks


def _case(name="t", **kw) -> SyncCase:
    return SyncCase(name=name, **{**SMALL, **kw})


# -- configuration and identity -------------------------------------------------------------------------------------------

def test_reference_digest_is_unchanged_and_grouped_modes_are_bound_to_identity():
    ref = CaptureStorageConfig()
    legacy = {k: v for k, v in asdict(ref).items() if not k.startswith("sync_") and k != "block_target_bytes"}
    assert ref.digest() == content_digest({"implementation": STORAGE_IMPLEMENTATION, **legacy})
    b = CaptureStorageConfig(sync_mode=B, sync_group_blocks=4)
    c = CaptureStorageConfig(sync_mode=C, sync_group_blocks=4)
    c16 = CaptureStorageConfig(sync_mode=C, sync_group_blocks=16)
    assert len({ref.digest(), b.digest(), c.digest(), c16.digest()}) == 4
    assert CaptureStorageConfig(sync_mode=C, sync_group_blocks=64, max_buffers=16).effective_sync_group_blocks == 15
    for bad in (dict(sync_mode="fast"), dict(sync_mode=C, max_buffers=1), dict(sync_group_blocks=0),
                dict(sync_mode=C, sync_group_max_age_s=0.0)):
        with pytest.raises(ConfigError):
            CaptureStorageConfig(**bad)


# -- logical equivalence ---------------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("kw,payload_syncs,journal", [
    (dict(), 16, 16),
    (dict(sync_mode=B, group_blocks=4), 4, 16),
    (dict(sync_mode=C, group_blocks=4), 4, 4),
    (dict(sync_mode=C, group_blocks=16), 2, 2),                       # shard boundary (8 blocks) closes groups
    (dict(sync_mode=C, group_blocks=16, group_logical_bytes=3 << 10), 6, 6),  # byte bound: 3 blocks (+2 per shard)
    (dict(sync_mode=B, group_blocks=4, writer="async"), 4, 16),
    (dict(sync_mode=C, group_blocks=4, writer="async"), 4, 4),
])
def test_grouped_modes_store_the_identical_logical_corpus(tmp_path, kw, payload_syncs, journal):
    ref = write_case(_case(), tmp_path / "a")
    want = logical_signature(verify_corpus(ref["_store"], _case()))
    r = write_case(_case(**kw), tmp_path / "x")
    got = verify_corpus(r["_store"], _case(**kw))
    assert got["bitwise_equal"] and logical_signature(got) == want
    assert r["sync"]["payload_syncs"] == payload_syncs and r["sync"]["journal_publications"] == journal
    assert all(x["storage_status"] == "complete" for x in got["traces"].values())


@pytest.mark.usefixtures("needs_torch")
def test_dtypes_keep_exact_native_bits(tmp_path):
    for dtype in ("bfloat16", "float16", "float32"):
        for kw in (dict(), dict(sync_mode=C, group_blocks=4)):
            r = write_case(_case(dtype=dtype, distribution="random_bits", **kw), tmp_path / f"{dtype}{len(kw)}")
            assert verify_corpus(r["_store"], _case(dtype=dtype, distribution="random_bits", **kw))["bitwise_equal"]


@pytest.mark.usefixtures("needs_torch")
def test_supported_backend_reads_group_v1_and_refuses_other_formats(tmp_path):
    """M5-P2 (P1-D2) replaces the M5-P1 ``test_reference_backend_fails_closed_on_group_journals``: group-commit v1 is
    now a supported journal format of the reference backend; the M5-P1 experimental kind and any unknown kind or
    version still fail closed."""
    r = write_case(_case(sync_mode=C, group_blocks=4), tmp_path / "x")
    sid = r["_store"].published_shards()[0]
    store = LocalActivationStore(tmp_path / "x" / "store")
    assert len(store.journal(sid)) == 8
    g = store.journal_dir(sid) / group_file_name(0, 3)
    for kind, version in (("activation_group_commit_experimental", 1), ("activation_group_commit", 2),
                          ("something_else", 1)):
        data = json.loads(g.read_text(encoding="utf-8"))
        data.update(kind=kind, version=version)
        bad = store.journal_dir(sid) / group_file_name(8, 9)
        bad.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ActivationStoreError, match="unsupported journal entry format"):
            store.journal(sid)
        bad.unlink()


# -- buffer ownership, bounded windows, no deadlock -----------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
def test_pending_group_holds_its_buffers_until_commit(tmp_path):
    seen = []

    def at_sync(group, **_):
        seen.append([(p.job.buffer.state, p.job.status) for p in group])

    write_case(_case(sync_mode=C, group_blocks=4), tmp_path / "x", faults=FaultPoints({"before_group_sync": at_sync}))
    assert seen and all(s == ("write_pending", "queued") for g in seen for s in g)


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("writer", ["sync", "async"])
def test_small_pool_closes_groups_instead_of_deadlocking(tmp_path, writer):
    r = write_case(_case(sync_mode=C, group_blocks=64, pool_buffers=3, max_pending_jobs=1, writer=writer),
                   tmp_path / "x")
    assert r["status"] == "measured"
    assert r["sync"]["max_uncommitted_blocks"] <= 3 and r["pool"]["peak_buffers"] <= 3
    assert "buffer_pool_pressure" in r["sync"]["flush_reasons"] or "shard_boundary" in r["sync"]["flush_reasons"]


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("writer", ["sync", "async"])
def test_elapsed_time_bound_closes_low_volume_groups(tmp_path, writer):
    case = _case(traces=1, layers=1, positions=64, sync_mode=C, group_blocks=64, max_age_s=0.05, submit_gap_s=0.02,
                 writer=writer)
    r = write_case(case, tmp_path / "x")
    assert r["status"] == "measured" and r["sync"]["flush_reasons"].get("age", 0) >= 1
    assert r["sync"]["group_latency_max_s"] < 0.05 + 0.25            # bound + one poll/submission interval + slack


@pytest.mark.usefixtures("needs_torch")
def test_group_failure_fails_every_pending_block_and_keeps_committed_ones(tmp_path):
    n = {"k": 0}

    def disk_error(**_):
        n["k"] += 1
        if n["k"] == 2:
            raise OSError(28, "No space left on device")

    r = write_case(_case(sync_mode=C, group_blocks=4), tmp_path / "x", faults=FaultPoints({"before_group_sync":
                                                                                          disk_error}))
    st = r["writer_stats"]
    assert r["status"] == "failed" and st["jobs_durable"] == 4 and st["jobs_failed"] == 4 and r["not_submitted"] == 8
    store = GroupJournalStore(tmp_path / "x" / "store")
    assert sum(len(store.journal(s)) for s in store.published_shards() + store.staging_shards()) == 4
    assert all(store.shard_manifest(s).size_bytes == 4 * 1024 for s in store.published_shards())


# -- group metadata validation and corruption --------------------------------------------------------------------------

def _staged_group_store(tmp_path, n_blocks=8) -> tuple[GroupJournalStore, str, Path]:
    """A store whose writer committed two groups and then stopped without publishing (a simulated crash state)."""
    store = GroupJournalStore(tmp_path / "st", create=True)
    enc = native_encoding("bfloat16")
    from selfcorr.activations.store.transfer import BufferPool, SynchronousTransfer
    from selfcorr.activations.store.writer import BlockJob

    pool = BufferPool(max_bytes=1 << 20, max_buffers=16)
    w = BlockWriter(store, lambda d: enc, sync_mode=C, group_blocks=4, group_logical_bytes=1 << 20, pool=pool,
                    shard_max_bytes=1 << 20, on_done=lambda j: j.buffer.release())
    case = bm.BenchCase(name="g", traces=1, layers=1, positions=8 * n_blocks, hidden=64, block_rows=8)
    rows = bm._rows(case, 0, 0)
    from selfcorr.activations.capture import tensor_sha256

    for i in range(n_blocks):
        chunk = rows[8 * i:8 * i + 8]
        shas = [tensor_sha256(r) for r in chunk]
        buf = pool.reserve(chunk.numel() * 2)
        buf.own_sources([(("s", "a", "n", 0, 8 * i + j), chunk[j], shas[j]) for j in range(8)])
        buf.begin_transfer(SynchronousTransfer())
        buf.complete_transfer()
        buf.release_sources()
        w.submit(BlockJob(job_id=f"j{i}", session_id="s", attempt_id="att_" + "0" * 24,
                          capture_manifest_id="cap_" + "0" * 23 + "1", trace_id=reasoning_trace_id("att_" + "0" * 24),
                          layer=0, positions=PositionSet.span(8 * i, 8 * i + 8), source_forwards=[0], buffer=buf,
                          logical_dtype="bfloat16", hidden_size=64, logical_sha256="", row_sha256=shas))
    store.test_writer = w                           # for contract checks on the pending state
    for sh in w._shards.values():                   # the "crash": the handle goes away, nothing is published
        sh._fh.close()
    sid = store.staging_shards()[0]
    return store, sid, store.journal_dir(sid)


def _rewrite_group(path: Path, mutate) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    for r in data["records"]:
        r["commit_id"] = commit_id_of(r)
    data["group_id"] = group_id_of(data)
    path.unlink()                                              # test-only replacement of an immutable record
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.usefixtures("needs_torch")
def test_internally_consistent_wrong_digest_is_never_trusted(tmp_path):
    store, sid, jdir = _staged_group_store(tmp_path)
    g2 = jdir / group_file_name(4, 7)

    def wrong(d):
        d["records"][1]["block"]["locator"]["physical_sha256"] = "f" * 64
    _rewrite_group(g2, wrong)
    GroupCommitRecord.model_validate(json.loads(g2.read_text(encoding="utf-8")))     # the metadata itself is valid
    rep = recover_store(store)
    assert len(rep.unverifiable_blocks) == 1 and rep.blocks_recovered == 7 and rep.quarantined
    assert check_recovery_clean(store) == []


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("damage", ["truncate_last_block", "flip_payload_byte"])
def test_missing_or_corrupted_constituent_bytes_are_preserved_not_recovered(tmp_path, damage):
    store, sid, _ = _staged_group_store(tmp_path)
    path = store.staging_path(sid)
    data = bytearray(path.read_bytes())
    if damage == "truncate_last_block":
        data = data[:-100]
    else:
        data[3 * 1024 + 10] ^= 0x40
    path.write_bytes(bytes(data))
    rep = recover_store(store)
    assert len(rep.unverifiable_blocks) == 1 and rep.blocks_recovered == 7
    assert len(rep.quarantined) == 1 and not recover_store(store).changed()


@pytest.mark.usefixtures("needs_torch")
def test_malformed_group_inventories_are_refused(tmp_path):
    store, sid, jdir = _staged_group_store(tmp_path)
    g1 = jdir / group_file_name(0, 3)
    data = json.loads(g1.read_text(encoding="utf-8"))
    bad = dict(data)
    bad["records"] = [data["records"][0], data["records"][2]]          # missing constituent / gap in sequences
    bad["group_id"] = group_id_of(bad)
    with pytest.raises(ValueError, match="consecutive"):
        GroupCommitRecord.model_validate(bad)
    ranges = json.loads(json.dumps(data))
    ranges["records"][1]["block"]["locator"]["offset"] += 7            # inconsistent byte ranges
    ranges["records"][1]["commit_id"] = commit_id_of(ranges["records"][1])
    ranges["group_id"] = group_id_of(ranges)
    with pytest.raises(ValueError):
        GroupCommitRecord.model_validate(ranges)
    (jdir / group_file_name(0, 2)).write_text(g1.read_text(encoding="utf-8"), encoding="utf-8")  # name/range mismatch
    with pytest.raises(ActivationStoreError, match="sequence range"):
        store.journal(sid)
    (jdir / group_file_name(0, 2)).unlink()
    dup = json.loads(g1.read_text(encoding="utf-8"))                   # sequence committed twice
    (jdir / "00000002.json").write_text(json.dumps(dup["records"][2]), encoding="utf-8")
    with pytest.raises(ActivationStoreError, match="committed twice"):
        store.journal(sid)
    (jdir / "00000002.json").unlink()
    assert len(store.journal(sid)) == 8                                # the intact journal reads again


# -- storage-backed capture integration ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model_tok(needs_models):
    return tiny()


@pytest.mark.parametrize("over", [dict(sync_mode=B, sync_group_blocks=4), dict(sync_mode=C, sync_group_blocks=4),
                                  dict(sync_mode=C, sync_group_blocks=16, writer="async"),
                                  dict(sync_mode=C, sync_group_blocks=8, sync_group_max_age_s=0.01)])
def test_storage_backed_capture_is_bitwise_the_reference(tmp_path, model_tok, over):
    model, tok = model_tok
    prompts, cap = [[5, 6, 7], [8, 9, 10, 11]], 6
    ref = reference_vectors(reference_run(model=model, tok=tok, prompts=prompts, cap=cap))
    cfg = capture_config()
    store = GroupJournalStore(tmp_path / "st", create=True)
    sink = storage_sink(store, cfg, storage_config(**over))
    run = run_capture(model, tok, requests(prompts, cap=cap), config=cfg, sink=sink)
    reader = ActivationReader(store, strict=True)
    for o in run.outcomes:
        m = manifest_for(o)
        rec = sink.finalize_completed(m, manifest_sha256(m), provenance_model())
        assert rec.storage_status == "complete"
        for x in rec.layers:
            res = reader.read(m.capture_manifest_id, x.layer, x.stored.iter_positions())
            assert all(bits_equal(res.rows[p], ref[(o.sequence_id, x.layer, p)]) for p in res.positions)
    st = sink.stats()
    assert st["storage_sync_mode"] == over["sync_mode"] and st["storage_sync_payload_syncs"] >= 1
    assert check_recovery_clean(store) == [] and not recover_store(store).changed()


# -- real process termination at every commitment boundary --------------------------------------------------------------

CRASH = [  # (point, hit, expected committed blocks of 16; G=4, 8 blocks per shard)
    ("before_block_write", 1, 0, "both"),          # before the first block is staged
    ("mid_block_write", 3, 0, "both"),             # during block writing (2 blocks pending in the group)
    ("after_block_append", 2, 0, "both"),          # between blocks within a pending group
    ("before_group_sync", 2, 4, "both"),           # payload staged, group not synchronized
    ("after_group_sync", 2, 4, "both"),            # synchronized, not yet committed
    ("group_journal_tmp_written", 2, 4, C),        # during temporary group-journal writing
    ("after_commit_record", 6, 6, B),              # mode B: part of a group's per-block records published
    ("after_group_commit", 2, 8, C),               # committed, before bookkeeping
    ("after_commit_record", 8, 8, B),
    ("after_shard_link", 1, 8, "both"),            # during shard finalization
    ("after_shard_manifest", 1, 8, "both"),        # after shard publication, before trace-index publication
    ("after_index_publish", 1, 16, "both"),        # after index publication, before trace-record publication
]
CASES = [(m, p, h, n) for p, h, n, which in CRASH for m in (B, C) if which in ("both", m)]


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode,point,hit,committed", CASES)
def test_process_crash_recovers_exactly_the_committed_blocks(tmp_path, mode, point, hit, committed):
    case = _case(sync_mode=mode, group_blocks=4)
    root = tmp_path / "run"
    proc = subprocess.run([sys.executable, "-m", "selfcorr.activations.store.sync_experiments", str(root),
                           json.dumps(asdict(case)), point, str(hit)], capture_output=True, text=True, timeout=300)
    assert proc.returncode == CRASH_EXIT, proc.stderr[-2000:]
    store = GroupJournalStore(root / "store")
    reader = ActivationReader(store)
    caps = [f"cap_{t + 1:024x}" for t in range(case.traces)]
    assert list(store.records()) == []                       # no trace record was published before the crash
    for cap in caps:
        with pytest.raises(ArtifactUnavailable):
            reader.metadata(cap)
    published_before = set(store.published_shards())
    staged = [s for s in store.staging_shards() if s not in published_before]
    staged_bytes = sum(store.staging_path(s).stat().st_size for s in staged)
    committed_staged_bytes = sum(1024 * len(store.journal(s)) for s in staged)
    rep = recover_store(store)
    assert check_recovery_clean(store) == [] and not rep.conflicts and rep.unverifiable_blocks == []
    assert not recover_store(store).changed()                # idempotent: nothing duplicated on a second pass
    # exactly the committed blocks are recovered, bit for bit, without duplicate coordinates
    order = [(t, L, s) for t in range(case.traces) for L in range(case.layers)
             for s in range(0, case.positions, case.block_rows)]
    got = []
    for sid in store.published_shards():
        size = store.shard_manifest(sid).size_bytes
        for rec in store.journal(sid):
            t = int(rec.attempt_id[4:], 16)
            rows = load_block(store, rec.block, rec.encoding, rec.hidden_size, shard_size=size)
            src = bm._rows(case.bench_case(), t, rec.block.layer)
            first = rec.block.positions.ranges[0][0]
            assert all(bits_equal(rows[i], src[first + i]) for i in range(rows.shape[0]))
            got.append((t, rec.block.layer, first))
    assert len(got) == len(set(got)) == committed
    assert sorted(got) == sorted(order[:committed])          # a prefix of the submission order: nothing invented
    # uncommitted staged bytes are preserved aside (quarantine), never trusted; fully committed staging is published
    assert bool(rep.quarantined) == (staged_bytes > committed_staged_bytes or (staged_bytes == 0 and bool(staged)))
    if point == "group_journal_tmp_written":
        assert any(p.name.endswith(".tmp") for p in (root / "store" / "journal").rglob("*"))   # never evidence
    # trace-level publication from the recovered evidence only (fully committed traces)
    for t, cap in enumerate(caps):
        attempt = f"att_{t:024x}"
        blocks, enc, hidden = blocks_from_journal(store, attempt_id=attempt)
        if len(blocks) == case.layers * case.positions // case.block_rows:
            rec, _ = build_and_publish(store, capture_manifest_id=cap, trace_id=reasoning_trace_id(attempt),
                                       attempt_id=attempt,
                                       evidence=CaptureEvidenceRef(kind="capture_manifest", sha256="0" * 64,
                                                                   capture_status="complete"),
                                       captured={L: PositionSet.span(0, case.positions) for L in range(case.layers)},
                                       hidden_size=hidden, encoding=enc, blocks=blocks, failures=[], unstored={},
                                       provenance=bm._provenance())
            assert rec.storage_status == "complete"
            res = ActivationReader(store, strict=True).read(cap, 1, range(case.positions))
            src = bm._rows(case.bench_case(), t, 1)
            assert all(bits_equal(res.rows[p], src[p]) for p in range(case.positions))
        else:
            with pytest.raises(ArtifactUnavailable):         # incomplete storage is never readable as complete
                ActivationReader(store).metadata(cap)


@pytest.mark.parametrize("mode", [B, C])
def test_sink_backpressure_never_waits_on_a_pending_group(tmp_path, model_tok, mode):
    """End-to-end guard: storage-backed capture under a tight memory budget, a grouped synchronous writer and no
    backpressure timeout completes, bitwise equal to the reference (the contract itself is checked directly by
    ``test_pending_excludes_the_pending_group``)."""
    import threading

    from selfcorr.activations.capture import CaptureConfig
    from selfcorr.testing.generation_fixtures import capture_policy

    model, tok = model_tok
    prompts, cap = [[5, 6, 7], [8, 9, 10, 11]], 6
    cfg = CaptureConfig(policy=capture_policy(scope="prompt_and_generated_processed"), max_vectors=12,
                        max_bytes=1 << 30)
    store = GroupJournalStore(tmp_path / "st", create=True)
    sink = storage_sink(store, cfg, storage_config(block_rows=4, sync_mode=mode, sync_group_blocks=15,
                                                   backpressure_timeout_s=None))
    box = {}

    def go():
        box["run"] = run_capture(model, tok, requests(prompts, cap=cap), config=cfg, sink=sink)

    th = threading.Thread(target=go, daemon=True)
    th.start()
    th.join(120)
    assert not th.is_alive(), "sink backpressure is waiting on a pending group"
    st = sink.stats()
    assert st["peak_vectors"] <= 12 and st["storage_sync_mode"] == mode
    ref = reference_vectors(reference_run(model=model, tok=tok, prompts=prompts, cap=cap))
    reader = ActivationReader(store, strict=True)
    for o in box["run"].outcomes:
        m = manifest_for(o)
        rec = sink.finalize_completed(m, manifest_sha256(m), provenance_model())
        assert rec.storage_status == "complete"
        for x in rec.layers:
            res = reader.read(m.capture_manifest_id, x.layer, x.stored.iter_positions())
            assert all(bits_equal(res.rows[p], ref[(o.sequence_id, x.layer, p)]) for p in res.positions)


@pytest.mark.usefixtures("needs_torch")
def test_pending_excludes_the_pending_group(tmp_path):
    """``pending()`` is what sink backpressure waits on. A pending group frees no sink capacity (its rows are already
    transferred) and, with the synchronous writer, nothing commits it while the sink waits; counting it could make
    backpressure wait indefinitely when no timeout is configured."""
    store, _sid, _ = _staged_group_store(tmp_path, n_blocks=2)
    w = store.test_writer
    assert w.mode == "sync" and w.pending() == 0 and w.pending_group_blocks() == 2
