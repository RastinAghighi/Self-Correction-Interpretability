"""M5-P2 C2 and P1-D1/P1-D3: exact group and shard bounds, admission control, age semantics, block sizing, identity
binding, exposure accounting (section 15 groups B and C).

Bounds are checked on the AUTHORITATIVE group records in the journal (logical and physical bytes, block counts) and on
published shard sizes, under nonuniform, compressed and expanded workloads.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict

import pytest

from selfcorr.activations.store import FaultPoints
from selfcorr.activations.store.backend import LocalActivationStore
from selfcorr.activations.store.encoding import native_encoding
from selfcorr.activations.store.sink import STORAGE_IMPLEMENTATION, CaptureStorageConfig
from selfcorr.activations.store.transfer import BufferPool
from selfcorr.activations.store.writer import BlockWriter, WriterUnavailable
from selfcorr.contracts.activation_storage import GroupCommitRecord
from selfcorr.errors import ConfigError
from selfcorr.storage.ids import content_digest
from selfcorr.testing.storage_fixtures import new_store, verified_jobs

C = "group_commit"


def _writer(store, pool, *, codec=None, mode="sync", sync_mode=C, **kw) -> BlockWriter:
    enc = native_encoding("bfloat16", codec=codec)
    return BlockWriter(store, lambda d: enc, sync_mode=sync_mode, mode=mode, pool=pool,
                       on_done=lambda j: j.buffer.release() if j.buffer.state in ("durable", "quarantined") else None,
                       **kw)


def _groups(store) -> list[GroupCommitRecord]:
    out = []
    for sid in sorted(set(store.published_shards()) | set(store.staging_shards())):
        for p in sorted(store.journal_dir(sid).glob("group-*.json")):
            out.append(GroupCommitRecord.model_validate(json.loads(p.read_bytes())))
    return out


def _check_bounds(store, w, *, blocks, logical, physical, shard):
    gs = _groups(store)
    for g in gs:
        assert len(g.records) <= blocks
        assert g.logical_nbytes <= logical
        assert g.payload_end - g.payload_start <= physical
        assert (g.commitment.max_blocks, g.commitment.max_logical_bytes, g.commitment.max_physical_bytes) == \
            (w.group_blocks, w.group_logical_bytes, w.group_physical_bytes)
    for sid in store.published_shards():
        assert store.shard_manifest(sid).size_bytes <= shard
    st = w.sync_stats
    assert st["peak_group_blocks"] <= blocks and st["peak_group_logical_bytes"] <= logical
    assert st["peak_group_physical_bytes"] <= physical
    assert max(st["group_logical_bytes"], default=0) <= logical
    assert max(st["group_physical_bytes"], default=0) <= physical
    return gs


def _submit_all(w, jobs):
    for j in jobs:
        w.submit(j)
    w.drain()
    w.finish_session("s")
    w.close()


# -- B: group limits ------------------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("sizes,logical,expect", [
    ([8, 8, 8, 8], 4096, [4]),                       # exact boundary: 4 x 1 KiB == 4 KiB
    ([8, 8, 8, 8], 4095, [3, 1]),                    # one-byte overshoot is never admitted
    ([12, 12, 12, 2], 4096, [2, 2]),                 # nonuniform: the 3rd 1.5 KiB block would cross 4 KiB
    ([30, 4, 4], 3840, [1, 2]),                      # the 3.75 KiB + 0.5 KiB example (3.8 MiB + 0.5 MiB scaled)
    ([1, 30, 1, 1, 1], 4096, [3, 2]),                # 128 + 3840 + 128 == 4096 exactly: full, flushed
])
def test_nonuniform_blocks_never_exceed_the_logical_bound(tmp_path, sizes, logical, expect):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(len(sizes), sizes=sizes)
    w = _writer(store, pool, group_blocks=64, group_logical_bytes=logical, group_physical_bytes=logical)
    _submit_all(w, jobs)
    gs = _check_bounds(store, w, blocks=64, logical=logical, physical=logical, shard=w.shard_max_bytes)
    assert [len(g.records) for g in gs] == expect and all(j.status == "durable" for j in jobs)


@pytest.mark.usefixtures("needs_torch")
def test_block_count_bound(tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(10, rows=1)
    w = _writer(store, pool, group_blocks=3, group_logical_bytes=1 << 20)
    _submit_all(w, jobs)
    assert [len(g.records) for g in _groups(store)] == [3, 3, 3, 1]
    assert w.sync_stats["flush_reasons"]["group_blocks"] == 3


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("codec,kind", [("zlib:6", "repeated"), ("zlib:6", "random_bits"), ("lzma:6", "random_bits")])
def test_logical_and_physical_bounds_are_independent(tmp_path, codec, kind):
    """Compression shrinks physical bytes (the logical bound binds); incompressible data plus codec headers EXPANDS
    them (the physical bound binds). Both hold for every committed group."""
    store = new_store(tmp_path / "st")
    sizes = [8, 3, 8, 5, 8, 8, 1, 8, 8, 2, 8, 8]
    jobs, pool, _ = verified_jobs(len(sizes), sizes=sizes, kind=kind)
    logical, physical = 3 << 10, (3 << 10) + 64
    w = _writer(store, pool, codec=codec, group_blocks=64, group_logical_bytes=logical,
                group_physical_bytes=physical)
    _submit_all(w, jobs)
    gs = _check_bounds(store, w, blocks=64, logical=logical, physical=physical, shard=w.shard_max_bytes)
    phys = [g.payload_end - g.payload_start for g in gs]
    if kind == "random_bits":
        assert any(p > g.logical_nbytes for p, g in zip(phys, gs))         # expansion really happened
    else:
        assert all(p < g.logical_nbytes for p, g in zip(phys, gs))         # compression really happened
    reasons = w.sync_stats["flush_reasons"]
    assert any(r.startswith("admission_") or r.startswith("group_") for r in reasons)


@pytest.mark.usefixtures("needs_torch")
def test_physical_bound_tighter_than_logical_is_admitted_on_physical_size(tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(8, kind="random_bits")
    w = _writer(store, pool, codec="zlib:1", group_blocks=64, group_logical_bytes=8 << 10,
                group_physical_bytes=(3 << 10) + 32)
    _submit_all(w, jobs)
    _check_bounds(store, w, blocks=64, logical=8 << 10, physical=(3 << 10) + 32, shard=w.shard_max_bytes)
    assert "admission_physical_bytes" in w.sync_stats["flush_reasons"]


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("sync_mode,bound", [(C, "group_logical"), (C, "group_physical"), (C, "shard"),
                                             ("per_block", "shard")])
def test_oversized_single_block_is_rejected_explicitly(tmp_path, bound, sync_mode):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(2, sizes=[8, 40])                      # 1 KiB, then 5 KiB
    kw = dict(group_blocks=4, group_logical_bytes=1 << 20, group_physical_bytes=1 << 20, shard_max_bytes=1 << 20) \
        if sync_mode == C else dict(shard_max_bytes=1 << 20)
    kw[{"group_logical": "group_logical_bytes", "group_physical": "group_physical_bytes",
        "shard": "shard_max_bytes"}[bound]] = 4096
    if bound == "group_logical":
        kw["group_physical_bytes"] = 1 << 20
    w = _writer(store, pool, sync_mode=sync_mode, **kw)
    w.submit(jobs[0])
    w.submit(jobs[1])
    assert jobs[1].status == "failed" and "exceeds" in jobs[1].failure["error"] and w.state == "failed"
    assert jobs[1].failure["classification"] == "storage_io"
    with pytest.raises(WriterUnavailable):
        w.submit(verified_jobs(1, start=100)[0][0])
    w.close()
    assert jobs[0].status == "durable"                                   # the earlier block is unaffected
    assert all(store.shard_manifest(s).size_bytes == 1024 for s in store.published_shards())


@pytest.mark.usefixtures("needs_torch")
def test_shard_boundary_closes_the_group_and_no_shard_is_exceeded(tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(9)
    w = _writer(store, pool, group_blocks=16, group_logical_bytes=1 << 20, shard_max_bytes=4096 + 512)
    _submit_all(w, jobs)
    gs = _check_bounds(store, w, blocks=16, logical=1 << 20, physical=1 << 20, shard=4096 + 512)
    assert sorted(len(g.records) for g in gs) == [1, 4, 4] and len({g.shard_id for g in gs}) == 3
    assert all(len({r.shard_id for r in g.records}) == 1 for g in gs)
    assert w.sync_stats["flush_reasons"].get("shard_boundary", 0) >= 2


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_buffer_pressure_closes_groups_without_deadlock(tmp_path, mode):
    store = new_store(tmp_path / "st")
    pool = BufferPool(max_bytes=4096, max_buffers=3)                     # room for 3 blocks of 1 KiB
    w = _writer(store, pool, mode=mode, group_blocks=16, group_logical_bytes=1 << 20, max_pending_jobs=1)
    done = []
    for i in range(10):
        (job,), _p, _ = verified_jobs(1, start=8 * i, pool=pool)          # reserved while a group holds buffers
        w.submit(job, timeout=10)
        done.append(job)
    assert w.drain(10)
    w.finish_session("s")
    w.close()
    assert all(j.status == "durable" for j in done) and pool.stats()["peak_buffers"] <= 3
    assert w.sync_stats["flush_reasons"].get("buffer_pool_pressure", 0) >= 1


@pytest.mark.usefixtures("needs_torch")
def test_age_trigger_flushes_a_low_volume_group_in_sync_mode(tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(1)
    w = _writer(store, pool, group_blocks=16, group_logical_bytes=1 << 20, max_age_s=0.05)
    w.submit(jobs[0])
    assert jobs[0].status == "queued" and w.pending_group_blocks() == 1
    w.poll()                                                             # younger than the trigger: kept open
    assert w.pending_group_blocks() == 1
    time.sleep(0.08)
    w.poll()                                                             # a safe boundary after the trigger
    assert jobs[0].status == "durable" and w.sync_stats["flush_reasons"] == {"age": 1}
    age = w.sync_stats["group_age_at_flush_s"][0]
    assert age >= 0.05                                                   # reported, never claimed to be 100 ms
    w.close()


@pytest.mark.usefixtures("needs_torch")
def test_age_trigger_flushes_without_a_further_block_in_async_mode(tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(1)
    w = _writer(store, pool, mode="async", group_blocks=16, group_logical_bytes=1 << 20, max_age_s=0.05)
    w.submit(jobs[0])
    deadline = time.monotonic() + 5
    while jobs[0].status == "queued" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert jobs[0].status == "durable" and w.sync_stats["flush_reasons"] == {"age": 1}
    assert 0.05 <= w.sync_stats["group_age_at_flush_s"][0] < 0.05 + 1.0
    w.close()


# -- C: ownership and concurrency -------------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
def test_shutdown_commits_an_open_group_also_on_cancel(tmp_path):
    for cancel in (False, True):
        store = new_store(tmp_path / f"st{cancel}")
        jobs, pool, _ = verified_jobs(3)
        w = _writer(store, pool, mode="async", group_blocks=16, group_logical_bytes=1 << 20)
        for j in jobs:
            w.submit(j)
        deadline = time.monotonic() + 5
        while w.pending() and time.monotonic() < deadline:
            time.sleep(0.005)
        w.close(cancel=cancel, timeout=10)
        assert all(j.status == "durable" for j in jobs) and len(store.published_shards()) == 1


@pytest.mark.usefixtures("needs_torch")
def test_no_session_completion_while_a_group_is_committing(tmp_path):
    gate, entered = threading.Event(), threading.Event()

    def hold(**_):
        entered.set()
        gate.wait(10)
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(4)
    w = _writer(store, pool, mode="async", group_blocks=4, group_logical_bytes=1 << 20,
                faults=FaultPoints({"before_group_sync": hold}))
    for j in jobs:
        w.submit(j)
    assert entered.wait(5)
    assert w.finish_session("s") is not None                             # refused: commitment still pending
    assert store.published_shards() == []
    gate.set()
    assert w.drain(10) and w.finish_session("s") is None
    assert all(j.status == "durable" for j in jobs)
    w.close()


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_permanent_failure_with_an_open_group_unblocks_the_producer(tmp_path, mode):
    def disk_full(**_):
        raise OSError(28, "No space left on device")
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(6)
    w = _writer(store, pool, mode=mode, group_blocks=4, group_logical_bytes=1 << 20,
                faults=FaultPoints({"before_group_sync": disk_full}))
    raised = 0
    for j in jobs:
        try:
            w.submit(j, timeout=5)
        except WriterUnavailable:
            raised += 1
    assert w.drain(5)                                                    # never hangs on the failed group
    w.close(timeout=5)
    assert w.state == "failed"
    if mode == "sync":                                                   # later submissions are refused ...
        assert raised >= 1 and all(j.status in ("failed", "queued") for j in jobs)
    else:                                                                # ... or terminate as not written
        assert all(j.status == "failed" for j in jobs)
    assert not any(j.status == "durable" for j in jobs)
    assert all(j.buffer.state == "released" for j in jobs if j.status == "failed")
    assert store.published_shards() == [] and store.staging_shards() == []    # nothing committed, nothing kept


# -- P1-D1/P1-D3 configuration, identity, block sizing -----------------------------------------------------------------

def test_reference_identity_is_unchanged_and_new_settings_are_bound():
    ref = CaptureStorageConfig()
    legacy = {k: v for k, v in asdict(ref).items() if not k.startswith("sync_") and k != "block_target_bytes"}
    assert ref.digest() == content_digest({"implementation": STORAGE_IMPLEMENTATION, **legacy})
    prov = CaptureStorageConfig.provisional_offline()
    assert (prov.sync_mode, prov.sync_group_blocks, prov.sync_group_logical_bytes, prov.sync_group_max_age_s,
            prov.block_target_bytes) == (C, 16, 4 << 20, 0.1, 256 << 10)
    assert prov.effective_group_physical_bytes == (4 << 20) * 17 // 16
    assert prov.effective_sync_group_blocks == 16                       # the approved bound is the effective one
    base = dict(sync_mode=C, sync_group_blocks=8)
    variants = [CaptureStorageConfig(**base), CaptureStorageConfig(**base, sync_group_logical_bytes=2 << 20),
                CaptureStorageConfig(**base, sync_group_physical_bytes=5 << 20),
                CaptureStorageConfig(**base, sync_group_max_age_s=0.1),
                CaptureStorageConfig(**base, block_target_bytes=256 << 10),
                CaptureStorageConfig(**base, max_pending_blocks=4), CaptureStorageConfig(**base, max_buffers=8),
                CaptureStorageConfig(sync_mode="group_payload", sync_group_blocks=8), ref, prov,
                CaptureStorageConfig(block_target_bytes=256 << 10)]
    assert len({v.digest() for v in variants}) == len(variants)          # every consequential setting is bound


@pytest.mark.parametrize("bad", [
    dict(sync_mode="experimental_group_commit"), dict(sync_mode="fast"),
    dict(sync_group_blocks=4),                                           # group bounds without a grouped mode
    dict(sync_mode=C, sync_group_physical_bytes=1 << 20),                # physical below logical (4 MiB)
    dict(sync_mode=C, sync_group_logical_bytes=64 << 20),                # not below the buffer pool
    dict(sync_mode=C, max_buffers=1), dict(sync_mode=C, sync_group_max_age_s=0.0),
    dict(block_target_bytes=0), dict(block_target_bytes=16 << 20),      # target above the shard bound
])
def test_invalid_configurations_are_refused(bad):
    with pytest.raises(ConfigError):
        CaptureStorageConfig(**bad)


@pytest.mark.parametrize("hidden,dtype,target,expect", [
    (4096, "bfloat16", 256 << 10, 32), (512, "bfloat16", 256 << 10, 256), (4096, "float32", 256 << 10, 16),
    (4096, "float16", 64 << 10, 8), (4096, "bfloat16", 1 << 20, 128), (4096, "bfloat16", 4096, 1),  # 1 row > target
])
def test_rows_per_block_are_derived_from_dtype_and_width(hidden, dtype, target, expect):
    from selfcorr.activations.store.encoding import ELEMENT_BYTES
    cfg = CaptureStorageConfig.provisional_offline(block_target_bytes=target)
    assert cfg.rows_per_block(hidden * ELEMENT_BYTES[dtype]) == expect


def test_rows_per_block_never_exceed_group_or_shard_bounds():
    cfg = CaptureStorageConfig(sync_mode=C, sync_group_blocks=4, sync_group_logical_bytes=64 << 10,
                               block_target_bytes=1 << 20, shard_max_bytes=8 << 20)
    assert cfg.rows_per_block(8192) == 8                                 # 64 KiB group bound / 8 KiB rows
    small_shard = CaptureStorageConfig(block_rows=64, shard_max_bytes=16 << 10)
    assert small_shard.rows_per_block(8192) == 2                         # the shard bound caps a fixed row count
    assert CaptureStorageConfig().rows_per_block(1024) == 64             # M5 default unchanged


@pytest.mark.usefixtures("needs_torch")
def test_exposure_is_accounted_per_category_without_double_counting(tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(3)
    w = _writer(store, pool, group_blocks=16, group_logical_bytes=1 << 20)
    for j in jobs:
        w.submit(j)
    e = w.exposure()
    assert e["open_group_blocks"] == 3 and e["open_group_logical_bytes"] == 3072
    assert e["queued_jobs"] == 0 and e["inflight_jobs"] == 0
    w.drain()
    e = w.exposure()
    assert e["open_group_blocks"] == 0 and e["open_group_logical_bytes"] == 0
    w.close()
