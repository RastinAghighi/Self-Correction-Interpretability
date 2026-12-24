"""M5 group C-D: buffer ownership lifecycle, simulated asynchronous transfer, bounded backpressure and writer failure
handling (CPU only; no GPU semantics are claimed)."""

from __future__ import annotations

import threading
import time
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.activations.capture import tensor_sha256
from selfcorr.activations.store.encoding import native_encoding
from selfcorr.activations.store.transfer import (BufferLifecycleError, BufferPool, PoolUnavailable,
                                                 SimulatedAsyncTransfer, SynchronousTransfer, TransferIntegrityError,
                                                 make_transfer_engine)
from selfcorr.activations.store.writer import (BlockJob, BlockWriter, StorageUnclassifiedFailure,
                                               TemporaryStorageError, WriterUnavailable)
from selfcorr.activations.store import FaultPoints
from selfcorr.contracts.positions import PositionSet
from selfcorr.errors import SafetyGateError
from selfcorr.testing.storage_fixtures import new_store, synthetic_rows


def _sources(n=3, hidden=8):
    rows = synthetic_rows(n, hidden, "bfloat16", seed=n)
    return [(("s", "att_" + "0" * 24, "natural", 0, p), rows[p].clone(), tensor_sha256(rows[p])) for p in range(n)]


def _buffer(pool=None, engine=None, n=3):
    pool = pool or BufferPool(max_bytes=4096, max_buffers=4)
    buf = pool.reserve(n * 16)
    buf.own_sources(_sources(n))
    return pool, buf


@pytest.mark.usefixtures("needs_torch")
def test_lifecycle_refuses_reads_and_releases_out_of_order():
    pool, buf = _buffer()
    with pytest.raises(BufferLifecycleError):
        buf.read()                                          # nothing transferred
    with pytest.raises(BufferLifecycleError):
        buf.release_sources()                               # sources stay owned until verified
    with pytest.raises(BufferLifecycleError):
        buf.release()                                       # holds owned sources
    buf.begin_transfer(SynchronousTransfer())
    buf.complete_transfer()
    assert buf.state == "transferred" and buf.read().shape == (3, 8)
    buf.release_sources()
    buf.mark_ready()
    buf.mark_write_pending()
    with pytest.raises(BufferLifecycleError):
        buf.release()                                       # never while a write is pending
    buf.mark_durable()
    buf.release()
    assert pool.bytes == 0 and pool.buffers == 0
    with pytest.raises(BufferLifecycleError):
        buf.release()                                       # never reused or double-released
    assert buf.history == ["reserved", "source_owned", "transfer_pending", "transferred", "ready", "write_pending",
                           "durable", "released"]


@pytest.mark.usefixtures("needs_torch")
def test_async_handle_is_not_completion_and_is_verified():
    gate = threading.Event()
    eng = SimulatedAsyncTransfer(gate=gate)
    try:
        _, buf = _buffer()
        h = buf.begin_transfer(eng)
        assert not h.done()
        with pytest.raises(BufferLifecycleError):
            buf.read()                                      # a pending transfer is never consumed
        gate.set()
        buf.complete_transfer(timeout=5)
        assert buf.state == "transferred"
    finally:
        eng.close()


@pytest.mark.usefixtures("needs_torch")
def test_source_modified_during_transfer_is_quarantined():
    def mutate(buf):
        buf.source_rows()[1].add_(1)                        # the source changes before the copy

    eng = SimulatedAsyncTransfer(before_copy=mutate)
    try:
        _, buf = _buffer()
        buf.begin_transfer(eng)
        with pytest.raises(TransferIntegrityError):
            buf.complete_transfer(timeout=5)
        assert buf.state == "quarantined"
        buf.release()
    finally:
        eng.close()


@pytest.mark.usefixtures("needs_torch")
def test_failed_transfer_quarantines_and_no_gpu_engine_exists():
    eng = SimulatedAsyncTransfer(fail=lambda b: RuntimeError("copy engine fault"))
    try:
        _, buf = _buffer()
        buf.begin_transfer(eng)
        with pytest.raises(RuntimeError):
            buf.complete_transfer(timeout=5)
        assert buf.state == "quarantined"
    finally:
        eng.close()
    with pytest.raises(SafetyGateError):
        make_transfer_engine("cuda_async")


def test_pool_backpressure_blocks_without_dropping_and_aborts_on_consumer_failure():
    pool = BufferPool(max_bytes=100, max_buffers=1)
    first = pool.reserve(60)
    got = []

    def producer():
        got.append(pool.reserve(60))                        # waits for capacity (backpressure)

    t = threading.Thread(target=producer)
    t.start()
    time.sleep(0.15)
    assert not got and pool.buffers == 1
    first.release()
    t.join(5)
    assert len(got) == 1 and pool.stats()["backpressure_waits"] == 1
    with pytest.raises(PoolUnavailable, match="timeout"):
        pool.reserve(60, timeout=0.1)
    with pytest.raises(PoolUnavailable, match="writer failed"):
        pool.reserve(60, abort=lambda: "writer failed")     # a dead consumer can never deadlock the producer
    with pytest.raises(PoolUnavailable):
        pool.reserve(1000)                                  # larger than the whole pool: refused, not truncated


def _job(store, pool, positions, *, layer=0, session="s1", engine=None):
    rows = synthetic_rows(len(positions), 8, "bfloat16", seed=positions[0])
    buf = pool.reserve(rows.numel() * 2, timeout=5)
    buf.own_sources([((session, "att_" + "0" * 24, "natural", layer, p), rows[i].clone(), tensor_sha256(rows[i]))
                     for i, p in enumerate(positions)])
    buf.begin_transfer(engine or SynchronousTransfer())
    if engine is None:
        buf.complete_transfer()
    return BlockJob(job_id=f"j{layer}-{positions[0]}", session_id=session, attempt_id="att_" + "0" * 24,
                    capture_manifest_id="cap_" + "c" * 24, trace_id="rtrace_" + "d" * 24, layer=layer,
                    positions=PositionSet.of(positions), source_forwards=[0], buffer=buf, logical_dtype="bfloat16",
                    hidden_size=8, logical_sha256="")


@pytest.mark.usefixtures("needs_torch")
def test_temporary_failure_is_retried_from_the_verified_buffer(tmp_path):
    n = {"k": 0}

    def flaky(**_):
        n["k"] += 1
        if n["k"] <= 2:
            raise TemporaryStorageError("transient")

    store = new_store(tmp_path / "st", faults=FaultPoints({"before_block_write": flaky}))
    pool = BufferPool(max_bytes=4096, max_buffers=4)
    w = BlockWriter(store, native_encoding, retry_attempts=3, faults=store.faults)
    job = _job(store, pool, [0, 1])
    w.submit(job)
    assert job.status == "durable" and job.attempts == 3 and w.stats["retries"] == 2
    assert job.buffer.history.count("write_pending") == 3
    w.close()


@pytest.mark.usefixtures("needs_torch")
def test_partial_write_retry_truncates_only_uncommitted_bytes(tmp_path):
    n = {"k": 0}

    def tear(**_):
        n["k"] += 1
        if n["k"] == 2:                                     # second block: half written, then a transient error
            raise TemporaryStorageError("torn write")

    store = new_store(tmp_path / "st", faults=FaultPoints({"mid_block_write": tear}))
    pool = BufferPool(max_bytes=4096, max_buffers=4)
    w = BlockWriter(store, native_encoding, faults=store.faults)
    a, b = _job(store, pool, [0, 1]), _job(store, pool, [2, 3])
    w.submit(a)
    w.submit(b)
    w.finish_session("s1")
    assert a.status == b.status == "durable"
    m = store.shard_manifest(a.shard_id)
    assert m.size_bytes == 2 * 2 * 8 * 2 and [e.offset for e in m.blocks] == [0, 32]


@pytest.mark.usefixtures("needs_torch")
def test_permanent_failure_disables_writer_and_unblocks_producers(tmp_path):
    def fail(**_):
        raise OSError(28, "No space left on device")

    store = new_store(tmp_path / "st", faults=FaultPoints({"before_block_write": fail}))
    pool = BufferPool(max_bytes=4096, max_buffers=8)
    w = BlockWriter(store, native_encoding, mode="async", max_pending_jobs=1, faults=store.faults)
    try:
        first = _job(store, pool, [0])
        w.submit(first)
        assert w.drain(5)
        assert first.status == "failed" and w.state == "failed" and first.failure["classification"] == "storage_io"
        assert first.buffer.state in ("quarantined", "released")
        with pytest.raises(WriterUnavailable):
            w.submit(_job(store, pool, [1]))               # never silently accepted into a dead writer
    finally:
        w.close(cancel=True, timeout=5)


@pytest.mark.usefixtures("needs_torch")
def test_unexpected_exception_is_unclassified_and_fails_closed(tmp_path):
    def boom(**_):
        raise ValueError("bug in the storage path")

    store = new_store(tmp_path / "st", faults=FaultPoints({"after_block_fsync": boom}))
    pool = BufferPool(max_bytes=4096, max_buffers=4)
    w = BlockWriter(store, native_encoding, faults=store.faults)
    job = _job(store, pool, [0])
    with pytest.raises(StorageUnclassifiedFailure):
        w.submit(job)
    assert w.state == "failed_unclassified" and job.status == "failed"
    assert job.failure["classification"] == "unclassified"
    assert not list((store.root / "journal").rglob("*.json"))                # nothing was committed
    w.close()
    assert not store.staging_shards() and not store.published_shards()   # nothing uncommitted is ever published


@pytest.mark.usefixtures("needs_torch")
def test_async_queue_is_bounded_and_cancel_records_every_job(tmp_path):
    gate = threading.Event()

    def hold(**_):
        gate.wait(5)

    store = new_store(tmp_path / "st", faults=FaultPoints({"before_block_write": hold}))
    pool = BufferPool(max_bytes=1 << 16, max_buffers=16)
    w = BlockWriter(store, native_encoding, mode="async", max_pending_jobs=2, faults=store.faults)
    jobs = [_job(store, pool, [i]) for i in range(2)]
    for j in jobs:
        w.submit(j)
    with pytest.raises(WriterUnavailable, match="backpressure timeout"):
        w.submit(_job(store, pool, [5]), timeout=0.1)        # queue full: the producer waits, then times out
    assert w.stats["peak_queue"] <= 2
    dropped = w.close(cancel=True, timeout=0.2)
    gate.set()
    if w._thread is not None:
        w._thread.join(5)
    statuses = {j.job_id: j.status for j in jobs}
    assert set(statuses.values()) <= {"durable", "cancelled", "failed"}
    assert all(j.status == "cancelled" for j in dropped)
