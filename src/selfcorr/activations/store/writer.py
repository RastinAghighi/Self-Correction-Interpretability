"""Bounded block writer: encoding, staged writes, verification and commitment (M5-D4, M5-D5, D-223, D-224; M5-P2).

One writer serves one storage-backed capture sink. Jobs are processed strictly in submission order by ONE consumer
(inline in ``sync`` mode - the reference path - or one worker thread in ``async`` mode), so the blocks of a
(trace, layer) are committed in increasing position order. Per job:

1. the transfer buffer must be ``transferred`` and verified (an incomplete transfer is never consumed);
2. logical bytes (native little-endian bits) are re-checked against the block's logical checksum and encoded with the
   lossless codec; the block is ADMITTED against every bound before a byte is appended (C2: shard capacity, and in
   the grouped modes the group's block count, logical bytes and physical bytes - a block that would overflow closes
   the pending group first; a block that can never fit is rejected explicitly);
3. it is appended to the session's staging shard, read back and checked against the physical checksum;
4. it is committed by its synchronization mode (``sync_mode``):

   ``per_block`` (mode A, the reference and default)
       fsync, read-back, then ONE exclusive :class:`~selfcorr.contracts.activation_storage.BlockCommitRecord` per
       block - exactly the M5 ordering.
   ``group_commit`` (mode C, supported since M5-P2; P1-D1, P1-D2)
       blocks are appended and read back individually; when the group closes the shard is fsynced ONCE and ONE
       immutable :class:`~selfcorr.contracts.activation_storage.GroupCommitRecord` is published, embedding every
       constituent's complete per-block record. No constituent is committed before that record exists.
   ``group_payload`` (mode B, diagnostic only)
       one fsync per group, then one per-block record per block (kept to separate the two cost components).

   Group closing (flush) triggers: the group is full (count, logical or physical bound reached), the next block would
   overflow it (admission), the buffer pool could not grant one more block, a shard boundary, ``drain``,
   ``finish_session``, ``close``, and the AGE trigger: ``max_age_s`` after the admission of the group's first block
   (checked on every submission, on :meth:`poll`, after every append and by the asynchronous worker at least every
   50 ms). The age is a flush trigger, not a deadline: there is no timer thread, so the actual age at commitment can
   exceed it by the time to the next check (measured and reported, never claimed bounded).

Commitment authority (C1): once a publication has been ATTEMPTED, in-memory bookkeeping never decides what happened.
Each pending block moves through ``not_attempted -> attempted -> published -> accounted -> finalized`` (shard
published). Before an attempt the shard's ``protected_end`` covers the block's bytes, so no later path (retry
truncation, failure cleanup, shard finalization) can cut them. If anything raises after the attempt began - in the
publication, a fault, bookkeeping or a completion callback - the writer reconciles against the AUTHORITATIVE journal:

* an identical committed record -> the block IS committed: its bookkeeping is completed (idempotently) and it stays
  durable; a committed block is never downgraded into a failure;
* positively absent (the journal is readable and holds no record for the sequence) -> nothing was committed; the job
  fails and only bytes beyond every committed or uncertain block may be discarded;
* conflicting record, unreadable journal, or a non-suffix pattern -> the outcome is uncertain: the shard is SEALED
  (never truncated, appended to or published by the writer), the job is reported ``uncertain`` (payload preserved,
  fsynced, in the staging shard) and the trace record is deferred to recovery.

The exception that triggered reconciliation still disables the writer (classified) or fails it closed
(unclassified) exactly as before; reconciliation only decides what the authoritative evidence already says.

Failure handling: :class:`TemporaryStorageError` and read-back mismatches are retried (bounded attempts) from the
still-verified buffer after truncating the uncommitted, never-attempted tail; exhausted retries and other
``OSError`` / :class:`~.backend.ActivationStoreError` are a permanent ``storage_io``/``storage_integrity`` failure that
disables the storage component (classified: the writer holds only independently owned copies and never touches model
state). Any other exception is ``unclassified``: the writer stops and the producer fails closed at its next safe
boundary. Nothing is retried from re-generated or replayed data. A waiting producer is woken on every state change,
so a failed consumer can never deadlock it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ...contracts.activation_storage import (BlockCommitRecord, BlockLocator, CommitmentBounds, GroupCommitRecord,
                                             ShardBlockEntry, block_id, commit_id_of, group_file_name, group_id_of)
from ...contracts.capture import ActivationBlock, StoredEncoding
from ...contracts.positions import PositionSet
from .backend import ActivationStoreError, FaultPoints, LocalActivationStore, StagingShard
from .encoding import encode, sha256, tensor_to_bytes
from .transfer import TransferIntegrityError

SYNC_MODES = ("per_block", "group_commit", "group_payload")
SUPPORTED_SYNC_MODES = ("per_block", "group_commit")        # group_payload is diagnostic (P1-D1, §5)

# commitment states of one pending block (C1.2)
NOT_ATTEMPTED, ATTEMPTED, PUBLISHED, ACCOUNTED = "not_attempted", "attempted", "published", "accounted"
NOT_COMMITTED, UNCERTAIN = "not_committed", "uncertain"


class StorageError(Exception):
    classification = "storage_io"


class TemporaryStorageError(StorageError):
    """A transient condition; the write is retried from the verified buffer."""


class PermanentStorageError(StorageError):
    pass


class StorageIntegrityFailure(StorageError):
    classification = "storage_integrity"


class BlockExceedsBound(StorageError):
    """A single block larger than a configured group or shard bound: rejected explicitly, never admitted."""


def check_shard_admission(label: str, physical_len: int, shard_max_bytes: int) -> None:
    """The pre-admission shard bound shared by every shard writer (capture writer, copy/repack writer; M5-P2 C2,
    M5-P3 R3): a single encoded block larger than the shard bound is rejected explicitly - it can never be admitted to
    any shard, empty or not, so it is never written."""
    if physical_len > shard_max_bytes:
        raise BlockExceedsBound(f"{label}: block of {physical_len} physical bytes exceeds the shard bound "
                                f"{shard_max_bytes}")


class WriterUnavailable(StorageError):
    """The writer has failed (or was closed); no further jobs are accepted."""


class StorageUnclassifiedFailure(StorageError):
    """An unexpected exception in the storage path: never established as isolated (fail closed)."""

    classification = "unclassified"


@dataclass
class BlockJob:
    job_id: str
    session_id: str
    attempt_id: str
    capture_manifest_id: str
    trace_id: str
    layer: int
    positions: PositionSet
    source_forwards: list[int]
    buffer: Any                                   # TransferBuffer
    logical_dtype: str
    hidden_size: int
    logical_sha256: str
    status: str = "queued"                        # queued | durable | uncertain | failed | cancelled
    shard_id: Optional[str] = None
    block: Optional[ActivationBlock] = None
    failure: Optional[dict] = None
    attempts: int = 0
    submitted_at: float = field(default_factory=time.perf_counter)
    row_sha256: list = field(default_factory=list)    # staging checksums of the rows (row order)
    keys: list = field(default_factory=list)          # sink coordinate keys of the rows (row order)
    transferred: bool = False                         # the transfer completed and every row was verified
    sources_dropped: bool = False                     # sink-side copies released (producer bookkeeping)
    digested: bool = False                            # rows added to the layer content digest (producer)
    failure_recorded: bool = False
    failure_index: Optional[int] = None
    commit_state: str = NOT_ATTEMPTED                 # C1.2 commitment state (finalized = shard published)


@dataclass
class _Pending:
    job: BlockJob
    shard: StagingShard
    record: BlockCommitRecord
    entry: ShardBlockEntry
    logical_len: int
    physical_len: int
    admitted_at: float
    state: str = NOT_ATTEMPTED

    @property
    def end(self) -> int:
        return self.entry.offset + self.entry.length


class BlockWriter:
    def __init__(self, store: LocalActivationStore, encoding: Callable[[str], StoredEncoding], *, mode: str = "sync",
                 max_pending_jobs: int = 8, shard_max_bytes: int = 8 << 20, retry_attempts: int = 3,
                 retry_backoff_s: float = 0.0, verify_readback: bool = True, faults: Optional[FaultPoints] = None,
                 on_done: Optional[Callable[[BlockJob], None]] = None, sync_mode: str = "per_block",
                 group_blocks: int = 1, group_logical_bytes: Optional[int] = None,
                 group_physical_bytes: Optional[int] = None, max_age_s: Optional[float] = None, pool: Any = None):
        if mode not in ("sync", "async"):
            raise ValueError(f"writer mode {mode!r}")
        if sync_mode not in SYNC_MODES:
            raise ValueError(f"synchronization mode {sync_mode!r}")
        if max_pending_jobs < 1 or shard_max_bytes < 1 or retry_attempts < 1:
            raise ValueError("writer bounds must be positive")
        grouped = sync_mode != "per_block"
        if grouped:
            if group_logical_bytes is None:
                raise ValueError("a grouped synchronization mode needs a logical byte bound")
            group_physical_bytes = group_physical_bytes or group_logical_bytes
            if group_blocks < 1 or group_logical_bytes < 1 or group_physical_bytes < 1 or \
                    (max_age_s is not None and not max_age_s > 0):
                raise ValueError("group bounds must be positive")
        else:
            group_blocks, max_age_s = 1, None
        self.store, self.encoding, self.mode, self.sync_mode = store, encoding, mode, sync_mode
        self.grouped = grouped
        self.group_blocks, self.group_logical_bytes = group_blocks, group_logical_bytes
        self.group_physical_bytes, self.max_age_s, self.pool = group_physical_bytes, max_age_s, pool
        self.max_pending_jobs, self.shard_max_bytes = max_pending_jobs, shard_max_bytes
        self.retry_attempts, self.retry_backoff_s, self.verify_readback = retry_attempts, retry_backoff_s, \
            verify_readback
        self.faults = faults or FaultPoints()
        self.on_done = on_done
        self._cv = threading.Condition()
        self._queue: deque[BlockJob] = deque()
        self._inflight: Optional[BlockJob] = None
        self.state = "open"                          # open | failed | failed_unclassified | closed
        self.failure: Optional[dict] = None          # the failure that disabled the writer
        self._cancel = False
        self._shards: dict[str, StagingShard] = {}  # session -> open staging shard
        self.published: dict[str, Any] = {}          # shard id -> ShardManifest
        self.unpublished: dict[str, str] = {}        # shard id -> why its committed blocks await recovery
        self.session_shards: dict[str, list[str]] = {}
        self._group: list[_Pending] = []
        self._glock = threading.RLock()
        self._flush_requested = False
        self._flushing = 0                            # groups taken out of ``_group`` whose commitment is running
        self.stats = {"jobs_submitted": 0, "jobs_durable": 0, "jobs_failed": 0, "jobs_cancelled": 0,
                      "jobs_uncertain": 0, "retries": 0, "logical_bytes_written": 0, "physical_bytes_written": 0,
                      "readback_bytes": 0, "encode_seconds": 0.0, "write_seconds": 0.0, "verify_seconds": 0.0,
                      "peak_queue": 0, "producer_wait_seconds": 0.0, "producer_waits": 0, "shards_published": 0,
                      "reconciliations": 0, "shards_sealed": 0, "publication_retries": 0,
                      "peak_verification_bytes": 0}
        self.sync_stats = {"payload_syncs": 0, "journal_publications": 0, "groups": 0, "group_sizes": [],
                           "group_physical_bytes": [], "group_logical_bytes": [], "group_age_at_flush_s": [],
                           "group_latency_s": [], "peak_group_blocks": 0, "peak_group_logical_bytes": 0,
                           "peak_group_physical_bytes": 0, "flush_reasons": {}, "payload_sync_seconds": 0.0,
                           "journal_seconds": 0.0}
        self._thread: Optional[threading.Thread] = None
        if mode == "async":
            self._thread = threading.Thread(target=self._run, name="m5-block-writer", daemon=True)
            self._thread.start()

    # -- producer side -----------------------------------------------------------------------------------------------
    def unavailable(self) -> Optional[str]:
        if self.state in ("failed", "failed_unclassified"):
            return f"storage writer {self.state}: {self.failure and self.failure.get('reason')}"
        if self.state in ("closing", "closed"):
            return "storage writer closed"
        return None

    def submit(self, job: BlockJob, *, timeout: Optional[float] = None) -> None:
        """Hand a verified block to the writer. Blocks (backpressure) while the queue is full; raises
        :class:`WriterUnavailable` if the writer failed or closed (never silently drops the job)."""
        if self.grouped and self.mode == "sync":
            try:
                self._age_flush()
            except StorageUnclassifiedFailure as exc:
                self._fail_unclassified(job, exc)
                raise
        reason = self.unavailable()
        if reason:
            raise WriterUnavailable(reason)
        if job.buffer.state == "transferred":
            job.buffer.mark_ready()                  # an async transfer is completed (and verified) by the writer
        elif job.buffer.state != "transfer_pending":
            raise WriterUnavailable(f"{job.job_id}: buffer in state {job.buffer.state} cannot be written")
        self.stats["jobs_submitted"] += 1
        if self.mode == "sync":
            self._process(job)
            return
        deadline = None if timeout is None else time.monotonic() + timeout
        t0, waited = time.perf_counter(), False
        with self._cv:
            while len(self._queue) + (self._inflight is not None) >= self.max_pending_jobs:
                if self.unavailable():
                    raise WriterUnavailable(self.unavailable())
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise WriterUnavailable(f"write queue full for {timeout} s (backpressure timeout)")
                waited = True
                self._cv.wait(0.05 if remaining is None else min(0.05, remaining))
            if self.unavailable():
                raise WriterUnavailable(self.unavailable())
            self._queue.append(job)
            self.stats["peak_queue"] = max(self.stats["peak_queue"], len(self._queue) + (self._inflight is not None))
            self._cv.notify_all()
        if waited:
            self.stats["producer_waits"] += 1
            self.stats["producer_wait_seconds"] += time.perf_counter() - t0

    def pending(self) -> int:
        """Queued and in-flight jobs. A pending GROUP is excluded on purpose: its rows are already transferred (their
        sources freed), so committing it frees no sink capacity, and in the synchronous writer nothing commits it
        while the sink waits - counting it would make sink backpressure wait for work that can only happen after the
        wait (a livelock). Groups are closed by their own bounds, by ``poll()``, ``drain()``, ``finish_session()``
        and ``close()``; :meth:`exposure` reports them."""
        with self._cv:
            return len(self._queue) + (self._inflight is not None)

    def pending_group_blocks(self) -> int:
        with self._glock:
            return len(self._group)

    def exposure(self) -> dict:
        """Data that is not yet committed, by category (no double counting: a job is queued, in flight, or in the
        open group - never two of them)."""
        with self._cv:
            queued = list(self._queue)
            inflight = self._inflight
        with self._glock:
            group = list(self._group)
        return {"queued_jobs": len(queued), "queued_logical_bytes": sum(_nbytes(j) for j in queued),
                "inflight_jobs": int(inflight is not None), "inflight_logical_bytes": _nbytes(inflight),
                "open_group_blocks": len(group), "open_group_logical_bytes": sum(p.logical_len for p in group),
                "open_group_physical_bytes": sum(p.physical_len for p in group),
                "committing_groups": self._flushing}

    def poll(self) -> None:
        """Close an over-age group (sync mode: called by the producer at safe boundaries)."""
        if not self.grouped:
            return
        if self.mode == "sync":
            self._age_flush()
        else:
            with self._cv:
                self._cv.notify_all()

    def drain(self, timeout: Optional[float] = None) -> bool:
        """Wait until every submitted job is terminal (and, grouped, every pending group committed). Returns False on
        timeout."""
        if self.mode == "sync":
            if self.grouped:
                self._flush_group("drain")
            return True
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            self._flush_requested = True
            self._cv.notify_all()
            while self._queue or self._inflight is not None or self._group or self._flushing:
                if self.state in ("failed", "failed_unclassified") and not self._queue and self._inflight is None \
                        and not self._group and not self._flushing:
                    break
                if self.state != "open" and not self._queue and self._inflight is None and self._thread is not None \
                        and not self._thread.is_alive():
                    break
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._flush_requested = True
                self._cv.notify_all()
                self._cv.wait(0.05 if remaining is None else min(0.05, remaining))
        return True

    # -- consumer side -------------------------------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue and self.state == "open" and not self._cancel:
                    if self._group and (self._flush_requested or self._over_age()):
                        break
                    self._cv.wait(self._wait_s())
                job = self._queue.popleft() if self._queue else None
                flush = job is None and bool(self._group) and (self._flush_requested or self._over_age() or
                                                               self.state != "open")
                if job is not None:
                    self._inflight = job
                elif not flush:
                    if self.state != "open" or self._cancel:
                        self._cv.notify_all()
                        return
                    self._flush_requested = False
                    continue
            if job is None:
                try:
                    self._flush_group("drain" if self._flush_requested else "age")
                except BaseException:  # noqa: BLE001 - recorded by the commit path (writer failed)
                    pass
                finally:
                    with self._cv:
                        self._flush_requested = False
                        self._cv.notify_all()
                continue
            try:
                if self._cancel:
                    self._finish(job, "cancelled", {"classification": "cancelled", "reason": "writer_cancelled",
                                                    "operation": "write", "error": "cancelled before writing"})
                elif self.state not in ("open", "closing"):
                    self._finish(job, "failed", self._disabled_failure())
                else:
                    self._process(job)
            except BaseException as exc:  # noqa: BLE001 - recorded as unclassified, never treated as isolated
                self._fail_unclassified(job, exc)
            finally:
                with self._cv:
                    self._inflight = None
                    self._cv.notify_all()

    def _wait_s(self) -> float:
        """Worker wait: at most 50 ms, and no longer than the open group's remaining age."""
        if self.max_age_s is None or not self._group:
            return 0.05
        left = self.max_age_s - (time.perf_counter() - self._group[0].admitted_at)
        return max(0.001, min(0.05, left))

    def _disabled_failure(self) -> dict:
        f = dict(self.failure or {})
        return {"classification": f.get("classification", "storage_io"), "reason": "storage_disabled",
                "operation": "write", "error": f"not written: storage disabled by {f.get('reason')}",
                "disabled_by": f.get("job_id")}

    def _process(self, job: BlockJob) -> None:
        if job.buffer.state == "transfer_pending":
            try:
                job.buffer.complete_transfer()       # never consume an incomplete or unverified transfer
                job.transferred = True
                job.buffer.mark_ready()
            except TransferIntegrityError as exc:
                self._finish(job, "failed", {"classification": "transfer_integrity",
                                             "reason": "transfer_checksum_mismatch", "operation": "transfer",
                                             "error": str(exc)[:2000], "component_disabled": "none"})
                return
            except Exception as exc:  # noqa: BLE001 - a failed transfer: the data never reached the buffer
                self._finish(job, "failed", {"classification": "storage_io", "reason": "transfer_failed",
                                             "operation": "transfer", "error": f"{type(exc).__name__}: {exc}"[:2000],
                                             "component_disabled": "none"})
                return
        try:
            self._write(job)
        except StorageUnclassifiedFailure as exc:
            if job.status == "queued":               # e.g. a group flush during this job's admission failed
                self._fail_unclassified(job, exc)
            raise
        except (StorageError, ActivationStoreError, OSError) as exc:
            if job.status == "queued":
                cls = getattr(exc, "classification", "storage_io")
                self._disable(job, cls, type(exc).__name__, exc)
            else:                                    # the job itself finished (e.g. committed); writer still fails
                self._disable_writer(getattr(exc, "classification", "storage_io"), type(exc).__name__, exc)
        except Exception as exc:  # noqa: BLE001 - unexpected: unclassified (fail closed)
            self._fail_unclassified(job, exc)
            if self.mode == "sync":
                raise StorageUnclassifiedFailure(f"unclassified storage failure: {type(exc).__name__}: {exc}") \
                    from exc

    def _write(self, job: BlockJob) -> None:
        enc = self.encoding(job.logical_dtype)
        t0 = time.perf_counter()
        logical = tensor_to_bytes(job.buffer.read(), job.logical_dtype)
        if not job.logical_sha256:
            job.logical_sha256 = sha256(logical)     # rows were verified against their staging checksums
        elif sha256(logical) != job.logical_sha256:
            raise StorageIntegrityFailure(f"{job.job_id}: buffer bytes differ from the block's logical checksum")
        physical = encode(logical, enc)
        phys_sha = sha256(physical)
        self.stats["encode_seconds"] += time.perf_counter() - t0
        self._check_block_bounds(job, len(logical), len(physical))
        shard = self._admit(job.session_id, len(logical), len(physical))
        if self.state not in ("open", "closing"):     # a group flush during admission failed and disabled it
            self._finish(job, "failed", self._disabled_failure())
            return
        last: Optional[BaseException] = None
        for attempt in range(1, self.retry_attempts + 1):
            job.attempts = attempt
            start = shard.size
            job.buffer.mark_write_pending()
            try:
                self.faults("before_block_write", job=job, attempt=attempt)
                t1 = time.perf_counter()
                off = shard.append(physical, fault=self.faults, job=job)
                if self.grouped:
                    shard._fh.flush()                 # visible to the read-back; fsynced once per group
                else:
                    shard.fsync()
                self.stats["write_seconds"] += time.perf_counter() - t1
                if not self.grouped:
                    self.faults("after_block_fsync", job=job)
                if self.verify_readback:
                    t2 = time.perf_counter()
                    back = shard.read_back(off, len(physical))
                    self.stats["readback_bytes"] += len(back)
                    self.stats["peak_verification_bytes"] = max(self.stats["peak_verification_bytes"], len(back))
                    self.stats["verify_seconds"] += time.perf_counter() - t2
                    if sha256(back) != phys_sha:
                        raise StorageIntegrityFailure(f"{job.job_id}: read-back differs from the written block")
            except (TemporaryStorageError, StorageIntegrityFailure) as exc:
                last = exc
                shard.truncate(start)                 # never-attempted staging bytes only
                job.buffer.mark_retry()
                self.stats["retries"] += 1
                if self.retry_backoff_s:
                    time.sleep(self.retry_backoff_s)
                continue
            except BaseException:
                try:
                    shard.truncate(start)
                except Exception:  # noqa: BLE001 - the tail stays uncommitted; recovery never trusts it
                    pass
                raise
            p = self._pending(job, shard, enc, off, len(logical), len(physical), phys_sha)
            if not self.grouped:
                self._commit([p], "per_block")
                return
            with self._glock:
                self._group.append(p)
                self._note_group_peak()
            self.faults("after_block_append", job=job)
            reason = self._full_reason() or ("buffer_pool_pressure" if self._pool_tight(job) else None) or \
                ("age" if self._over_age() else None)
            if reason:
                self._flush_group(reason)
            return
        raise PermanentStorageError(f"{job.job_id}: {self.retry_attempts} write attempt(s) failed: {last}") \
            if not isinstance(last, StorageIntegrityFailure) else last

    def _pending(self, job: BlockJob, shard: StagingShard, enc: StoredEncoding, off: int, logical_len: int,
                 physical_len: int, phys_sha: str) -> _Pending:
        seq = shard.sequence + sum(1 for q in self._group if q.shard is shard)
        locator = BlockLocator(offset=off, length=physical_len, logical_nbytes=logical_len,
                               physical_sha256=phys_sha).model_dump(mode="json")
        bid = block_id(job.capture_manifest_id, job.attempt_id, job.layer, job.positions, job.logical_dtype,
                       job.hidden_size, job.logical_sha256)
        block = ActivationBlock(block_id=bid, layer=job.layer, positions=job.positions,
                                shape=[job.positions.count, job.hidden_size], shard_id=shard.shard_id,
                                locator=locator, sha256=job.logical_sha256, integrity="verified")
        data = dict(kind="activation_block_commit", version=1, store_id=self.store.store_id,
                    shard_id=shard.shard_id, sequence=seq, capture_manifest_id=job.capture_manifest_id,
                    trace_id=job.trace_id, attempt_id=job.attempt_id, session_id=job.session_id,
                    source_forwards=job.source_forwards, encoding=enc.model_dump(mode="json"),
                    hidden_size=job.hidden_size, block=block.model_dump(mode="json"),
                    storage_transaction_id=f"{shard.shard_id}/{bid}")
        rec = BlockCommitRecord.model_validate({**data, "commit_id": commit_id_of(data)})
        entry = ShardBlockEntry(block_id=bid, commit_id=rec.commit_id, offset=off, length=physical_len,
                                physical_sha256=phys_sha)
        return _Pending(job, shard, rec, entry, logical_len, physical_len, time.perf_counter())

    # -- admission (C2) -----------------------------------------------------------------------------------------------
    def _check_block_bounds(self, job: BlockJob, logical_len: int, physical_len: int) -> None:
        """A single block that can never satisfy a bound is rejected explicitly (classified, recorded), never
        admitted past the bound. The sink sizes blocks below these bounds; this guards every other caller."""
        check_shard_admission(job.job_id, physical_len, self.shard_max_bytes)
        if self.grouped and (logical_len > self.group_logical_bytes or physical_len > self.group_physical_bytes):
            raise BlockExceedsBound(f"{job.job_id}: block ({logical_len} logical / {physical_len} physical bytes) "
                                    f"exceeds the group bound ({self.group_logical_bytes} logical / "
                                    f"{self.group_physical_bytes} physical)")

    def _admit(self, session_id: str, logical_len: int, physical_len: int) -> StagingShard:
        """Close the pending group BEFORE appending a block that would overflow it (count, logical bytes, physical
        bytes, or another shard), then rotate the shard if the block would exceed its capacity. After this the
        block fits every bound."""
        shard = self._shards.get(session_id)
        if self._group:
            g = self._group
            reason = None
            if shard is None or g[0].shard is not shard:
                reason = "shard_boundary"
            elif len(g) + 1 > self.group_blocks:
                reason = "admission_blocks"
            elif sum(p.logical_len for p in g) + logical_len > self.group_logical_bytes:
                reason = "admission_logical_bytes"
            elif sum(p.physical_len for p in g) + physical_len > self.group_physical_bytes:
                reason = "admission_physical_bytes"
            elif shard.size + physical_len > self.shard_max_bytes:
                reason = "shard_boundary"
            if reason:
                self._flush_group(reason)
                if self.state not in ("open", "closing"):
                    return shard                         # caller fails the job (writer disabled)
        return self._shard_for(session_id, physical_len)

    def _full_reason(self) -> Optional[str]:
        """The group cannot admit anything more: commit it now."""
        g = self._group
        if len(g) >= self.group_blocks:
            return "group_blocks"
        if sum(p.logical_len for p in g) >= self.group_logical_bytes:
            return "group_logical_bytes"
        if sum(p.physical_len for p in g) >= self.group_physical_bytes:
            return "group_physical_bytes"
        return None

    def _note_group_peak(self) -> None:
        s, g = self.sync_stats, self._group
        s["peak_group_blocks"] = max(s["peak_group_blocks"], len(g))
        s["peak_group_logical_bytes"] = max(s["peak_group_logical_bytes"], sum(p.logical_len for p in g))
        s["peak_group_physical_bytes"] = max(s["peak_group_physical_bytes"], sum(p.physical_len for p in g))

    def _pool_tight(self, job: BlockJob) -> bool:
        """Would the producer's pool refuse one more block of this size? Then a held group must be committed now,
        or a synchronous producer (and an asynchronous one once the queue is empty) could wait forever."""
        pool = self.pool
        if pool is None:
            return False
        nbytes = getattr(job.buffer, "nbytes", 0)
        return pool.buffers + 1 > pool.max_buffers or pool.bytes + nbytes > pool.max_bytes

    def _over_age(self) -> bool:
        return bool(self._group) and self.max_age_s is not None and \
            time.perf_counter() - self._group[0].admitted_at >= self.max_age_s

    def _age_flush(self) -> None:
        if self.state == "open" and self._over_age():
            self._flush_group("age")

    # -- commitment ---------------------------------------------------------------------------------------------------
    def _flush_group(self, reason: str) -> None:
        with self._cv:                                # visible to drain()/finish_session() until committed
            with self._glock:
                group, self._group = list(self._group), []
            if not group:
                return
            self._flushing += 1
        try:
            self._commit(group, reason)
        finally:
            with self._cv:
                self._flushing -= 1
                self._cv.notify_all()

    def _commit(self, group: list[_Pending], reason: str) -> None:
        """Commit ``group`` (one block in mode A). Raises only an unclassified failure in sync mode; a classified
        failure disables the writer and is reported through the jobs."""
        shard = group[0].shard
        flushed_at = time.perf_counter()
        try:
            if self.grouped:
                self.faults("before_group_sync", group=group)
                t0 = time.perf_counter()
                shard.fsync()
                self.sync_stats["payload_syncs"] += 1
                self.sync_stats["payload_sync_seconds"] += time.perf_counter() - t0
                self.faults("after_group_sync", group=group)
            # protection precedes every publication attempt (C1): from here these bytes may be authoritative
            shard.protected_end = max(shard.protected_end, group[-1].end)
            t1 = time.perf_counter()
            if self.sync_mode == "group_commit":
                g = self._group_record(group, shard)
                for p in group:
                    p.state = p.job.commit_state = ATTEMPTED
                self.store.commit_group(g, faults=self.faults)
                for p in group:
                    p.state = p.job.commit_state = PUBLISHED
                self.sync_stats["journal_publications"] += 1
                self.faults("after_group_commit", group=group)
                for p in group:
                    self._account(p)
            else:
                for p in group:
                    p.state = p.job.commit_state = ATTEMPTED
                    self.store.commit_block(p.record)
                    p.state = p.job.commit_state = PUBLISHED
                    if self.grouped:
                        self.sync_stats["journal_publications"] += 1
                    self.faults("after_commit_record", job=p.job, record=p.record)
                    self._account(p)
            if self.grouped:
                self.sync_stats["journal_seconds"] += time.perf_counter() - t1
        except BaseException as exc:  # noqa: BLE001 - reconciled against the journal, then classified
            classified = isinstance(exc, (StorageError, ActivationStoreError, OSError))
            self._reconcile(group, shard, reason, exc, classified=classified)
            if not classified and self.mode == "sync":
                raise StorageUnclassifiedFailure(f"unclassified storage failure: {type(exc).__name__}: {exc}") \
                    from exc
            if not classified:
                return
            if not self.grouped:                     # mode A: the reference error propagation (job already final)
                raise
            return
        if self.grouped:
            now = time.perf_counter()
            s = self.sync_stats
            s["groups"] += 1
            s["group_sizes"].append(len(group))
            s["group_physical_bytes"].append(sum(p.physical_len for p in group))
            s["group_logical_bytes"].append(sum(p.logical_len for p in group))
            s["group_age_at_flush_s"].append(flushed_at - group[0].admitted_at)
            s["group_latency_s"].append(now - group[0].admitted_at)
            s["flush_reasons"][reason] = s["flush_reasons"].get(reason, 0) + 1

    def _group_record(self, group: list[_Pending], shard: StagingShard) -> GroupCommitRecord:
        first, last = group[0].record.sequence, group[-1].record.sequence
        bounds = CommitmentBounds(max_blocks=self.group_blocks, max_logical_bytes=self.group_logical_bytes,
                                  max_physical_bytes=self.group_physical_bytes, age_trigger_s=self.max_age_s)
        data = dict(kind="activation_group_commit", version=1, store_id=self.store.store_id,
                    shard_id=shard.shard_id,
                    storage_transaction_id=f"{shard.shard_id}/{group_file_name(first, last)}",
                    first_sequence=first, last_sequence=last, payload_start=group[0].entry.offset,
                    payload_end=group[-1].end, logical_nbytes=sum(p.logical_len for p in group),
                    commitment=bounds.model_dump(mode="json"),
                    records=[p.record.model_dump(mode="json") for p in group])
        return GroupCommitRecord.model_validate({**data, "group_id": group_id_of(data)})

    def _account(self, p: _Pending) -> None:
        """Bookkeeping of ONE committed block (idempotent: reconciliation may complete a partial run)."""
        if p.state == ACCOUNTED:
            return
        if not any(b.commit_id == p.entry.commit_id for b in p.shard.blocks):
            p.shard.blocks.append(p.entry)
            p.shard.sequence = max(p.shard.sequence, p.record.sequence + 1)
        p.job.shard_id, p.job.block = p.shard.shard_id, p.record.block
        p.state = p.job.commit_state = ACCOUNTED
        if p.job.status == "queued":
            self.stats["logical_bytes_written"] += p.logical_len
            self.stats["physical_bytes_written"] += p.physical_len
            if p.job.buffer.state == "write_pending":
                p.job.buffer.mark_durable()
            self._finish(p.job, "durable", None)

    def _reconcile(self, group: list[_Pending], shard: StagingShard, reason: str, exc: BaseException, *,
                   classified: bool) -> None:
        """C1: an exception during or after a publication attempt. The JOURNAL decides each block's state; stale
        memory never authorizes truncation."""
        self.stats["reconciliations"] += 1
        failure = {"classification": getattr(exc, "classification", "storage_io") if classified else "unclassified",
                   "reason": type(exc).__name__ if classified else "storage_unclassified_failure",
                   "operation": "commit", "error": f"{reason}: {type(exc).__name__}: {exc}"[:2000],
                   "job_id": None, "component_disabled": "storage", "attempts": 1}
        attempted = [p for p in group if p.state != NOT_ATTEMPTED]
        try:
            states = self.store.journal_lookup(shard.shard_id, [p.record for p in attempted]) if attempted else {}
        except Exception as lookup_exc:  # noqa: BLE001 - unreadable journal: the outcome is uncertain
            states = {p.record.sequence: "uncertain" for p in attempted}
            failure["error"] += f" | journal unreadable during reconciliation: {lookup_exc}"[:500]
        outcome = [states.get(p.record.sequence, "uncertain") if p.state != NOT_ATTEMPTED else "absent"
                   for p in group]
        n_present = outcome.count("present")
        # committed blocks of one commitment form a prefix (per-block records are published in order; a group
        # record is all-or-nothing); anything else is not explainable and therefore uncertain
        consistent = all(o == "present" for o in outcome[:n_present]) and \
            not (self.sync_mode == "group_commit" and 0 < n_present < len(group))
        seal = not consistent or any(o in ("conflict", "uncertain") for o in outcome)
        for p, o in zip(group, outcome):
            if o != "present":
                continue
            # protect every byte an authoritative record references, before and regardless of bookkeeping
            shard.protected_end = max(shard.protected_end, p.end)
            if not consistent:
                continue
            try:
                self._account(p)
            except Exception as acc_exc:  # noqa: BLE001 - committed regardless; recorded, never downgraded
                failure["error"] += f" | bookkeeping retry: {type(acc_exc).__name__}: {acc_exc}"[:300]
                if not any(b.commit_id == p.entry.commit_id for b in shard.blocks):
                    seal = True                       # memory cannot represent the commitment: leave to recovery
                elif p.job.status == "queued":
                    p.job.status, p.job.shard_id, p.job.block = "durable", shard.shard_id, p.record.block
                    p.state = p.job.commit_state = ACCOUNTED
        if seal:
            shard.sealed = f"commitment outcome uncertain after {type(exc).__name__}"
            self.unpublished[shard.shard_id] = shard.sealed
            self.stats["shards_sealed"] += 1
        else:
            # every attempted block is committed (and accounted) or positively absent: protection shrinks to the
            # committed end, and only bytes no record references are discarded
            shard.protected_end = shard.committed_end
            try:
                shard.truncate(shard.committed_end)
            except Exception:  # noqa: BLE001 - the tail stays uncommitted; recovery never trusts it
                pass
        failure["job_id"] = next((p.job.job_id for p in group if p.state != ACCOUNTED), None)
        with self._cv:
            if self.state in ("open", "closing") or (not classified and self.state != "failed_unclassified"):
                self.state, self.failure = ("failed" if classified else "failed_unclassified"), failure
            self._cv.notify_all()
        for p, o in zip(group, outcome):
            if p.state == ACCOUNTED or p.job.status != "queued":
                continue
            if seal and o != "absent":
                p.state = p.job.commit_state = UNCERTAIN
                self._finish(p.job, "uncertain", {**failure, "reason": "commitment_uncertain", "commit_lookup": o})
            else:
                p.state = p.job.commit_state = NOT_COMMITTED
                self._finish(p.job, "failed", failure)

    # -- shards ------------------------------------------------------------------------------------------------------
    def _shard_for(self, session_id: str, nbytes: int) -> StagingShard:
        shard = self._shards.get(session_id)
        if shard is not None and (shard.sealed or
                                  (shard.blocks and shard.size + nbytes > self.shard_max_bytes)):
            self._publish(session_id)
            shard = None
        if shard is None:
            shard = self.store.open_staging_shard(self.store.new_shard_id())
            self._shards[session_id] = shard
            self.session_shards.setdefault(session_id, []).append(shard.shard_id)
        return shard

    def _publish(self, session_id: str) -> None:
        """Finalize the session's shard: commit its pending group, drop never-committed tail bytes, publish (one
        idempotent retry on an ordinary error). A sealed shard is never published or truncated here."""
        shard = self._shards.get(session_id)
        if shard is None:
            return
        if any(p.shard is shard for p in self._group) and not shard.sealed:
            self._flush_group("shard_publication")
        self._shards.pop(session_id, None)
        if shard.sealed:
            try:
                shard.close()
            except Exception:  # noqa: BLE001 - the staging file stays for recovery either way
                pass
            raise ActivationStoreError(f"shard {shard.shard_id} sealed ({shard.sealed}); committed blocks await "
                                       "recovery")
        if not shard.blocks:
            shard.close()
            if shard.protected_end:                   # an attempted, unresolved commitment: never discarded here
                self.unpublished[shard.shard_id] = "attempted commitment without accounted blocks"
                raise ActivationStoreError(f"shard {shard.shard_id}: attempted commitment left for recovery")
            if shard.size == 0:
                shard.path.unlink()                   # an empty staging file we created: no data, no evidence
            else:                                     # uncommitted bytes only: preserved, never authoritative
                self.store.quarantine(shard.path, "staging shard without committed blocks")
            return
        end = max(shard.committed_end, shard.protected_end)
        if shard.size != end:
            shard.truncate(end)                       # refuses anything below committed or protected bytes
        try:
            manifest = self._publish_once(shard)
        except (OSError, ActivationStoreError) as first:
            self.stats["publication_retries"] += 1
            try:
                manifest = self._publish_once(shard)  # identical re-publication is idempotent
            except (OSError, ActivationStoreError) as exc:
                self.unpublished[shard.shard_id] = f"publication failed: {type(exc).__name__}: {exc}"[:500]
                raise exc from first
        self.published[shard.shard_id] = manifest
        self.unpublished.pop(shard.shard_id, None)
        for p in self._group:                         # pragma: no cover - the group was flushed above
            assert p.shard is not shard
        self.stats["shards_published"] += 1

    def _publish_once(self, shard: StagingShard):
        return self.store.publish_shard(shard, list(shard.blocks))

    def finish_session(self, session_id: str) -> Optional[str]:
        """Commit the session's pending group and publish its open shard (after its jobs are terminal). Returns a
        failure reason or None."""
        if self.mode == "sync":
            if self.grouped:
                self._flush_group("session_close")
        else:
            with self._cv:
                if self._flushing or any(p.job.session_id == session_id for p in self._group):
                    return "a group of the session is still pending"
        with self._cv:
            if any(j.session_id == session_id for j in self._queue) or \
                    (self._inflight is not None and self._inflight.session_id == session_id):
                return "jobs of the session are still pending"
        try:
            self._publish(session_id)
        except (OSError, ActivationStoreError) as exc:
            return f"shard publication failed: {type(exc).__name__}: {exc}"
        return None

    # -- terminal states -------------------------------------------------------------------------------------------------
    def _finish(self, job: BlockJob, status: str, failure: Optional[dict]) -> None:
        job.status, job.failure = status, failure
        key = {"durable": "jobs_durable", "cancelled": "jobs_cancelled", "uncertain": "jobs_uncertain"}.get(
            status, "jobs_failed")
        self.stats[key] += 1
        if status != "durable" and job.buffer.state == "transfer_pending" and job.buffer.handle is not None:
            try:                                      # an outstanding copy may still touch the buffer: let it end
                job.buffer.handle.wait()
            except Exception:  # noqa: BLE001 - the data are discarded below either way
                pass
        if status != "durable" and job.buffer.state not in ("quarantined", "released"):
            job.buffer.quarantine(f"{status}: {failure and failure.get('reason')}" if status != "uncertain" else
                                  "commitment uncertain: payload preserved (fsynced) in the sealed staging shard")
        if self.on_done is not None:
            self.on_done(job)

    def _disable(self, job: BlockJob, classification: str, reason: str, exc: BaseException) -> None:
        failure = {"classification": classification, "reason": reason, "operation": "write",
                   "error": f"{type(exc).__name__}: {exc}"[:2000], "job_id": job.job_id,
                   "component_disabled": "storage", "attempts": max(job.attempts, 1)}
        with self._cv:
            if self.state in ("open", "closing"):
                self.state, self.failure = "failed", failure
            self._cv.notify_all()
        self._finish(job, "failed", failure)

    def _disable_writer(self, classification: str, reason: str, exc: BaseException) -> None:
        with self._cv:
            if self.state in ("open", "closing"):
                self.state = "failed"
                self.failure = {"classification": classification, "reason": reason, "operation": "commit",
                                "error": f"{type(exc).__name__}: {exc}"[:2000], "job_id": None,
                                "component_disabled": "storage", "attempts": 1}
            self._cv.notify_all()

    def _fail_unclassified(self, job: BlockJob, exc: BaseException) -> None:
        failure = {"classification": "unclassified", "reason": "storage_unclassified_failure", "operation": "write",
                   "error": f"{type(exc).__name__}: {exc}"[:2000], "job_id": job.job_id,
                   "component_disabled": "storage", "attempts": max(job.attempts, 1)}
        with self._cv:
            if self.state != "failed_unclassified":
                self.state, self.failure = "failed_unclassified", failure
            self._cv.notify_all()
        if job.status == "queued":
            try:
                self._finish(job, "failed", failure)
            except Exception:  # noqa: BLE001 - bookkeeping must not hide the original failure
                pass

    def close(self, *, cancel: bool = False, timeout: Optional[float] = None) -> list[BlockJob]:
        """Stop the writer. ``cancel`` abandons queued jobs (recorded ``cancelled``, buffers quarantined and returned);
        otherwise the queue is drained first. Blocks already appended to a pending group were written and verified,
        so they are committed like an in-flight block (also on ``cancel``). Returns the jobs that never became
        durable because of the close."""
        dropped: list[BlockJob] = []
        if self.mode == "async":
            if cancel:
                with self._cv:
                    self._cancel = True
                    dropped = list(self._queue)
                    self._cv.notify_all()
            else:
                self.drain(timeout)
            with self._cv:
                if self.state == "open":
                    self.state = "closing"           # the worker commits a pending group, then exits
                self._cv.notify_all()
            if self._thread is not None:
                self._thread.join(timeout)
            with self._cv:
                rest = list(self._queue)
                self._queue.clear()
            for job in rest:
                self._finish(job, "cancelled", {"classification": "cancelled", "reason": "writer_closed",
                                                "operation": "write", "error": "closed before writing"})
                dropped.append(job)
        if self.grouped and self._group and (self._thread is None or not self._thread.is_alive()):
            try:                                      # appended, read-back-verified blocks are committed (also after
                self._flush_group("close")            # an unrelated failure disabled the writer)
            except StorageUnclassifiedFailure:
                pass                                  # recorded in the writer state and the jobs
        if self.grouped and self._group:              # only if the worker is still running (join timed out)
            with self._glock:
                rest, self._group = list(self._group), []
            for p in rest:
                p.state = p.job.commit_state = NOT_COMMITTED
                if p.job.status == "queued":
                    self._finish(p.job, "failed", self._disabled_failure())
        with self._cv:
            if self.state in ("open", "closing"):
                self.state = "closed"
            self._cv.notify_all()
        for sid in list(self._shards):
            try:
                self._publish(sid)
            except (OSError, ActivationStoreError):
                pass                                  # left for recovery (never authoritative until committed)
        return dropped


def _nbytes(job: Optional[BlockJob]) -> int:
    return int(getattr(getattr(job, "buffer", None), "nbytes", 0) or 0) if job is not None else 0


def make_writer(store: LocalActivationStore, encoding: Callable, *, sync_mode: str = "per_block",
                **kw: Any) -> BlockWriter:
    """One writer class for every synchronization mode (kept as a factory for callers of the M5-P1 interface)."""
    return BlockWriter(store, encoding, sync_mode=sync_mode, **kw)
