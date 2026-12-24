"""Incremental storage-backed original-activation sink (M5-D10; D-223, D-229, D-232).

:class:`StorageBackedCaptureSink` extends the M4 :class:`~selfcorr.activations.capture.BoundedCaptureSink` (which stays
the in-memory reference backend). Capture itself is unchanged: hooks stage owned CPU copies, ``commit`` finalizes a
forward transaction after re-verifying every copy. The storage path starts at ``commit`` (the safe execution boundary
after a model forward and before sampling):

1. finalized vectors are appended to an open block per (attempt, layer) - positions in increasing order, possibly
   sparse; a block is emitted when it holds ``block_rows`` rows, under backpressure, or at session close;
2. emitting reserves a bounded :class:`~.transfer.TransferBuffer` (the producer waits for capacity), takes ownership
   of the sink-owned rows and their staging checksums, transfers them and verifies every row; only then are the
   sink's copies released (the coordinate metadata and evidence are kept);
3. the :class:`~.writer.BlockWriter` encodes, writes, verifies and commits the block;
4. after each forward, :meth:`backpressure` waits (never drops) until the sink has headroom for the next forward;
5. at session close the remaining blocks are flushed, the writer drained and the session's shards published.

Trace-level publication (:meth:`finalize_completed` / :meth:`finalize_interrupted`) happens after the capture manifest
exists: it reconciles the durable blocks with the captured coordinates, attributes every captured-but-unstored
coordinate to a :class:`~selfcorr.contracts.activation_storage.StorageFailureRecord`, and publishes the index and the
:class:`~selfcorr.contracts.activation_storage.ActivationStorageRecord` (a separately bound record; the generation's
completion and acceptance records are never modified).

Storage failures (D-232): a classified storage failure (I/O, integrity, transfer integrity, backpressure timeout)
never interrupts generation - the writer holds only owned copies and no model state. A failure that disables storage
makes every later finalized vector *captured but not stored*: its in-memory copy is released (recorded, never
silently dropped) so memory stays bounded and capture completeness stays independent of storage. An unclassified
storage failure is raised at the next safe boundary and fails closed under the M4 policy (generation interrupted, or
observation ``failed`` after completion).

Memory bounds: resident finalized vectors are bounded by the M4 sink limits, transfer buffers by the pool, queued
writes by the writer queue. Per-coordinate *metadata* (``CapturedCoordinate`` and the staging checksum) is retained for
every finalized vector for the lifetime of the sink, so total process memory still grows with the number of captured
coordinates (documented limitation; compact columnar evidence is still open).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

from ...contracts.activation_storage import (CaptureEvidenceRef, FailureDetection, StorageFailureRecord,
                                             UnstoredScope)
from ...contracts.capture import (CaptureManifest, LayerPositions, StoredEncoding, capture_manifest_id,
                                  forward_index_of_position)
from ...contracts.common import RecordProvenance
from ...contracts.positions import PositionSet
from ...contracts.purpose import require_same_scope
from ...contracts.reasoning_trace import reasoning_trace_id
from ...errors import ConfigError
from ...storage.ids import content_digest
from ..capture import TENSOR_DTYPES, BoundedCaptureSink, SinkStateError
from .artifact import LayerDigest, build_and_publish, load_block
from .backend import ActivationStoreError, FaultPoints, LocalActivationStore
from .encoding import encoded_size_bound, ELEMENT_BYTES, native_encoding
from .transfer import BufferPool, PoolUnavailable, TransferEngine, TransferIntegrityError, make_transfer_engine
from .writer import SYNC_MODES, BlockJob, BlockWriter, StorageUnclassifiedFailure, WriterUnavailable

STORAGE_IMPLEMENTATION = "selfcorr-capture-storage/1"


class StorageRecordDeferred(ActivationStoreError):
    """The trace-level storage record cannot be published by the writer process (committed blocks await recovery);
    it is rebuilt later from the journal by :func:`~.recovery.republish_trace`. Never a loss claim."""


@dataclass(frozen=True)
class CaptureStorageConfig:
    """Effective storage/transfer configuration (bound to the capture execution identity; offline test settings,
    never approved production values)."""

    block_rows: int = 64
    shard_max_bytes: int = 8 << 20
    container: str = "native"                # native | bits (bit reinterpretation as uintN)
    codec: Optional[str] = None              # lossless codec id or None
    transfer: str = "synchronous"            # synchronous | simulated_async
    writer: str = "sync"                     # sync | async
    max_pending_blocks: int = 8
    buffer_pool_bytes: int = 64 << 20
    max_buffers: int = 16
    retry_attempts: int = 3
    backpressure_timeout_s: Optional[float] = None
    drain_timeout_s: Optional[float] = 600.0
    verify_readback: bool = True
    # Synchronization / commitment (M5-P2; P1-D1, P1-D2). ``per_block`` (mode A) is the reference and the default;
    # ``group_commit`` (mode C) is supported and must be named explicitly (grouped commitment is never enabled
    # silently for an existing configuration); ``group_payload`` (mode B) is diagnostic. Every field below enters the
    # configuration digest (the execution identity) only when it differs from the reference, so every existing
    # identity is unchanged. See :mod:`.writer` for the exact semantics of each bound.
    sync_mode: str = "per_block"
    sync_group_blocks: int = 1
    sync_group_logical_bytes: int = 4 << 20       # native tensor bytes of one group
    sync_group_physical_bytes: Optional[int] = None   # encoded bytes on disk of one group (None: = logical bound)
    sync_group_max_age_s: Optional[float] = None  # flush TRIGGER after the group's first admission (not a deadline)
    # Block payload target (P1-D3): rows per block = max(1, target // (hidden x element bytes)), capped by the group
    # and shard bounds. ``None`` keeps the fixed ``block_rows`` (the M5 behaviour).
    block_target_bytes: Optional[int] = None

    #: provisional OFFLINE settings approved for measurement (P1-D1/P1-D3); never final production values
    PROVISIONAL_OFFLINE = dict(sync_mode="group_commit", sync_group_blocks=16, sync_group_logical_bytes=4 << 20,
                               sync_group_physical_bytes=(4 << 20) * 17 // 16, sync_group_max_age_s=0.1,
                               block_target_bytes=256 << 10, max_buffers=17)   # 16-block groups + 1 free buffer

    @classmethod
    def provisional_offline(cls, **overrides) -> "CaptureStorageConfig":
        """Mode C with the provisional offline bounds: 16 blocks, 4 MiB logical, 4.25 MiB physical (headroom for
        lossless-codec expansion, never below the logical bound), 100 ms age trigger, 256 KiB block target. A pending
        group holds its buffers, so the pool gets 17 buffers (16 + 1) for the 16-block bound to be effective; the pool
        byte limit is unchanged. The final production policy is OPEN (P1-D1)."""
        return cls(**{**cls.PROVISIONAL_OFFLINE, **overrides})

    def __post_init__(self):
        for name in ("block_rows", "shard_max_bytes", "max_pending_blocks", "buffer_pool_bytes", "max_buffers",
                     "retry_attempts"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ConfigError(f"storage setting {name} must be a positive integer, not {v!r}")
        if self.writer not in ("sync", "async") or self.transfer not in ("synchronous", "simulated_async"):
            raise ConfigError(f"unsupported writer/transfer mode {self.writer}/{self.transfer} (no GPU transfer is "
                              "implemented offline)")
        native_encoding("bfloat16", container=self.container, codec=self.codec)    # validates container/codec
        if self.sync_mode not in SYNC_MODES:
            raise ConfigError(f"unknown synchronization mode {self.sync_mode!r} (supported: {SYNC_MODES})")
        for name in ("sync_group_blocks", "sync_group_logical_bytes", "sync_group_physical_bytes",
                     "block_target_bytes"):
            v = getattr(self, name)
            if v is None and name in ("sync_group_physical_bytes", "block_target_bytes"):
                continue
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ConfigError(f"storage setting {name} must be a positive integer, not {v!r}")
        if self.sync_group_max_age_s is not None and (isinstance(self.sync_group_max_age_s, bool) or
                                                      not self.sync_group_max_age_s > 0):
            raise ConfigError("sync_group_max_age_s must be positive")
        if self.sync_mode != "per_block":
            if self.max_buffers < 2:
                raise ConfigError("a grouped synchronization mode needs at least two transfer buffers (a pending "
                                  "group must never hold the producer's last buffer)")
            if self.effective_group_physical_bytes < self.sync_group_logical_bytes:
                raise ConfigError("the physical group bound must not be below the logical bound (uncompressed "
                                  "blocks would be rejected)")
            if self.sync_group_logical_bytes >= self.buffer_pool_bytes:
                raise ConfigError("the logical group bound must be below the transfer buffer pool (a pending group "
                                  "must leave room for the next block)")
        elif (self.sync_group_blocks, self.sync_group_logical_bytes, self.sync_group_physical_bytes,
              self.sync_group_max_age_s) != (1, 4 << 20, None, None):
            raise ConfigError("group bounds are meaningful only with a grouped synchronization mode")
        if self.block_target_bytes is not None and self.block_target_bytes > self.shard_max_bytes:
            raise ConfigError("the block payload target exceeds the shard bound")

    @property
    def effective_sync_group_blocks(self) -> int:
        """A pending group holds its transfer buffers until it is committed: at most ``max_buffers - 1`` blocks, so
        the producer can always reserve one more buffer (no deadlock)."""
        return 1 if self.sync_mode == "per_block" else min(self.sync_group_blocks, self.max_buffers - 1)

    @property
    def effective_group_physical_bytes(self) -> int:
        return self.sync_group_physical_bytes or self.sync_group_logical_bytes

    def rows_per_block(self, row_bytes: int) -> int:
        """Rows of one block for rows of ``row_bytes`` native bytes (hidden x element size): the payload target (or
        ``block_rows``), never more than fits the group and shard bounds; at least one row (a single row larger than
        a bound is rejected explicitly by the writer, never admitted past it)."""
        rows = self.block_rows if self.block_target_bytes is None else max(1, self.block_target_bytes // row_bytes)
        caps = [self.shard_max_bytes // row_bytes]
        if self.sync_mode != "per_block":
            caps.append(self.sync_group_logical_bytes // row_bytes)
        return max(1, min([rows] + caps))

    def encoded_rows_bound(self, rows: int, row_bytes: int) -> int:
        """The most payload bytes ``rows`` rows of one layer occupy on disk (M8.1, D-350). Blocks are encoded one by
        one and may be closed before they are full (backpressure, end of a session), so every possible split is
        covered: codec overhead is largest for one-row blocks."""
        per = self.rows_per_block(row_bytes)
        full, rest = divmod(rows, per)
        whole = full * encoded_size_bound(per * row_bytes, self.codec) + \
            (encoded_size_bound(rest * row_bytes, self.codec) if rest else 0)
        return max(whole, rows * encoded_size_bound(row_bytes, self.codec))

    @property
    def temporary_bytes_bound(self) -> int:
        """The most staging space that is not (yet) durable data at one moment: an open shard and one group being
        committed or rewritten. Publication links the staged file, so it needs no second copy."""
        return self.shard_max_bytes + (0 if self.sync_mode == "per_block" else self.effective_group_physical_bytes)

    def encoding(self, logical_dtype: str) -> StoredEncoding:
        return native_encoding(logical_dtype, container=self.container, codec=self.codec)

    def digest(self) -> str:
        data = asdict(self)
        if data["block_target_bytes"] is None:      # fixed block_rows: identical to the M5 digest
            data.pop("block_target_bytes")
        if self.sync_mode == "per_block":            # reference writer: identical to the M5 digest
            for k in ("sync_mode", "sync_group_blocks", "sync_group_logical_bytes", "sync_group_physical_bytes",
                      "sync_group_max_age_s"):
                data.pop(k)
        else:
            from ...contracts.activation_storage import GROUP_RECORD_FORMAT

            data.update(sync_effective_group_blocks=self.effective_sync_group_blocks,
                        sync_effective_group_physical_bytes=self.effective_group_physical_bytes,
                        group_record_format=GROUP_RECORD_FORMAT if self.sync_mode == "group_commit" else None)
        return content_digest({"implementation": STORAGE_IMPLEMENTATION, **data})


class CaptureStorage:
    """What an executor needs to construct a storage-backed sink: a store, the configuration and optional test
    seams (transfer engine, fault points)."""

    def __init__(self, store: LocalActivationStore, config: Optional[CaptureStorageConfig] = None, *,
                 transfer_engine: Optional[TransferEngine] = None, faults: Optional[FaultPoints] = None):
        if not isinstance(store, LocalActivationStore):
            raise ConfigError("capture storage needs an activation store backend")
        self.store, self.config = store, config or CaptureStorageConfig()
        self.transfer_engine, self.faults = transfer_engine, faults

    @property
    def config_sha256(self) -> str:
        return self.config.digest()

    def make_sink(self, *, max_vectors: int, max_bytes: int, reject=None) -> "StorageBackedCaptureSink":
        return StorageBackedCaptureSink(max_vectors=max_vectors, max_bytes=max_bytes, store=self.store,
                                        config=self.config, reject=reject, transfer_engine=self.transfer_engine,
                                        faults=self.faults)


class StorageBackedCaptureSink(BoundedCaptureSink):
    storage_kind = "local_activation_store"

    def __init__(self, *, max_vectors: int, max_bytes: int, store: LocalActivationStore,
                 config: CaptureStorageConfig, reject=None, transfer_engine: Optional[TransferEngine] = None,
                 faults: Optional[FaultPoints] = None):
        super().__init__(max_vectors=max_vectors, max_bytes=max_bytes, reject=reject)
        self.store, self.config = store, config
        self.engine = transfer_engine or make_transfer_engine(config.transfer)
        self.pool = BufferPool(max_bytes=config.buffer_pool_bytes, max_buffers=config.max_buffers)
        grouped = config.sync_mode != "per_block"
        self.writer = BlockWriter(store, config.encoding, sync_mode=config.sync_mode,
                                  group_blocks=config.effective_sync_group_blocks,
                                  group_logical_bytes=config.sync_group_logical_bytes if grouped else None,
                                  group_physical_bytes=config.effective_group_physical_bytes if grouped else None,
                                  max_age_s=config.sync_group_max_age_s, pool=self.pool, mode=config.writer,
                                  max_pending_jobs=config.max_pending_blocks, shard_max_bytes=config.shard_max_bytes,
                                  retry_attempts=config.retry_attempts, verify_readback=config.verify_readback,
                                  faults=faults or store.faults, on_done=self._on_done)
        self.plan_sha256: Optional[str] = None                       # bound by the observer at attach
        self._open: dict[tuple[str, int], list[tuple]] = {}         # (attempt, layer) -> keys not yet emitted
        self._jobs: dict[str, list[BlockJob]] = {}                   # attempt -> jobs in emission order
        self._cursor: dict[str, int] = {}                            # attempt -> first job not yet reaped (O3)
        self._active: dict[str, None] = {}                           # attempts with unreaped jobs (ordered)
        self._job_index: dict[str, BlockJob] = {}                    # job id -> job (O3)
        self._block_rows: dict[tuple[str, int], int] = {}            # (attempt, layer) -> rows per block
        self.peak_open_rows = 0
        self._digests: dict[tuple[str, int], LayerDigest] = {}
        self._shapes: dict[tuple, tuple] = {}                        # released key -> shape (metadata kept)
        self._attempt_session: dict[str, str] = {}
        self._failures: list[dict] = []                              # session-level storage failure evidence
        self._disabled: Optional[int] = None                         # failure index that disabled storage
        self._forward: dict[str, int] = {}                           # session -> forward of the open boundary
        self._seq = 0
        self.unstored_released = 0
        self.storage_wait_seconds = 0.0
        self.transfer_seconds = 0.0
        self.finalized_attempts: dict[str, Any] = {}
        self._pending_error: Optional[BaseException] = None
        self._unstored_keys: set[tuple] = set()                      # released as captured-but-unstored (recorded)
        self.transfer_bytes = 0

    def bind_plan(self, plan_sha256: str) -> None:
        if self.plan_sha256 is not None and self.plan_sha256 != plan_sha256:
            raise ActivationStoreError("one storage-backed sink serves one capture plan")
        self.plan_sha256 = plan_sha256

    # -- M4 sink interface -------------------------------------------------------------------------------------------
    def begin(self, forward_id: str) -> None:
        super().begin(forward_id)
        session, index = forward_id.split("#", 1)
        self._forward[session] = int(index)

    def commit(self, forward_id: str):
        session = forward_id.split("#", 1)[0]
        fwd = self._forward.get(session)
        committed = super().commit(forward_id)
        # the forward is finalized (capture evidence is complete for it); storage problems never undo that and are
        # raised only at the next safe boundary (:meth:`backpressure`, :meth:`close_session`)
        try:
            for c in committed:
                self._attempt_session.setdefault(c.attempt_id, c.session_id)
                if self._disabled is not None:
                    self._release_unstored([c.key])
                    continue
                key = (c.attempt_id, c.layer)
                rows = self._open.setdefault(key, [])
                rows.append(c.key)
                cap = self._block_rows.get(key)
                if cap is None:
                    cap = self._block_rows[key] = self.config.rows_per_block(self._finalized[c.key].nbytes)
                if len(rows) >= cap:
                    self._emit(key, session, fwd)
            self.peak_open_rows = max(self.peak_open_rows, sum(len(v) for v in self._open.values()))
            self._reap(session, fwd)
        except StorageUnclassifiedFailure as exc:
            self._pending_error = self._pending_error or exc
        return committed

    def backpressure(self, forward_id: str, need_vectors: int, need_bytes: int) -> None:
        """Called by the observer after each finalized forward (a safe boundary). Waits - never drops - until the sink
        can hold the next forward's vectors: reaps completed writes, flushes partial blocks when nothing else can
        free space, and stops waiting only when storage is disabled (later vectors are then captured-but-unstored and
        released) or the configured timeout expires (a recorded ``backpressure_timeout`` that disables storage). An
        unclassified storage failure is raised here (fail closed)."""
        session = forward_id.split("#", 1)[0]
        fwd = self._forward.get(session)
        t0 = time.perf_counter()
        deadline = None if self.config.backpressure_timeout_s is None else \
            time.monotonic() + self.config.backpressure_timeout_s
        try:
            if self._pending_error is not None:
                raise self._pending_error
            self.writer.poll()                         # grouped commitment: close an over-age group
            while True:
                self._reap(session, fwd)
                self._check_writer(session, fwd)
                if self.vectors + need_vectors <= self.max_vectors and self.bytes + need_bytes <= self.max_bytes:
                    return
                if self._disabled is not None:
                    return
                if self.writer.pending() == 0 and not self._inflight_transfers():
                    if self._open:
                        for key in sorted(self._open):
                            self._emit(key, session, fwd)
                        continue
                    return                     # nothing storage can free (staged/quarantined data); capture decides
                if deadline is not None and time.monotonic() > deadline:
                    self._disable_storage({"classification": "backpressure_timeout", "reason": "backpressure_timeout",
                                           "operation": "write", "operation_id": f"backpressure@{forward_id}",
                                           "error": f"storage did not free capacity within "
                                                    f"{self.config.backpressure_timeout_s} s"}, session, fwd)
                    return
                time.sleep(0.002)
        finally:
            self.storage_wait_seconds += time.perf_counter() - t0

    def close_session(self, session_id: str) -> None:
        super().close_session(session_id)
        if self._pending_error is not None:
            self.writer.close(cancel=True)
            raise self._pending_error
        for key in [k for k in sorted(self._open) if self._attempt_session.get(k[0]) == session_id]:
            self._emit(key, session_id, None)
        if not self.writer.drain(self.config.drain_timeout_s):
            self.writer.close(cancel=True)
            self._disable_storage({"classification": "storage_io", "reason": "drain_timeout",
                                   "operation": "drain", "operation_id": f"drain@{session_id}",
                                   "error": f"writer did not drain within {self.config.drain_timeout_s} s"},
                                  session_id, None)
        self._reap(session_id, None)
        problem = self.writer.finish_session(session_id)
        if problem is not None:
            # Storage is disabled for later vectors. Committed blocks whose shard could not be published are NOT
            # failures (C1: a committed block is never downgraded): they stay committed in the store and the
            # trace-level record of their attempt is deferred to recovery (see :meth:`_finalize`).
            self._disable_storage({"classification": "storage_io", "reason": "shard_publication_failed",
                                   "operation": "publish_shard", "operation_id": f"publish@{session_id}",
                                   "error": problem}, session_id, None, jobs=[])
        self._reap(session_id, None)
        if self.writer.state == "failed_unclassified":
            self._check_writer(session_id, None)

    def release(self) -> None:
        try:
            self.writer.close(cancel=True)
        finally:
            self.engine.close()
            super().release()
            self._shapes.clear()

    def vector(self, key: tuple):
        if self.state == "released":
            raise SinkStateError("the sink was released; read durable activations through the storage reader")
        e = self._finalized[key]
        if e.tensor is not None:
            return e.tensor.clone()
        for job in self._jobs.get(key[1], []):
            if job.status == "durable" and job.layer == key[3] and key[4] in job.positions and \
                    job.shard_id in self.writer.published:
                rows = load_block(self.store, job.block, self.config.encoding(job.logical_dtype), job.hidden_size)
                return rows[list(job.positions.iter_positions()).index(key[4])].clone()
        raise SinkStateError(f"{key}: captured but neither resident nor durably stored")

    def entry_meta(self, key: tuple):
        e = self._finalized[key]
        shape = tuple(e.tensor.shape) if e.tensor is not None else self._shapes[key]
        return e.coord, e.dtype, e.sha256, shape

    def verify(self) -> list[tuple]:
        """Finalized vectors whose evidence does not hold. A resident copy must still match its staging checksum; a
        released copy must be accounted for: either its row was transferred and verified against the same staging
        checksum into a block that is queued or durable, or it was released as captured-but-unstored by a recorded
        storage failure. Validation is never weakened for streamed vectors."""
        from ..capture import tensor_sha256

        accounted: dict[tuple, str] = {}
        unstored = set(self._unstored_keys)
        for jobs in self._jobs.values():
            for j in jobs:
                if j.status in ("queued", "durable", "uncertain") and (j.transferred or j.status != "queued"):
                    for k, sha in zip(j.keys, j.row_sha256):
                        accounted[k] = sha
                elif j.status in ("failed", "cancelled") and j.failure_recorded:
                    unstored.update(j.keys)                # attributed to a recorded storage failure
        bad = []
        for k, e in self._finalized.items():
            if e.tensor is not None:
                if tensor_sha256(e.tensor) != e.sha256:
                    bad.append(k)
            elif k in accounted:
                if accounted[k] != e.sha256:
                    bad.append(k)
            elif k not in unstored:
                bad.append(k)
        return bad

    def stats(self) -> dict:
        out = super().stats()
        out.update({"storage_" + k: v for k, v in self.writer.stats.items()})
        out.update({"storage_" + k: v for k, v in self.pool.stats().items()})
        out.update(storage_unstored_released=self.unstored_released, storage_wait_seconds=self.storage_wait_seconds,
                   storage_transfer_seconds=self.transfer_seconds, storage_writer_state=self.writer.state,
                   storage_disabled=self._disabled is not None, storage_failures=len(self._failures),
                   storage_open_blocks=len(self._open), storage_transfer_bytes=self.transfer_bytes,
                   storage_open_block_rows=sum(len(v) for v in self._open.values()),
                   # metadata is NOT bounded by the payload limits: one entry per finalized coordinate (D-232)
                   storage_metadata_coordinates=len(self._finalized),
                   storage_resident_vectors=sum(1 for e in self._finalized.values() if e.tensor is not None))
        out.update({"storage_sync_" + k: v for k, v in self.writer.sync_stats.items() if not isinstance(v, list)},
                   storage_sync_mode=self.config.sync_mode,
                   storage_sync_effective_group_blocks=self.config.effective_sync_group_blocks)
        out.update(self.exposure())
        return out

    def exposure(self) -> dict:
        """Uncommitted data by category (P1-D1), each counted once: rows still being assembled into blocks (sink
        copies), transfers not yet verified, queued and in-flight writes, the open commitment group, the read-back
        verification workspace, and the resident finalized vectors (which include the assembly rows)."""
        w = self.writer.exposure()
        pending = [j for a in self._active for j in self._jobs[a][self._cursor.get(a, 0):]]
        unverified = [j for j in pending if j.status == "queued" and not j.transferred]
        return {"exposure_assembly_rows": sum(len(v) for v in self._open.values()),
                "exposure_assembly_bytes": sum(self._finalized[k].nbytes for v in self._open.values() for k in v),
                "exposure_peak_assembly_rows": self.peak_open_rows,
                "exposure_outstanding_transfers": len(unverified),
                "exposure_outstanding_transfer_bytes": sum(j.buffer.nbytes for j in unverified
                                                           if j.buffer is not None),
                **{"exposure_" + k: v for k, v in w.items()},
                "exposure_peak_verification_bytes": self.writer.stats["peak_verification_bytes"],
                "exposure_resident_vectors": self.vectors, "exposure_resident_bytes": self.bytes,
                "exposure_buffer_pool_bytes": self.pool.bytes, "exposure_buffer_pool_buffers": self.pool.buffers}

    # -- storage internals ---------------------------------------------------------------------------------------------
    def _resident_release(self, key: tuple) -> bool:
        e = self._finalized.get(key)
        if e is None or e.tensor is None:
            return False
        self._shapes[key] = tuple(e.tensor.shape)
        e.tensor = None
        self.vectors -= 1
        self.bytes -= e.nbytes
        return True

    def _release_unstored(self, keys: list[tuple]) -> None:
        for k in keys:
            self._unstored_keys.add(k)
            if self._resident_release(k):
                self.unstored_released += 1

    def _inflight_transfers(self) -> bool:
        """Only jobs at or after an attempt's reap cursor can still be queued (O3: no full scan)."""
        return any(not j.transferred and j.status == "queued"
                   for a in self._active for j in self._jobs[a][self._cursor.get(a, 0):])

    def _emit(self, key: tuple[str, int], session: str, forward: Optional[int]) -> None:
        keys = self._open.pop(key, [])
        if not keys:
            return
        if self._disabled is not None:
            self._release_unstored(keys)
            return
        attempt, layer = key
        if [k[4] for k in keys] != sorted({k[4] for k in keys}):
            raise ActivationStoreError(f"{attempt} layer {layer}: block rows are not in increasing position order")
        entries = [self._finalized[k] for k in keys]
        self._seq += 1
        job = BlockJob(job_id=f"job{self._seq}", session_id=entries[0].coord.session_id, attempt_id=attempt,
                       capture_manifest_id=self._planned_manifest_id(attempt), trace_id=reasoning_trace_id(attempt),
                       layer=layer, positions=PositionSet.of(k[4] for k in keys),
                       source_forwards=sorted({e.coord.forward_index for e in entries}), buffer=None,
                       logical_dtype=entries[0].dtype, hidden_size=int(entries[0].tensor.shape[-1]),
                       logical_sha256="", keys=list(keys), row_sha256=[e.sha256 for e in entries])
        self._jobs.setdefault(attempt, []).append(job)
        self._job_index[job.job_id] = job
        self._active[attempt] = None
        t0 = time.perf_counter()
        try:
            buf = self.pool.reserve(sum(e.nbytes for e in entries), timeout=self.config.backpressure_timeout_s,
                                    abort=self.writer.unavailable)
        except PoolUnavailable as exc:
            self.storage_wait_seconds += time.perf_counter() - t0
            job.status = "failed"
            self._check_writer(session, forward)
            cls = "backpressure_timeout" if "timeout" in str(exc) else "storage_io"
            self._disable_storage({"classification": cls, "reason": "buffer_unavailable", "operation": "transfer",
                                   "operation_id": job.job_id, "error": str(exc)}, session, forward, jobs=[job])
            self._release_unstored(keys)
            job.sources_dropped = True
            return
        self.storage_wait_seconds += time.perf_counter() - t0
        job.buffer = buf
        buf.own_sources([(k, e.tensor, e.sha256) for k, e in zip(keys, entries)])
        t1 = time.perf_counter()
        buf.begin_transfer(self.engine)
        if self.engine.name == "synchronous":
            try:
                buf.complete_transfer()
            except TransferIntegrityError as exc:
                self.transfer_seconds += time.perf_counter() - t1
                job.status = "failed"
                buf.release()
                # the sink copies are kept: capture validation reports the modified vectors (never stored)
                self._record_failure({"classification": "transfer_integrity", "reason": "transfer_checksum_mismatch",
                                      "operation": "transfer", "operation_id": job.job_id, "error": str(exc)},
                                     session, forward, jobs=[job])
                return
            self.transfer_seconds += time.perf_counter() - t1
            self.transfer_bytes += buf.nbytes
            job.transferred = True
            self._drop_sources(job)
        try:
            self.writer.submit(job, timeout=self.config.backpressure_timeout_s)
        except WriterUnavailable as exc:
            if job.status == "queued":
                job.status = "failed"
            if buf.state == "transfer_pending" and buf.handle is not None:
                try:
                    buf.handle.wait()
                except Exception:  # noqa: BLE001 - the data are discarded either way
                    pass
            if buf.state not in ("released", "quarantined"):
                buf.quarantine(str(exc))
            if buf.state == "quarantined":
                buf.release()
            self._check_writer(session, forward)
            cls = "backpressure_timeout" if "timeout" in str(exc) else "storage_io"
            self._disable_storage({"classification": cls, "reason": "writer_unavailable", "operation": "write",
                                   "operation_id": job.job_id, "error": str(exc)}, session, forward, jobs=[job])
            self._release_unstored(keys)
            job.sources_dropped = True
        except StorageUnclassifiedFailure:
            self._release_unstored(keys)
            job.sources_dropped = True
            self._check_writer(session, forward)
            raise

    def _drop_sources(self, job: BlockJob) -> None:
        """After a verified transfer the sink's copies are redundant: release them (metadata kept)."""
        if job.sources_dropped:
            return
        try:
            job.buffer.release_sources()
        except Exception:  # noqa: BLE001 - the buffer may already be released by the writer; nothing to drop there
            pass
        for k in job.keys:
            self._resident_release(k)
        job.sources_dropped = True

    def _on_done(self, job: BlockJob) -> None:
        """Writer-side completion (any thread): return the buffer capacity immediately; never while a write is
        pending. Sink bookkeeping happens on the producer thread (:meth:`_reap`)."""
        buf = job.buffer
        if buf is not None and buf.state in ("durable", "quarantined"):
            buf.release()
        self.pool.notify()

    def _reap(self, session: Optional[str], forward: Optional[int]) -> None:
        """Producer-side bookkeeping of finished jobs, in emission order per attempt (layer digests need it). O3: each
        attempt keeps a cursor at its first job not yet reaped; jobs before it are terminal and fully accounted, so
        a reap visits only outstanding jobs. The cursor stops at the first queued job and never skips one."""
        for attempt in list(self._active):
            jobs = self._jobs[attempt]
            c = self._cursor.get(attempt, 0)
            while c < len(jobs):
                job = jobs[c]
                if job.transferred and job.status in ("queued", "durable", "uncertain"):
                    self._drop_sources(job)
                if job.status == "queued":
                    break
                if job.status == "durable" and not job.digested:
                    d = self._digests.setdefault((attempt, job.layer), LayerDigest())
                    for p, s in zip(job.positions.iter_positions(), job.row_sha256):
                        d.add(p, s)
                    job.digested = True
                elif job.status in ("failed", "cancelled") and not job.failure_recorded:
                    if (job.failure or {}).get("classification") != "transfer_integrity":
                        self._release_unstored(job.keys)
                        job.sources_dropped = True
                    self._job_failure(job, session, forward)
                c += 1
            self._cursor[attempt] = c
            if c == len(jobs):
                self._active.pop(attempt, None)

    def _job_failure(self, job: BlockJob, session: Optional[str], forward: Optional[int]) -> None:
        f = dict(job.failure or {"classification": "storage_io", "reason": "storage_failure", "error": ""})
        f["operation_id"] = job.job_id
        if f.get("reason") in ("storage_disabled", "writer_cancelled", "writer_closed") and self._disabled is not None:
            self._failures[self._disabled]["not_attempted"].append(job.job_id)
            job.failure_recorded = True
            return
        if f.get("component_disabled") == "storage":
            self._disable_storage(f, session, forward, jobs=[job])
        else:
            self._record_failure(f, session, forward, jobs=[job])

    def _check_writer(self, session: Optional[str], forward: Optional[int]) -> None:
        """Observe the writer state at a safe boundary: a classified failure disables storage (recorded with this
        boundary as its detection point); an unclassified one is raised (fail closed)."""
        state = self.writer.state
        if state in ("failed", "failed_unclassified"):
            f = dict(self.writer.failure or {})
            if self._disabled is None:
                self._disable_storage({**f, "operation_id": f.get("job_id") or "writer"}, session, forward,
                                      jobs=[j for j in self._jobs_by_id(f.get("job_id")) if not j.failure_recorded])
            if state == "failed_unclassified":
                raise StorageUnclassifiedFailure(f"unclassified storage failure: {f.get('error')}")

    def _jobs_by_id(self, job_id: Optional[str]) -> list[BlockJob]:
        job = self._job_index.get(job_id) if job_id is not None else None
        return [job] if job is not None else []

    def _record_failure(self, f: dict, session: Optional[str], forward: Optional[int], *,
                        jobs: Optional[list[BlockJob]] = None, disables: bool = False) -> int:
        stage = "after_forward" if forward is not None else "session_close"
        entry = {"index": len(self._failures), "classification": f.get("classification", "storage_io"),
                 "reason": f.get("reason", "storage_failure"), "operation": f.get("operation", "write"),
                 "operation_id": f.get("operation_id") or "storage", "error": str(f.get("error", ""))[:2000],
                 "attempts": int(f.get("attempts", 1) or 1),
                 "component_disabled": "storage" if disables and f.get("classification") != "cancelled" else "none",
                 "detection": {"stage": stage, "session_id": session, "forward_index": forward},
                 "jobs": [j.job_id for j in jobs or []], "not_attempted": []}
        for j in jobs or []:
            j.failure_recorded = True
            j.failure_index = entry["index"]
        self._failures.append(entry)
        return entry["index"]

    def _disable_storage(self, f: dict, session: Optional[str], forward: Optional[int], *,
                         jobs: Optional[list[BlockJob]] = None) -> None:
        if self._disabled is not None:
            for j in jobs or []:
                if not j.failure_recorded:
                    self._failures[self._disabled]["not_attempted"].append(j.job_id)
                    j.failure_recorded = True
            return
        self._disabled = self._record_failure(f, session, forward, jobs=jobs, disables=True)
        for key in list(self._open):                     # assembled but never emitted: captured, not stored
            self._release_unstored(self._open.pop(key))

    def _planned_manifest_id(self, attempt_id: str) -> str:
        if self.plan_sha256 is None:
            raise ActivationStoreError("the storage-backed sink was not bound to a capture plan")
        return capture_manifest_id(reasoning_trace_id(attempt_id), attempt_id, "original_generation", "natural",
                                   None, None, self.plan_sha256)

    # -- trace-level finalization -------------------------------------------------------------------------------------
    def finalize_completed(self, manifest: CaptureManifest, manifest_sha256: str, provenance: RecordProvenance):
        """Publish the trace-level storage record of a completed generation (bound to its capture manifest)."""
        require_same_scope(manifest, provenance, f"storing {manifest.capture_manifest_id}")
        captured = {c.layer: c.captured for c in manifest.layers}
        evidence = CaptureEvidenceRef(kind="capture_manifest", sha256=manifest_sha256,
                                      capture_status=manifest.capture_status)
        return self._finalize(manifest.attempt_id, manifest.capture_manifest_id, manifest.trace_id, captured,
                              manifest.hidden_size, evidence, manifest.prompt_token_count,
                              manifest.processed_generated_tokens, _views(manifest), provenance)

    def finalize_interrupted(self, attempt_id: str, evidence: dict, hidden_size: int,
                             provenance: RecordProvenance):
        """Committed original blocks of an interrupted attempt, stored relative to the coordinates its durable capture
        evidence lists as finalized. Never a completed generation and never eligible by itself."""
        captured = {int(L): PositionSet.model_validate(ps) for L, ps in evidence.get("captured_by_layer", {}).items()}
        ref = CaptureEvidenceRef(kind="interrupted_attempt_evidence", sha256=content_digest(evidence),
                                 capture_status="interrupted")
        return self._finalize(attempt_id, self._planned_manifest_id(attempt_id), reasoning_trace_id(attempt_id),
                              captured, hidden_size, ref, evidence.get("prompt_tokens"), None, {}, provenance)

    def _finalize(self, attempt_id, cap_id, trace_id, captured, hidden_size, evidence, P, processed, views,
                  provenance):
        self._reap(None, None)
        jobs = self._jobs.get(attempt_id, [])
        if any(j.status == "queued" for j in jobs) or any(k[0] == attempt_id for k in self._open):
            raise ActivationStoreError(f"{attempt_id}: storage jobs still pending; finalize after session close")
        if any(j.capture_manifest_id != cap_id for j in jobs):
            raise ActivationStoreError(f"{attempt_id}: blocks were written for another capture plan")
        awaiting = [j for j in jobs if j.status == "uncertain" or
                    (j.status == "durable" and j.shard_id not in self.writer.published)]
        if awaiting:
            # C1: committed (or possibly committed) blocks whose shard the writer could not publish. Claiming them
            # unstored would downgrade committed data; claiming them stored is not yet true. The record is deferred:
            # recover_store() + republish_trace() build it from the authoritative journal.
            raise StorageRecordDeferred(
                f"{attempt_id}: {len(awaiting)} committed or commitment-uncertain block(s) await recovery "
                f"(shards {sorted({j.shard_id or '?' for j in awaiting})}); the storage record is deferred")
        durable = [j for j in jobs if j.status == "durable" and j.shard_id in self.writer.published]
        stored: dict[int, PositionSet] = {}
        for j in durable:
            stored[j.layer] = stored.get(j.layer, PositionSet.empty()).union(j.positions)
        failures, unstored = self._attempt_failures(attempt_id, jobs, captured, stored, P)
        encoding = self.config.encoding(durable[0].logical_dtype) if durable else None
        digests = {L: self._digests[(attempt_id, L)].hexdigest() for L in stored}
        rec, _ = build_and_publish(
            self.store, capture_manifest_id=cap_id, trace_id=trace_id, attempt_id=attempt_id, evidence=evidence,
            captured=captured, hidden_size=hidden_size, encoding=encoding, blocks=[j.block for j in durable],
            failures=failures, unstored=unstored, provenance=provenance, prompt_tokens=P, processed=processed,
            views=views, layer_digests=digests, storage_config_sha256=self.config.digest(),
            details={"storage_implementation": STORAGE_IMPLEMENTATION,
                     "session_id": self._attempt_session.get(attempt_id),
                     "block_rows": self.config.block_rows, "writer": self.config.writer,
                     "transfer": self.config.transfer,
                     **({"sync_mode": self.config.sync_mode} if self.config.sync_mode != "per_block" else {}),
                     **({"block_target_bytes": self.config.block_target_bytes}
                        if self.config.block_target_bytes is not None else {})})
        self.finalized_attempts[attempt_id] = rec
        return rec

    def _attempt_failures(self, attempt_id: str, jobs: list[BlockJob], captured: dict[int, PositionSet],
                          stored: dict[int, PositionSet], P: Optional[int]):
        """Per-attempt views of the session-level storage failures: only failures that removed coordinates of THIS
        attempt appear (M4.1 deferred case A, applied to storage); scopes are exact per layer."""
        owner: dict[tuple[int, int], tuple[int, str]] = {}            # (layer, pos) -> (failure, kind)
        for j in jobs:
            if j.failure_index is None:
                continue
            f = self._failures[j.failure_index]
            kind = "affected" if j.job_id in f["jobs"] else "pending"
            for p in j.positions.iter_positions():
                owner.setdefault((j.layer, p), (j.failure_index, kind))
        for f in self._failures:
            for jid in f["not_attempted"]:
                for j in jobs:
                    if j.job_id == jid:
                        for p in j.positions.iter_positions():
                            owner.setdefault((j.layer, p), (f["index"], "pending"))
        problems = []
        scopes: dict[tuple[int, str], dict[int, set]] = {}
        for L, cap in captured.items():
            for p in cap.difference(stored.get(L, PositionSet.empty())).iter_positions():
                got = owner.get((L, p))
                if got is None and self._disabled is not None:
                    got = (self._disabled, "pending")
                if got is None:
                    problems.append((L, p))
                    continue
                i, kind = got
                if kind == "pending":
                    det = self._failures[i]["detection"]["forward_index"]
                    fwd = forward_index_of_position(P, p) if P is not None else None
                    kind = "disabled_scope" if (self._failures[i]["component_disabled"] == "storage" and
                                                det is not None and fwd is not None and fwd >= det) else "affected"
                scopes.setdefault((i, kind), {}).setdefault(L, set()).add(p)
        if problems:
            raise ActivationStoreError(f"{attempt_id}: captured coordinates neither stored nor explained by a storage "
                                       f"failure: {problems[:5]}")
        used = sorted({i for i, _k in scopes})
        remap = {i: n for n, i in enumerate(used)}
        records = []
        for i in used:
            f = self._failures[i]
            aff = scopes.get((i, "affected"), {})
            disabled = scopes.get((i, "disabled_scope"), {})
            if P is not None:
                src = sorted({forward_index_of_position(P, p) for ps in aff.values() for p in ps})
            else:
                src = sorted({fw for j in jobs if j.failure_index == i for fw in j.source_forwards}) if aff else []
            records.append(StorageFailureRecord(
                classification=f["classification"], reason=f["reason"], operation=f["operation"],
                operation_id=f["operation_id"], storage_transaction_id=None, source_forwards=src,
                affected=[LayerPositions(layer=L, positions=PositionSet.of(ps)) for L, ps in sorted(aff.items())],
                disabled_scope=[LayerPositions(layer=L, positions=PositionSet.of(ps))
                                for L, ps in sorted(disabled.items())],
                detection=FailureDetection(**f["detection"]), component_disabled=f["component_disabled"],
                attempts=f["attempts"], isolated_from_generation=f["classification"] != "unclassified",
                error=f["error"]))
        unstored: dict[int, list[UnstoredScope]] = {}
        for (i, kind), layers in scopes.items():
            for L, ps in layers.items():
                unstored.setdefault(L, []).append(UnstoredScope(positions=PositionSet.of(ps),
                                                                storage_failure=remap[i], kind=kind))
        return records, unstored


def _views(m: CaptureManifest) -> dict:
    P = m.prompt_token_count
    out = {}
    for name, v in (m.details.get("view_coverage") or {}).items():
        end = v.get("generated_token_end") if isinstance(v, dict) else None
        if isinstance(end, int):
            out[name] = [0 if m.policy.scope == "prompt_and_generated_processed" else P,
                         min(P + end, P + m.processed_generated_tokens)]
    return out


def element_bytes(dtype: str) -> int:
    return ELEMENT_BYTES[TENSOR_DTYPES.get(dtype, dtype)]
