"""Bounded transfer buffers with explicit ownership and lifecycle (M5-D4, D-223).

A :class:`TransferBuffer` holds one block's rows on their way from the capture sink to durable storage. Its states::

    reserved -> source_owned -> transfer_pending -> transferred -> ready -> write_pending -> durable -> released
                      \\               \\                \\                         \\
                       +---------------+----------------+-------------------------+--> quarantined -> released

* **reserved** - capacity granted by the :class:`BufferPool` (bounded bytes and buffer count; the producer waits for
  capacity - backpressure - instead of dropping data);
* **source_owned** - the buffer references the sink-owned source copies (independent of model tensors since M4) and
  their staging checksums; the source must not be released;
* **transfer_pending** - a copy was issued; a returned handle is NOT proof of completion and the destination must not
  be read;
* **transferred** - the transfer completed and EVERY destination row matched its staging checksum; only now may the
  sources be released (:meth:`release_sources`) and the destination be read;
* **ready / write_pending** - handed to the writer; while a write is pending the buffer is never reused or released;
* **durable** - the writer verified and committed the block; **released** returns the capacity to the pool (the buffer
  object is never reused: a new reservation creates a new buffer); **quarantined** - the data could not be
  established as the original (checksum mismatch) or could not be stored; quarantined data are never written as
  original activations.

Transfer engines: :class:`SynchronousTransfer` (reference path) and :class:`SimulatedAsyncTransfer` (a CPU worker with
controllable completion, standing in for asynchronous device-to-host copies in tests). No CUDA engine is implemented:
event semantics, pinned memory, overlap and GPU performance require separately authorized GPU validation.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional

from ...errors import SafetyGateError

STATES = ("reserved", "source_owned", "transfer_pending", "transferred", "ready", "write_pending", "durable",
          "released", "quarantined")
_NEXT = {
    "reserved": {"source_owned", "released", "quarantined"},
    "source_owned": {"transfer_pending", "quarantined"},
    "transfer_pending": {"transferred", "quarantined"},
    "transferred": {"ready", "quarantined"},
    "ready": {"write_pending", "quarantined"},
    "write_pending": {"durable", "ready", "quarantined"},      # ready: a temporary failure, retried from this buffer
    "durable": {"released"},
    "quarantined": {"released"},
    "released": set(),
}
READABLE = frozenset({"transferred", "ready", "write_pending", "durable", "quarantined"})


class BufferLifecycleError(SafetyGateError):
    """An operation that the buffer's ownership state does not permit (fail closed)."""


class TransferIntegrityError(SafetyGateError):
    """A transferred row does not match its staging checksum: the data are not established as original."""


class PoolUnavailable(SafetyGateError):
    """Capacity cannot be granted (the writer failed, the pool was cancelled or the wait timed out)."""


class BufferPool:
    """Bounded pool of transfer buffers (bytes and count). :meth:`reserve` blocks until capacity is free; it never
    over-commits. ``abort`` (a callable returning a reason or None) lets a waiting producer wake up when the consumer
    has failed, so a dead writer can never deadlock the producer."""

    def __init__(self, *, max_bytes: int, max_buffers: int):
        if max_bytes < 1 or max_buffers < 1:
            raise SafetyGateError("buffer pool bounds must be positive")
        self.max_bytes, self.max_buffers = int(max_bytes), int(max_buffers)
        self._cv = threading.Condition()
        self.bytes = self.buffers = 0
        self.peak_bytes = self.peak_buffers = 0
        self.wait_seconds = 0.0
        self.waits = 0
        self._cancelled: Optional[str] = None
        self._seq = 0

    def reserve(self, nbytes: int, *, timeout: Optional[float] = None,
                abort: Optional[Callable[[], Optional[str]]] = None) -> "TransferBuffer":
        if nbytes > self.max_bytes:
            raise PoolUnavailable(f"a {nbytes}-byte block exceeds the whole buffer pool ({self.max_bytes} bytes)")
        deadline = None if timeout is None else time.monotonic() + timeout
        t0 = time.perf_counter()
        waited = False
        with self._cv:
            while self.bytes + nbytes > self.max_bytes or self.buffers + 1 > self.max_buffers:
                if self._cancelled:
                    raise PoolUnavailable(f"buffer pool cancelled: {self._cancelled}")
                reason = abort() if abort is not None else None
                if reason:
                    raise PoolUnavailable(reason)
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise PoolUnavailable(f"no buffer capacity within {timeout} s (backpressure timeout)")
                waited = True
                self._cv.wait(0.05 if remaining is None else min(0.05, remaining))
            if self._cancelled:
                raise PoolUnavailable(f"buffer pool cancelled: {self._cancelled}")
            self.bytes += nbytes
            self.buffers += 1
            self.peak_bytes, self.peak_buffers = max(self.peak_bytes, self.bytes), max(self.peak_buffers, self.buffers)
            self._seq += 1
            seq = self._seq
        if waited:
            self.waits += 1
            self.wait_seconds += time.perf_counter() - t0
        return TransferBuffer(self, seq, nbytes)

    def _give_back(self, nbytes: int) -> None:
        with self._cv:
            self.bytes -= nbytes
            self.buffers -= 1
            self._cv.notify_all()

    def notify(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def cancel(self, reason: str) -> None:
        with self._cv:
            self._cancelled = reason
            self._cv.notify_all()

    def stats(self) -> dict:
        return {"buffer_bytes": self.bytes, "buffers": self.buffers, "peak_buffer_bytes": self.peak_bytes,
                "peak_buffers": self.peak_buffers, "max_buffer_bytes": self.max_bytes,
                "max_buffers": self.max_buffers, "backpressure_waits": self.waits,
                "backpressure_wait_seconds": self.wait_seconds}


class TransferBuffer:
    """One block's destination buffer (see the module docstring for the lifecycle)."""

    def __init__(self, pool: BufferPool, seq: int, nbytes: int):
        self.pool, self.buffer_id, self.nbytes = pool, f"buf{seq}", nbytes
        self.state = "reserved"
        self.history = ["reserved"]
        self._sources: list = []            # [(key, source tensor, staging sha256)]
        self._data = None                   # destination rows (torch tensor), owned by this buffer
        self.handle: Optional["TransferHandle"] = None
        self.reason: Optional[str] = None
        self._lock = threading.Lock()

    def _to(self, state: str) -> None:
        with self._lock:
            if state not in _NEXT[self.state]:
                raise BufferLifecycleError(f"{self.buffer_id}: illegal transition {self.state} -> {state}")
            self.state = state
            self.history.append(state)

    # ownership of the sources --------------------------------------------------------------------------------------
    def own_sources(self, rows: list[tuple[Any, Any, str]]) -> None:
        """Take ownership of the source rows (key, tensor, staging checksum). The caller must not mutate or free
        them until :meth:`release_sources` (after verified transfer)."""
        if not rows:
            raise BufferLifecycleError("a transfer buffer holds at least one row")
        self._to("source_owned")
        self._sources = list(rows)

    def begin_transfer(self, engine: "TransferEngine") -> "TransferHandle":
        self._to("transfer_pending")
        self.handle = engine.submit(self)
        return self.handle

    def complete_transfer(self, timeout: Optional[float] = None) -> None:
        """Wait for the copy, then verify every row against its staging checksum. Only a verified transfer makes
        the destination readable; a mismatch quarantines the buffer (never written as original data)."""
        if self.state != "transfer_pending" or self.handle is None:
            raise BufferLifecycleError(f"{self.buffer_id}: no pending transfer ({self.state})")
        try:
            data = self.handle.wait(timeout)
        except BaseException as exc:
            self.quarantine(f"transfer failed: {type(exc).__name__}: {exc}")
            raise
        from ..capture import rows_sha256

        got = rows_sha256(data)                       # O1: one byte view, per-row digests identical to M4
        if len(got) != len(self._sources):
            self._data = data
            self.quarantine(f"transferred {len(got)} row(s) for {len(self._sources)} source row(s)")
            raise TransferIntegrityError(f"{self.buffer_id}: row count differs after transfer")
        bad = [k for (k, _src, sha), digest in zip(self._sources, got) if digest != sha]
        if bad:
            self._data = data
            self.quarantine(f"{len(bad)} transferred row(s) differ from their staging checksum")
            raise TransferIntegrityError(f"{self.buffer_id}: rows {bad[:3]} differ from their staging checksum "
                                         "(source modified during transfer?)")
        self._data = data
        self._to("transferred")

    def release_sources(self) -> list:
        """Drop the references to the source rows; allowed only after a verified transfer (or quarantine)."""
        if self.state not in READABLE:
            raise BufferLifecycleError(f"{self.buffer_id}: sources cannot be released before a verified transfer "
                                       f"({self.state})")
        keys = [k for k, _s, _sha in self._sources]
        self._sources = [(k, None, sha) for k, _s, sha in self._sources]
        return keys

    def source_rows(self) -> list:
        """Rows to copy (transfer engines only; the source stays owned until verification)."""
        if self.state != "transfer_pending":
            raise BufferLifecycleError(f"{self.buffer_id}: sources are copied only during a transfer ({self.state})")
        return [s for _k, s, _sha in self._sources]

    @property
    def keys(self) -> list:
        return [k for k, _s, _sha in self._sources]

    @property
    def row_sha256(self) -> list[str]:
        return [sha for _k, _s, sha in self._sources]

    def read(self):
        """The destination rows. Refused before a verified transfer (an incomplete transfer is never consumed)."""
        if self.state not in READABLE or self._data is None:
            raise BufferLifecycleError(f"{self.buffer_id}: destination read before the transfer completed and "
                                       f"verified ({self.state})")
        return self._data

    # writer hand-off -------------------------------------------------------------------------------------------------
    def mark_ready(self) -> None:
        self._to("ready")

    def mark_write_pending(self) -> None:
        self._to("write_pending")

    def mark_retry(self) -> None:
        self._to("ready")

    def mark_durable(self) -> None:
        self._to("durable")

    def quarantine(self, reason: str) -> None:
        if self.state in ("quarantined", "released"):
            return
        self.reason = reason
        self._to("quarantined")

    def release(self) -> None:
        """Return the capacity. Only a durable, quarantined or never-filled buffer may be released; a buffer with a
        pending transfer or write is never released or reused."""
        if self.state == "released":
            raise BufferLifecycleError(f"{self.buffer_id}: already released (buffers are never reused)")
        if self.state not in ("durable", "quarantined", "reserved"):
            raise BufferLifecycleError(f"{self.buffer_id}: cannot release while {self.state}")
        self._to("released")
        self._data = None
        self._sources = []
        self.pool._give_back(self.nbytes)


# -- transfer engines -------------------------------------------------------------------------------------------------


class TransferHandle:
    """A pending copy. ``done()`` may be False long after submission; only :meth:`wait` establishes completion."""

    def __init__(self, future: Future):
        self._future = future

    def done(self) -> bool:
        return self._future.done()

    def wait(self, timeout: Optional[float] = None):
        return self._future.result(timeout)


def _copy_rows(buffer: TransferBuffer):
    import torch

    rows = buffer.source_rows()
    out = torch.empty((len(rows),) + tuple(rows[0].shape), dtype=rows[0].dtype)
    for i, r in enumerate(rows):
        out[i].copy_(r)
    return out


class TransferEngine:
    name = "abstract"

    def submit(self, buffer: TransferBuffer) -> TransferHandle:   # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class SynchronousTransfer(TransferEngine):
    """Reference path: the copy happens in the calling thread; the handle is complete on return."""

    name = "synchronous"

    def submit(self, buffer: TransferBuffer) -> TransferHandle:
        f: Future = Future()
        try:
            f.set_result(_copy_rows(buffer))
        except BaseException as exc:  # noqa: BLE001 - delivered through the handle, never swallowed
            f.set_exception(exc)
        return TransferHandle(f)


class SimulatedAsyncTransfer(TransferEngine):
    """CPU worker standing in for an asynchronous device-to-host copy (tests only; no GPU semantics claimed). ``gate``
    (an Event) holds completion until set; ``before_copy`` / ``fail`` are explicit fault-injection hooks."""

    name = "simulated_async"

    def __init__(self, *, gate: Optional[threading.Event] = None,
                 before_copy: Optional[Callable[[TransferBuffer], None]] = None,
                 fail: Optional[Callable[[TransferBuffer], Optional[BaseException]]] = None):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m5-transfer")
        self.gate, self.before_copy, self.fail = gate, before_copy, fail

    def submit(self, buffer: TransferBuffer) -> TransferHandle:
        def run():
            if self.gate is not None:
                self.gate.wait()
            if self.before_copy is not None:
                self.before_copy(buffer)
            if self.fail is not None:
                exc = self.fail(buffer)
                if exc is not None:
                    raise exc
            return _copy_rows(buffer)
        return TransferHandle(self._pool.submit(run))

    def close(self) -> None:
        if self.gate is not None:
            self.gate.set()
        self._pool.shutdown(wait=True)


def make_transfer_engine(name: str) -> TransferEngine:
    if name == "synchronous":
        return SynchronousTransfer()
    if name == "simulated_async":
        return SimulatedAsyncTransfer()
    raise SafetyGateError(f"transfer engine {name!r} is not available offline (no CUDA engine is implemented; GPU "
                          "transfer requires separately authorized validation)")
