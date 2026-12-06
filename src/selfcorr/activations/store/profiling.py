"""Diagnostic profiling of the M5 storage write path (M5-P1; diagnostic only, never used by production code).

:func:`instrument` temporarily wraps named functions of the storage path with timing spans and restores them on
exit. Nothing in the storage modules is edited and nothing is enabled unless a test or the diagnosis script enters
:func:`instrument` explicitly.

Timing model:

* Spans nest per thread. Every span records ``inclusive`` wall time and ``self`` wall time (inclusive minus its
  direct child spans), plus inclusive thread CPU time, call count and an optional byte count.
* A span is keyed by its full path (``block_write/payload_sync/os.fsync``), so a function called from different
  places (``os.fsync`` for payload data versus journal metadata) is attributed to each caller separately.
* Self times of all spans on one thread do not overlap; their sum plus the unattributed remainder equals the measured
  interval on that thread. Writer-thread and producer-thread totals are reported separately and never added together
  as elapsed time.
* ``sha256`` calls inside the block writer all go through one helper. They are told apart by the operation that
  preceded them in the same parent span: after ``serialize`` the hash is the logical block hash, after ``encode``
  the physical hash, after ``readback_io`` the read-back hash.

Every wrapped call costs a few microseconds (two ``perf_counter`` and two ``thread_time`` calls plus dictionary
updates). The overhead is measured by comparing instrumented and uninstrumented runs, not assumed.
"""

from __future__ import annotations

import functools
import os
import pathlib
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

_SHA_AFTER = {"serialize": "sha256_logical", "encode": "sha256_physical", "readback_io": "sha256_readback"}


class Profiler:
    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self.stats: dict[tuple[str, str], dict[str, float]] = {}    # (thread name, path) -> totals

    def _stack(self) -> list:
        st = getattr(self._local, "stack", None)
        if st is None:
            st = self._local.stack = []
        return st

    def last_child(self) -> Optional[str]:
        st = self._stack()
        return st[-1][2] if st else None

    @contextmanager
    def span(self, name: str, nbytes: Optional[int] = None) -> Iterator[None]:
        st = self._stack()
        frame = [name, 0.0, None]                   # name, time spent in direct children, last direct child
        path = "/".join([f[0] for f in st] + [name])
        st.append(frame)
        t0, c0 = time.perf_counter(), time.thread_time()
        try:
            yield
        finally:
            dt, dc = time.perf_counter() - t0, time.thread_time() - c0
            st.pop()
            if st:
                st[-1][1] += dt
                st[-1][2] = name
            key = (threading.current_thread().name, path)
            with self._lock:
                s = self.stats.get(key)
                if s is None:
                    s = self.stats[key] = {"calls": 0, "inclusive_s": 0.0, "self_s": 0.0, "cpu_inclusive_s": 0.0,
                                           "bytes": 0}
                s["calls"] += 1
                s["inclusive_s"] += dt
                s["self_s"] += dt - frame[1]
                s["cpu_inclusive_s"] += dc
                if nbytes is not None:
                    s["bytes"] += int(nbytes)

    def wrap(self, fn: Callable, name: str, *, nbytes: Optional[Callable[..., Optional[int]]] = None,
             classify: Optional[Callable[[], str]] = None) -> Callable:
        prof = self

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            label = classify() if classify is not None else name
            n = None
            if nbytes is not None:
                try:
                    n = nbytes(*args, **kwargs)
                except Exception:  # noqa: BLE001 - a byte count is optional evidence
                    n = None
            with prof.span(label, n):
                return fn(*args, **kwargs)

        wrapper.__wrapped_by_profiler__ = True    # type: ignore[attr-defined]
        return wrapper

    def report(self) -> list[dict]:
        """One row per (thread, path), sorted by thread then by inclusive time."""
        rows = [{"thread": t, "path": p, "depth": p.count("/"), **{k: (round(v, 9) if isinstance(v, float) else v)
                                                                 for k, v in s.items()}}
                for (t, p), s in self.stats.items()]
        return sorted(rows, key=lambda r: (r["thread"], -r["inclusive_s"]))

    def self_totals(self) -> dict[str, dict[str, float]]:
        """Self time per leaf category name (the last path component), per thread; non-overlapping per thread."""
        out: dict[str, dict[str, float]] = {}
        for (thread, path), s in self.stats.items():
            name = path.rsplit("/", 1)[-1]
            d = out.setdefault(thread, {})
            d[name] = d.get(name, 0.0) + s["self_s"]
        return out


def _bytes_arg(i: int) -> Callable[..., Optional[int]]:
    def f(*args: Any, **_k: Any) -> Optional[int]:
        x = args[i]
        return len(x) if isinstance(x, (bytes, bytearray, memoryview)) else None
    return f


@contextmanager
def instrument(prof: Profiler, *, include_os: bool = True) -> Iterator[Profiler]:
    """Wrap the storage write path for the duration of the block. Restores every patched attribute on exit."""
    from ...generation import natural
    from .. import capture as capmod
    from . import artifact, backend, benchmark, sink, transfer, writer
    from .backend import LocalActivationStore, StagingShard
    from .transfer import BufferPool, TransferBuffer

    patched: list[tuple[Any, str, Any]] = []

    def patch(obj: Any, attr: str, name: str, **kw: Any) -> None:
        orig = getattr(obj, attr)
        patched.append((obj, attr, orig))
        setattr(obj, attr, prof.wrap(orig, name, **kw))

    def proxy_model(module: Any, attr: str, name: str) -> None:
        """Replace ``module.<Model>`` by a callable namespace whose construction and ``model_validate`` are spans."""
        model = getattr(module, attr)

        class _Proxy:
            def __new__(cls, *a: Any, **k: Any):          # construction: Model(...)
                with prof.span(name):
                    return model(*a, **k)

            @staticmethod
            def model_validate(*a: Any, **k: Any):
                with prof.span(name):
                    return model.model_validate(*a, **k)

        patched.append((module, attr, model))
        setattr(module, attr, _Proxy)

    def sha_kind() -> str:
        return _SHA_AFTER.get(prof.last_child() or "", "sha256_other")

    def row_sha_kind() -> str:
        st = prof._stack()
        return "transfer_verify_row_sha256" if st and st[-1][0] == "transfer_complete_verify" else "row_sha256"

    # tensor preparation and transfer
    patch(benchmark, "_rows", "synthetic_rows")
    patch(capmod, "tensor_sha256", "row_sha256", classify=row_sha_kind)
    patch(capmod, "rows_sha256", "row_sha256_batch", classify=lambda: "transfer_verify_row_sha256_batch"
          if row_sha_kind() == "transfer_verify_row_sha256" else "row_sha256_batch")
    patch(BufferPool, "reserve", "buffer_reserve")
    patch(TransferBuffer, "own_sources", "ownership_setup")
    patch(TransferBuffer, "begin_transfer", "transfer_copy")
    patch(TransferBuffer, "complete_transfer", "transfer_complete_verify")
    patch(TransferBuffer, "release_sources", "source_release")
    patch(transfer, "_copy_rows", "row_copy")
    # writer: encoding and hashing
    patch(writer.BlockWriter, "submit", "writer_submit")
    patch(writer.BlockWriter, "_write", "block_write")
    patch(writer, "tensor_to_bytes", "serialize")
    patch(writer, "encode", "encode")
    patch(writer, "sha256", "sha256", nbytes=_bytes_arg(0), classify=sha_kind)
    patch(writer, "block_id", "block_id_hash")
    patch(writer, "commit_id_of", "commit_id_hash")
    proxy_model(writer, "BlockLocator", "pydantic_block_locator")
    proxy_model(writer, "ActivationBlock", "pydantic_activation_block")
    proxy_model(writer, "BlockCommitRecord", "pydantic_commit_record")
    proxy_model(writer, "ShardBlockEntry", "pydantic_shard_entry")
    # payload I/O
    patch(StagingShard, "__init__", "staging_open")
    patch(StagingShard, "append", "payload_append", nbytes=_bytes_arg(1))
    patch(StagingShard, "fsync", "payload_sync")
    patch(StagingShard, "read_back", "readback_io")
    patch(StagingShard, "close", "shard_close")
    # journal and publication
    patch(LocalActivationStore, "commit_block", "journal_commit")
    patch(natural, "_bytes", "canonical_json")
    patch(natural, "_write_tmp", "tmp_write")
    patch(backend, "create_exclusive_bytes", "create_exclusive")
    patch(writer.BlockWriter, "_publish", "shard_finalize")
    patch(backend, "file_sha256", "shard_file_sha256")
    patch(LocalActivationStore, "publish_staged_file", "shard_publish")
    proxy_model(backend, "ShardManifest", "pydantic_shard_manifest")
    patch(backend, "_json_bytes", "digest_reserialize")
    patch(LocalActivationStore, "publish_index", "index_publish")
    patch(LocalActivationStore, "publish_record", "record_publish")
    patch(LocalActivationStore, "shard_manifest", "shard_manifest_read")
    # trace-level artifact
    patch(benchmark, "build_and_publish", "trace_publish")
    patch(artifact, "reconcile_blocks", "reconcile_blocks")
    patch(artifact, "check_blocks_published", "check_blocks_published")
    patch(artifact, "activation_index_id", "index_id_hash")
    proxy_model(artifact, "ActivationIndex", "pydantic_activation_index")
    patch(artifact, "storage_record_id", "record_id_hash")
    patch(artifact, "logical_content_sha256", "logical_content_hash")
    proxy_model(artifact, "ActivationStorageRecord", "pydantic_storage_record")
    patch(artifact.LayerDigest, "add", "layer_digest_add")
    # sink bookkeeping (storage-backed capture runs)
    patch(sink.StorageBackedCaptureSink, "_reap", "sink_reap")
    patch(sink.StorageBackedCaptureSink, "_inflight_transfers", "sink_inflight_scan")
    patch(sink.StorageBackedCaptureSink, "_emit", "sink_emit")
    patch(sink.StorageBackedCaptureSink, "backpressure", "sink_backpressure")
    # grouped commitment (modes B/C share the writer; M5-P2)
    patch(writer.BlockWriter, "_flush_group", "group_flush")
    patch(writer.BlockWriter, "_reconcile", "commit_reconcile")
    patch(LocalActivationStore, "commit_group", "group_journal_commit")
    patch(writer, "group_id_of", "group_id_hash")
    proxy_model(writer, "GroupCommitRecord", "pydantic_group_record")
    if include_os:
        patch(os, "fsync", "os.fsync")
        patch(os, "link", "os.link")
        patch(tempfile, "mkstemp", "mkstemp")
        patch(pathlib.Path, "unlink", "unlink")
    try:
        yield prof
    finally:
        for obj, attr, orig in reversed(patched):
            setattr(obj, attr, orig)
