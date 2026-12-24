"""M5-P1/M5-P2 storage write-path measurement harness (synthetic tensors only; never used by production code).

:func:`write_case` is the write phase of :func:`.benchmark.run_case` (same synthetic rows, seeds, row hashing, buffer
pool rule, transfer, writer, shard finalization and trace-level publication, timed over the same interval), with
two additions: the writer runs in any synchronization mode of :class:`~.writer.BlockWriter` (``per_block`` = mode A,
``group_payload`` = mode B (diagnostic), ``group_commit`` = mode C; M5-P1 named B/C ``experimental_*``), and every
run counts synchronization and publication operations. With ``profile=True`` the write path is additionally wrapped by
:func:`.profiling.instrument` for runtime attribution.

:func:`verify_corpus` reads every stored row back through the verified reader and compares it bit for bit with the
regenerated synthetic source, and reports per-layer coverage and logical content digests, so the logical corpus of
different modes can be compared exactly (physical layouts and representation-specific ids may differ).

Crash child: ``python -m selfcorr.activations.store.sync_experiments <root> <case json> <fault point> <hit>`` runs
:func:`write_case` and terminates with ``os._exit(77)`` (no cleanup) at the ``hit``-th time the fault point is
reached.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from ...contracts.activation_storage import CaptureEvidenceRef
from ...contracts.positions import PositionSet
from ...contracts.reasoning_trace import reasoning_trace_id
from .backend import FaultPoints, LocalActivationStore, StagingShard
from .encoding import ELEMENT_BYTES, bits_equal, native_encoding
from .transfer import BufferPool, SynchronousTransfer
from .writer import BlockJob, BlockWriter, WriterUnavailable

CRASH_EXIT = 77


@dataclass(frozen=True)
class SyncCase:
    name: str
    traces: int = 4
    layers: int = 8
    positions: int = 512
    hidden: int = 512
    dtype: str = "bfloat16"
    block_rows: int = 64
    shard_max_bytes: int = 8 << 20
    codec: Optional[str] = None
    container: str = "native"
    writer: str = "sync"
    distribution: str = "normal"
    seed: int = 0
    sync_mode: str = "per_block"             # per_block (A) | group_payload (B, diagnostic) | group_commit (C)
    group_blocks: int = 1
    group_logical_bytes: int = 4 << 20
    group_physical_bytes: Optional[int] = None   # None: equal to the logical bound
    max_age_s: Optional[float] = None
    max_pending_jobs: int = 4
    pool_buffers: Optional[int] = None       # None: the original benchmark rule (8 buffers)
    submit_gap_s: float = 0.0                # low-volume simulation: pause between submissions

    @property
    def logical_bytes(self) -> int:
        return self.traces * self.layers * self.positions * self.hidden * ELEMENT_BYTES[self.dtype]

    @property
    def block_bytes(self) -> int:
        return self.block_rows * self.hidden * ELEMENT_BYTES[self.dtype]

    def bench_case(self):
        from .benchmark import BenchCase

        return BenchCase(name=self.name, traces=self.traces, layers=self.layers, positions=self.positions,
                         hidden=self.hidden, dtype=self.dtype, block_rows=self.block_rows,
                         shard_max_bytes=self.shard_max_bytes, codec=self.codec, container=self.container,
                         writer=self.writer, distribution=self.distribution, seed=self.seed)

    def pool_limits(self) -> tuple[int, int]:
        """(max_bytes, max_buffers). The original rule, widened only as far as a group needs (group + queue + 1)."""
        buffers = self.pool_buffers or (8 if self.sync_mode == "per_block" else
                                        max(8, self.group_blocks + self.max_pending_jobs + 1))
        nbytes = max(4 << 20, self.block_bytes * 4, self.block_bytes * buffers)
        return nbytes, buffers


def store_class(sync_mode: str):
    """Every mode is read by the supported backend (P1-D2); kept for callers of the M5-P1 interface."""
    return LocalActivationStore


@contextmanager
def _counting() -> Iterator[Counter]:
    """Cheap operation counters (always on): payload fsyncs, all fsyncs, exclusive publications."""
    from ...generation import natural

    c: Counter = Counter()
    orig_fsync, orig_shard_fsync, orig_ce = os.fsync, StagingShard.fsync, natural.create_exclusive_bytes

    def fsync(fd):
        c["os_fsync"] += 1
        return orig_fsync(fd)

    def shard_fsync(self):
        c["staging_fsync"] += 1
        return orig_shard_fsync(self)

    def ce(path, payload, **kw):
        c["exclusive_publications"] += 1
        return orig_ce(path, payload, **kw)

    os.fsync, StagingShard.fsync, natural.create_exclusive_bytes = fsync, shard_fsync, ce
    try:
        yield c
    finally:
        os.fsync, StagingShard.fsync, natural.create_exclusive_bytes = orig_fsync, orig_shard_fsync, orig_ce


def write_case(case: SyncCase, root: Path, *, profile: bool = False, faults: Optional[FaultPoints] = None) -> dict:
    """Write and publish ``case`` under ``root`` (caller removes it). Returns measurements (and a profile)."""
    from . import benchmark as bm
    from .. import capture as capmod
    from .profiling import Profiler, instrument

    prof = Profiler() if profile else None
    store = store_class(case.sync_mode)(root / "store", create=True, faults=faults)
    enc = native_encoding(case.dtype, container=case.container, codec=case.codec)
    pool_bytes, pool_buffers = case.pool_limits()
    pool = BufferPool(max_bytes=pool_bytes, max_buffers=pool_buffers)

    def done(job):
        if job.buffer.state in ("durable", "quarantined"):
            job.buffer.release()
        pool.notify()

    grouped = case.sync_mode != "per_block"
    writer = BlockWriter(store, lambda d: enc, sync_mode=case.sync_mode, group_blocks=case.group_blocks,
                         group_logical_bytes=case.group_logical_bytes if grouped else None,
                         group_physical_bytes=case.group_physical_bytes if grouped else None,
                         max_age_s=case.max_age_s if grouped else None, pool=pool, mode=case.writer,
                         max_pending_jobs=case.max_pending_jobs, shard_max_bytes=case.shard_max_bytes, on_done=done,
                         faults=store.faults)
    eng = SynchronousTransfer()
    bcase = case.bench_case()
    jobs_by_trace: dict[int, list[BlockJob]] = {}
    digests: dict = {}
    cap_ids: dict[int, tuple[str, str]] = {}
    marks: dict[str, float] = {}
    from contextlib import ExitStack

    with ExitStack() as stack:
        counts = stack.enter_context(_counting())
        if prof is not None:
            stack.enter_context(instrument(prof))
        from .artifact import LayerDigest

        t0 = time.perf_counter()
        for t in range(case.traces):
            attempt = f"att_{t:024x}"
            cap = f"cap_{t + 1:024x}"
            cap_ids[t] = (attempt, cap)
            for L in range(case.layers):
                rows = bm._rows(bcase, t, L)
                d = digests.setdefault((t, L), LayerDigest())
                for start in range(0, case.positions, case.block_rows):
                    chunk = rows[start:start + case.block_rows]
                    pos = list(range(start, start + chunk.shape[0]))
                    shas = [capmod.tensor_sha256(r) for r in chunk]
                    for p, s in zip(pos, shas):
                        d.add(p, s)
                    buf = pool.reserve(chunk.numel() * chunk.element_size(), timeout=600)
                    buf.own_sources([(("bench", attempt, "natural", L, p), chunk[i], shas[i])
                                     for i, p in enumerate(pos)])
                    buf.begin_transfer(eng)
                    buf.complete_transfer()
                    buf.release_sources()
                    job = BlockJob(job_id=f"t{t}l{L}p{start}", session_id="bench", attempt_id=attempt,
                                   capture_manifest_id=cap, trace_id=reasoning_trace_id(attempt), layer=L,
                                   positions=PositionSet.span(pos[0], pos[-1] + 1), source_forwards=[0], buffer=buf,
                                   logical_dtype=case.dtype, hidden_size=case.hidden, logical_sha256="",
                                   row_sha256=shas)
                    jobs_by_trace.setdefault(t, []).append(job)
                    try:
                        writer.submit(job, timeout=600)
                    except WriterUnavailable:             # disabled by an earlier failure: never written
                        job.status = "not_submitted"
                        buf.quarantine("writer unavailable")
                        buf.release()
                    if case.submit_gap_s:
                        time.sleep(case.submit_gap_s)
                        writer.poll()
        marks["submitted"] = time.perf_counter() - t0
        writer.drain(600)
        writer.finish_session("bench")
        writer.close()
        marks["writer_closed"] = time.perf_counter() - t0
        ok = all(j.status == "durable" for js in jobs_by_trace.values() for j in js)
        if ok:
            for t, (attempt, cap) in cap_ids.items():
                captured = {L: PositionSet.span(0, case.positions) for L in range(case.layers)}
                bm.build_and_publish(store, capture_manifest_id=cap, trace_id=reasoning_trace_id(attempt),
                                     attempt_id=attempt,
                                     evidence=CaptureEvidenceRef(kind="capture_manifest", sha256="0" * 64,
                                                                 capture_status="complete"),
                                     captured=captured, hidden_size=case.hidden, encoding=enc,
                                     blocks=[j.block for j in jobs_by_trace[t]], failures=[], unstored={},
                                     provenance=bm._provenance(), prompt_tokens=case.positions, processed=0,
                                     layer_digests={L: digests[(t, L)].hexdigest() for L in range(case.layers)},
                                     details={"benchmark": case.name, "synthetic": True})
        write_s = time.perf_counter() - t0
    usage = store.disk_usage()
    blocks = sum(len(js) for js in jobs_by_trace.values())
    sync = writer.sync_stats if case.sync_mode != "per_block" else None
    out = {"case": asdict(case), "status": "measured" if ok else "failed", "logical_bytes": case.logical_bytes,
           "physical_bytes": usage["shards"], "metadata_bytes": usage["journal"] + usage["indexes"] + usage["records"],
           "journal_bytes": usage["journal"], "temporary_disk_bytes": sum(usage.values()),
           "blocks": blocks, "shards": len(store.published_shards()), "write_seconds": write_s,
           "phase_seconds": {"submit_loop": marks["submitted"],
                             "drain_finish_close": marks["writer_closed"] - marks["submitted"],
                             "trace_publication": write_s - marks["writer_closed"]},
           "logical_mib_per_s": case.logical_bytes / write_s / (1 << 20),
           "physical_mib_per_s": usage["shards"] / write_s / (1 << 20),
           "counts": dict(counts), "writer_stats": dict(writer.stats), "pool": pool.stats(),
           "not_submitted": sum(1 for js in jobs_by_trace.values() for j in js if j.status == "not_submitted"),
           "pool_limits": {"max_bytes": pool_bytes, "max_buffers": pool_buffers},
           "peak_resident_tensor_bytes": pool.stats()["peak_buffer_bytes"],
           "store_root": None}
    if sync is not None:
        sizes = sync["group_sizes"]
        lat = sorted(sync["group_latency_s"])
        age = sorted(sync["group_age_at_flush_s"])
        out["sync"] = {"mode": case.sync_mode, "effective_group_blocks": case.group_blocks,
                       "effective_group_logical_bytes": case.group_logical_bytes,
                       "effective_group_physical_bytes": case.group_physical_bytes or case.group_logical_bytes,
                       "max_age_s": case.max_age_s,
                       "payload_syncs": sync["payload_syncs"], "journal_publications": sync["journal_publications"],
                       "groups": sync["groups"], "group_size_min": min(sizes) if sizes else None,
                       "group_size_max": max(sizes) if sizes else None,
                       "group_size_mean": sum(sizes) / len(sizes) if sizes else None,
                       "max_uncommitted_bytes": sync["peak_group_physical_bytes"],
                       "max_uncommitted_logical_bytes": sync["peak_group_logical_bytes"],
                       "max_uncommitted_blocks": sync["peak_group_blocks"],
                       "max_group_physical_bytes": max(sync["group_physical_bytes"], default=None),
                       "max_group_logical_bytes": max(sync["group_logical_bytes"], default=None),
                       "group_age_at_flush_median_s": age[len(age) // 2] if age else None,
                       "group_age_at_flush_max_s": age[-1] if age else None,
                       "group_latency_median_s": lat[len(lat) // 2] if lat else None,
                       "group_latency_max_s": lat[-1] if lat else None,
                       "flush_reasons": sync["flush_reasons"],
                       "payload_sync_seconds": sync["payload_sync_seconds"],
                       "journal_seconds": sync["journal_seconds"]}
    else:
        biggest = max((j.block.locator["length"] for js in jobs_by_trace.values() for j in js if j.block), default=0)
        out["sync"] = {"mode": "per_block", "effective_group_blocks": 1, "effective_group_logical_bytes": None,
                       "payload_syncs": counts["staging_fsync"], "journal_publications": blocks,
                       "groups": blocks, "group_size_min": 1, "group_size_max": 1, "group_size_mean": 1.0,
                       "max_uncommitted_bytes": biggest, "max_uncommitted_blocks": 1,
                       "note": "by construction: append, fsync, read back and commit before the next block"}
    if prof is not None:
        out["profile"] = prof.report()
    out["_store"] = store
    return out


def verify_corpus(store: LocalActivationStore, case: SyncCase) -> dict:
    """Read every stored row through the verified reader; compare bit for bit with the regenerated source rows."""
    from . import benchmark as bm
    from .reader import ActivationReader

    reader = ActivationReader(store, strict=True)
    bcase = case.bench_case()
    out: dict[str, Any] = {"bitwise_equal": True, "traces": {}}
    for t in range(case.traces):
        cap = f"cap_{t + 1:024x}"
        rec = reader.record(cap)
        layers = {}
        for L in range(case.layers):
            res = reader.read(cap, L, range(case.positions))
            src = bm._rows(bcase, t, L)
            same = len(res.available()) == case.positions and all(bits_equal(res.rows[p], src[p])
                                                                  for p in range(case.positions))
            out["bitwise_equal"] = out["bitwise_equal"] and same
            x = next(x for x in rec.layers if x.layer == L)
            layers[L] = {"stored": [list(r) for r in x.stored.ranges], "content_sha256": x.content_sha256}
        out["traces"][cap] = {"logical_content_sha256": rec.logical_content_sha256,
                              "storage_status": rec.storage_status, "layers": layers}
    return out


def logical_signature(corpus: dict) -> dict:
    """The representation-independent part of :func:`verify_corpus` (equal across modes iff logically equal)."""
    return {cap: {"logical_content_sha256": t["logical_content_sha256"], "status": t["storage_status"],
                  "layers": {str(L): x for L, x in t["layers"].items()}} for cap, t in corpus["traces"].items()}


def _crash_child(argv: list[str]) -> int:
    root, case = Path(argv[0]), SyncCase(**json.loads(argv[1]))
    point, hit = argv[2], int(argv[3])
    n = {"k": 0}

    def crash(**_ctx):
        n["k"] += 1
        if n["k"] == hit:
            os._exit(CRASH_EXIT)                     # no cleanup: a real process termination

    write_case(case, root, faults=FaultPoints({point: crash}))
    return 0


if __name__ == "__main__":                            # pragma: no cover - exercised through subprocess tests
    sys.exit(_crash_child(sys.argv[1:]))
