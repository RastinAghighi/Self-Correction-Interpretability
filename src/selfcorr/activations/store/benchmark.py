"""Bounded, reproducible storage benchmarks on synthetic tensors (M5-D9; D-228).

Every benchmark case writes a few synthetic "traces" (layers x positions x hidden, native dtype) through the SAME
storage path as capture (bounded transfer buffers -> block writer -> block commits -> shard publication -> index and
trace-level record), then reads them back through the verified reader. Measured quantities are wall-clock times on
this machine, byte counts and (where the platform exposes it) the peak working set of the benchmark process; they are
reported as ``measured``. Anything not measured here (GPU transfer, production hardware, real activation
compressibility, multi-host storage) is ``unknown`` - never zero. Extrapolations are arithmetic on declared model
dimensions and are labelled ``derived``; they are never presented as measurements.

Synthetic data are never model activations: compression ratios on them say nothing about real activations.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from ...contracts.activation_storage import CaptureEvidenceRef
from ...contracts.common import RecordProvenance
from ...contracts.positions import PositionSet
from ...contracts.reasoning_trace import reasoning_trace_id
from .artifact import build_and_publish
from .backend import LocalActivationStore
from .encoding import ELEMENT_BYTES, native_encoding
from .reader import ActivationReader
from .transfer import BufferPool, SynchronousTransfer
from .writer import BlockJob, BlockWriter


@dataclass(frozen=True)
class BenchCase:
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

    @property
    def logical_bytes(self) -> int:
        return self.traces * self.layers * self.positions * self.hidden * ELEMENT_BYTES[self.dtype]


@dataclass
class BenchResult:
    case: dict
    status: str = "measured"
    logical_bytes: int = 0
    physical_bytes: int = 0
    metadata_bytes: int = 0
    compression_ratio: Optional[float] = None
    write_seconds: Optional[float] = None
    write_throughput_bps: Optional[float] = None
    full_read_seconds: Optional[float] = None
    full_read_throughput_bps: Optional[float] = None
    single_position_read_seconds: Optional[float] = None
    single_position_bytes_read: Optional[int] = None
    window_read_seconds: Optional[float] = None
    patterns: dict = field(default_factory=dict)          # access pattern -> {median_seconds, bytes_read, ...}
    encode_seconds: Optional[float] = None
    raw_physical_read_seconds: Optional[float] = None
    verification_and_decode_overhead_seconds: Optional[float] = None
    recovery_scan_seconds: Optional[float] = None
    verified_copy_seconds: Optional[float] = None
    verified_copy_bytes: Optional[int] = None
    writer_peak_queue: Optional[int] = None
    producer_waits: Optional[int] = None
    pool_backpressure_waits: Optional[int] = None
    repetitions: int = 3
    cache_state: str = "warm (OS page cache not controlled; cold-cache reads not distinguishable)"
    blocks: int = 0
    shards: int = 0
    peak_working_set_bytes: Optional[int] = None
    notes: list[str] = field(default_factory=list)


def peak_working_set_bytes() -> Optional[int]:
    """Peak resident memory of THIS process, or None (unknown) where the platform does not expose it."""
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        try:
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE          # pseudo-handle: must not be truncated to int
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            ok = fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        except (AttributeError, OSError):
            return None
        return int(pmc.PeakWorkingSetSize) if ok else None
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(kb) * (1 if sys.platform == "darwin" else 1024)
    except (ImportError, OSError):
        return None


def _rows(case: BenchCase, trace: int, layer: int):
    from ...testing.storage_fixtures import synthetic_rows

    return synthetic_rows(case.positions, case.hidden, case.dtype, kind=case.distribution,
                          seed=case.seed * 1_000_003 + trace * 1009 + layer)


def _provenance() -> RecordProvenance:
    from ...testing.capture_fixtures import TEST_PROVENANCE

    return RecordProvenance(**TEST_PROVENANCE)


def run_case(case: BenchCase, root: Path) -> BenchResult:
    """Write, publish and read back ``case.traces`` synthetic traces under ``root`` (which the caller removes)."""
    from ..capture import tensor_sha256
    from .artifact import LayerDigest

    res = BenchResult(case=asdict(case), logical_bytes=case.logical_bytes)
    store = LocalActivationStore(root / "store", create=True)
    enc = native_encoding(case.dtype, container=case.container, codec=case.codec)
    pool = BufferPool(max_bytes=max(4 << 20, case.block_rows * case.hidden * ELEMENT_BYTES[case.dtype] * 4),
                      max_buffers=8)
    def done(job):
        if job.buffer.state in ("durable", "quarantined"):
            job.buffer.release()                          # bounded: capacity returns as soon as a block is durable
        pool.notify()

    writer = BlockWriter(store, lambda d: enc, mode=case.writer, max_pending_jobs=4,
                         shard_max_bytes=case.shard_max_bytes, on_done=done)
    eng = SynchronousTransfer()
    jobs_by_trace: dict[int, list[BlockJob]] = {}
    digests: dict[tuple[int, int], LayerDigest] = {}
    cap_ids = {}
    t0 = time.perf_counter()
    for t in range(case.traces):
        attempt = f"att_{t:024x}"
        cap = f"cap_{t + 1:024x}"
        cap_ids[t] = (attempt, cap)
        for L in range(case.layers):
            rows = _rows(case, t, L)
            d = digests.setdefault((t, L), LayerDigest())
            for start in range(0, case.positions, case.block_rows):
                chunk = rows[start:start + case.block_rows]
                pos = list(range(start, start + chunk.shape[0]))
                shas = [tensor_sha256(r) for r in chunk]
                for p, s in zip(pos, shas):
                    d.add(p, s)
                buf = pool.reserve(chunk.numel() * chunk.element_size(), timeout=600)
                buf.own_sources([(("bench", attempt, "natural", L, p), chunk[i], shas[i]) for i, p in enumerate(pos)])
                buf.begin_transfer(eng)
                buf.complete_transfer()
                buf.release_sources()
                job = BlockJob(job_id=f"t{t}l{L}p{start}", session_id="bench", attempt_id=attempt,
                               capture_manifest_id=cap, trace_id=reasoning_trace_id(attempt), layer=L,
                               positions=PositionSet.span(pos[0], pos[-1] + 1), source_forwards=[0], buffer=buf,
                               logical_dtype=case.dtype, hidden_size=case.hidden, logical_sha256="",
                               row_sha256=shas)
                writer.submit(job, timeout=600)
                jobs_by_trace.setdefault(t, []).append(job)
    writer.drain(600)
    writer.finish_session("bench")
    writer.close()
    if any(j.status != "durable" for js in jobs_by_trace.values() for j in js):
        res.status = "failed"
        res.notes.append("not every block became durable")
        return res
    for t, (attempt, cap) in cap_ids.items():
        captured = {L: PositionSet.span(0, case.positions) for L in range(case.layers)}
        build_and_publish(store, capture_manifest_id=cap, trace_id=reasoning_trace_id(attempt), attempt_id=attempt,
                          evidence=CaptureEvidenceRef(kind="capture_manifest", sha256="0" * 64,
                                                      capture_status="complete"),
                          captured=captured, hidden_size=case.hidden, encoding=enc,
                          blocks=[j.block for j in jobs_by_trace[t]], failures=[], unstored={},
                          provenance=_provenance(), prompt_tokens=case.positions, processed=0,
                          layer_digests={L: digests[(t, L)].hexdigest() for L in range(case.layers)},
                          details={"benchmark": case.name, "synthetic": True})
    res.write_seconds = time.perf_counter() - t0
    usage = store.disk_usage()
    res.physical_bytes = usage["shards"]
    res.metadata_bytes = usage["journal"] + usage["indexes"] + usage["records"]
    res.compression_ratio = case.logical_bytes / res.physical_bytes if res.physical_bytes else None
    res.write_throughput_bps = case.logical_bytes / res.write_seconds if res.write_seconds else None
    res.blocks = sum(len(js) for js in jobs_by_trace.values())
    res.shards = len(store.published_shards())
    reader = ActivationReader(store, strict=True)
    t1 = time.perf_counter()
    for t, (_a, cap) in cap_ids.items():
        for L in range(case.layers):
            reader.read(cap, L, range(case.positions))
    res.full_read_seconds = time.perf_counter() - t1
    res.full_read_throughput_bps = case.logical_bytes / res.full_read_seconds if res.full_read_seconds else None
    cap = cap_ids[case.traces - 1][1]
    reader = ActivationReader(store, strict=True)
    reader.metadata(cap)                                     # resolution excluded from the single-position timing
    t2 = time.perf_counter()
    one = reader.read(cap, case.layers // 2, [case.positions // 2 + 1])
    res.single_position_read_seconds = time.perf_counter() - t2
    res.single_position_bytes_read = one.bytes_read
    t3 = time.perf_counter()
    reader.read_window(cap, case.positions // 4, case.positions // 4 + 32)
    res.window_read_seconds = time.perf_counter() - t3
    _patterns(case, store, cap_ids, res)
    res.encode_seconds = writer.stats["encode_seconds"]
    res.writer_peak_queue = writer.stats["peak_queue"]
    res.producer_waits = writer.stats["producer_waits"]
    res.pool_backpressure_waits = pool.stats()["backpressure_waits"]
    from .copying import verified_copy
    from .recovery import recover_store

    t4 = time.perf_counter()
    recover_store(store)                                    # scan of a clean store (journal + shard verification)
    res.recovery_scan_seconds = time.perf_counter() - t4
    dst = LocalActivationStore(root / "copy", create=True, role="backup")
    t5 = time.perf_counter()
    out = verified_copy(store, dst, cap_ids[0][1], provenance=_provenance())
    res.verified_copy_seconds = time.perf_counter() - t5
    res.verified_copy_bytes = int(out.details.get("copied_physical_bytes") or 0)
    res.peak_working_set_bytes = peak_working_set_bytes()
    return res


def _median(fn, reps: int = 3) -> tuple[float, object]:
    times, out = [], None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    times.sort()
    return times[len(times) // 2], out


def _patterns(case: BenchCase, store: LocalActivationStore, cap_ids: dict, res: BenchResult) -> None:
    """Access patterns of classifiers, temporal windows, layer comparisons and SAE-like training (median of three
    repetitions, warm cache). Every read is fully verified (block checksums)."""
    import random

    from .artifact import BlockLocator
    from .encoding import decode

    rng = random.Random(case.seed)
    reader = ActivationReader(store, strict=True)
    for _t, (_a, cap) in cap_ids.items():
        reader.metadata(cap)                                 # index resolution excluded from pattern timings
    caps = [c for _a, c in cap_ids.values()]
    P, Ls = case.positions, case.layers

    def one_layer():
        return reader.read(caps[0], Ls // 2, range(P))

    def random_trace_reads():
        n = 0
        for _ in range(16):
            r = reader.read(rng.choice(caps), rng.randrange(Ls), rng.sample(range(P), min(8, P)))
            n += r.bytes_read
        return n

    def sparse():
        return reader.read(caps[-1], 0, range(0, P, 7))

    def window():
        return reader.read_window(caps[0], P // 2, P // 2 + 32)

    def multi_layer():
        return reader.read_layers(caps[0], range(Ls), range(P // 3, P // 3 + 32))

    def sae_batches():
        n = 0
        for _ in range(16):
            r = reader.read(rng.choice(caps), rng.randrange(Ls), rng.sample(range(P), min(64, P)))
            n += r.bytes_read
        return n

    for name, fn, unit_rows in (("single_layer_sequential", one_layer, P), ("random_trace_reads_16x8", random_trace_reads,
                                                                             16 * min(8, P)),
                                ("sparse_every_7th", sparse, len(range(0, P, 7))), ("window_32_all_layers", window,
                                                                                     32 * Ls),
                                ("multi_layer_32_positions", multi_layer, 32 * Ls),
                                ("shuffled_layer_batches_16x64", sae_batches, 16 * min(64, P))):
        sec, out = _median(fn)
        read = out if isinstance(out, int) else (out.bytes_read if hasattr(out, "bytes_read") else
                                                 sum(r.bytes_read for r in out.values()))
        res.patterns[name] = {"median_seconds": sec, "rows": unit_rows, "physical_bytes_read": read,
                              "rows_per_second": unit_rows / sec if sec > 0 else None}
    idx = [reader._resolve(c)[1] for c in caps]

    def raw():
        n = 0
        for ix in idx:
            for b in ix.blocks:
                loc = BlockLocator.model_validate(b.locator)
                n += len(store.read_range(b.shard_id, loc.offset, loc.length))
        return n

    def decoded():
        for ix in idx:
            for b in ix.blocks:
                loc = BlockLocator.model_validate(b.locator)
                decode(store.read_range(b.shard_id, loc.offset, loc.length), ix.encoding, loc.logical_nbytes)

    res.raw_physical_read_seconds, _ = _median(raw)
    dec, _ = _median(decoded)
    res.patterns["decode_only_all_blocks"] = {"median_seconds": dec}
    if res.full_read_seconds is not None:
        res.verification_and_decode_overhead_seconds = max(0.0, res.full_read_seconds - res.raw_physical_read_seconds)


def run_reference_formats(case: BenchCase, root: Path) -> dict:
    """Write/read the same synthetic data with safetensors and a numpy memmap (one file per trace) for comparison.
    Zarr is reported unavailable when it is not installed (nothing is installed by this benchmark)."""
    import numpy as np
    import torch

    out: dict = {}
    try:
        from safetensors.torch import load_file, safe_open, save_file
    except ImportError:
        out["safetensors"] = {"status": "unavailable"}
    else:
        t0 = time.perf_counter()
        for t in range(case.traces):
            save_file({f"layer_{L}": _rows(case, t, L).contiguous() for L in range(case.layers)},
                      str(root / f"t{t}.safetensors"))
        w = time.perf_counter() - t0
        t1 = time.perf_counter()
        for t in range(case.traces):
            load_file(str(root / f"t{t}.safetensors"))
        r = time.perf_counter() - t1
        t2 = time.perf_counter()
        with safe_open(str(root / f"t{case.traces - 1}.safetensors"), framework="pt") as fh:
            fh.get_slice(f"layer_{case.layers // 2}")[case.positions // 2 + 1]
        one = time.perf_counter() - t2
        size = sum((root / f"t{t}.safetensors").stat().st_size for t in range(case.traces))
        out["safetensors"] = {"status": "measured", "write_seconds": w, "full_read_seconds": r,
                              "single_position_read_seconds": one, "bytes": size,
                              "note": "no per-block checksums or commit protocol (format comparison only)"}
    t0 = time.perf_counter()
    for t in range(case.traces):
        mm = np.lib.format.open_memmap(str(root / f"t{t}.npy"), mode="w+", dtype=np.uint16,
                                       shape=(case.layers, case.positions, case.hidden))
        for L in range(case.layers):
            mm[L] = _rows(case, t, L).view(torch.uint16).numpy()
        mm.flush()
        del mm
    w = time.perf_counter() - t0
    t1 = time.perf_counter()
    for t in range(case.traces):
        np.array(np.load(str(root / f"t{t}.npy"), mmap_mode="r"))
    r = time.perf_counter() - t1
    t2 = time.perf_counter()
    np.array(np.load(str(root / f"t{case.traces - 1}.npy"), mmap_mode="r")[case.layers // 2, case.positions // 2 + 1])
    one = time.perf_counter() - t2
    out["numpy_memmap"] = {"status": "measured", "write_seconds": w, "full_read_seconds": r,
                           "single_position_read_seconds": one,
                           "bytes": sum((root / f"t{t}.npy").stat().st_size for t in range(case.traces)),
                           "note": "bf16 bits stored as uint16; no checksums or commit protocol"}
    try:
        import zarr  # noqa: F401
    except ImportError:
        out["zarr"] = {"status": "unavailable", "note": "zarr is not installed; not installed by this benchmark"}
    else:  # pragma: no cover - depends on the environment
        out["zarr"] = {"status": "not_measured", "note": "zarr available but not benchmarked in M5"}
    out["peak_working_set_bytes"] = peak_working_set_bytes()
    return out


def derived_projection(*, layers: int, hidden: int, dtype: str = "bfloat16", positions_per_trace: int,
                       traces: int) -> dict:
    """Arithmetic only (``derived``): uncompressed logical bytes for declared dimensions. Compression of real
    activations, metadata overhead at scale and throughput on production storage are ``unknown``."""
    per_vector = hidden * ELEMENT_BYTES[dtype]
    per_trace = per_vector * layers * positions_per_trace
    return {"kind": "derived", "bytes_per_vector": per_vector, "logical_bytes_per_trace": per_trace,
            "logical_bytes_total": per_trace * traces, "compression_ratio": "unknown",
            "production_write_throughput": "unknown", "metadata_overhead_at_scale": "unknown",
            "inputs": {"layers": layers, "hidden": hidden, "dtype": dtype,
                       "positions_per_trace": positions_per_trace, "traces": traces}}


def available_backends() -> dict:
    out = {}
    for name in ("safetensors", "numpy", "zarr", "zstandard", "lz4", "numcodecs", "h5py", "blosc", "psutil"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "available")
        except ImportError:
            out[name] = None
    return out


def disk_free_bytes(path: Path) -> Optional[int]:
    try:
        import shutil

        return shutil.disk_usage(path).free
    except OSError:
        return None


def cpu_count() -> Optional[int]:
    return os.cpu_count()
