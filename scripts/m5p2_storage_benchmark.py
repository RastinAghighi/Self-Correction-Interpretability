"""M5-P2 storage optimization benchmarks (synthetic tensors only; offline; bounded; sequential).

Groups (``--only`` takes a comma-separated subset):

``ablation``  configurations A-G of the M5-P2 specification on the original 512-wide workload and a 4096-wide BF16
              workload (16 MiB each), five ROTATED rounds, one fresh child process per measurement, a discarded
              warm-up run inside every child. A runs the ORIGINAL M5-P1 implementation from an isolated source
              snapshot (``--snapshot``; no Git operation); B-E toggle the four optimizations inside the current tree
              (B = C1/C2 corrections only); F/G are the supported grouped commitment with the provisional offline
              bounds at 64 KiB and 256 KiB blocks. Equivalent modes are compared: sync A vs sync C and async A vs
              async C.
``width``     hidden 4096 x {BF16, FP16, FP32} x blocks {64 KiB, 256 KiB, 1 MiB} x modes {A, C}; then BF16 256 KiB x
              distributions {random_bits, normal, correlated} x codecs {none, zlib:1, shuffle-zlib:1}.
``read``      read latency/throughput and read amplification of single vectors, sparse positions, temporal windows,
              whole layers, shuffled batches and multi-layer windows, per block size.
``micro``     O1 (preparation vs SHA time, calls, bytes, temporary memory), O2 (64..4096 inventory entries), O3 (job
              counts), O4 (serializations per publication).
``recovery``  recovery time after a real process termination in modes A and C.
``profile``   runtime attribution of modes A and C (instrumented) and the instrumentation overhead.

Every child records its peak working set and the parent samples the child's temporary directory size. Each case is
bounded to 16 MiB of logical data (< 64 MiB temporary disk, < 696 MiB process memory planned).

Usage:  python scripts/m5p2_storage_benchmark.py --out <dir> --snapshot <M5-P1 src dir> [--only ...] [--rounds 5]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20
KIB = 1 << 10
PLANNED_DISK = 64 * MIB
PLANNED_RAM = 696 * MIB

# 16 MiB logical workloads: (traces, layers, positions, hidden) per dtype width
W512 = dict(traces=4, layers=8, positions=512, hidden=512)
W4096 = {2: dict(traces=2, layers=8, positions=128, hidden=4096), 4: dict(traces=2, layers=8, positions=64,
                                                                           hidden=4096)}
PROVISIONAL = dict(sync_mode="group_commit", group_blocks=16, group_logical_bytes=4 * MIB,
                   group_physical_bytes=4 * MIB * 17 // 16, max_age_s=0.1)
EBYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


def rows_for(target: int, hidden: int, dtype: str) -> int:
    return max(1, target // (hidden * EBYTES[dtype]))


# -- plan ---------------------------------------------------------------------------------------------------------------

def ablation_specs() -> list[dict]:
    out = []
    for wname, w, dtype in (("w512", W512, "bfloat16"), ("w4096", W4096[2], "bfloat16")):
        r64, r256 = rows_for(64 * KIB, w["hidden"], dtype), rows_for(256 * KIB, w["hidden"], dtype)
        base = dict(w, dtype=dtype, block_rows=r64, shard_max_bytes=8 * MIB, distribution="normal")
        none = dict(o1=False, o2=False, o3=False, o4=False)
        cfgs = {
            "A": dict(src="snapshot", case=base, toggles={}),
            "B": dict(src="repo", case=base, toggles=none),
            "C": dict(src="repo", case=base, toggles={**none, "o1": True}),
            "D": dict(src="repo", case=base, toggles={**none, "o2": True, "o3": True}),
            "E": dict(src="repo", case=base, toggles={}),
            "E256": dict(src="repo", case={**base, "block_rows": r256}, toggles={}),
            "F": dict(src="repo", case={**base, **PROVISIONAL}, toggles={}),
            "G": dict(src="repo", case={**base, **PROVISIONAL, "block_rows": r256}, toggles={}),
        }
        for name, c in cfgs.items():
            out.append(dict(kind="write", group="ablation", workload=wname, config=name, writer="sync", **c))
        for name in ("E", "E256", "F", "G"):
            c = cfgs[name]
            out.append(dict(kind="write", group="ablation", workload=wname, config=name, writer="async",
                            **{**c, "case": {**c["case"], "writer": "async"}}))
    return out


def width_specs() -> list[dict]:
    out = []
    for dtype in ("bfloat16", "float16", "float32"):
        w = W4096[EBYTES[dtype]]
        for target in (64 * KIB, 256 * KIB, MIB):
            for mode in ("A", "C"):
                case = dict(w, dtype=dtype, block_rows=rows_for(target, w["hidden"], dtype), shard_max_bytes=8 * MIB,
                            distribution="normal", **(PROVISIONAL if mode == "C" else {}))
                out.append(dict(kind="write", group="width", workload=f"{dtype}-{target // KIB}K", config=mode,
                                writer="sync", src="repo", case=case, toggles={}))
    w = W4096[2]
    for dist in ("random_bits", "normal", "correlated"):
        for codec in (None, "zlib:1", "shuffle-zlib:1"):
            for mode in ("A", "C"):
                case = dict(w, dtype="bfloat16", block_rows=rows_for(256 * KIB, 4096, "bfloat16"),
                            shard_max_bytes=8 * MIB, distribution=dist, codec=codec,
                            **(PROVISIONAL if mode == "C" else {}))
                out.append(dict(kind="write", group="codec", workload=f"{dist}-{codec or 'none'}", config=mode,
                                writer="sync", src="repo", case=case, toggles={}))
    return out


def read_specs() -> list[dict]:
    w = W4096[2]
    out = []
    for target in (64 * KIB, 256 * KIB, MIB):
        for mode in (("A", "C") if target == 64 * KIB else ("C",)):
            case = dict(w, dtype="bfloat16", block_rows=rows_for(target, 4096, "bfloat16"), shard_max_bytes=8 * MIB,
                        distribution="normal", **(PROVISIONAL if mode == "C" else {}))
            out.append(dict(kind="read", group="read", workload=f"bf16-{target // KIB}K", config=mode, src="repo",
                            case=case, toggles={}))
    return out


# -- child side ---------------------------------------------------------------------------------------------------------

def apply_toggles(t: dict) -> None:
    """Switch optimizations OFF inside the current tree (pre-M5-P2 implementations, identical results)."""
    import torch

    from selfcorr.activations import capture as cap
    from selfcorr.activations.store import artifact, backend
    from selfcorr.activations.store.sink import StorageBackedCaptureSink

    if t.get("o1") is False:
        def old_sha(x):
            return hashlib.sha256(x.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        cap.tensor_sha256 = old_sha
        cap.rows_sha256 = lambda rows: [old_sha(r) for r in rows]
    if t.get("o2") is False:
        artifact.check_blocks_published = old_check_blocks_published
    if t.get("o3") is False:
        StorageBackedCaptureSink._reap = old_reap
    if t.get("o4") is False:
        def publish_index(self, index):
            backend.create_exclusive(self.index_path(index.index_id), index.to_dict())
            return hashlib.sha256(backend._json_bytes(index.to_dict())).hexdigest()

        def publish_record(self, record):
            backend.create_exclusive(self.record_path(record.capture_manifest_id), record.to_dict())
            return hashlib.sha256(backend._json_bytes(record.to_dict())).hexdigest()
        backend.LocalActivationStore.publish_index = publish_index
        backend.LocalActivationStore.publish_record = publish_record


def old_check_blocks_published(store, blocks):
    """The M5 implementation (linear search per block), kept for O2 comparisons."""
    from selfcorr.activations.store.backend import ActivationStoreError
    from selfcorr.contracts.activation_storage import BlockLocator

    manifests = {}
    for b in blocks:
        m = manifests.get(b.shard_id)
        if m is None:
            m = manifests[b.shard_id] = store.shard_manifest(b.shard_id)
        loc = BlockLocator.model_validate(b.locator)
        entry = next((e for e in m.blocks if e.block_id == b.block_id), None)
        if entry is None or (entry.offset, entry.length, entry.physical_sha256) != (loc.offset, loc.length,
                                                                                   loc.physical_sha256):
            raise ActivationStoreError(f"block {b.block_id} is not listed by shard {b.shard_id} at its byte range")
    return manifests


def old_reap(self, session, forward, _scans=None):
    """The M5 implementation (full scan of every attempt's jobs on every call), kept for O3 comparisons."""
    from selfcorr.activations.store.artifact import LayerDigest

    for attempt, jobs in self._jobs.items():
        for job in jobs:
            if _scans is not None:
                _scans[0] += 1
            if job.transferred and job.status in ("queued", "durable"):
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


def _case_obj(sx, case: dict):
    fields = set(sx.SyncCase.__dataclass_fields__)
    return sx.SyncCase(name="b", **{k: v for k, v in case.items() if k in fields})


def child_write(spec: dict, work: Path) -> dict:
    from selfcorr.activations.store import sync_experiments as sx
    from selfcorr.activations.store.benchmark import peak_working_set_bytes

    case = _case_obj(sx, spec["case"])
    warm = work / "warm"
    sx.write_case(case, warm)["_store"]                       # discarded warm-up (imports, page cache, JIT paths)
    shutil.rmtree(warm, ignore_errors=True)
    run = work / "run"
    r = sx.write_case(case, run, profile=bool(spec.get("profile")))
    store = r.pop("_store")
    corpus = sx.verify_corpus(store, case)
    sig = hashlib.sha256(json.dumps(sx.logical_signature(corpus), sort_keys=True).encode()).hexdigest()
    r["verify"] = {"bitwise_equal": corpus["bitwise_equal"], "logical_signature_sha256": sig}
    r["peak_working_set_bytes"] = peak_working_set_bytes()
    r["journal_files"] = sum(1 for _ in (run / "store" / "journal").rglob("*.json"))
    r.pop("case", None)
    return r


def child_read(spec: dict, work: Path) -> dict:
    from selfcorr.activations.store import benchmark as bm
    from selfcorr.activations.store import sync_experiments as sx
    from selfcorr.activations.store.benchmark import peak_working_set_bytes
    from selfcorr.activations.store.encoding import bits_equal
    from selfcorr.activations.store.reader import ActivationReader

    case = _case_obj(sx, spec["case"])
    r = sx.write_case(case, work / "run")
    store = r.pop("_store")
    caps = [f"cap_{t + 1:024x}" for t in range(case.traces)]
    rng = random.Random(7)
    P, L, row = case.positions, case.layers, case.hidden * EBYTES[case.dtype]
    reader = ActivationReader(store, strict=True)
    for c in caps:
        reader.record(c)                                       # resolve records/indexes once (cached metadata)
    src = {(t, l): bm._rows(case.bench_case(), t, l) for t in range(case.traces) for l in range(case.layers)}

    def op_single():
        t, l, p = rng.randrange(case.traces), rng.randrange(L), rng.randrange(P)
        return [(t, l, [p])]

    def op_sparse():
        t, l = rng.randrange(case.traces), rng.randrange(L)
        return [(t, l, sorted(rng.sample(range(P), 16)))]

    def op_window():
        t, l, s = rng.randrange(case.traces), rng.randrange(L), rng.randrange(P - 32)
        return [(t, l, list(range(s, s + 32)))]

    def op_layer():
        return [(rng.randrange(case.traces), rng.randrange(L), list(range(P)))]

    def op_shuffled():
        t = rng.randrange(case.traces)
        return [(t, l, sorted(rng.sample(range(P), 32))) for l in rng.sample(range(L), 4)]

    def op_multilayer():
        t, s = rng.randrange(case.traces), rng.randrange(P - 16)
        return [(t, l, list(range(s, s + 16))) for l in range(L)]

    patterns = {"single_vector": (op_single, 64), "sparse_16": (op_sparse, 24), "window_32": (op_window, 24),
                "layer_sequential": (op_layer, 8), "shuffled_batches_4x32": (op_shuffled, 12),
                "multi_layer_window_16x8": (op_multilayer, 12)}
    out = {}
    for name, (fn, reps) in patterns.items():
        lat, requested, read_bytes, blocks, ok = [], 0, 0, 0, True
        for _ in range(reps):
            ops = fn()
            t0 = time.perf_counter()
            results = [(t, l, reader.read(caps[t], l, pos)) for t, l, pos in ops]
            lat.append(time.perf_counter() - t0)
            for t, l, res in results:
                requested += len(res.positions) * row
                read_bytes += res.bytes_read
                blocks += res.blocks_read
                ok = ok and all(bits_equal(res.rows[p], src[(t, l)][p]) for p in res.positions)
        lat.sort()
        out[name] = {"ops": reps, "latency_median_ms": 1e3 * lat[len(lat) // 2], "latency_min_ms": 1e3 * lat[0],
                     "latency_max_ms": 1e3 * lat[-1], "requested_bytes": requested, "physical_bytes_read": read_bytes,
                     "read_amplification": read_bytes / requested, "blocks_read": blocks,
                     "requested_mib_per_s": requested / sum(lat) / MIB, "bitwise_equal": ok}
    return {"patterns": out, "blocks": r["blocks"], "block_bytes": case.block_rows * row,
            "peak_working_set_bytes": peak_working_set_bytes()}


def child_recovery(spec: dict, work: Path) -> dict:
    from selfcorr.activations.store import sync_experiments as sx
    from selfcorr.activations.store.backend import LocalActivationStore
    from selfcorr.activations.store.recovery import check_recovery_clean, recover_store

    case = _case_obj(sx, spec["case"])
    from dataclasses import asdict
    root = work / "run"
    proc = subprocess.run([sys.executable, "-m", "selfcorr.activations.store.sync_experiments", str(root),
                           json.dumps(asdict(case)), spec["point"], str(spec["hit"])], capture_output=True,
                          text=True, timeout=600)
    if proc.returncode != sx.CRASH_EXIT:
        return {"status": "failed", "stderr": proc.stderr[-2000:]}
    store = LocalActivationStore(root / "store")
    committed = sum(len(store.journal(s)) for s in set(store.published_shards()) | set(store.staging_shards()))
    t0 = time.perf_counter()
    rep = recover_store(store)
    dt = time.perf_counter() - t0
    t1 = time.perf_counter()
    again = recover_store(store)
    return {"recovery_seconds": dt, "second_pass_seconds": time.perf_counter() - t1,
            "committed_blocks_before": committed, "blocks_recovered": rep.blocks_recovered,
            "shards_published": len(rep.shards_published), "repacked": len(rep.shards_repacked),
            "quarantined": len(rep.quarantined), "conflicts": rep.conflicts, "clean": check_recovery_clean(store) == [],
            "idempotent": not again.changed()}


def child_micro(spec: dict, work: Path) -> dict:
    return {"o1": micro_o1(), "o2": micro_o2(), "o3": micro_o3(work), "o4": micro_o4(work)}


def _median_time(fn, reps=7) -> float:
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def micro_o1() -> list[dict]:
    import tracemalloc

    import torch

    from selfcorr.activations.capture import rows_sha256, tensor_sha256
    from selfcorr.testing.storage_fixtures import reference_tensor_sha256, synthetic_rows

    out = []
    for hidden, dtype, n in ((512, "bfloat16", 2048), (4096, "bfloat16", 256), (4096, "float32", 128)):
        rows = synthetic_rows(n, hidden, dtype, seed=1)
        nbytes = rows.numel() * rows.element_size()
        assert rows_sha256(rows) == [reference_tensor_sha256(r) for r in rows]
        ref = _median_time(lambda: [reference_tensor_sha256(r) for r in rows])
        per_row = _median_time(lambda: [tensor_sha256(r) for r in rows])
        batched = _median_time(lambda: rows_sha256(rows))
        prep_old = _median_time(lambda: [r.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                                         for r in rows])
        blobs = [r.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() for r in rows]
        sha_only = _median_time(lambda: [hashlib.sha256(b).hexdigest() for b in blobs])
        u8 = rows.contiguous().reshape(n, -1).view(torch.uint8).numpy()
        prep_new = _median_time(lambda: rows.detach().contiguous().reshape(n, -1).view(torch.uint8).numpy())
        sha_view = _median_time(lambda: [hashlib.sha256(memoryview(u8[i])).hexdigest() for i in range(n)])
        mem = {}
        for name, fn in (("reference", lambda: [reference_tensor_sha256(r) for r in rows]),
                         ("batched", lambda: rows_sha256(rows))):
            tracemalloc.start()
            fn()
            mem[name] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        out.append({"hidden": hidden, "dtype": dtype, "rows": n, "bytes_hashed": nbytes, "hash_calls": n,
                    "reference_s": ref, "per_row_memoryview_s": per_row, "batched_s": batched,
                    "prep_reference_s": prep_old, "prep_batched_s": prep_new, "sha_over_bytes_s": sha_only,
                    "sha_over_view_s": sha_view, "sha_mib_per_s": nbytes / sha_only / MIB,
                    "speedup_batched": ref / batched, "peak_temp_bytes": mem})
    return out


def micro_o2() -> list[dict]:
    import tracemalloc

    from selfcorr.activations.store.artifact import check_blocks_published
    from selfcorr.contracts.activation_storage import BlockLocator, ShardBlockEntry, ShardManifest
    from selfcorr.contracts.capture import ActivationBlock
    from selfcorr.contracts.positions import PositionSet

    out = []
    for n in (64, 256, 1024, 4096):
        sid = "shard_" + "a" * 32
        entries, blocks = [], []
        for i in range(n):
            sha = hashlib.sha256(str(i).encode()).hexdigest()
            loc = BlockLocator(offset=i * 64, length=64, logical_nbytes=64, physical_sha256=sha)
            bid = f"ablk_{i:024x}"
            entries.append(ShardBlockEntry(block_id=bid, commit_id=f"abcmt_{i:024x}", offset=i * 64, length=64,
                                           physical_sha256=sha))
            blocks.append(ActivationBlock(block_id=bid, layer=0, positions=PositionSet.span(i, i + 1), shape=[1, 16],
                                          shard_id=sid, locator=loc.model_dump(mode="json"), sha256=sha,
                                          integrity="verified"))
        m = ShardManifest(store_id="astore_" + "b" * 32, shard_id=sid, size_bytes=n * 64, sha256="0" * 64,
                          blocks=entries)

        class Stub:
            def shard_manifest(self, _sid):
                return m
        res = {}
        for name, fn in (("linear", old_check_blocks_published), ("lookup_map", check_blocks_published)):
            res[name + "_s"] = _median_time(lambda: fn(Stub(), blocks), reps=5)
            tracemalloc.start()
            fn(Stub(), blocks)
            res[name + "_peak_bytes"] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        out.append({"entries": n, **res, "speedup": res["linear_s"] / res["lookup_map_s"]})
    return out


def micro_o3(work: Path) -> list[dict]:
    from selfcorr.activations.store.writer import BlockJob
    from selfcorr.contracts.positions import PositionSet
    from selfcorr.testing.storage_fixtures import capture_config, new_store, storage_sink

    out = []
    for n in (256, 1024, 4096):
        res = {}
        for impl in ("full_scan", "cursor"):
            store = new_store(work / f"o3-{n}-{impl}")
            sink = storage_sink(store, capture_config())
            att = "att_" + "1" * 24
            sink._jobs[att] = []
            scans = [0]
            t0 = time.perf_counter()
            for i in range(n):                                     # the synchronous pattern: one job, then a reap
                j = BlockJob(job_id=f"j{i}", session_id="s", attempt_id=att, capture_manifest_id="cap_" + "1" * 24,
                             trace_id="rtrace_" + "1" * 24, layer=0, positions=PositionSet.span(i, i + 1),
                             source_forwards=[0], buffer=None, logical_dtype="bfloat16", hidden_size=4,
                             logical_sha256="", status="durable", row_sha256=["ab" * 32])
                sink._jobs[att].append(j)
                sink._job_index[j.job_id] = j
                sink._active[att] = None
                if impl == "full_scan":
                    old_reap(sink, None, None, _scans=scans)
                else:
                    sink._reap(None, None)
            res[impl + "_s"] = time.perf_counter() - t0
            res[impl + "_job_visits"] = scans[0] if impl == "full_scan" else n
            res[impl + "_active_attempts"] = len(sink._active)
            res["historical_jobs_retained"] = sum(len(v) for v in sink._jobs.values())
            sink.release()
        out.append({"jobs": n, **res, "speedup": res["full_scan_s"] / res["cursor_s"]})
    return out


def micro_o4(work: Path) -> dict:
    from selfcorr.activations.store import backend
    from selfcorr.activations.store import sync_experiments as sx

    case = sx.SyncCase(name="o4", traces=1, layers=8, positions=512, hidden=512, block_rows=8)
    r = sx.write_case(case, work / "o4src")
    store = r.pop("_store")
    rec = store.read_record("cap_" + f"{1:024x}")[0]
    calls = {"n": 0}
    orig = backend._json_bytes

    def counted(d):
        calls["n"] += 1
        return orig(d)
    backend._json_bytes = counted
    res = {}
    try:
        for impl in ("double", "single"):
            ts, ser = [], 0
            for i in range(10):
                s2 = backend.LocalActivationStore(work / f"o4-{impl}-{i}", create=True)
                calls["n"] = 0
                t0 = time.perf_counter()
                if impl == "double":
                    backend.create_exclusive(s2.record_path(rec.capture_manifest_id), rec.to_dict())
                    digest = hashlib.sha256(backend._json_bytes(rec.to_dict())).hexdigest()
                else:
                    digest = s2.publish_record(rec)
                ts.append(time.perf_counter() - t0)
                ser += calls["n"]
                assert digest == hashlib.sha256(s2.record_path(rec.capture_manifest_id).read_bytes()).hexdigest()
            res[impl] = {"median_s": statistics.median(ts), "serializations_per_publication": ser / 10}
    finally:
        backend._json_bytes = orig
    res["record_bytes"] = len(orig(rec.to_dict()))
    res["blocks_in_record_index"] = r["blocks"]
    return res


def child_main(spec_json: str, workdir: str) -> int:
    spec = json.loads(spec_json)
    src = spec.get("src_path")
    sys.path.insert(0, src)
    import selfcorr  # noqa: F401
    assert Path(selfcorr.__file__).resolve().is_relative_to(Path(src).resolve()), selfcorr.__file__
    if spec.get("src") == "repo":
        apply_toggles(spec.get("toggles") or {})
    work = Path(workdir)
    fn = {"write": child_write, "read": child_read, "micro": child_micro, "recovery": child_recovery}[spec["kind"]]
    t0 = time.perf_counter()
    res = fn(spec, work)
    res["child_seconds"] = time.perf_counter() - t0
    from selfcorr.activations.store.benchmark import peak_working_set_bytes
    res.setdefault("peak_working_set_bytes", peak_working_set_bytes())
    print(json.dumps({"result": res}, default=str))
    return 0


# -- parent side --------------------------------------------------------------------------------------------------------

def run_child(spec: dict, out: Path) -> dict:
    work = Path(tempfile.mkdtemp(prefix="m5p2-", dir=out))
    peak_disk = 0
    fo_path, fe_path = out / f"{work.name}.stdout", out / f"{work.name}.stderr"   # files, never undrained pipes
    t0 = time.perf_counter()
    try:
        with open(fo_path, "w", encoding="utf-8") as fo, open(fe_path, "w", encoding="utf-8") as fe:
            proc = subprocess.Popen([sys.executable, __file__, "--child", json.dumps(spec), "--workdir", str(work)],
                                    stdout=fo, stderr=fe, text=True, cwd=str(ROOT))
            while proc.poll() is None:
                try:
                    peak_disk = max(peak_disk, sum(p.stat().st_size for p in work.rglob("*") if p.is_file()))
                except OSError:
                    pass
                time.sleep(0.25)
        stdout, stderr = fo_path.read_text(encoding="utf-8"), fe_path.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        fo_path.unlink(missing_ok=True)
        fe_path.unlink(missing_ok=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"status": "failed", "stderr": stderr[-3000:], "peak_temp_disk_bytes": peak_disk, "wall_s": wall}
    res = json.loads(stdout.strip().splitlines()[-1])["result"]
    res.update(peak_temp_disk_bytes=peak_disk, child_wall_s=wall)
    return res


def rotated(specs: list[dict], rounds: int) -> list[tuple[int, dict]]:
    """Round r runs the configurations in an order rotated by r (interleaved; no configuration always first)."""
    out = []
    for r in range(rounds):
        k = (r * max(1, len(specs) // rounds)) % len(specs)
        out += [(r, s) for s in specs[k:] + specs[:k]]
    return out


def environment() -> dict:
    import os

    import torch

    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "torch": torch.__version__,
            "storage_location": "temporary directory on the system volume (NTFS, local NVMe)",
            "cache": "warm OS page cache; not controlled", "antivirus": "Windows Defender real-time scanning on",
            "planned_limits": {"temp_disk_bytes_per_case": PLANNED_DISK, "process_bytes_per_case": PLANNED_RAM}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--snapshot", help="src directory of the original M5-P1 implementation (ablation A)")
    ap.add_argument("--only", default="ablation,width,read,micro,recovery,profile")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--width-rounds", type=int, default=3)
    ap.add_argument("--child")
    ap.add_argument("--workdir")
    a = ap.parse_args()
    if a.child:
        return child_main(a.child, a.workdir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    repo_src = str(ROOT / "src")
    path = out / "m5p2_benchmark_results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results["environment"] = environment()
    groups = a.only.split(",")
    todo: list[tuple[str, int, dict]] = []
    if "ablation" in groups:
        todo += [("ablation", r, s) for r, s in rotated(ablation_specs(), a.rounds)]
    if "width" in groups:
        todo += [("width", r, s) for r, s in rotated(width_specs(), a.width_rounds)]
    if "read" in groups:
        todo += [("read", 0, s) for s in read_specs()]
    if "micro" in groups:
        todo += [("micro", 0, {"kind": "micro", "group": "micro", "src": "repo", "toggles": {}})]
    if "recovery" in groups:
        w = W4096[2]
        for mode, point, hit in (("A", "mid_block_write", 40), ("C", "after_block_append", 40),
                                 ("C", "after_group_commit", 3)):
            case = dict(w, dtype="bfloat16", block_rows=32, shard_max_bytes=8 * MIB,
                        **(PROVISIONAL if mode == "C" else {}))
            todo.append(("recovery", 0, {"kind": "recovery", "group": "recovery", "config": mode, "point": point,
                                         "hit": hit, "src": "repo", "toggles": {}, "case": case,
                                         "workload": f"{point}#{hit}"}))
    if "profile" in groups:
        w = W4096[2]
        for r in range(2):
            for mode in ("A", "C"):
                for prof in (False, True):
                    case = dict(w, dtype="bfloat16", block_rows=32, shard_max_bytes=8 * MIB,
                                **(PROVISIONAL if mode == "C" else {}))
                    todo.append(("profile", r, {"kind": "write", "group": "profile", "config": mode,
                                                "workload": "bf16-256K", "profile": prof, "src": "repo",
                                                "toggles": {}, "case": case}))
    for g in {g for g, _r, _s in todo}:
        results[g] = []
    print(f"{len(todo)} children", flush=True)
    for i, (g, rnd, spec) in enumerate(todo):
        spec = {**spec, "src_path": a.snapshot if spec.get("src") == "snapshot" else repo_src}
        if spec.get("src") == "snapshot" and not a.snapshot:
            continue
        res = run_child(spec, out)
        entry = {k: v for k, v in spec.items() if k not in ("src_path",)}
        entry.update(round=rnd, result=res)
        results[g].append(entry)
        st = res.get("status", "ok")
        mibs = res.get("logical_mib_per_s")
        print(f"[{i + 1}/{len(todo)}] {g} r{rnd} {spec.get('workload')} {spec.get('config')} "
              f"{spec.get('writer', '')} {st} {mibs and round(mibs, 2)} disk={res.get('peak_temp_disk_bytes', 0) // MIB}"
              f"MiB ws={(res.get('peak_working_set_bytes') or 0) // MIB}MiB", flush=True)
        path.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
