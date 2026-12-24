"""M5-P1 storage write-path diagnosis and EXPERIMENTAL synchronization benchmarks (synthetic tensors; CPU; local disk).

Every experiment runs in its own child process under a fresh temporary directory inside ``--out``; the directory is
removed afterwards. The resource plan (maximum temporary disk and RAM per child) is printed and checked before
anything runs. Results: ``m5p1_diagnosis_results.json`` (raw, machine-readable) and ``m5p1_diagnosis_summary.md``.

Experiments
  reproduction   the ORIGINAL M5 benchmark child (``scripts/m5_storage_benchmark.py --case``), unchanged, 3 repetitions
                 of the six layout cases and ``codec-none-normal`` (fresh process per run, as in M5)
  warmup         first versus later runs of the same case in one process (one-time initialization)
  overhead       uninstrumented versus instrumented runs, alternating, after a warm-up
  attribution    instrumented runs (median of 3, after a warm-up) of the default case, sync and async writer
  scaling        block sizes 16/64/256/1024 rows (16 KiB..1 MiB) at constant logical volume; modes A, B16, C16
  sync           modes A, B and C with groups of 1/4/16/64 blocks (sync writer), plus async and byte-limited cases
  age            bounded elapsed-time flushing in a low-volume run (sync and async writer)
  crash          real process termination in the middle of a run, then timed recovery and bitwise verification
  micro          fsync / exclusive-publication latency, shard-inventory lookup growth, sink job-scan growth

Usage:
    python scripts/m5p1_storage_diagnosis.py --out <directory outside the repository> [--only name,name] [--reps 3]
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MIB = 1 << 20
PROCESS_BASELINE_MIB = 600
LOGICAL_MAX = 16 * MIB


# == child side ==========================================================================================================


def _clean(r: dict) -> dict:
    r = dict(r)
    r.pop("_store", None)
    return r


def _self_totals(profile: list[dict], thread: str | None = None) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in profile:
        if thread is not None and row["thread"] != thread:
            continue
        name = row["path"].rsplit("/", 1)[-1]
        out[name] = out.get(name, 0.0) + row["self_s"]
    return out


def _calls(profile: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in profile:
        name = row["path"].rsplit("/", 1)[-1]
        d = out.setdefault(name, {"calls": 0, "bytes": 0, "cpu_inclusive_s": 0.0})
        d["calls"] += row["calls"]
        d["bytes"] += row["bytes"]
        d["cpu_inclusive_s"] += row["cpu_inclusive_s"]
    return out


def child_series(spec: dict, work: Path) -> dict:
    """``reps`` measured runs after ``warmups`` warm-up runs in one process; corpus verified on the last run."""
    from selfcorr.activations.store.benchmark import peak_working_set_bytes
    from selfcorr.activations.store.recovery import recover_store
    from selfcorr.activations.store.sync_experiments import SyncCase, logical_signature, verify_corpus, write_case

    case = SyncCase(**spec["case"])
    runs, warm, profiles = [], [], []
    disk = 0
    pattern = spec.get("pattern") or (["U"] * spec.get("reps", 3))
    total = spec.get("warmups", 1) + len(pattern)
    for i in range(total):
        is_warm = i < spec.get("warmups", 1)
        prof = (not is_warm) and pattern[i - spec.get("warmups", 1)] == "P"
        root = work / f"run{i}"
        r = write_case(case, root, profile=prof)
        disk = max(disk, sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
        last = i == total - 1
        if last and spec.get("verify", True) and r["status"] == "measured":
            corpus = verify_corpus(r["_store"], case)
            t = time.perf_counter()
            rep = recover_store(r["_store"])
            recovery = {"seconds_clean_store": time.perf_counter() - t, "changed": rep.changed()}
            r["corpus_bitwise_equal"] = corpus["bitwise_equal"]
            r["logical_signature"] = logical_signature(corpus)
            r["recovery_scan"] = recovery
        r = _clean(r)
        if "profile" in r:
            profiles.append({"write_seconds": r["write_seconds"], "self_totals": _self_totals(r["profile"]),
                             "self_by_thread": {th: _self_totals(r["profile"], th)
                                                for th in sorted({x["thread"] for x in r["profile"]})},
                             "calls": _calls(r["profile"]), "rows": r.pop("profile")})
        (warm if is_warm else runs).append(r)
        shutil.rmtree(root, ignore_errors=True)
    return {"case": asdict(case), "warmup_runs": warm, "runs": runs, "pattern": pattern, "profiles": profiles,
            "peak_working_set_bytes": peak_working_set_bytes(), "max_case_disk_bytes": disk}


def child_original(spec: dict, work: Path) -> dict:
    """The unchanged M5 benchmark child for one case (fresh process, cold), as in the published M5 results."""
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "m5_storage_benchmark.py"), "--case",
                           json.dumps(spec["case"]), "--workdir", str(work)], capture_output=True, text=True,
                          timeout=1800)
    if proc.returncode != 0:
        return {"status": "failed", "stderr": proc.stderr[-2000:]}
    res = json.loads(proc.stdout.strip().splitlines()[-1])["result"]
    keep = ("write_seconds", "write_throughput_bps", "physical_bytes", "logical_bytes", "blocks", "shards",
            "peak_working_set_bytes", "metadata_bytes")
    return {k: res.get(k) for k in keep}


def child_recover(spec: dict, work: Path) -> dict:
    """Terminate a writing child at ``point``/``hit``, then recover (timed) and verify every recovered row."""
    import torch  # noqa: F401 - imported before timing

    from selfcorr.activations.store import benchmark as bm
    from selfcorr.activations.store.artifact import load_block
    from selfcorr.activations.store.encoding import bits_equal
    from selfcorr.activations.store.recovery import check_recovery_clean, recover_store
    from selfcorr.activations.store.sync_experiments import CRASH_EXIT, SyncCase, store_class

    case = SyncCase(**spec["case"])
    root = work / "crash"
    proc = subprocess.run([sys.executable, "-m", "selfcorr.activations.store.sync_experiments", str(root),
                           json.dumps(asdict(case)), spec["point"], str(spec["hit"])], capture_output=True,
                          text=True, timeout=1800, cwd=str(ROOT))
    if proc.returncode != CRASH_EXIT:
        return {"status": "child_did_not_crash", "returncode": proc.returncode, "stderr": proc.stderr[-2000:]}
    store = store_class(case.sync_mode)(root / "store")
    staged = sum(p.stat().st_size for p in (root / "store" / "staging").glob("*.shard"))
    t0 = time.perf_counter()
    rep = recover_store(store)
    seconds = time.perf_counter() - t0
    clean = check_recovery_clean(store)
    idempotent = not recover_store(store).changed()
    bcase = case.bench_case()
    rows_ok, blocks, coords = True, 0, set()
    dup = False
    for sid in store.published_shards():
        size = store.shard_manifest(sid).size_bytes
        for rec in store.journal(sid):
            rows = load_block(store, rec.block, rec.encoding, rec.hidden_size, shard_size=size)
            t = int(rec.attempt_id[4:], 16)
            src = bm._rows(bcase, t, rec.block.layer)
            for p, row in zip(rec.block.positions.iter_positions(), rows):
                rows_ok = rows_ok and bits_equal(row, src[p])
                key = (rec.attempt_id, rec.block.layer, p)
                dup = dup or key in coords
                coords.add(key)
            blocks += 1
    total_blocks = case.traces * case.layers * (case.positions // case.block_rows)
    return {"case": asdict(case), "point": spec["point"], "hit": spec["hit"], "recovery_seconds": seconds,
            "staged_bytes_before_recovery": staged, "blocks_recovered": blocks, "blocks_total": total_blocks,
            "rows_recovered": len(coords), "bitwise_equal": rows_ok, "duplicate_coordinates": dup,
            "unverifiable_blocks": len(rep.unverifiable_blocks), "quarantined": len(rep.quarantined),
            "conflicts": rep.conflicts, "recovery_clean": clean == [], "idempotent": idempotent,
            "records_visible_after_crash": len(list(store.records()))}


def child_micro(spec: dict, work: Path) -> dict:
    import os

    from selfcorr.activations.store.backend import create_exclusive
    from selfcorr.contracts.activation_storage import ShardBlockEntry, ShardManifest
    from selfcorr.contracts.capture import ActivationBlock
    from selfcorr.contracts.positions import PositionSet

    out: dict = {}
    # 1. payload fsync latency by append size, and exclusive journal publication latency
    fs = {}
    for size in (1 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20):
        p = work / f"fsync-{size}.bin"
        data = os.urandom(size)
        times_w, times_s = [], []
        with open(p, "wb") as fh:
            for _ in range(48):
                t = time.perf_counter()
                fh.write(data)
                fh.flush()
                t1 = time.perf_counter()
                os.fsync(fh.fileno())
                times_s.append(time.perf_counter() - t1)
                times_w.append(t1 - t)
        p.unlink()
        fs[size] = {"append_flush_median_s": statistics.median(times_w), "fsync_median_s": statistics.median(times_s),
                    "fsync_p90_s": sorted(times_s)[int(0.9 * len(times_s))]}
    out["payload_fsync_by_size"] = fs
    rec = {"kind": "x", "payload": "y" * 1500}                # about the size of one block commit record
    d = work / "journal"
    times = []
    for i in range(128):
        t = time.perf_counter()
        create_exclusive(d / f"{i:08d}.json", {**rec, "i": i})
        times.append(time.perf_counter() - t)
    out["exclusive_publication_1500B"] = {"median_s": statistics.median(times),
                                         "p90_s": sorted(times)[int(0.9 * len(times))], "n": len(times)}
    shutil.rmtree(d, ignore_errors=True)
    # 2. shard inventory lookup: check_blocks_published on one shard with N blocks (linear search per block)
    from selfcorr.activations.store.artifact import check_blocks_published

    sid = "shard_" + "a" * 32
    growth = {}
    for n in (64, 256, 1024, 4096):
        entries, blocks = [], []
        for i in range(n):
            bid = f"ablk_{i:024x}"
            loc = {"offset": i * 100, "length": 100, "logical_nbytes": 100, "physical_sha256": "0" * 64}
            entries.append(ShardBlockEntry(block_id=bid, commit_id=f"abcmt_{i:024x}", offset=i * 100, length=100,
                                           physical_sha256="0" * 64))
            blocks.append(ActivationBlock(block_id=bid, layer=0, positions=PositionSet.span(i, i + 1), shape=[1, 50],
                                          shard_id=sid, locator=loc, sha256="1" * 64, integrity="verified"))
        manifest = ShardManifest(store_id="astore_" + "b" * 32, shard_id=sid, size_bytes=n * 100, sha256="2" * 64,
                                 blocks=entries)

        class _Store:
            def shard_manifest(self, _sid):
                return manifest

        t = time.perf_counter()
        check_blocks_published(_Store(), blocks)
        dt = time.perf_counter() - t
        growth[n] = {"seconds": dt, "per_block_us": dt / n * 1e6, "entry_comparisons": n * (n + 1) // 2}
    out["shard_inventory_lookup"] = growth
    # 3. sink job scans: storage-backed tiny-model capture with one-row blocks, growing trace length
    from selfcorr.activations.store.profiling import Profiler, instrument
    from selfcorr.testing.capture_fixtures import requests, run_capture, tiny
    from selfcorr.testing.storage_fixtures import capture_config, new_store, storage_config, storage_sink

    model, tok = tiny()
    reap = {}
    for cap in (16, 32, 64, 128):
        cfg = capture_config()
        store = new_store(work / f"reap{cap}")
        sink = storage_sink(store, cfg, storage_config(block_rows=1, shard_max_bytes=1 << 20, max_buffers=4))
        prof = Profiler()
        with instrument(prof, include_os=False):
            run_capture(model, tok, requests([[5, 6, 7]], cap=cap), config=cfg, sink=sink, eos=[10 ** 6])
        c = _calls(prof.report())
        s = _self_totals(prof.report())
        jobs = sum(len(v) for v in sink._jobs.values())
        reap[cap] = {"jobs": jobs, "reap_calls": c.get("sink_reap", {}).get("calls"),
                     "reap_self_s": s.get("sink_reap"), "inflight_scan_calls": c.get("sink_inflight_scan", {}).get(
                         "calls"), "inflight_scan_self_s": s.get("sink_inflight_scan"),
                     "job_visits_upper_bound": (c.get("sink_reap", {}).get("calls") or 0) * jobs}
        shutil.rmtree(work / f"reap{cap}", ignore_errors=True)
    out["sink_job_scans"] = reap
    # 4. double serialization of index/record digests
    from selfcorr.generation.natural import _bytes

    big = {"blocks": [{"block_id": f"ablk_{i:024x}", "locator": {"offset": i, "length": 65536}} for i in range(256)]}
    t = time.perf_counter()
    for _ in range(20):
        _bytes(big)
    out["canonical_serialization_256_block_index_s"] = (time.perf_counter() - t) / 20
    return out


def child_interleaved(spec: dict, work: Path) -> dict:
    """All configurations in ONE process, one warm-up each, then ``rounds`` rounds in a rotated order, so that slow
    drift of the machine (page cache, antivirus, thermal state) affects every configuration alike."""
    from selfcorr.activations.store.sync_experiments import SyncCase, logical_signature, verify_corpus, write_case

    configs = {k: SyncCase(**v) for k, v in spec["configs"].items()}
    names = list(configs)
    for i, n in enumerate(names):                                     # warm-up (not reported)
        write_case(configs[n], work / f"w{i}")
        shutil.rmtree(work / f"w{i}", ignore_errors=True)
    out = {n: [] for n in names}
    sigs = {}
    for rnd in range(spec["rounds"]):
        k = rnd % len(names)
        order = names[k:] + names[:k]
        if rnd % 2:
            order = order[::-1]
        for n in order:
            root = work / f"r{rnd}-{n}"
            r = write_case(configs[n], root)
            if rnd == spec["rounds"] - 1:
                c = verify_corpus(r["_store"], configs[n])
                sigs[n] = {"bitwise_equal": c["bitwise_equal"], "signature": logical_signature(c)}
            out[n].append({"round": rnd, "write_seconds": r["write_seconds"], "status": r["status"],
                           "logical_mib_per_s": r["logical_mib_per_s"], "payload_syncs": r["sync"]["payload_syncs"],
                           "journal_publications": r["sync"]["journal_publications"],
                           "max_uncommitted_blocks": r["sync"]["max_uncommitted_blocks"],
                           "counts": r["counts"]})
            shutil.rmtree(root, ignore_errors=True)
    ref = sigs[names[0]]["signature"]
    return {"configs": {n: asdict(c) for n, c in configs.items()}, "runs": out,
            "verification": {n: {"bitwise_equal": v["bitwise_equal"], "logical_equal_to_first": v["signature"] == ref}
                             for n, v in sigs.items()}}


CHILDREN = {"series": child_series, "original": child_original, "recover": child_recover, "micro": child_micro,
            "interleaved": child_interleaved}


def child_main(spec_json: str, workdir: str) -> int:
    spec = json.loads(spec_json)
    res = CHILDREN[spec["kind"]](spec, Path(workdir))
    try:
        from selfcorr.activations.store.benchmark import peak_working_set_bytes

        res.setdefault("peak_working_set_bytes", peak_working_set_bytes())
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps({"result": res}, default=str))
    return 0


# == parent side =========================================================================================================

DEFAULT = dict(traces=4, layers=8, positions=512, hidden=512)            # the original 16 MiB benchmark shape
SCALING = dict(traces=2, layers=8, positions=1024, hidden=512)          # 16 MiB; allows 1024-row (1 MiB) blocks
B = "group_payload"                  # M5-P2 names (M5-P1: experimental_group_payload)
C = "group_commit"                   # M5-P2 names (M5-P1: experimental_group_commit)


def plan(reps: int) -> dict[str, list[dict]]:
    p: dict[str, list[dict]] = {}
    p["reproduction"] = []
    for rows in (16, 64, 256):
        for shard in (1 << 20, 8 << 20):
            for r in range(reps):
                p["reproduction"].append({"kind": "original", "label": f"layout-r{rows}-s{shard // MIB}M#{r}",
                                          "case": {"name": f"layout-r{rows}-s{shard // MIB}M", "block_rows": rows,
                                                   "shard_max_bytes": shard}})
    for r in range(reps):
        p["reproduction"].append({"kind": "original", "label": f"codec-none-normal#{r}",
                                  "case": {"name": "codec-none-normal", "distribution": "normal"}})
    p["warmup"] = [{"kind": "series", "label": "A-default-warmup", "warmups": 0, "reps": 4,
                    "case": {"name": "A", **DEFAULT}}]
    p["overhead"] = [{"kind": "series", "label": f"overhead-{w}", "warmups": 1, "pattern": ["U", "P"] * reps,
                      "verify": False, "case": {"name": f"A-{w}", **DEFAULT, "writer": w}} for w in ("sync", "async")]
    p["attribution"] = [{"kind": "series", "label": f"attr-{m}-{w}", "warmups": 1, "pattern": ["P"] * reps,
                         "verify": False, "case": {"name": f"{m}-{w}", **DEFAULT, "writer": w, **kw}}
                        for m, kw in (("A", {}), ("C16", {"sync_mode": C, "group_blocks": 16}))
                        for w in ("sync", "async")]
    p["scaling"] = []
    for rows in (16, 64, 256, 1024):
        for m, kw in (("A", {}), ("B16", {"sync_mode": B, "group_blocks": 16}),
                      ("C16", {"sync_mode": C, "group_blocks": 16})):
            p["scaling"].append({"kind": "series", "label": f"scale-{m}-r{rows}", "warmups": 1,
                                 "pattern": ["U"] * reps + (["P"] if m in ("A", "C16") else []),
                                 "case": {"name": f"{m}-r{rows}", **SCALING, "block_rows": rows,
                                          "group_logical_bytes": 16 << 20, **kw}})
    p["sync"] = [{"kind": "series", "label": "sync-A", "warmups": 1, "reps": reps, "case": {"name": "A", **DEFAULT}}]
    for m, mode in (("B", B), ("C", C)):
        for g in (1, 4, 16, 64):
            p["sync"].append({"kind": "series", "label": f"sync-{m}{g}", "warmups": 1, "reps": reps,
                              "case": {"name": f"{m}{g}", **DEFAULT, "sync_mode": mode, "group_blocks": g,
                                       "group_logical_bytes": 4 << 20}})
    for m, kw in (("A", {}), ("B16", {"sync_mode": B, "group_blocks": 16}), ("C16", {"sync_mode": C, "group_blocks": 16}),
                  ("C64", {"sync_mode": C, "group_blocks": 64})):
        p["sync"].append({"kind": "series", "label": f"async-{m}", "warmups": 1, "reps": reps,
                          "case": {"name": f"async-{m}", **DEFAULT, "writer": "async", **kw}})
    p["sync"].append({"kind": "series", "label": "sync-C64-1MiB", "warmups": 1, "reps": reps,
                      "case": {"name": "C64-bytes1MiB", **DEFAULT, "sync_mode": C, "group_blocks": 64,
                               "group_logical_bytes": 1 << 20}})
    p["sync"].append({"kind": "series", "label": "sync-C64-pool8", "warmups": 1, "reps": reps,
                      "case": {"name": "C64-originalpool", **DEFAULT, "sync_mode": C, "group_blocks": 64,
                               "pool_buffers": 8}})
    low = dict(traces=1, layers=2, positions=256, hidden=256, block_rows=16, submit_gap_s=0.02)
    p["age"] = [{"kind": "series", "label": f"age-{w}-{a}", "warmups": 0, "reps": 1,
                 "case": {"name": f"age-{w}-{a}", **low, "writer": w, "sync_mode": C, "group_blocks": 64,
                          "max_age_s": None if a == "none" else 0.1}}
                for w in ("sync", "async") for a in ("none", "0.1s")]
    p["crash"] = [{"kind": "recover", "label": f"crash-{m}", "point": "mid_block_write", "hit": 137,
                   "case": {"name": f"crash-{m}", **DEFAULT, **kw}}
                  for m, kw in (("A", {}), ("B16", {"sync_mode": B, "group_blocks": 16}),
                                ("C16", {"sync_mode": C, "group_blocks": 16}))]
    p["micro"] = [{"kind": "micro", "label": "micro"}]
    inter = {"A": {}, "B1": {"sync_mode": B, "group_blocks": 1}, "B4": {"sync_mode": B, "group_blocks": 4},
             "B16": {"sync_mode": B, "group_blocks": 16}, "B64": {"sync_mode": B, "group_blocks": 64},
             "C1": {"sync_mode": C, "group_blocks": 1}, "C4": {"sync_mode": C, "group_blocks": 4},
             "C16": {"sync_mode": C, "group_blocks": 16}, "C64": {"sync_mode": C, "group_blocks": 64},
             "async-A": {"writer": "async"}, "async-C16": {"writer": "async", "sync_mode": C, "group_blocks": 16}}
    p["interleaved"] = [{"kind": "interleaved", "label": "interleaved", "rounds": max(5, reps),
                         "configs": {n: {"name": n, **DEFAULT, "group_logical_bytes": 4 << 20, **kw} for n, kw in inter.items()}}]
    return p


def resource_plan(p: dict) -> dict:
    disk = 4 * LOGICAL_MAX                        # one run's store + staging + metadata + a crash child's store
    ram = PROCESS_BASELINE_MIB * MIB + 3 * LOGICAL_MAX + 64 * MIB
    return {"children": sum(len(v) for v in p.values()), "max_logical_bytes_per_run": LOGICAL_MAX,
            "planned_max_temp_disk_bytes": disk, "planned_max_ram_bytes_per_child": ram, "concurrency": 1}


def run_child(spec: dict, out: Path) -> tuple[dict, int]:
    work = Path(tempfile.mkdtemp(prefix="m5p1-", dir=out))
    peak_disk = 0
    out_path, err_path = out / f"{work.name}.stdout", out / f"{work.name}.stderr"   # files, never undrained pipes
    try:
        with open(out_path, "w", encoding="utf-8") as fo, open(err_path, "w", encoding="utf-8") as fe:
            proc = subprocess.Popen([sys.executable, __file__, "--child", json.dumps(spec), "--workdir", str(work)],
                                    stdout=fo, stderr=fe, text=True, cwd=str(ROOT))
            while proc.poll() is None:                # sample the work directory size while the child runs
                try:
                    peak_disk = max(peak_disk, sum(p.stat().st_size for p in work.rglob("*") if p.is_file()))
                except OSError:
                    pass
                time.sleep(0.5)
        stdout = out_path.read_text(encoding="utf-8")
        stderr = err_path.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        out_path.unlink(missing_ok=True)
        err_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        return {"status": "failed", "stderr": stderr[-3000:]}, peak_disk
    return json.loads(stdout.strip().splitlines()[-1])["result"], peak_disk


def environment() -> dict:
    import os

    import torch

    from selfcorr.activations.store.benchmark import available_backends

    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "torch": torch.__version__,
            "backends": available_backends(), "storage_location": "temporary directory on the system volume",
            "cache": "warm OS page cache; not controlled (cold-cache I/O not distinguishable)"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--only")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-disk-mib", type=int, default=200)
    ap.add_argument("--max-ram-mib", type=int, default=1024)
    ap.add_argument("--child")
    ap.add_argument("--workdir")
    a = ap.parse_args()
    if a.child:
        return child_main(a.child, a.workdir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = plan(a.reps)
    if a.only:
        p = {k: v for k, v in p.items() if k in a.only.split(",")}
    rp = resource_plan(p)
    free = shutil.disk_usage(out).free
    print(json.dumps({"resource_plan": rp, "disk_free_bytes": free}, indent=1), flush=True)
    if rp["planned_max_temp_disk_bytes"] > a.max_disk_mib * MIB or rp["planned_max_ram_bytes_per_child"] > \
            a.max_ram_mib * MIB or free < 4 * rp["planned_max_temp_disk_bytes"]:
        print("refused: planned resources exceed the limits", file=sys.stderr)
        return 2
    results: dict = {"environment": environment(), "resource_plan": rp, "experiments": {}, "observed": {}}
    path = out / "m5p1_diagnosis_results.json"
    if path.exists() and a.only:
        prev = json.loads(path.read_text(encoding="utf-8"))
        results["experiments"] = prev.get("experiments", {})
        results["observed"] = prev.get("observed", {})
    max_disk = results["observed"].get("max_temp_disk_bytes", 0)
    max_ws = results["observed"].get("max_child_peak_working_set_bytes", 0)
    for group, specs in p.items():
        res = []
        for spec in specs:
            t0 = time.perf_counter()
            r, disk = run_child(spec, out)
            r["label"], r["child_wall_seconds"] = spec["label"], time.perf_counter() - t0
            r["observed_temp_disk_bytes"] = disk
            max_disk = max(max_disk, disk)
            max_ws = max(max_ws, r.get("peak_working_set_bytes") or 0)
            res.append(r)
            print(f"{group}/{spec['label']}: {r.get('status', 'ok')} ({r['child_wall_seconds']:.1f} s)", flush=True)
        results["experiments"][group] = res
        results["observed"] = {"max_temp_disk_bytes": max_disk, "max_child_peak_working_set_bytes": max_ws}
        path.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    leftovers = [x.name for x in out.glob("m5p1-*")]
    results["observed"]["leftover_work_directories"] = leftovers
    path.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
