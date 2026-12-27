"""M5 bounded storage benchmark driver (synthetic tensors only; CPU; local filesystem).

Each case runs in its own child process (so its peak working set is its own), writes under a fresh temporary
directory inside ``--out``, and that directory is removed afterwards. Before anything runs, the plan's maximum
temporary disk and memory are computed and printed; the run refuses to start if they exceed ``--max-disk-mib`` /
``--max-ram-mib`` or the free disk space. Results (JSON and a Markdown table) are written to ``--out``.

Usage:
    python scripts/m5_storage_benchmark.py --out <directory outside the repository> [--quick]
    python scripts/m5_storage_benchmark.py --case '<json BenchCase>' --workdir <dir>     (child mode)
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from selfcorr.activations.store.benchmark import (BenchCase, available_backends, cpu_count, derived_projection,  # noqa: E402
                                                  disk_free_bytes, run_case, run_reference_formats)

MIB = 1 << 20
PROCESS_BASELINE_MIB = 600         # conservative allowance for the interpreter + torch in each child


def plan(quick: bool) -> list[BenchCase]:
    cases = []
    base = dict(traces=2, layers=4, positions=256, hidden=256) if quick else {}
    for rows in (16, 64, 256):
        for shard in (1 << 20, 8 << 20):
            cases.append(BenchCase(name=f"layout-r{rows}-s{shard // MIB}M", block_rows=rows, shard_max_bytes=shard,
                                   **base))
    for codec in (None, "zlib:1", "zlib:6", "shuffle-zlib:1"):
        for dist in ("random_bits", "normal", "repeated", "correlated"):
            cases.append(BenchCase(name=f"codec-{codec or 'none'}-{dist}", codec=codec, distribution=dist, **base))
    cases.append(BenchCase(name="writer-async", writer="async", **base))
    cases.append(BenchCase(name="container-bits", container="bits", **base))
    return cases


def resource_plan(cases: list[BenchCase]) -> dict:
    biggest = max(c.logical_bytes for c in cases)
    # per case: the store (<= logical bytes when uncompressed, + metadata) and the two reference formats
    disk = 3 * biggest + 16 * MIB
    # per child: interpreter/torch baseline + one trace-layer of rows + bounded pool + reference-format reads of all
    # traces (safetensors load_file / memmap copies hold one trace at a time; bounded by the total logical size)
    ram = PROCESS_BASELINE_MIB * MIB + 2 * biggest + 64 * MIB
    return {"cases": len(cases), "max_case_logical_bytes": biggest, "planned_max_temp_disk_bytes": disk,
            "planned_max_ram_bytes_per_child": ram, "concurrency": 1}


def tiny_child(workdir: str) -> int:
    """Capture overhead on the random-weight tiny CPU model: in-memory reference sink vs storage-backed sink (sync and
    async writer). Median of three runs; tiny-model timings say nothing about pretrained-model or GPU execution."""
    from selfcorr.activations.store.benchmark import peak_working_set_bytes
    from selfcorr.testing.capture_fixtures import requests, run_capture, tiny
    from selfcorr.testing.storage_fixtures import capture_config, new_store, storage_config, storage_sink

    model, tok = tiny("tiny_llama_32l")
    prompts = [[5 + i, 6 + i, 7 + i, 8 + i] for i in range(4)]
    out = {}
    for label in ("in_memory_reference", "storage_sync", "storage_async"):
        times = []
        for rep in range(3):
            cfg = capture_config()
            sink = None
            if label != "in_memory_reference":
                store = new_store(Path(workdir) / f"{label}-{rep}")
                sink = storage_sink(store, cfg, storage_config(block_rows=16, shard_max_bytes=1 << 20,
                                                               writer="sync" if label == "storage_sync" else "async"))
            t = time.perf_counter()
            run = run_capture(model, tok, requests(prompts, cap=48), config=cfg, sink=sink, eos=[10 ** 6])
            times.append(time.perf_counter() - t)
        times.sort()
        stats = run.observer.sink.stats()
        out[label] = {"median_session_seconds": times[1], "vectors_captured": stats.get("finalized"),
                      "peak_resident_vectors": stats.get("peak_vectors"),
                      "storage_physical_bytes": stats.get("storage_physical_bytes_written"),
                      "storage_wait_seconds": stats.get("storage_wait_seconds")}
    out["model"] = "tiny_llama_32l (random weights, CPU)"
    out["peak_working_set_bytes"] = peak_working_set_bytes()
    print(json.dumps({"tiny_model": out}))
    return 0


def child(case_json: str, workdir: str) -> int:
    case = BenchCase(**json.loads(case_json))
    root = Path(workdir)
    (root / "a").mkdir()
    (root / "b").mkdir()
    res = run_case(case, root / "a")
    ref = run_reference_formats(case, root / "b") if case.name.startswith("codec-none-normal") else None
    print(json.dumps({"result": asdict(res), "reference_formats": ref}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-disk-mib", type=int, default=200)
    ap.add_argument("--max-ram-mib", type=int, default=1024)
    ap.add_argument("--case")
    ap.add_argument("--workdir")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    if a.tiny:
        return tiny_child(a.workdir)
    if a.case:
        return child(a.case, a.workdir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = plan(a.quick)
    rp = resource_plan(cases)
    free = disk_free_bytes(out)
    print(json.dumps({"resource_plan": rp, "disk_free_bytes": free}, indent=1))
    if rp["planned_max_temp_disk_bytes"] > a.max_disk_mib * MIB or rp["planned_max_ram_bytes_per_child"] > \
            a.max_ram_mib * MIB or (free is not None and free < 4 * rp["planned_max_temp_disk_bytes"]):
        print("refused: planned resources exceed the limits", file=sys.stderr)
        return 2
    results, refs, observed_disk = [], None, 0
    for c in cases:
        work = Path(tempfile.mkdtemp(prefix="m5bench-", dir=out))
        t0 = time.perf_counter()
        try:
            proc = subprocess.run([sys.executable, __file__, "--case", json.dumps(asdict(c)), "--workdir", str(work)],
                                  capture_output=True, text=True, timeout=1800)
            observed_disk = max(observed_disk, sum(p.stat().st_size for p in work.rglob("*") if p.is_file()))
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if proc.returncode != 0:
            results.append({"case": asdict(c), "status": "failed", "stderr": proc.stderr[-2000:]})
            continue
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        payload["result"]["child_wall_seconds"] = time.perf_counter() - t0
        results.append(payload["result"])
        refs = refs or payload["reference_formats"]
        print(f"{c.name}: {payload['result']['status']}", flush=True)
    work = Path(tempfile.mkdtemp(prefix="m5bench-tiny-", dir=out))
    try:
        proc = subprocess.run([sys.executable, __file__, "--tiny", "--workdir", str(work)], capture_output=True,
                              text=True, timeout=1800)
        observed_disk = max(observed_disk, sum(p.stat().st_size for p in work.rglob("*") if p.is_file()))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    tiny = json.loads(proc.stdout.strip().splitlines()[-1])["tiny_model"] if proc.returncode == 0 else         {"status": "failed", "stderr": proc.stderr[-2000:]}
    derived = {name: derived_projection(layers=L, hidden=H, positions_per_trace=4096, traces=1000)
               for name, L, H in (("deepseek_r1_distill_llama_8b (declared config)", 32, 4096),
                                  ("qwen3_32b (declared config)", 64, 5120))}
    report = {"environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "cpu_count": cpu_count(), "backends": available_backends()},
              "resource_plan": rp, "observed_max_temp_disk_bytes": observed_disk,
              "measured": results, "reference_formats": refs, "tiny_model_capture": tiny,
              "derived_not_measured": derived,
              "unknown": ["GPU device-to-host transfer and overlap", "production storage throughput",
                          "compressibility of real activations", "multi-host or object storage behaviour",
                          "durability after OS failure or power loss"]}
    (out / "m5_benchmark_results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "m5_benchmark_results.md").write_text(markdown(report), encoding="utf-8")
    return 0


PATTERNS = ["single_layer_sequential", "random_trace_reads_16x8", "sparse_every_7th", "window_32_all_layers",
            "multi_layer_32_positions", "shuffled_layer_batches_16x64", "decode_only_all_blocks"]


def _f(x, scale=1.0, digits=2):
    return "unknown" if x is None else f"{x / scale:.{digits}f}"


def markdown(r: dict) -> str:
    lines = ["# M5 storage benchmark (synthetic tensors, measured on this machine)", "",
             f"Environment: Python {r['environment']['python']}, {r['environment']['platform']}, "
             f"{r['environment']['cpu_count']} logical CPUs.", "",
             "| case | logical MiB | physical MiB | ratio | write MiB/s | full read MiB/s | 1-position read ms "
             "(bytes) | 32-position window ms | blocks | shards | peak WS MiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["measured"]:
        if x.get("status") != "measured":
            lines.append(f"| {x['case']['name']} | failed | | | | | | | | | |")
            continue
        lines.append(f"| {x['case']['name']} | {_f(x['logical_bytes'], MIB)} | {_f(x['physical_bytes'], MIB)} | "
                     f"{_f(x['compression_ratio'])} | {_f(x['write_throughput_bps'], MIB, 1)} | "
                     f"{_f(x['full_read_throughput_bps'], MIB, 1)} | {_f(x['single_position_read_seconds'], 1e-3)} "
                     f"({x['single_position_bytes_read']}) | {_f(x['window_read_seconds'], 1e-3)} | {x['blocks']} | "
                     f"{x['shards']} | {_f(x['peak_working_set_bytes'], MIB, 0)} |")
    lines += ["", "Access patterns (median of 3, warm cache, fully verified reads; ms):", "",
              "| case | " + " | ".join(PATTERNS) + " | encode s | raw read s | verify+decode overhead s | recovery scan "
              "s | verified copy s | peak queue | producer waits |",
              "|---|" + "---|" * (len(PATTERNS) + 7)]
    for x in r["measured"]:
        if x.get("status") != "measured":
            continue
        pats = [_f(x["patterns"].get(k, {}).get("median_seconds"), 1e-3) for k in PATTERNS]
        lines.append(f"| {x['case']['name']} | " + " | ".join(pats) + f" | {_f(x['encode_seconds'], 1, 3)} | "
                     f"{_f(x['raw_physical_read_seconds'], 1, 3)} | "
                     f"{_f(x['verification_and_decode_overhead_seconds'], 1, 3)} | "
                     f"{_f(x['recovery_scan_seconds'], 1, 3)} | {_f(x['verified_copy_seconds'], 1, 3)} | "
                     f"{x['writer_peak_queue']} | {x['producer_waits']} |")
    lines += ["", "Tiny-model capture overhead (random weights, CPU):", "", "```",
              json.dumps(r["tiny_model_capture"], indent=1), "```"]
    lines += ["", "Reference formats (same data as `codec-none-normal`):", "", "```",
              json.dumps(r["reference_formats"], indent=1), "```", "",
              "Derived (arithmetic on declared dimensions, NOT measured):", "", "```",
              json.dumps(r["derived_not_measured"], indent=1), "```", "", "Unknown: " + "; ".join(r["unknown"]), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
