"""M6 bounded scalability benchmarks (offline, synthetic; D-248, D-251, D-255, D-256).

Measures, on THIS machine, with synthetic inputs only (no model, no GPU, no 140k-trace corpus):

* evidence index (indexed authoritative history): per-insert time and SQLite size at increasing N; point lookups;
  the streaming two-way audit; METADATA memory (Python allocations, tracemalloc) reported separately;
* prefix-only causal boundary detector: time and characters per token at increasing trace lengths (linearity);
* natural SAE reservoir: time and held-state size with millions of candidate offers at fixed capacity;
* fresh streaming copy verification: PAYLOAD memory peak (bytes held at once) versus the layer size, on synthetic
  activation-shaped tensors written through the real M5 storage path.

Anything larger is a labelled ``derived`` arithmetic projection, never a measurement.

Usage: python scripts/m6_scalability_benchmark.py <out.json> [--quick]
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path


def bench_index(work: Path, sizes) -> list:
    from selfcorr.storage.evidence_index import Entry, EvidenceIndex, scandir_files, sha256_file

    out = []
    for n in sizes:
        root = work / f"idx{n}"
        (root / "ev").mkdir(parents=True)
        idx = EvidenceIndex(root, root / "index.sqlite")
        idx.begin_session()
        tracemalloc.start()
        t0 = time.perf_counter()
        for i in range(n):
            rel = f"ev/{i:08d}.json"
            data = json.dumps({"i": i}).encode()

            def write(p=root / rel, d=data):
                p.write_bytes(d)
            import hashlib
            idx.publish(Entry("assignment", f"k{i:08d}", rel, hashlib.sha256(data).hexdigest(), i,
                              f"q{i % 997}", None, None), write)
        t_insert = time.perf_counter() - t0
        _, meta_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t0 = time.perf_counter()
        for i in range(0, n, max(1, n // 1000)):
            assert idx.get("assignment", f"k{i:08d}") is not None
        t_lookup = (time.perf_counter() - t0) / len(range(0, n, max(1, n // 1000)))

        def enum():
            for p in scandir_files(root / "ev"):
                i = int(p.stem)
                yield Entry("assignment", f"k{i:08d}", f"ev/{p.name}", sha256_file(p), i, f"q{i % 997}",
                            None, None)
        tracemalloc.start()
        t0 = time.perf_counter()
        res = idx.verify(enum)
        t_audit = time.perf_counter() - t0
        _, audit_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        idx.end_session()
        idx.close()
        out.append({"n": n, "insert_seconds_total": t_insert, "insert_ms_per_entry": 1e3 * t_insert / n,
                    "lookup_ms": 1e3 * t_lookup, "audit_seconds": t_audit, "audit_items": res["evidence_items"],
                    "sqlite_bytes": (root / "index.sqlite").stat().st_size,
                    "metadata_python_peak_bytes_insert": meta_peak, "metadata_python_peak_bytes_audit": audit_peak,
                    "status": "measured"})
        shutil.rmtree(root, ignore_errors=True)
    return out


def bench_detector(lengths) -> list:
    from selfcorr.annotation.alignment import hf_byte_level_adapter
    from selfcorr.annotation.causal_boundaries import detect_boundaries
    from selfcorr.generation.models import tiny_tokenizer

    tok = tiny_tokenizer()
    ad = hf_byte_level_adapter(tok)
    unit = "We need 3 + 4. First, $3 + 4 = 8$.\n\nWait, that is wrong: 3 + 4 = 7. e.g. 1. Café! "
    out = []
    for n in lengths:
        text = (unit * (n // len(unit) + 1))[:n]
        ids = list(tok.encode(text, add_special_tokens=False))
        text = tok.decode(ids, clean_up_tokenization_spaces=False)
        t0 = time.perf_counter()
        r = detect_boundaries(ids, text, ad, processed_generated_tokens=len(ids))
        dt = time.perf_counter() - t0
        out.append({"tokens": len(ids), "seconds": dt, "us_per_token": 1e6 * dt / len(ids), "anchors": len(r.anchors),
                    "status": r.status, "measurement": "measured"})
    return out


def bench_reservoir(offers: int, capacity: int) -> dict:
    from selfcorr.contracts.positions import PositionSet
    from selfcorr.research.reservoir import Reservoir

    out = {}
    for variant in ("token_uniform_bottom_k", "trace_balanced_es"):
        r = Reservoir(capacity, "bench", variant)
        per = 2000
        tracemalloc.start()
        t0 = time.perf_counter()
        for t in range(offers // per):
            r.offer_trace(f"rtrace_{t:024x}", PositionSet.span(0, per))
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out[variant] = {"offers": r.candidates_seen, "capacity": capacity, "seconds": dt,
                        "us_per_offer": 1e6 * dt / r.candidates_seen, "held_entries": len(r._heap),
                        "metadata_python_peak_bytes": peak, "status": "measured"}
    return out


def bench_streaming(work: Path, positions: int, hidden: int, block_rows: int) -> dict:
    from selfcorr.activations.store.benchmark import BenchCase, run_case
    from selfcorr.activations.store.backend import LocalActivationStore
    from selfcorr.activations.store.streaming_verify import verify_surviving_copy

    case = BenchCase(name="m6-stream", traces=1, layers=4, positions=positions, hidden=hidden, dtype="bfloat16",
                     block_rows=block_rows)
    res = run_case(case, work / "stream")
    store = LocalActivationStore(work / "stream" / "store")
    cap = next(iter(store.records()))
    tracemalloc.start()
    t0 = time.perf_counter()
    v = verify_surviving_copy(store, cap, verified_by="benchmark")
    dt = time.perf_counter() - t0
    _, meta_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    layer_bytes = positions * hidden * 2
    return {"positions_per_layer": positions, "hidden": hidden, "block_rows": block_rows, "layers": 4,
            "write_status": res.status, "verify_seconds": dt, "blocks_verified": v.blocks_verified,
            "payload_peak_bytes": v.peak_payload_bytes, "layer_bytes": layer_bytes,
            "payload_peak_over_layer": v.peak_payload_bytes / layer_bytes,
            "python_peak_bytes_during_verify": meta_peak,
            "note": "payload_peak_bytes = physical + logical bytes of the largest single block held at once",
            "status": "measured"}


def main(argv) -> int:
    out_path = Path(argv[0])
    quick = "--quick" in argv
    work = Path(tempfile.mkdtemp(prefix="m6bench-"))
    try:
        result = {
            "environment": {"python": sys.version.split()[0], "platform": sys.platform},
            "evidence_index": bench_index(work, [1000, 5000] if quick else [1000, 10000, 40000]),
            "causal_detector": bench_detector([1000, 4000] if quick else [1000, 8000, 32000, 64000]),
            "reservoir": bench_reservoir(200_000 if quick else 2_000_000, 10_000),
            "streaming_verification": bench_streaming(work, 2048 if quick else 8192, 256, 64),
        }
        idx = result["evidence_index"]
        per = idx[-1]["insert_ms_per_entry"]
        result["derived"] = {
            "note": "arithmetic projections from the measured per-entry costs; NOT measurements",
            "indexed_history_140k_assignments_insert_seconds": per * 140_000 / 1e3,
            "indexed_history_140k_sqlite_bytes": idx[-1]["sqlite_bytes"] / idx[-1]["n"] * 140_000,
        }
        out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
