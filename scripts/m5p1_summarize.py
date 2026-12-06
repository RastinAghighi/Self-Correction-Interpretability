"""Summarize ``m5p1_diagnosis_results.json`` into Markdown tables (no measurement happens here).

Usage:
    python scripts/m5p1_summarize.py <m5p1_diagnosis_results.json> [--m5 <m5_benchmark_results.json>] > summary.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict

MIB = 1 << 20

HASH = {"row_sha256": "source row SHA-256", "transfer_verify_row_sha256": "transfer-verify row SHA-256",
        "sha256_logical": "logical block SHA-256", "sha256_physical": "physical block SHA-256",
        "sha256_readback": "read-back SHA-256", "sha256_other": "other SHA-256", "layer_digest_add": "layer digest"}
PREP = {"synthetic_rows", "row_copy", "buffer_reserve", "ownership_setup", "transfer_copy",
        "transfer_complete_verify", "source_release"}
BUCKETS = ["tensor preparation and transfer", "hashing", "serialization and encoding", "payload I/O",
           "journal publication", "metadata construction and validation", "shard finalization",
           "trace-level publication", "writer bookkeeping"]


def categorize(path: str) -> tuple[str, str]:
    """(bucket, detail) of one profile path; buckets do not overlap (self times)."""
    parts = path.split("/")
    leaf, inside = parts[-1], set(parts[:-1])
    if "trace_publish" in inside or leaf == "trace_publish":
        return "trace-level publication", leaf
    if inside & {"shard_finalize"} or leaf == "shard_finalize":
        return "shard finalization", "os.fsync (shard close)" if leaf == "os.fsync" else leaf
    if inside & {"journal_commit", "group_journal_commit"} or leaf in ("journal_commit", "group_journal_commit"):
        return "journal publication", "metadata fsync" if leaf == "os.fsync" else leaf
    if leaf == "os.fsync":
        return "payload I/O", "payload fsync"
    if leaf == "payload_sync":
        return "payload I/O", "payload flush"
    if leaf in ("payload_append", "readback_io", "staging_open", "shard_close"):
        return "payload I/O", leaf
    if leaf in HASH:
        return "hashing", HASH[leaf]
    if leaf in ("serialize", "encode"):
        return "serialization and encoding", leaf
    if leaf in ("block_id_hash", "commit_id_hash", "group_id_hash"):
        return "metadata construction and validation", "content-derived ids"
    if leaf.startswith("pydantic_"):
        return "metadata construction and validation", "pydantic construction/validation"
    if leaf == "block_write":
        return "metadata construction and validation", "block_write self (record dicts, model_dump, bookkeeping)"
    if leaf in PREP:
        return "tensor preparation and transfer", leaf
    if leaf in ("writer_submit", "group_flush"):
        return "writer bookkeeping", leaf
    return "other", leaf


def attribution(profile_rows: list[dict], thread: str | None = None) -> tuple[dict, dict]:
    buckets, details = defaultdict(float), defaultdict(float)
    for r in profile_rows:
        if thread is not None and r["thread"] != thread:
            continue
        b, d = categorize(r["path"])
        buckets[b] += r["self_s"]
        details[(b, d)] += r["self_s"]
    return dict(buckets), dict(details)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def rng(xs):
    xs = [x for x in xs if x is not None]
    return (min(xs), max(xs)) if xs else (None, None)


def f(x, d=2):
    return "unknown" if x is None else f"{x:.{d}f}"


def series_stats(s: dict) -> dict:
    runs = [r for r in s["runs"] if r.get("status") == "measured"]
    mib = [r["logical_mib_per_s"] for r in runs]
    ws = [r["write_seconds"] for r in runs]
    return {"n": len(runs), "mib_med": med(mib), "mib_min": rng(mib)[0], "mib_max": rng(mib)[1], "s_med": med(ws),
            "last": runs[-1] if runs else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--m5")
    a = ap.parse_args()
    d = json.load(open(a.results, encoding="utf-8"))
    ex = d["experiments"]
    L: list[str] = []
    env = d["environment"]
    L += ["# M5-P1 diagnosis summary (generated from raw measurements)", "",
          f"Environment: Python {env['python']}, torch {env['torch']}, {env['platform']}, {env['cpu_count']} logical "
          f"CPUs. Cache: {env['cache']}.", "",
          f"Resource plan: {json.dumps(d['resource_plan'])}. Observed: {json.dumps(d['observed'])}.", ""]

    # 1. reproduction
    if "reproduction" in ex:
        m5 = {}
        if a.m5:
            for x in json.load(open(a.m5, encoding="utf-8"))["measured"]:
                if x.get("status") == "measured":
                    m5[x["case"]["name"]] = x["write_throughput_bps"] / MIB
        by = defaultdict(list)
        for r in ex["reproduction"]:
            if r.get("write_throughput_bps"):
                by[r["label"].split("#")[0]].append(r["write_throughput_bps"] / MIB)
        L += ["## Reproduction of the original M5 benchmark (unchanged child, fresh process per run)", "",
              "| case | M5 report MiB/s | runs | median MiB/s | min | max |", "|---|---|---|---|---|---|"]
        for k, v in by.items():
            L.append(f"| {k} | {f(m5.get(k), 1)} | {len(v)} | {f(med(v), 1)} | {f(min(v), 1)} | {f(max(v), 1)} |")
        L.append("")

    # 2. warm-up
    if "warmup" in ex:
        s = ex["warmup"][0]
        L += ["## Warm-up: four consecutive runs of the default case in ONE process", "",
              "| run | write s | MiB/s | submit loop s | drain/close s | trace publication s |", "|---|---|---|---|---|---|"]
        for i, r in enumerate(s["runs"]):
            ph = r["phase_seconds"]
            L.append(f"| {i + 1} | {f(r['write_seconds'], 3)} | {f(r['logical_mib_per_s'], 1)} | "
                     f"{f(ph['submit_loop'], 3)} | {f(ph['drain_finish_close'], 3)} | {f(ph['trace_publication'], 3)} |")
        L.append("")

    # 3. overhead
    if "overhead" in ex:
        L += ["## Instrumentation overhead (alternating uninstrumented U / instrumented P, after one warm-up)", "",
              "| writer | U median s | U range | P median s | P range | overhead |", "|---|---|---|---|---|---|"]
        for s in ex["overhead"]:
            u = [r["write_seconds"] for r, p in zip(s["runs"], s["pattern"]) if p == "U"]
            pr = [r["write_seconds"] for r, p in zip(s["runs"], s["pattern"]) if p == "P"]
            L.append(f"| {s['case']['writer']} | {f(med(u), 3)} | {f(min(u), 3)}-{f(max(u), 3)} | {f(med(pr), 3)} | "
                     f"{f(min(pr), 3)}-{f(max(pr), 3)} | {f((med(pr) / med(u) - 1) * 100, 1)} % |")
        L.append("")

    # 4. attribution
    if "attribution" in ex:
        L += ["## Runtime attribution (instrumented; median-time repetition of 3; self times, non-overlapping per "
              "thread)", ""]
        for s in ex["attribution"]:
            profs = s["profiles"]
            if not profs:
                continue
            mid = sorted(profs, key=lambda p: p["write_seconds"])[len(profs) // 2]
            threads = sorted({r["thread"] for r in mid["rows"]})
            L += [f"### {s['label']} (write interval {mid['write_seconds']:.3f} s, "
                  f"{s['case']['traces'] * s['case']['layers'] * s['case']['positions'] // s['case'].get('block_rows', 64)}"
                  f" blocks)", ""]
            for th in threads:
                b, det = attribution(mid["rows"], th)
                total = sum(b.values())
                L += [f"Thread `{th}`: attributed {total:.3f} s"
                      + (f"; unattributed {mid['write_seconds'] - total:.3f} s of the {mid['write_seconds']:.3f} s "
                         f"interval" if th == "MainThread" else " (runs concurrently with the main thread; not "
                                                                 "additive to elapsed time)"), "",
                      "| bucket | seconds | % of interval | top details |", "|---|---|---|---|"]
                for name in BUCKETS + ["other"]:
                    if name not in b:
                        continue
                    tops = sorted(((dd, v) for (bb, dd), v in det.items() if bb == name), key=lambda x: -x[1])[:4]
                    L.append(f"| {name} | {b[name]:.3f} | {100 * b[name] / mid['write_seconds']:.1f} | "
                             + "; ".join(f"{dd} {v:.3f}" for dd, v in tops) + " |")
                L.append("")
            calls = mid["calls"]
            keys = ["os.fsync", "payload_sync", "journal_commit", "group_journal_commit", "tmp_write", "os.link",
                    "mkstemp", "row_sha256", "transfer_verify_row_sha256", "sha256", "sha256_logical",
                    "sha256_physical", "sha256_readback", "pydantic_commit_record", "canonical_json"]
            L += ["Call counts (bytes where recorded): " + "; ".join(
                f"{k} {calls[k]['calls']}" + (f" ({calls[k]['bytes'] / MIB:.1f} MiB)" if calls[k]["bytes"] else "")
                for k in keys if k in calls), ""]

    # 5. scaling
    if "scaling" in ex:
        L += ["## Scaling at constant logical volume (16 MiB; 2 traces x 8 layers x 1024 positions x 512, BF16)", "",
              "| mode | block rows (KiB) | blocks | median write s | median MiB/s (min-max) | ms per block | "
              "journal bytes per block | payload syncs | journal publications |", "|---|---|---|---|---|---|---|---|---|"]
        fits = defaultdict(list)
        for s in ex["scaling"]:
            st = series_stats(s)
            r = st["last"]
            if r is None:
                continue
            rows = s["case"]["block_rows"]
            mode = s["label"].split("-")[1]
            fits[mode].append((r["blocks"], st["s_med"]))
            L.append(f"| {mode} | {rows} ({rows * s['case']['hidden'] * 2 // 1024}) | {r['blocks']} | {f(st['s_med'], 3)} | {f(st['mib_med'], 1)} "
                     f"({f(st['mib_min'], 1)}-{f(st['mib_max'], 1)}) | {f(1000 * st['s_med'] / r['blocks'], 3)} | "
                     f"{r['journal_bytes'] // r['blocks']} | {r['sync']['payload_syncs']} | "
                     f"{r['sync']['journal_publications']} |")
        L += ["", "Least-squares fit of median write seconds = fixed + per_block x blocks (logical bytes constant):", ""]
        for mode, pts in fits.items():
            n = len(pts)
            mx = sum(x for x, _ in pts) / n
            my = sum(y for _, y in pts) / n
            sxx = sum((x - mx) ** 2 for x, _ in pts)
            slope = sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx else None
            icpt = my - slope * mx if slope is not None else None
            L.append(f"* {mode}: per block {f(slope * 1000 if slope is not None else None, 3)} ms; "
                     f"volume-proportional (intercept, 16 MiB) {f(icpt, 3)} s")
        L.append("")
        # per-bucket scaling from the profiled repetition
        L += ["Per-bucket self time (s) of the profiled repetition by block size (MainThread):", "",
              "| mode | block rows | " + " | ".join(BUCKETS) + " |", "|---|---|" + "---|" * len(BUCKETS)]
        for s in ex["scaling"]:
            if not s["profiles"]:
                continue
            b, _ = attribution(s["profiles"][-1]["rows"], "MainThread")
            L.append(f"| {s['label'].split('-')[1]} | {s['case']['block_rows']} | "
                     + " | ".join(f"{b.get(k, 0.0):.3f}" for k in BUCKETS) + " |")
        L.append("")

    # 6. synchronization experiments
    if "sync" in ex:
        ref_sig = None
        for s in ex["sync"]:
            if s["label"] == "sync-A":
                ref_sig = (s["runs"][-1] or {}).get("logical_signature")
        L += ["## Synchronization experiments (default 16 MiB case, 64-row = 64 KiB blocks, 8 MiB shards; median "
              "of 3 after a warm-up)", "",
              "| config | writer | eff. group blocks / bytes | median MiB/s (min-max) | logical / physical MiB/s | "
              "payload syncs | journal pubs | groups (mean size) | max uncommitted blocks / KiB | group latency "
              "median / max ms | sync s / journal s | peak pool KiB | peak WS MiB | temp disk MiB | clean-store "
              "recovery s | bitwise | logical = A |", "|" + "---|" * 17]
        for s in ex["sync"]:
            st = series_stats(s)
            r = st["last"]
            if r is None:
                L.append(f"| {s['label']} | failed |" + " |" * 15)
                continue
            sy = r["sync"]
            lat_med = sy.get("group_latency_median_s")
            lat_max = sy.get("group_latency_max_s")
            same = r.get("logical_signature") == ref_sig if ref_sig is not None else None
            L.append(f"| {s['label']} | {s['case']['writer']} | {sy['effective_group_blocks']} / "
                     f"{(sy.get('effective_group_logical_bytes', sy.get('effective_group_bytes')) or 0) // 1024} KiB | {f(st['mib_med'], 1)} ({f(st['mib_min'], 1)}"
                     f"-{f(st['mib_max'], 1)}) | {f(r['logical_mib_per_s'], 1)} / {f(r['physical_mib_per_s'], 1)} | "
                     f"{sy['payload_syncs']} | {sy['journal_publications']} | {sy['groups']} "
                     f"({f(sy['group_size_mean'], 1)}) | {sy['max_uncommitted_blocks']} / "
                     f"{sy['max_uncommitted_bytes'] // 1024} | "
                     f"{f(lat_med * 1000 if lat_med is not None else None, 1)} / "
                     f"{f(lat_max * 1000 if lat_max is not None else None, 1)} | "
                     f"{f(sy.get('payload_sync_seconds'), 3)} / {f(sy.get('journal_seconds'), 3)} | "
                     f"{r['peak_resident_tensor_bytes'] // 1024} | "
                     f"{f((s.get('peak_working_set_bytes') or 0) / MIB, 0)} | "
                     f"{f(s.get('max_case_disk_bytes', 0) / MIB, 1)} | "
                     f"{f(r.get('recovery_scan', {}).get('seconds_clean_store'), 3)} | "
                     f"{r.get('corpus_bitwise_equal')} | {same} |")
        L.append("")

    # 6b. interleaved
    if "interleaved" in ex and ex["interleaved"] and "runs" in ex["interleaved"][0]:
        x = ex["interleaved"][0]
        base = med([r["write_seconds"] for r in x["runs"]["A"]])
        n = len(next(iter(x["runs"].values())))
        L += [f"## Interleaved comparison (one process; one warm-up each; {n} rounds in rotated order; default 16 MiB "
              "case)", "", "| config | median write s | min-max s | median MiB/s | speed-up vs A | payload syncs | "
              "journal publications | fsync calls | exclusive publications | max uncommitted blocks | bitwise | "
              "logical = A |", "|" + "---|" * 12]
        for name, runs in x["runs"].items():
            ws = [r["write_seconds"] for r in runs]
            r0 = runs[-1]
            v = x["verification"][name]
            L.append(f"| {name} | {med(ws):.3f} | {min(ws):.3f}-{max(ws):.3f} | {16 / med(ws):.1f} | "
                     f"{base / med(ws):.2f} | {r0['payload_syncs']} | {r0['journal_publications']} | "
                     f"{r0['counts'].get('os_fsync')} | {r0['counts'].get('exclusive_publications')} | "
                     f"{r0['max_uncommitted_blocks']} | {v['bitwise_equal']} | {v['logical_equal_to_first']} |")
        L.append("")

    # 7. age
    if "age" in ex:
        L += ["## Bounded elapsed-time flushing (low volume: 32 blocks of 8 KiB, 20 ms between submissions, group "
              "limit 64)", "", "| config | groups | max uncommitted blocks | group latency median / max ms | flush "
              "reasons |", "|---|---|---|---|---|"]
        for s in ex["age"]:
            r = s["runs"][-1]
            sy = r["sync"]
            L.append(f"| {s['label']} | {sy['groups']} | {sy['max_uncommitted_blocks']} | "
                     f"{sy['group_latency_median_s'] * 1000:.0f} / {sy['group_latency_max_s'] * 1000:.0f} | "
                     f"{sy['flush_reasons']} |")
        L.append("")

    # 8. crash
    if "crash" in ex:
        L += ["## Crash recovery after real process termination (`mid_block_write`, 137th block of 256)", "",
              "| mode | blocks recovered / total | staged bytes before recovery | recovery s | bitwise | duplicates | "
              "unverifiable | quarantined | clean | idempotent |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in ex["crash"]:
            if "blocks_recovered" not in r:
                L.append(f"| {r['label']} | {r.get('status')} |" + " |" * 8)
                continue
            L.append(f"| {r['label']} | {r['blocks_recovered']} / {r['blocks_total']} | "
                     f"{r['staged_bytes_before_recovery']} | {r['recovery_seconds']:.3f} | {r['bitwise_equal']} | "
                     f"{r['duplicate_coordinates']} | {r['unverifiable_blocks']} | {r['quarantined']} | "
                     f"{r['recovery_clean']} | {r['idempotent']} |")
        L.append("")

    # 9. micro
    if "micro" in ex:
        m = ex["micro"][0]
        L += ["## Primitive micro-benchmarks", "", "| append size | append+flush median us | fsync median ms | fsync "
              "p90 ms |", "|---|---|---|---|"]
        for k, v in m["payload_fsync_by_size"].items():
            L.append(f"| {int(k) // 1024} KiB | {v['append_flush_median_s'] * 1e6:.0f} | {v['fsync_median_s'] * 1e3:.3f}"
                     f" | {v['fsync_p90_s'] * 1e3:.3f} |")
        e = m["exclusive_publication_1500B"]
        L += ["", f"Exclusive publication of a 1.5 KB record (M3 primitive: mkstemp, write, fsync, link, unlink): median "
                  f"{e['median_s'] * 1e3:.3f} ms, p90 {e['p90_s'] * 1e3:.3f} ms (n={e['n']}).", "",
              "Shard-inventory lookup (`check_blocks_published`, one shard of N blocks):", "",
              "| N | seconds | us per block | entry comparisons |", "|---|---|---|---|"]
        for k, v in m["shard_inventory_lookup"].items():
            L.append(f"| {k} | {v['seconds']:.4f} | {v['per_block_us']:.1f} | {v['entry_comparisons']} |")
        L += ["", "Sink job scans (`_reap`) in storage-backed tiny-model capture with one-row blocks:", "",
              "| generated tokens | jobs | reap calls | reap self s | job visits (upper bound) |", "|---|---|---|---|---|"]
        for k, v in m["sink_job_scans"].items():
            L.append(f"| {k} | {v['jobs']} | {v['reap_calls']} | {f(v['reap_self_s'], 4)} | "
                     f"{v['job_visits_upper_bound']} |")
        L += ["", f"Canonical serialization of a 256-block index-like document: "
                  f"{m['canonical_serialization_256_block_index_s'] * 1e3:.2f} ms per call.", ""]
    sys.stdout.write("\n".join(L) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
