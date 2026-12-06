"""Summarize ``m5p2_benchmark_results.json`` (from ``m5p2_storage_benchmark.py``) and the fault-reproduction JSON files
into Markdown tables. Medians with the minimum, maximum, relative spread and every individual value; nothing derived is
presented as measured.

Usage:  python scripts/m5p2_summarize.py <benchmark json> [--repro-original <json>] [--repro-corrected <json>]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

MIB = 1 << 20


def _f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    med = statistics.median(vals)
    return {"median": med, "min": min(vals), "max": max(vals), "spread_pct": 100 * (max(vals) - min(vals)) / med,
            "values": vals}


def write_table(entries, title, key=("workload", "config", "writer")):
    groups = defaultdict(list)
    for e in entries:
        groups[tuple(e.get(k) for k in key)].append(e)
    out = [f"### {title}", "", "| workload | config | writer | runs | median MiB/s | min | max | spread % | "
           "individual MiB/s | payload syncs | journal records | journal files | max group blocks | "
           "max uncommitted MiB | bitwise | peak WS MiB | peak disk MiB |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    sigs = defaultdict(set)
    for k in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        es = groups[k]
        ok = [e["result"] for e in es if e["result"].get("status") == "measured"]
        bad = len(es) - len(ok)
        st = _stats([r["logical_mib_per_s"] for r in ok])
        if st is None:
            out.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(es)} | FAILED ({bad}) | | | | | | | | | | | | |")
            continue
        r0 = ok[0]
        sync = r0.get("sync") or {}
        for r in ok:
            sigs[k[0]].add((r.get("verify") or {}).get("logical_signature_sha256"))
        unc = max((r.get("sync") or {}).get("max_uncommitted_bytes") or 0 for r in ok)
        out.append("| " + " | ".join([
            str(k[0]), str(k[1]), str(k[2]), f"{len(ok)}" + (f" (+{bad} failed)" if bad else ""),
            _f(st["median"]), _f(st["min"]), _f(st["max"]), _f(st["spread_pct"], 1),
            ", ".join(_f(v) for v in st["values"]), _f(sync.get("payload_syncs")),
            _f(sync.get("journal_publications")), _f(r0.get("journal_files")), _f(sync.get("group_size_max")),
            _f(unc / MIB, 3), str(all((r.get("verify") or {}).get("bitwise_equal") for r in ok)),
            _f(max(r.get("peak_working_set_bytes") or 0 for r in ok) / MIB, 0),
            _f(max(r.get("peak_temp_disk_bytes") or 0 for r in ok) / MIB, 1)]) + " |")
    out.append("")
    out.append("Logical corpus signatures per workload (one value = every configuration stored the identical logical "
               "corpus): " + "; ".join(f"{w}: {len(s - {None})} distinct" for w, s in sorted(sigs.items())))
    return out, groups


def ratio_lines(groups, pairs, title):
    out = [f"### {title}", "", "| workload | comparison | median ratio | per-round ratios |", "|---|---|---|---|"]
    for w in sorted({k[0] for k in groups}):
        for (a, b, label) in pairs:
            ga, gb = groups.get((w,) + a), groups.get((w,) + b)
            if not ga or not gb:
                continue
            ra = {e["round"]: e["result"].get("logical_mib_per_s") for e in ga}
            rb = {e["round"]: e["result"].get("logical_mib_per_s") for e in gb}
            per = [rb[r] / ra[r] for r in sorted(ra) if r in rb and ra[r] and rb[r]]
            if per:
                out.append(f"| {w} | {label} | {statistics.median(per):.2f}x | "
                           f"{', '.join(f'{x:.2f}' for x in per)} |")
    return out + [""]


def group_detail(groups):
    out = ["### Group behaviour (grouped configurations, round 0..n pooled)", "",
           "| workload | config | writer | groups | group size min/mean/max | age at flush median/max ms | "
           "group latency median/max ms | flush reasons |", "|---|---|---|---|---|---|---|---|"]
    for k, es in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        ok = [e["result"] for e in es if e["result"].get("status") == "measured" and
              (e["result"].get("sync") or {}).get("mode", "per_block") != "per_block"]
        if not ok:
            continue
        s = ok[0]["sync"]
        reasons = defaultdict(int)
        for r in ok:
            for n, c in (r["sync"].get("flush_reasons") or {}).items():
                reasons[n] += c
        med = lambda f: statistics.median([r["sync"][f] for r in ok if r["sync"].get(f) is not None] or [0])  # noqa
        mx = lambda f: max([r["sync"][f] for r in ok if r["sync"].get(f) is not None] or [0])  # noqa
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {s['groups']} | {s['group_size_min']}/"
                   f"{_f(s['group_size_mean'])}/{s['group_size_max']} | {1e3 * med('group_age_at_flush_median_s'):.1f}/"
                   f"{1e3 * mx('group_age_at_flush_max_s'):.1f} | {1e3 * med('group_latency_median_s'):.1f}/"
                   f"{1e3 * mx('group_latency_max_s'):.1f} | "
                   f"{', '.join(f'{n}={c // len(ok)}' for n, c in sorted(reasons.items()))} (per run) |")
    return out + [""]


def read_table(entries):
    out = ["### Read patterns", "", "| block | mode | pattern | ops | median ms | min ms | max ms | requested MiB/s | "
           "read amplification | blocks read | bitwise |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in entries:
        r = e["result"]
        if r.get("status") == "failed":
            out.append(f"| {e['workload']} | {e['config']} | FAILED | | | | | | | | |")
            continue
        for name, p in r["patterns"].items():
            out.append(f"| {r['block_bytes'] // 1024} KiB | {e['config']} | {name} | {p['ops']} | "
                       f"{_f(p['latency_median_ms'])} | {_f(p['latency_min_ms'])} | {_f(p['latency_max_ms'])} | "
                       f"{_f(p['requested_mib_per_s'])} | {_f(p['read_amplification'])} | {p['blocks_read']} | "
                       f"{p['bitwise_equal']} |")
    return out + [""]


def micro_tables(m):
    out = ["### O1 row hashing (median of 7)", "", "| hidden | dtype | rows | MiB hashed | hash calls | reference ms | "
           "per-row memoryview ms | batched ms | speedup | reference prep ms | batched prep ms | SHA over bytes ms | "
           "SHA over view ms | SHA MiB/s | peak temp KiB ref/batched |", "|" + "---|" * 15]
    for x in m["o1"]:
        out.append(f"| {x['hidden']} | {x['dtype']} | {x['rows']} | {x['bytes_hashed'] / MIB:.0f} | {x['hash_calls']} | "
                   f"{1e3 * x['reference_s']:.2f} | {1e3 * x['per_row_memoryview_s']:.2f} | {1e3 * x['batched_s']:.2f} | "
                   f"{x['speedup_batched']:.2f}x | {1e3 * x['prep_reference_s']:.2f} | {1e3 * x['prep_batched_s']:.3f} | "
                   f"{1e3 * x['sha_over_bytes_s']:.2f} | {1e3 * x['sha_over_view_s']:.2f} | {x['sha_mib_per_s']:.0f} | "
                   f"{x['peak_temp_bytes']['reference'] // 1024}/{x['peak_temp_bytes']['batched'] // 1024} |")
    out += ["", "### O2 inventory validation (median of 5)", "", "| entries | linear ms | lookup-map ms | speedup | "
            "peak temp KiB linear/map |", "|---|---|---|---|---|"]
    for x in m["o2"]:
        out.append(f"| {x['entries']} | {1e3 * x['linear_s']:.2f} | {1e3 * x['lookup_map_s']:.2f} | {x['speedup']:.1f}x | "
                   f"{x['linear_peak_bytes'] // 1024}/{x['lookup_map_peak_bytes'] // 1024} |")
    out += ["", "### O3 job reaping (one job then one reap, synchronous pattern)", "", "| jobs | full scan s | "
            "job visits | cursor s | job visits | speedup | active attempts after (scan/cursor) |", "|---|---|---|---|---|---|---|"]
    for x in m["o3"]:
        out.append(f"| {x['jobs']} | {x['full_scan_s']:.3f} | {x['full_scan_job_visits']} | {x['cursor_s']:.3f} | "
                   f"{x['cursor_job_visits']} | {x['speedup']:.1f}x | {x['full_scan_active_attempts']}/"
                   f"{x['cursor_active_attempts']} |")
    o4 = m["o4"]
    out += ["", "### O4 publication serialization", "", "| implementation | median ms | serializations per publication |",
            "|---|---|---|"]
    for k in ("double", "single"):
        out.append(f"| {k} | {1e3 * o4[k]['median_s']:.3f} | {o4[k]['serializations_per_publication']:.1f} |")
    out.append(f"\nRecord size {o4['record_bytes']} bytes.")
    return out + [""]


def recovery_table(entries):
    out = ["### Recovery after real process termination", "", "| mode | crash point | committed blocks before | "
           "recovered | shards published | repacked | quarantined | recovery ms | second pass ms | clean | idempotent |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in entries:
        r = e["result"]
        if r.get("status") == "failed":
            out.append(f"| {e['config']} | {e['workload']} | FAILED | | | | | | | | |")
            continue
        out.append(f"| {e['config']} | {e['workload']} | {r['committed_blocks_before']} | {r['blocks_recovered']} | "
                   f"{r['shards_published']} | {r['repacked']} | {r['quarantined']} | {1e3 * r['recovery_seconds']:.0f} | "
                   f"{1e3 * r['second_pass_seconds']:.0f} | {r['clean']} | {r['idempotent']} |")
    return out + [""]


def profile_tables(entries):
    out = ["### Instrumentation overhead and attribution (BF16 4096-wide, 256 KiB blocks)", "",
           "| mode | uninstrumented median MiB/s | instrumented median MiB/s | overhead % |", "|---|---|---|---|"]
    by = defaultdict(lambda: defaultdict(list))
    prof = defaultdict(list)
    for e in entries:
        r = e["result"]
        if r.get("status") != "measured":
            continue
        by[e["config"]][bool(e.get("profile"))].append(r["logical_mib_per_s"])
        if e.get("profile"):
            prof[e["config"]].append(r)
    for mode in sorted(by):
        a, b = statistics.median(by[mode][False]), statistics.median(by[mode][True])
        out.append(f"| {mode} | {a:.2f} | {b:.2f} | {100 * (a - b) / a:.1f} |")
    out.append("")
    for mode, rs in sorted(prof.items()):
        r = rs[0]
        tot = defaultdict(float)
        for row in r.get("profile") or []:
            if row["thread"] in ("main", "MainThread"):
                tot[row["path"].rsplit("/", 1)[-1]] += row["self_s"]
        wall = r["write_seconds"]
        top = sorted(tot.items(), key=lambda kv: -kv[1])[:12]
        out += [f"Mode {mode}: main-thread self time (non-overlapping), write wall {wall:.2f} s", "",
                "| category | self s | share of wall % |", "|---|---|---|"]
        out += [f"| {n} | {s:.3f} | {100 * s / wall:.1f} |" for n, s in top]
        out.append("")
    return out


def repro_table(orig, corr):
    def keyed(d):
        return {(x["mode"], x["scenario"], x["exception"]): x for x in d["c1"]}
    o, c = keyed(orig), keyed(corr)
    out = ["### C1 reproduction (original M5-P1 tree vs corrected tree; injected exceptions)", "",
           "| mode | scenario | exception | journal committed | destroyed (orig/corr) | manifest omits (orig/corr) | "
           "committed reported failed (orig/corr) | recovery reports clean (orig/corr) | all committed recoverable after "
           "recovery (orig/corr) |", "|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(o, key=str):
        a, b = o[k]["before_recovery"], c.get(k, {}).get("before_recovery", {})
        ra, rb = o[k].get("recovery") or {}, (c.get(k) or {}).get("recovery") or {}
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {a.get('journal_committed')} | {a.get('committed_bytes_destroyed')}/"
                   f"{b.get('committed_bytes_destroyed')} | {a.get('manifest_omits_committed')}/"
                   f"{b.get('manifest_omits_committed')} | {a.get('committed_jobs_reported_failed')}/"
                   f"{b.get('committed_jobs_reported_failed')} | {ra.get('clean')}/{rb.get('clean')} | "
                   f"{ra.get('all_committed_recoverable')}/{rb.get('all_committed_recoverable')} |")
    out += ["", "### C2 reproduction", "", "| mode | case | block bytes | group bound | shard bound | "
            "groups orig (bytes) | max orig | exceeded orig | groups corr (bytes) | corrected outcome |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    ok2 = {(x["mode"], x["case"]): x for x in corr["c2"]}
    for x in orig["c2"]:
        y = ok2.get((x["mode"], x["case"]), {})
        exc = x.get("group_bound_exceeded") or x.get("shard_bound_exceeded")
        out.append(f"| {x['mode']} | {x['case']} | {x['block_bytes']} | {x['group_bound']} | {x['shard_bound']} | "
                   f"{x.get('group_physical_bytes')} | {x.get('max_group_bytes_observed')} | {exc} | "
                   f"{y.get('group_physical_bytes')} | {y.get('writer_failure') or 'within bounds'} |")
    return out + [""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--repro-original")
    ap.add_argument("--repro-corrected")
    a = ap.parse_args()
    d = json.loads(Path(a.bench).read_text(encoding="utf-8"))
    lines = ["# M5-P2 benchmark summary (generated)", "", "Environment: " + json.dumps(d.get("environment")), ""]
    if d.get("ablation"):
        t, g = write_table(d["ablation"], "Ablations A-G (16 MiB per run, five rotated rounds)")
        lines += t + [""]
        lines += ratio_lines(g, [(("A", "sync"), ("B", "sync"), "B/A (C1+C2 cost)"),
                                 (("B", "sync"), ("C", "sync"), "C/B (O1)"),
                                 (("B", "sync"), ("D", "sync"), "D/B (O2+O3)"),
                                 (("A", "sync"), ("E", "sync"), "E/A (all optimizations)"),
                                 (("E", "sync"), ("F", "sync"), "F/E sync C vs sync A, 64 KiB"),
                                 (("E256", "sync"), ("G", "sync"), "G/E256 sync C vs sync A, 256 KiB"),
                                 (("E", "async"), ("F", "async"), "F/E async C vs async A, 64 KiB"),
                                 (("E256", "async"), ("G", "async"), "G/E256 async C vs async A, 256 KiB"),
                                 (("A", "sync"), ("G", "sync"), "G/A (original to grouped 256 KiB)")],
                            "Paired per-round ratios (same round, interleaved)")
        lines += group_detail(g)
    width = [e for e in d.get("width", []) if e.get("group") == "width"]
    codec = [e for e in d.get("width", []) if e.get("group") == "codec"]
    if width:
        t, g = write_table(width, "Realistic width (hidden 4096) per dtype and block size")
        lines += t + [""] + ratio_lines(g, [(("A", "sync"), ("C", "sync"), "C/A")], "Mode C vs A per width case")
    if codec:
        t, g = write_table(codec, "Distributions and lossless codecs (BF16, 256 KiB blocks)")
        lines += t + [""] + ratio_lines(g, [(("A", "sync"), ("C", "sync"), "C/A")], "Mode C vs A per codec case")
    if d.get("read"):
        lines += read_table(d["read"])
    if d.get("micro"):
        lines += micro_tables(d["micro"][0]["result"])
    if d.get("recovery"):
        lines += recovery_table(d["recovery"])
    if d.get("profile"):
        lines += profile_tables(d["profile"])
    if a.repro_original and a.repro_corrected:
        lines += repro_table(json.loads(Path(a.repro_original).read_text(encoding="utf-8")),
                             json.loads(Path(a.repro_corrected).read_text(encoding="utf-8")))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
