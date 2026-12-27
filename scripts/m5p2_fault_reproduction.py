"""M5-P2 C1/C2 reproduction: ordinary exceptions around block/group commitment, and group/shard bound admission.

Runs in-process against a source tree given by ``--src`` (the repository ``src`` or an isolated scratch snapshot of an
earlier implementation), so the same scenarios can be executed against the original M5-P1 code and the corrected code
without any Git operation. For every scenario it inspects the AUTHORITATIVE evidence - the journal (per-block and
group commit records) and the surviving payload bytes - not merely exception types:

* ``journal_committed``: blocks with a published commit record;
* ``committed_bytes_intact`` / ``committed_bytes_destroyed``: journal-committed blocks whose bytes still verify (or
  not) against the record's physical checksum in whatever file holds them (published shard or staging file);
* ``manifest_omits_committed``: journal-committed blocks missing from a published shard manifest;
* ``committed_jobs_reported_failed``: journal-committed blocks whose job the writer reported as failed;
* recovery: blocks recovered, conflicts, whether every journal-committed block is recovered bit for bit.

C2 scenarios record the actual group logical/physical bytes and block counts against the configured bounds.

Usage:
    python scripts/m5p2_fault_reproduction.py --src <path to a src directory> --out <result.json> [--only c1|c2]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path


def _setup(src: str):
    sys.path.insert(0, src)
    import selfcorr  # noqa: F401

    try:                                       # original M5-P1 tree
        from selfcorr.activations.store import experimental_sync as xs
        modes = {"A": "per_block", "B": "experimental_group_payload", "C": "experimental_group_commit"}
        return xs, modes, xs.GroupJournalStore
    except ImportError:                        # corrected tree: one writer, supported group journal
        from selfcorr.activations.store import writer as xs
        from selfcorr.activations.store.backend import LocalActivationStore
        return xs, {"A": "per_block", "B": "group_payload", "C": "group_commit"}, LocalActivationStore


def _jobs(n, rows=8, hidden=64, sizes=None):
    """``n`` verified, transferred jobs of one trace/layer (BF16), optionally with per-block row counts ``sizes``."""
    import torch

    from selfcorr.activations.capture import tensor_sha256
    from selfcorr.activations.store.transfer import BufferPool, SynchronousTransfer
    from selfcorr.activations.store.writer import BlockJob
    from selfcorr.contracts.positions import PositionSet
    from selfcorr.contracts.reasoning_trace import reasoning_trace_id

    sizes = sizes or [rows] * n
    g = torch.Generator().manual_seed(1)
    pool = BufferPool(max_bytes=64 << 20, max_buffers=4096)
    att = "att_" + "0" * 24
    out, pos = [], 0
    for i, r in enumerate(sizes):
        chunk = torch.randn(r, hidden, generator=g).to(torch.bfloat16)
        shas = [tensor_sha256(x) for x in chunk]
        buf = pool.reserve(chunk.numel() * 2)
        buf.own_sources([(("s", att, "n", 0, pos + j), chunk[j], shas[j]) for j in range(r)])
        buf.begin_transfer(SynchronousTransfer())
        buf.complete_transfer()
        buf.release_sources()
        out.append(BlockJob(job_id=f"j{i}", session_id="s", attempt_id=att, capture_manifest_id="cap_" + "0" * 23 + "1",
                            trace_id=reasoning_trace_id(att), layer=0, positions=PositionSet.span(pos, pos + r),
                            source_forwards=[0], buffer=buf, logical_dtype="bfloat16", hidden_size=hidden,
                            logical_sha256="", row_sha256=shas))
        pos += r
    return out, pool


def _writer(xs, mode, store, pool, faults, group=4, **kw):
    from selfcorr.activations.store.encoding import native_encoding

    enc = native_encoding("bfloat16")
    common = dict(shard_max_bytes=kw.pop("shard_max_bytes", 1 << 20), faults=faults,
                  on_done=kw.pop("on_done", None) or (lambda j: j.buffer.release() if j.buffer.state in
                                                     ("durable", "quarantined") else None))
    if mode == "per_block":
        from selfcorr.activations.store.writer import BlockWriter

        return BlockWriter(store, lambda d: enc, **common)
    gb = kw.pop("group_bytes", 1 << 20)
    if hasattr(xs, "GroupedBlockWriter"):               # original tree: one (physical) byte bound
        return xs.make_writer(store, lambda d: enc, sync_mode=mode, group_blocks=group, group_bytes=gb,
                              max_age_s=None, pool=pool, **kw, **common)
    return xs.BlockWriter(store, lambda d: enc, sync_mode=mode, group_blocks=group, group_logical_bytes=gb,
                          group_physical_bytes=gb, max_age_s=None, pool=pool, **kw, **common)


def _evidence(store_cls, root: Path, jobs) -> dict:
    """Authoritative state: journal records and the bytes they reference."""
    from selfcorr.activations.store.encoding import sha256

    store = store_cls(root)
    out = {"journal_committed": 0, "committed_bytes_intact": 0, "committed_bytes_destroyed": 0,
           "manifest_omits_committed": 0, "journal_error": None, "committed_block_ids": []}
    shard_ids = sorted(set(store.published_shards()) | set(store.staging_shards()) |
                       {p.name for p in (root / "journal").iterdir()} if (root / "journal").is_dir() else set())
    for sid in shard_ids:
        try:
            recs = store.journal(sid)
        except Exception as exc:  # noqa: BLE001
            out["journal_error"] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        manifest = None
        if store.shard_manifest_path(sid).exists():
            manifest = {e.block_id for e in store.shard_manifest(sid).blocks}
        path = store.shard_path(sid) if store.shard_path(sid).exists() else store.staging_path(sid)
        for r in recs:
            out["journal_committed"] += 1
            out["committed_block_ids"].append(r.block.block_id)
            loc = r.block.locator
            ok = False
            if path.exists():
                with open(path, "rb") as fh:
                    fh.seek(loc["offset"])
                    data = fh.read(loc["length"])
                ok = len(data) == loc["length"] and sha256(data) == loc["physical_sha256"]
            out["committed_bytes_intact" if ok else "committed_bytes_destroyed"] += 1
            if manifest is not None and r.block.block_id not in manifest:
                out["manifest_omits_committed"] += 1
    by_block = {}
    for j in jobs:
        if j.block is not None:
            by_block[j.block.block_id] = j.status
    committed = set(out["committed_block_ids"])
    # jobs whose block id is journal-committed but which the writer reported as not durable
    out["committed_jobs_reported_failed"] = sum(
        1 for j in jobs if _bid(j) in committed and j.status != "durable")
    out["job_status"] = {j.job_id: j.status for j in jobs}
    out["quarantined_files"] = store.quarantined()
    del out["committed_block_ids"]
    return out


def _bid(job):
    from selfcorr.contracts.activation_storage import block_id

    if not job.logical_sha256:
        return None
    return block_id(job.capture_manifest_id, job.attempt_id, job.layer, job.positions, job.logical_dtype,
                    job.hidden_size, job.logical_sha256)


def _recover(store_cls, root: Path, journal_before: int) -> dict:
    from selfcorr.activations.store.recovery import check_recovery_clean, recover_store

    store = store_cls(root)
    try:
        rep = recover_store(store)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}
    after = _evidence(store_cls, root, [])
    return {"blocks_recovered": rep.blocks_recovered, "conflicts": rep.conflicts,
            "unverifiable": len(rep.unverifiable_blocks), "quarantined": len(rep.quarantined),
            "clean": check_recovery_clean(store) == [],
            "journal_committed_after": after["journal_committed"],
            "committed_bytes_destroyed_after": after["committed_bytes_destroyed"],
            "manifest_omits_committed_after": after["manifest_omits_committed"],
            "all_committed_recoverable": after["committed_bytes_destroyed"] == 0 and
                                         after["manifest_omits_committed"] == 0 and not rep.conflicts}


class Boom(RuntimeError):
    pass


def c1_scenarios(xs, modes, store_cls) -> list[dict]:
    from selfcorr.activations.store import FaultPoints
    from selfcorr.activations.store.backend import LocalActivationStore

    def raise_at(point_hits, exc_type):
        n = {}

        def make(point):
            def fn(**_):
                n[point] = n.get(point, 0) + 1
                if n[point] == point_hits[point]:
                    raise exc_type(f"injected {exc_type.__name__} at {point}#{n[point]}")
            return fn
        return FaultPoints({p: make(p) for p in point_hits})

    scen = []
    for exc_type in (Boom, OSError):
        scen += [
            ("A", "exception_after_individual_commit", {"after_commit_record": 3}, exc_type, None),
            ("B", "exception_after_individual_commit_in_group", {"after_commit_record": 3}, exc_type, None),
            ("C", "exception_after_group_commit", {"after_group_commit": 1}, exc_type, None),
            ("A", "exception_in_post_commit_accounting", None, exc_type, "on_done:3"),
            ("B", "exception_in_post_commit_accounting", None, exc_type, "on_done:3"),
            ("C", "exception_in_post_commit_accounting", None, exc_type, "on_done:3"),
            ("B", "exception_between_member_bookkeeping", None, exc_type, "mark:2"),
            ("C", "exception_between_member_bookkeeping", None, exc_type, "mark:2"),
            ("A", "exception_during_shard_finalization", {"after_shard_link": 1}, exc_type, None),
            ("C", "exception_during_shard_finalization", {"after_shard_link": 1}, exc_type, None),
            ("A", "ambiguous_publication_outcome", None, exc_type, "ambiguous:3"),
            ("C", "ambiguous_publication_outcome", None, exc_type, "ambiguous:1"),
        ]
    results = []
    for mode_key, name, points, exc_type, special in scen:
        tmp = Path(tempfile.mkdtemp(prefix="m5p2c1-"))
        root = tmp / "store"
        res = {"mode": mode_key, "scenario": name, "exception": exc_type.__name__}
        try:
            LocalActivationStore(root, create=True)
            store = store_cls(root, faults=FaultPoints())
            jobs, pool = _jobs(8)
            faults = raise_at(points, exc_type) if points else FaultPoints()
            store.faults = faults
            on_done = None
            if special and special.startswith("on_done"):
                k = int(special.split(":")[1])
                cnt = {"n": 0}

                def on_done(j, cnt=cnt, k=k):
                    if j.buffer.state in ("durable", "quarantined"):
                        j.buffer.release()
                    if j.status == "durable":
                        cnt["n"] += 1
                        if cnt["n"] == k:
                            raise exc_type("injected failure in post-commit accounting")
            w = _writer(xs, modes[mode_key], store, pool, faults, on_done=on_done)
            if special and special.startswith("mark"):
                k = int(special.split(":")[1])
                attr = "_mark_committed" if hasattr(w, "_mark_committed") else "_account"
                orig = getattr(w, attr)
                cnt = {"n": 0}

                def mark(*a, orig=orig, cnt=cnt, k=k, **kw):
                    cnt["n"] += 1
                    if cnt["n"] == k:
                        raise exc_type("injected failure between member bookkeeping updates")
                    return orig(*a, **kw)
                setattr(w, attr, mark)
            if special and special.startswith("ambiguous"):
                k = int(special.split(":")[1])
                cnt = {"n": 0}
                if mode_key == "A":
                    orig_cb = store.commit_block

                    def commit_block(rec, orig=orig_cb, cnt=cnt, k=k):
                        r = orig(rec)                    # the record IS published ...
                        cnt["n"] += 1
                        if cnt["n"] == k:                # ... but the caller sees an error
                            raise exc_type("ambiguous publication: link done, error reported")
                        return r
                    store.commit_block = commit_block
                else:
                    owner = xs
                    name_ = "publish_group_record" if hasattr(xs, "publish_group_record") else None
                    if name_ is None:
                        orig_cg = store.commit_group

                        def commit_group(rec, *a, orig=orig_cg, cnt=cnt, k=k, **kw):
                            r = orig(rec, *a, **kw)
                            cnt["n"] += 1
                            if cnt["n"] == k:
                                raise exc_type("ambiguous publication: link done, error reported")
                            return r
                        store.commit_group = commit_group
                    else:
                        orig_pg = getattr(owner, name_)

                        def pg(*a, orig=orig_pg, cnt=cnt, k=k, **kw):
                            r = orig(*a, **kw)
                            cnt["n"] += 1
                            if cnt["n"] == k:
                                raise exc_type("ambiguous publication: link done, error reported")
                            return r
                        setattr(owner, name_, pg)
                        res["_restore"] = (owner, name_, orig_pg)
            raised = []
            for j in jobs:
                try:
                    w.submit(j)
                except Exception as exc:  # noqa: BLE001
                    raised.append(f"submit {j.job_id}: {type(exc).__name__}")
            for step in ("drain", "finish_session", "close"):
                try:
                    r = w.drain() if step == "drain" else (w.finish_session("s") if step == "finish_session"
                                                           else w.close())
                    if step == "finish_session" and r:
                        raised.append(f"finish_session: {r}"[:160])
                except Exception as exc:  # noqa: BLE001
                    raised.append(f"{step}: {type(exc).__name__}: {exc}"[:160])
            res["raised"] = raised
            res["writer_state"] = w.state
            res["before_recovery"] = _evidence(store_cls, root, jobs)
            res["recovery"] = _recover(store_cls, root, res["before_recovery"]["journal_committed"])
        except Exception as exc:  # noqa: BLE001
            res["harness_error"] = traceback.format_exc()[-1500:]
        finally:
            r = res.pop("_restore", None)
            if r:
                setattr(r[0], r[1], r[2])
            shutil.rmtree(tmp, ignore_errors=True)
        results.append(res)
    return results


def c2_scenarios(xs, modes, store_cls) -> list[dict]:
    """Admission bounds: a group (and a shard) must never exceed its configured byte/count limits."""
    from selfcorr.activations.store import FaultPoints
    from selfcorr.activations.store.backend import LocalActivationStore

    cases = [
        # name, block row counts (hidden 64 BF16 -> 128 B/row), group bound (bytes), shard bound
        ("exact_boundary", [8, 8, 8, 8], 4096, 1 << 20),            # 4 x 1 KiB == 4 KiB exactly
        ("one_byte_overshoot", [8, 8, 8, 8], 4095, 1 << 20),
        ("nonuniform_crossing", [12, 12, 12, 2], 4096, 1 << 20),     # 1.5 KiB x 3 = 4.5 KiB crosses 4 KiB
        ("example_3_8_plus_0_5", [30, 4, 4], 4096 - 256, 1 << 20),   # 3.75 KiB + 0.5 KiB vs 3.75 KiB bound
        ("single_block_over_group_bound", [40], 4096, 1 << 20),      # 5 KiB block, 4 KiB group bound
        ("near_shard_boundary", [8, 8, 8, 8, 8], 1 << 20, 4096 + 512),
        ("single_block_over_shard_bound", [40], 1 << 20, 4096),
    ]
    out = []
    for mode_key in ("A", "B", "C"):
        for name, sizes, gbound, sbound in cases:
            if mode_key == "A" and "group" in name:
                continue
            tmp = Path(tempfile.mkdtemp(prefix="m5p2c2-"))
            root = tmp / "store"
            res = {"mode": mode_key, "case": name, "block_bytes": [s * 128 for s in sizes], "group_bound": gbound,
                   "shard_bound": sbound}
            try:
                LocalActivationStore(root, create=True)
                store = store_cls(root)
                jobs, pool = _jobs(len(sizes), sizes=sizes)
                w = _writer(xs, modes[mode_key], store, pool, FaultPoints(), group=64, group_bytes=gbound,
                            shard_max_bytes=sbound)
                errs = []
                for j in jobs:
                    try:
                        w.submit(j)
                    except Exception as exc:  # noqa: BLE001
                        errs.append(f"{type(exc).__name__}: {exc}"[:200])
                try:
                    w.drain()
                    w.finish_session("s")
                    w.close()
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"close: {type(exc).__name__}: {exc}"[:200])
                st = getattr(w, "sync_stats", {})
                gb = st.get("group_physical_bytes") or st.get("group_bytes") or []
                res.update(errors=errs, writer_state=w.state, writer_failure=(w.failure or {}).get("reason"),
                           group_sizes=st.get("group_sizes"), group_physical_bytes=gb,
                           group_logical_bytes=st.get("group_logical_bytes"),
                           max_group_bytes_observed=max(gb) if gb else None,
                           group_bound_exceeded=bool(gb) and max(gb) > gbound,
                           shard_sizes=[store.shard_manifest(s).size_bytes for s in store.published_shards()],
                           jobs=[j.status for j in jobs])
                res["shard_bound_exceeded"] = any(s > sbound for s in res["shard_sizes"])
            except Exception:  # noqa: BLE001
                res["harness_error"] = traceback.format_exc()[-1500:]
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            out.append(res)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only")
    a = ap.parse_args()
    xs, modes, store_cls = _setup(a.src)
    res = {"src": "repository" if Path(a.src).resolve().parent.name == Path(__file__).resolve().parents[1].name
           else "snapshot", "modes": modes}
    if a.only in (None, "c1"):
        res["c1"] = c1_scenarios(xs, modes, store_cls)
    if a.only in (None, "c2"):
        res["c2"] = c2_scenarios(xs, modes, store_cls)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
