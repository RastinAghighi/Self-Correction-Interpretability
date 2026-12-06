"""M5-P3 reproduction of review findings R1-R4 against a given source tree (original M5-P2 snapshot or corrected).

Synthetic tensors and the controlled random-weight tiny CPU model only; small temporary stores; sequential.

R1  a structurally valid published manifest that omits a committed journal block, and the reverse (a manifest entry
    without an authoritative journal commitment): what ``recover_store`` and ``check_recovery_clean`` report.
R2  memory retained by ``recover_store`` while repacking a staging shard (traced Python allocations), for shards of
    different total payload with the same block size; plus the retained payload references in the code path.
R3  ``verified_copy`` into an empty destination with a block larger than ``shard_max_bytes``.
R4  ``verified_copy`` invoked again after the destination's payload was corrupted or its shard removed.

Usage:  python scripts/m5p3_fault_reproduction.py --src <src dir> --out <json> [--only r1,r2,r3,r4]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path


def _setup(src: str) -> None:
    sys.path.insert(0, src)
    import selfcorr

    assert Path(selfcorr.__file__).resolve().is_relative_to(Path(src).resolve()), selfcorr.__file__


def _store_with_trace(root: Path):
    from selfcorr.testing.storage_fixtures import new_store, stored_run

    store = new_store(root)
    _run, _sink, ms, recs = stored_run(store)
    return store, ms, recs


def _call(fn):
    try:
        return {"result": fn(), "raised": None}
    except Exception as exc:  # noqa: BLE001 - recorded as evidence
        return {"result": None, "raised": f"{type(exc).__name__}: {exc}"[:400]}


def r1(work: Path) -> list[dict]:
    from selfcorr.activations.store.recovery import check_recovery_clean, recover_store

    out = []
    for case in ("manifest_omits_committed_block", "manifest_entry_without_journal_commitment",
                 "manifest_entry_with_foreign_commit_id"):
        store, _ms, _recs = _store_with_trace(work / case)
        sid = max(store.published_shards(), key=lambda s: len(store.shard_manifest(s).blocks))
        mpath = store.shard_manifest_path(sid)
        data = json.loads(mpath.read_bytes())
        n = len(data["blocks"])
        jdir = store.journal_dir(sid)
        if case == "manifest_omits_committed_block":
            data["blocks"].pop(n // 2)                     # still structurally valid (gaps are allowed)
            os.chmod(mpath, 0o666)
            mpath.write_bytes(json.dumps(data).encode())
        elif case == "manifest_entry_without_journal_commitment":
            last = sorted(jdir.glob("*.json"))[-1]         # the authoritative commitment of the last block disappears
            moved = work / f"{case}-removed-journal.json"
            shutil.move(str(last), moved)
        else:
            data["blocks"][0]["commit_id"] = "abcmt_" + "f" * 24
            os.chmod(mpath, 0o666)
            mpath.write_bytes(json.dumps(data).encode())
        valid = _call(lambda: len(store.shard_manifest(sid).blocks))
        journal = _call(lambda: len(store.journal(sid)))
        rec = _call(lambda: recover_store(store).conflicts)
        clean = _call(lambda: check_recovery_clean(store))
        out.append({"case": case, "manifest_blocks_before": n, "manifest_still_valid": valid,
                    "journal_records": journal, "recover_store_conflicts": rec, "check_recovery_clean": clean,
                    "inconsistency_reported_by_recovery": bool(rec["result"]) or bool(rec["raised"]),
                    "inconsistency_reported_by_clean_check": bool(clean["result"]) or bool(clean["raised"]),
                    "manifest_file_unchanged_by_recovery": json.loads(mpath.read_bytes()) == data})
    return out


def _crash_staging(root: Path, src: str, *, layers: int, hit: int, block_rows: int = 16) -> None:
    """A staging shard of committed 16 KiB blocks plus a partial uncommitted tail (real process termination)."""
    from dataclasses import asdict

    from selfcorr.activations.store import sync_experiments as sx

    case = sx.SyncCase(name="r2", traces=1, layers=layers, positions=128, hidden=512, block_rows=block_rows,
                       shard_max_bytes=64 << 20)
    env = dict(os.environ, PYTHONPATH=src)
    p = subprocess.run([sys.executable, "-m", "selfcorr.activations.store.sync_experiments", str(root),
                        json.dumps(asdict(case)), "mid_block_write", str(hit)], capture_output=True, text=True,
                       env=env, timeout=600)
    assert p.returncode == sx.CRASH_EXIT, p.stderr[-2000:]


def r2(work: Path, src: str) -> list[dict]:
    from selfcorr.activations.store.backend import LocalActivationStore
    from selfcorr.activations.store.recovery import check_recovery_clean, recover_store

    out = []
    # same block size, more blocks; then the same block count with 4x larger blocks (separates payload from
    # per-block metadata, which does not depend on the block size)
    for blocks, rows in ((8, 16), (32, 16), (64, 16), (32, 64), (64, 64)):
        root = work / f"r2-{blocks}-{rows}"
        _crash_staging(root, src, layers=40, hit=blocks + 1, block_rows=rows)
        bbytes = rows * 512 * 2
        store = LocalActivationStore(root / "store")
        (sid,) = store.staging_shards()
        size = store.staging_path(sid).stat().st_size
        committed = len(store.journal(sid))
        tracemalloc.start()                          # metadata alone: the shard's commit records held in memory
        journal = store.journal(sid)
        metadata = tracemalloc.get_traced_memory()[0]
        del journal
        tracemalloc.stop()
        tracemalloc.start()
        tracemalloc.reset_peak()
        rep = recover_store(store)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        out.append({"committed_blocks": committed, "block_physical_bytes": bbytes,
                    "staging_shard_bytes": size, "repacked": len(rep.shards_repacked),
                    "blocks_recovered": rep.blocks_recovered, "traced_peak_bytes": peak,
                    "peak_over_committed_payload": peak / (committed * bbytes),
                    "journal_metadata_traced_bytes": metadata,
                    "peak_minus_metadata_bytes": peak - metadata,
                    "peak_payload_bytes_reported": getattr(rep, "peak_payload_bytes", None),
                    "clean_after": check_recovery_clean(store) == []})
    return out


def r3(work: Path) -> list[dict]:
    from selfcorr.activations.store.copying import verified_copy
    from selfcorr.activations.store.reader import ActivationReader
    from selfcorr.testing.storage_fixtures import new_store, provenance_model

    out = []
    src, _ms, recs = _store_with_trace(work / "r3-src")
    cap = recs[0].capture_manifest_id
    idx = ActivationReader(src)._resolve(cap)[1]
    big = max(int(b.locator["length"]) for b in idx.blocks)
    for name, kw in (("uncompressed_block_over_bound", dict(shard_max_bytes=big - 1)),
                     ("exact_boundary", dict(shard_max_bytes=big)),
                     ("compressed_expansion_over_bound", dict(shard_max_bytes=big, codec="zlib:9"))):
        dst = new_store(work / f"r3-{name}")
        before = sorted((p.name, p.stat().st_size) for p in (src.root / "shards").glob("*"))
        res = _call(lambda: verified_copy(src, dst, cap, provenance=provenance_model(), **kw).storage_record_id)
        sizes = [dst.shard_path(s).stat().st_size for s in dst.published_shards()]
        sizes += [dst.staging_path(s).stat().st_size for s in dst.staging_shards()]
        bound = kw["shard_max_bytes"]
        out.append({"case": name, "bound": bound, "largest_source_block": big, "copy": res,
                    "destination_shard_sizes": sizes, "bound_exceeded": any(s > bound for s in sizes),
                    "source_unchanged": before == sorted((p.name, p.stat().st_size)
                                                         for p in (src.root / "shards").glob("*")),
                    "source_reads": _call(lambda: [len(ActivationReader(src, strict=True).read_layer(
                        cap, x.layer).available()) for x in ActivationReader(src).record(cap).layers])})
    return out


def r4(work: Path) -> list[dict]:
    from selfcorr.activations.store.copying import verified_copy
    from selfcorr.testing.storage_fixtures import new_store, provenance_model

    out = []
    src, _ms, recs = _store_with_trace(work / "r4-src")
    cap = recs[0].capture_manifest_id
    for case in ("valid_idempotent", "corrupted_destination_payload", "missing_destination_shard",
                 "conflicting_destination_metadata"):
        dst = new_store(work / f"r4-{case}")
        first = verified_copy(src, dst, cap, provenance=provenance_model())
        sid = sorted(dst.published_shards())[0]
        path = dst.shard_path(sid)
        if case == "corrupted_destination_payload":
            os.chmod(path, 0o666)
            with open(path, "r+b") as fh:
                b = fh.read(1)
                fh.seek(0)
                fh.write(bytes([b[0] ^ 0xFF]))
        elif case == "missing_destination_shard":
            shutil.move(str(path), work / f"r4-{case}-moved-shard")
        elif case == "conflicting_destination_metadata":
            rpath = dst.record_path(cap)
            d = json.loads(rpath.read_bytes())
            from selfcorr.contracts.activation_storage import storage_record_id
            d["capture_evidence"]["sha256"] = "e" * 64       # same logical digest, other capture evidence
            d["storage_record_id"] = storage_record_id(d)    # structurally valid record
            os.chmod(rpath, 0o666)
            rpath.write_bytes(json.dumps(d).encode())
        before = sorted((p.name, p.stat().st_size) for p in dst.root.rglob("*") if p.is_file())
        again = _call(lambda: verified_copy(src, dst, cap, provenance=provenance_model()).storage_record_id)
        after = sorted((p.name, p.stat().st_size) for p in dst.root.rglob("*") if p.is_file())
        out.append({"case": case, "second_copy": again, "returned_same_record": again["result"] ==
                    first.storage_record_id, "destination_files_unchanged": before == after,
                    "accepted_without_verification": case != "valid_idempotent" and again["raised"] is None})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="r1,r2,r3,r4")
    a = ap.parse_args()
    src = str(Path(a.src).resolve())
    _setup(src)
    work = Path(tempfile.mkdtemp(prefix="m5p3-"))
    res: dict = {"src": src}
    try:
        for name in a.only.split(","):
            fn = {"r1": lambda: r1(work), "r2": lambda: r2(work, src), "r3": lambda: r3(work),
                  "r4": lambda: r4(work)}[name]
            res[name] = fn()
            print(name, json.dumps(res[name], default=str)[:3000], flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
