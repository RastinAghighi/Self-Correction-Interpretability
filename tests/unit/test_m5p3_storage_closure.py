"""M5-P3 final storage correctness closure: regression tests for review findings R1-R4.

R1  exact bidirectional journal-manifest inventory shared by ``recover_store`` and ``check_recovery_clean``; metadata
    consistency is distinguished from payload verification; nothing is rewritten.
R2  recovery holds one block of payload at a time (compact commit-record metadata otherwise) and re-verifies every
    block immediately before copying it.
R3  the copy/repack shard writer applies the capture writer's pre-admission shard bound.
R4  an existing destination copy is accepted only after it is verified.

Tampering with immutable files below is INJECTED to simulate faulty publication or storage corruption.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tracemalloc
from dataclasses import asdict

import pytest

from selfcorr.activations.store import recovery as rmod
from selfcorr.activations.store import sync_experiments as sx
from selfcorr.activations.store.backend import CorruptActivationData, LocalActivationStore
from selfcorr.activations.store.copying import CopyRefused, verified_copy, verify_existing_copy
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.recovery import check_recovery_clean, journal_manifest_inventory, recover_store
from selfcorr.activations.store.sink import CaptureStorageConfig
from selfcorr.activations.store.writer import BlockExceedsBound, check_shard_admission
from selfcorr.contracts.activation_storage import storage_record_id
from selfcorr.testing.storage_fixtures import new_store, provenance_model, stored_run


def _writable(path):
    os.chmod(path, 0o666)


def _tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def traced(needs_models, tmp_path):
    store = new_store(tmp_path / "st")
    _run, _sink, _ms, recs = stored_run(store)
    return store, recs


def _largest_shard(store):
    return max(store.published_shards(), key=lambda s: len(store.shard_manifest(s).blocks))


# -- R1 ----------------------------------------------------------------------------------------------------------------

def test_consistent_store_is_clean_for_metadata_and_payload(traced):
    store, _ = traced
    assert not recover_store(store).conflicts
    assert check_recovery_clean(store) == [] and check_recovery_clean(store, verify_payload=True) == []
    assert all(journal_manifest_inventory(store, s) == [] for s in store.published_shards())


@pytest.mark.usefixtures("needs_models")
def test_grouped_journals_pass_the_same_inventory(tmp_path):
    store = new_store(tmp_path / "st")
    stored_run(store, scfg=CaptureStorageConfig(block_rows=2, sync_mode="group_commit", sync_group_blocks=4))
    assert list((store.root / "journal").rglob("group-*.json"))
    assert check_recovery_clean(store, verify_payload=True) == [] and not recover_store(store).conflicts


def _tamper_manifest(store, sid, fn):
    path = store.shard_manifest_path(sid)
    data = json.loads(path.read_bytes())
    fn(data)
    _writable(path)
    path.write_bytes(json.dumps(data).encode())
    store.shard_manifest(sid)                                        # still structurally valid
    return path


@pytest.mark.parametrize("direction", ["manifest_omits_committed_block", "manifest_entry_without_commitment",
                                       "manifest_entry_with_foreign_commit_id", "manifest_entry_other_range"])
def test_inventory_mismatch_is_reported_identically_by_recovery_and_clean_check(traced, tmp_path, direction):
    store, _ = traced
    sid = _largest_shard(store)
    n = len(store.shard_manifest(sid).blocks)
    if direction == "manifest_omits_committed_block":
        _tamper_manifest(store, sid, lambda d: d["blocks"].pop(n // 2))
    elif direction == "manifest_entry_without_commitment":
        last = sorted(store.journal_dir(sid).glob("*.json"))[-1]        # the authoritative commitment disappears
        shutil.move(str(last), tmp_path / "moved.json")
    elif direction == "manifest_entry_with_foreign_commit_id":
        _tamper_manifest(store, sid, lambda d: d["blocks"][0].update(commit_id="abcmt_" + "f" * 24))
    else:
        def shift(d):
            d["blocks"][-1]["physical_sha256"] = "0" * 64
        _tamper_manifest(store, sid, shift)
    before = _tree(store.root)
    conflicts = recover_store(store).conflicts
    clean = check_recovery_clean(store)
    assert conflicts and conflicts == clean == journal_manifest_inventory(store, sid)
    assert all(sid in c and "preserved" in c for c in conflicts)
    if direction in ("manifest_omits_committed_block",):
        assert any("journal-committed block" in c for c in conflicts)
    if direction == "manifest_entry_without_commitment":
        assert any("no identical authoritative journal commitment" in c for c in conflicts)
    if direction in ("manifest_entry_with_foreign_commit_id", "manifest_entry_other_range"):
        assert {"journal-committed block" in c for c in conflicts} == {True, False}     # both directions
    assert _tree(store.root) == before                                # nothing rewritten, moved or deleted
    assert recover_store(store).conflicts == conflicts and not recover_store(store).changed()   # idempotent


def test_metadata_consistency_is_not_payload_verification(traced):
    store, _ = traced
    sid = _largest_shard(store)
    path = store.shard_path(sid)
    _writable(path)
    with open(path, "r+b") as fh:                                     # INJECTED payload corruption
        b = fh.read(1)
        fh.seek(0)
        fh.write(bytes([b[0] ^ 1]))
    assert check_recovery_clean(store) == []                          # inventories still agree ...
    problems = check_recovery_clean(store, verify_payload=True)       # ... but the payload does not
    assert problems and sid in problems[0] and "differ from its manifest" in problems[0]


def test_unreadable_manifest_is_reported_by_both_paths(traced):
    store, _ = traced
    sid = _largest_shard(store)
    path = store.shard_manifest_path(sid)
    _writable(path)
    path.write_bytes(b"{not json")
    assert recover_store(store).conflicts and check_recovery_clean(store)


# -- R2 ----------------------------------------------------------------------------------------------------------------

def _staging_with_tail(root, *, blocks, rows):
    """Real process termination in the middle of block ``blocks + 1``: committed blocks plus a partial tail."""
    case = sx.SyncCase(name="r2", traces=1, layers=40, positions=128, hidden=512, block_rows=rows,
                       shard_max_bytes=64 << 20)
    p = subprocess.run([sys.executable, "-m", "selfcorr.activations.store.sync_experiments", str(root),
                        json.dumps(asdict(case)), "mid_block_write", str(blocks + 1)], capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == sx.CRASH_EXIT, p.stderr[-2000:]
    store = LocalActivationStore(root / "store")
    (sid,) = store.staging_shards()
    assert len(store.journal(sid)) == blocks
    return store, sid


def _recover_traced(store):
    tracemalloc.start()
    rep = recover_store(store)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return rep, peak


@pytest.mark.usefixtures("needs_torch")
def test_recovery_payload_memory_scales_with_the_block_not_the_shard(tmp_path):
    block = 64 * 512 * 2                                               # 64 KiB BF16 blocks
    small, sid_s = _staging_with_tail(tmp_path / "s", blocks=16, rows=64)
    large, sid_l = _staging_with_tail(tmp_path / "l", blocks=48, rows=64)
    rs, peak_s = _recover_traced(small)
    rl, peak_l = _recover_traced(large)
    for store, rep, n in ((small, rs, 16), (large, rl, 48)):
        assert rep.blocks_recovered == n and len(rep.shards_repacked) == 1 and len(rep.quarantined) == 1
        assert rep.peak_payload_bytes == block                         # one block of payload at a time
        assert rep.peak_retained_records == n                          # compact metadata, reported separately
        assert check_recovery_clean(store, verify_payload=True) == []
    # 2 MiB more committed payload; the original implementation retained all of it (about +2.3 MB traced). The
    # remaining growth is per-block metadata (commit records, manifest entries), far below the payload difference.
    assert peak_l - peak_s < (48 - 16) * block // 2


@pytest.mark.usefixtures("needs_torch")
def test_recovered_blocks_are_bitwise_the_committed_originals(tmp_path):
    store, sid = _staging_with_tail(tmp_path / "s", blocks=12, rows=16)
    path = store.staging_path(sid)
    original_file = hashlib.sha256(path.read_bytes()).hexdigest()
    originals = {}
    with open(path, "rb") as fh:
        for rec in store.journal(sid):
            fh.seek(rec.block.locator["offset"])
            originals[rec.block.block_id] = fh.read(rec.block.locator["length"])
    rep = recover_store(store)
    (new,) = rep.shards_repacked.values()
    for rec in store.journal(new):
        assert store.read_range(new, rec.block.locator["offset"], rec.block.locator["length"]) == \
            originals[rec.block.block_id]
    (q,) = rep.quarantined                                              # the original file is preserved intact
    assert hashlib.sha256((store.root / "quarantine" / q).read_bytes()).hexdigest() == original_file


@pytest.mark.usefixtures("needs_torch")
def test_block_changed_between_verification_and_copy_is_never_copied(tmp_path, monkeypatch):
    store, sid = _staging_with_tail(tmp_path / "s", blocks=6, rows=16)
    path = store.staging_path(sid)
    before = path.read_bytes()
    target = store.journal(sid)[3].block.block_id
    calls = {}
    real = rmod._verify_committed

    def flaky(st, p, rec, size, rep=None):
        calls[rec.block.block_id] = calls.get(rec.block.block_id, 0) + 1
        if rec.block.block_id == target and calls[target] == 2:          # second read (the copy) no longer verifies
            return None
        return real(st, p, rec, size, rep)
    monkeypatch.setattr(rmod, "_verify_committed", flaky)
    with pytest.raises(CorruptActivationData, match="no longer verifies"):
        recover_store(store)
    assert path.exists() and path.read_bytes() == before and len(store.journal(sid)) == 6   # original preserved
    monkeypatch.setattr(rmod, "_verify_committed", real)
    recover_store(store)                                               # a later recovery completes
    assert check_recovery_clean(store, verify_payload=True) == []


# -- R3 ----------------------------------------------------------------------------------------------------------------

def test_shared_shard_admission_helper():
    check_shard_admission("b", 4096, 4096)                             # exact boundary admitted
    with pytest.raises(BlockExceedsBound, match="exceeds the shard bound 4096"):
        check_shard_admission("b", 4097, 4096)


def _largest_block(store, cap):
    return max(int(b.locator["length"]) for b in ActivationReader(store)._resolve(cap)[1].blocks)


@pytest.mark.parametrize("case", ["uncompressed_over_bound", "compressed_expansion_over_bound"])
def test_copy_refuses_a_block_larger_than_the_shard_bound(traced, tmp_path, case):
    src, recs = traced
    cap = recs[0].capture_manifest_id
    big = _largest_block(src, cap)
    kw = dict(shard_max_bytes=big - 1) if case == "uncompressed_over_bound" else dict(shard_max_bytes=big,
                                                                                         codec="zlib:9")
    before = _tree(src.root)
    dst = new_store(tmp_path / "dst")
    with pytest.raises(CopyRefused, match="exceeds the shard bound"):
        verified_copy(src, dst, cap, provenance=provenance_model(), **kw)
    sizes = [dst.shard_path(s).stat().st_size for s in dst.published_shards()] + \
        [dst.staging_path(s).stat().st_size for s in dst.staging_shards()]
    assert all(s <= kw["shard_max_bytes"] for s in sizes)              # never past the bound
    assert dst.read_record(cap) is None                                # no copy is claimed
    assert _tree(src.root) == before                                   # source preserved
    r = ActivationReader(src, strict=True)
    for x in r.record(cap).layers:
        assert len(r.read_layer(cap, x.layer).available()) == x.stored.count


def test_copy_admits_blocks_at_the_exact_bound_and_rotates(traced, tmp_path):
    src, recs = traced
    cap = recs[0].capture_manifest_id
    big = _largest_block(src, cap)
    for bound in (big, 2 * big):
        dst = new_store(tmp_path / f"dst{bound}")
        verified_copy(src, dst, cap, provenance=provenance_model(), shard_max_bytes=bound)
        sizes = [dst.shard_path(s).stat().st_size for s in dst.published_shards()]
        assert sizes and max(sizes) <= bound and (bound == big or max(sizes) == 2 * big)
        verify_existing_copy(ActivationReader(src).record(cap), dst)


# -- R4 ----------------------------------------------------------------------------------------------------------------

@pytest.fixture
def copied(traced, tmp_path):
    src, recs = traced
    cap = recs[0].capture_manifest_id
    dst = new_store(tmp_path / "dst")
    first = verified_copy(src, dst, cap, provenance=provenance_model())
    return src, dst, cap, first


def test_valid_copy_is_idempotent_after_verification(copied):
    src, dst, cap, first = copied
    before = _tree(dst.root)
    assert verified_copy(src, dst, cap, provenance=provenance_model()).storage_record_id == first.storage_record_id
    assert _tree(dst.root) == before


@pytest.mark.parametrize("damage", ["corrupted_payload", "missing_shard", "truncated_shard", "conflicting_metadata",
                                    "index_block_not_in_manifest"])
def test_damaged_or_conflicting_destination_is_refused_and_preserved(copied, tmp_path, damage):
    src, dst, cap, _ = copied
    sid = sorted(dst.published_shards())[0]
    path = dst.shard_path(sid)
    if damage == "corrupted_payload":
        _writable(path)
        with open(path, "r+b") as fh:
            b = fh.read(1)
            fh.seek(0)
            fh.write(bytes([b[0] ^ 0xFF]))
    elif damage == "missing_shard":
        shutil.move(str(path), tmp_path / "moved.shard")
    elif damage == "truncated_shard":
        _writable(path)
        with open(path, "r+b") as fh:
            fh.truncate(path.stat().st_size - 1)
    elif damage == "conflicting_metadata":
        rpath = dst.record_path(cap)
        d = json.loads(rpath.read_bytes())
        d["capture_evidence"]["sha256"] = "e" * 64                    # same logical digest, other evidence
        d["storage_record_id"] = storage_record_id(d)                  # structurally valid record
        _writable(rpath)
        rpath.write_bytes(json.dumps(d).encode())
        assert dst.read_record(cap)[0].logical_content_sha256 == ActivationReader(src).record(cap). \
            logical_content_sha256
    else:
        _tamper_manifest(dst, sid, lambda d: d["blocks"].pop(0))
    before = _tree(dst.root)
    with pytest.raises(CopyRefused, match="preserved"):
        verified_copy(src, dst, cap, provenance=provenance_model())
    assert _tree(dst.root) == before                                   # never overwritten or deleted
