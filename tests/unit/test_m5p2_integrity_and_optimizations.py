"""M5-P2 P1-D4 optimizations O1-O4 and group-record validation (section 15 group D).

O1: batched row hashing must give EXACTLY the reference digest (bitwise inputs: special values, NaN payloads,
non-contiguous, sliced and offset tensors) and keep every integrity boundary. O2: validated lookup maps. O3: the reap
cursor never skips an unfinished job. O4: the returned digest is the digest of the bytes actually published.
"""

from __future__ import annotations

import hashlib
import json
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

    INT = {"bfloat16": torch.int16, "float16": torch.int16, "float32": torch.int32}

from selfcorr.activations.capture import rows_sha256, tensor_sha256
from selfcorr.activations.store.artifact import check_blocks_published, manifest_lookup
from selfcorr.activations.store.backend import ActivationStoreError, PublicationConflict
from selfcorr.activations.store.encoding import native_encoding
from selfcorr.activations.store.transfer import (BufferLifecycleError, BufferPool, SynchronousTransfer,
                                                 TransferEngine, TransferHandle, TransferIntegrityError, _copy_rows)
from selfcorr.activations.store.writer import BlockWriter
from selfcorr.contracts.activation_storage import GroupCommitRecord, commit_id_of, group_id_of
from selfcorr.testing.storage_fixtures import (new_store, reference_tensor_sha256, stored_run, synthetic_rows,
                                               verified_jobs)

DTYPES = ("bfloat16", "float16", "float32")


def _special_bits(dtype: str):
    """Rows built from explicit bit patterns: +-0, subnormals, +-Inf and several DISTINCT NaN payloads."""
    if dtype == "float32":
        pats = [0x00000000, 0x80000000, 0x00000001, 0x807FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FC00001,
                0x7F800001, 0xFFFFFFFF, 0x3F800000, 0x00400000]
    elif dtype == "float16":
        pats = [0x0000, 0x8000, 0x0001, 0x83FF, 0x7C00, 0xFC00, 0x7E00, 0x7E01, 0x7C01, 0xFFFF, 0x3C00, 0x0200]
    else:                                                    # bfloat16
        pats = [0x0000, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x7FC0, 0x7FC1, 0x7F81, 0xFFFF, 0x3F80, 0x0040]
    width = 4 if dtype == "float32" else 2
    signed = [p - (1 << (8 * width)) if p >= 1 << (8 * width - 1) else p for p in pats]
    ints = torch.tensor([signed, signed[::-1]], dtype=INT[dtype])             # two distinct rows
    return ints.view(getattr(torch, dtype))


# -- O1: identical digests ---------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "random_bits", "specials", "correlated"])
def test_batched_row_digests_equal_the_reference(dtype, kind):
    rows = synthetic_rows(17, 96, dtype, kind=kind, seed=3)
    want = [reference_tensor_sha256(r) for r in rows]
    assert rows_sha256(rows) == want
    assert [tensor_sha256(r) for r in rows] == want


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("dtype", DTYPES)
def test_special_bit_patterns_and_distinct_nan_payloads(dtype):
    rows = _special_bits(dtype)
    want = [reference_tensor_sha256(r) for r in rows]
    assert rows_sha256(rows) == want and len(set(want)) == 2
    flipped = rows.clone()
    flipped.view(INT[dtype])[0, 7] ^= 1                      # one NaN payload bit: a different digest
    assert rows_sha256(flipped)[0] != want[0] and rows_sha256(flipped)[1] == want[1]


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("dtype", DTYPES)
def test_non_contiguous_sliced_and_offset_tensors(dtype):
    big = synthetic_rows(40, 128, dtype, kind="random_bits", seed=9)
    cases = {
        "offset_rows": big[5:13],                                     # storage offset, contiguous rows
        "column_slice": big[3:9, 7:71],                               # non-contiguous rows (stride != width)
        "transposed": big[:16, :16].t(),                              # non-contiguous view
        "strided": big[::3, ::2],
        "expanded": big[0:1].expand(4, 128),                          # zero stride
        "3d": big[:24].reshape(4, 6, 128),                            # first dim indexes rows of a 3-D tensor
    }
    for name, t in cases.items():
        assert rows_sha256(t) == [reference_tensor_sha256(r) for r in t], name
    for width in (1, 3, 4095 // (4 if dtype == "float32" else 2)):   # different row lengths
        t = synthetic_rows(3, width, dtype, seed=width)
        assert rows_sha256(t) == [reference_tensor_sha256(r) for r in t]
    assert rows_sha256(list(big[:3])) == [reference_tensor_sha256(r) for r in big[:3]]
    assert rows_sha256(big[:0]) == []


@pytest.mark.usefixtures("needs_torch")
def test_batched_hashing_never_reuses_a_digest_across_mutation():
    rows = synthetic_rows(4, 64, "bfloat16", seed=2)
    before = rows_sha256(rows)
    rows.view(torch.int16)[2, 0] ^= 1
    after = rows_sha256(rows)
    assert after[2] != before[2] and after[:2] == before[:2] and after[3] == before[3]


class _CorruptingTransfer(TransferEngine):
    """A transfer whose destination differs from the source by one bit (destination corruption)."""

    name = "corrupting"

    def submit(self, buffer):
        from concurrent.futures import Future
        out = _copy_rows(buffer)
        out.view(torch.int16)[1, 3] ^= 1
        f = Future()
        f.set_result(out)
        return TransferHandle(f)


@pytest.mark.usefixtures("needs_torch")
def test_destination_corruption_and_source_mutation_are_detected():
    pool = BufferPool(max_bytes=1 << 20, max_buffers=4)
    rows = synthetic_rows(3, 64, "bfloat16", seed=4)
    shas = [tensor_sha256(r) for r in rows]
    buf = pool.reserve(rows.numel() * 2)
    buf.own_sources([((i,), rows[i], shas[i]) for i in range(3)])
    buf.begin_transfer(_CorruptingTransfer())
    with pytest.raises(TransferIntegrityError):
        buf.complete_transfer()                              # independently hashed destination, never the source
    assert buf.state == "quarantined"
    buf2 = pool.reserve(rows.numel() * 2)
    src = rows.clone()
    buf2.own_sources([((i,), src[i], shas[i]) for i in range(3)])
    src[0, 0] = 123.0                                        # the source was mutated after its staging digest
    buf2.begin_transfer(SynchronousTransfer())
    with pytest.raises(TransferIntegrityError):
        buf2.complete_transfer()
    buf3 = pool.reserve(64)
    buf3.own_sources([((0,), rows[0], shas[0])])
    with pytest.raises(BufferLifecycleError):
        buf3.read()                                          # ownership: no read before a verified transfer


# -- group record validation (P1-D2, section 6) ---------------------------------------------------------------------

@pytest.fixture
def group(needs_torch, tmp_path):
    store = new_store(tmp_path / "st")
    jobs, pool, _ = verified_jobs(4)
    enc = native_encoding("bfloat16")
    w = BlockWriter(store, lambda d: enc, sync_mode="group_commit", group_blocks=4, group_logical_bytes=1 << 20,
                    pool=pool, on_done=lambda j: j.buffer.release())
    for j in jobs:
        w.submit(j)
    w.close()
    sid = store.published_shards()[0]
    path = next(store.journal_dir(sid).glob("group-*.json"))
    return json.loads(path.read_bytes())


def _resign(d):
    for r in d["records"]:
        r["commit_id"] = commit_id_of(r)
    d["group_id"] = group_id_of(d)
    return d


def _mutations():
    def drop_member(d):
        d["records"].pop(1)

    def overlap(d):
        d["records"][2]["block"]["locator"]["offset"] -= 8

    def duplicate_block(d):
        d["records"][1] = json.loads(json.dumps(d["records"][0]))
        d["records"][1]["sequence"] = 1

    def duplicate_coordinate(d):
        d["records"][1]["block"]["positions"] = d["records"][0]["block"]["positions"]

    def wrong_logical_total(d):
        d["logical_nbytes"] += 1

    def over_logical_bound(d):
        d["commitment"]["max_logical_bytes"] = 1024

    def over_physical_bound(d):
        d["commitment"]["max_physical_bytes"] = 2048

    def over_count_bound(d):
        d["commitment"]["max_blocks"] = 3

    def foreign_shard(d):
        d["records"][3]["shard_id"] = "shard_" + "f" * 32

    def wrong_transaction(d):
        d["storage_transaction_id"] = d["shard_id"] + "/group-00000000-00000009.json"

    def payload_end(d):
        d["payload_end"] += 1

    def lossy_encoding(d):
        d["records"][0]["encoding"]["conversion"] = "numeric_cast"
    return [drop_member, overlap, duplicate_block, duplicate_coordinate, wrong_logical_total, over_logical_bound,
            over_physical_bound, over_count_bound, foreign_shard, wrong_transaction, payload_end, lossy_encoding]


@pytest.mark.parametrize("mutate", _mutations(), ids=lambda f: f.__name__)
def test_invalid_group_inventories_are_refused(group, mutate):
    GroupCommitRecord.model_validate(group)                  # the original is valid
    bad = json.loads(json.dumps(group))
    mutate(bad)
    with pytest.raises(ValueError):
        GroupCommitRecord.model_validate(_resign(bad))


def test_group_identity_must_be_derived_from_content(group):
    bad = json.loads(json.dumps(group))
    bad["records"][0]["source_forwards"] = [0, 1]
    bad["records"][0]["commit_id"] = commit_id_of(bad["records"][0])   # constituent re-signed, group id NOT updated
    with pytest.raises(ValueError, match="group_id"):
        GroupCommitRecord.model_validate(bad)


# -- O2: lookup maps ---------------------------------------------------------------------------------------------------

class _Manifest:
    def __init__(self, blocks):
        self.shard_id, self.blocks = "shard_" + "a" * 32, blocks


class _E:
    def __init__(self, bid):
        self.block_id = bid


def test_lookup_map_refuses_duplicate_block_ids():
    assert set(manifest_lookup(_Manifest([_E("x"), _E("y")]))) == {"x", "y"}
    with pytest.raises(ActivationStoreError, match="listed twice"):
        manifest_lookup(_Manifest([_E("x"), _E("y"), _E("x")]))


@pytest.mark.usefixtures("needs_models")
def test_published_block_checks_still_reject_every_mismatch(tmp_path):
    store = new_store(tmp_path / "st")
    _run, _sink, _ms, recs = stored_run(store)
    from selfcorr.activations.store.reader import ActivationReader
    idx = ActivationReader(store)._resolve(recs[0].capture_manifest_id)[1]
    blocks = list(idx.blocks)
    assert check_blocks_published(store, blocks)
    b = blocks[0]
    loc = dict(b.locator)
    for change in ({"offset": loc["offset"] + 1}, {"length": loc["length"] + 1}, {"physical_sha256": "0" * 64}):
        bad = b.model_copy(update={"locator": {**loc, **change}})
        with pytest.raises(ActivationStoreError, match="not listed"):
            check_blocks_published(store, [bad])
    with pytest.raises(ActivationStoreError, match="not listed"):
        check_blocks_published(store, [b.model_copy(update={"block_id": "ablk_" + "0" * 24})])
    other = next(x for x in blocks if x.shard_id != b.shard_id) if len({x.shard_id for x in blocks}) > 1 else None
    if other is not None:
        with pytest.raises(ActivationStoreError, match="not listed"):
            check_blocks_published(store, [b.model_copy(update={"shard_id": other.shard_id})])
    with pytest.raises(ActivationStoreError):
        check_blocks_published(store, [b.model_copy(update={"shard_id": "shard_" + "e" * 32})])


# -- O3: incremental reaping -------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_numpy")
def test_reap_cursor_never_skips_an_unfinished_job(tmp_path):
    from selfcorr.activations.store.writer import BlockJob
    from selfcorr.contracts.positions import PositionSet
    from selfcorr.testing.storage_fixtures import capture_config, storage_sink

    store = new_store(tmp_path / "st")
    sink = storage_sink(store, capture_config())
    att = "att_" + "1" * 24

    def job(i, status):
        return BlockJob(job_id=f"j{i}", session_id="s", attempt_id=att, capture_manifest_id="cap_" + "1" * 24,
                        trace_id="rtrace_" + "1" * 24, layer=0, positions=PositionSet.span(2 * i, 2 * i + 2),
                        source_forwards=[0], buffer=None, logical_dtype="bfloat16", hidden_size=4,
                        logical_sha256="", status=status, row_sha256=["ab" * 32, "cd" * 32])
    jobs = [job(i, "queued") for i in range(4)]
    sink._jobs[att] = jobs
    sink._active[att] = None
    sink._job_index.update({j.job_id: j for j in jobs})
    jobs[2].status = "durable"                               # completes out of submission order
    sink._reap(None, None)
    assert sink._cursor[att] == 0 and not jobs[2].digested   # digests are fed in order: nothing skipped
    jobs[0].status = "durable"
    sink._reap(None, None)
    assert sink._cursor[att] == 1 and jobs[0].digested
    jobs[1].status = "uncertain"                             # terminal, never a failure, never digested
    jobs[3].status = "durable"
    sink._reap(None, None)
    assert sink._cursor[att] == 4 and jobs[2].digested and jobs[3].digested and not jobs[1].digested
    assert att not in sink._active and not sink._inflight_transfers()
    assert sink._jobs_by_id("j3") == [jobs[3]] and sink._jobs_by_id("nope") == [] and sink._jobs_by_id(None) == []
    assert sink._digests[(att, 0)].rows == 6
    sink.release()


# -- O4: digests of the published bytes ---------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_models")
def test_published_digest_is_the_digest_of_the_published_bytes(tmp_path):
    store = new_store(tmp_path / "st")
    _run, _sink, _ms, recs = stored_run(store)
    rec = recs[0]
    from selfcorr.activations.store.reader import ActivationReader
    idx = ActivationReader(store)._resolve(rec.capture_manifest_id)[1]
    rpath, ipath = store.record_path(rec.capture_manifest_id), store.index_path(idx.index_id)
    assert store.publish_record(rec) == hashlib.sha256(rpath.read_bytes()).hexdigest()       # idempotent re-publish
    assert store.publish_index(idx) == hashlib.sha256(ipath.read_bytes()).hexdigest()
    assert store.read_record(rec.capture_manifest_id)[1] == hashlib.sha256(rpath.read_bytes()).hexdigest()
    before = rpath.read_bytes()
    with pytest.raises(PublicationConflict):
        store.publish_record(rec.model_copy(update={"details": {**rec.details, "x": 1}}))
    assert rpath.read_bytes() == before


@pytest.mark.usefixtures("needs_models")
def test_serialization_happens_once_per_publication(tmp_path, monkeypatch):
    from selfcorr.activations.store import backend

    store = new_store(tmp_path / "st")
    _run, _sink, _ms, recs = stored_run(store)
    calls = {"n": 0}
    orig = backend._json_bytes

    def counted(data):
        calls["n"] += 1
        return orig(data)
    monkeypatch.setattr(backend, "_json_bytes", counted)
    store.publish_record(recs[0])
    assert calls["n"] == 1                                   # M5 serialized twice (publication + digest)
