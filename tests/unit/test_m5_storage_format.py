"""M5 groups A-B: lossless native-bit encoding, blocked/sharded layout, logical identity and record contracts."""

from __future__ import annotations

from importlib.util import find_spec

import pytest
from pydantic import ValidationError

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.activations.store.encoding import (UnsupportedEncoding, bits_equal, bytes_to_tensor, check_encoding,
                                                 decode, encode, native_encoding, sha256, tensor_to_bytes)
from selfcorr.activations.store.writer import BlockJob, BlockWriter
from selfcorr.activations.store.transfer import BufferPool, SynchronousTransfer
from selfcorr.contracts.activation_storage import (ActivationStorageRecord, BlockLocator, ShardBlockEntry,
                                                   ShardManifest, StorageFailureRecord, block_id,
                                                   storage_failure_problems)
from selfcorr.contracts.capture import LayerPositions, StoredEncoding
from selfcorr.contracts.positions import PositionSet
from selfcorr.testing.storage_fixtures import new_store, synthetic_rows

CODECS = [None, "zlib:1", "zlib:9", "lzma:1", "shuffle-zlib:6"]
KINDS = ["normal", "random_bits", "repeated", "correlated", "specials"]


# -- A: exact native bits ----------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("codec", CODECS)
def test_bitwise_round_trip_every_dtype_codec_and_distribution(dtype, kind, codec):
    rows = synthetic_rows(7, 33, dtype, kind=kind, seed=3)
    for container in ("native", "bits"):
        enc = native_encoding(dtype, container=container, codec=codec)
        assert enc.preserves_native_bits and enc.logical_dtype == dtype
        logical = tensor_to_bytes(rows, dtype)
        physical = encode(logical, enc)
        back = bytes_to_tensor(decode(physical, enc, len(logical)), dtype, tuple(rows.shape))
        assert back.dtype == rows.dtype and bits_equal(back, rows)        # NaN payloads, -0.0, subnormals included
        assert sha256(tensor_to_bytes(back, dtype)) == sha256(logical)


@pytest.mark.usefixtures("needs_torch")
def test_bf16_bits_are_not_converted_through_float32():
    rows = synthetic_rows(4, 16, "bfloat16", kind="random_bits", seed=1)
    logical = tensor_to_bytes(rows, "bfloat16")
    assert len(logical) == 4 * 16 * 2                                    # 2 bytes per element: no widening
    assert logical == rows.contiguous().view(torch.uint16).numpy().astype("<u2").tobytes()


@pytest.mark.usefixtures("needs_torch")
def test_lossy_or_converting_encodings_are_refused():
    with pytest.raises(UnsupportedEncoding):
        check_encoding(StoredEncoding(logical_dtype="bfloat16", container_dtype="float16", conversion="numeric_cast"))
    with pytest.raises((UnsupportedEncoding, ValidationError)):
        native_encoding("bfloat16", codec="zstd:3")                    # unavailable codec: never silently replaced
    with pytest.raises((UnsupportedEncoding, ValidationError)):
        native_encoding("int8")
    with pytest.raises(UnsupportedEncoding):
        tensor_to_bytes(torch.zeros(2, 2, dtype=torch.float32), "bfloat16")   # dtype mismatch: no cast


@pytest.mark.usefixtures("needs_torch")
def test_corrupted_or_short_physical_bytes_fail_decode():
    enc = native_encoding("float16", codec="zlib:6")
    logical = tensor_to_bytes(synthetic_rows(3, 8, "float16"), "float16")
    physical = bytearray(encode(logical, enc))
    physical[len(physical) // 2] ^= 0xFF
    with pytest.raises(Exception):
        out = decode(bytes(physical), enc, len(logical))
        assert sha256(out) == sha256(logical)
    with pytest.raises(Exception):
        decode(encode(logical, native_encoding("float16")), native_encoding("float16"), len(logical) + 2)


# -- B: layout and logical identity --------------------------------------------------------------------------------------

def test_logical_block_id_is_independent_of_location_and_codec():
    ps = PositionSet.of([3, 4, 9, 10, 11])
    a = block_id("cap_" + "a" * 24, "att_" + "0" * 24, 2, ps, "bfloat16", 64, "f" * 64)
    assert a == block_id("cap_" + "a" * 24, "att_" + "0" * 24, 2, PositionSet.of([3, 4, 9, 10, 11]), "bfloat16", 64,
                         "f" * 64)
    assert a != block_id("cap_" + "a" * 24, "att_" + "0" * 24, 2, PositionSet.of([3, 4, 9, 10]), "bfloat16", 64,
                         "f" * 64)
    assert a != block_id("cap_" + "a" * 24, "att_" + "0" * 24, 3, ps, "bfloat16", 64, "f" * 64)


def _entry(off, length, i=0):
    return ShardBlockEntry(block_id=f"ablk_{i:024x}", commit_id="abcmt_" + f"{i:024x}", offset=off, length=length,
                           physical_sha256="0" * 64)


def test_shard_manifest_rejects_overlap_duplicates_and_out_of_bounds():
    base = dict(store_id="astore_" + "0" * 32, shard_id="shard_" + "1" * 32, sha256="0" * 64)
    ShardManifest(size_bytes=20, blocks=[_entry(0, 10, 0), _entry(10, 10, 1)], **base)
    with pytest.raises(ValidationError):
        ShardManifest(size_bytes=20, blocks=[_entry(0, 12, 0), _entry(10, 10, 1)], **base)      # overlapping
    with pytest.raises(ValidationError):
        ShardManifest(size_bytes=20, blocks=[_entry(0, 10, 0), _entry(10, 10, 0)], **base)      # duplicate block
    with pytest.raises(ValidationError):
        ShardManifest(size_bytes=15, blocks=[_entry(0, 10, 0), _entry(10, 10, 1)], **base)      # past the end


def _job(store, rows, positions, layer=0, attempt="att_" + "0" * 24, session="s1"):
    pool = BufferPool(max_bytes=1 << 20, max_buffers=4)
    buf = pool.reserve(rows.numel() * rows.element_size())
    from selfcorr.activations.capture import tensor_sha256

    buf.own_sources([((session, attempt, "natural", layer, p), r.clone(), tensor_sha256(r))
                     for p, r in zip(positions, rows)])
    buf.begin_transfer(SynchronousTransfer())
    buf.complete_transfer()
    return BlockJob(job_id=f"j{layer}-{positions[0]}", session_id=session, attempt_id=attempt,
                    capture_manifest_id="cap_" + "c" * 24, trace_id="rtrace_" + "d" * 24, layer=layer,
                    positions=PositionSet.of(positions), source_forwards=[0], buffer=buf,
                    logical_dtype=str(rows.dtype).replace("torch.", ""), hidden_size=rows.shape[1],
                    logical_sha256="")


@pytest.mark.usefixtures("needs_torch")
def test_sparse_blocks_shard_rotation_and_multi_trace_shards(tmp_path):
    store = new_store(tmp_path / "st")
    w = BlockWriter(store, lambda d: native_encoding(d), shard_max_bytes=150)
    rows = synthetic_rows(6, 16, "bfloat16")
    jobs = [_job(store, rows[:3], [0, 5, 9]), _job(store, rows[3:], [12, 13, 20]),
            _job(store, rows[:2], [1, 2], attempt="att_" + "1" * 24)]
    for j in jobs:
        w.submit(j)
    w.finish_session("s1")
    assert all(j.status == "durable" for j in jobs)
    shards = store.published_shards()
    assert len(shards) >= 2                                    # bounded shards: rotation at shard_max_bytes
    seen = {}
    for sid in shards:
        m = store.shard_manifest(sid)
        for e in m.blocks:
            seen[e.block_id] = sid
    assert {j.block.block_id for j in jobs} == set(seen)       # a shard may hold blocks of several traces
    assert list(jobs[0].block.positions.iter_positions()) == [0, 5, 9]          # sparse positions in one block
    assert BlockLocator.model_validate(jobs[0].block.locator).logical_nbytes == 3 * 16 * 2


# -- record contract -----------------------------------------------------------------------------------------------------

def _failure(**over):
    data = dict(classification="storage_io", reason="disk_full", operation="write", operation_id="job1",
                source_forwards=[1], affected=[LayerPositions(layer=0, positions=PositionSet.of([4]))],
                detection={"stage": "after_forward", "session_id": "s", "forward_index": 3},
                component_disabled="storage", isolated_from_generation=True)
    data.update(over)
    return StorageFailureRecord(**data)


def test_storage_failure_provenance_is_checked():
    f = _failure()
    assert storage_failure_problems(f, prompt_tokens=4) == []            # P=4: position 4 -> forward 1
    late = _failure(detection={"stage": "after_forward", "forward_index": 0})
    assert any("before forward" in x for x in storage_failure_problems(late, prompt_tokens=4))
    wrong = _failure(source_forwards=[2])
    assert any("differ" in x for x in storage_failure_problems(wrong, prompt_tokens=4))
    early = _failure(disabled_scope=[LayerPositions(layer=0, positions=PositionSet.of([5]))])
    assert any("precede" in x for x in storage_failure_problems(early, prompt_tokens=4))
    with pytest.raises(ValidationError):
        _failure(classification="unclassified")                          # never isolated
    with pytest.raises(ValidationError):
        _failure(source_forwards=[])                                     # affected names its forwards


@pytest.mark.usefixtures("needs_models")
def test_record_rejects_false_completeness_and_unattributed_loss(tmp_path):
    from selfcorr.testing.storage_fixtures import stored_run

    store = new_store(tmp_path / "st")
    _run, _sink, _ms, recs = stored_run(store)
    rec = recs[0]
    assert rec.storage_status == "complete"
    data = rec.to_dict()
    # claim a stored coordinate that has no block
    bad = dict(data)
    bad["layers"] = [dict(x) for x in data["layers"]]
    bad["layers"][0]["captured"] = PositionSet.of(list(PositionSet.model_validate(
        bad["layers"][0]["captured"]).iter_positions()) + [99]).model_dump(mode="json")
    with pytest.raises(Exception):
        ActivationStorageRecord.from_dict(bad)                            # unattributed captured-but-unstored
    tampered = dict(data, storage_status="partial")
    with pytest.raises(Exception):
        ActivationStorageRecord.from_dict(tampered)
