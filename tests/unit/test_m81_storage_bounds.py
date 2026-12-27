"""M8.1 C5: conservative physical storage bounds, one definition, no understatement (D-350)."""

from __future__ import annotations

import random

import pytest

from selfcorr.activations.store.encoding import encode, encoded_size_bound, native_encoding
from selfcorr.activations.store.sink import CaptureStorageConfig
from selfcorr.errors import ConfigError
from selfcorr.validation import preflight as P

DIMS = P.ModelDims(layers=2, hidden_size=16, dtype="float16")
WORK = P.Workload(questions=3, max_prompt_tokens=5, max_new_tokens=20, max_attempts=2, batch_size=1, capture_prompt=False)
REST = dict(outstanding_reservations=0, pending_bytes=0, writer_buffer_bytes=0, publication_temp_bytes=0,
            verification_temp_bytes=0)
CODECS = [*(f"{n}:{i}" for n in ("zlib", "shuffle-zlib") for i in range(1, 10)), *(f"lzma:{i}" for i in range(10))]
SIZES = (0, 1, 2, 12, 96, 1000, 4096, 65_536, 300_002)


def noise(n):
    return random.Random(n).randbytes(n)


@pytest.mark.parametrize("codec", [None, *CODECS])
def test_no_codec_exceeds_its_block_bound(codec):
    if codec and codec.startswith("shuffle"):
        pytest.importorskip("numpy", reason="byte shuffling needs numpy")
    enc = native_encoding("float16", codec=codec)
    for n in SIZES:
        n -= n % 2
        for data in (noise(n), bytes(n)) if n < 100_000 else (noise(n),):
            assert len(encode(data, enc)) <= encoded_size_bound(n, codec), (codec, n)
        # close to the real overhead, not an arbitrary margin
        assert encoded_size_bound(n, codec) <= n + n // 1000 + 300


def test_incompressible_data_really_grows():
    data = noise(12)
    size = len(encode(data, native_encoding("float16", codec="zlib:6")))
    assert size > 12 and encoded_size_bound(12, "zlib:6") >= size and encoded_size_bound(12, None) == 12
    with pytest.raises(Exception):
        encoded_size_bound(12, "zstd:3")


def test_block_overhead_is_counted_for_every_possible_split():
    cfg = CaptureStorageConfig(block_rows=8, codec="zlib:6")
    b = lambda n: encoded_size_bound(n, "zlib:6")                                                    # noqa: E731
    # 20 rows of 32 bytes: normally 8+8+4 rows, at worst (backpressure) 20 one-row blocks
    assert cfg.encoded_rows_bound(20, 32) == max(2 * b(256) + b(128), 20 * b(32)) == 20 * b(32)
    real = sum(len(encode(noise(32), native_encoding("float16", codec="zlib:6"))) for _ in range(20))
    assert 640 < real <= cfg.encoded_rows_bound(20, 32)
    assert CaptureStorageConfig(block_rows=8).encoded_rows_bound(20, 32) == 640


def test_a_missing_bound_is_unknown_and_never_fits():
    kw = dict(copies=1, free_bytes=10 ** 9, **REST)
    a = P.storage_preflight(WORK, DIMS, metadata_bytes_per_question=0, **kw)
    assert a.fits is None and a.unknown == ["encoding overhead"]
    b = P.storage_preflight(WORK, DIMS, storage=CaptureStorageConfig(), **kw)
    assert b.fits is None and b.unknown == ["metadata and indexes"]
    for miss in ({}, {"storage": CaptureStorageConfig()}, {"metadata_bytes_per_question": 1}):
        with pytest.raises(ConfigError, match="not established"):
            P.plan_limits(WORK, DIMS, copies=1, gpu_seconds=0, **miss)


@pytest.mark.parametrize("codec", [None, "zlib:6", "shuffle-zlib:1", "lzma:0"])
@pytest.mark.parametrize("copies", [1, 3])
def test_preflight_plan_limit_and_admission_state_the_same_durable_bytes(codec, copies):
    cfg = CaptureStorageConfig(block_rows=8, codec=codec)
    e = P.storage_preflight(WORK, DIMS, copies=copies, storage=cfg, metadata_bytes_per_question=500, free_bytes=10 ** 9,
                            **REST)
    tokens = WORK.captured_tokens_bound
    one = 2 * 2 * max(tokens // 8 * encoded_size_bound(256, codec) + (encoded_size_bound(tokens % 8 * 32, codec)
                                                                    if tokens % 8 else 0),
                      tokens * encoded_size_bound(32, codec)) + 500                 # attempts x layers x rows, by hand
    assert e.total("durable") == 3 * copies * one and e.fits
    lim = P.plan_limits(WORK, DIMS, copies=copies, gpu_seconds=0, storage=cfg, metadata_bytes_per_question=500)
    assert lim.storage_bytes == e.total("durable")
    q = P.question_storage(tokens=tokens, layers=2, row_bytes=32, attempts=2, copies=copies, storage=cfg,
                           metadata_bytes=500)
    assert q.total * 3 == lim.storage_bytes


def test_durable_outstanding_temporary_and_existing_data_stay_apart():
    kw = {**REST, "outstanding_reservations": 7, "pending_bytes": 1, "publication_temp_bytes": 50,
          "verification_temp_bytes": 40, "writer_buffer_bytes": 2}
    e = P.storage_preflight(WORK, DIMS, copies=1, storage=CaptureStorageConfig(), metadata_bytes_per_question=0,
                            free_bytes=10 ** 9, existing_bytes=10 ** 12, protected_bytes=5, **kw)
    assert (e.total("outstanding"), e.total("temporary")) == (8, 92)
    assert e.known_total == e.total("durable") + 100                         # existing data is not needed again
    lim = P.plan_limits(WORK, DIMS, copies=1, gpu_seconds=0, storage=CaptureStorageConfig(), metadata_bytes_per_question=0)
    assert lim.storage_bytes == e.total("durable")                           # temporary space is no allowance


def test_temporary_space_of_a_configuration():
    assert CaptureStorageConfig(shard_max_bytes=1 << 20).temporary_bytes_bound == 1 << 20
    c = CaptureStorageConfig.provisional_offline()
    assert c.temporary_bytes_bound == c.shard_max_bytes + c.effective_group_physical_bytes
