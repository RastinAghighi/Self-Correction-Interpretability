"""M5 group H: integrity fault injection (corrupted, truncated, missing, misplaced, duplicate and overlapping data)
and the minimal verified readers (explicit statuses, partial reads, windows, never zero-filled)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.store import CorruptActivationData, PublicationConflict
from selfcorr.activations.store.artifact import load_block, reconcile_blocks
from selfcorr.activations.store.reader import ActivationReader, ArtifactUnavailable
from selfcorr.activations.store.recovery import recover_store
from selfcorr.activations.capture import CaptureConfig
from selfcorr.testing.capture_fixtures import tiny
from selfcorr.testing.generation_fixtures import capture_policy
from selfcorr.testing.storage_fixtures import new_store, storage_config, stored_run


@pytest.fixture()
def stored(tmp_path):
    store = new_store(tmp_path / "st")
    run, sink, ms, recs = stored_run(store, scfg=storage_config(block_rows=3, shard_max_bytes=1 << 20))
    return store, run, ms, recs


def _index(store, rec):
    return store.read_index(rec.index_id)[0]


def _flip(path, offset):
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))


def test_corrupted_block_is_detected_per_block_and_never_returned(stored):
    store, _run, _ms, recs = stored
    rec = recs[0]
    idx = _index(store, rec)
    victim = idx.blocks[1]
    record_bytes = store.record_path(rec.capture_manifest_id).read_bytes()
    _flip(store.shard_path(victim.shard_id), victim.locator["offset"] + 1)
    with pytest.raises(CorruptActivationData, match="physical checksum"):
        ActivationReader(store, strict=True).read(rec.capture_manifest_id, victim.layer,
                                                  victim.positions.iter_positions())
    res = ActivationReader(store).read(rec.capture_manifest_id, victim.layer,
                                       rec.layers[victim.layer].stored.iter_positions())
    bad = set(victim.positions.iter_positions())
    assert {p for p, s in res.status.items() if s == "corrupt"} == bad and not bad & set(res.rows)
    assert all(res.status[p] == "available" for p in res.positions if p not in bad)
    with pytest.raises(Exception):
        res.stack()                                          # never zero-filled
    # expected checksums are authoritative: nothing recomputes or "repairs" them from the corrupted bytes
    recover_store(store)
    assert store.record_path(rec.capture_manifest_id).read_bytes() == record_bytes
    assert _index(store, rec).blocks[1].sha256 == victim.sha256


def test_truncated_and_missing_shards_fail_closed(stored):
    store, _run, _ms, recs = stored
    rec = recs[0]
    idx = _index(store, rec)
    last = max(idx.blocks, key=lambda b: b.locator["offset"])
    path = store.shard_path(last.shard_id)
    path.write_bytes(path.read_bytes()[:last.locator["offset"] + 2])
    with pytest.raises(CorruptActivationData, match="exceeds|truncated"):
        ActivationReader(store, strict=True).read(rec.capture_manifest_id, last.layer, last.positions.iter_positions())
    path.unlink()
    with pytest.raises(CorruptActivationData, match="missing"):
        ActivationReader(store, strict=True).read(rec.capture_manifest_id, last.layer, last.positions.iter_positions())


def test_misplaced_block_and_tampered_index_are_detected(stored):
    store, _run, _ms, recs = stored
    rec = recs[0]
    idx = _index(store, rec)
    a, b = idx.blocks[0], idx.blocks[1]
    misplaced = a.model_copy(update={"locator": dict(a.locator, offset=b.locator["offset"])})
    with pytest.raises(CorruptActivationData):
        load_block(store, misplaced, idx.encoding, idx.hidden_size)
    p = store.index_path(rec.index_id)
    data = json.loads(p.read_text(encoding="utf-8"))
    data["blocks"][0]["locator"]["offset"] = b.locator["offset"]
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(Exception, match="digest|index"):
        ActivationReader(store).read(rec.capture_manifest_id, a.layer, [0])


def test_duplicate_blocks_deduplicate_and_overlaps_conflict(stored):
    store, _run, _ms, recs = stored
    idx = _index(store, recs[0])
    a, b = idx.blocks[0], idx.blocks[1]
    assert reconcile_blocks([a, a, b]) == reconcile_blocks([a, b])
    overlap = b.model_copy(update={"block_id": "ablk_" + "e" * 24, "positions": a.positions})
    with pytest.raises(PublicationConflict):
        reconcile_blocks([a, overlap])


def test_partial_reads_touch_only_the_needed_blocks(stored):
    store, run, _ms, recs = stored
    rec = recs[0]
    reader = ActivationReader(store, strict=True)
    one = reader.read(rec.capture_manifest_id, 2, [4])
    assert one.blocks_read == 1 and list(one.rows) == [4]
    assert one.bytes_read < sum(int(b.locator["length"]) for b in _index(store, rec).blocks)
    v = run.outcome(0).capture.vector(2, 4)
    assert torch.equal(one.rows[4], v)


def test_reader_statuses_windows_and_metadata(tmp_path):
    model, tok = tiny()
    pol = capture_policy("fixed_interval", scope="prompt_and_generated_processed", interval_tokens=2)
    cfg = CaptureConfig(policy=pol)
    store = new_store(tmp_path / "st")
    run, sink, ms, recs = stored_run(store, model=model, tok=tok, cfg=cfg, eos=[10 ** 6], cap=5)
    m, rec = ms[0], recs[0]
    reader = ActivationReader(store)
    meta = reader.metadata(m.capture_manifest_id)
    assert meta["storage_status"] == "complete" and meta["logical_dtype"] == m.captured_dtype
    P, n = m.prompt_token_count, m.processed_generated_tokens
    res = reader.read(m.capture_manifest_id, 1, range(0, P + n + 2), manifest=m)
    assert res.status[0] == "available" and res.status[1] == "not_selected"
    assert res.status[P + n] == "not_processed" and res.status[P + n + 1] == "not_processed"
    assert reader.read(m.capture_manifest_id, 1, [1]).status[1] == "not_captured"   # unknown without the manifest
    win = reader.read_window(m.capture_manifest_id, 0, 4, layers=[0, 3])
    assert set(win) == {0, 3} and all(r.capture_manifest_id == m.capture_manifest_id for r in win.values())
    full = reader.read_layer(m.capture_manifest_id, 0, verify_digest=True)
    assert full.positions == list(rec.layers[0].stored.iter_positions())
    assert reader.coverage(m.capture_manifest_id)[0]["stored"] == rec.layers[0].stored
    for name, (lo, hi) in rec.views.items():
        out = reader.read(m.capture_manifest_id, 0, [lo, hi], view=name)
        assert out.status[hi] == "outside_view"
    with pytest.raises(ArtifactUnavailable):
        reader.read("cap_" + "0" * 24, 0, [0])
    other = recs[1]
    with pytest.raises(Exception):                         # a manifest of another trace is refused
        reader.read(m.capture_manifest_id, 0, [0], manifest=ms[1])
    assert other.capture_manifest_id != m.capture_manifest_id
