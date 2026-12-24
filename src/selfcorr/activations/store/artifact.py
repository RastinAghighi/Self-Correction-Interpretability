"""Trace-level artifact construction: block reconciliation, ActivationIndex and ActivationStorageRecord (M5-D5,
M5-D7; D-224, D-226, D-230).

Publication order (each step exclusive and immutable): block bytes (fsynced) -> block commit record -> shard data ->
shard manifest -> :class:`~selfcorr.contracts.capture.ActivationIndex` -> :class:`ActivationStorageRecord`. Only the
last makes the artifact visible to ordinary readers, and it is published only after every referenced shard and the
index exist. Blocks are reconciled before anything is published: duplicate identical blocks are deduplicated (same
logical id = same logical content), overlapping different blocks are a conflict (refused, evidence preserved), and
every block must be listed by its published shard manifest at the exact byte range and physical checksum.

Layer content digest (representation-independent): SHA-256 over the concatenated 32-byte SHA-256 digests of each
stored row's native little-endian bytes, in ascending logical position. It does not depend on block boundaries,
shards, codec or container, so a lossless copy or repack must reproduce it exactly.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Optional

from ...contracts.activation_storage import (BLOCK_FORMAT, ActivationStorageRecord, BlockLocator,
                                             CaptureEvidenceRef, StorageFailureRecord, StorageRepresentation,
                                             StoredLayer, UnstoredScope, logical_content_sha256, shard_provider_ref,
                                             storage_record_id)
from ...contracts.capture import ActivationBlock, ActivationIndex, ShardRef, StoredEncoding, activation_index_id
from ...contracts.common import RecordProvenance
from ...contracts.positions import PositionSet
from .backend import ActivationStoreError, CorruptActivationData, LocalActivationStore, PublicationConflict
from .encoding import ELEMENT_BYTES, bytes_to_tensor, decode, sha256, tensor_to_bytes


class LayerDigest:
    """Incremental layer content digest (rows must be fed in ascending position order)."""

    def __init__(self):
        self._h = hashlib.sha256()
        self.rows = 0
        self.last = -1

    def add(self, position: int, row_sha256_hex: str) -> None:
        if position <= self.last:
            raise ActivationStoreError(f"layer digest rows out of order ({position} after {self.last})")
        self.last = position
        self._h.update(bytes.fromhex(row_sha256_hex))
        self.rows += 1

    def hexdigest(self) -> Optional[str]:
        return self._h.hexdigest() if self.rows else None


def row_sha256s(rows) -> list[str]:
    from ..capture import rows_sha256

    return rows_sha256(rows)


def load_block(store: LocalActivationStore, block: ActivationBlock, encoding: StoredEncoding, hidden_size: int, *,
               shard_size: Optional[int] = None):
    """Read ONE block and verify it independently: byte range inside the shard, physical checksum, lossless decode,
    logical length and checksum, shape. Raises :class:`CorruptActivationData` (never returns unverified data)."""
    loc = BlockLocator.model_validate(block.locator)
    if block.sha256 is None:
        raise CorruptActivationData(f"block {block.block_id} has no authoritative logical checksum")
    width = ELEMENT_BYTES[encoding.logical_dtype]
    if loc.logical_nbytes != block.positions.count * hidden_size * width or block.shape != [block.positions.count,
                                                                                         hidden_size]:
        raise CorruptActivationData(f"block {block.block_id}: shape/length do not match {block.positions.count} rows "
                                    f"x {hidden_size} {encoding.logical_dtype}")
    physical = store.read_range(block.shard_id, loc.offset, loc.length, size_bytes=shard_size)
    if sha256(physical) != loc.physical_sha256:
        raise CorruptActivationData(f"block {block.block_id}: physical checksum mismatch (corrupted encoded bytes)")
    try:
        logical = decode(physical, encoding, loc.logical_nbytes)
    except Exception as exc:  # noqa: BLE001 - any decode problem is corruption of this block
        raise CorruptActivationData(f"block {block.block_id}: {exc}") from None
    if sha256(logical) != block.sha256:
        raise CorruptActivationData(f"block {block.block_id}: logical checksum mismatch")
    return bytes_to_tensor(logical, encoding.logical_dtype, (block.positions.count, hidden_size))


def reconcile_blocks(blocks: Iterable[ActivationBlock]) -> list[ActivationBlock]:
    """Deduplicate identical logical blocks; refuse overlapping different blocks and interleaved block layouts."""
    by_id: dict[str, ActivationBlock] = {}
    for b in blocks:
        prev = by_id.get(b.block_id)
        if prev is None:
            by_id[b.block_id] = b
    out = sorted(by_id.values(), key=lambda b: (b.layer, b.positions.ranges[0][0]))
    seen: dict[int, PositionSet] = {}
    last_max: dict[int, int] = {}
    for b in out:
        cov = seen.get(b.layer, PositionSet.empty())
        if not cov.isdisjoint(b.positions):
            raise PublicationConflict(f"layer {b.layer}: two different blocks claim the same coordinates "
                                      f"({b.block_id}); conflicting evidence is preserved, nothing is chosen")
        if b.positions.ranges[0][0] <= last_max.get(b.layer, -1):
            raise ActivationStoreError(f"layer {b.layer}: interleaved block layout is not supported")
        seen[b.layer] = cov.union(b.positions)
        last_max[b.layer] = b.positions.max
    return out


def manifest_lookup(manifest) -> dict:
    """``block_id -> entry`` of one shard manifest (M5-P2 O2). Built once per manifest; a duplicate block id is refused
    (never resolved by picking one), even though the manifest contract already rejects it."""
    out: dict = {}
    for e in manifest.blocks:
        if e.block_id in out:
            raise ActivationStoreError(f"shard {manifest.shard_id}: block {e.block_id} is listed twice")
        out[e.block_id] = e
    return out


def check_blocks_published(store: LocalActivationStore, blocks: list[ActivationBlock]) -> dict:
    """Every block is listed by its published shard manifest at the exact range and physical checksum."""
    manifests: dict = {}
    lookups: dict = {}
    for b in blocks:
        m = manifests.get(b.shard_id)
        if m is None:
            m = manifests[b.shard_id] = store.shard_manifest(b.shard_id)
            lookups[b.shard_id] = manifest_lookup(m)
        loc = BlockLocator.model_validate(b.locator)
        entry = lookups[b.shard_id].get(b.block_id)
        if entry is None or (entry.offset, entry.length, entry.physical_sha256) != (loc.offset, loc.length,
                                                                                   loc.physical_sha256):
            raise ActivationStoreError(f"block {b.block_id} is not listed by shard {b.shard_id} at its byte range")
    return manifests


def layer_digests_from_store(store: LocalActivationStore, blocks: list[ActivationBlock], encoding: StoredEncoding,
                             hidden_size: int) -> dict[int, Optional[str]]:
    """Recompute the layer content digests by reading and verifying every block (bounded: one block at a time)."""
    digests: dict[int, LayerDigest] = {}
    manifests = check_blocks_published(store, blocks)
    for b in sorted(blocks, key=lambda b: (b.layer, b.positions.ranges[0][0])):
        rows = load_block(store, b, encoding, hidden_size, shard_size=manifests[b.shard_id].size_bytes)
        d = digests.setdefault(b.layer, LayerDigest())
        for p, s in zip(b.positions.iter_positions(), row_sha256s(rows)):
            d.add(p, s)
    return {L: d.hexdigest() for L, d in digests.items()}


def build_and_publish(store: LocalActivationStore, *, capture_manifest_id: str, trace_id: str, attempt_id: str,
                      evidence: CaptureEvidenceRef, captured: dict[int, PositionSet], hidden_size: int,
                      encoding: Optional[StoredEncoding], blocks: list[ActivationBlock],
                      failures: list[StorageFailureRecord], unstored: dict[int, list[UnstoredScope]],
                      provenance: RecordProvenance, prompt_tokens: Optional[int] = None,
                      processed: Optional[int] = None, views: Optional[dict] = None,
                      layer_digests: Optional[dict[int, Optional[str]]] = None,
                      storage_config_sha256: Optional[str] = None,
                      representation: Optional[StorageRepresentation] = None,
                      details: Optional[dict] = None) -> tuple[ActivationStorageRecord, Optional[ActivationIndex]]:
    """Reconcile, build and publish the index and the trace-level record (idempotent for identical content)."""
    blocks = reconcile_blocks(blocks)
    for b in blocks:
        if b.layer not in captured or not b.positions.issubset(captured[b.layer]):
            raise ActivationStoreError(f"block {b.block_id} stores coordinates that were not captured (layer "
                                       f"{b.layer}); refused")
    index = index_sha = None
    if blocks:
        if encoding is None:
            raise ActivationStoreError("stored blocks need their encoding")
        manifests = check_blocks_published(store, blocks)
        if layer_digests is None:
            layer_digests = layer_digests_from_store(store, blocks, encoding, hidden_size)
        shards = [ShardRef(shard_id=s, provider_ref=shard_provider_ref(store.store_id, s), format_tag=BLOCK_FORMAT,
                           sha256=manifests[s].sha256) for s in sorted(manifests)]
        blocks = [b.model_copy(update={"integrity": "verified"}) for b in blocks]
        index = ActivationIndex(index_id=activation_index_id(capture_manifest_id, encoding, shards, blocks),
                                capture_manifest_id=capture_manifest_id, trace_id=trace_id, attempt_id=attempt_id,
                                activation_origin="original_generation", hidden_size=hidden_size, encoding=encoding,
                                shards=shards, blocks=blocks, integrity="verified", publication="committed",
                                provenance=provenance)
    stored: dict[int, PositionSet] = {}
    for b in blocks:
        stored[b.layer] = stored.get(b.layer, PositionSet.empty()).union(b.positions)
    layers = [StoredLayer(layer=L, captured=captured[L], stored=stored.get(L, PositionSet.empty()),
                          unstored=sorted(unstored.get(L, []), key=lambda u: (u.storage_failure, u.kind)),
                          content_sha256=(layer_digests or {}).get(L) if L in stored else None)
              for L in sorted(captured)]
    if index is not None:
        index_sha = store.publish_index(index)
        store.faults("after_index_publish", index_id=index.index_id)
    has_data = bool(blocks)
    data = dict(store_id=store.store_id, capture_manifest_id=capture_manifest_id, trace_id=trace_id,
                attempt_id=attempt_id, activation_origin="original_generation",
                capture_evidence=evidence.model_dump(mode="json"), prompt_token_count=prompt_tokens,
                processed_generated_tokens=processed, views=views or {}, hidden_size=hidden_size,
                encoding=encoding.model_dump(mode="json") if has_data else None,
                index_id=index.index_id if index else None, index_sha256=index_sha,
                layers=[x.model_dump(mode="json") for x in layers],
                storage_failures=[f.model_dump(mode="json") for f in failures],
                storage_status=_status(layers),
                logical_content_sha256=logical_content_sha256(capture_manifest_id,
                                                              encoding.logical_dtype if has_data else None,
                                                              hidden_size, layers),
                storage_config_sha256=storage_config_sha256,
                representation=(representation or StorageRepresentation(kind="original_write")).model_dump(
                    mode="json"),
                details=details or {}, provenance=provenance.model_dump(mode="json"),
                schema_name="activation_storage_record", schema_version=1, store_format="selfcorr-local-activation-store/1")
    data["storage_record_id"] = storage_record_id(data)
    record = ActivationStorageRecord.model_validate(data)
    store.publish_record(record)
    store.faults("after_record_publish", record_id=record.storage_record_id)
    return record, index


def _status(layers: list[StoredLayer]) -> str:
    stored = sum(x.stored.count for x in layers)
    captured = sum(x.captured.count for x in layers)
    return "not_applicable" if captured == 0 else "complete" if stored == captured else \
        "failed" if stored == 0 else "partial"


def blocks_from_journal(store: LocalActivationStore, *, attempt_id: str) -> tuple[list[ActivationBlock],
                                                                                  Optional[StoredEncoding], int]:
    """Durable blocks of one attempt in PUBLISHED shards, from the authoritative commit records (recovery path)."""
    out, enc, hidden = [], None, 0
    for sid in store.published_shards():
        for rec in store.journal(sid):
            if rec.attempt_id != attempt_id:
                continue
            if enc is not None and rec.encoding != enc:
                raise ActivationStoreError(f"{attempt_id}: blocks with different encodings (one representation per "
                                           "index)")
            enc, hidden = rec.encoding, rec.hidden_size
            out.append(rec.block)
    return out, enc, hidden


def encode_rows_for_test(rows, logical_dtype: str) -> bytes:   # pragma: no cover - small helper for tools
    return tensor_to_bytes(rows, logical_dtype)
