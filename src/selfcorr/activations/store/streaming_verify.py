"""Fresh, bounded streaming verification of a surviving original-activation copy (M6-D10 §14.1; D-255, D-262).

Addresses the M5-P3 limitation that ``verify_existing_copy`` / ``verify_copy`` read a whole layer at once
(``ActivationReader.read_layer``). Here every block is read FRESH from its shard (no cached bytes), checked against
its physical checksum, losslessly decoded, checked against its logical checksum, folded into the incremental layer
content digest and released before the next block is read: payload memory is bounded by one block (reported as
``peak_payload_bytes``); no layer is ever materialized.

Checks: the published record and the index it binds (index digest), every block listed by its published shard
manifest at its byte range and physical checksum, the exact coordinate inventory per layer (the union of the block
positions equals the recorded stored coordinates, no overlaps), the per-layer content digests and the logical
content identity recomputed from the verified digests, optional equality with the authoritative source record (same
trace, attempt, capture evidence, coverage and digests), and the physical location (store identity, declared role
and failure domain; never the same physical files as a named source store). Replay capability or token ids are never
accepted in place of payload. The result is a point-in-time :class:`CopyVerificationRecord` bound to the exact
record, coverage, location and the caller's policy/history state digest; it is never valid indefinitely.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

from ...contracts.activation_storage import ActivationStorageRecord, StoredLayer, logical_content_sha256
from ...contracts.positions import PositionSet
from ...contracts.retention_obligations import CopyVerificationRecord, LayerVerification, copy_verification_id
from .artifact import LayerDigest, check_blocks_published, load_block, reconcile_blocks, row_sha256s
from .backend import ActivationStoreError, CorruptActivationData, LocalActivationStore
from .encoding import ELEMENT_BYTES
from .reader import ActivationReader

METHOD = "fresh-streaming-block-verification/1"


class CopyVerificationFailed(ActivationStoreError):
    pass


def _meta(r: ActivationStorageRecord):
    return (r.capture_manifest_id, r.trace_id, r.attempt_id, r.capture_evidence, r.hidden_size,
            r.logical_content_sha256, r.storage_status,
            [(x.layer, x.captured, x.stored, x.unstored, x.content_sha256) for x in r.layers])


def stream_verify_record(store: LocalActivationStore, capture_manifest_id: str, *,
                         expected: Optional[ActivationStorageRecord] = None,
                         source_store: Optional[LocalActivationStore] = None) -> dict:
    """Verify one stored trace in ``store`` block by block. Raises :class:`CopyVerificationFailed` on any problem."""
    try:
        reader = ActivationReader(store, strict=True)
        rec, idx = reader._resolve(capture_manifest_id)
    except ActivationStoreError as exc:
        raise CopyVerificationFailed(f"{capture_manifest_id}: record or index unusable in {store.store_id} ({exc})"
                                     ) from exc
    if expected is not None and _meta(rec) != _meta(expected):
        raise CopyVerificationFailed(f"{capture_manifest_id}: the copy in {store.store_id} conflicts with the "
                                     "authoritative source record (metadata differs)")
    layers_out: list[LayerVerification] = []
    peak = blocks = phys = 0
    shards: set[str] = set()
    if idx is None:
        if any(x.stored.count for x in rec.layers):
            raise CopyVerificationFailed(f"{capture_manifest_id}: stored coordinates without an index")
    else:
        try:
            manifests = check_blocks_published(store, list(idx.blocks))
            ordered = reconcile_blocks(idx.blocks)            # refuses overlapping or interleaved layouts
        except ActivationStoreError as exc:
            raise CopyVerificationFailed(f"{capture_manifest_id}: {exc}") from exc
        if len(ordered) != len(idx.blocks):
            raise CopyVerificationFailed(f"{capture_manifest_id}: duplicate blocks in the index")
        width = ELEMENT_BYTES[idx.encoding.logical_dtype]
        by_layer: dict[int, list] = {}
        for b in ordered:
            by_layer.setdefault(b.layer, []).append(b)
        recorded = {x.layer: x for x in rec.layers}
        if set(by_layer) - set(recorded):
            raise CopyVerificationFailed(f"{capture_manifest_id}: blocks of unrecorded layers {sorted(set(by_layer) - set(recorded))}")
        for L, x in sorted(recorded.items()):
            d = LayerDigest()
            cov = PositionSet.empty()
            for b in by_layer.get(L, []):
                try:
                    rows = load_block(store, b, idx.encoding, idx.hidden_size,
                                      shard_size=manifests[b.shard_id].size_bytes)   # fresh read, both checksums
                except CorruptActivationData as exc:
                    raise CopyVerificationFailed(f"{capture_manifest_id} layer {L}: {exc}") from exc
                for p, s in zip(b.positions.iter_positions(), row_sha256s(rows)):
                    d.add(p, s)
                cov = cov.union(b.positions)
                nbytes = int(b.locator["length"]) + b.positions.count * idx.hidden_size * width
                peak = max(peak, nbytes)
                phys += int(b.locator["length"])
                blocks += 1
                shards.add(b.shard_id)
                del rows
            if cov != x.stored:
                raise CopyVerificationFailed(f"{capture_manifest_id} layer {L}: block inventory "
                                             f"({cov.count} positions) differs from the recorded stored coordinates "
                                             f"({x.stored.count})")
            if d.hexdigest() != x.content_sha256:
                raise CopyVerificationFailed(f"{capture_manifest_id} layer {L}: layer content digest mismatch")
            layers_out.append(LayerVerification(layer=L, stored=x.stored, content_sha256=x.content_sha256,
                                                blocks=len(by_layer.get(L, []))))
    recomputed = logical_content_sha256(rec.capture_manifest_id, rec.encoding.logical_dtype if rec.encoding else None,
                                        rec.hidden_size, [StoredLayer.model_validate(x.model_dump()) for x in rec.layers])
    if recomputed != rec.logical_content_sha256:
        raise CopyVerificationFailed(f"{capture_manifest_id}: logical content identity does not reproduce")
    same_files = False
    independence = "not_checked"
    if source_store is not None:
        independence = "checked_distinct"
    if source_store is not None and idx is not None:
        if source_store.store_id == store.store_id:
            raise CopyVerificationFailed("a store is not a separate copy of itself")
        src_idx = ActivationReader(source_store)._resolve(capture_manifest_id)[1]
        for a in {b.shard_id for b in (src_idx.blocks if src_idx else [])}:
            for b in shards:
                try:
                    if os.path.samefile(source_store.shard_path(a), store.shard_path(b)):
                        same_files = True
                except FileNotFoundError:
                    continue
                except OSError:                           # undeterminable: independence is NOT established
                    independence = "not_checked"
    if same_files:
        independence = "same_files"
    return {"record": rec, "layers": layers_out, "blocks_verified": blocks, "physical_bytes_read": phys,
            "peak_payload_bytes": peak, "shards": sorted(shards), "same_physical_files_as_source": same_files,
            "source_independence": independence}


def verify_surviving_copy(store: LocalActivationStore, capture_manifest_id: str, *, verified_by: str,
                          expected: Optional[ActivationStorageRecord] = None,
                          source_store: Optional[LocalActivationStore] = None,
                          policy_state_sha256: Optional[str] = None,
                          at: Optional[datetime] = None) -> CopyVerificationRecord:
    """Point-in-time verification evidence for one surviving copy (see the module docstring)."""
    res = stream_verify_record(store, capture_manifest_id, expected=expected, source_store=source_store)
    rec: ActivationStorageRecord = res["record"]
    at = at or datetime.now(timezone.utc)
    data = dict(method=METHOD, store_id=store.store_id, store_role=store.role, failure_domain=store.failure_domain,
                capture_manifest_id=rec.capture_manifest_id, storage_record_id=rec.storage_record_id,
                trace_id=rec.trace_id, logical_content_sha256=rec.logical_content_sha256,
                representation=rec.representation.kind, source_record_id=rec.representation.source_record_id,
                layers=res["layers"], blocks_verified=res["blocks_verified"],
                physical_bytes_read=res["physical_bytes_read"], peak_payload_bytes=res["peak_payload_bytes"],
                shards=res["shards"], same_physical_files_as_source=res["same_physical_files_as_source"],
                compared_with_source_record=expected is not None, source_independence=res["source_independence"],
                policy_state_sha256=policy_state_sha256,
                verified_at=at, verified_by=verified_by)
    return CopyVerificationRecord(verification_id=copy_verification_id(data), **data)
