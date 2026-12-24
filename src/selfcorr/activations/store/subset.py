"""Verified subset repack of original activations (M6-D10 §14.2; D-255, D-262).

Copies an EXPLICIT coordinate scope (layers x full-sequence positions) of one stored trace into a separate store
(declared role ``retention_subset``). Every source block that intersects the scope is read fresh and verified (both
checksums); only the scoped rows are written (append, fsync, read back, commit, publish - the same shard writer as a
full copy); the destination record is then streamed back and verified, and each copied row's digest is compared with
the source row. The result is an :class:`ActivationSubsetRecord`: exact parent provenance, explicit coverage,
``is_full_backup = False``. A subset never satisfies a full-copy or backup requirement and never replaces its parent.
The source is read-only throughout: nothing is deleted, moved or rewritten.

M6.1 (D-269): the subset evidence is DURABLE before anything may rely on it: the verification record and the
:class:`ActivationSubsetRecord` are published (exclusive creation) under ``<subset store>/verifications`` and
``<subset store>/subsets``; :func:`~selfcorr.activations.store.retention_plan.plan_retention` counts only published
subset records it can re-verify. A session interrupted after the subset's storage record but before its subset record
is recovered by calling :func:`subset_copy` again with the same parent and scope: the existing subset is streamed
back, compared row by row with the source and its evidence published (idempotent); anything else is preserved and
refused.
"""

from __future__ import annotations

from typing import Optional, Sequence

from ...contracts.activation_storage import StorageRepresentation
from ...contracts.common import RecordProvenance
from ...contracts.positions import PositionSet
from ...contracts.purpose import require_same_scope
from ...contracts.retention_obligations import ActivationSubsetRecord, LayerScope, scope_digest
from ...storage.ids import artifact_id
from .artifact import build_and_publish, load_block, row_sha256s
from .backend import ActivationStoreError, CorruptActivationData, LocalActivationStore
from .copying import CopyRefused, _ShardWriter, _stack
from .reader import ActivationReader
from .streaming_verify import verify_surviving_copy


def subset_copy(src: LocalActivationStore, dst: LocalActivationStore, capture_manifest_id: str,
                scope: Sequence[LayerScope], *, provenance: RecordProvenance, verified_by: str,
                block_rows: Optional[int] = None, shard_max_bytes: int = 8 << 20,
                plan_id: Optional[str] = None) -> ActivationSubsetRecord:
    if src.store_id == dst.store_id:
        raise CopyRefused("a subset is written to a separate store")
    if dst.role != "retention_subset":
        raise CopyRefused(f"destination role {dst.role!r}: subsets go to a store declared 'retention_subset'")
    rec, idx = ActivationReader(src, strict=True)._resolve(capture_manifest_id)
    require_same_scope(rec, provenance, f"copying a subset of {capture_manifest_id}")
    if rec.representation.kind == "verified_subset":
        raise CopyRefused("a subset is taken from a full original-activation record, not from another subset")
    layers = {x.layer: x for x in rec.layers}
    scope = sorted(scope, key=lambda s: s.layer)
    for s in scope:
        x = layers.get(s.layer)
        if x is None or not s.positions.issubset(x.stored):
            raise CopyRefused(f"{capture_manifest_id} layer {s.layer}: the scope includes coordinates that are not "
                              "stored in the source (nothing is invented)")
        if s.positions.is_empty:
            raise CopyRefused("empty layer scope")
    existing = dst.read_record(capture_manifest_id)
    if existing is not None:
        ex = existing[0]
        if ex.representation.kind == "verified_subset" and ex.representation.source_record_id == \
                rec.storage_record_id and (ex.details or {}).get("scope_sha256") == scope_digest(scope):
            return _publish_evidence(src, dst, rec, idx, scope, ex, verified_by=verified_by, plan_id=plan_id)
        raise CopyRefused(f"{capture_manifest_id}: the subset store already holds a record for this trace; preserved")
    enc = rec.encoding
    writer = _ShardWriter(dst, shard_max_bytes)
    blocks_out, src_rows = [], {}
    try:
        for s in scope:
            pend_rows, pend_pos = [], []
            for b in sorted((b for b in idx.blocks if b.layer == s.layer), key=lambda b: b.positions.ranges[0][0]):
                inter = b.positions.intersection(s.positions)
                if inter.is_empty:
                    continue
                rows = load_block(src, b, enc, idx.hidden_size)               # fresh, both checksums verified
                shas = row_sha256s(rows)
                for i, p in enumerate(b.positions.iter_positions()):
                    if p not in inter:
                        continue
                    src_rows[(s.layer, p)] = shas[i]
                    pend_rows.append(rows[i])
                    pend_pos.append(p)
                    if block_rows is not None and len(pend_rows) == block_rows:
                        blocks_out.append(writer.write(rec, s.layer, pend_pos, _stack(pend_rows), enc,
                                                       idx.hidden_size))
                        pend_rows, pend_pos = [], []
                if block_rows is None and pend_rows:
                    blocks_out.append(writer.write(rec, s.layer, pend_pos, _stack(pend_rows), enc, idx.hidden_size))
                    pend_rows, pend_pos = [], []
                del rows
            if pend_rows:
                blocks_out.append(writer.write(rec, s.layer, pend_pos, _stack(pend_rows), enc, idx.hidden_size))
    finally:
        writer.close()
    out, _ = build_and_publish(
        dst, capture_manifest_id=rec.capture_manifest_id, trace_id=rec.trace_id, attempt_id=rec.attempt_id,
        evidence=rec.capture_evidence, captured={s.layer: s.positions for s in scope}, hidden_size=rec.hidden_size,
        encoding=enc, blocks=blocks_out, failures=[], unstored={}, provenance=provenance,
        prompt_tokens=rec.prompt_token_count, processed=rec.processed_generated_tokens, views={},
        layer_digests=None, storage_config_sha256=rec.storage_config_sha256,
        representation=StorageRepresentation(kind="verified_subset", source_store_id=src.store_id,
                                             source_record_id=rec.storage_record_id),
        details={"subset_of": rec.storage_record_id, "parent_logical_content_sha256": rec.logical_content_sha256,
                 "scope_sha256": scope_digest(scope), "is_full_backup": False})
    return _publish_evidence(src, dst, rec, idx, scope, out, verified_by=verified_by, plan_id=plan_id,
                             src_rows=src_rows)


def _source_rows(src, rec, idx, scope) -> dict:
    out = {}
    for s in scope:
        for b in (b for b in idx.blocks if b.layer == s.layer):
            inter = b.positions.intersection(s.positions)
            if inter.is_empty:
                continue
            rows = load_block(src, b, rec.encoding, idx.hidden_size)
            for i, p in enumerate(b.positions.iter_positions()):
                if p in inter:
                    out[(s.layer, p)] = row_sha256s(rows[i:i + 1])[0]
            del rows
    return out


def _publish_evidence(src, dst, rec, idx, scope, out, *, verified_by, plan_id, src_rows=None
                      ) -> ActivationSubsetRecord:
    """Stream the subset back, compare every row with the source and publish the evidence durably."""
    from ...generation.natural import create_exclusive

    if src_rows is None:
        src_rows = _source_rows(src, rec, idx, scope)
    ver = verify_surviving_copy(dst, rec.capture_manifest_id, verified_by=verified_by)
    check = 0
    for b in ActivationReader(dst, strict=True)._resolve(rec.capture_manifest_id)[1].blocks:
        rows = load_block(dst, b, out.encoding, out.hidden_size)
        for p, sha in zip(b.positions.iter_positions(), row_sha256s(rows)):
            if src_rows.get((b.layer, p)) != sha:
                raise CorruptActivationData(f"subset row layer {b.layer} position {p} differs from the source")
            check += 1
    if check != len(src_rows):
        raise ActivationStoreError("the subset does not hold every scoped row")
    sid = artifact_id("activation_subset", {"parent": rec.storage_record_id, "content": rec.logical_content_sha256,
                                            "scope": scope_digest(scope), "store": dst.store_id})
    sub = ActivationSubsetRecord(subset_id=sid, parent_store_id=src.store_id,
                                 parent_storage_record_id=rec.storage_record_id,
                                 capture_manifest_id=rec.capture_manifest_id,
                                 parent_logical_content_sha256=rec.logical_content_sha256,
                                 subset_store_id=dst.store_id, subset_storage_record_id=out.storage_record_id,
                                 subset_logical_content_sha256=out.logical_content_sha256, scope=scope,
                                 verification_id=ver.verification_id, source_rows_verified=check, plan_id=plan_id)
    published = dst.root / "subsets" / f"{sid}.json"
    if published.exists():                            # already durable: the published evidence is authoritative
        import json

        return ActivationSubsetRecord.from_dict(json.loads(published.read_text("utf-8")))
    for path, payload in ((dst.root / "verifications" / f"{ver.verification_id}.json", ver.to_dict()),
                          (published, sub.to_dict())):            # verification first, then the subset record
        path.parent.mkdir(parents=True, exist_ok=True)
        create_exclusive(path, payload)
    return sub


def full_scope(record) -> list[LayerScope]:
    return [LayerScope(layer=x.layer, positions=x.stored) for x in record.layers if not x.stored.is_empty]


def positions_scope(layers: Sequence[int], positions: PositionSet) -> list[LayerScope]:
    return [LayerScope(layer=int(L), positions=positions) for L in sorted(set(layers))]
