"""Verified copies, lossless repacking and backup evidence (M5-D2, M5-D8; D-221, D-227).

Logical identity is separate from location: a trace's activations are identified by the capture manifest id and the
representation-independent ``logical_content_sha256`` of its storage record. A copy or a repack may change the store,
shards, offsets, block boundaries, container or lossless codec; it must reproduce the logical content exactly (every
block verified on read, re-verified after write, layer digests recomputed from the destination and compared).

* :func:`verified_copy` - stream one trace into another store (bounded: one block in memory at a time) and publish a
  record with ``representation.kind='verified_copy'`` (or ``'repack'`` when the layout or codec changes). An encoded
  block larger than ``shard_max_bytes`` is refused before it is written (the capture writer's shard admission rule;
  M5-P3 R3). An existing destination record is accepted as a completed copy only after the destination itself is
  verified (M5-P3 R4); a corrupted, incomplete or conflicting destination is refused and preserved;
* :func:`backup_evidence` - the :class:`~selfcorr.contracts.retention.BackupEvidence` a verified copy supports. It is
  refused unless the destination is a different store declared with role ``backup``, holds no file that is the same
  physical file as the source (hard links are not backups) and its record reproduces the logical content. The
  failure domain is reported as declared by the stores; it is never inferred from a path, and an undeclared or equal
  failure domain is stated in the evidence rather than assumed independent;
* :func:`check_release` - fail-closed release check. There is NO delete function in this module: releasing a copy is
  an owner action outside M5; this check only says whether a release would be allowed under D-164 (never the last
  recoverable copy of an original activation, always verified backup evidence plus an explicit authorization).

Repacking never deletes its source.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

from ...contracts.activation_storage import (ActivationStorageRecord, BlockCommitRecord, BlockLocator,
                                             ShardBlockEntry, StorageRepresentation, UnstoredScope, block_id,
                                             commit_id_of)
from ...contracts.capture import ActivationBlock, forward_index_of_position
from ...contracts.common import RecordProvenance
from ...contracts.positions import PositionSet
from ...contracts.purpose import require_same_scope
from ...contracts.retention import BackupEvidence
from .artifact import LayerDigest, build_and_publish, load_block, row_sha256s
from .backend import ActivationStoreError, CorruptActivationData, LocalActivationStore
from .encoding import encode, native_encoding, sha256, tensor_to_bytes
from .reader import ActivationReader
from .writer import BlockExceedsBound, check_shard_admission


class CopyRefused(ActivationStoreError):
    pass


def verified_copy(src: LocalActivationStore, dst: LocalActivationStore, capture_manifest_id: str, *,
                  provenance: RecordProvenance, block_rows: Optional[int] = None, codec: Optional[str] = "keep",
                  container: Optional[str] = None, shard_max_bytes: int = 8 << 20) -> ActivationStorageRecord:
    """Copy (or losslessly repack) one trace's published activations from ``src`` into ``dst``. Returns the
    destination record. Idempotent: an existing identical destination record is returned unchanged."""
    if src.store_id == dst.store_id:
        raise CopyRefused("source and destination are the same store (a copy needs a distinct store)")
    rec, idx = ActivationReader(src, strict=True)._resolve(capture_manifest_id)
    require_same_scope(rec, provenance, f"copying {capture_manifest_id}")
    existing = dst.read_record(capture_manifest_id)
    if existing is not None:
        if existing[0].logical_content_sha256 != rec.logical_content_sha256:
            raise CopyRefused(f"{capture_manifest_id}: the destination holds a different logical content; preserved")
        verify_existing_copy(rec, dst)                # never accept an existing copy without verifying it (R4)
        return existing[0]
    enc = rec.encoding
    if enc is not None:
        new_codec = enc.compression if codec == "keep" else codec
        new_container = container or ("bits" if enc.container_dtype != enc.logical_dtype else "native")
        enc_out = native_encoding(enc.logical_dtype, container=new_container, codec=new_codec)
    else:
        enc_out = None
    repack = enc_out is not None and (enc_out != enc or block_rows is not None)
    blocks_out: list[ActivationBlock] = []
    digests: dict[int, LayerDigest] = {}
    writer = _ShardWriter(dst, shard_max_bytes)
    if idx is not None:
        try:
            for layer in sorted({b.layer for b in idx.blocks}):
                pending_rows, pending_pos = [], []
                for b in sorted((b for b in idx.blocks if b.layer == layer), key=lambda b: b.positions.ranges[0][0]):
                    rows = load_block(src, b, enc, idx.hidden_size)          # verified (raises on corruption)
                    d = digests.setdefault(layer, LayerDigest())
                    for p, s in zip(b.positions.iter_positions(), row_sha256s(rows)):
                        d.add(p, s)
                    if block_rows is None:
                        blocks_out.append(writer.write(rec, layer, list(b.positions.iter_positions()), rows, enc_out,
                                                       idx.hidden_size))
                        continue
                    for p, row in zip(b.positions.iter_positions(), rows):
                        pending_rows.append(row)
                        pending_pos.append(p)
                        if len(pending_rows) == block_rows:
                            blocks_out.append(writer.write(rec, layer, pending_pos, _stack(pending_rows), enc_out,
                                                           idx.hidden_size))
                            pending_rows, pending_pos = [], []
                if pending_rows:
                    blocks_out.append(writer.write(rec, layer, pending_pos, _stack(pending_rows), enc_out,
                                                   idx.hidden_size))
        finally:
            writer.close()
    layer_digests = {L: d.hexdigest() for L, d in digests.items()}
    for x in rec.layers:
        if x.content_sha256 is not None and layer_digests.get(x.layer) != x.content_sha256:
            raise CorruptActivationData(f"{capture_manifest_id} layer {x.layer}: source rows differ from the "
                                        "recorded layer content digest")
    captured = {x.layer: x.captured for x in rec.layers}
    unstored: dict[int, list[UnstoredScope]] = {x.layer: list(x.unstored) for x in rec.layers if x.unstored}
    out, _ = build_and_publish(
        dst, capture_manifest_id=rec.capture_manifest_id, trace_id=rec.trace_id, attempt_id=rec.attempt_id,
        evidence=rec.capture_evidence, captured=captured, hidden_size=rec.hidden_size, encoding=enc_out,
        blocks=blocks_out, failures=list(rec.storage_failures), unstored=unstored, provenance=provenance,
        prompt_tokens=rec.prompt_token_count, processed=rec.processed_generated_tokens, views=dict(rec.views),
        layer_digests=None,                         # recomputed from the destination (read back and verified)
        storage_config_sha256=rec.storage_config_sha256,
        representation=StorageRepresentation(kind="repack" if repack else "verified_copy",
                                             source_store_id=src.store_id, source_record_id=rec.storage_record_id),
        details={"source_details": rec.details, "copied_at": datetime.now(timezone.utc).isoformat(),
                 "copied_logical_bytes": writer.logical_bytes, "copied_physical_bytes": writer.physical_bytes})
    if out.logical_content_sha256 != rec.logical_content_sha256:
        raise CorruptActivationData(f"{capture_manifest_id}: the copy does not reproduce the logical content")
    return out


def verify_existing_copy(source: ActivationStorageRecord, dst: LocalActivationStore) -> ActivationStorageRecord:
    """Verify that ``dst`` holds a complete, intact copy of the trace described by ``source`` (M5-P3 R4). Checks the
    authoritative metadata (same trace, attempt, capture evidence, hidden size, per-layer captured/stored coverage,
    unstored scopes and layer content digests, logical content digest), that every block is listed by its published
    shard manifest at its byte range and physical checksum, and the payload itself: every stored row of every layer is
    read through the strict reader (physical checksum, lossless decode, logical checksum per block) and every layer
    content digest is recomputed from the destination. Raises :class:`CopyRefused` (nothing is modified, overwritten or
    deleted) on any difference; returns the destination record."""
    cap = source.capture_manifest_id
    try:
        reader = ActivationReader(dst, strict=True)
        got, idx = reader._resolve(cap)
        mine = lambda r: (r.capture_manifest_id, r.trace_id, r.attempt_id, r.capture_evidence, r.hidden_size,  # noqa
                          r.logical_content_sha256, r.storage_status,
                          [(x.layer, x.captured, x.stored, x.unstored, x.content_sha256) for x in r.layers])
        if mine(got) != mine(source):
            raise CopyRefused(f"{cap}: the existing destination record conflicts with the source record "
                              "(metadata differs); preserved")
        # M6 (D-255, D-262): fresh bounded streaming verification - one block in memory at a time, exact per-layer
        # coordinate inventory and content digests; no layer is materialized (M5-P3 limitation resolved)
        from .streaming_verify import CopyVerificationFailed, stream_verify_record

        try:
            stream_verify_record(dst, cap, expected=source)
        except CopyVerificationFailed as exc:
            raise CopyRefused(f"{cap}: the existing destination copy fails verification ({exc}); preserved") from exc
    except CopyRefused:
        raise
    except ActivationStoreError as exc:
        raise CopyRefused(f"{cap}: the existing destination copy fails verification ({exc}); preserved") from exc
    return got


def _forwards(rec: ActivationStorageRecord, positions: list[int]) -> list[int]:
    if rec.prompt_token_count is None:
        raise ActivationStoreError(f"{rec.capture_manifest_id}: no prompt length; source forwards are unknown")
    return sorted({forward_index_of_position(rec.prompt_token_count, p) for p in positions})


def _stack(rows):
    import torch

    return torch.stack(rows)


class _ShardWriter:
    """Destination shards of a copy: append, fsync, read back, commit, rotate, publish."""

    def __init__(self, store: LocalActivationStore, shard_max_bytes: int):
        self.store, self.max = store, shard_max_bytes
        self.shard = None
        self.logical_bytes = self.physical_bytes = 0

    def write(self, rec: ActivationStorageRecord, layer: int, positions: list[int], rows, enc, hidden: int):
        logical = tensor_to_bytes(rows, enc.logical_dtype)
        physical = encode(logical, enc)
        try:                                          # same pre-admission bound as the capture writer (R3)
            check_shard_admission(f"copy of {rec.capture_manifest_id} layer {layer}", len(physical), self.max)
        except BlockExceedsBound as exc:
            raise CopyRefused(f"{exc}; nothing of this block was written (source preserved)") from exc
        lsha, psha = sha256(logical), sha256(physical)
        if self.shard is not None and self.shard.blocks and self.shard.size + len(physical) > self.max:
            self._publish()
        if self.shard is None:
            self.shard = self.store.open_staging_shard(self.store.new_shard_id())
        sh = self.shard
        off = sh.append(physical)
        sh.fsync()
        if sha256(sh.read_back(off, len(physical))) != psha:
            raise CorruptActivationData("destination read-back differs from the written block")
        ps = PositionSet.of(positions)
        bid = block_id(rec.capture_manifest_id, rec.attempt_id, layer, ps, enc.logical_dtype, hidden, lsha)
        loc = BlockLocator(offset=off, length=len(physical), logical_nbytes=len(logical),
                           physical_sha256=psha).model_dump(mode="json")
        block = ActivationBlock(block_id=bid, layer=layer, positions=ps, shape=[ps.count, hidden],
                                shard_id=sh.shard_id, locator=loc, sha256=lsha, integrity="verified")
        data = dict(kind="activation_block_commit", version=1, store_id=self.store.store_id, shard_id=sh.shard_id,
                    sequence=sh.sequence, capture_manifest_id=rec.capture_manifest_id, trace_id=rec.trace_id,
                    attempt_id=rec.attempt_id, session_id=str(rec.details.get("session_id") or "copy"),
                    source_forwards=_forwards(rec, positions), encoding=enc.model_dump(mode="json"), hidden_size=hidden,
                    block=block.model_dump(mode="json"), storage_transaction_id=f"copy:{sh.shard_id}/{bid}")
        self.store.commit_block(BlockCommitRecord.model_validate({**data, "commit_id": commit_id_of(data)}))
        self.store.faults("copy_after_block_commit", block_id=bid)
        self.logical_bytes += len(logical)
        self.physical_bytes += len(physical)
        sh.blocks.append(ShardBlockEntry(block_id=bid, commit_id=commit_id_of(data), offset=off, length=len(physical),
                                         physical_sha256=psha))
        sh.sequence += 1
        return block

    def _publish(self):
        if self.shard is not None:
            self.store.publish_shard(self.shard, list(self.shard.blocks))
            self.shard = None

    def close(self):
        self._publish()


def _same_physical_files(src: LocalActivationStore, dst: LocalActivationStore, rec_src, rec_dst) -> bool:
    ra, rb = ActivationReader(src)._resolve(rec_src.capture_manifest_id)[1], \
        ActivationReader(dst)._resolve(rec_dst.capture_manifest_id)[1]
    if ra is None or rb is None:
        return False
    for a in {b.shard_id for b in ra.blocks}:
        for b in {b.shard_id for b in rb.blocks}:
            try:
                if os.path.samefile(src.shard_path(a), dst.shard_path(b)):
                    return True
            except OSError:
                continue
    return False


def verify_copy(src: LocalActivationStore, dst: LocalActivationStore, capture_manifest_id: str) -> dict:
    """Re-verify a destination copy against the source: every destination block read and verified, every layer
    digest recomputed, logical content equal. Returns the comparison (raises on any mismatch)."""
    rs = ActivationReader(src, strict=True)
    rd = ActivationReader(dst, strict=True)
    a, b = rs.record(capture_manifest_id), rd.record(capture_manifest_id)
    if a.logical_content_sha256 != b.logical_content_sha256:
        raise CorruptActivationData(f"{capture_manifest_id}: copies differ in logical content")
    if b.representation.kind == "verified_subset":
        raise CorruptActivationData(f"{capture_manifest_id}: a verified subset is not a full copy")
    from .streaming_verify import CopyVerificationFailed, stream_verify_record   # M6: bounded streaming (D-255, D-262)

    try:
        stream_verify_record(dst, capture_manifest_id)
    except CopyVerificationFailed as exc:
        raise CorruptActivationData(str(exc)) from exc
    return {"capture_manifest_id": capture_manifest_id, "logical_content_sha256": b.logical_content_sha256,
            "source_store_id": src.store_id, "copy_store_id": dst.store_id,
            "same_physical_file": _same_physical_files(src, dst, a, b)}


def backup_evidence(src: LocalActivationStore, dst: LocalActivationStore, capture_manifest_id: str, *,
                    verified_by: str) -> BackupEvidence:
    """Backup evidence for one trace, or :class:`CopyRefused`. ``artifact_sha256`` of the evidence is the logical
    content digest (representation-independent), so a repacked backup still matches the original."""
    if dst.store_id == src.store_id:
        raise CopyRefused("a store is not a backup of itself")
    got = dst.read_record(capture_manifest_id)
    if got is not None and got[0].representation.kind == "verified_subset":
        raise CopyRefused("a verified subset is never backup evidence for its parent (M6, D-255, D-262)")
    if dst.role != "backup":
        raise CopyRefused(f"destination store role is {dst.role!r}; only a store declared as 'backup' yields backup "
                          "evidence (a working copy or cache does not)")
    check = verify_copy(src, dst, capture_manifest_id)
    if check["same_physical_file"]:
        raise CopyRefused("the destination shares physical files with the source (hard link): not a backup")
    return BackupEvidence(kind="verified_backup_copy", location_ref=f"{dst.store_id}:records/{capture_manifest_id}",
                          copy_sha256=check["logical_content_sha256"], verified_at=datetime.now(timezone.utc),
                          verified_by=verified_by)


def failure_domain_statement(src: LocalActivationStore, dst: LocalActivationStore) -> str:
    """What is known about the independence of two copies (never inferred from paths)."""
    if src.failure_domain is None or dst.failure_domain is None:
        return "unknown (failure domains not declared)"
    if src.failure_domain == dst.failure_domain:
        return f"same declared failure domain {src.failure_domain!r}: NOT independent"
    return f"declared distinct failure domains {src.failure_domain!r} / {dst.failure_domain!r} (declaration only)"


def check_release(record: ActivationStorageRecord, *, copies: list[tuple[LocalActivationStore, str]],
                  authorization: Optional[dict] = None) -> list[str]:
    """Problems that forbid releasing (deleting) one copy of an original-activation trace. Empty means a release
    WOULD satisfy D-164 - this function never deletes anything. ``copies`` lists every OTHER known copy as
    (store, role); only verified backup copies count."""
    problems = []
    if authorization is None or not authorization.get("decided_by") or \
            authorization.get("kind") != "release_authorized":
        problems.append("no explicit release authorization by the owner")
    verified = []
    for store, _role in copies:
        got = store.read_record(record.capture_manifest_id)
        if got is not None and got[0].logical_content_sha256 == record.logical_content_sha256 and \
                got[0].representation.kind != "verified_subset" and \
                store.role == "backup" and store.store_id != record.store_id:
            verified.append(store.store_id)
    if not verified:
        problems.append("this would release the last recoverable copy of original activations (D-164): refused")
    return problems
