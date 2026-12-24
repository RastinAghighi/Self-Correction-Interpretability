"""Crash recovery and idempotent re-publication (M5-D6; D-225).

What recovery can and cannot do:

* it recovers ONLY verifiable originals: a block is recovered when its commit record exists AND its bytes match the
  record's physical and logical checksums. Bytes without a commit record (an interrupted write) are never trusted;
* it never overwrites anything: a conflicting published file is reported and preserved (``PublicationConflict``);
* it never deletes data: unverifiable or partial staging files are moved to ``quarantine/`` with a reason; the only
  name it removes is the redundant staging NAME of a shard whose identical file is already published (same file);
* it does not recover tensors that existed only in memory (vectors not yet committed at the crash are lost: they are
  reported as unstored, attributed to an unclassified ``process_interrupted_before_commit`` failure), and it never
  regenerates a model output or restores a KV-cache: there is no persistent KV-cache checkpoint;
* a trace-level record is (re)built only from the capture evidence it binds; an index without a record stays
  invisible (reported).

Steps of :func:`recover_store` (idempotent; running it twice changes nothing the second time):

1. staging shard whose published twin exists: drop the staging name if it is the same file; otherwise both are kept and
   a conflict is reported;
2. published shard without manifest (crash between link and manifest): rebuild it from the verified journal; a
   published shard WITH a manifest is cross-checked against its journal in BOTH directions by
   :func:`journal_manifest_inventory` (M5-P2 C1.3, M5-P3 R1): a journal-committed block the manifest omits or lists
   differently, and a manifest entry without an identical authoritative journal commitment, are conflicts (reported,
   everything preserved; a published manifest is immutable and never rewritten to hide an inconsistency);
3. staging shard with commit records: verify every committed block, one block in memory at a time, keeping only the
   commit records (M5-P3 R2); if the file is exactly the verified committed prefix it is published as-is, otherwise
   the verified blocks are re-read, re-verified against their physical and logical checksums and copied one at a time
   into a NEW shard (new commit records, same logical block ids) and the original file is quarantined (uncommitted
   tail or unverifiable blocks preserved);
4. staging shard without any commit record: quarantined (no evidence that it holds anything);
5. indexes no record references are reported as invisible orphans.

:func:`check_recovery_clean` applies the same inventory check (metadata consistency). Metadata consistency does NOT
prove that the payload bytes are intact; ``check_recovery_clean(store, verify_payload=True)`` additionally re-reads
every published shard (whole-file checksum and size against its manifest) and every journal-committed block (physical
and logical checksums), one block at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ...contracts.activation_storage import (BlockCommitRecord, BlockLocator, CaptureEvidenceRef, FailureDetection,
                                             ShardBlockEntry, ShardManifest, StorageFailureRecord, UnstoredScope,
                                             commit_id_of)
from ...contracts.capture import CaptureManifest, LayerPositions, forward_index_of_position
from ...contracts.common import RecordProvenance
from ...contracts.positions import PositionSet
from ...contracts.purpose import require_same_scope
from .artifact import blocks_from_journal, build_and_publish, reconcile_blocks
from .backend import (ActivationStoreError, CorruptActivationData, LocalActivationStore, PublicationConflict,
                      file_sha256)
from .encoding import decode, sha256


@dataclass
class RecoveryReport:
    staging_names_dropped: list[str] = field(default_factory=list)
    manifests_rebuilt: list[str] = field(default_factory=list)
    shards_published: list[str] = field(default_factory=list)
    shards_repacked: dict[str, str] = field(default_factory=dict)      # original staging shard -> new shard
    blocks_recovered: int = 0
    unverifiable_blocks: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    orphan_indexes: list[str] = field(default_factory=list)
    peak_payload_bytes: int = 0                     # most payload bytes (physical + decoded logical) held at once
    peak_retained_records: int = 0                  # commit records (metadata) retained for one staging shard

    def changed(self) -> bool:
        return bool(self.staging_names_dropped or self.manifests_rebuilt or self.shards_published or
                    self.shards_repacked or self.quarantined)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _verify_committed(store: LocalActivationStore, path, rec: BlockCommitRecord, file_size: int,
                      rep: Optional["RecoveryReport"] = None) -> Optional[bytes]:
    """The physical bytes of ONE committed block if they match its commit record exactly (physical checksum, lossless
    decode, logical checksum), else None. Only this block's bytes are held; ``rep`` records the peak payload."""
    loc = BlockLocator.model_validate(rec.block.locator)
    if loc.offset + loc.length > file_size:
        return None
    with open(path, "rb") as fh:
        fh.seek(loc.offset)
        data = fh.read(loc.length)
    if len(data) != loc.length or sha256(data) != loc.physical_sha256:
        return None
    try:
        logical = decode(data, rec.encoding, loc.logical_nbytes)
    except Exception:  # noqa: BLE001 - undecodable: not verifiable
        return None
    if rep is not None:
        rep.peak_payload_bytes = max(rep.peak_payload_bytes, len(data) + (0 if logical is data else len(logical)))
    return data if sha256(logical) == rec.block.sha256 else None


def _manifest_from_journal(store: LocalActivationStore, shard_id: str, journal: list[BlockCommitRecord],
                           sha: str, size: int) -> ShardManifest:
    blocks = []
    for rec in journal:
        loc = BlockLocator.model_validate(rec.block.locator)
        blocks.append(ShardBlockEntry(block_id=rec.block.block_id, commit_id=rec.commit_id, offset=loc.offset,
                                      length=loc.length, physical_sha256=loc.physical_sha256))
    return ShardManifest(store_id=store.store_id, shard_id=shard_id, size_bytes=size, sha256=sha, blocks=blocks)


def journal_manifest_inventory(store: LocalActivationStore, shard_id: str) -> list[str]:
    """Exact bidirectional inventory check of a published shard (METADATA consistency only; it does not read payload
    bytes). Shared by :func:`recover_store` and :func:`check_recovery_clean` (M5-P3 R1).

    * journal -> manifest: every authoritative journal commitment is listed by the manifest with the same commit id,
      block id, byte range and physical checksum, inside the published size;
    * manifest -> journal: every manifest entry corresponds to exactly such a journal commitment (an entry without
      one is not authoritative evidence of a commitment).

    Returns the problems (empty when consistent). Nothing is modified."""
    try:
        journal = store.journal(shard_id)
        manifest = store.shard_manifest(shard_id)
    except ActivationStoreError as exc:
        return [f"{shard_id}: journal or manifest unreadable ({exc}); preserved"]
    if manifest.shard_id != shard_id:
        return [f"{shard_id}: manifest names shard {manifest.shard_id}; preserved"]
    committed = {}
    for rec in journal:
        loc = BlockLocator.model_validate(rec.block.locator)
        committed[rec.commit_id] = (rec.block.block_id, loc.offset, loc.length, loc.physical_sha256, rec.sequence)
    listed = {e.commit_id: (e.block_id, e.offset, e.length, e.physical_sha256) for e in manifest.blocks}
    out = []
    for cid, (bid, off, length, psha, seq) in committed.items():
        if listed.get(cid) != (bid, off, length, psha):
            out.append(f"{shard_id}: journal-committed block {bid} (sequence {seq}) is missing from its published "
                       "manifest or listed differently; preserved")
        elif off + length > manifest.size_bytes:
            out.append(f"{shard_id}: journal-committed block {bid} lies beyond the published shard; preserved")
    for e in manifest.blocks:
        c = committed.get(e.commit_id)
        if c is None or c[:4] != (e.block_id, e.offset, e.length, e.physical_sha256):
            out.append(f"{shard_id}: manifest entry {e.block_id} at [{e.offset}, {e.offset + e.length}) has no "
                       "identical authoritative journal commitment; preserved")
    return out


_journal_manifest_conflicts = journal_manifest_inventory        # M5-P2 name


def recover_store(store: LocalActivationStore) -> RecoveryReport:
    rep = RecoveryReport()
    published = set(store.published_shards())
    # 1-2: published shards (and their redundant staging names, missing manifests)
    for sid in sorted(published):
        staged, final = store.staging_path(sid), store.shard_path(sid)
        if staged.exists():
            import os

            if os.path.samefile(staged, final):     # crash between link and staging-name removal
                staged.unlink()
                rep.staging_names_dropped.append(sid)
            elif file_sha256(staged)[0] == file_sha256(final)[0]:
                rep.quarantined.append(store.quarantine(staged, "identical copy of a published shard").name)
            else:
                rep.conflicts.append(f"{sid}: staging and published files differ; both preserved")
        if store.shard_manifest_path(sid).exists():
            rep.conflicts += journal_manifest_inventory(store, sid)
            continue
        if not store.shard_manifest_path(sid).exists():
            journal = store.journal(sid)
            sha, size = file_sha256(final)
            bad = [r.block.block_id for r in journal if _verify_committed(store, final, r, size, rep) is None]
            end = max((BlockLocator.model_validate(r.block.locator).offset +
                       BlockLocator.model_validate(r.block.locator).length for r in journal), default=0)
            if bad or not journal or end != size:
                rep.conflicts.append(f"{sid}: published shard without manifest does not match its journal "
                                     f"({len(bad)} unverifiable block(s), {size} bytes vs committed {end}); preserved")
                continue
            from .backend import create_exclusive

            create_exclusive(store.shard_manifest_path(sid),
                             _manifest_from_journal(store, sid, journal, sha, size).model_dump(mode="json"))
            rep.manifests_rebuilt.append(sid)
    # 3-4: unpublished staging shards
    for sid in store.staging_shards():
        if sid in published:
            continue
        path = store.staging_path(sid)
        journal = store.journal(sid)
        if not journal:
            rep.quarantined.append(store.quarantine(path, "staging shard without commit records (unverifiable)").name)
            continue
        size = path.stat().st_size
        good, bad = [], []                          # commit records only: payload is never accumulated (R2)
        for rec in journal:
            ok = _verify_committed(store, path, rec, size, rep) is not None
            (good if ok else bad).append(rec)
        rep.peak_retained_records = max(rep.peak_retained_records, len(good))
        rep.unverifiable_blocks += [r.block.block_id for r in bad]
        end = max((BlockLocator.model_validate(r.block.locator).offset +
                   BlockLocator.model_validate(r.block.locator).length for r in good), default=0)
        contiguous = [r.sequence for r in good] == list(range(len(good)))
        if not bad and contiguous and end == size:
            sha, _ = file_sha256(path)
            store.publish_staged_file(path, _manifest_from_journal(store, sid, good, sha, size))
            rep.shards_published.append(sid)
            rep.blocks_recovered += len(good)
            continue
        if good:
            new_id = _repack_verified(store, path, size, good, rep)
            rep.shards_repacked[sid] = new_id
            rep.blocks_recovered += len(good)
        rep.quarantined.append(store.quarantine(
            path, f"partial staging shard: {len(good)} verified block(s) recovered elsewhere, {len(bad)} "
                  f"unverifiable, uncommitted tail {size - end} byte(s)").name)
    # 5: invisible indexes
    referenced = set()
    for cap in store.records():
        got = store.read_record(cap)
        if got is not None and got[0].index_id is not None:
            referenced.add(got[0].index_id)
    d = store.root / "indexes"
    for p in sorted(d.glob("aidx_*.json")) if d.is_dir() else []:
        if p.stem not in referenced:
            rep.orphan_indexes.append(p.stem)
    return rep


def _repack_verified(store: LocalActivationStore, path, size: int, good: list[BlockCommitRecord],
                     rep: RecoveryReport) -> str:
    """Copy verified committed blocks into a new shard (exact physical bytes; new commit records and locators; the
    logical block ids are unchanged), ONE block in memory at a time: each block is re-read from the original staging
    file and re-verified against its physical and logical checksums immediately before it is copied (R2). The
    original file is untouched (the caller quarantines it afterwards). Returns the new shard id."""
    shard = store.open_staging_shard(store.new_shard_id())
    entries = []
    for i, rec in enumerate(good):
        data = _verify_committed(store, path, rec, size, rep)
        if data is None:                            # changed since the verification pass: nothing is trusted
            shard.close()                           # the partial new shard stays staged (its blocks are committed)
            raise CorruptActivationData(f"recovery: committed block {rec.block.block_id} no longer verifies before "
                                        "its copy; the original staging shard is preserved")
        off = shard.append(data)
        shard.fsync()
        if sha256(shard.read_back(off, len(data))) != BlockLocator.model_validate(rec.block.locator).physical_sha256:
            raise CorruptActivationData(f"recovery copy of {rec.block.block_id} failed verification")
        loc = dict(rec.block.locator, offset=off)
        block = rec.block.model_copy(update={"shard_id": shard.shard_id, "locator": loc})
        data_ = rec.model_dump(mode="json")
        data_.update(shard_id=shard.shard_id, sequence=i, block=block.model_dump(mode="json"),
                     storage_transaction_id=f"recovery:{rec.shard_id}/{rec.sequence}")
        data_.pop("commit_id")
        new = BlockCommitRecord.model_validate({**data_, "commit_id": commit_id_of(data_)})
        store.commit_block(new)
        entries.append(ShardBlockEntry(block_id=block.block_id, commit_id=new.commit_id, offset=off,
                                       length=len(data), physical_sha256=loc["physical_sha256"]))
        shard.sequence = i + 1
        shard.blocks.append(entries[-1])
    store.publish_shard(shard, entries)
    return shard.shard_id


def republish_trace(store: LocalActivationStore, manifest: CaptureManifest, manifest_sha256: str,
                    provenance: RecordProvenance, *, storage_config_sha256: Optional[str] = None):
    """(Re)build the trace-level record of a completed capture from the durable, published blocks after a crash.

    Idempotent: an existing record is returned unchanged (never rebuilt or overwritten). Captured coordinates without
    a durable block are attributed to ONE unclassified ``process_interrupted_before_commit`` failure detected at
    recovery (memory-only vectors are not recoverable)."""
    require_same_scope(manifest, provenance, f"republishing {manifest.capture_manifest_id}")
    existing = store.read_record(manifest.capture_manifest_id)
    if existing is not None:
        require_same_scope(existing[0], provenance, f"republishing {manifest.capture_manifest_id}")
        if existing[0].capture_evidence.sha256 != manifest_sha256:
            raise PublicationConflict(f"{manifest.capture_manifest_id}: a record bound to other capture evidence "
                                      "exists; preserved")
        return existing[0]
    blocks, enc, hidden = blocks_from_journal(store, attempt_id=manifest.attempt_id)
    blocks = reconcile_blocks(blocks)
    captured = {c.layer: c.captured for c in manifest.layers}
    stored: dict[int, PositionSet] = {}
    for b in blocks:
        stored[b.layer] = stored.get(b.layer, PositionSet.empty()).union(b.positions)
    P = manifest.prompt_token_count
    missing = {L: cap.difference(stored.get(L, PositionSet.empty())) for L, cap in captured.items()}
    missing = {L: ps for L, ps in missing.items() if ps.count}
    failures, unstored = [], {}
    if missing:
        src = sorted({forward_index_of_position(P, p) for ps in missing.values() for p in ps.iter_positions()})
        failures.append(StorageFailureRecord(
            classification="unclassified", reason="process_interrupted_before_commit", operation="commit",
            operation_id="recovery", source_forwards=src,
            affected=[LayerPositions(layer=L, positions=ps) for L, ps in sorted(missing.items())],
            detection=FailureDetection(stage="recovery"), isolated_from_generation=False,
            error="vectors not committed before the interruption existed only in memory; not recoverable"))
        unstored = {L: [UnstoredScope(positions=ps, storage_failure=0, kind="affected")] for L, ps in missing.items()}
    from .sink import _views

    rec, _ = build_and_publish(
        store, capture_manifest_id=manifest.capture_manifest_id, trace_id=manifest.trace_id,
        attempt_id=manifest.attempt_id,
        evidence=CaptureEvidenceRef(kind="capture_manifest", sha256=manifest_sha256,
                                    capture_status=manifest.capture_status),
        captured=captured, hidden_size=hidden or manifest.hidden_size, encoding=enc if blocks else None,
        blocks=blocks, failures=failures, unstored=unstored, provenance=provenance, prompt_tokens=P,
        processed=manifest.processed_generated_tokens, views=_views(manifest),
        storage_config_sha256=storage_config_sha256, details={"rebuilt_by": "recovery"})
    return rec


def check_recovery_clean(store: LocalActivationStore, *, verify_payload: bool = False) -> list[str]:
    """Problems that remain after recovery (empty when the store is consistent).

    Always: no staging shard remains; every published shard has a readable manifest that passes the SAME exact
    bidirectional journal-manifest inventory check as :func:`recover_store` (metadata consistency). An empty result
    without ``verify_payload`` does NOT establish that the payload bytes are intact. With ``verify_payload=True``
    every published shard's size and whole-file checksum are compared with its manifest and every journal-committed
    block is re-read and verified (physical and logical checksums), one block at a time."""
    out = []
    if store.staging_shards():
        out.append(f"staging shards remain: {store.staging_shards()}")
    for sid in store.published_shards():
        if not store.shard_manifest_path(sid).exists():
            out.append(f"{sid}: published shard without manifest")
            continue
        problems = journal_manifest_inventory(store, sid)
        out += problems
        if not verify_payload or problems:
            continue
        manifest = store.shard_manifest(sid)
        path = store.shard_path(sid)
        sha, size = file_sha256(path)
        if (sha, size) != (manifest.sha256, manifest.size_bytes):
            out.append(f"{sid}: published shard bytes differ from its manifest (size {size} vs {manifest.size_bytes})")
            continue
        for rec in store.journal(sid):
            if _verify_committed(store, path, rec, size) is None:
                out.append(f"{sid}: committed block {rec.block.block_id} fails payload verification")
    return out
