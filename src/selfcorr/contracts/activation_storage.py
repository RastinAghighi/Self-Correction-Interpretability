"""Trace-level activation storage evidence (M5; D-220 to D-233, refining D-148).

The M1 contracts already describe *one representation* of stored activations: :class:`~.capture.StoredEncoding`
(logical dtype vs physical container), :class:`~.capture.ShardRef`, :class:`~.capture.ActivationBlock` and
:class:`~.capture.ActivationIndex` (whose id intentionally binds the physical layout). M5 adds only what those cannot
express:

* :class:`BlockCommitRecord` - the immutable, per-block journal entry written *after* the block's bytes are durable in
  a staging shard. It is the authoritative evidence used by crash recovery: a block is recovered only when its bytes
  match the logical and physical checksums this record carries (the checksums were computed from verified original
  data before the crash; they are never recomputed from whatever bytes remain);
* :class:`ShardManifest` - the immutable inventory of one published (finalized) shard;
* :class:`StorageFailureRecord` - storage-side failure evidence. It is deliberately *not* an
  :class:`~.capture.ObservationFailureRecord`: it separates the original source forwards of the affected coordinates,
  the transfer/write operation, the storage transaction and the detection/reporting context, so a write failure
  detected at forward 102 may legitimately concern coordinates produced at forward 100 (M4.1 deferred case B);
* :class:`ActivationStorageRecord` - the trace-level storage artifact. Publishing it (after data, shards and index)
  is what makes the artifact visible to ordinary readers. It is bound to the capture evidence it stores (manifest id
  and digest, or interrupted-attempt evidence), states the stored coverage per layer, the captured-but-unstored
  coordinates with their storage failures, and the representation-independent logical content digest.

Four facts stay independent (D-148, M5-D5): capture completeness (the manifest), storage completeness *relative to the
captured coordinates* (this record), current availability (an assessment at a point in time, never stored here) and
scientific eligibility (M6). A partial capture whose every captured coordinate is stored has ``storage_status
complete`` and keeps its ``incomplete`` capture status.
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import artifact_id, content_digest
from .base import ContractModel, Record, register_record
from .capture import CAP_PATTERN, ActivationBlock, LayerPositions, StoredEncoding, forward_index_of_position
from .collection import ATT_PATTERN
from .common import NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex
from .positions import PositionSet

STORE_FORMAT = "selfcorr-local-activation-store/1"
BLOCK_FORMAT = "selfcorr-blocked-native/1"       # rows in ascending logical position, little-endian native bits
SHARD_ID_PATTERN = r"^shard_[0-9a-f]{32}$"
STORE_ID_PATTERN = r"^astore_[0-9a-f]{32}$"
_PROVIDER_REF = re.compile(r"^(?P<store>astore_[0-9a-f]{32}):shards/(?P<shard>shard_[0-9a-f]{32})\.shard$")
STORAGE_STATUS = Literal["complete", "partial", "failed", "not_applicable"]


def shard_provider_ref(store_id: str, shard_id: str) -> str:
    """Provider-independent reference: store identity plus a store-relative key (never an absolute path)."""
    return f"{store_id}:shards/{shard_id}.shard"


def parse_provider_ref(ref: str) -> tuple[str, str]:
    """(store id, shard id); refuses anything else (absolute paths, traversal, foreign layouts)."""
    m = _PROVIDER_REF.match(ref)
    if m is None:
        raise ValueError(f"unsafe or malformed shard reference {ref!r}")
    return m.group("store"), m.group("shard")


class BlockLocator(ContractModel):
    """Physical location of one block inside its shard (``ActivationBlock.locator``). Encoding semantics: the logical
    bytes are the native tensor bits of the block's rows, row ``i`` holding the ``i``-th smallest logical position,
    each row ``hidden_size`` elements, little-endian; the physical bytes are those logical bytes after the index's
    lossless codec (identical when there is none)."""

    format: Literal["selfcorr-blocked-native/1"] = BLOCK_FORMAT
    offset: NonNegStrictInt
    length: PosStrictInt                     # physical (encoded) bytes
    logical_nbytes: PosStrictInt             # rows x hidden x element size
    physical_sha256: Sha256Hex
    row_order: Literal["ascending_logical_position"] = "ascending_logical_position"
    byte_order: Literal["little"] = "little"


def block_id(capture_manifest_id: str, attempt_id: Optional[str], layer: int, positions: PositionSet,
             logical_dtype: str, hidden_size: int, logical_sha256: str) -> str:
    """Logical block identity: independent of the shard, offset, codec and container (lossless copies keep it)."""
    return artifact_id("activation_block", {"manifest": capture_manifest_id, "attempt": attempt_id, "layer": layer,
                                            "positions": [list(r) for r in positions.ranges], "dtype": logical_dtype,
                                            "hidden": hidden_size, "logical_sha256": logical_sha256})


class BlockCommitRecord(ContractModel):
    """Journal entry of one durable block in one shard (written after the block bytes were fsynced)."""

    kind: Literal["activation_block_commit"] = "activation_block_commit"
    version: Literal[1] = 1
    commit_id: str = Field(pattern=r"^abcmt_[0-9a-f]{24}$")
    store_id: str = Field(pattern=STORE_ID_PATTERN)
    shard_id: str = Field(pattern=SHARD_ID_PATTERN)
    sequence: NonNegStrictInt                 # order of the block inside the shard
    capture_manifest_id: str = Field(pattern=CAP_PATTERN)     # the (planned) capture identity the block belongs to
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    attempt_id: str = Field(pattern=ATT_PATTERN)
    session_id: str = Field(min_length=1)
    source_forwards: list[NonNegStrictInt]    # original forwards that produced the rows (sorted, unique)
    encoding: StoredEncoding
    hidden_size: PosStrictInt
    block: ActivationBlock
    storage_transaction_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "BlockCommitRecord":
        if self.commit_id != commit_id_of(self):
            raise ValueError("commit_id must be derived from the record content")
        if self.block.shard_id != self.shard_id:
            raise ValueError("the block names another shard")
        if self.block.sha256 is None:
            raise ValueError("a committed block carries its authoritative logical checksum")
        if self.block.shape[1] != self.hidden_size:
            raise ValueError("block hidden dimension differs from the record")
        BlockLocator.model_validate(self.block.locator)
        if self.block.block_id != block_id(self.capture_manifest_id, self.attempt_id, self.block.layer,
                                           self.block.positions, self.encoding.logical_dtype, self.hidden_size,
                                           self.block.sha256):
            raise ValueError("block_id is not the logical identity of its coordinates and logical checksum")
        if self.source_forwards != sorted(set(self.source_forwards)) or not self.source_forwards:
            raise ValueError("source forwards are a sorted, unique, non-empty list")
        if not self.encoding.preserves_native_bits:
            raise ValueError("original activations are stored losslessly in their native bits (D-148)")
        return self

    @property
    def locator(self) -> BlockLocator:
        return BlockLocator.model_validate(self.block.locator)


def commit_id_of(rec: BlockCommitRecord | dict) -> str:
    data = rec.model_dump(mode="json") if isinstance(rec, ContractModel) else dict(rec)
    data.pop("commit_id", None)
    return artifact_id("activation_block_commit", {"content": content_digest(data)})


GROUP_COMMIT_KIND = "activation_group_commit"
GROUP_COMMIT_VERSION = 1
GROUP_RECORD_FORMAT = f"{GROUP_COMMIT_KIND}/{GROUP_COMMIT_VERSION}"
GROUP_FILE_PREFIX = "group-"
#: journal entry formats the supported local backend reads (anything else fails closed)
SUPPORTED_JOURNAL_FORMATS = frozenset({("activation_block_commit", 1), (GROUP_COMMIT_KIND, GROUP_COMMIT_VERSION)})


class CommitmentBounds(ContractModel):
    """The effective grouped-commitment configuration a group record was written under (P1-D1). Logical bytes are
    native tensor bytes; physical bytes are the encoded bytes on disk - two independent bounds. The age is a flush
    TRIGGER measured from the admission of the group's first block, never a commitment deadline."""

    mode: Literal["group_commit"] = "group_commit"
    max_blocks: PosStrictInt
    max_logical_bytes: PosStrictInt
    max_physical_bytes: PosStrictInt
    age_trigger_s: Optional[float] = Field(default=None, gt=0)


def group_id_of(data: "GroupCommitRecord | dict") -> str:
    d = data.model_dump(mode="json") if isinstance(data, ContractModel) else dict(data)
    d.pop("group_id", None)
    return artifact_id("activation_group_commit", {"content": content_digest(d)})


def group_file_name(first_sequence: int, last_sequence: int) -> str:
    return f"{GROUP_FILE_PREFIX}{first_sequence:08d}-{last_sequence:08d}.json"


class GroupCommitRecord(ContractModel):
    """ONE immutable journal entry committing several consecutive blocks of one shard at once (P1-D2, format
    ``activation_group_commit/1``). It embeds the complete per-block :class:`BlockCommitRecord` of every constituent
    (each with its own logical and physical SHA-256, byte range and logical coordinates), so the group establishes its
    exact inventory; no constituent is committed unless this record exists. Validation is structural and complete -
    but a record that validates is still only a CLAIM: recovery and readers verify every constituent's bytes against
    the digests carried here and never derive expected digests from surviving bytes."""

    kind: Literal["activation_group_commit"] = GROUP_COMMIT_KIND
    version: Literal[1] = GROUP_COMMIT_VERSION
    group_id: str = Field(pattern=r"^agrpc_[0-9a-f]{24}$")
    store_id: str = Field(pattern=STORE_ID_PATTERN)
    shard_id: str = Field(pattern=SHARD_ID_PATTERN)
    storage_transaction_id: str = Field(min_length=1)
    first_sequence: NonNegStrictInt
    last_sequence: NonNegStrictInt
    payload_start: NonNegStrictInt
    payload_end: NonNegStrictInt
    logical_nbytes: PosStrictInt
    commitment: CommitmentBounds
    records: list[BlockCommitRecord]

    @model_validator(mode="after")
    def _check(self) -> "GroupCommitRecord":
        if self.group_id != group_id_of(self):
            raise ValueError("group_id must be derived from the record content")
        if self.storage_transaction_id != f"{self.shard_id}/{group_file_name(self.first_sequence, self.last_sequence)}":
            raise ValueError("group storage transaction id does not name its shard and sequence range")
        recs = self.records
        if not recs or [r.sequence for r in recs] != list(range(self.first_sequence, self.last_sequence + 1)):
            raise ValueError("group records must be exactly the consecutive sequences first..last")
        if len(recs) > self.commitment.max_blocks:
            raise ValueError("group holds more blocks than its commitment bound")
        if any(r.shard_id != self.shard_id or r.store_id != self.store_id for r in recs):
            raise ValueError("a constituent record names another shard or store")
        if len({r.block.block_id for r in recs}) != len(recs):
            raise ValueError("duplicate block in one group")
        coords: set = set()
        end, logical = self.payload_start, 0
        for r in recs:
            loc = BlockLocator.model_validate(r.block.locator)
            if loc.offset != end:
                raise ValueError(f"constituent byte ranges are not contiguous and ordered at sequence {r.sequence}")
            end = loc.offset + loc.length
            logical += loc.logical_nbytes
            for p in r.block.positions.iter_positions():
                key = (r.capture_manifest_id, r.attempt_id, r.block.layer, p)
                if key in coords:
                    raise ValueError(f"duplicate activation coordinate {key[1:]} in one group")
                coords.add(key)
        if end != self.payload_end:
            raise ValueError("group payload end does not match its constituents")
        if logical != self.logical_nbytes:
            raise ValueError("group logical byte count does not match its constituents")
        if logical > self.commitment.max_logical_bytes:
            raise ValueError("group logical bytes exceed its commitment bound")
        if self.payload_end - self.payload_start > self.commitment.max_physical_bytes:
            raise ValueError("group physical bytes exceed its commitment bound")
        return self


class ShardBlockEntry(ContractModel):
    block_id: str = Field(min_length=1)
    commit_id: str = Field(pattern=r"^abcmt_[0-9a-f]{24}$")
    offset: NonNegStrictInt
    length: PosStrictInt
    physical_sha256: Sha256Hex


class ShardManifest(ContractModel):
    kind: Literal["activation_shard_manifest"] = "activation_shard_manifest"
    version: Literal[1] = 1
    store_id: str = Field(pattern=STORE_ID_PATTERN)
    shard_id: str = Field(pattern=SHARD_ID_PATTERN)
    format_tag: Literal["selfcorr-blocked-native/1"] = BLOCK_FORMAT
    size_bytes: NonNegStrictInt
    sha256: Sha256Hex                        # physical checksum of the whole shard file
    blocks: list[ShardBlockEntry]

    @model_validator(mode="after")
    def _check(self) -> "ShardManifest":
        end = 0
        ids = set()
        for b in sorted(self.blocks, key=lambda b: b.offset):
            if b.offset < end:
                raise ValueError(f"shard {self.shard_id}: block byte ranges overlap at {b.offset}")
            end = b.offset + b.length
            if b.block_id in ids:
                raise ValueError(f"shard {self.shard_id}: duplicate block {b.block_id}")
            ids.add(b.block_id)
        if end > self.size_bytes:
            raise ValueError(f"shard {self.shard_id}: a block extends beyond the shard ({end} > {self.size_bytes})")
        return self


# -- storage failure evidence (separate from observation failures; M4.1 deferred case B) ----------------------------

StorageFailureClass = Literal["storage_io", "storage_integrity", "transfer_integrity", "backpressure_timeout",
                              "cancelled", "unclassified"]
StorageOperation = Literal["transfer", "write", "verify", "commit", "publish_shard", "publish_index",
                           "publish_record", "drain"]


class FailureDetection(ContractModel):
    """When/where the failure was detected and reported (not when its data were produced)."""

    stage: Literal["after_forward", "session_close", "finalization", "recovery", "copy"]
    session_id: Optional[str] = None
    forward_index: Optional[NonNegStrictInt] = None     # producer-side forward at whose boundary it was observed


class StorageFailureRecord(ContractModel):
    """One storage-side failure. ``affected`` are coordinates whose transfer/write operation failed (their data were
    produced by ``source_forwards``, at or before detection); ``disabled_scope`` are coordinates captured after the
    storage component was disabled by this failure (never attempted). Both are exact per-layer scopes for ONE attempt.
    ``isolated_from_generation`` is True only for classified storage failures: the writer holds independently owned
    copies and no reference to model state, so the model forward, sampling and RNG are unaffected (M5-D4, D-209)."""

    classification: StorageFailureClass
    reason: str = Field(min_length=1)
    operation: StorageOperation
    operation_id: str = Field(min_length=1)            # the transfer/write job
    storage_transaction_id: Optional[str] = None       # block / shard transaction when one existed
    source_forwards: list[NonNegStrictInt] = []         # forwards that produced ``affected``
    affected: list[LayerPositions] = []
    disabled_scope: list[LayerPositions] = []
    detection: FailureDetection
    component_disabled: Literal["none", "storage"] = "none"
    attempts: PosStrictInt = 1
    isolated_from_generation: bool
    error: str = ""

    @model_validator(mode="after")
    def _check(self) -> "StorageFailureRecord":
        for name, scope in (("affected", self.affected), ("disabled_scope", self.disabled_scope)):
            if [x.layer for x in scope] != sorted({x.layer for x in scope}):
                raise ValueError(f"{name} is sorted by layer, one entry per layer")
        if self.source_forwards != sorted(set(self.source_forwards)):
            raise ValueError("source forwards are sorted and unique")
        if bool(self.affected) != bool(self.source_forwards):
            raise ValueError("affected coordinates name the forwards that produced them (and only then)")
        if self.disabled_scope and self.component_disabled != "storage":
            raise ValueError("a disabled scope exists only when the failure disabled the storage component")
        if self.classification == "unclassified" and self.isolated_from_generation:
            raise ValueError("an unclassified storage failure is never established as isolated from generation")
        if self.classification == "cancelled" and self.component_disabled != "none":
            raise ValueError("cancellation does not disable a component")
        return self

    def affected_set(self) -> dict[int, PositionSet]:
        return {x.layer: x.positions for x in self.affected}

    def disabled_set(self) -> dict[int, PositionSet]:
        return {x.layer: x.positions for x in self.disabled_scope}


def storage_failure_problems(f: StorageFailureRecord, prompt_tokens: Optional[int]) -> list[str]:
    """Provenance consistency of one storage failure (M4.1 deferred case B): the declared source forwards are exactly
    the forwards that produced the affected coordinates; detection never precedes production; coordinates in the
    disabled scope were produced at or after the detection that disabled storage."""
    out: list[str] = []
    if prompt_tokens is None:
        return out
    produced = sorted({forward_index_of_position(prompt_tokens, p) for x in f.affected
                       for p in x.positions.iter_positions()})
    if produced != f.source_forwards:
        out.append(f"storage failure {f.operation_id}: declared source forwards {f.source_forwards} differ from the "
                   f"forwards that produced the affected coordinates {produced}")
    det = f.detection.forward_index
    if det is not None:
        if f.source_forwards and max(f.source_forwards) > det:
            out.append(f"storage failure {f.operation_id}: detected at forward {det}, before forward "
                       f"{max(f.source_forwards)} produced affected data")
        early = sorted({forward_index_of_position(prompt_tokens, p) for x in f.disabled_scope
                        for p in x.positions.iter_positions() if forward_index_of_position(prompt_tokens, p) < det})
        if early:
            out.append(f"storage failure {f.operation_id}: disabled-scope coordinates of forwards {early[:5]} precede "
                       f"the detection at forward {det} that disabled storage")
    return out


# -- trace-level storage record --------------------------------------------------------------------------------------


class UnstoredScope(ContractModel):
    positions: PositionSet
    storage_failure: NonNegStrictInt                  # index into ActivationStorageRecord.storage_failures
    kind: Literal["affected", "disabled_scope"]


class StoredLayer(ContractModel):
    layer: NonNegStrictInt
    captured: PositionSet                             # captured coordinates (from the capture evidence)
    stored: PositionSet                               # durably stored, verified coordinates
    unstored: list[UnstoredScope] = []
    content_sha256: Optional[Sha256Hex] = None        # sha256 of the stored rows' native bytes in position order

    @model_validator(mode="after")
    def _check(self) -> "StoredLayer":
        if not self.stored.issubset(self.captured):
            raise ValueError(f"layer {self.layer}: stored coordinates that were never captured")
        missing = PositionSet.empty()
        for u in self.unstored:
            if not missing.isdisjoint(u.positions):
                raise ValueError(f"layer {self.layer}: an unstored coordinate is attributed twice")
            missing = missing.union(u.positions)
        if not missing.isdisjoint(self.stored):
            raise ValueError(f"layer {self.layer}: a coordinate cannot be both stored and unstored")
        if self.stored.union(missing) != self.captured:
            raise ValueError(f"layer {self.layer}: every captured coordinate is stored or has a storage failure")
        if (self.content_sha256 is None) != self.stored.is_empty:
            raise ValueError(f"layer {self.layer}: a content digest exists exactly for stored coordinates")
        return self


def logical_content_sha256(capture_manifest_id: str, logical_dtype: Optional[str], hidden_size: int,
                           layers: list[StoredLayer]) -> str:
    """Representation-independent identity of the stored original data: per layer, the stored positions and the
    digest of their native bytes in position order. Invariant under shard/block layout, codec and container."""
    return content_digest({"manifest": capture_manifest_id, "dtype": logical_dtype, "hidden": hidden_size,
                           "layers": [{"layer": x.layer, "positions": [list(r) for r in x.stored.ranges],
                                       "sha256": x.content_sha256} for x in layers]})


class CaptureEvidenceRef(ContractModel):
    kind: Literal["capture_manifest", "interrupted_attempt_evidence"]
    sha256: Sha256Hex                                  # published manifest bytes / canonical evidence digest
    capture_status: Literal["complete", "incomplete", "failed", "not_applicable", "interrupted"]


class StorageRepresentation(ContractModel):
    # M6 (D-255, D-262): "verified_subset" is a verified copy of an explicit coordinate subset of its parent record; it is
    # never a full copy or backup of the parent (its logical content digest differs)
    kind: Literal["original_write", "verified_copy", "repack", "verified_subset"]
    source_store_id: Optional[str] = Field(default=None, pattern=STORE_ID_PATTERN)
    source_record_id: Optional[str] = Field(default=None, pattern=r"^astor_[0-9a-f]{24}$")

    @model_validator(mode="after")
    def _check(self) -> "StorageRepresentation":
        if (self.kind == "original_write") != (self.source_record_id is None):
            raise ValueError("a copy or repack names its source record; the original write has none")
        return self


def storage_record_id(data: dict) -> str:
    payload = {k: v for k, v in data.items() if k not in ("storage_record_id", "provenance")}
    return artifact_id("activation_storage_record", {"content": content_digest(payload)})


@register_record
class ActivationStorageRecord(Record):
    schema_name: Literal["activation_storage_record"] = "activation_storage_record"
    schema_version: Literal[1] = 1

    storage_record_id: str = Field(pattern=r"^astor_[0-9a-f]{24}$")
    store_format: Literal["selfcorr-local-activation-store/1"] = STORE_FORMAT
    store_id: str = Field(pattern=STORE_ID_PATTERN)
    capture_manifest_id: str = Field(pattern=CAP_PATTERN)
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    attempt_id: str = Field(pattern=ATT_PATTERN)
    activation_origin: Literal["original_generation"] = "original_generation"
    capture_evidence: CaptureEvidenceRef
    prompt_token_count: Optional[PosStrictInt] = None
    processed_generated_tokens: Optional[NonNegStrictInt] = None
    views: dict[str, list[NonNegStrictInt]] = {}      # view -> [first, end) logical positions (completed traces)
    hidden_size: PosStrictInt
    encoding: Optional[StoredEncoding]                # None only when nothing is stored
    index_id: Optional[str] = Field(default=None, pattern=r"^aidx_[0-9a-f]{24}$")
    index_sha256: Optional[Sha256Hex] = None
    layers: list[StoredLayer]
    storage_failures: list[StorageFailureRecord] = []
    storage_status: STORAGE_STATUS
    logical_content_sha256: Sha256Hex
    storage_config_sha256: Optional[Sha256Hex] = None
    representation: StorageRepresentation = StorageRepresentation(kind="original_write")
    details: dict[str, JsonValue] = {}
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ActivationStorageRecord":
        if self.storage_record_id != storage_record_id(self.model_dump(mode="json")):
            raise ValueError("storage_record_id must be derived from the record content")
        if [x.layer for x in self.layers] != sorted({x.layer for x in self.layers}):
            raise ValueError("stored layers are sorted and unique")
        stored = sum(x.stored.count for x in self.layers)
        captured = sum(x.captured.count for x in self.layers)
        want = ("not_applicable" if captured == 0 else "complete" if stored == captured
                else "failed" if stored == 0 else "partial")
        if self.storage_status != want:
            raise ValueError(f"storage_status {self.storage_status!r} contradicts the stored coverage ({want!r})")
        if (self.index_id is None) != (stored == 0) or (self.index_id is None) != (self.index_sha256 is None):
            raise ValueError("an index (id and digest together) exists exactly when coordinates are stored")
        if (self.encoding is None) != (stored == 0):
            raise ValueError("the encoding is recorded exactly when coordinates are stored")
        if self.encoding is not None and not self.encoding.preserves_native_bits:
            raise ValueError("original activations are stored losslessly in their native bits (D-148)")
        if self.logical_content_sha256 != logical_content_sha256(
                self.capture_manifest_id, None if self.encoding is None else self.encoding.logical_dtype,
                self.hidden_size, self.layers):
            raise ValueError("logical_content_sha256 does not match the stored layers")
        # exact attribution of every unstored coordinate (per failure, per layer, per kind)
        n = len(self.storage_failures)
        attributed: dict[tuple[int, int, str], PositionSet] = {}
        for x in self.layers:
            for u in x.unstored:
                if u.storage_failure >= n:
                    raise ValueError(f"layer {x.layer}: unstored coordinates reference failure {u.storage_failure}, "
                                     "which does not exist")
                key = (u.storage_failure, x.layer, u.kind)
                attributed[key] = attributed.get(key, PositionSet.empty()).union(u.positions)
        for i, f in enumerate(self.storage_failures):
            for kind, scope in (("affected", f.affected_set()), ("disabled_scope", f.disabled_set())):
                mine = {L: ps for (j, L, k), ps in attributed.items() if j == i and k == kind}
                if scope != mine:
                    raise ValueError(f"storage failure {i} ({f.reason}): its {kind} scope differs from the unstored "
                                     "coordinates attributed to it")
            for problem in storage_failure_problems(f, self.prompt_token_count):
                raise ValueError(problem)
        if self.capture_evidence.kind == "interrupted_attempt_evidence" and self.views:
            raise ValueError("an interrupted attempt has no generation views")
        return self

    def stored_coverage(self) -> dict[int, PositionSet]:
        return {x.layer: x.stored for x in self.layers}
