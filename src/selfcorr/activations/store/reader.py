"""Minimal verified readers over published activation artifacts (M5-D5, M5-D7; D-224, D-226, D-233).

Only a published :class:`~selfcorr.contracts.activation_storage.ActivationStorageRecord` makes an artifact visible:
staging data, commit records and shards without a record are never read as complete. Every read resolves the record,
then the index it binds (digest checked), then reads ONLY the blocks it needs; every block is verified independently
(byte range, physical checksum, lossless decode, logical checksum, shape) before any row is returned. Partial reads
are therefore verifiable without reading the whole trace.

Every requested coordinate gets an explicit status; nothing is ever zero-filled or interpolated:

``available``      stored and verified (the row is returned);
``not_selected``   not selected by the capture policy (needs the capture manifest);
``not_processed``  beyond the processed generated tokens (never computed by the original forward);
``capture_missing``selected and processed but not captured (an observation failure; needs the manifest);
``not_captured``   not captured, reason unknown without the capture manifest;
``not_stored``     captured but not durably stored (attributed to a storage failure in the record);
``outside_view``   outside the requested generation view;
``corrupt``        the block holding it failed verification (strict mode raises instead).

Reads never cross traces: every call names exactly one capture manifest id.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable, Optional

from ...contracts.activation_storage import ActivationStorageRecord
from ...contracts.capture import ActivationBlock, ActivationIndex, CaptureManifest
from ...contracts.positions import PositionSet
from .artifact import LayerDigest, load_block, row_sha256s
from .backend import ActivationStoreError, CorruptActivationData, LocalActivationStore

def manifest_sha256(manifest: CaptureManifest) -> str:
    """Digest of a capture manifest exactly as the collection store publishes it."""
    from ...generation.natural import _bytes

    return hashlib.sha256(_bytes(manifest.to_dict())).hexdigest()


STATUSES = ("available", "not_selected", "not_processed", "capture_missing", "not_captured", "not_stored",
            "outside_view", "corrupt")


class ArtifactUnavailable(ActivationStoreError):
    """No published storage record for the requested capture: nothing is readable (incomplete data never are)."""


@dataclass
class ReadResult:
    capture_manifest_id: str
    layer: int
    positions: list[int]
    status: dict[int, str]
    rows: dict[int, object] = field(default_factory=dict)          # position -> verified tensor row
    detail: dict[int, str] = field(default_factory=dict)            # position -> reason (corrupt, not_stored)
    blocks_read: int = 0
    bytes_read: int = 0

    def available(self) -> list[int]:
        return [p for p in self.positions if self.status[p] == "available"]

    def stack(self):
        """The rows of a fully available read, in request order (refuses partial results: never zero-filled)."""
        import torch

        missing = [p for p in self.positions if self.status[p] != "available"]
        if missing:
            raise ActivationStoreError(f"layer {self.layer}: {len(missing)} requested position(s) are not available "
                                       f"(first {missing[0]}: {self.status[missing[0]]}); use .rows/.status")
        return torch.stack([self.rows[p] for p in self.positions]) if self.positions else None


class ActivationReader:
    def __init__(self, store: LocalActivationStore, *, strict: bool = False):
        self.store, self.strict = store, strict
        self._cache: dict[str, tuple] = {}

    # -- metadata (no tensor reads) -------------------------------------------------------------------------------
    def record(self, capture_manifest_id: str) -> ActivationStorageRecord:
        return self._resolve(capture_manifest_id)[0]

    def metadata(self, capture_manifest_id: str) -> dict:
        rec, _idx = self._resolve(capture_manifest_id)
        return {"capture_manifest_id": rec.capture_manifest_id, "trace_id": rec.trace_id, "attempt_id": rec.attempt_id,
                "storage_record_id": rec.storage_record_id, "storage_status": rec.storage_status,
                "capture_evidence": rec.capture_evidence.model_dump(mode="json"), "hidden_size": rec.hidden_size,
                "logical_dtype": rec.encoding.logical_dtype if rec.encoding else None,
                "encoding": rec.encoding.model_dump(mode="json") if rec.encoding else None,
                "prompt_token_count": rec.prompt_token_count,
                "processed_generated_tokens": rec.processed_generated_tokens, "views": dict(rec.views),
                "layers": [x.layer for x in rec.layers], "storage_failures": len(rec.storage_failures),
                "logical_content_sha256": rec.logical_content_sha256}

    def index(self, capture_manifest_id: str) -> Optional[ActivationIndex]:
        """The published index bound by the record (digest-checked at resolution; None when nothing is stored).
        Additive M7 accessor (D-289): lets a consumer schedule verified block reads without private access. A DEEP COPY
        is returned (M7.1, D-309): mutating it never changes the reader's cached authoritative index."""
        idx = self._resolve(capture_manifest_id)[1]
        return None if idx is None else idx.model_copy(deep=True)

    def coverage(self, capture_manifest_id: str) -> dict[int, dict]:
        rec, _ = self._resolve(capture_manifest_id)
        return {x.layer: {"captured": x.captured, "stored": x.stored,
                          "unstored": {u.storage_failure: u.positions for u in x.unstored}} for x in rec.layers}

    # -- tensor reads --------------------------------------------------------------------------------------------------
    def read_block(self, capture_manifest_id: str, block_id: str):
        rec, idx = self._resolve(capture_manifest_id)
        if idx is None:
            raise ActivationStoreError(f"{capture_manifest_id}: nothing is stored")
        b = next((b for b in idx.blocks if b.block_id == block_id), None)
        if b is None:
            raise ActivationStoreError(f"block {block_id} is not part of {capture_manifest_id}")
        return load_block(self.store, b, idx.encoding, idx.hidden_size)

    def read(self, capture_manifest_id: str, layer: int, positions: Iterable[int], *,
             manifest: Optional[CaptureManifest] = None, view: Optional[str] = None) -> ReadResult:
        """Selected positions of ONE layer of ONE trace (sparse positions allowed)."""
        rec, idx = self._resolve(capture_manifest_id)
        if manifest is not None:
            self._check_manifest(rec, manifest)
        pos = sorted({int(p) for p in positions})
        layer_rec = next((x for x in rec.layers if x.layer == layer), None)
        res = ReadResult(capture_manifest_id, layer, pos, {})
        if layer_rec is None:
            raise ActivationStoreError(f"layer {layer} is not part of {capture_manifest_id}")
        span = rec.views.get(view) if view is not None else None
        if view is not None and span is None:
            raise ActivationStoreError(f"{capture_manifest_id}: unknown view {view!r}")
        processed_end = None if rec.prompt_token_count is None or rec.processed_generated_tokens is None else \
            rec.prompt_token_count + rec.processed_generated_tokens
        expected = manifest.expected_positions if manifest is not None else None
        need: list[ActivationBlock] = []
        for p in pos:
            if span is not None and not (span[0] <= p < span[1]):
                res.status[p] = "outside_view"
            elif p in layer_rec.stored:
                res.status[p] = "available"
            elif p in layer_rec.captured:
                res.status[p] = "not_stored"
                u = next((u for u in layer_rec.unstored if p in u.positions), None)
                if u is not None:
                    f = rec.storage_failures[u.storage_failure]
                    res.detail[p] = f"{u.kind}: storage failure {u.storage_failure} ({f.reason})"
            elif processed_end is not None and p >= processed_end:
                res.status[p] = "not_processed"
            elif expected is not None:
                res.status[p] = "capture_missing" if p in expected else "not_selected"
            else:
                res.status[p] = "not_captured"
        want = [p for p in pos if res.status[p] == "available"]
        if want and idx is not None:
            wanted = PositionSet.of(want)
            for b in idx.blocks:
                if b.layer == layer and not b.positions.isdisjoint(wanted):
                    need.append(b)
        for b in need:
            try:
                rows = load_block(self.store, b, idx.encoding, idx.hidden_size)
            except CorruptActivationData as exc:
                if self.strict:
                    raise
                for p in b.positions.iter_positions():
                    if p in res.status and res.status[p] == "available":
                        res.status[p], res.detail[p] = "corrupt", str(exc)
                continue
            res.blocks_read += 1
            res.bytes_read += int(b.locator["length"])
            for i, p in enumerate(b.positions.iter_positions()):
                if p in res.status and res.status[p] == "available":
                    res.rows[p] = rows[i].clone()
        lost = [p for p in want if p not in res.rows and res.status[p] == "available"]
        if lost:                                     # stored per the record but no block of the index holds them
            raise ActivationStoreError(f"{capture_manifest_id} layer {layer}: positions {lost[:5]} are recorded as "
                                       "stored but no block holds them (inconsistent artifact)")
        return res

    def read_layer(self, capture_manifest_id: str, layer: int, *, verify_digest: bool = True) -> ReadResult:
        """Every stored position of one layer; optionally re-derives the layer content digest (whole-layer check)."""
        rec, _ = self._resolve(capture_manifest_id)
        x = next((x for x in rec.layers if x.layer == layer), None)
        if x is None:
            raise ActivationStoreError(f"layer {layer} is not part of {capture_manifest_id}")
        res = self.read(capture_manifest_id, layer, x.stored.iter_positions())
        if verify_digest and x.content_sha256 is not None and all(s == "available" for s in res.status.values()):
            d = LayerDigest()
            for p, s in zip(res.positions, row_sha256s([res.rows[p] for p in res.positions])):
                d.add(p, s)
            if d.hexdigest() != x.content_sha256:
                raise CorruptActivationData(f"{capture_manifest_id} layer {layer}: layer content digest mismatch")
        return res

    def read_window(self, capture_manifest_id: str, start: int, end: int, *, layers: Optional[Iterable[int]] = None,
                    manifest: Optional[CaptureManifest] = None, view: Optional[str] = None) -> dict[int, ReadResult]:
        """A temporal window [start, end) of one trace, for one or several layers (never crosses traces)."""
        if end < start:
            raise ActivationStoreError("window end precedes its start")
        rec, _ = self._resolve(capture_manifest_id)
        Ls = [x.layer for x in rec.layers] if layers is None else list(layers)
        return {L: self.read(capture_manifest_id, L, range(start, end), manifest=manifest, view=view) for L in Ls}

    def read_layers(self, capture_manifest_id: str, layers: Iterable[int], positions: Iterable[int], **kw) \
            -> dict[int, ReadResult]:
        pos = list(positions)
        return {L: self.read(capture_manifest_id, L, pos, **kw) for L in layers}

    # -- resolution ------------------------------------------------------------------------------------------------------
    def _resolve(self, cap_id: str) -> tuple[ActivationStorageRecord, Optional[ActivationIndex]]:
        hit = self._cache.get(cap_id)
        if hit is not None:
            return hit
        got = self.store.read_record(cap_id)
        if got is None:
            raise ArtifactUnavailable(f"{cap_id}: no published activation storage record (staged or incomplete data "
                                      "are never read)")
        rec, _sha = got
        if rec.store_id != self.store.store_id:
            raise ActivationStoreError(f"{cap_id}: record belongs to another store")
        idx = None
        if rec.index_id is not None:
            idx, isha = self.store.read_index(rec.index_id)
            if isha != rec.index_sha256:
                raise CorruptActivationData(f"{cap_id}: index digest differs from the one bound by the record")
            if idx.capture_manifest_id != cap_id or idx.attempt_id != rec.attempt_id or \
                    idx.hidden_size != rec.hidden_size or idx.encoding != rec.encoding:
                raise CorruptActivationData(f"{cap_id}: index does not match its storage record")
            for s in idx.shards:
                self.store.resolve_shard_ref(s.provider_ref)
        self._cache[cap_id] = (rec, idx)
        return rec, idx

    @staticmethod
    def _check_manifest(rec: ActivationStorageRecord, manifest: CaptureManifest) -> None:
        if manifest.capture_manifest_id != rec.capture_manifest_id:
            raise ActivationStoreError("the capture manifest belongs to another trace")
        if rec.capture_evidence.kind == "capture_manifest":
            if manifest_sha256(manifest) != rec.capture_evidence.sha256:
                raise ActivationStoreError("the capture manifest differs from the one the storage record is bound to")


# -- current verified availability (separate from historical capture evidence) ---------------------------------------


@dataclass
class AvailabilityAssessment:
    """A point-in-time verification of one trace's stored data in one store. It is NOT implied by the capture manifest
    (historical evidence) nor by the storage record (what was durably written): a later read may fail. It becomes
    stale when any shard it verified changed (size or modification time) or when it is older than the caller's
    maximum age."""

    capture_manifest_id: str
    store_id: str
    storage_record_id: str
    checked_at: float                                  # time.time() at the end of the check
    available: bool                                    # every stored block verified
    blocks_verified: int
    bytes_verified: int
    problems: list[str]
    fingerprints: dict[str, list[int]]                 # shard id -> [size, mtime_ns]

    def is_stale(self, store: LocalActivationStore, *, max_age_s: Optional[float] = None,
                 now: Optional[float] = None) -> Optional[str]:
        import time as _t

        if store.store_id != self.store_id:
            return "assessment of another store"
        if max_age_s is not None and (now or _t.time()) - self.checked_at > max_age_s:
            return f"older than {max_age_s} s"
        for sid, fp in self.fingerprints.items():
            try:
                st = store.shard_path(sid).stat()
            except FileNotFoundError:
                return f"shard {sid} no longer exists"
            if [st.st_size, st.st_mtime_ns] != fp:
                return f"shard {sid} changed after the assessment"
        got = store.read_record(self.capture_manifest_id)
        if got is None or got[0].storage_record_id != self.storage_record_id:
            return "the storage record changed"
        return None


def assess_availability(store: LocalActivationStore, capture_manifest_id: str) -> AvailabilityAssessment:
    """Verify every stored block of one trace now (bounded: one block in memory at a time) and fingerprint the shards
    the verification relied on."""
    import time as _t

    reader = ActivationReader(store)
    rec, idx = reader._resolve(capture_manifest_id)
    problems, n, nbytes, fps = [], 0, 0, {}
    for sid in sorted({b.shard_id for b in idx.blocks}) if idx is not None else []:
        try:
            st = store.shard_path(sid).stat()
            fps[sid] = [st.st_size, st.st_mtime_ns]
        except FileNotFoundError:
            problems.append(f"shard {sid} is missing")
    for b in idx.blocks if idx is not None else []:
        try:
            load_block(store, b, idx.encoding, idx.hidden_size)
            n += 1
            nbytes += int(b.locator["length"])
        except CorruptActivationData as exc:
            problems.append(str(exc))
    return AvailabilityAssessment(capture_manifest_id=capture_manifest_id, store_id=store.store_id,
                                  storage_record_id=rec.storage_record_id, checked_at=_t.time(),
                                  available=not problems and (idx is not None or rec.storage_status ==
                                                              "not_applicable"),
                                  blocks_verified=n, bytes_verified=nbytes, problems=problems, fingerprints=fps)
