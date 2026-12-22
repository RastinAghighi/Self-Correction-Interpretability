"""Verified original-coordinate activation retrieval (M7-D2, M7-D3; D-288, D-289).

Every downstream activation is resolved through the M5 :class:`~selfcorr.activations.store.reader.ActivationReader`
(published record -> digest-checked index -> independently verified blocks) and the M6 verification checkpoint
(:class:`~selfcorr.contracts.retention_obligations.CopyVerificationRecord`). A :class:`SourceBinding` binds, for ONE
trace, the store actually read, its published storage record, the capture manifest (digest-checked against the
record) and a CURRENT streaming verification of exactly that store and record; it refuses:

* another trace, attempt, capture manifest, storage artifact or logical content;
* a checkpoint of another store, a synthetic stand-in checkpoint (it never authorizes reading real payload), or a
  subset checkpoint that was not compared with its source record;
* non-natural evidence: replayed / reconstructed origins and pre- or post-intervention capture points are never
  natural activations (D-216, D-297); a capture site other than ``resid_post`` (decoder block output before the final
  norm, D-218);
* shifted coordinates: prompt length or processed-token accounting that disagrees between manifest and record.

Coordinates are zero-based: generated position ``p`` of a trace with prompt length ``P`` is full-sequence position
``P + p``; that state processed generated token ``p`` and predicts token ``p + 1``. ``p`` must be below the processed
generated-token count (the terminal emitted token was never processed and has no activation, D-146). Physical batch
rows, cache columns and padding are execution provenance only and never enter the coordinate.

**Strict** consumption requires every requested (row, layer) to be verified and available and returns one tensor or
raises :class:`StrictRetrievalRefused` - no row is dropped, zero-filled, replayed or substituted from another layer or
position. **Diagnostic** consumption reports every coordinate's status instead and never returns a completed tensor
for incomplete evidence.

Physical I/O is scheduled separately from logical order: requests are grouped by (capture, layer, block), every
needed block is read and verified once per batch, decoded blocks may be reused within an explicit byte bound
(``max_cache_bytes``), and rows are written back into the requested logical order. The verification checkpoint is
point-in-time (D-272): corruption after it surfaces as a block verification failure at read time, which strict
consumption refuses; nothing re-reads the whole store per batch and no expiry period is invented.

M7.1 corrections:

* **Exact physical delivery** (C3, D-309). Declared storage and verification coverage are not evidence that a slot
  was filled: every planned (row, layer) slot must receive EXACTLY one row from a verified block. A slot without a
  delivering block is ``not_delivered`` (strict consumption refuses; diagnostic mode reports it and returns no
  completed tensor); a second delivery of a slot is an inconsistent index and is refused in both modes. No
  unwritten, arbitrary or zero-filled value is ever returned. Counters keep ``unavailable_coordinates`` (the evidence
  says the coordinate is not available) apart from ``failed_coordinates`` (corrupt block, missing or duplicate
  delivery). :meth:`ActivationReader.index` returns a deep copy, so a caller cannot mutate the reader's cached
  authoritative index.
* **Original versus physical record** (C5, D-310). A request names either the record of the artifact actually read
  (``storage_record_id`` of the bound record) or, for a retained subset, the ORIGINAL record it was source-linked to
  and compared with (``rec.representation.source_record_id == verification.source_record_id`` and
  ``compared_with_source_record``); both identities stay explicit and nothing else is accepted.
* **Payload** (C4, D-308): ``peak_live_payload_bytes`` includes the computation-dtype copy that coexists with the
  native batch during conversion.

M7.3 (F2; D-321) - payload inside ONE fetch, counted in tensor payload bytes with aliases counted once:

* the fetch keeps no reference to a decoded block (nor a row view, which would keep the whole block's storage alive)
  once its rows are copied out: a new block coexists only with the batch rows and the declared cache;
* strict mode holds the native batch, then native + computation copy while converting. Diagnostic mode holds one
  separately allocated native clone per verified row (``FetchResult.partial``, always returned) and, when every
  coordinate was delivered, assembles ``x`` from them DIRECTLY in the computation dtype, so rows + ``x`` coexist and no
  third, native, assembled copy exists;
* ``peak_live_payload_bytes`` is the maximum of these sums, each including the cache content at that moment and the
  caller's ``live_bytes``. Not included: byte buffers inside the M5 reader while it reads and decodes one block
  (encoded bytes and decode temporaries), earlier results kept by the caller, metadata, and process RSS.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from ..activations.store.backend import CorruptActivationData
from ..activations.store.encoding import ELEMENT_BYTES
from ..activations.store.reader import ActivationReader
from ..contracts.positions import PositionSet
from ..errors import SafetyGateError
from ..research.eligibility import STREAMING_METHODS
from .representation import RepresentationSpec


class RetrievalRefused(SafetyGateError):
    """Evidence does not bind (wrong trace, artifact, checkpoint, coordinates or capture state)."""


class StrictRetrievalRefused(RetrievalRefused):
    """A strict request contains unavailable, unverified or corrupt coordinates; nothing is returned."""

    def __init__(self, message: str, status: dict):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class RetrievalRequest:
    key: str                                  # caller's reference id (observation id, SAE reference, window slot)
    trace_id: str
    generated_position: int
    capture_manifest_id: str
    storage_record_id: str                    # record of the VERIFIED artifact (original, copy or subset)
    verification_id: str
    prompt_token_count: Optional[int] = None
    attempt_id: Optional[str] = None


def request_for(obs, *, key: Optional[str] = None, generated_position: Optional[int] = None) -> RetrievalRequest:
    """The retrieval request of a :class:`ScientificObservation` (optionally at another position of the same
    trace, e.g. a window slot)."""
    return RetrievalRequest(key=key or obs.observation_id, trace_id=obs.trace_id,
                            generated_position=obs.generated_position if generated_position is None
                            else generated_position, capture_manifest_id=obs.capture_manifest_id,
                            storage_record_id=obs.storage_record_id, verification_id=obs.verification_id,
                            prompt_token_count=obs.prompt_token_count, attempt_id=obs.attempt_id)


@dataclass
class SourceBinding:
    store: object
    reader: ActivationReader
    record: object
    manifest: object
    verification: object

    @property
    def trace_id(self) -> str:
        return self.record.trace_id


def check_natural_original(manifest) -> None:
    """Natural original-generation capture at resid_post only (D-216, D-218, D-297)."""
    if manifest.activation_origin != "original_generation":
        raise RetrievalRefused(f"{manifest.capture_manifest_id}: activation origin {manifest.activation_origin!r} is "
                               "never substituted for an original activation")
    if manifest.capture_point != "natural" or manifest.intervention_context_id is not None:
        raise RetrievalRefused(f"{manifest.capture_manifest_id}: capture point {manifest.capture_point!r} is not a "
                               "natural activation (pre/post-intervention evidence never enters natural populations)")
    if manifest.policy.hook_site != "resid_post":
        raise RetrievalRefused(f"{manifest.capture_manifest_id}: capture site {manifest.policy.hook_site!r} is not "
                               "resid_post (decoder block output before the final norm)")


def bind_source(store, capture_manifest_id: str, *, verification, manifest, strict: bool = True) -> SourceBinding:
    """Bind one trace's verified original activation evidence in ``store`` (see the module docstring)."""
    from ..contracts.retention_obligations import CopyVerificationRecord

    reader = ActivationReader(store, strict=strict)
    rec = reader.record(capture_manifest_id)
    if manifest.capture_manifest_id != capture_manifest_id:
        raise RetrievalRefused("the capture manifest belongs to another capture")
    ActivationReader._check_manifest(rec, manifest)          # digest binding of record and manifest (M5)
    check_natural_original(manifest)
    if not isinstance(verification, CopyVerificationRecord):
        raise RetrievalRefused("retrieval requires a CopyVerificationRecord checkpoint")
    if verification.method not in STREAMING_METHODS:
        raise RetrievalRefused(f"verification method {verification.method!r} does not establish current availability "
                               "of real stored payload (a synthetic checkpoint never authorizes a read)")
    problems = []
    if not (rec.trace_id == manifest.trace_id == verification.trace_id):
        problems.append("trace identity differs between record, manifest and verification")
    if rec.attempt_id != manifest.attempt_id:
        problems.append("generation attempt differs between record and manifest")
    if verification.capture_manifest_id != capture_manifest_id:
        problems.append("the verification is of another capture")
    if verification.store_id != store.store_id:
        problems.append("the verification checkpoint is of another store than the one read")
    if verification.storage_record_id != rec.storage_record_id:
        problems.append("the verification is of another storage artifact")
    if verification.logical_content_sha256 != rec.logical_content_sha256:
        problems.append("the verification is of different logical content")
    if verification.representation != rec.representation.kind:
        problems.append("verification and record disagree on the stored representation")
    if rec.representation.kind == "verified_subset" and not (
            verification.source_record_id == rec.representation.source_record_id
            and verification.compared_with_source_record):
        problems.append("a retained subset is read only with source-linked evidence compared with its source record")
    if rec.prompt_token_count != manifest.prompt_token_count or \
            rec.processed_generated_tokens != manifest.processed_generated_tokens:
        problems.append("shifted coordinates: prompt length / processed tokens differ between record and manifest")
    if rec.hidden_size != manifest.hidden_size:
        problems.append("hidden size differs between record and manifest")
    if problems:
        raise RetrievalRefused(f"{capture_manifest_id}: " + "; ".join(problems))
    return SourceBinding(store=store, reader=reader, record=rec, manifest=manifest, verification=verification)


@dataclass
class RetrievalCounters:
    requests: int = 0
    requested_coordinates: int = 0
    retrieved_coordinates: int = 0
    unavailable_coordinates: int = 0
    requested_logical_bytes: int = 0
    physical_bytes_read: int = 0
    decoded_bytes: int = 0
    blocks_read: int = 0
    block_cache_hits: int = 0
    failed_coordinates: int = 0              # corrupt block, missing or duplicate physical delivery
    peak_live_payload_bytes: int = 0
    timed_seconds: Optional[float] = None     # measured only when instrumentation is enabled

    @property
    def read_amplification(self) -> Optional[float]:
        """decoded bytes / requested logical bytes (None when nothing was requested)."""
        return self.decoded_bytes / self.requested_logical_bytes if self.requested_logical_bytes else None

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["read_amplification"] = self.read_amplification
        return d


@dataclass
class FetchResult:
    keys: list[str]
    layers: tuple
    x: Optional[object]                       # [n, layers, hidden] only when EVERY coordinate is available
    status: dict = field(default_factory=dict)  # (key, layer) -> status for every unavailable coordinate
    partial: dict = field(default_factory=dict)  # diagnostic mode: (key, layer) -> verified row

    @property
    def complete(self) -> bool:
        return self.x is not None


def _rank(ps: PositionSet, p: int) -> int:
    k = 0
    for a, b in ps.ranges:
        if a <= p < b:
            return k + (p - a)
        k += b - a
    raise KeyError(p)


def _record_identities(b: SourceBinding) -> tuple:
    """The storage-record identities a request may name for binding ``b``: the record read and, for a source-linked
    retained subset compared with its source, the original record (M7.1, D-310)."""
    rec, v = b.record, b.verification
    ids = (rec.storage_record_id,)
    if rec.representation.kind == "verified_subset" and v.compared_with_source_record and \
            rec.representation.source_record_id is not None and \
            v.source_record_id == rec.representation.source_record_id:
        ids += (rec.representation.source_record_id,)
    return ids


class ActivationRetriever:
    """Strict or diagnostic retrieval of ``representation`` for requests over bound sources (one per trace)."""

    def __init__(self, bindings: Mapping[str, SourceBinding], representation: RepresentationSpec, *,
                 mode: str = "strict", max_cache_bytes: int = 0, instrument: bool = False):
        if mode not in ("strict", "diagnostic"):
            raise ValueError("mode is 'strict' or 'diagnostic'")
        self.bindings, self.rep, self.mode, self.instrument = dict(bindings), representation, mode, instrument
        self.max_cache_bytes = int(max_cache_bytes)
        self._cache: OrderedDict = OrderedDict()
        self._cache_bytes = 0
        self.counters = RetrievalCounters()
        self.width = ELEMENT_BYTES[representation.source_dtype]
        for t, b in self.bindings.items():
            m, r = b.manifest, b.record
            bad = []
            if t != b.trace_id:
                bad.append("binding keyed by another trace")
            if (m.model_id, m.model_revision, m.num_layers) != (representation.model_id, representation.model_revision,
                                                                representation.num_layers):
                bad.append("model identity differs from the representation")
            if r.hidden_size != representation.hidden_size:
                bad.append("hidden size differs from the representation")
            if r.encoding is None or r.encoding.logical_dtype != representation.source_dtype:
                bad.append("stored dtype differs from the representation")
            if bad:
                raise RetrievalRefused(f"{t}: " + "; ".join(bad))

    # -- block cache ---------------------------------------------------------------------------------------------
    def _block(self, b: SourceBinding, block, live: int):
        hit = self._cache.get(block.block_id)
        if hit is not None:
            self._cache.move_to_end(block.block_id)
            self.counters.block_cache_hits += 1
            return hit
        rows = b.reader.read_block(b.record.capture_manifest_id, block.block_id)   # verified independently
        nbytes = block.positions.count * self.rep.hidden_size * self.width
        self.counters.blocks_read += 1
        self.counters.physical_bytes_read += int(block.locator["length"])
        self.counters.decoded_bytes += nbytes
        self._note_live(live + nbytes)
        if nbytes <= self.max_cache_bytes:
            while self._cache and self._cache_bytes + nbytes > self.max_cache_bytes:
                _, (_r, n) = self._cache.popitem(last=False)
                self._cache_bytes -= n
            self._cache[block.block_id] = (rows, nbytes)
            self._cache_bytes += nbytes
            return rows, nbytes
        return rows, nbytes

    def _note_live(self, payload: int) -> None:
        """Record simultaneously live tensor payload: ``payload`` plus the decoded blocks the cache holds now."""
        self.counters.peak_live_payload_bytes = max(self.counters.peak_live_payload_bytes,
                                                    payload + self._cache_bytes)

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    # -- coordinate checks ------------------------------------------------------------------------------------------
    def _check_request(self, r: RetrievalRequest):
        b = self.bindings.get(r.trace_id)
        if b is None:
            return None, "no bound verified source for the trace"
        rec, v = b.record, b.verification
        if r.capture_manifest_id != rec.capture_manifest_id or r.storage_record_id not in _record_identities(b):
            raise RetrievalRefused(f"{r.key}: the request names another capture or storage artifact than the bound "
                                   "source (incorrect trace or artifact)")
        if r.verification_id != v.verification_id:
            raise RetrievalRefused(f"{r.key}: the request is bound to verification {r.verification_id}, the source to "
                                   f"{v.verification_id}")
        if r.attempt_id is not None and r.attempt_id != rec.attempt_id:
            raise RetrievalRefused(f"{r.key}: generation attempt differs from the stored capture")
        if r.prompt_token_count is not None and r.prompt_token_count != rec.prompt_token_count:
            raise RetrievalRefused(f"{r.key}: prompt length {r.prompt_token_count} differs from the stored capture's "
                                   f"{rec.prompt_token_count} (shifted coordinates)")
        if r.generated_position < 0:
            return b, "negative generated position (prompt tokens are not generated positions)"
        if r.generated_position >= rec.processed_generated_tokens:
            return b, "not_processed (emitted-but-unprocessed or beyond the trajectory: no original activation)"
        return b, None

    def fetch(self, requests: Sequence[RetrievalRequest], *, live_bytes: int = 0) -> FetchResult:
        import torch

        t0 = time.perf_counter() if self.instrument else None
        layers = tuple(self.rep.layers)
        n, H = len(requests), self.rep.hidden_size
        keys = [r.key for r in requests]
        if len(set(keys)) != len(keys):
            raise RetrievalRefused("duplicate request keys in one fetch")
        self.counters.requests += n
        self.counters.requested_coordinates += n * len(layers)
        self.counters.requested_logical_bytes += n * len(layers) * H * self.width
        status: dict = {}
        plan: dict = {}
        for i, r in enumerate(requests):
            b, why = self._check_request(r)
            if why is not None:
                for L in layers:
                    status[(r.key, L)] = why
                continue
            full = b.record.prompt_token_count + r.generated_position
            by_layer = {x.layer: x for x in b.record.layers}
            for li, L in enumerate(layers):
                x = by_layer.get(L)
                if x is None:
                    status[(r.key, L)] = "layer_not_captured"
                elif full not in b.verification.stored_positions(L):
                    status[(r.key, L)] = ("stored_not_verified" if full in x.stored else
                                          "captured_not_stored" if full in x.captured else "not_captured")
                elif full not in x.stored:
                    raise RetrievalRefused(f"{r.key}: verified position {full} is not stored per the record "
                                           "(inconsistent evidence)")
                else:
                    plan.setdefault((b.record.capture_manifest_id, L, r.trace_id), []).append((i, li, full))
        if status and self.mode == "strict":
            self.counters.unavailable_coordinates += len(status)
            first = next(iter(status.items()))
            raise StrictRetrievalRefused(f"{len(status)} requested coordinate(s) unavailable (first {first[0]}: "
                                         f"{first[1]}); strict consumption refuses partial results", status)
        unavailable = len(status)
        dtype = getattr(torch, self.rep.source_dtype)
        strict = self.mode == "strict"
        out = torch.empty((n, len(layers), H), dtype=dtype) if strict else None
        filled = [[0] * len(layers) for _ in range(n)]     # deliveries per slot: exactly one is required
        failed: dict = {}                                  # (key, layer) -> corrupt / not_delivered
        partial: dict = {}                     # diagnostic mode: every verified row by (key, layer)
        live = live_bytes + n * len(layers) * H * self.width
        self._note_live(live)
        for (cap, L, trace), items in sorted(plan.items()):             # physical schedule: capture, layer, block
            b = self.bindings[trace]
            idx = b.reader.index(cap)
            want = PositionSet.of(f for _, _, f in items)
            for blk in sorted((x for x in idx.blocks if x.layer == L and not x.positions.isdisjoint(want)),
                              key=lambda x: x.positions.ranges[0][0]):
                try:
                    rows, _n = self._block(b, blk, live)
                except CorruptActivationData as exc:
                    for i, li, f in items:
                        if f in blk.positions:
                            failed[(keys[i], L)] = f"corrupt: {exc}"
                            filled[i][li] = -1                     # attempted; never a delivery
                    if strict:
                        self.counters.unavailable_coordinates += unavailable
                        self.counters.failed_coordinates += len(failed)
                        raise StrictRetrievalRefused(f"{cap} layer {L}: block verification failed ({exc}); strict "
                                                     "consumption refuses the batch", {**status, **failed}) from None
                    continue
                for i, li, f in items:
                    if f in blk.positions:
                        if filled[i][li] != 0:
                            self.counters.failed_coordinates += 1
                            raise RetrievalRefused(f"{keys[i]} layer {L}: position {f} delivered by more than one "
                                                   "physical block (inconsistent index); refused")
                        filled[i][li] = 1
                        row = rows[_rank(blk.positions, f)]
                        if strict:
                            out[i, li] = row
                        else:
                            partial[(keys[i], L)] = row.clone()
                rows = row = None    # M7.3-F2.1 (D-321): release the block (and its row view) before the next read
        for (cap, L, trace), items in plan.items():                    # independent delivery check
            for i, li, f in items:
                if filled[i][li] == 0:
                    failed[(keys[i], L)] = ("not_delivered: no verified physical block delivered this coordinate "
                                            "although the record and checkpoint claim it (inconsistent index)")
        if failed and strict:
            self.counters.failed_coordinates += len(failed)
            first = next(iter(failed.items()))
            raise StrictRetrievalRefused(f"{len(failed)} coordinate(s) without a successful physical delivery (first "
                                         f"{first[0]}: {first[1]}); strict consumption refuses the batch", failed)
        status.update(failed)
        if status:
            self.counters.unavailable_coordinates += unavailable
            self.counters.failed_coordinates += len(failed)
            self.counters.retrieved_coordinates += len(partial)
            out = None
        else:
            comp = self.rep.computation_dtype
            target = dtype if comp == "native" else getattr(torch, comp)
            if not strict:           # M7.3-F2.2 (D-321): one assembly, directly in the computation dtype
                out = torch.empty((n, len(layers), H), dtype=target)
                self._note_live(live + out.numel() * out.element_size())
                for i, k in enumerate(keys):
                    for li, L in enumerate(layers):
                        out[i, li] = partial[(k, L)]
            if sum(map(sum, filled)) != n * len(layers):           # defensive: every slot exactly once
                raise RetrievalRefused("internal delivery accounting mismatch; refused")
            self.counters.retrieved_coordinates += n * len(layers)
            if out.dtype != target:
                conv = out.to(target)                               # explicit downstream conversion only
                self._note_live(live + conv.numel() * conv.element_size())
                out = conv
        if t0 is not None:
            self.counters.timed_seconds = (self.counters.timed_seconds or 0.0) + time.perf_counter() - t0
        return FetchResult(keys=keys, layers=layers, x=out, status=status, partial=partial)
