"""Deterministic, bounded out-of-core activation streaming (M7-D3; D-289).

Three layers are separate:

A. scientific selection and ORDER - the frozen view membership (lightweight references) in the declared
   :class:`~selfcorr.downstream.ordering.OrderingSpec` order, computed once from the membership and seed;
B. physical I/O scheduling - inside :class:`~selfcorr.downstream.retrieval.ActivationRetriever` (grouped by capture,
   layer and block; bounded block reuse; logical order restored);
C. batch delivery - :class:`Batch` objects of at most ``batch_size`` references, with features ``x`` separate from
   labels and weights (labels, weights and audit metadata never enter ``x``).

Only one batch payload (plus the retriever's bounded block cache) is alive at a time; the full activation corpus and an
all-layer training tensor are never materialized. Membership references, the order list and the weight table are
O(view size) metadata (documented limitation; they hold ids, not tensors).

Completion is explicit: a stream that stopped early or failed reports ``partial`` / ``failed`` and
:meth:`ActivationStream.require_complete` refuses to treat it as a complete pass. A :class:`StreamCheckpoint` binds the
stream identity (view, membership, representation, ordering, batch size, transform, weighting) and a digest of exactly
the references delivered so far; resuming from it continues at the next reference without duplication or omission,
and an incompatible identity or a tampered prefix is refused (no silent inheritance of an old checkpoint).

M7.1 corrections:

* **Single pass** (C2.2, D-305). A stream is consumed by exactly one pass: :meth:`ActivationStream.batches` may be
  called once per stream object (a resume is a NEW stream with a checkpoint). :meth:`ActivationStream.require_fresh`
  lets a statistical consumer prove that it starts the pass itself; it then checks that it saw every member exactly
  once (the cumulative completion flag alone is not evidence that one operation processed the population).
* **Bound views** (C2.1, C2.3). :func:`stream_view` records the view id and validates the weight table against the
  view's declared policy and frozen membership (:func:`~selfcorr.downstream.weighting.check_weights`).
* **Payload accounting** (C4, D-308). Every quantity is TENSOR PAYLOAD bytes (element count x element size), never
  process RSS, allocator overhead or total host memory:

  ``native_batch_bytes``          rows x layers x hidden x source-dtype width (the retriever's native batch);
  ``computation_batch_bytes``     the same in the declared computation dtype (equal to native when ``native``);
  ``delivered_batch_bytes``       the tensor ``Batch.x`` handed to the caller (after conversion and any frozen
                                  transformation; normalization delivers float64);
  ``transform_workspace_bytes``   temporaries of the transformation besides its input and output (the float64
                                  copy unless the input already is float64, and the centred intermediate unless
                                  the kind is identity);
  ``pipeline_peak_bound_bytes``   maximum over the sequential phases of one batch (fetch, conversion,
                                  transformation) plus the declared cache. The stream releases its own references
                                  to a delivered batch before the next fetch (M7.1-R4, D-318), so no previous
                                  pipeline-owned batch overlaps. It EXCLUDES the one decoded block that is outside
                                  the cache while it is copied during the fetch (M7.3-F2, D-321); the retriever's
                                  measured ``peak_live_payload_bytes`` includes it, so that measurement never exceeds
                                  this bound plus the largest single decoded block.

  ``max_batch_payload_bytes`` bounds ``delivered_batch_bytes``: an impossible configuration is refused BEFORE any read,
  and every delivered batch is re-measured. Batches retained by the caller are caller-owned and not counted.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Iterator, Literal, Optional, Sequence

from pydantic import Field

from ..contracts.base import ContractModel
from ..contracts.common import NonNegStrictInt
from ..errors import ConfigError, SafetyGateError
from ..storage.ids import content_digest
from .ordering import OrderingSpec, order_ids
from .retrieval import ActivationRetriever, request_for


class StreamRefused(SafetyGateError):
    pass


class StreamCheckpoint(ContractModel):
    stream_identity: str
    next_offset: NonNegStrictInt
    batches_delivered: NonNegStrictInt
    delivered_sha256: str


class StreamCompletion(ContractModel):
    stream_identity: str
    status: Literal["complete", "partial", "failed", "not_started"]
    delivered: NonNegStrictInt
    total: NonNegStrictInt
    batches: NonNegStrictInt
    delivered_sha256: str
    membership_sha256: str
    error: Optional[str] = None
    counters: dict = Field(default_factory=dict)


@dataclass
class Batch:
    index: int
    offset: int                     # logical offset of the first reference in the declared order
    keys: list
    trace_ids: list
    x: object                       # [batch, ordered_layers, hidden] activation-derived features ONLY
    labels: Optional[object] = None   # separate target tensor (int64) or None
    weights: Optional[object] = None  # separate GLOBAL statistical weights (float64) or None


def _key(ref) -> str:
    return getattr(ref, "observation_id", None) or ref.key


def _digest(ids) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(i.encode() + b"\n")
    return h.hexdigest()


def dtype_width(name: str) -> int:
    """Element size in bytes of a torch dtype name (independent of storage encodings)."""
    import torch

    return torch.empty(0, dtype=getattr(torch, name)).element_size()


def payload_accounting(rep, batch_size: int, *, transform_dtype: Optional[str] = None,
                       transform_kind: Optional[str] = None, max_cache_bytes: int = 0,
                       retriever_mode: str = "strict") -> dict:
    """Tensor-payload bytes of ONE full batch (see the module docstring); never a process-memory measurement.

    M7.1-R4 (D-318): the pipeline-owned bound is the maximum over the SEQUENTIAL phases of one batch (fetch,
    dtype conversion, transformation) plus the declared cache, because the stream releases every reference to the
    previous batch before the next fetch: no previous pipeline-owned batch overlaps the next one. Aliases are counted
    once (an untransformed delivery IS the fetched tensor; ``float64 -> float64`` conversion inside the
    transformation is a view).

    M7.3-F2 (D-321): a diagnostic fetch holds its separately allocated native row copies while it assembles the
    result directly in the computation dtype: ``fetch`` is rows + assembled native batch, or - when the dtype changes -
    the rows alone, with rows + converted batch in ``conversion``. The rows are released with the fetch result, before
    the transformation."""
    elems = int(batch_size) * len(rep.layers) * rep.hidden_size
    comp = rep.source_dtype if rep.computation_dtype == "native" else rep.computation_dtype
    native, computation = elems * dtype_width(rep.source_dtype), elems * dtype_width(comp)
    delivered_dtype = transform_dtype or comp
    delivered = elems * dtype_width(delivered_dtype)
    converting = comp != rep.source_dtype
    if transform_dtype is not None:
        kind = transform_kind or "standardize"                  # unknown kind: the widest (conservative) case
        copy = 0 if comp == delivered_dtype else delivered      # input.to(float64): a copy unless already float64
        centred = 0 if kind == "identity" else delivered        # (z - mean) temporary
        result = 0 if kind == "identity" else delivered         # identity delivers z itself
        workspace = copy + centred
        transform_phase = computation + workspace + result
    else:
        workspace, transform_phase = 0, 0
    fetch_phase = native * (2 if retriever_mode == "diagnostic" and not converting else 1)   # rows + native assembly
    conversion_phase = native + computation if converting else 0
    peak = max(fetch_phase, conversion_phase, transform_phase) + int(max_cache_bytes)
    return {"elements": elems, "source_dtype": rep.source_dtype, "computation_dtype": comp,
            "delivered_dtype": delivered_dtype, "native_batch_bytes": native,
            "computation_batch_bytes": computation, "delivered_batch_bytes": delivered,
            "transform_workspace_bytes": workspace, "declared_cache_bytes": int(max_cache_bytes),
            "phase_bytes": {"fetch": fetch_phase, "conversion": conversion_phase, "transform": transform_phase},
            "pipeline_peak_bound_bytes": peak,
            "previous_batch_pipeline_owned_bytes": 0,
            "excluded": ["one uncached decoded block during the fetch (layout-dependent; it overlaps the batch rows "
                         "and the cache, and is included in the retriever's measured peak_live_payload_bytes)",
                         "byte buffers inside the M5 reader while it decodes one block",
                         "caller-retained batches (caller-owned)",
                         "per-observation metadata (O(N))", "process RSS and allocator behaviour"],
            "note": "tensor payload bytes only (element count x element size); releasing a Python reference does "
                    "not imply that memory is returned to the operating system"}


class ActivationStream:
    def __init__(self, refs: Sequence, retriever: ActivationRetriever, *, batch_size: int, ordering: OrderingSpec,
                 population_id: str, membership_sha256: str, identity: dict, weights=None, with_labels: bool = True,
                 max_batch_payload_bytes: Optional[int] = None, transform: Optional[Callable] = None,
                 transform_id: Optional[str] = None, transform_dtype: Optional[str] = None,
                 request_fn: Callable = request_for, view_id: Optional[str] = None,
                 transform_kind: Optional[str] = None):
        if batch_size <= 0:
            raise ConfigError("batch_size must be positive")
        if (transform is None) != (transform_id is None) or (transform is None) != (transform_dtype is None):
            raise ConfigError("a transform is identified (its artifact id is part of the stream identity) and declares "
                              "its output dtype (payload accounting)")
        rep = retriever.rep
        self.payload = payload_accounting(rep, batch_size, transform_dtype=transform_dtype,
                                          transform_kind=transform_kind,
                                          retriever_mode=getattr(retriever, "mode", "strict"),
                                          max_cache_bytes=getattr(retriever, "max_cache_bytes", 0))
        payload = self.payload["delivered_batch_bytes"]
        if max_batch_payload_bytes is not None and payload > max_batch_payload_bytes:
            raise ConfigError(f"a batch of {batch_size} delivers {payload} payload bytes "
                              f"({self.payload['delivered_dtype']}) > the declared bound {max_batch_payload_bytes} "
                              "(refused before any read)")
        by = {_key(r): r for r in refs}
        if len(by) != len(refs):
            raise StreamRefused("duplicate references in the stream membership")
        self.order = order_ids([_key(r) for r in refs], ordering, population_id=population_id)
        self.refs, self.retriever, self.batch_size = by, retriever, int(batch_size)
        self.weights, self.with_labels, self.transform, self.request_fn = weights, with_labels, transform, request_fn
        self.transform_id, self.transform_dtype, self.view_id = transform_id, transform_dtype, view_id
        self.membership_sha256 = membership_sha256
        if weights is not None and weights.membership_sha256 != membership_sha256:
            raise StreamRefused("the weight table belongs to another membership")
        from .weighting import weights_digest

        self.weights_sha256 = weights_digest(weights)
        self.identity = content_digest({**identity, "membership": membership_sha256, "rep": rep.representation_id,
                                        "ordering": ordering.model_dump(mode="json"), "batch_size": self.batch_size,
                                        "transform": transform_id, "with_labels": with_labels,
                                        "weights": None if weights is None else weights.policy.key,
                                        "weights_sha256": self.weights_sha256})
        self.payload_bound_bytes = payload
        self.max_batch_payload_bytes = max_batch_payload_bytes
        self.peak_delivered_batch_bytes = 0
        self._offset = 0
        self._batches = 0
        self._status = "not_started"
        self._claimed = False
        self._error: Optional[str] = None

    def require_fresh(self) -> None:
        """Refuse a stream that was already iterated (partially, completely, failed or claimed by another pass)."""
        if self._claimed or self._status != "not_started" or self._offset or self._batches:
            raise StreamRefused(f"the stream is not fresh (status {self._status}, {self._offset} references already "
                                "delivered): a statistical pass starts its own fresh stream")

    # -- checkpoints -----------------------------------------------------------------------------------------------
    def checkpoint(self) -> StreamCheckpoint:
        return StreamCheckpoint(stream_identity=self.identity, next_offset=self._offset,
                                batches_delivered=self._batches, delivered_sha256=_digest(self.order[:self._offset]))

    def _resume(self, cp: StreamCheckpoint) -> None:
        if cp.stream_identity != self.identity:
            raise StreamRefused("the checkpoint belongs to another stream identity (population, representation, "
                                "transformation, weighting, ordering or batch size changed); it is not inherited")
        if cp.next_offset > len(self.order) or cp.delivered_sha256 != _digest(self.order[:cp.next_offset]):
            raise StreamRefused("the checkpoint's delivered prefix does not match this stream's declared order")
        self._offset, self._batches = cp.next_offset, cp.batches_delivered

    # -- iteration -------------------------------------------------------------------------------------------------
    def batches(self, *, resume: Optional[StreamCheckpoint] = None) -> Iterator[Batch]:
        """The single pass over this stream (a second call is refused: create a new stream, resuming from a
        checkpoint where appropriate)."""
        if self._claimed:
            raise StreamRefused("this stream was already consumed (one pass per stream object)")
        self._claimed = True
        if resume is not None:
            self._resume(resume)
        return self._iterate()

    def _iterate(self) -> Iterator[Batch]:
        import torch

        self._status = "partial"
        try:
            while self._offset < len(self.order):
                ids = self.order[self._offset:self._offset + self.batch_size]
                refs = [self.refs[i] for i in ids]
                res = self.retriever.fetch([self.request_fn(r) for r in refs])
                x = res.x
                if x is None:            # diagnostic retriever: a partial batch is never delivered as data
                    raise StreamRefused(f"batch at offset {self._offset}: {len(res.status)} coordinate(s) unavailable")
                del res                  # M7.1-R4 (D-318): the fetch result is not retained beyond this batch
                if self.transform is not None:
                    x = self.transform(x)        # the pre-transform tensor is released when ``x`` is rebound
                nb = x.numel() * x.element_size()
                expect = self.payload["delivered_batch_bytes"] // self.batch_size * len(ids)
                if nb != expect or (self.max_batch_payload_bytes is not None and nb > self.max_batch_payload_bytes):
                    raise StreamRefused(f"delivered batch payload {nb} B differs from the accounted {expect} B or "
                                        f"exceeds the declared bound {self.max_batch_payload_bytes}")
                self.peak_delivered_batch_bytes = max(self.peak_delivered_batch_bytes, nb)
                labels = torch.tensor([r.label for r in refs], dtype=torch.int64) if self.with_labels else None
                w = None if self.weights is None else torch.tensor([self.weights.weight(i) for i in ids],
                                                                   dtype=torch.float64)
                batch = Batch(index=self._batches, offset=self._offset, keys=list(ids),
                              trace_ids=[r.trace_id for r in refs], x=x, labels=labels, weights=w)
                self._offset += len(ids)
                self._batches += 1
                yield batch
                # M7.1-R4 (D-318): the caller has resumed iteration; drop every generator-owned reference to the
                # delivered batch BEFORE the next fetch allocates (the caller's own references are untouched).
                del batch, x, labels, w, refs
            self._status = "complete"
        except GeneratorExit:
            raise
        except Exception as exc:
            self._status, self._error = "failed", f"{type(exc).__name__}: {exc}"
            raise

    def __iter__(self) -> Iterator[Batch]:
        return self.batches()

    def completion(self) -> StreamCompletion:
        return StreamCompletion(stream_identity=self.identity, status=self._status, delivered=self._offset,
                                total=len(self.order), batches=self._batches,
                                delivered_sha256=_digest(self.order[:self._offset]),
                                membership_sha256=self.membership_sha256, error=self._error,
                                counters={**self.retriever.counters.as_dict(), "payload": dict(self.payload),
                                          "peak_delivered_batch_bytes": self.peak_delivered_batch_bytes})

    def require_complete(self) -> StreamCompletion:
        c = self.completion()
        if c.status != "complete" or c.delivered != c.total:
            raise StreamRefused(f"stream {c.status}: {c.delivered}/{c.total} references delivered; partial progress is "
                                "never a completed consumption")
        return c


def stream_view(view, obs_set, retriever: ActivationRetriever, *, batch_size: int, comparison=None, weights=None,
                normalization=None, with_labels: bool = True, max_batch_payload_bytes: Optional[int] = None
                ) -> ActivationStream:
    """A stream over a frozen :class:`DatasetView` (membership re-checked; representation must match the view)."""
    from .observations import view_observations
    from .readiness import require_m7_operation

    from .observations import check_normalization_compatible, revalidated

    require_m7_operation("offline_downstream_consumption", provenance=view.provenance)
    view = revalidated(view)
    if retriever.rep.representation_id != view.representation_id:
        raise StreamRefused("the retriever delivers another representation than the view declares")
    if (normalization is None) != (view.normalization_id is None) or (
            normalization is not None and normalization.normalization_id != view.normalization_id):
        raise StreamRefused("the view's normalization artifact was not supplied (or another was)")
    obs = view_observations(view, obs_set, comparison)
    if weights is not None:
        from .weighting import check_weights

        check_weights(weights, view, obs)
    transform, tdtype = None, None
    if normalization is not None:
        from .normalization import apply_normalization

        check_normalization_compatible(normalization, representation_id=view.representation_id, task=view.task,
                                       horizon_tokens=view.horizon_tokens)
        tdtype = normalization.output_dtype

        def transform(x, _n=normalization, _r=view.representation_id):
            return apply_normalization(x, _n, representation_id=_r)
    return ActivationStream(obs, retriever, batch_size=batch_size, ordering=view.ordering,
                            population_id=view.population_id, membership_sha256=view.membership_sha256,
                            identity={"view": view.view_id}, weights=weights, with_labels=with_labels,
                            max_batch_payload_bytes=max_batch_payload_bytes, transform=transform,
                            transform_id=view.normalization_id, transform_dtype=tdtype, view_id=view.view_id,
                            transform_kind=normalization.kind if normalization is not None else None)
