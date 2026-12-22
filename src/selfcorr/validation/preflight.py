"""Resource preflight: what an execution would need, and what is not known (M8; D-331, D-343).

Three things are kept apart: ``calculated`` quantities (arithmetic on declared dimensions), ``bound`` quantities
(conservative upper limits used for reservations) and ``observed`` ones (measured on the named basis, valid there).
Everything else is ``unknown`` and stays visible: an estimate with an unknown component can show that something does
NOT fit, but never that it does. Compression is not assumed; tensor payload is not process memory; no hardware,
throughput or price is built in. Nothing here reserves, deletes or runs anything.

M8.1 (D-350): one definition of durable storage (:func:`question_storage`) serves the preflight, the proposed plan limit
and the admission of rounds. It bounds the ENCODED size of the configured storage, block by block, because
incompressible data grows; without a storage configuration that bound is unknown, never zero. Four quantities stay
apart: durable data (cumulative, never returned), work admitted but unwritten, temporary space (a peak, reusable once
the data it held is disposed of) and what is already stored (information: measured free space excludes it already).
"""

from __future__ import annotations

from typing import Literal, Optional

from ..contracts.base import ContractModel
from ..contracts.common import NonNegStrictInt, PosStrictInt
from ..errors import ConfigError

Basis = Literal["calculated", "bound", "observed", "supplied", "unknown"]
Use = Literal["durable", "outstanding", "temporary", "information", "other"]
ELEMENT_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}


class Component(ContractModel):
    name: str
    value: Optional[NonNegStrictInt]
    unit: str
    basis: Basis
    note: str = ""
    use: Use = "other"


class Estimate(ContractModel):
    """Components of one resource. ``known_total`` sums the known ones; it is a total only if nothing is unknown."""

    resource: str
    unit: str
    components: list[Component]
    limit: Optional[NonNegStrictInt] = None

    @property
    def unknown(self) -> list[str]:
        return [c.name for c in self.components if c.value is None]

    @property
    def known_total(self) -> int:
        return sum(c.value for c in self.components if c.value is not None and c.unit == self.unit)

    def total(self, use: Use) -> Optional[int]:
        """The sum of one kind of use; ``None`` while any of its components is unknown."""
        values = [c.value for c in self.components if c.use == use]
        return None if None in values else sum(values)

    @property
    def fits(self) -> Optional[bool]:
        """False when the known part alone exceeds the limit; True only when nothing is unknown; else undecided."""
        if self.limit is None:
            return None
        if self.known_total > self.limit:
            return False
        return None if self.unknown else True

    def text(self) -> str:
        verdict = {True: "fits", False: "DOES NOT FIT", None: "not established"}[self.fits]
        out = [f"{self.resource}: {verdict}; known {self.known_total} {self.unit}"
               + (f" of {self.limit}" if self.limit is not None else " (no limit given)")]
        for c in self.components:
            v = "unknown" if c.value is None else f"{c.value} {c.unit}"
            out.append(f"  {c.name}: {v} [{c.basis}]{' - ' + c.note if c.note else ''}")
        return "\n".join(out) + "\n"


def _c(name, value, basis: Basis = "supplied", note: str = "", unit: str = "bytes", use: Use = "other") -> Component:
    return Component(name=name, value=value, unit=unit, basis="unknown" if value is None else basis, note=note, use=use)


class ModelDims(ContractModel):
    layers: PosStrictInt
    hidden_size: PosStrictInt
    parameters: Optional[PosStrictInt] = None
    kv_heads: Optional[PosStrictInt] = None
    head_dim: Optional[PosStrictInt] = None
    vocab_size: Optional[PosStrictInt] = None
    dtype: Literal["float16", "bfloat16", "float32"]

    @property
    def activation_bytes_per_token(self) -> int:
        """Residual-stream payload of one processed token at every layer, uncompressed in the native dtype."""
        return self.layers * self.hidden_size * ELEMENT_BYTES[self.dtype]


class Workload(ContractModel):
    questions: PosStrictInt
    max_prompt_tokens: PosStrictInt
    max_new_tokens: PosStrictInt
    max_attempts: PosStrictInt
    batch_size: PosStrictInt
    expected_new_tokens: Optional[PosStrictInt] = None      # an expectation, never used for reservations
    capture_prompt: bool

    @property
    def captured_tokens_bound(self) -> int:
        # every emitted token may be processed (the terminal one normally is not): conservative
        return self.max_new_tokens + (self.max_prompt_tokens if self.capture_prompt else 0)


class QuestionStorage(ContractModel):
    """The most durable storage ONE question may take, over all its attempts. ``None``: not established."""

    logical_payload: NonNegStrictInt                   # native activation bytes of one copy
    encoded_payload: Optional[NonNegStrictInt]         # the most they occupy on disk, one copy
    metadata: Optional[NonNegStrictInt]                # records, journals, indexes and manifests, one copy
    copies: PosStrictInt

    @property
    def unestablished(self) -> list[str]:
        return [n for n, v in (("encoded payload", self.encoded_payload), ("metadata and indexes", self.metadata))
                if v is None]

    @property
    def total(self) -> int:
        if self.unestablished:
            raise ConfigError(f"no storage bound: {' and '.join(self.unestablished)} not established (state the storage "
                              "configuration and a metadata allowance; nothing is assumed to be zero)")
        return self.copies * (self.encoded_payload + self.metadata)


def question_storage(*, tokens: int, layers: int, row_bytes: int, attempts: int, copies: int, storage,
                     metadata_bytes: Optional[int]) -> QuestionStorage:
    """``storage`` is the :class:`~selfcorr.activations.store.sink.CaptureStorageConfig` that will be used, or None.
    ``metadata_bytes`` is a declared allowance per question and copy, for every attempt together; the measured use is
    compared with the reservation after each round. No codec, copy count or allowance is chosen here."""
    if copies < 1:
        raise ConfigError("at least one durable copy is planned")
    n = attempts * layers
    return QuestionStorage(logical_payload=n * tokens * row_bytes, copies=copies, metadata=metadata_bytes,
                           encoded_payload=None if storage is None else n * storage.encoded_rows_bound(tokens,
                                                                                                      row_bytes))


def _question_storage(work: Workload, dims: ModelDims, copies: int, storage, metadata: Optional[int]
                      ) -> QuestionStorage:
    return question_storage(tokens=work.captured_tokens_bound, layers=dims.layers, attempts=work.max_attempts,
                            row_bytes=dims.hidden_size * ELEMENT_BYTES[dims.dtype], copies=copies, storage=storage,
                            metadata_bytes=metadata)


def storage_preflight(work: Workload, dims: ModelDims, *, copies: int, free_bytes: Optional[int], storage=None,
                      existing_bytes: Optional[int] = None, protected_bytes: Optional[int] = None,
                      outstanding_reservations: Optional[int] = None, pending_bytes: Optional[int] = None,
                      writer_buffer_bytes: Optional[int] = None, metadata_bytes_per_question: Optional[int] = None,
                      publication_temp_bytes: Optional[int] = None, verification_temp_bytes: Optional[int] = None,
                      observed_encoded_ratio: Optional[float] = None) -> Estimate:
    """New storage against the free space. ``existing_bytes`` and ``protected_bytes`` are already written and thus
    not free; they are shown so that nobody counts them as reclaimable. ``observed_encoded_ratio`` only annotates.
    ``storage`` is the storage configuration that will be used; without it the encoded size is unknown."""
    one = _question_storage(work, dims, copies, storage, metadata_bytes_per_question)
    if protected_bytes is not None and existing_bytes is not None and protected_bytes > existing_bytes:
        raise ConfigError("more protected bytes than existing ones")
    raw = work.questions * one.logical_payload
    encoded = None if one.encoded_payload is None else work.questions * one.encoded_payload
    note = f"{dims.activation_bytes_per_token} bytes per processed token, every attempt at its token limit"
    enc = "the storage configuration is not stated" if storage is None else \
        f"codec {storage.codec or 'none'}, largest possible size of every block"
    if observed_encoded_ratio is not None:
        enc += f"; observed encoded/raw ratio {observed_encoded_ratio:.3f} on the named data only, not used here"
    info = [_c("already written (not free, not reclaimed)", existing_bytes, "observed", unit="bytes (information)",
               use="information"),
            _c("of which protected", protected_bytes, "observed", unit="bytes (information)", use="information")]
    d, w, t = dict(use="durable"), dict(use="outstanding"), dict(use="temporary")
    return Estimate(resource="storage", unit="bytes", limit=free_bytes, components=[
        _c("raw activation payload", raw, "bound", note, **d),
        _c("encoding overhead", None if encoded is None else encoded - raw, "bound", enc, **d),
        _c("additional copies", (raw if encoded is None else encoded) * (copies - 1), "bound",
           f"{copies} copies in total", **d),
        _c("metadata and indexes", None if metadata_bytes_per_question is None else
           metadata_bytes_per_question * work.questions * copies, "supplied", **d),
        _c("work admitted but not yet written", outstanding_reservations, "supplied", **w),
        _c("pending or unverified data", pending_bytes, "supplied", **w),
        _c("writer buffers on disk", writer_buffer_bytes, "supplied", **t),
        _c("temporary publication space", publication_temp_bytes, "supplied", **t),
        _c("verification and repacking space", verification_temp_bytes, "supplied", **t),
        *[c for c in info if c.value is not None]])


def memory_preflight(work: Workload, dims: ModelDims, *, limit_bytes: Optional[int], capture_buffer_bytes: int,
                     writer_queue_bytes: int, decoded_block_bytes: int = 0, downstream_batch_bytes: int = 0,
                     conversion_bytes: int = 0, transform_bytes: int = 0, metadata_bytes: Optional[int] = None,
                     framework_overhead_bytes: Optional[int] = None) -> Estimate:
    """Peak memory of one process, as components. The framework overhead (allocator, runtime, workspace) can only be
    observed; without it the total is not established."""
    el = ELEMENT_BYTES[dims.dtype]
    seq = work.max_prompt_tokens + work.max_new_tokens
    kv = None if None in (dims.kv_heads, dims.head_dim) else \
        2 * dims.layers * dims.kv_heads * dims.head_dim * seq * work.batch_size * el
    logits = None if dims.vocab_size is None else work.batch_size * dims.vocab_size * 4
    return Estimate(resource="memory", unit="bytes", limit=limit_bytes, components=[
        _c("model weights", None if dims.parameters is None else dims.parameters * el, "calculated"),
        _c("key-value cache", kv, "bound", "full batch at the longest sequence"),
        _c("prefill hidden states", work.batch_size * work.max_prompt_tokens * dims.hidden_size * el, "bound",
           "one layer output; attention workspace is framework overhead"),
        _c("last-token logits (float32)", logits, "bound"),
        _c("activation transfer buffers", capture_buffer_bytes, "supplied"),
        _c("writer queues", writer_queue_bytes, "supplied"),
        _c("decoded activation block", decoded_block_bytes, "supplied"),
        _c("downstream batch", downstream_batch_bytes, "supplied"),
        _c("dtype conversion", conversion_bytes, "supplied"), _c("normalization or other transforms",
                                                                 transform_bytes, "supplied"),
        _c("metadata and indexes", metadata_bytes, "supplied"),
        _c("framework overhead", framework_overhead_bytes, "observed", "" if framework_overhead_bytes is not None
           else "tensor payload is not process memory; measure on the target machine")])


def compute_preflight(work: Workload, *, observed_tokens_per_gpu_second: Optional[float] = None,
                      wall_seconds: Optional[int] = None, external_calls: int = 0,
                      price_minor_units_per_gpu_hour: Optional[int] = None) -> list[Component]:
    """Counts are upper bounds over every permitted attempt; time and money exist only with an observed throughput
    and a supplied price."""
    runs = work.questions * work.max_attempts
    prompt, new = runs * work.max_prompt_tokens, runs * work.max_new_tokens
    batches = work.max_attempts * -(-work.questions // work.batch_size)
    gpu = None if not observed_tokens_per_gpu_second else int(-(-(prompt + new) // observed_tokens_per_gpu_second))
    money = None if gpu is None or price_minor_units_per_gpu_hour is None else \
        -(-gpu * price_minor_units_per_gpu_hour // 3600)
    u = lambda n, v, unit, basis="bound", note="": _c(n, v, basis, note, unit)       # noqa: E731
    return [u("questions", work.questions, "questions", "supplied"), u("generation attempts", runs, "attempts"),
            u("prompt tokens", prompt, "tokens"), u("generated tokens", new, "tokens"),
            u("expected generated tokens", None if work.expected_new_tokens is None else
              work.questions * work.expected_new_tokens, "tokens", "supplied", "expectation; never a reservation"),
            u("processed tokens", prompt + new, "tokens"), u("batches", batches, "batches"),
            u("batched model forwards", batches * work.max_new_tokens, "forwards"),
            u("GPU time", gpu, "gpu_seconds", "calculated", "" if gpu is not None else "no observed throughput"),
            u("elapsed time", wall_seconds, "seconds", "supplied"),
            u("external calls", external_calls, "calls", "supplied"),
            u("money", money, "minor units", "calculated", "" if money is not None else "no price supplied")]


def plan_limits(work: Workload, dims: ModelDims, *, copies: int, gpu_seconds: int, external_calls: int = 0,
                money_minor_units: int = 0, currency: Optional[str] = None, storage=None,
                metadata_bytes_per_question: Optional[int] = None):
    """Conservative cumulative limits for an execution-plan PROPOSAL (the owner decides and signs). The storage limit
    is the durable requirement of :func:`storage_preflight`, encoded and with metadata; it is refused while any part of
    it is not established. Temporary space is a property of the machine, not an allowance to approve."""
    from ..contracts.execution_plan import PlanLimits

    runs = work.questions * work.max_attempts
    return PlanLimits(questions=work.questions, generation_attempts=runs, generated_tokens=runs * work.max_new_tokens,
                      storage_bytes=work.questions * _question_storage(work, dims, copies, storage,
                                                                       metadata_bytes_per_question).total,
                      gpu_seconds=gpu_seconds, external_calls=external_calls, money_minor_units=money_minor_units,
                      currency=currency)
