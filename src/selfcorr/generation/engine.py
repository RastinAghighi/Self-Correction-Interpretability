"""Transformers-only natural decoding engine (M3; D-143, D-145, D-146, D-188 to D-191).

Selected after the M3 comparison with ``model.generate()`` (``docs/M3_TRANSFORMERS_GENERATION_AND_EXECUTION_REPORT.md``
§4): a thin autoregressive loop over the ordinary Hugging Face forward pass. It reuses the model, its attention
implementation, ``DynamicCache`` and the installed Transformers logits warpers; it re-implements only the
loop bookkeeping that ``generate()`` keeps internal:

* **independent sampling state** - one ``torch.Generator`` per sequence (:class:`~.sampling.RowSampler`);
  ``generate()`` draws every row from the global RNG (``torch.multinomial(probs)`` in ``_sample``);
* **no post-termination computation** - a finished row is removed from the batch and from the KV cache
  (``DynamicCache.batch_select_indices``) before the next forward; ``generate()`` keeps forwarding finished rows with
  pad tokens. Inactive-row computations therefore never happen here (Q2, D-146), and the only excluded physical
  computation is artificial left padding in the prefill, which is counted;
* **emitted vs processed accounting** - the token sampled last is emitted but never fed back unless the same
  execution continues (D-146 terminal token);
* **standard and extended views of one execution** - a row assigned an extension *before* generation keeps its live
  KV cache and generator at the standard boundary and continues; a natural termination is never extended;
* **live continuation** - :meth:`DecodingSession.run` can stop at a boundary and be called again; the next call
  resumes from the retained cache and generator state (no re-prefill, no reseeding);
* **execution observation** (the M4 seam) - :class:`ExecutionObserver` receives a :class:`ForwardContext` before
  and after every forward: per physical row its sequence/attempt identity, batch and cache row, phase, the logical
  positions processed and the tensor columns holding them, padding columns, and the view segment. Only metadata is
  passed; no tensors are copied or retained, and ``output_hidden_states`` is never requested.

Position conventions (logical = index into ``prompt_token_ids + generated_token_ids``): the prefill processes
``[0, P)``; generated token ``k`` sits at logical position ``P + k`` and is processed by decode forward ``k + 1``
(whose output predicts token ``k + 1``). Physical position ids follow ``generate()``: ``attention_mask.cumsum - 1``
for real tokens, ``0`` for (masked) left padding, then ``+1`` per decode step. Physical coordinates are provenance only.

M3.1 corrections (D-194 to D-205):

* **controlled execution** (D-200) - a :class:`DecodingSession` (and every ``run`` that continues it) executes only a model
  authorized by :func:`~.models.authorize_offline_model` (an unchanged random-weight fixture from
  ``build_tiny_model``, CPU, within the offline bounds) and only within :data:`OFFLINE_WORKLOAD_LIMITS`, or (TV-I2.2)
  a model from verified files under its technical authority and envelope (:mod:`.authority`); the check
  happens before the first forward, so a direct session cannot bypass the executor's refusal;
* **failure-aware observer lifecycle** (D-203) - each forward gets an identity (``session_id``, ``forward_index``) allocated
  before the observer is called and never reused; ``before_forward`` -> model forward -> ``after_forward``; any
  failure calls the optional ``abort_forward(context, failure)`` with its origin (``observer_before_forward``,
  ``model_forward``, ``observer_after_forward``), and the session always ends with the optional
  ``close(summary)``. A secondary abort/cleanup error never replaces the original failure (it is attached as a note
  and listed in the summary). An observer failure is recorded separately from model success (D-198 / D5); the
  session fails closed and never retries anything itself;
* **forward-time execution phase** (D-204) - besides the logical ``segment`` (which view a processed token belongs to), each
  row carries ``execution_phase`` (``prompt_prefill`` | ``standard`` | ``continuation``), determined from the row's
  own state at the forward (prefix-local): a forward is a continuation forward when the row had already emitted its
  standard boundary, i.e. the forward exists only because an extension was preassigned. The standard view's boundary
  token is therefore logically ``standard`` but physically processed in the ``continuation`` phase.

M4 (D-208 to D-218):

* **attach** - an observer with an ``attach(model, session_id)`` method (the original-activation capture,
  :mod:`selfcorr.activations.capture`) is attached after authorization and before the first forward; an attach
  failure is a capture failure before any model forward (origin ``observer_attach``);
* **hook interruption** - an exception raised inside the model forward by an observer's hook is
  :class:`ObserverHookError`; it is recorded with origin ``observer_hook`` (never as a model failure) and fails the
  session closed like every other unclassified observer failure;
* **per-sequence observation** - an observer with ``sequence_observation(sequence_id)`` reports each sequence's
  observation outcome: ``complete``, ``isolated_failure`` (only explicitly classified capture-only failures that left
  every model forward completed; generation continued) or ``failed``. Generic observers keep the M3 semantics;
* **failure evidence** - a failed sequence keeps its partial emitted/processed counts and exact partial ids as
  failure evidence (never as a completed generation).

What this module does not do: store tensors (M5), schedule continuous batching, persist
or restore a KV cache across processes, or decide any production batch size or cap (D-160).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional, Protocol, Sequence

from ..contracts.common import SamplingParams
from ..errors import ConfigError, SafetyGateError
from .authority import VerifiedModel, authorize_model, workload_problems
from .models import authorize_offline_model
from .sampling import RowSampler

ENGINE_ID = "selfcorr-transformers-decoding-loop"
ENGINE_VERSION = "1"
ENGINE = f"{ENGINE_ID}/{ENGINE_VERSION}"
SCRIPTED_ENGINE = "selfcorr-scripted-execution/1"

Phase = Literal["prefill", "decode"]
ExecutionPhase = Literal["prompt_prefill", "standard", "continuation"]
FailureOrigin = Literal["observer_attach", "observer_before_forward", "observer_hook", "model_forward",
                        "observer_after_forward", "observer_close", "execution"]
ObservationStatus = Literal["not_observed", "complete", "isolated_failure", "failed"]

# Current offline technical workload bounds for actual model execution (not scientific limits; D-160 stays OPEN).
OFFLINE_WORKLOAD_LIMITS = {"max_batch_rows": 64, "max_new_tokens": 4096, "max_prompt_tokens": 4096}


# -- requests and outcomes -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SequenceRequest:
    sequence_id: str                     # the generation attempt id
    assignment_id: str
    prompt_token_ids: tuple[int, ...]
    sampling: SamplingParams             # max_new_tokens = this attempt's total cap
    standard_boundary: int               # generated tokens in the standard view (== cap unless extension assigned)
    seed: int
    generation_kind: Literal["natural", "controlled"] = "natural"
    # TV-I2.2: the ids of a controlled technical feed, one per assigned position. They are fixed before execution and
    # selected INSTEAD of a sample; the model's logits stay what they are and the generator is never used.
    controlled_ids: Optional[tuple[int, ...]] = None

    def __post_init__(self) -> None:
        ids = self.prompt_token_ids
        if not ids or any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in ids):
            raise ConfigError(f"{self.sequence_id}: prompt_token_ids must be non-empty non-negative ints")
        if not 0 < self.standard_boundary <= self.sampling.max_new_tokens:
            raise ConfigError(f"{self.sequence_id}: the standard boundary must lie within the generation cap")
        fed = self.controlled_ids
        if (self.generation_kind == "controlled") != (fed is not None):
            raise ConfigError(f"{self.sequence_id}: a controlled feed, and only that, names its ids")
        if fed is not None and (len(fed) != self.sampling.max_new_tokens or any(type(t) is not int or t < 0
                                                                                for t in fed)):
            raise ConfigError(f"{self.sequence_id}: a controlled feed names one non-negative id per assigned position")

    @property
    def extension_assigned(self) -> bool:
        return self.sampling.max_new_tokens > self.standard_boundary


@dataclass(frozen=True)
class ViewRecord:
    kind: Literal["standard_boundary", "extended"]
    generated_token_end: int
    processed_at_boundary: int           # generated tokens processed when the boundary was reached
    termination: str                     # eos | max_new_tokens
    right_censored: bool
    processed_after_boundary: int        # view tokens processed later by the same execution's continuation


@dataclass
class SequenceOutcome:
    sequence_id: str
    assignment_id: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: list[int]
    termination: str                     # eos | max_new_tokens | error
    processed_generated_tokens: int
    views: list[ViewRecord]
    seed: int
    rng_draws: int
    rng_state_digest: Optional[str]
    engine: str
    batch_size: int
    batch_row: int
    prefill_forwards: int = 0            # forwards that processed this sequence's prompt (1, or 0 if scripted)
    decode_forwards: int = 0             # forwards that processed one of its generated tokens
    padding_columns: int = 0             # artificial left-padding columns computed in its prefill (excluded)
    inactive_row_forwards: int = 0       # post-termination forwards of this row (always 0: rows are compacted)
    prefill_seconds: Optional[float] = None    # whole-batch prefill wall time (shared by the batch)
    decode_seconds: Optional[float] = None     # whole-batch decode wall time until this row finished
    error: Optional[str] = None
    failure_reason: Optional[str] = None       # objective reason code (contracts.collection) when termination=error
    # M3.1: physical batch (session) identity shared by every sequence of the batch; the timings above are
    # measurements of that one batch, never independent per-sequence executions (D-205)
    session_id: Optional[str] = None
    # M3.1 (D-198): observation outcome, separate from the generation outcome
    observation: ObservationStatus = "not_observed"
    failure_origin: Optional[FailureOrigin] = None
    # M4: in-process capture result (activations.capture.SequenceCapture; not durable) and failure evidence of an
    # interrupted sequence (partial counts and exact ids; never a completed generation)
    capture: Optional[Any] = None
    emitted_before_failure: Optional[int] = None
    processed_before_failure: Optional[int] = None
    partial_generated_token_ids: list[int] = field(default_factory=list)
    generation_kind: Literal["natural", "controlled"] = "natural"      # controlled: ids were fed, never sampled

    @property
    def emitted_generated_tokens(self) -> int:
        return len(self.generated_token_ids)

    @property
    def eos_emitted(self) -> bool:
        return self.termination == "eos"


# -- observation (M4 seam) -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RowForward:
    """One physical row of one forward pass, mapped to its logical execution."""

    sequence_id: str
    assignment_id: str
    batch_row: int                       # row index in this forward's input tensor
    cache_row: int                       # row index in the KV cache (identical here: rows are compacted together)
    active: bool                         # always True: finished rows are removed before the next forward
    phase: Phase
    logical_start: int                   # logical positions processed for this row: [logical_start, logical_end)
    logical_end: int
    tensor_start: int                    # input-tensor columns holding them: [tensor_start, tensor_end)
    tensor_end: int
    padding_columns: int                 # columns [0, padding_columns) of this row are artificial padding (prefill)
    prompt_tokens: int
    generated_start: Optional[int]       # generated index processed (decode), None in the prefill
    segment: Literal["prompt", "standard", "extended"]      # LOGICAL view membership of the processed token(s)
    execution_kind: Literal["natural"] = "natural"     # intervention contexts are M1 contracts; not executed in M3
    # attention-mask eligibility: the leading KV-cache columns of this row that are artificial padding (masked out
    # for every forward of the row); everything after them is real context available at this forward
    masked_cache_columns: int = 0
    # M3.1 (D-204): FORWARD-TIME execution phase of this row's computation, decided from the row's state at this
    # forward: prompt_prefill | standard | continuation (the forward exists only because of a preassigned extension)
    execution_phase: ExecutionPhase = "prompt_prefill"

    def logical_position(self, tensor_column: int) -> Optional[int]:
        """Logical position of a column of this row, ``None`` for padding (never an activation)."""
        if not self.tensor_start <= tensor_column < self.tensor_end:
            return None
        return self.logical_start + (tensor_column - self.tensor_start)


@dataclass(frozen=True)
class ForwardContext:
    forward_index: int                   # allocated before the observer is called; never reused within a session
    phase: Phase
    batch_size: int
    input_length: int                    # columns of the input tensor of this forward
    cache_length_before: int             # physical KV-cache length before this forward
    rows: tuple[RowForward, ...]
    session_id: str = ""

    def row(self, batch_row: int) -> RowForward:
        return self.rows[batch_row]

    @property
    def forward_id(self) -> str:
        return f"{self.session_id}#{self.forward_index}"


@dataclass(frozen=True)
class ForwardFailure:
    """Why a forward's observation did not complete. ``model_completed`` says whether the model forward itself
    returned (True only for an ``observer_after_forward`` failure)."""

    forward_id: str
    forward_index: int
    origin: FailureOrigin
    error: str
    model_completed: bool


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    status: Literal["completed", "failed", "aborted"]
    completed_forwards: int              # forwards whose before/model/after sequence completed
    failures: tuple[ForwardFailure, ...]
    secondary_errors: tuple[str, ...]    # abort/cleanup errors that occurred while handling a failure


class ObservationFailure(RuntimeError):
    """An observer callback failed; the original exception is ``__cause__``."""

    def __init__(self, failure: ForwardFailure):
        super().__init__(f"observation failed at {failure.forward_id} ({failure.origin}): {failure.error}")
        self.failure = failure


class ObserverHookError(RuntimeError):
    """Raised by an observer's hook inside the model forward; the original exception is ``__cause__``. The engine
    records it as ``observer_hook`` (the forward was interrupted by observation code, not by the model)."""


class ExecutionObserver(Protocol):
    """M4 seam. ``before_forward``/``after_forward`` are required; ``abort_forward(context, failure)`` and
    ``close(summary)`` are optional and called when present."""

    def before_forward(self, context: ForwardContext) -> None: ...

    def after_forward(self, context: ForwardContext) -> None: ...


class NullObserver:
    def before_forward(self, context: ForwardContext) -> None:
        pass

    def after_forward(self, context: ForwardContext) -> None:
        pass


@dataclass
class RecordingObserver:
    """Technical test instrumentation: keeps forward metadata only (no tensors)."""

    contexts: list[ForwardContext] = field(default_factory=list)      # completed observations only
    aborted: list[tuple[ForwardContext, ForwardFailure]] = field(default_factory=list)
    summaries: list[SessionSummary] = field(default_factory=list)
    _open: Optional[ForwardContext] = None

    def before_forward(self, context: ForwardContext) -> None:
        if self._open is not None:
            raise RuntimeError("nested forward contexts")
        self._open = context

    def after_forward(self, context: ForwardContext) -> None:
        if self._open is not context:
            raise RuntimeError("forward context mismatch")
        self.contexts.append(context)
        self._open = None

    def abort_forward(self, context: ForwardContext, failure: ForwardFailure) -> None:
        self.aborted.append((context, failure))     # partial observation is discarded, never kept as complete
        self._open = None

    def close(self, summary: SessionSummary) -> None:
        self.summaries.append(summary)

    @property
    def current(self) -> Optional[ForwardContext]:
        return self._open

    def processed_positions(self, sequence_id: str) -> list[int]:
        out: list[int] = []
        for ctx in self.contexts:
            for r in ctx.rows:
                if r.sequence_id == sequence_id:
                    out.extend(range(r.logical_start, r.logical_end))
        return out


# -- the decoding session ----------------------------------------------------------------------------------------------


@dataclass
class _Row:
    request: SequenceRequest
    sampler: RowSampler
    tokens: list[int] = field(default_factory=list)
    processed: int = 0
    decode_forwards: int = 0
    padding: int = 0
    standard_view: Optional[ViewRecord] = None
    outcome: Optional[SequenceOutcome] = None
    batch_row_at_start: int = 0


def failure_reason(exc: BaseException) -> str:
    """Objective technical failure code for an execution exception (never an outcome-dependent reason)."""
    import torch

    oom = getattr(torch, "OutOfMemoryError", None)
    if (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower():
        return "out_of_memory"
    if isinstance(exc, KeyboardInterrupt):
        return "process_interrupted"
    return "runtime_exception"


def expected_views(emitted: int, termination: str, standard_boundary: int) -> list[ViewRecord]:
    """The standard/extended views implied by an execution's emitted length and termination (the engine's and the
    scripted fixture's convention; used by acceptance validation). A row that emitted more than the standard boundary
    continued the same execution: its standard view is right-censored at the boundary and its boundary token was
    processed after the boundary."""
    if emitted > standard_boundary:
        return [ViewRecord("standard_boundary", standard_boundary, standard_boundary - 1, "max_new_tokens", True, 1),
                ViewRecord("extended", emitted, emitted - 1, termination, termination == "max_new_tokens", 0)]
    return [ViewRecord("standard_boundary", emitted, max(emitted - 1, 0), termination,
                       termination == "max_new_tokens", 0)]


def _session_id(requests: Sequence[SequenceRequest]) -> str:
    import hashlib

    return "xsess_" + hashlib.sha256("\x1f".join(r.sequence_id for r in requests).encode("utf-8")).hexdigest()[:24]


class DecodingSession:
    """One live batched execution. Rows are compacted as they finish; the KV cache and each row's generator persist
    across :meth:`run` calls, so a run stopped at a boundary continues the same execution.

    Construction and every :meth:`run` call re-establish the offline execution authorization before any forward
    (M3.1 C2). After a failure the session is failed and refuses to run again; :meth:`close` ends the observer
    lifecycle (idempotent)."""

    def __init__(self, model: Any, requests: Sequence[SequenceRequest], *, eos_token_ids: Iterable[int],
                 pad_token_id: int, observer: Optional[ExecutionObserver] = None, session_id: Optional[str] = None):
        import torch

        if not requests:
            raise ConfigError("a decoding session needs at least one sequence")
        ids = [r.sequence_id for r in requests]
        if len(set(ids)) != len(ids):
            raise ConfigError("sequence ids must be unique within a session")
        self._fixture = authorize_model(model)                  # before anything touches the model
        lim = OFFLINE_WORKLOAD_LIMITS
        if isinstance(self._fixture, VerifiedModel):            # its own envelope, narrower under a test identity
            problems = workload_problems(self._fixture, model, requests)
            if problems:
                raise SafetyGateError("workload beyond the technical envelope: " + "; ".join(problems))
        elif len(requests) > lim["max_batch_rows"] or \
                any(r.sampling.max_new_tokens > lim["max_new_tokens"] or
                    len(r.prompt_token_ids) > lim["max_prompt_tokens"] for r in requests):
            raise SafetyGateError(f"offline workload exceeds the current technical bounds {lim}")
        self.model = model
        self.session_id = session_id or _session_id(requests)
        self.status: Literal["open", "failed", "closed"] = "open"
        self.failures: list[ForwardFailure] = []
        self.secondary_errors: list[str] = []
        self.completed_forwards = 0
        self._failure_origin: Optional[str] = None
        self.eos = frozenset(int(t) for t in eos_token_ids)
        if not self.eos:
            raise ConfigError("an EOS token id is required")
        vocabulary = getattr(model.config, "vocab_size", 0)
        for r in requests:
            if r.controlled_ids is not None and (self.eos & set(r.controlled_ids) or max(r.controlled_ids) >= vocabulary):
                raise ConfigError(f"{r.sequence_id}: a controlled feed contains no end-of-sequence id and only ids of "
                                  "the vocabulary")
        self.pad = int(pad_token_id)
        self.observer = observer or NullObserver()
        self.device = next(model.parameters()).device
        self.batch_size = len(requests)
        self._rows = [_Row(r, RowSampler(r.sampling, r.seed, device=str(self.device)), batch_row_at_start=i)
                      for i, r in enumerate(requests)]
        self._live: list[_Row] = list(self._rows)
        self._cache: Any = None
        self._mask = None
        self._next_pos = None
        self._forwards = 0                      # next forward index (allocated before the observer is called)
        self._prefilled = False
        self.prefill_seconds: Optional[float] = None
        self.decode_seconds = 0.0
        self._torch = torch
        self._attached = False

    # -- public API --------------------------------------------------------------------------------------------------

    @property
    def finished(self) -> bool:
        return not self._live

    @property
    def live_sequence_ids(self) -> list[str]:
        """Physical row order of the live rows (row i of the next forward)."""
        return [r.request.sequence_id for r in self._live]

    def emitted(self, sequence_id: str) -> list[int]:
        return list(self._row(sequence_id).tokens)

    def processed(self, sequence_id: str) -> int:
        return self._row(sequence_id).processed

    def rng_state_digest(self, sequence_id: str) -> str:
        return self._row(sequence_id).sampler.state_digest()

    def cache_length(self) -> int:
        return 0 if self._cache is None else int(self._cache.get_seq_length())

    def run(self, until: Optional[int] = None) -> None:
        """Advance until every live row has emitted ``until`` tokens (or its own cap/EOS when ``None``). A
        continuation call is authorized again before its first forward and is refused after a failure."""
        if self.status != "open":
            raise SafetyGateError(f"session {self.session_id} is {self.status}; it cannot run or continue")
        authorized = authorize_model(self.model)
        if authorized is not self._fixture:
            raise SafetyGateError("the session's model is no longer the authorized fixture")
        torch = self._torch
        if not self._prefilled and not self._attached:
            self._attach()
        with torch.inference_mode():
            if not self._prefilled:
                self._prefill()
            while self._live:
                if until is not None and all(len(r.tokens) >= until for r in self._live):
                    return
                self._decode_step()

    def outcomes(self) -> list[SequenceOutcome]:
        if self._live:
            raise RuntimeError("the session has unfinished sequences; call run() to completion first")
        return [r.outcome for r in self._rows]  # type: ignore[misc]

    def fail(self, exc: BaseException) -> None:
        """Mark every live sequence failed (objective technical reason); finished sequences keep their outcome.
        An observer failure is ``capture_failure`` with its origin; the model forward's own success or failure is
        kept in :attr:`failures` (D-198: generation and observation outcomes stay separate)."""
        if isinstance(exc, ObservationFailure):
            reason, origin = "capture_failure", exc.failure.origin
        else:
            reason = failure_reason(exc)
            origin = self.failures[-1].origin if self.failures else "execution"
        msg = f"{type(exc).__name__}: {exc}"[:2000]
        self._failure_origin = origin
        for row in self._live:
            row.outcome = self._outcome(row, "error", [], error=msg, failure=reason, origin=origin)
        self._live = []
        self._cache = None
        self.status = "failed"

    def close(self) -> SessionSummary:
        """End the session (idempotent): release the cache and notify the observer's optional ``close``. A close
        error after a failure is attached to the record as a secondary error; after a success it makes the
        observation of every completed sequence ``failed`` (origin ``observer_close``) without touching the
        generation outcome."""
        if getattr(self, "_summary", None) is not None:
            return self._summary
        failed = self.status == "failed"
        if self._live:            # closed while unfinished (explicit abort): nothing is presented as complete
            for row in self._live:
                row.outcome = self._outcome(row, "error", [], error="session aborted before completion",
                                            failure="process_interrupted", origin="execution")
            self._live = []
            status = "aborted"
        else:
            status = "failed" if failed else "completed"
        self._cache = None
        summary = SessionSummary(self.session_id, status, self.completed_forwards, tuple(self.failures),
                                 tuple(self.secondary_errors))
        close = getattr(self.observer, "close", None)
        close_failed = False
        if close is not None:
            try:
                close(summary)
            except Exception as exc:  # noqa: BLE001 - reported, never hides the original failure
                close_failed = True
                msg = f"observer close failed: {type(exc).__name__}: {exc}"[:2000]
                self.secondary_errors.append(msg)
                if status == "completed":
                    for row in self._rows:
                        if row.outcome is not None and row.outcome.observation in ("complete", "isolated_failure"):
                            row.outcome.observation = "failed"
                            row.outcome.failure_origin = "observer_close"
                summary = SessionSummary(self.session_id, status, self.completed_forwards, tuple(self.failures),
                                         tuple(self.secondary_errors))
        self._refresh_observation(close_failed)
        self.status = "closed" if status == "completed" else "failed"
        self._summary = summary
        self._attach_captures()
        return summary

    def _refresh_observation(self, close_failed: bool) -> None:
        """M4: the final per-sequence observation outcome reported by an observer that tracks it (after its close;
        a close failure can only downgrade an outcome to ``failed``, never upgrade one)."""
        report = getattr(self.observer, "sequence_observation", None)
        if report is None:
            return
        for row in self._rows:
            o = row.outcome
            if o is None or o.termination == "error":
                continue
            new = report(o.sequence_id)
            if close_failed or o.observation == "failed":
                new = "failed"
            o.observation = new
            if new == "failed" and o.failure_origin is None:
                o.failure_origin = "observer_close"

    def _attach_captures(self) -> None:
        result = getattr(self.observer, "result", None)
        if result is None or getattr(self.observer, "session_id", None) is None:
            return
        for row in self._rows:
            if row.outcome is not None:
                row.outcome.capture = result(row.request.sequence_id)

    # -- internals ---------------------------------------------------------------------------------------------------

    def _row(self, sequence_id: str) -> _Row:
        for r in self._rows:
            if r.request.sequence_id == sequence_id:
                return r
        raise KeyError(sequence_id)

    def _segment(self, row: _Row, generated_index: int) -> str:
        return "standard" if generated_index < row.request.standard_boundary else "extended"

    def _next_forward_index(self) -> int:
        idx = self._forwards
        self._forwards += 1                     # allocated once; a failed forward's identity is never reused
        return idx

    def _abort(self, ctx: ForwardContext, origin: str, exc: BaseException, model_completed: bool) -> ForwardFailure:
        failure = ForwardFailure(ctx.forward_id, ctx.forward_index, origin, f"{type(exc).__name__}: {exc}"[:2000],
                                 model_completed)  # type: ignore[arg-type]
        self.failures.append(failure)
        abort = getattr(self.observer, "abort_forward", None)
        if abort is not None:
            try:
                abort(ctx, failure)
            except Exception as secondary:  # noqa: BLE001 - never replaces the original failure
                msg = f"observer abort_forward failed: {type(secondary).__name__}: {secondary}"[:2000]
                self.secondary_errors.append(msg)
                if hasattr(exc, "add_note"):
                    exc.add_note(msg)
        return failure

    def _attach(self) -> None:
        """M4: attach an observer that hooks the model (after authorization, before any forward)."""
        self._attached = True
        attach = getattr(self.observer, "attach", None)
        if attach is None:
            return
        try:
            attach(self.model, self.session_id)
        except Exception as exc:
            failure = ForwardFailure(f"{self.session_id}#attach", -1, "observer_attach",
                                     f"{type(exc).__name__}: {exc}"[:2000], False)
            self.failures.append(failure)
            raise ObservationFailure(failure) from exc

    def _forward(self, ctx, **inputs):
        try:
            self.observer.before_forward(ctx)
        except BaseException as exc:
            failure = self._abort(ctx, "observer_before_forward", exc, False)
            if isinstance(exc, Exception):
                raise ObservationFailure(failure) from exc
            raise
        try:
            out = self.model(**inputs, use_cache=True, logits_to_keep=1)
        except ObserverHookError as exc:
            failure = self._abort(ctx, "observer_hook", exc, False)
            raise ObservationFailure(failure) from exc
        except BaseException as exc:
            self._abort(ctx, "model_forward", exc, False)
            raise
        try:
            self.observer.after_forward(ctx)
        except BaseException as exc:
            failure = self._abort(ctx, "observer_after_forward", exc, True)
            if isinstance(exc, Exception):
                raise ObservationFailure(failure) from exc
            raise
        self.completed_forwards += 1
        return out

    def _prefill(self) -> None:
        torch = self._torch
        t0 = time.perf_counter()
        lengths = [len(r.request.prompt_token_ids) for r in self._live]
        width = max(lengths)
        ids = torch.full((len(self._live), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(self._live), width), dtype=torch.long)
        rows = []
        for i, (row, n) in enumerate(zip(self._live, lengths)):
            ids[i, width - n:] = torch.tensor(row.request.prompt_token_ids, dtype=torch.long)
            mask[i, width - n:] = 1
            row.padding = width - n
            rows.append(RowForward(row.request.sequence_id, row.request.assignment_id, i, i, True, "prefill", 0, n,
                                   width - n, width, width - n, n, None, "prompt", masked_cache_columns=width - n,
                                   execution_phase="prompt_prefill"))
        ids, mask = ids.to(self.device), mask.to(self.device)
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
        ctx = ForwardContext(self._next_forward_index(), "prefill", len(self._live), width, 0, tuple(rows),
                             self.session_id)
        # past_key_values=None: the model creates its default DynamicCache, exactly as generate() does.
        out = self._forward(ctx, input_ids=ids, attention_mask=mask, position_ids=positions, past_key_values=None)
        self._cache = out.past_key_values
        self._mask = mask
        self._next_pos = mask.sum(-1)
        self._prefilled = True
        logits = out.logits[:, -1, :].to(dtype=torch.float32)
        del out
        self.prefill_seconds = time.perf_counter() - t0
        self._sample_and_update(logits)

    def _decode_step(self) -> None:
        torch = self._torch
        t0 = time.perf_counter()
        cache_len = self.cache_length()
        ids = torch.tensor([[r.tokens[-1]] for r in self._live], dtype=torch.long, device=self.device)
        rows = []
        for i, r in enumerate(self._live):
            k = len(r.tokens) - 1                         # generated index being processed (fed back now)
            p = len(r.request.prompt_token_ids) + k
            # forward-time phase (prefix-local): once the row has emitted its standard boundary, any further forward
            # exists only because an extension was preassigned -> continuation
            phase = "continuation" if len(r.tokens) >= r.request.standard_boundary else "standard"
            rows.append(RowForward(r.request.sequence_id, r.request.assignment_id, i, i, True, "decode", p, p + 1,
                                   0, 1, 0, len(r.request.prompt_token_ids), k, self._segment(r, k),
                                   masked_cache_columns=r.padding, execution_phase=phase))
        mask = torch.cat([self._mask, self._mask.new_ones((len(self._live), 1))], dim=-1)
        positions = self._next_pos.reshape(-1, 1)
        ctx = ForwardContext(self._next_forward_index(), "decode", len(self._live), 1, cache_len, tuple(rows),
                             self.session_id)
        out = self._forward(ctx, input_ids=ids, attention_mask=mask, position_ids=positions,
                            past_key_values=self._cache)
        self._mask = mask
        self._cache = out.past_key_values
        self._next_pos = self._next_pos + 1
        for r in self._live:
            r.processed += 1
            r.decode_forwards += 1
            if r.standard_view is not None and r.processed == r.standard_view.generated_token_end:
                # the standard view's boundary token was processed by the continuation (after the boundary)
                v = r.standard_view
                r.standard_view = ViewRecord(v.kind, v.generated_token_end, v.processed_at_boundary, v.termination,
                                             v.right_censored, v.processed_after_boundary + 1)
        logits = out.logits[:, -1, :].to(dtype=torch.float32)
        del out
        self.decode_seconds += time.perf_counter() - t0
        self._sample_and_update(logits)

    def _sample_and_update(self, logits) -> None:
        keep: list[int] = []
        for i, row in enumerate(self._live):
            fed = row.request.controlled_ids
            token = row.sampler.sample(logits[i]) if fed is None else fed[len(row.tokens)]
            row.tokens.append(token)
            n, req = len(row.tokens), row.request
            if token in self.eos:
                self._finish(row, "eos")
            elif n == req.sampling.max_new_tokens:
                self._finish(row, "max_new_tokens")
            else:
                if n == req.standard_boundary:          # extension assigned: keep the live state and continue
                    row.standard_view = ViewRecord("standard_boundary", n, row.processed, "max_new_tokens", True, 0)
                keep.append(i)
        if len(keep) != len(self._live):
            self._compact(keep)

    def _finish(self, row: _Row, termination: str) -> None:
        n = len(row.tokens)
        if row.processed != n - 1:   # pragma: no cover - invariant of the loop
            raise RuntimeError(f"{row.request.sequence_id}: processed {row.processed} != emitted - 1")
        final = ViewRecord("standard_boundary" if row.standard_view is None else "extended", n, row.processed,
                           termination, termination == "max_new_tokens", 0)
        views = [final] if row.standard_view is None else [row.standard_view, final]
        row.outcome = self._outcome(row, termination, views)

    def _observation(self, row: _Row, termination: str) -> str:
        if isinstance(self.observer, NullObserver):
            return "not_observed"
        if termination == "error":
            return "failed"
        report = getattr(self.observer, "sequence_observation", None)
        return report(row.request.sequence_id) if report is not None else "complete"

    def _outcome(self, row: _Row, termination: str, views: list, *, error: Optional[str] = None,
                 failure: Optional[str] = None, origin: Optional[str] = None) -> SequenceOutcome:
        req = row.request
        failed = termination == "error"
        return SequenceOutcome(
            sequence_id=req.sequence_id, assignment_id=req.assignment_id, prompt_token_ids=req.prompt_token_ids,
            generated_token_ids=list(row.tokens) if termination != "error" else [], termination=termination,
            processed_generated_tokens=row.processed if termination != "error" else 0, views=views, seed=req.seed,
            rng_draws=row.sampler.draws, rng_state_digest=row.sampler.state_digest(), engine=ENGINE,
            batch_size=self.batch_size, batch_row=row.batch_row_at_start,
            prefill_forwards=1 if self._prefilled else 0, decode_forwards=row.decode_forwards,
            padding_columns=row.padding, inactive_row_forwards=0, prefill_seconds=self.prefill_seconds,
            decode_seconds=self.decode_seconds, error=error, failure_reason=failure, session_id=self.session_id,
            observation=self._observation(row, termination), failure_origin=origin,
            emitted_before_failure=len(row.tokens) if failed else None,
            processed_before_failure=row.processed if failed else None,
            partial_generated_token_ids=list(row.tokens) if failed else [], generation_kind=req.generation_kind)

    def _compact(self, keep: list[int]) -> None:
        torch = self._torch
        self._live = [self._live[i] for i in keep]
        if not keep:
            self._cache = None
            return
        index = torch.tensor(keep, dtype=torch.long, device=self.device)
        self._cache.batch_select_indices(index)
        self._mask = self._mask[index]
        self._next_pos = self._next_pos[index]


# -- executors -----------------------------------------------------------------------------------------------------------


class TransformersExecutor:
    """Runs sequence requests through :class:`DecodingSession` in fixed-size chunks (a technical batch size; the
    production GPU batch size is unset, D-160). Every session failure becomes per-sequence error outcomes."""

    backend = "hf_transformers"
    engine = ENGINE

    def __init__(self, model: Any, tokenizer: Any, *, batch_size: int = 1, precision: str,
                 observer_factory: Optional[Any] = None, model_id: str, model_revision: Optional[str],
                 tokenizer_revision: Optional[str], capture: Optional[Any] = None,
                 capture_storage: Optional[Any] = None):
        if tokenizer.pad_token_id is None:
            raise ConfigError("tokenizer has no pad_token_id")
        if batch_size < 1:
            raise ConfigError("batch_size must be positive")
        # M3 fail-closed boundary (D-192): pinned/pretrained subject-model execution is not authorized. A model loaded
        # from pretrained files carries a name or path; a declared model or tokenizer revision means pinned weights.
        if getattr(getattr(model, "config", None), "_name_or_path", "") or model_revision or tokenizer_revision:
            raise SafetyGateError("pretrained subject-model execution is not authorized in M3 (only scripted fixtures "
                                  "and random-weight tiny models run offline)")
        authorize_offline_model(model)    # M3.1 C2: controlled construction, not caller-supplied labels
        self.model, self.tokenizer, self.batch_size, self.precision = model, tokenizer, batch_size, precision
        self.observer_factory = observer_factory
        self.model_id, self.model_revision, self.tokenizer_revision = model_id, model_revision, tokenizer_revision
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        eos = eos if eos is not None else tokenizer.eos_token_id
        self.eos_ids = frozenset([eos] if isinstance(eos, int) else eos)
        self.device = str(next(model.parameters()).device)
        self.attn_implementation = getattr(getattr(model, "config", None), "_attn_implementation", None)
        self.dtype = str(next(model.parameters()).dtype).replace("torch.", "")
        # M4: original activation capture (activations.capture.CaptureConfig). One bounded in-process sink is shared
        # by every session of this executor, so the executor's total captured data is bounded. M4.1 C2: the config
        # is an immutable snapshot bound here (read-only accessors below); the plan is re-derived and compared before
        # every session, so no later change can reach a model forward. M4.1 C6: the limits of the sink actually
        # constructed are part of the execution identity.
        self._capture = None
        self._capture_plan: Optional[str] = None
        self._capture_sink = None
        self.capture_measurements: list[dict] = []
        if capture is not None:
            from ..activations.capture import BoundedCaptureSink, CaptureConfig

            if not isinstance(capture, CaptureConfig):
                raise ConfigError(f"capture must be a CaptureConfig, not {type(capture).__name__}")
            if observer_factory is not None:
                raise ConfigError("an executor runs either the original-activation capture or a generic observer")
            cfg = model.config
            self._capture = capture
            self._capture_plan = capture.plan_sha256(int(cfg.num_hidden_layers), int(cfg.hidden_size))
            if capture_storage is None:
                self._capture_sink = BoundedCaptureSink(max_vectors=capture.max_vectors, max_bytes=capture.max_bytes)
            else:
                # M5 (D-229): incremental storage-backed sink; the in-memory sink stays the reference backend
                from ..activations.store.sink import CaptureStorage

                if not isinstance(capture_storage, CaptureStorage):
                    raise ConfigError("capture_storage must be an activations.store.CaptureStorage")
                self._capture_sink = capture_storage.make_sink(max_vectors=capture.max_vectors,
                                                               max_bytes=capture.max_bytes)
        elif capture_storage is not None:
            raise ConfigError("capture storage needs the original-activation capture")
        self._capture_storage = capture_storage

    @property
    def capture(self):
        return self._capture

    @property
    def capture_plan_sha256(self) -> Optional[str]:
        return self._capture_plan

    @property
    def capture_policy_id(self) -> Optional[str]:
        return None if self._capture is None else self._capture.policy_id

    @property
    def capture_sink(self):
        return self._capture_sink

    @property
    def capture_storage(self):
        return self._capture_storage

    @property
    def capture_storage_identity(self) -> Optional[dict]:
        """Effective storage configuration of the sink actually used (bound to the execution identity only when
        storage is used, so M3/M4 identities are unchanged)."""
        st = self._capture_storage
        if st is None:
            return None
        return {"config_sha256": st.config_sha256, "store_role": st.store.role,
                "store_format": "selfcorr-local-activation-store/1"}

    @property
    def capture_sink_limits(self) -> Optional[dict]:
        """Limits of the sink actually used (not merely requested)."""
        sink = self._capture_sink
        return None if sink is None else {"max_vectors": sink.max_vectors, "max_bytes": sink.max_bytes}

    def check_capture_binding(self) -> None:
        """Re-derive the effective capture plan and sink limits and refuse before any model forward if they differ
        from what was bound at construction (defense in depth; the configuration is immutable)."""
        if self._capture is None:
            return
        cfg = self.model.config
        plan = self._capture.plan_sha256(int(cfg.num_hidden_layers), int(cfg.hidden_size))
        if plan != self._capture_plan:
            raise SafetyGateError("the effective capture plan differs from the plan bound before execution (D-213)")
        if (self._capture_sink.max_vectors, self._capture_sink.max_bytes) != (self._capture.max_vectors,
                                                                            self._capture.max_bytes):
            raise SafetyGateError("the capture sink limits differ from the bound capture configuration")

    def authorize(self) -> None:
        authorize_offline_model(self.model)

    def execute(self, requests: Sequence[SequenceRequest]) -> list[SequenceOutcome]:
        out: list[SequenceOutcome] = []
        for start in range(0, len(requests), self.batch_size):
            chunk = list(requests[start:start + self.batch_size])
            observer = self.observer_factory() if self.observer_factory else None
            if self._capture is not None:
                from ..activations.capture import OriginalActivationCapture

                self.check_capture_binding()      # raises before the session exists: no forward runs
                observer = OriginalActivationCapture(self._capture, sink=self._capture_sink,
                                                     expected_plan_sha256=self._capture_plan)
            session = DecodingSession(self.model, chunk, eos_token_ids=self.eos_ids,
                                      pad_token_id=self.tokenizer.pad_token_id, observer=observer)
            try:
                session.run()
            except Exception as exc:  # noqa: BLE001 - objective technical failure, preserved per attempt
                session.fail(exc)
            finally:
                session.close()       # observer cleanup on success, failure and interruption alike
            if self._capture is not None:
                self.capture_measurements.append({"session_id": session.session_id, **observer.measurements()})
            out.extend(session.outcomes())
        return out


class ScriptedExecutor:
    """Controlled natural-generation fixture: scripted token sequences per prompt (exact ids, no model). Accounting
    follows the same conventions as the engine (the last emitted token is never processed; a natural EOS before the
    standard boundary is never extended). ``failures`` injects objective technical failures per attempt id."""

    backend = "scripted_fixture"
    engine = SCRIPTED_ENGINE
    precision = "fp32"
    device = "cpu"
    attn_implementation = None
    dtype = "float32"

    def __init__(self, scripts: dict[tuple[int, ...], list[int]], *, eos_token_id: int, model_id: str,
                 model_revision: Optional[str] = None, tokenizer_revision: Optional[str] = None,
                 failures: Optional[dict[str, str]] = None, batch_size: int = 1):
        self.scripts, self.eos = {tuple(k): list(v) for k, v in scripts.items()}, int(eos_token_id)
        self.model_id, self.model_revision, self.tokenizer_revision = model_id, model_revision, tokenizer_revision
        self.failures = dict(failures or {})
        self.batch_size = int(batch_size)
        self.eos_ids = frozenset([self.eos])
        self.calls: list[str] = []
        self.batches: list[list[str]] = []

    def authorize(self) -> None:
        """Scripted fixtures execute no model (explicit test interface)."""

    def execute(self, requests: Sequence[SequenceRequest]) -> list[SequenceOutcome]:
        out = []
        self.batches.append([r.sequence_id for r in requests])
        sid = _session_id(requests)
        for i, req in enumerate(requests):
            self.calls.append(req.sequence_id)
            reason = self.failures.get(req.sequence_id)
            script = self.scripts.get(tuple(req.prompt_token_ids))
            if reason is None and script is None:
                reason = "runtime_exception"
            if reason is not None:
                out.append(SequenceOutcome(req.sequence_id, req.assignment_id, req.prompt_token_ids, [], "error", 0, [],
                                           req.seed, 0, None, self.engine, len(requests), i,
                                           error=f"scripted failure: {reason}", failure_reason=reason,
                                           session_id=sid, failure_origin="execution"))
                continue
            cap, std = req.sampling.max_new_tokens, req.standard_boundary
            stop = next((k for k, t in enumerate(script) if t == self.eos), None)
            tokens = script[:stop + 1] if stop is not None else list(script)
            tokens = tokens[:cap]
            n = len(tokens)
            term = "eos" if tokens and tokens[-1] == self.eos else "max_new_tokens"
            if term == "max_new_tokens" and n != cap:
                raise ConfigError(f"{req.sequence_id}: script ends without EOS before the cap")
            views = expected_views(n, term, std)
            out.append(SequenceOutcome(req.sequence_id, req.assignment_id, req.prompt_token_ids, tokens, term, n - 1,
                                       views, req.seed, 0, None, self.engine, len(requests), i,
                                       decode_forwards=0, prefill_forwards=0, session_id=sid))
        return out
