"""Original activation capture during natural generation (M4; D-144 to D-148, D-198, D-203, D-204, D-208 to D-218).

What this module does
---------------------
:class:`OriginalActivationCapture` is an :class:`~selfcorr.generation.engine.ExecutionObserver` that records the
``resid_post`` output of decoder blocks **during the same forward passes that generate the tokens** (no second model
execution, no ``output_hidden_states``). For each forward the engine supplies a
:class:`~selfcorr.generation.engine.ForwardContext` (session/forward identity, per physical row: attempt and
assignment identity, batch row, cache row, logical positions and the tensor columns holding them, padding, view
segment, forward-time execution phase). The observer

1. ``attach`` - authorizes the model again (only controlled offline fixtures, D-200), resolves the decoder blocks
   (``model.model.layers``), verifies each is the model's own decoder-layer module and registers one read-only
   forward hook per expected layer;
2. ``before_forward`` - opens a forward transaction and selects, per row, the logical positions the declared
   physical capture policy selects (prefix-only: from the position and the policy alone, never future text);
3. hook - validates the decoder output structure (the installed Transformers ``LlamaDecoderLayer`` returns the
   residual-stream tensor itself, shape ``(batch, columns, hidden)``), its shape and native dtype, then stages an
   owned CPU copy of each selected ``(row, column)`` vector in the bounded sink. The hook returns ``None``: it never
   replaces or modifies the model output;
4. ``after_forward`` - validates the transaction (every hooked layer observed exactly once) and finalizes the staged
   vectors; an invocation anomaly quarantines them and fails closed (M4.1 C1);
5. ``abort_forward`` - quarantines the transaction's staged vectors (never published as valid because some hooks
   ran) and records the failure;
6. ``close`` - removes every hook and seals the sink.

The raw output of the last decoder block is captured **before** the model-level final RMSNorm (``model.model.norm``),
which Transformers applies after the layer loop; ``hidden_states[-1]`` of ``output_hidden_states`` is post-norm and is
never used.

Position convention: the state at logical position ``p`` is the state after consuming token ``p`` and predicts token
``p + 1``. Generated token ``k`` sits at logical ``P + k`` and is processed by decode forward ``k + 1``; the terminal
emitted token is never processed and has no activation; padding columns and inactive rows are never computed or
captured (rows are compacted at termination, D-197).

Failure classification (D-209; M4.1 C1, C4)
-------------------------------------------
The single shared policy is :data:`selfcorr.contracts.capture.ISOLATED_FAILURE_RULES`; runtime classification, record
validation and acceptance all use it. Only these failures are **isolated capture-only**: their cause is confined to
the capture infrastructure (the sink and its own copies), the hook has not modified the output, and the model forward
completes unchanged, so generation may continue with the affected component disabled:

* ``sink_capacity_exhausted`` (stage ``hook``) - the bounded sink refused a reservation (checked before any
  allocation); the whole capture is disabled from then on (no later coordinate is silently dropped: each is recorded
  missing and attributed to this failure);
* ``sink_write_rejected`` (stage ``hook``) - the sink explicitly rejected a write (no device work); that layer is
  disabled;
* ``staged_data_modified`` (stage ``finalization``) - finalization found that the sink's OWN independently owned copy
  changed since staging; the transaction is quarantined and capture disabled.

Everything else is **unclassified** and fails closed exactly as in M3 (D-203). In particular (M4.1 C1) a hooked
decoder layer that did not fire exactly once in a forward is ``decoder_invocation_anomaly``: an unexpected number of
decoder-block executions may mean non-compliant model execution, and a successful return of ``model.forward`` does not
establish that every internal invariant held. ``after_forward`` quarantines the transaction, records the failure and
raises, so the engine interrupts the generation (origin ``observer_after_forward``). The invocation-count check keeps
running after capture components are disabled (the hooks stay registered precisely so that it can); only staging and
finalization are discontinued. An exception inside the hook is re-raised as
:class:`~selfcorr.generation.engine.ObserverHookError` and interrupts the forward (origin ``observer_hook``);
unsupported decoder output, shape or dtype changes, out-of-memory or device errors while copying, a stale hook
invocation, a failing ``after_forward`` or ``close`` - none of these is ever treated as safely recoverable.

Durability (D-212)
------------------
The sink is in-process memory only. Captured tensors, their coordinates and quarantined vectors exist only while the
process (and the sink) lives; nothing here survives a crash. Durable evidence is limited to the JSON records the
collection store publishes (capture manifest with coverage and failure evidence, completion record, attempt
records). Production transfer, storage, recovery and retention are M5/M6.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Sequence

from ..contracts.capture import (ISOLATED_REASONS, CaptureFailure, CaptureManifest, ExecutionExclusion,
                                 ExecutionLayout, LayerCoverage, LayerPositions, ObservationFailureRecord,
                                 PositionPolicy, capture_manifest_id, capture_plan_digest, completeness_status,
                                 failure_forward_problems, scope_positions, select_positions)
from ..contracts.common import RecordProvenance
from ..contracts.positions import PositionSet
from ..contracts.reasoning_trace import reasoning_trace_id
from ..errors import ConfigError, SafetyGateError, SchemaError
from ..storage.ids import content_digest

CAPTURE_IMPLEMENTATION = "selfcorr-original-capture/1"
SUPPORTED_DECODER_OUTPUT = "tensor"          # installed transformers 5.20.2 LlamaDecoderLayer returns the tensor
TENSOR_DTYPES = {"torch.bfloat16": "bfloat16", "torch.float16": "float16", "torch.float32": "float32"}
ObservationStatus = Literal["complete", "isolated_failure", "failed"]


# -- capture configuration ----------------------------------------------------------------------------------------


class UnsupportedCapturePolicy(ConfigError):
    """The declared physical capture policy cannot be executed with validated semantics (fail closed)."""


def check_capture_policy(policy: PositionPolicy) -> None:
    """Policies this implementation executes: every processed token or a fixed interval, over the generated scope
    (or prompt + generated), at ``resid_post``, on all layers or a declared subset. Detector- and list-declared
    policies are refused: no causal step detector is approved (D-156 / M6), and an explicit list would introduce
    retrospective selection into an original physical capture."""
    problems = []
    if policy.purpose != "physical_capture":
        problems.append(f"purpose {policy.purpose!r}: only a physical_capture policy governs original capture")
    if policy.kind == "causal_step_boundary":
        problems.append("causal_step_boundary: no reasoning-step detector is approved; a detector selection cannot be "
                        "executed or marked verified in M4")
    elif policy.kind == "explicit_positions":
        problems.append("explicit_positions: an explicit list would select original-capture positions "
                        "retrospectively; not executable for an original physical capture")
    if policy.hook_site != "resid_post":     # pragma: no cover - HookSite is Literal["resid_post"] today
        problems.append(f"hook site {policy.hook_site!r} is not supported")
    if problems:
        raise UnsupportedCapturePolicy(f"capture policy {policy.policy_id} refused:\n  - " + "\n  - ".join(problems))


@dataclass(frozen=True)
class CaptureSelection:
    """Immutable selection parameters of a bound capture plan (tuples and scalars only)."""

    policy_id: str
    kind: str
    scope: str
    interval_tokens: Optional[int]
    interval_offset: Optional[int]
    layers: Optional[tuple[int, ...]]


class CaptureConfig:
    """Declared before execution: the physical capture policy and the in-process sink bounds (technical fixture
    bounds, not production values).

    M4.1 C2: the configuration is an isolated, immutable snapshot. The caller's ``PositionPolicy`` is validated and
    copied into canonical JSON at construction; mutating the caller's policy (or its nested ``layers`` list) later has
    no effect. :attr:`policy` returns a fresh, caller-owned copy on every access, :attr:`selection` an immutable tuple
    view, and attributes cannot be set. Plan identity, layer selection, position selection and observer construction
    all derive from the same snapshot."""

    __slots__ = ("_policy_json", "_selection", "_max_vectors", "_max_bytes")

    def __init__(self, policy: PositionPolicy, max_vectors: int = 200_000, max_bytes: int = 256 * 1024 * 1024):
        if not isinstance(policy, PositionPolicy):
            raise ConfigError(f"a capture policy is a PositionPolicy, not {type(policy).__name__}")
        snapshot = PositionPolicy.model_validate_json(policy.model_dump_json())
        check_capture_policy(snapshot)
        for name, v in (("max_vectors", max_vectors), ("max_bytes", max_bytes)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ConfigError(f"sink bound {name} must be a positive integer, not {v!r}")
        object.__setattr__(self, "_policy_json", snapshot.model_dump_json())
        object.__setattr__(self, "_selection", CaptureSelection(
            snapshot.policy_id, snapshot.kind, snapshot.scope, snapshot.interval_tokens, snapshot.interval_offset,
            None if snapshot.layers is None else tuple(snapshot.layers)))
        object.__setattr__(self, "_max_vectors", int(max_vectors))
        object.__setattr__(self, "_max_bytes", int(max_bytes))

    def __setattr__(self, name, value):
        raise AttributeError("CaptureConfig is immutable (the capture plan is fixed before execution, D-213)")

    def __delattr__(self, name):
        raise AttributeError("CaptureConfig is immutable")

    def __repr__(self) -> str:
        return (f"CaptureConfig(policy={self._selection.policy_id!r}, max_vectors={self._max_vectors}, "
                f"max_bytes={self._max_bytes})")

    @property
    def policy(self) -> PositionPolicy:
        """A fresh copy of the bound policy (mutating it never affects this configuration)."""
        return PositionPolicy.model_validate_json(self._policy_json)

    @property
    def selection(self) -> CaptureSelection:
        return self._selection

    @property
    def policy_id(self) -> str:
        return self._selection.policy_id

    @property
    def max_vectors(self) -> int:
        return self._max_vectors

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def layers(self, num_layers: int) -> list[int]:
        sel = self._selection.layers
        layers = list(range(num_layers)) if sel is None else list(sel)
        if any(L >= num_layers for L in layers):
            raise UnsupportedCapturePolicy(f"policy layers {layers} exceed the model's {num_layers} decoder layers")
        return layers

    def plan_sha256(self, num_layers: int, hidden_size: int) -> str:
        return capture_plan_digest(self.policy, self.layers(num_layers), num_layers, hidden_size)


def position_selected(policy, prompt_tokens: int, logical_position: int) -> bool:
    """Prefix-only selection of one processed position (agrees with ``contracts.capture.select_positions``)."""
    start = 0 if policy.scope == "prompt_and_generated_processed" else prompt_tokens
    if logical_position < start:
        return False
    if policy.kind == "every_processed_token":
        return True
    if policy.kind == "fixed_interval":
        d, o = logical_position - start, policy.interval_offset or 0
        return d >= o and (d - o) % policy.interval_tokens == 0
    raise UnsupportedCapturePolicy(f"{policy.kind} is not executable")   # pragma: no cover - refused at config


# -- the bounded in-process sink ------------------------------------------------------------------------------------


class CaptureSinkError(Exception):
    """Base class of sink failures. ``reason`` in :data:`ISOLATED_REASONS` marks the explicitly classified isolated
    capture-only failures; every other sink failure is unclassified."""

    reason = "sink_failure"

    @property
    def isolated(self) -> bool:
        return self.reason in ISOLATED_REASONS


class SinkCapacityExceeded(CaptureSinkError):
    reason = "sink_capacity_exhausted"


class SinkWriteRejected(CaptureSinkError):
    reason = "sink_write_rejected"


class StagedDataModified(CaptureSinkError):
    reason = "staged_data_modified"


class SinkStateError(CaptureSinkError):
    """Use outside the sink's lifecycle (sealed, released, unknown transaction): unclassified."""

    reason = "sink_state_error"


@dataclass(frozen=True)
class CapturedCoordinate:
    """Identity and provenance of one observed vector: logical identity plus exact physical execution coordinates."""

    session_id: str
    forward_index: int
    attempt_id: str                       # the engine's sequence id
    assignment_id: str
    layer: int
    logical_position: int
    generated_index: Optional[int]        # None for prompt positions
    segment: str                          # logical view membership (prompt | standard | extended)
    execution_phase: str                  # forward-time phase (prompt_prefill | standard | continuation)
    phase: str                            # prefill | decode
    batch_row: int
    cache_row: int
    tensor_column: int
    cache_column: int
    origin: str = "original_generation"
    capture_point: str = "natural"

    @property
    def forward_id(self) -> str:
        return f"{self.session_id}#{self.forward_index}"

    @property
    def key(self) -> tuple:
        return (self.session_id, self.attempt_id, self.capture_point, self.layer, self.logical_position)


@dataclass
class _Entry:
    coord: CapturedCoordinate
    tensor: Any                            # owned, contiguous CPU copy (never a view of a model tensor)
    sha256: str
    dtype: str
    nbytes: int


def tensor_sha256(t) -> str:
    """SHA-256 of the tensor's native bytes in C order. The bytes are hashed through a zero-copy view of the
    contiguous tensor (M5-P2 O1: no intermediate ``bytes`` copy; the digest is unchanged)."""
    import torch

    return hashlib.sha256(memoryview(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy())).hexdigest()


def rows_sha256(rows) -> list[str]:
    """``[tensor_sha256(r) for r in rows]`` computed from ONE contiguous byte view of the whole matrix (M5-P2 O1):
    the first dimension indexes rows; each row's digest covers exactly that row's native bytes in C order, so it is
    bit-for-bit the per-row ``tensor_sha256``. A list or tuple of tensors is hashed row by row."""
    import torch

    if isinstance(rows, (list, tuple)):
        return [tensor_sha256(r) for r in rows]
    m = rows.detach().contiguous()
    n = m.shape[0] if m.dim() else 0
    if n == 0 or m.numel() == 0:
        return [tensor_sha256(r) for r in m] if m.dim() else []
    u8 = m.reshape(n, -1).view(torch.uint8).numpy()
    return [hashlib.sha256(memoryview(u8[i])).hexdigest() for i in range(n)]


def owned_copy(source):
    """An independent CPU copy of ``source`` (``detach()`` and slicing share storage; ``to(..., copy=True)`` does
    not). Raises if the copy shares storage with the source (never silently accepted)."""
    copy = source.detach().to(device="cpu", copy=True).contiguous()
    if copy.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():   # pragma: no cover - torch contract
        raise SinkStateError("the captured copy aliases the model tensor")
    return copy


class BoundedCaptureSink:
    """Bounded in-process store of original activation vectors (technical fixture sink, D-212).

    Ownership: the sink makes its own copy of every vector (:func:`owned_copy`); callers never receive internal
    tensors (:meth:`vector` returns a clone). Lifetime: vectors live in ``staged`` (per forward transaction) ->
    ``finalized`` or ``quarantined``; :meth:`release` drops all of them. Bounds count staged + finalized +
    quarantined vectors and bytes; a reservation that would exceed them raises :class:`SinkCapacityExceeded`
    *before* any allocation - vectors are never dropped silently and a refused vector is never replaced."""

    def __init__(self, *, max_vectors: int, max_bytes: int,
                 reject: Optional[Callable[[CapturedCoordinate], bool]] = None):
        self.max_vectors, self.max_bytes = int(max_vectors), int(max_bytes)
        self._reject = reject                  # explicit fault-injection hook for tests (documented, not production)
        self._staged: dict[str, dict[tuple, _Entry]] = {}
        self._finalized: dict[tuple, _Entry] = {}
        self._quarantined: dict[tuple, list[tuple[_Entry, str]]] = {}
        self._reserved_vectors = self._reserved_bytes = 0
        self.vectors = self.bytes = 0          # held (staged + finalized + quarantined)
        self.peak_vectors = self.peak_bytes = 0
        self.state: Literal["open", "sealed", "released"] = "open"
        self._closed_sessions: set[str] = set()

    # transactions (forward id = "<session>#<index>"; one sink may serve several sessions of one executor)
    def begin(self, forward_id: str) -> None:
        self._require_open()
        if forward_id.split("#", 1)[0] in self._closed_sessions:
            raise SinkStateError(f"session of {forward_id} is closed; no further writes")
        if forward_id in self._staged:
            raise SinkStateError(f"transaction {forward_id} already open")
        self._staged[forward_id] = {}

    def reserve(self, n: int, nbytes: int) -> None:
        self._require_open()
        if self.vectors + self._reserved_vectors + n > self.max_vectors or \
                self.bytes + self._reserved_bytes + nbytes > self.max_bytes:
            raise SinkCapacityExceeded(f"reserving {n} vectors / {nbytes} bytes exceeds the sink bound "
                                       f"({self.max_vectors} vectors / {self.max_bytes} bytes; held {self.vectors} / "
                                       f"{self.bytes})")
        self._reserved_vectors += n
        self._reserved_bytes += nbytes

    def unreserve(self, n: int, nbytes: int) -> None:
        self._reserved_vectors = max(0, self._reserved_vectors - n)
        self._reserved_bytes = max(0, self._reserved_bytes - nbytes)

    def stage(self, forward_id: str, coord: CapturedCoordinate, source, nbytes: int) -> None:
        """Copy ``source`` into the transaction (consumes one reserved vector)."""
        self._require_open()
        tx = self._staged.get(forward_id)
        if tx is None:
            raise SinkStateError(f"no open transaction {forward_id}")
        if self._reject is not None and self._reject(coord):
            raise SinkWriteRejected(f"sink rejected layer {coord.layer} position {coord.logical_position}")
        if coord.key in tx:
            raise SinkStateError(f"duplicate staged coordinate {coord.key}")   # guarded by the observer
        copy = owned_copy(source)
        self.unreserve(1, nbytes)
        entry = _Entry(coord, copy, tensor_sha256(copy), TENSOR_DTYPES[str(copy.dtype)], copy.element_size() *
                       copy.numel())
        tx[coord.key] = entry
        self.vectors += 1
        self.bytes += entry.nbytes
        self.peak_vectors, self.peak_bytes = max(self.peak_vectors, self.vectors), max(self.peak_bytes, self.bytes)

    def staged(self, forward_id: str) -> list[CapturedCoordinate]:
        return [e.coord for e in self._staged.get(forward_id, {}).values()]

    def commit(self, forward_id: str) -> list[CapturedCoordinate]:
        """Finalize a transaction after re-verifying every staged copy; a modified copy quarantines the whole
        transaction and raises :class:`StagedDataModified`."""
        self._require_open()
        tx = self._staged.get(forward_id)
        if tx is None:
            raise SinkStateError(f"no open transaction {forward_id}")
        changed = [k for k, e in tx.items() if tensor_sha256(e.tensor) != e.sha256]
        if changed:
            self.quarantine(forward_id, "staged_data_modified")
            raise StagedDataModified(f"{len(changed)} staged vector(s) of {forward_id} changed after staging")
        dup = [k for k in tx if k in self._finalized]
        if dup:
            self.quarantine(forward_id, "duplicate_finalized_coordinate")
            raise SinkStateError(f"coordinates already finalized: {dup[:3]}")
        del self._staged[forward_id]
        self._finalized.update(tx)
        return [e.coord for e in tx.values()]

    def quarantine(self, forward_id: str, reason: str) -> int:
        """Withhold a transaction's staged vectors from coverage (kept in-process for diagnosis, never valid)."""
        tx = self._staged.pop(forward_id, None) or {}
        for k, e in tx.items():
            self._quarantined.setdefault(k, []).append((e, reason))
        return len(tx)

    def close_session(self, session_id: str) -> None:
        """End one session's writes: its still-open transactions are quarantined; later writes are refused."""
        for fid in [f for f in self._staged if f.split("#", 1)[0] == session_id]:
            self.quarantine(fid, "transaction_open_at_session_close")
        self._closed_sessions.add(session_id)

    def seal(self) -> None:
        """No further writes at all. Finalized and quarantined data stay readable until release."""
        if self.state == "open":
            for fid in list(self._staged):
                self.quarantine(fid, "transaction_open_at_seal")
            self.state = "sealed"

    def release(self) -> None:
        """End of the in-process lifetime: drop every tensor reference."""
        self._staged.clear()
        self._finalized.clear()
        self._quarantined.clear()
        self.vectors = self.bytes = 0
        self._reserved_vectors = self._reserved_bytes = 0
        self.state = "released"

    # reads
    def has(self, key: tuple) -> bool:
        return key in self._finalized

    def vector(self, key: tuple):
        if self.state == "released":
            raise SinkStateError("the sink was released; in-process activations no longer exist")
        return self._finalized[key].tensor.clone()

    def entry_meta(self, key: tuple) -> tuple[CapturedCoordinate, str, str, tuple]:
        e = self._finalized[key]
        return e.coord, e.dtype, e.sha256, tuple(e.tensor.shape)

    def finalized_keys(self) -> list[tuple]:
        return list(self._finalized)

    def quarantined_keys(self) -> list[tuple]:
        return list(self._quarantined)

    def verify(self) -> list[tuple]:
        """Keys whose finalized bytes no longer match their staging checksum (should always be empty)."""
        return [k for k, e in self._finalized.items() if tensor_sha256(e.tensor) != e.sha256]

    def stats(self) -> dict:
        return {"vectors": self.vectors, "bytes": self.bytes, "peak_vectors": self.peak_vectors,
                "peak_bytes": self.peak_bytes, "finalized": len(self._finalized),
                "quarantined": sum(len(v) for v in self._quarantined.values()),
                "staged": sum(len(v) for v in self._staged.values()), "max_vectors": self.max_vectors,
                "max_bytes": self.max_bytes, "state": self.state}

    def _require_open(self) -> None:
        if self.state != "open":
            raise SinkStateError(f"the sink is {self.state}; no further writes")


# -- failure bookkeeping --------------------------------------------------------------------------------------------


@dataclass
class _Failure:
    index: int
    classification: str
    stage: str
    reason: str
    forward_id: Optional[str]
    forward_index: Optional[int]
    phases: set = field(default_factory=set)
    model_forward_completed: Optional[bool] = None
    component_disabled: str = "none"
    error: str = ""
    sequences: set = field(default_factory=set)        # attempts present in the failed forward
    missing: dict = field(default_factory=dict)        # attempt -> {layer -> set(positions)}
    quarantined: dict = field(default_factory=dict)    # attempt -> {layer -> set(positions)} (M4.1 C5)


@dataclass
class _Txn:
    ctx: Any
    selected: dict                       # batch_row -> list[(logical_position, tensor_column)]
    enabled_layers: frozenset
    seen: dict = field(default_factory=dict)       # layer -> times the hook fired
    staged: int = 0
    anomaly: Optional[str] = None
    interrupted: bool = False
    failure_index: Optional[int] = None  # failure already recorded by the observer for this forward


class CaptureIntegrityError(SchemaError):
    def __init__(self, problems: Sequence[str]):
        super().__init__("capture integrity validation failed:\n  - " + "\n  - ".join(problems))
        self.problems = list(problems)


# -- the observer ---------------------------------------------------------------------------------------------------


class OriginalActivationCapture:
    """Failure-aware original-activation observer for one decoding session (see the module docstring)."""

    def __init__(self, config: CaptureConfig, *, sink: Optional[BoundedCaptureSink] = None,
                 expected_plan_sha256: Optional[str] = None):
        if not isinstance(config, CaptureConfig):
            raise ConfigError("the capture observer runs a bound CaptureConfig")
        self.config = config                      # immutable (M4.1 C2)
        self._selection = config.selection
        self.expected_plan_sha256 = expected_plan_sha256
        self.sink = sink or BoundedCaptureSink(max_vectors=config.max_vectors, max_bytes=config.max_bytes)
        self.session_id: Optional[str] = None
        self.num_layers = self.hidden_size = 0
        self.layers: list[int] = []
        self.plan_sha256: Optional[str] = None
        self.decoder_class = ""
        self.transformers_version = ""
        self._handles: list = []
        self.unremoved_hooks: list = []     # handles whose removal failed (diagnostics; a stale call fails closed)
        self._txn: Optional[_Txn] = None
        self._closed = False
        self._capture_disabled_by: Optional[int] = None    # failure index that disabled the whole capture
        self._layer_disabled_by: dict[int, int] = {}       # layer -> failure index
        self._failures: list[_Failure] = []
        self._recorded: dict[str, int] = {}               # forward id -> failure already recorded by the observer
        self._dtype: Optional[str] = None
        self._captured: dict[str, dict[int, list]] = {}    # attempt -> layer -> [keys]
        self._forwards: dict[str, list[dict]] = {}         # attempt -> forward map entries
        self._prompt_tokens: dict[str, int] = {}
        self._assignment: dict[str, str] = {}
        self._padding: dict[str, int] = {}
        self._initial_row: dict[str, tuple[int, int]] = {}  # attempt -> (batch_size, batch_row) at the prefill
        self.hook_seconds = 0.0
        self.finalize_seconds = 0.0
        self.completed_forwards = 0

    # -- lifecycle -------------------------------------------------------------------------------------------------

    def attach(self, model: Any, session_id: str) -> None:
        """Authorize the model (an offline fixture, or one from verified files under its authority) and register one read-only hook per expected
        decoder layer. Called by the session before its first forward."""
        from ..generation.authority import authorize_model
        from ..generation.models import decoder_layers

        if self._handles or self._closed:
            raise SinkStateError("a capture observer attaches to exactly one session")
        authorize_model(model)                    # never hooks an unauthorized (e.g. unverified pretrained) model
        import transformers

        cfg = model.config
        blocks = decoder_layers(model)
        n = int(cfg.num_hidden_layers)
        if len(blocks) != n:
            raise SchemaError(f"model has {len(blocks)} decoder blocks but config declares {n}")
        for i, b in enumerate(blocks):
            if b is not model.model.layers[i] or not type(b).__name__.endswith("DecoderLayer"):
                raise SchemaError(f"layer {i}: {type(b).__name__} is not the model's decoder block "
                                  "(resid_post is the decoder-block output)")
        self.session_id, self.num_layers, self.hidden_size = session_id, n, int(cfg.hidden_size)
        self.layers = self.config.layers(n)
        self.plan_sha256 = self.config.plan_sha256(n, self.hidden_size)
        if self.expected_plan_sha256 is not None and self.plan_sha256 != self.expected_plan_sha256:
            raise SafetyGateError(f"capture plan {self.plan_sha256[:12]} differs from the plan bound before execution "
                                  f"({self.expected_plan_sha256[:12]}); refused before any hook or forward (D-213)")
        self.decoder_class = type(blocks[0]).__name__
        self.transformers_version = transformers.__version__
        bind = getattr(self.sink, "bind_plan", None)     # storage-backed sink (M5): blocks carry the plan identity
        if bind is not None:
            bind(self.plan_sha256)
        try:
            for L in self.layers:
                self._handles.append(blocks[L].register_forward_hook(self._hook(L)))
        except BaseException:
            self._remove_hooks()
            raise

    def before_forward(self, ctx) -> None:
        if self._closed or self.session_id is None:
            raise SinkStateError("capture observer is not attached or already closed")
        if ctx.session_id != self.session_id:
            raise SinkStateError(f"forward of session {ctx.session_id} observed by {self.session_id}")
        if self._txn is not None:
            raise SinkStateError("nested forward transaction")
        pol = self._selection
        selected = {}
        for r in ctx.rows:
            if not r.active:              # pragma: no cover - the engine compacts finished rows
                raise SinkStateError("inactive row in a forward")
            seq = r.sequence_id
            if r.phase == "prefill":
                self._prompt_tokens[seq] = r.prompt_tokens
                self._assignment[seq] = r.assignment_id
                self._padding[seq] = r.padding_columns
                self._initial_row[seq] = (ctx.batch_size, r.batch_row)
            elif seq not in self._prompt_tokens:
                raise SinkStateError(f"{seq}: decode forward without an observed prefill")
            elif (r.prompt_tokens, r.assignment_id) != (self._prompt_tokens[seq], self._assignment[seq]):
                raise SinkStateError(f"{seq}: row identity changed between forwards")
            self._forwards.setdefault(seq, []).append({
                "forward_index": ctx.forward_index, "phase": r.phase, "execution_phase": r.execution_phase,
                "segment": r.segment, "batch_row": r.batch_row, "cache_row": r.cache_row,
                "assignment_id": r.assignment_id, "prompt_tokens": r.prompt_tokens,
                "generated_start": r.generated_start,
                "logical": [r.logical_start, r.logical_end], "tensor": [r.tensor_start, r.tensor_end],
                "padding_columns": r.padding_columns, "masked_cache_columns": r.masked_cache_columns,
                "cache_length_before": ctx.cache_length_before, "status": "open"})
            selected[r.batch_row] = [(p, r.tensor_start + (p - r.logical_start))
                                     for p in range(r.logical_start, r.logical_end)
                                     if position_selected(pol, r.prompt_tokens, p)]
        enabled = frozenset(L for L in self.layers if self._capture_disabled_by is None and
                            L not in self._layer_disabled_by)
        self.sink.begin(ctx.forward_id)
        self._txn = _Txn(ctx, selected, enabled)
        # components disabled by an earlier isolated failure: this forward's selected coordinates are missing,
        # attributed to that failure (never silently dropped)
        for L in self.layers:
            if L not in enabled:
                cause = self._capture_disabled_by if self._capture_disabled_by is not None \
                    else self._layer_disabled_by[L]
                self._attribute(cause, ctx, L, selected)

    def after_forward(self, ctx) -> None:
        txn = self._txn
        if txn is None or txn.ctx is not ctx:
            raise SinkStateError("after_forward for a forward that is not the open transaction")
        t0 = time.perf_counter()
        try:
            # Invocation check (M4.1 C1): every hooked decoder layer must have run exactly once in this forward. It
            # stays meaningful after capture components were disabled (the hooks remain registered and keep
            # counting), so it is never skipped. An anomaly is unclassified: its cause may be non-compliant model
            # execution, which a successful return of model.forward does not exclude.
            counts = {L: txn.seen.get(L, 0) for L in self.layers}
            if txn.anomaly is None and any(n != 1 for n in counts.values()):
                txn.anomaly = f"hooked decoder layers fired {counts} times; expected each exactly once"
            if txn.anomaly is not None:
                self._invocation_anomaly(txn)        # quarantines, records (unclassified) and raises
            if not self.sink.staged(ctx.forward_id) and not txn.enabled_layers:
                self.sink.quarantine(ctx.forward_id, "nothing_staged")   # disabled capture: nothing to finalize
            else:
                scope = self._staged_scope(ctx.forward_id)
                try:
                    committed = self.sink.commit(ctx.forward_id)
                except StagedDataModified as exc:
                    # proven confined to the sink's own independently owned copy (checksum): isolated
                    self._isolated_transaction_failure(txn, "finalization", exc.reason, str(exc), scope=scope)
                else:
                    for c in committed:
                        self._captured.setdefault(c.attempt_id, {}).setdefault(c.layer, []).append(c.key)
            self._mark_forward(ctx, "completed")
            self.completed_forwards += 1
            self._storage_backpressure(ctx)
        finally:
            self.finalize_seconds += time.perf_counter() - t0
            if self._txn is txn and ctx.forward_id not in self.sink._staged:
                self._txn = None
        if self._txn is not None:       # unexpected: commit neither finalized nor quarantined
            raise SinkStateError(f"transaction {ctx.forward_id} left open after finalization")

    def _storage_backpressure(self, ctx) -> None:
        """M5 (D-223): after a finalized forward - a safe boundary between the model forward and sampling - a
        storage-backed sink may make the producer wait until it can hold the next forward's vectors (never dropping
        data). An unclassified storage failure surfacing here is recorded (no coordinate of this forward is claimed:
        they were finalized) and raised, so the generation is interrupted (fail closed)."""
        wait = getattr(self.sink, "backpressure", None)
        if wait is None or self._dtype is None:
            return
        import torch

        per = torch.empty((), dtype=getattr(torch, self._dtype)).element_size() * self.hidden_size
        need = len(ctx.rows) * len(self.layers) if self._capture_disabled_by is None else 0
        try:
            wait(ctx.forward_id, need, need * per)
        except Exception as exc:  # noqa: BLE001 - recorded as unclassified, then raised (fail closed)
            f = self._new_failure("unclassified", "after_forward", getattr(exc, "reason", None) or
                                  "storage_unclassified_failure", ctx, f"{type(exc).__name__}: {exc}",
                                  model_completed=True)
            self._recorded[ctx.forward_id] = f.index
            raise

    def abort_forward(self, ctx, failure) -> None:
        """Quarantine the forward's staged vectors (never published as valid because some hooks ran) and record the
        failure - unclassified, unless the hook already recorded it. Idempotent per forward."""
        txn = self._txn if (self._txn is not None and self._txn.ctx is ctx) else None
        scope = self._staged_scope(ctx.forward_id)
        if self.sink.state == "open":
            self.sink.quarantine(ctx.forward_id, f"aborted:{failure.origin}")
        recorded = self._recorded.pop(ctx.forward_id, None)
        if recorded is not None:
            f = self._failures[recorded]                  # already recorded by the hook or after_forward
        else:
            stage = {"observer_before_forward": "before_forward", "observer_after_forward": "after_forward",
                     "observer_hook": "hook", "model_forward": "model_forward"}.get(failure.origin, "after_forward")
            reason = ("model_forward_failed" if failure.origin == "model_forward"
                      else f"observer_failure:{failure.origin}")
            f = self._new_failure("unclassified", stage, reason, ctx, failure.error,
                                  model_completed=failure.model_completed)
        if txn is not None:
            for L in self.layers:
                self._attribute(f.index, ctx, L, txn.selected)
        _merge_scope(f.quarantined, scope)
        self._mark_forward(ctx, f"aborted:{failure.origin}")
        self._txn = None

    def _staged_scope(self, forward_id: str) -> dict[str, dict[int, set]]:
        """attempt -> layer -> logical positions staged (not yet finalized) in a transaction."""
        out: dict[str, dict[int, set]] = {}
        for c in self.sink.staged(forward_id):
            out.setdefault(c.attempt_id, {}).setdefault(c.layer, set()).add(c.logical_position)
        return out

    def close(self, summary=None) -> None:
        """Remove every hook and close this session in the sink. A removal failure is raised (unclassified, origin
        ``observer_close``) after every handle was attempted; the session's sink writes are closed regardless. A hook
        that could not be removed fails closed if it is ever invoked again (no open transaction)."""
        if self._closed:
            return
        self._closed = True
        self._txn = None
        try:
            self._remove_hooks()
        except BaseException as exc:
            self._new_failure("unclassified", "cleanup", "hook_removal_failed", None, f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if self.session_id is not None and self.sink.state == "open":
                self.sink.close_session(self.session_id)

    def _remove_hooks(self) -> None:
        errors = []
        while self._handles:
            h = self._handles.pop()
            try:
                h.remove()
            except Exception as exc:  # noqa: BLE001 - every handle is attempted; the first error is raised below
                errors.append(exc)
                self.unremoved_hooks.append(h)
        if errors:
            raise errors[0]

    @property
    def attached_hooks(self) -> int:
        return len(self._handles)

    # -- the hook --------------------------------------------------------------------------------------------------

    def _hook(self, layer: int):
        def hook(module, args, output):
            t0 = time.perf_counter()
            try:
                self._observe(layer, output)     # handles (records) the classified isolated failures itself
            except Exception as exc:  # noqa: BLE001 - recorded, then re-raised: interrupts the forward (fail closed)
                self._hook_failure(layer, exc)   # nothing escaping _observe is ever treated as isolated
                raise _hook_error(exc) from exc
            finally:
                self.hook_seconds += time.perf_counter() - t0
            return None               # read-only observation: the model output is never replaced
        return hook

    def _observe(self, layer: int, output) -> None:
        import torch

        txn = self._txn
        if txn is None:
            raise SinkStateError(f"stale hook invocation at layer {layer}: no open forward transaction")
        ctx = txn.ctx
        if not isinstance(output, torch.Tensor):
            raise SchemaError(f"unsupported decoder output structure {type(output).__name__} at layer {layer} "
                              f"(supported: {SUPPORTED_DECODER_OUTPUT}, transformers {self.transformers_version})")
        if tuple(output.shape) != (ctx.batch_size, ctx.input_length, self.hidden_size):
            raise SchemaError(f"layer {layer}: decoder output shape {tuple(output.shape)} != "
                              f"({ctx.batch_size}, {ctx.input_length}, {self.hidden_size})")
        dtype = TENSOR_DTYPES.get(str(output.dtype))
        if dtype is None:
            raise SchemaError(f"layer {layer}: unsupported activation dtype {output.dtype}")
        if self._dtype is None:
            self._dtype = dtype
        elif dtype != self._dtype:
            raise SchemaError(f"layer {layer}: observed dtype {dtype} differs from {self._dtype} earlier in the run")
        txn.seen[layer] = txn.seen.get(layer, 0) + 1
        if txn.seen[layer] > 1:
            txn.anomaly = f"layer {layer} hook fired {txn.seen[layer]} times in one forward"
            return
        if layer not in txn.enabled_layers or txn.anomaly is not None:
            return
        coords = [(r, p, col) for r in ctx.rows for p, col in txn.selected.get(r.batch_row, [])]
        if not coords:
            return
        per = output.element_size() * self.hidden_size
        try:
            self.sink.reserve(len(coords), per * len(coords))
        except SinkCapacityExceeded as exc:
            f = self._new_failure("isolated_capture_only", "hook", exc.reason, ctx, str(exc), model_completed=True,
                                  disabled="capture")
            self._capture_disabled_by = f.index
            # this layer and every layer not yet observed in this forward are missing; layers already staged in
            # this forward stay valid (exact coverage is preserved)
            pending = [L for L in self.layers if L == layer or L not in txn.seen]
            for L in pending:
                self._attribute(f.index, ctx, L, txn.selected)
            txn.enabled_layers = txn.enabled_layers - set(pending)
            return
        done = 0
        try:
            for r, p, col in coords:
                c = CapturedCoordinate(
                    session_id=ctx.session_id, forward_index=ctx.forward_index, attempt_id=r.sequence_id,
                    assignment_id=r.assignment_id, layer=layer, logical_position=p,
                    generated_index=None if p < r.prompt_tokens else p - r.prompt_tokens, segment=r.segment,
                    execution_phase=r.execution_phase, phase=r.phase, batch_row=r.batch_row, cache_row=r.cache_row,
                    tensor_column=col, cache_column=ctx.cache_length_before + col)
                self.sink.stage(ctx.forward_id, c, output[r.batch_row, col], per)
                txn.staged += 1
                done += 1
        except SinkWriteRejected as exc:
            self.sink.unreserve(len(coords) - done, per * (len(coords) - done))
            f = self._new_failure("isolated_capture_only", "hook", exc.reason, ctx, str(exc), model_completed=True,
                                  disabled="layer")
            self._layer_disabled_by[layer] = f.index
            txn.enabled_layers = txn.enabled_layers - {layer}
            # this layer's vectors already staged in this forward stay valid (exact coverage); the rest are missing
            staged_here = {(k[1], k[4]) for k in self.sink._staged[ctx.forward_id] if k[3] == layer}
            sel = {r.batch_row: [(p, col) for p, col in txn.selected.get(r.batch_row, [])
                                 if (r.sequence_id, p) not in staged_here] for r in ctx.rows}
            self._attribute(f.index, ctx, layer, sel)
        except BaseException:
            self.sink.unreserve(len(coords) - done, per * (len(coords) - done))
            raise

    def _hook_failure(self, layer: int, exc: BaseException) -> None:
        txn = self._txn
        if txn is not None:
            txn.interrupted = True
        from ..generation.engine import failure_reason

        reason = getattr(exc, "reason", None) or ("decoder_output_validation_failed" if isinstance(exc, SchemaError)
                                                  else "out_of_memory" if failure_reason(exc) == "out_of_memory"
                                                  else "hook_exception")
        f = self._new_failure("unclassified", "hook", reason,
                              txn.ctx if txn else None, f"layer {layer}: {type(exc).__name__}: {exc}",
                              model_completed=False)
        if txn is not None:
            txn.failure_index = self._recorded[txn.ctx.forward_id] = f.index

    def _isolated_transaction_failure(self, txn: _Txn, stage: str, reason: str, detail: str, *,
                                      scope: dict) -> None:
        """Finalization found the sink's own copy modified: quarantine ALL the transaction's staged vectors (the
        transaction as a whole is not established) and disable the capture (isolated: confined to the sink)."""
        ctx = txn.ctx
        self.sink.quarantine(ctx.forward_id, reason)
        f = self._new_failure("isolated_capture_only", stage, reason, ctx, detail, model_completed=True,
                              disabled="capture")
        _merge_scope(f.quarantined, scope)
        for L in self.layers:
            self._attribute(f.index, ctx, L, txn.selected)
        self._capture_disabled_by = f.index

    def _invocation_anomaly(self, txn: _Txn) -> None:
        """M4.1 C1: a hooked layer did not fire exactly once. Unclassified: quarantine the whole transaction (earlier
        finalized forwards stay valid), attribute the forward's selected coordinates, record the failure for the
        engine's abort and raise, so the generation is interrupted (never accepted, never regenerated)."""
        ctx = txn.ctx
        scope = self._staged_scope(ctx.forward_id)
        self.sink.quarantine(ctx.forward_id, "decoder_invocation_anomaly")
        f = self._new_failure("unclassified", "after_forward", "decoder_invocation_anomaly", ctx, txn.anomaly or "",
                              model_completed=True)
        _merge_scope(f.quarantined, scope)
        for L in self.layers:
            self._attribute(f.index, ctx, L, txn.selected)
        txn.failure_index = self._recorded[ctx.forward_id] = f.index
        raise DecoderInvocationAnomaly(txn.anomaly or "decoder invocation anomaly")

    # -- bookkeeping -----------------------------------------------------------------------------------------------

    def _new_failure(self, classification: str, stage: str, reason: str, ctx, error: str, *,
                     model_completed: Optional[bool] = None, disabled: str = "none") -> _Failure:
        f = _Failure(len(self._failures), classification, stage, reason,
                     ctx.forward_id if ctx is not None else None, ctx.forward_index if ctx is not None else None,
                     {r.execution_phase for r in ctx.rows} if ctx is not None else set(), model_completed, disabled,
                     error[:2000], {r.sequence_id for r in ctx.rows} if ctx is not None else set())
        self._failures.append(f)
        return f

    def _attribute(self, failure_index: int, ctx, layer: int, selected: dict) -> None:
        f = self._failures[failure_index]
        for r in ctx.rows:
            pos = [p for p, _ in selected.get(r.batch_row, [])]
            f.sequences.add(r.sequence_id)
            f.phases.add(r.execution_phase)
            if pos:
                f.missing.setdefault(r.sequence_id, {}).setdefault(layer, set()).update(pos)

    def _mark_forward(self, ctx, status: str) -> None:
        for r in ctx.rows:
            entries = self._forwards.get(r.sequence_id, [])
            if entries and entries[-1]["forward_index"] == ctx.forward_index:
                entries[-1]["status"] = status

    # -- results ---------------------------------------------------------------------------------------------------

    def _affects(self, f: "_Failure", attempt_id: str) -> bool:
        """Whether a recorded failure affects one sequence (M5, M4.1 deferred case A). Unclassified failures of the
        sequence's forwards and session-level failures (no forward) affect it: their effect is not established, so
        they fail closed. A classified isolated failure affects it only if it removed coordinates of THIS sequence
        (missing or quarantined); a batch failure that touched the sequence's forward without removing any of its
        coordinates is context, never a claim of nonexistent missing coordinates."""
        if f.forward_id is None:
            return True
        if attempt_id not in f.sequences:
            return False
        if f.classification == "unclassified":
            return True
        return any(f.missing.get(attempt_id, {}).values()) or any(f.quarantined.get(attempt_id, {}).values())

    def sequence_observation(self, attempt_id: str) -> ObservationStatus:
        """Observation outcome of one sequence: ``failed`` if an unclassified failure affected it (or the session),
        ``isolated_failure`` if only classified isolated capture-only failures affected it, else ``complete``."""
        touching = [f for f in self._failures if self._affects(f, attempt_id)]
        if any(f.classification == "unclassified" for f in touching):
            return "failed"
        return "isolated_failure" if touching else "complete"

    def result(self, attempt_id: str) -> "SequenceCapture":
        if self.session_id is None:
            raise SinkStateError("capture observer was never attached")
        keys = {L: list(v) for L, v in self._captured.get(attempt_id, {}).items()}
        fails = [f for f in self._failures if self._affects(f, attempt_id)]
        context = [{"index": f.index, "classification": f.classification, "stage": f.stage, "reason": f.reason,
                    "forward_id": f.forward_id, "forward_index": f.forward_index,
                    "component_disabled": f.component_disabled}
                   for f in self._failures if attempt_id in f.sequences and not self._affects(f, attempt_id)]
        return SequenceCapture(
            attempt_id=attempt_id, session_id=self.session_id, assignment_id=self._assignment.get(attempt_id),
            policy=self.config.policy, layers=list(self.layers),
            num_layers=self.num_layers, hidden_size=self.hidden_size, plan_sha256=self.plan_sha256 or "",
            prompt_tokens=self._prompt_tokens.get(attempt_id), padding_columns=self._padding.get(attempt_id, 0),
            initial_layout=self._initial_row.get(attempt_id), captured_keys=keys,
            forwards=[dict(e) for e in self._forwards.get(attempt_id, [])],
            failures=[_failure_view(f, attempt_id) for f in fails], observed_dtype=self._dtype,
            observation=self.sequence_observation(attempt_id), sink=self.sink,
            decoder_class=self.decoder_class, transformers_version=self.transformers_version,
            storage=getattr(self.sink, "storage_kind", "in_process_only"), session_failure_context=context)

    def measurements(self) -> dict:
        return {"hook_seconds": self.hook_seconds, "finalize_seconds": self.finalize_seconds,
                "completed_forwards": self.completed_forwards, **{f"sink_{k}": v for k, v in self.sink.stats().items()}}


class DecoderInvocationAnomaly(SchemaError):
    """A hooked decoder layer did not run exactly once in a forward (unclassified, M4.1 C1)."""

    reason = "decoder_invocation_anomaly"


def _merge_scope(into: dict, scope: dict) -> None:
    for seq, layers in scope.items():
        for L, ps in layers.items():
            into.setdefault(seq, {}).setdefault(L, set()).update(ps)


def _hook_error(exc: BaseException):
    from ..generation.engine import ObserverHookError

    return ObserverHookError(f"capture hook failed: {type(exc).__name__}: {exc}")


def _failure_view(f: _Failure, attempt_id: str) -> dict:
    missing = {L: ps for L, ps in f.missing.get(attempt_id, {}).items() if ps}
    quarantined = {L: ps for L, ps in f.quarantined.get(attempt_id, {}).items() if ps}
    return {"index": f.index, "classification": f.classification, "stage": f.stage, "reason": f.reason,
            "forward_id": f.forward_id, "forward_index": f.forward_index, "execution_phases": sorted(f.phases),
            "missing": {L: sorted(p) for L, p in sorted(missing.items())},
            "quarantined": {L: sorted(p) for L, p in sorted(quarantined.items())},
            "model_forward_completed": f.model_forward_completed, "component_disabled": f.component_disabled,
            "quarantined_coordinates": sum(len(p) for p in quarantined.values()), "error": f.error}


def _scope_records(scope: dict) -> list[LayerPositions]:
    return [LayerPositions(layer=L, positions=PositionSet.of(ps)) for L, ps in sorted(scope.items()) if ps]


# -- per-sequence result and manifest construction ------------------------------------------------------------------


@dataclass
class SequenceCapture:
    """In-process capture result of one attempt (tensors stay in ``sink``; nothing here is durable)."""

    attempt_id: str
    session_id: str
    assignment_id: Optional[str]
    policy: PositionPolicy
    layers: list[int]
    num_layers: int
    hidden_size: int
    plan_sha256: str
    prompt_tokens: Optional[int]
    padding_columns: int
    initial_layout: Optional[tuple[int, int]]
    captured_keys: dict[int, list[tuple]]
    forwards: list[dict]
    failures: list[dict]
    observed_dtype: Optional[str]
    observation: ObservationStatus
    sink: BoundedCaptureSink
    decoder_class: str = ""
    transformers_version: str = ""
    storage: str = "in_process_only"
    session_failure_context: list = field(default_factory=list)   # batch failures without effect on this sequence

    def captured_positions(self, layer: int) -> PositionSet:
        return PositionSet.of(k[4] for k in self.captured_keys.get(layer, []))

    def coordinates(self) -> list[CapturedCoordinate]:
        return [self.sink.entry_meta(k)[0] for L in sorted(self.captured_keys) for k in self.captured_keys[L]]

    def vector(self, layer: int, logical_position: int):
        return self.sink.vector((self.session_id, self.attempt_id, "natural", layer, logical_position))

    def forward_map_sha256(self) -> str:
        return content_digest(self.forwards)

    def evidence(self) -> dict:
        """Compact structured JSON evidence kept in a failed attempt's record (M4.1 C5, D-214): finalized captured
        positions per layer, the known missing and quarantined positions per layer with their failure identity and
        forward context, and the processed scope (completed forwards) versus the attempted-but-unresolved scope
        (forwards that did not complete - never assumed to have processed their positions). Positions are
        ``PositionSet`` JSON; no tensor, label or inferred value is included."""
        def ps(values) -> dict:
            return PositionSet.of(values).model_dump(mode="json")

        def span_of(entries) -> dict:
            out = PositionSet.empty()
            for e in entries:
                out = out.union(PositionSet.span(*e["logical"]))
            return out.model_dump(mode="json")

        done = [e for e in self.forwards if e["status"] == "completed"]
        unresolved = [e for e in self.forwards if e["status"] != "completed"]
        return {"capture_implementation": CAPTURE_IMPLEMENTATION, "session_id": self.session_id,
                "assignment_id": self.assignment_id, "capture_plan_sha256": self.plan_sha256,
                "observation": self.observation, "expected_layers": list(self.layers),
                "prompt_tokens": self.prompt_tokens,
                "captured_coordinates": sum(len(v) for v in self.captured_keys.values()),
                "captured_layers": sorted(L for L, v in self.captured_keys.items() if v),
                "captured_by_layer": {str(L): ps(k[4] for k in self.captured_keys.get(L, [])) for L in self.layers},
                "processed_positions": span_of(done),
                "unresolved_positions": span_of(unresolved),
                "unresolved_forwards": [{"forward_index": e["forward_index"], "status": e["status"],
                                         "phase": e["phase"], "execution_phase": e["execution_phase"],
                                         "logical": list(e["logical"])} for e in unresolved],
                "observed_dtype": self.observed_dtype, "forwards_observed": len(self.forwards),
                "forward_map_sha256": self.forward_map_sha256(),
                "failures": [{**{k: v for k, v in f.items() if k not in ("missing", "quarantined")},
                              "missing_by_layer": {str(L): ps(v) for L, v in f["missing"].items()},
                              "quarantined_by_layer": {str(L): ps(v) for L, v in f["quarantined"].items()}}
                             for f in self.failures],
                "activations": "in_process_only (not durable; M5 provides storage)"}


STORAGE_NOTES = {
    "in_process_only": "tensors held in process memory only; no durable activation artifact (M5)",
    "local_activation_store": "storage completeness is attested separately by an activation storage record bound to "
                              "this manifest; this manifest makes no storage claim (M5, D-230)",
}


def build_capture_manifest(cap: SequenceCapture, *, attempt_id: str, model_id: str, model_revision: Optional[str],
                           tokenizer_revision: Optional[str], prompt_token_count: int, emitted: int, processed: int,
                           views: Sequence[Any], provenance: RecordProvenance) -> CaptureManifest:
    """The policy-relative capture manifest of one completed generation.

    The expected set is derived from the declared policy and the engine's processed-token accounting - never from
    what was observed - so missing coordinates cannot be hidden by redefining it. Every expected coordinate that
    was not finalized is missing, attributed to its recorded failure (or to ``missing_without_failure_evidence``,
    which is itself an integrity problem the acceptance validator rejects for a 'complete' observation)."""
    if cap.attempt_id != attempt_id:
        raise CaptureIntegrityError([f"capture result belongs to {cap.attempt_id}, not {attempt_id}"])
    pol = cap.policy
    expected = select_positions(pol, prompt_token_count, processed)
    trace_id = reasoning_trace_id(attempt_id)
    cap_id = capture_manifest_id(trace_id, attempt_id, "original_generation", "natural", None, None, cap.plan_sha256)
    # exact attribution (M4.1 C4.2): each missing expected coordinate is attributed to the FIRST recorded failure
    # that names it; a failure never claims a finalized coordinate; each record's scope is exactly what is
    # attributed to it, per layer (never a product of unions)
    owner: dict[tuple[int, int], int] = {}
    problems = []
    for i, f in enumerate(cap.failures):
        for L, ps in f["missing"].items():
            got = cap.captured_positions(L)
            for p in ps:
                if p in got:
                    problems.append(f"observation failure {i} claims finalized layer {L} position {p} missing")
                elif p in expected and L in cap.layers:
                    owner.setdefault((L, p), i)
    coverage, all_missing = [], 0
    scope: dict[int, dict[int, set]] = {}
    for L in cap.layers:
        got = cap.captured_positions(L)
        if not got.issubset(expected):
            problems.append(f"layer {L}: captured positions outside the expected set")
        got = got.intersection(expected)
        missing = expected.difference(got)
        all_missing += missing.count
        by_ref: dict[Optional[int], list[int]] = {}
        for p in missing.iter_positions():
            i = owner.get((L, p))
            by_ref.setdefault(i, []).append(p)
            if i is not None:
                scope.setdefault(i, {}).setdefault(L, set()).add(p)
        coverage.append(LayerCoverage(layer=L, captured=got, failures=[
            CaptureFailure(positions=PositionSet.of(ps), observation_failure=i,
                           reason=cap.failures[i]["reason"] if i is not None else "missing_without_failure_evidence")
            for i, ps in sorted(by_ref.items(), key=lambda t: (t[0] is None, t[0] or 0))]))
    if problems:
        raise CaptureIntegrityError(problems)
    failures = []
    for i, f in enumerate(cap.failures):
        mine = _scope_records(scope.get(i, {}))
        union = PositionSet.empty()
        for x in mine:
            union = union.union(x.positions)
        failures.append(ObservationFailureRecord(
            classification=f["classification"], stage=f["stage"], reason=f["reason"], forward_id=f["forward_id"],
            forward_index=f["forward_index"], execution_phases=f["execution_phases"],
            layers=[x.layer for x in mine], positions=union, missing=mine,
            model_forward_completed=f["model_forward_completed"], component_disabled=f["component_disabled"],
            quarantined_coordinates=f["quarantined_coordinates"], quarantined=_scope_records(f["quarantined"]),
            error=f["error"]))
    exclusions = []
    if emitted > processed:
        exclusions.append(ExecutionExclusion(reason="emitted_not_processed", logical_positions=PositionSet.span(
            prompt_token_count + processed, prompt_token_count + emitted)))
    if cap.padding_columns:
        exclusions.append(ExecutionExclusion(reason="artificial_padding", physical_computations=1,
                                             note=f"{cap.padding_columns} left-padding column(s) in the prefill"))
    captured_count = sum(c.captured.count for c in coverage)
    scope = scope_positions(pol, prompt_token_count, processed)
    layout = ExecutionLayout(batch_size=cap.initial_layout[0], batch_row=cap.initial_layout[1],
                             left_padding=cap.padding_columns) if cap.initial_layout else None
    view_cov = view_coverage(cap, views, prompt_token_count, expected)
    data = dict(
        capture_manifest_id=cap_id, trace_id=trace_id, attempt_id=attempt_id, model_id=model_id,
        model_revision=model_revision, tokenizer_revision=tokenizer_revision, num_layers=cap.num_layers,
        hidden_size=cap.hidden_size, activation_origin="original_generation", capture_point="natural",
        policy=pol.model_dump(mode="json"), capture_plan_sha256=cap.plan_sha256, expected_layers=list(cap.layers),
        prompt_token_count=prompt_token_count, emitted_generated_tokens=emitted, processed_generated_tokens=processed,
        expected_positions=expected.model_dump(mode="json"),
        layers=[c.model_dump(mode="json") for c in coverage], exclusions=[e.model_dump(mode="json")
                                                                          for e in exclusions],
        captured_dtype=cap.observed_dtype if captured_count else None,
        dtype_source="observed_tensor" if captured_count else "not_observed",
        execution_layout=layout.model_dump(mode="json") if layout else None,
        observation_failures=[f.model_dump(mode="json") for f in failures],
        details={"capture_implementation": CAPTURE_IMPLEMENTATION, "session_id": cap.session_id,
                 "assignment_id": cap.assignment_id,
                 "hook_site": "resid_post", "capture_module": "model.model.layers[L] forward output (pre final norm)",
                 "decoder_output_structure": SUPPORTED_DECODER_OUTPUT, "decoder_class": cap.decoder_class,
                 "transformers_version": cap.transformers_version, "observation": cap.observation,
                 "forwards_observed": len(cap.forwards), "forward_map_sha256": cap.forward_map_sha256(),
                 "unselected_positions": scope.difference(expected).count, "missing_coordinates": all_missing,
                 "quarantined_coordinates": sum(f["quarantined_coordinates"] for f in cap.failures),
                 "view_coverage": view_cov, "storage": cap.storage,
                 "sink_bounds": {"max_vectors": cap.sink.max_vectors, "max_bytes": cap.sink.max_bytes},
                 "storage_note": STORAGE_NOTES.get(cap.storage, STORAGE_NOTES["in_process_only"])},
        provenance=provenance.model_dump(mode="json"))
    if cap.session_failure_context:            # M5 (case A): recorded only when present (M4 manifests unchanged)
        data["details"]["session_failures_without_sequence_effect"] = cap.session_failure_context
    total = len(cap.layers) * expected.count
    data["capture_status"] = ("not_applicable" if total == 0 else "complete" if captured_count == total
                              else "failed" if captured_count == 0 else "incomplete")
    return CaptureManifest.model_validate(data)


def view_coverage(cap: SequenceCapture, views: Sequence[Any], prompt_tokens: int, expected: PositionSet) -> dict:
    """Per view: selected generated positions processed before vs after its boundary (actual execution phase), and
    how many were captured at every expected layer. The standard view's boundary token, processed by a preassigned
    continuation, is counted after the boundary - never as available within the standard budget."""
    out = {}
    phase_of = {}
    for e in cap.forwards:
        for p in range(*e["logical"]):
            phase_of[p] = e["execution_phase"]
    full = None
    for L in cap.layers:
        got = cap.captured_positions(L)
        full = got if full is None else full.intersection(got)
    full = full or PositionSet.empty()
    for v in views:
        kind = getattr(v, "kind", None) or v["kind"]
        end = getattr(v, "generated_token_end", None)
        end = v["generated_token_end"] if end is None else end
        at = getattr(v, "processed_at_boundary", None)
        if at is None:
            at = getattr(v, "processed_generated_tokens", None)
        after = getattr(v, "processed_after_boundary", None) or 0
        before_set = PositionSet.span(prompt_tokens, prompt_tokens + (at or 0)).intersection(expected)
        after_set = PositionSet.span(prompt_tokens + (at or 0), prompt_tokens + (at or 0) + after).intersection(expected)
        out["standard" if kind == "standard_boundary" else "extended"] = {
            "generated_token_end": end, "processed_at_boundary": at, "processed_after_boundary": after,
            "selected_before_boundary": before_set.count, "selected_after_boundary": after_set.count,
            "captured_all_layers_before_boundary": before_set.intersection(full).count,
            "captured_all_layers_after_boundary": after_set.intersection(full).count,
            "after_boundary_execution_phases": sorted({phase_of.get(p, "unobserved")
                                                       for p in after_set.iter_positions()})}
    return out


# -- integrity validation of in-process captures against their manifest --------------------------------------------


def validate_capture(cap: SequenceCapture, manifest: CaptureManifest, *, assignment_id: Optional[str] = None) -> None:
    """Structural integrity of the in-process vectors against the manifest and the recorded forward map: identity,
    trace/attempt binding, plan, layer, logical position, physical row/column after compaction, padding, forward
    identity, dtype, hidden dimension, duplicates, exact coverage and checksums; M4.1 C3: assignment identity,
    generated index, prefill/decode phase and KV-cache column against the engine's forward metadata, and the
    manifest's prompt length and processed-token accounting against the forwards actually completed. Raises
    :class:`CaptureIntegrityError` listing every problem. It cannot detect a numerically wrong tensor with correct
    metadata (e.g. a post-norm substitution): that needs an independent reference (tests)."""
    problems: list[str] = []
    if manifest.attempt_id != cap.attempt_id or manifest.trace_id != reasoning_trace_id(cap.attempt_id):
        problems.append("manifest trace/attempt differs from the capture")
    if manifest.capture_plan_sha256 != cap.plan_sha256:
        problems.append("capture plan differs from the plan the capture executed")
    if manifest.activation_origin != "original_generation" or manifest.capture_point != "natural":
        problems.append("not an original natural capture")
    if manifest.details.get("session_id") != cap.session_id:
        problems.append("manifest session differs from the capture session")
    if assignment_id is not None and cap.assignment_id != assignment_id:
        problems.append(f"capture belongs to assignment {cap.assignment_id}, not {assignment_id}")
    P = cap.prompt_tokens
    if P is None or manifest.prompt_token_count != P:
        problems.append(f"manifest prompt length {manifest.prompt_token_count} differs from the prefill the capture "
                        f"observed ({P})")
    fmap = {e["forward_index"]: e for e in cap.forwards}
    done = [e for e in cap.forwards if e["status"] == "completed"]
    if len(done) != len(cap.forwards):
        problems.append("a completed generation's capture includes forwards that did not complete")
    processed = PositionSet.empty()
    for e in done:
        if e["assignment_id"] != cap.assignment_id or e["prompt_tokens"] != P:
            problems.append(f"forward {e['forward_index']}: row identity differs from the attempt's")
        if e["phase"] == "prefill" and (e["logical"] != [0, P] or e["generated_start"] is not None):
            problems.append(f"forward {e['forward_index']}: prefill does not process exactly the prompt")
        if e["phase"] == "decode" and (P is None or e["generated_start"] != e["logical"][0] - P or
                                       e["logical"][1] - e["logical"][0] != 1):
            problems.append(f"forward {e['forward_index']}: decode does not process one generated position")
        processed = processed.union(PositionSet.span(*e["logical"]))
    if P is not None and processed != PositionSet.span(0, P + manifest.processed_generated_tokens):
        problems.append("the manifest's processed-token accounting differs from the forwards the capture observed")
    for f in manifest.observation_failures:
        if f.forward_id is not None and not f.forward_id.startswith(f"{cap.session_id}#"):
            problems.append(f"observation failure {f.reason} names a forward of another session")
    problems.extend(failure_forward_problems(manifest))
    seen: set = set()
    by_layer: dict[int, set] = {}
    for L, keys in cap.captured_keys.items():
        for k in keys:
            if not cap.sink.has(k):
                problems.append(f"{k}: no finalized vector")
                continue
            c, dtype, _sha, shape = cap.sink.entry_meta(k)
            ident = (c.layer, c.logical_position)
            if k != c.key or c.layer != L:
                problems.append(f"{k}: coordinate key and metadata disagree")
            if ident in seen:
                problems.append(f"duplicate coordinate layer {c.layer} position {c.logical_position}")
            seen.add(ident)
            by_layer.setdefault(c.layer, set()).add(c.logical_position)
            if c.attempt_id != cap.attempt_id or c.session_id != cap.session_id:
                problems.append(f"{k}: vector of another attempt or session (cross-attempt contamination)")
            if c.assignment_id != cap.assignment_id or (assignment_id is not None and c.assignment_id != assignment_id):
                problems.append(f"{k}: assignment {c.assignment_id} is not the attempt's assignment")
            want_g = None if P is None or c.logical_position < P else c.logical_position - P
            if P is None or c.generated_index != want_g:
                problems.append(f"{k}: generated index {c.generated_index} is not position - prompt length "
                                f"({want_g})")
            if c.layer not in manifest.expected_layers:
                problems.append(f"layer {c.layer} is not an expected layer")
            if c.origin != "original_generation" or c.capture_point != "natural":
                problems.append(f"{k}: provenance is not original natural capture")
            e = fmap.get(c.forward_index)
            if e is None or e["status"] != "completed":
                problems.append(f"{k}: forward {c.forward_index} is not a completed forward of this attempt "
                                "(stale or foreign forward identity)")
            else:
                lo, hi = e["logical"]
                t0, _t1 = e["tensor"]
                if not lo <= c.logical_position < hi:
                    problems.append(f"{k}: position {c.logical_position} was not processed by forward "
                                    f"{c.forward_index} ([{lo}, {hi}))")
                if (c.batch_row, c.cache_row) != (e["batch_row"], e["cache_row"]):
                    problems.append(f"{k}: physical row ({c.batch_row}, {c.cache_row}) differs from the forward's "
                                    f"row ({e['batch_row']}, {e['cache_row']}) after compaction")
                if c.tensor_column != t0 + (c.logical_position - lo) or c.tensor_column < e["padding_columns"]:
                    problems.append(f"{k}: tensor column {c.tensor_column} is padding or not the position's column")
                if (c.segment, c.execution_phase) != (e["segment"], e["execution_phase"]):
                    problems.append(f"{k}: segment/execution phase differ from the forward")
                if c.phase != e["phase"]:
                    problems.append(f"{k}: phase {c.phase} differs from the forward's {e['phase']} phase")
                if c.assignment_id != e["assignment_id"]:
                    problems.append(f"{k}: assignment differs from the forward's row")
                # KV-cache convention of the M3 engine: the forward appends its input columns after the
                # cache_length_before existing columns; the row's leading masked columns are padding
                if c.cache_column != e["cache_length_before"] + c.tensor_column or \
                        c.cache_column < e["masked_cache_columns"]:
                    problems.append(f"{k}: cache column {c.cache_column} is not the forward's cache column "
                                    f"{e['cache_length_before'] + c.tensor_column} (or is masked padding)")
            if manifest.captured_dtype is None or dtype != manifest.captured_dtype:
                problems.append(f"{k}: dtype {dtype} differs from the manifest {manifest.captured_dtype}")
            if shape != (manifest.hidden_size,):
                problems.append(f"{k}: shape {shape} is not ({manifest.hidden_size},)")
    for c in manifest.layers:
        if PositionSet.of(by_layer.get(c.layer, ())) != c.captured:
            problems.append(f"layer {c.layer}: in-process vectors differ from the manifest's captured coverage "
                            "(missing vectors or false completeness)")
    extra = set(by_layer) - {c.layer for c in manifest.layers}
    if extra:
        problems.append(f"vectors at layers {sorted(extra)} outside the manifest")
    modified = [k for k in cap.sink.verify() if k[1] == cap.attempt_id]
    if modified:
        problems.append(f"{len(modified)} vector(s) changed after finalization")
    if completeness_status(manifest) != manifest.capture_status:   # pragma: no cover - contract invariant
        problems.append("capture status contradicts coverage")
    if problems:
        raise CaptureIntegrityError(problems)
