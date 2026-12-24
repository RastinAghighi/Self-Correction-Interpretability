"""Validator-owned observation in bounded memory (TV-I2.2; E14, RE11-RE15).

:class:`~.reference.ForwardRecorder` keeps every tensor of every forward. It stays the ORACLE for small fixtures. This
module does the same observations for executions of the approved length and keeps only what is asked for:

* :func:`bounded_forward` - one unbatched, unpadded, cache-free forward. Each decoder block output is judged while its
  hook runs, the selected positions are copied to owned host memory in their native dtype, and nothing else survives:
  the storages of all block outputs are watched, and one that outlives its layer fails the reference;
* :class:`OriginalObserver` - the cached execution as the model really ran it. It keeps a SHA-256 of the native bytes
  of every processed coordinate (32 bytes instead of 8,192 per layer), the inputs of every forward in compact form,
  and logits with final states at the indices that the reference policy can ask for;
* :class:`Spill` - one complete forward of a longer sequence on temporary disk, layer by layer, for the comparison of
  ALL shared positions with a changed suffix.

Nothing here reads the engine's contexts, the capture or their bookkeeping. Every forward asks
:func:`~selfcorr.generation.authority.authorize_model` first."""

from __future__ import annotations

import hashlib
import heapq
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence

from ...errors import SafetyGateError, SchemaError
from .reference import (CHECKPOINTS, CacheFreeState, SequenceFacts, _rank, expected_forwards, nucleus_scores,
                        termination_problems)

Visitor = Callable[[Any, Any], None]                   # (layer number or name, view valid during the call only)


class RetentionError(SchemaError):
    """A tensor of a finished layer is still alive: the memory bound does not hold."""


def _storage(t):
    from torch.multiprocessing.reductions import StorageWeakRef

    return StorageWeakRef(t.untyped_storage())


def _owned(t):
    """An independent host copy in the native dtype."""
    c = t.detach().to(device="cpu", copy=True).contiguous()
    if c.untyped_storage().data_ptr() == t.untyped_storage().data_ptr():
        raise RetentionError("the copy shares memory with the model tensor")
    return c


def _hooks(model) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def _numpy_rows(rows):
    """``(n, bytes)`` view of a host matrix."""
    import torch

    r = rows.detach().contiguous()
    return r.reshape(r.shape[0], -1).view(torch.uint8).numpy()


def row_digests(rows) -> list[bytes]:
    """SHA-256 of the native bytes of each row. Two rows have one digest exactly if dtype width, length and bits agree;
    the dtype itself is compared apart."""
    return [hashlib.sha256(memoryview(r)).digest() for r in _numpy_rows(rows)] if rows.numel() else []


def hidden_state_digest_problems(model, ids: Sequence[int]) -> list[str]:
    """:func:`~.reference.hidden_state_problems` by digests: the hooks keep 32 bytes per position, and the built-in
    states are the only copy of the tensors."""
    import torch

    from ...generation.authority import authorize_model

    authorize_model(model)
    core, own, final, handles = model.model, {}, [], []
    try:
        for L, block in enumerate(core.layers):
            handles.append(block.register_forward_hook(lambda m, a, o, L=L: own.__setitem__(L, row_digests(_owned(o[0])))))
        handles.append(core.norm.register_forward_hook(lambda m, a, o: final.append(row_digests(_owned(o[0])))))
        with torch.inference_mode():
            hs = model(input_ids=torch.tensor([list(ids)], dtype=torch.long, device=next(model.parameters()).device),
                       use_cache=False, output_hidden_states=True, logits_to_keep=1).hidden_states
    finally:
        for h in handles:
            h.remove()
    last = len(core.layers) - 1
    if len(hs) != last + 2 or len(own) != last + 1 or len(final) != 1:
        return [f"{len(hs)} built-in hidden states for {last + 1} blocks"]
    got = [row_digests(_owned(h[0])) for h in hs[1:]]
    out = [f"hidden_states[{L + 1}] is not block {L}" for L in range(last) if got[L] != own[L]]
    if got[-1] != final[0]:
        out.append("hidden_states[-1] is not the final RMSNorm output")
    if got[-1] == own[last]:
        out.append(f"hidden_states[-1] equals raw block {last}: the final norm had no effect")
    return out


# -- one cache-free forward -------------------------------------------------------------------------------------------------


class BoundedStates(NamedTuple):
    """The selected positions of one forward, in owned host memory."""

    method: str
    ids: tuple[int, ...]
    positions: tuple[int, ...]
    blocks: dict[int, Any]                             # layer -> (selected, hidden)
    norm_input: Any
    norm_output: Any
    logits: Any                                        # (selected, vocabulary), always the full vocabulary
    held_bytes: int
    peak_live_layers: int                              # block outputs alive at once inside the model, observed

    def state(self, position: int) -> CacheFreeState:
        try:
            k = self.positions.index(position)
        except ValueError:
            raise SchemaError(f"position {position} was not selected before the forward") from None
        return CacheFreeState({L: t[k] for L, t in self.blocks.items()}, None if self.logits is None else self.logits[k],
                              method=self.method, norm_input=self.norm_input[k], norm_output=self.norm_output[k])


class _Stream:
    """The hooks of one forward. One use only: nothing can be left over from an earlier one."""

    def __init__(self, model, length: int, select: Sequence[int], visit: Optional[Visitor], logits: str):
        cfg = model.config
        self.model, self.n, self.select, self.visit = model, length, list(select), visit
        self.layers, self.hidden, self.vocabulary = int(cfg.num_hidden_layers), int(cfg.hidden_size), int(cfg.vocab_size)
        self.dtype, self.mode = next(model.parameters()).dtype, logits
        self.blocks: dict[int, Any] = {}
        self.parts: dict[str, Any] = {}
        self._watch: list[tuple[str, Any]] = []
        self._last: Optional[int] = None
        self.peak = 0
        self._handles: list = []

    def __enter__(self) -> "_Stream":
        core, self._before = self.model.model, _hooks(self.model)
        if len(core.layers) != self.layers:
            raise SchemaError(f"{len(core.layers)} decoder blocks, the configuration names {self.layers}")
        try:
            for L, block in enumerate(core.layers):
                self._handles.append(block.register_forward_hook(self._block(L)))
            self._handles.append(core.norm.register_forward_hook(self._norm))
            self._handles.append(self.model.lm_head.register_forward_hook(self._head))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        while self._handles:
            self._handles.pop().remove()

    def _check(self, name: str, t, width: int, rows: int) -> None:
        import torch

        if not isinstance(t, torch.Tensor):
            raise SchemaError(f"{name}: the model returned {type(t).__name__}, not a tensor")
        if tuple(t.shape) != (1, rows, width) or t.dtype != self.dtype:
            raise SchemaError(f"{name}: {tuple(t.shape)} {t.dtype}, expected {(1, rows, width)} {self.dtype}")

    def _take(self, t):
        import torch

        picked = t[0].index_select(0, torch.tensor(self.select, dtype=torch.long, device=t.device))
        return _owned(picked)

    def alive(self) -> list[str]:
        return [name for name, ref in self._watch if not ref.expired()]

    def _block(self, layer: int):
        def hook(module, args, output) -> None:
            if layer != len(self.blocks):
                raise SchemaError(f"block {layer} ran as number {len(self.blocks)}")
            self._check(f"block {layer}", output, self.hidden, self.n)
            older = [x for x in self.alive() if x != f"block {layer - 1}"]     # the previous one is this block's input
            if older:
                raise RetentionError(f"block {layer}: {older} still in memory")
            self._watch.append((f"block {layer}", _storage(output)))
            self.peak = max(self.peak, len(self.alive()))
            self.blocks[layer] = self._take(output)
            if self.visit is not None:
                view = output[0]
                self.visit(layer, view)
                del view
            self._last = output.data_ptr()
        return hook

    def _norm(self, module, args, output) -> None:
        if "norm_output" in self.parts or len(self.blocks) != self.layers:
            raise SchemaError("the final RMSNorm did not run once after the last block")
        self._check("final norm input", args[0], self.hidden, self.n)
        self._check("final norm output", output, self.hidden, self.n)
        if args[0].data_ptr() != self._last:
            raise SchemaError("the final RMSNorm did not read the raw output of the last block")
        self.parts["norm_input"], self.parts["norm_output"] = self._take(args[0]), self._take(output)
        self._watch.append(("final norm", _storage(output)))
        if self.visit is not None:
            self.visit("normalized final", output[0])

    def _head(self, module, args, output) -> None:
        if "logits" in self.parts:
            raise SchemaError("the output head ran twice")
        if self.mode == "selected":
            self._check("selected logits", output, self.vocabulary, len(self.select))
            self.parts["logits"] = _owned(output[0])
        else:
            self._check("logits", output, self.vocabulary, self.n)
            self.parts["logits"] = self._take(output)
        self._watch.append(("logits", _storage(output)))

    def finish(self) -> None:
        if len(self.blocks) != self.layers or set(self.parts) != {"norm_input", "norm_output", "logits"}:
            raise SchemaError(f"an incomplete forward: {len(self.blocks)} of {self.layers} blocks, {sorted(self.parts)}")
        left = self.alive()
        if left:
            raise RetentionError(f"still in memory after the forward: {left}")
        self.__exit__()
        if _hooks(self.model) != self._before:
            raise SchemaError("a hook of the validator is still registered")


def selected_bytes(model, positions: int) -> int:
    """Host memory for the selected positions of one forward: every layer, both final states and the logits."""
    c, size = model.config, next(model.parameters()).element_size()
    return positions * size * ((int(c.num_hidden_layers) + 2) * int(c.hidden_size) + int(c.vocab_size))


def bounded_forward(model, ids: Sequence[int], positions: Sequence[int], *, method: str, max_held_bytes: int,
                    visit: Optional[Visitor] = None, logits: str = "full") -> BoundedStates:
    """One forward over exactly ``ids`` without a cache. ``positions`` are the logical positions to keep.

    ``logits="full"`` lets the head compute every position, as the oracle does, and keeps the selected rows. With
    ``"selected"`` the head computes the selected rows only. That is another matrix shape and may give other bits, so a
    caller needs :func:`selective_logits_problems` of its own configuration first."""
    import torch

    from ...generation.authority import authorize_model

    ids, positions = tuple(ids), tuple(positions)
    if logits not in ("full", "selected") or method not in ("isolated_prefix", "complete_causal", "changed_suffix"):
        raise SchemaError(f"unknown logits mode {logits!r} or reference method {method!r}")
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        raise SchemaError("a reference reads a non-empty sequence of token ids")
    if list(positions) != sorted(set(positions)) or not positions or not 0 <= positions[0] <= positions[-1] < len(ids):
        raise SchemaError("the selected positions are distinct, ascending and inside the sequence")
    if method == "isolated_prefix" and positions != (len(ids) - 1,):
        raise SchemaError("an isolated prefix ends at the position it verifies")
    need = selected_bytes(model, len(positions))
    if need > max_held_bytes:
        raise SafetyGateError(f"{need} bytes of selected states, {max_held_bytes} allowed; nothing ran")
    authorize_model(model)
    device = next(model.parameters()).device
    keep = 0 if logits == "full" else torch.tensor(positions, dtype=torch.long, device=device)
    with _Stream(model, len(ids), positions, visit, logits) as s:
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False,
                        logits_to_keep=keep)
            if getattr(out, "past_key_values", None) is not None:
                raise SchemaError("the reference forward created a cache")
            del out
        s.finish()
    held = sum(t.numel() * t.element_size() for t in (*s.blocks.values(), *s.parts.values()))
    if held > need:
        raise RetentionError(f"{held} bytes are held, {need} were allowed")
    return BoundedStates(method, ids, positions, s.blocks, s.parts["norm_input"], s.parts["norm_output"],
                         s.parts["logits"], held, s.peak)


def selective_logits_problems(model, ids: Sequence[int], positions: Sequence[int], *, max_held_bytes: int) -> list[str]:
    """Selected against full head output, bit for bit, on this model, dtype, device and length. Any difference keeps the
    full output; no tolerance is applied."""
    kw = dict(method="complete_causal", max_held_bytes=max_held_bytes)
    full, some = (bounded_forward(model, ids, positions, logits=m, **kw) for m in ("full", "selected"))
    pairs = zip(row_digests(full.logits), row_digests(some.logits))
    return [f"position {p}: other bits" for p, (a, b) in zip(positions, pairs) if a != b]


# -- a complete forward on temporary disk ------------------------------------------------------------------------------------


class Spill:
    """Rows ``[0, rows)`` of every layer of one forward, written as they are produced and read back one layer at a time.
    ``max_bytes`` bounds the temporary space; the files disappear with the object."""

    def __init__(self, rows: int, *, max_bytes: int, directory: Optional[Path] = None):
        self.rows, self.max_bytes, self.bytes = rows, max_bytes, 0
        self._dir = tempfile.TemporaryDirectory(prefix="selfcorr-reference-", dir=directory)
        self._dtype: Any = None
        self._shape: dict[Any, tuple[int, ...]] = {}

    def __enter__(self) -> "Spill":
        return self

    def __exit__(self, *exc) -> None:
        self._dir.cleanup()

    def _path(self, layer) -> Path:
        return Path(self._dir.name) / f"{str(layer).replace(' ', '-')}.bin"

    def write(self, layer, view) -> None:
        import torch

        part = view[:self.rows].detach().to("cpu").contiguous()
        self.bytes += part.numel() * part.element_size()
        if self.bytes > self.max_bytes:
            raise SafetyGateError(f"the temporary copy exceeds {self.max_bytes} bytes")
        self._dtype, self._shape[layer] = part.dtype, tuple(part.shape)
        with open(self._path(layer), "xb") as f:
            f.write(memoryview(part.reshape(-1).view(torch.uint8).numpy()))

    def read(self, layer):
        import torch

        raw = torch.frombuffer(bytearray(self._path(layer).read_bytes()), dtype=torch.uint8)
        return raw.view(self._dtype).reshape(self._shape[layer])


# -- the cached execution ------------------------------------------------------------------------------------------------------


class _Seen(NamedTuple):
    """One forward as the model was called, without its tensors."""

    ids: tuple[tuple[int, ...], ...]                   # per row, padding included
    positions: tuple[tuple[int, ...], ...]
    masked: tuple[int, ...]                            # leading zeros of each mask row
    mask_ok: bool                                      # zeros, then ones, over the whole width
    mask_width: int
    cache_before: int
    problems: tuple[str, ...]


class Watched(NamedTuple):
    """What the observer may be asked about one sequence, known before it starts."""

    sequence_id: str
    ranked_as: str                                     # the name the checkpoint rule ranks (a fixture prompt id)
    seed: int                                          # of the checkpoint rule, not of the sampler
    cap: int
    boundaries: tuple[int, ...] = ()                   # generated indices where regular storage blocks open
    standard_boundary: Optional[int] = None


class Replay(NamedTuple):
    """Draw every token again, beside the execution, from the logits the validator saw. In row order."""

    sequence_ids: tuple[str, ...]
    seeds: tuple[int, ...]                             # of the samplers
    caps: tuple[int, ...]
    temperature: float
    top_p: float
    eos_ids: frozenset[int]


class OriginalObserver:
    """Read-only hooks on the live cached execution. ``max_held_bytes`` bounds logits and final states; an index that
    was not kept is later MISSING and never filled in from a reference. ``sequences`` are selections, not rows: nested
    regimes of one fed sequence are several of them.

    Around a row removal the previous cache tensors stay referenced until the next forward begins, so for that moment
    the old and the new cache exist together; the memory bound of a removal case contains both."""

    SPARE = 12                                         # further low-ranked indices, in case a chosen one gets a reason

    def __init__(self, model, sequences: Sequence[Watched], *, max_held_bytes: int, prompt: bool = False,
                 replay: Optional[Replay] = None):
        self.model, self.sequences, self.prompt = model, tuple(sequences), prompt
        self.layers = int(model.config.num_hidden_layers)
        self.dtype = next(model.parameters()).dtype
        self.max_held_bytes, self.held_bytes, self.peak_held_bytes = max_held_bytes, 0, 0
        self.seen: list[_Seen] = []
        self.digests: list[Any] = []                   # forward -> row -> layer -> digests of its columns
        self.kept: dict[int, tuple[Any, Any]] = {}     # forward -> (normalized final states, logits), all rows
        self._reasons: dict[int, int] = {}
        self._ranked: list[list[tuple[bytes, int]]] = [[] for _ in self.sequences]
        self._handles: list = []
        self._open: Optional[dict] = None
        self._cache: Any = None
        self._previous: Optional[int] = None
        self._after_removal = False
        self._fixed = self._rules()
        self.replay_problems: list[str] = []
        self.draws = 0
        self.emitted: dict[str, list[int]] = {}
        self.kept_rows: dict[int, tuple[int, ...]] = {}
        self._replay = replay
        self._live = [] if replay is None else list(range(len(replay.seeds)))
        self._drawn: list[int] = []
        self._generators: list = []

    def _rules(self) -> set[int]:
        """Generated indices some sequence may need for a reason known in advance."""
        out: set[int] = set()
        for s in self.sequences:
            out |= {*CHECKPOINTS.early, *CHECKPOINTS.geometric(s.cap), s.cap - 2}
            out |= {i for b in s.boundaries for i in (b - 1, b)}
            if s.standard_boundary is not None and s.standard_boundary < s.cap:
                out |= {s.standard_boundary - 1, s.standard_boundary}
        return out

    # -- hooks
    def __enter__(self) -> "OriginalObserver":
        import torch

        core, add = self.model.model, self._handles.append
        self._hook_count = _hooks(self.model)
        if self._replay is not None:
            device = next(self.model.parameters()).device
            self._generators = [torch.Generator(device=device).manual_seed(s) for s in self._replay.seeds]
        add(self.model.register_forward_pre_hook(self._begin, with_kwargs=True))
        for L, block in enumerate(core.layers):
            add(block.register_forward_hook(self._block(L)))
        add(core.norm.register_forward_hook(self._norm))
        add(self.model.lm_head.register_forward_hook(self._head))
        add(self.model.register_forward_hook(self._end))
        return self

    def __exit__(self, *exc) -> None:
        while self._handles:
            self._handles.pop().remove()
        self._cache = self._open = None

    @property
    def attached(self) -> int:
        return len(self._handles)

    def _begin(self, module, args, kw) -> None:
        import torch

        ids, mask, pos, cache = kw["input_ids"], kw.get("attention_mask"), kw.get("position_ids"), kw.get("past_key_values")
        n, problems = 0 if cache is None else int(cache.get_seq_length()), []
        rows = tuple(tuple(r) for r in ids.tolist())
        if mask is None or pos is None:
            masked, ok, width = (), False, 0
        else:
            m = mask.to(torch.long)
            lead = (m.cumsum(-1) == 0).sum(-1)
            masked, width = tuple(lead.tolist()), int(m.shape[-1])
            ok = bool(((m == 0) | (m == 1)).all()) and bool((m.sum(-1) == width - lead).all())
        if self.seen and len(self.seen[-1].ids) != len(rows):
            problems = self._removal(cache, len(self.seen[-1].ids), len(rows))
            self._after_removal = True
        self._cache = None                             # the previous cache may go now
        self.seen.append(_Seen(rows, tuple(tuple(r) for r in pos.tolist()) if pos is not None else (), masked, ok, width, n,
                               tuple(problems)))
        self._open = {"blocks": {}, "norm": None, "logits": None, "last": None}

    def _removal(self, cache, before: int, now: int) -> list[str]:
        """Every kept row of the cache bit for bit. Which rows were kept is established later from the emissions; here
        the surviving rows have to be SOME ordered choice of the old ones, the same in every layer."""
        import torch

        old = self._cache
        if old is None or cache is None or len(cache.layers) != self.layers or len(old) != self.layers:
            return ["the cache around a row removal was not observed completely"]

        def same(a, b) -> bool:
            size = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
            return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(size), b.contiguous().view(size))

        chosen: Optional[list[int]] = None
        for L, layer in enumerate(cache.layers):
            keys, values = old[L]
            if chosen is None:
                chosen, k = [], 0
                for r in range(before):
                    if k < now and same(keys[r], layer.keys[k]) and same(values[r], layer.values[k]):
                        chosen.append(r)
                        k += 1
                if len(chosen) != now:
                    return [f"layer {L}: surviving cache rows changed during row removal"]
            if not all(same(keys[r], layer.keys[k]) and same(values[r], layer.values[k]) for k, r in enumerate(chosen)):
                return [f"layer {L}: surviving cache rows changed during row removal"]
        self.kept_rows[len(self.seen)] = tuple(chosen or ())
        return []

    def _block(self, layer: int):
        def hook(module, args, output) -> None:
            o = self._open
            if o is None or layer != len(o["blocks"]):
                raise SchemaError(f"block {layer} ran out of order")
            if output.dtype != self.dtype or output.dim() != 3:
                raise SchemaError(f"block {layer}: {tuple(output.shape)} {output.dtype}")
            first = len(self.seen) == 1
            # a decode forward has one column per row; a prefill is hashed here, layer by layer, or not at all
            o["blocks"][layer] = output[:, -1].detach().clone() if not first else (
                [row_digests(_owned(r)) for r in output] if self.prompt else None)
            o["last"] = output.data_ptr()
        return hook

    def _norm(self, module, args, output) -> None:
        o = self._open
        if o is None or args[0].data_ptr() != o["last"]:
            raise SchemaError("the final RMSNorm did not read the raw output of the last block")
        o["norm"] = output[:, -1].detach()

    def _head(self, module, args, output) -> None:
        self._open["logits"] = output[:, -1].detach()          # type: ignore[index]

    def _end(self, module, args, output) -> None:
        import torch

        o, f = self._open, len(self.seen) - 1
        if o is None or len(o["blocks"]) != self.layers or o["norm"] is None or o["logits"] is None:
            raise SchemaError("the validator did not observe the complete forward")
        if f:
            stacked = _owned(torch.stack([o["blocks"][L] for L in range(self.layers)], dim=1))    # row, layer, hidden
            self.digests.append([[[d] for d in row_digests(r)] for r in stacked])
        else:
            rows = len(self.seen[0].ids)
            self.digests.append([[o["blocks"][L][r] for L in range(self.layers)] for r in range(rows)] if self.prompt
                                else None)
        cache = getattr(output, "past_key_values", None)
        self._cache = None if cache is None or len(self.seen[-1].ids) < 2 else [(x.keys, x.values) for x in cache.layers]
        self._retain(f, o["norm"], o["logits"])
        if self._replay is not None:
            self._draw(o["logits"])
        self._open = None

    # -- bounded retention
    def _hold(self, f: int, why: int) -> None:
        self._reasons[f] = self._reasons.get(f, 0) + why

    def _drop(self, f: int) -> None:
        self._reasons[f] -= 1
        if not self._reasons[f]:
            del self._reasons[f]
            norm, logits = self.kept.pop(f)
            self.held_bytes -= sum(t.numel() * t.element_size() for t in (norm, logits))

    def _retain(self, f: int, norm, logits) -> None:
        """Forward ``f`` processed generated index ``f - 1``; the prefill's logits predict the first token."""
        g = f - 1
        self.kept[f] = (_owned(norm), _owned(logits))
        self.held_bytes += sum(t.numel() * t.element_size() for t in self.kept[f])
        self.peak_held_bytes = max(self.peak_held_bytes, self.held_bytes)
        self._hold(f, 1)                               # the newest forward: it may be somebody's last
        if g < 0 or g in self._fixed:
            self._hold(f, 1)
        else:
            limit = CHECKPOINTS.random + self.SPARE
            for heap, s in zip(self._ranked, self.sequences):
                if g >= s.cap - 1:
                    continue
                key = (bytes(255 - b for b in _rank(s.seed, s.ranked_as, g)), f)       # the largest rank on top
                if len(heap) < limit:
                    heapq.heappush(heap, key)
                    self._hold(f, 1)
                elif key > heap[0]:
                    self._drop(heapq.heapreplace(heap, key)[1])
                    self._hold(f, 1)
        if self._previous is not None:                 # both sides of a removal, the last state of the removed rows and
            if self._after_removal or len(self.seen[self._previous].ids) != len(self.seen[f].ids):    # the next one
                self._hold(self._previous, 1)
                self._hold(f, 1)
                self._after_removal = len(self.seen[self._previous].ids) != len(self.seen[f].ids)
            self._drop(self._previous)
        self._previous = f
        if self.held_bytes > self.max_held_bytes:
            raise SafetyGateError(f"the validator would hold {self.held_bytes} bytes, {self.max_held_bytes} are allowed")

    # -- independent sampling beside the execution
    def _draw(self, logits) -> None:
        import torch

        r = self._replay
        assert r is not None
        given = self.seen[-1].ids
        if self._drawn and [row[-1] for row in given] != self._drawn:
            self.replay_problems.append(f"forward {len(self.seen) - 1}: the model was given other tokens than the replay drew")
            self._replay = None
            return
        step, tokens, live = len(self.seen), [], []
        for row, s in enumerate(self._live):
            if r.temperature == 0:
                token = int(torch.argmax(logits[row].to(torch.float32)))
            else:
                scores = nucleus_scores(logits[row], temperature=r.temperature, top_p=r.top_p)
                token = int(torch.multinomial(torch.softmax(scores, dim=0), 1, generator=self._generators[s]))
                self.draws += 1
            self.emitted.setdefault(r.sequence_ids[s], []).append(token)
            if token not in r.eos_ids and step < r.caps[s]:
                tokens.append(token)
                live.append(s)
        self._live, self._drawn = live, tokens


def replay_problems(seen: OriginalObserver, facts: Sequence[SequenceFacts]) -> list[str]:
    return seen.replay_problems + [f"{f.sequence_id}: the replay does not give the emitted ids" for f in facts
                                   if tuple(seen.emitted.get(f.sequence_id, ())) != f.emitted_ids]


def execution_problems(seen: OriginalObserver, facts: Sequence[SequenceFacts], *, eos_ids: Iterable[int],
                       interrupted: Iterable[str] = ()) -> list[str]:
    """The compact form of :func:`~.reference.check_execution`: tokens, padding, masks, positions, cache length, row
    removal and exact surviving cache rows against what the prompts, emissions and termination imply. Rows named in
    ``interrupted`` emitted what they emitted before a failure and did not end; the forward that failed is left out."""
    cut = set(interrupted)
    problems = termination_problems([f for f in facts if f.sequence_id not in cut], eos_ids)
    want, ran = expected_forwards(facts), seen.seen[:len(seen.digests)] if cut else seen.seen
    if len(ran) != len(want):
        return problems + [f"{len(ran)} forwards ran, {len(want)} are implied by the emissions"]
    lengths, width = {f.sequence_id: len(f.prompt_ids) for f in facts}, want[0].width
    kept = seen.kept_rows
    for e, o in zip(want, ran):
        at = f"forward {e.index}"
        problems += [f"{at}: {p}" for p in o.problems]
        if (len(o.ids), {len(r) for r in o.ids}) != (len(e.rows), {e.width}):
            problems.append(f"{at}: input shape {len(o.ids)} x {sorted({len(r) for r in o.ids})}")
            continue
        if o.cache_before != e.cache_length_before:
            problems.append(f"{at}: cache length {o.cache_before} != {e.cache_length_before}")
        if not o.mask_ok or len(o.positions) != len(e.rows) or o.mask_width != e.cache_length_before + e.width:
            problems.append(f"{at}: attention mask or position ids are incomplete")
            continue
        for r in e.rows:
            if o.ids[r.row][r.column_start:] != tuple(r.ids):
                problems.append(f"{at} row {r.row}: input tokens are not those of {r.sequence_id}")
            if o.positions[r.row][r.column_start:] != tuple(range(r.logical_start, r.logical_start + len(r.ids))):
                problems.append(f"{at} row {r.row}: position ids differ from the logical positions of {r.sequence_id}")
            if o.masked[r.row] != width - lengths[r.sequence_id]:
                problems.append(f"{at} row {r.row}: attention mask does not cover exactly the context of {r.sequence_id}")
        if e.index and len(e.rows) != len(want[e.index - 1].rows) and not o.problems and kept.get(e.index) != e.kept_rows:
            problems.append(f"{at}: cache rows {kept.get(e.index)} survived, {e.kept_rows} should have")
    return problems


def cached_final_states(seen: OriginalObserver, facts: Sequence[SequenceFacts]) -> dict[tuple[str, int], tuple[Any, Any]]:
    """(sequence, generated index) -> (normalized final state, raw logits) of the original execution, where kept."""
    out = {}
    for e in expected_forwards(facts):
        if e.index in seen.kept:
            norm, logits = seen.kept[e.index]
            for r in e.rows:
                out[(r.sequence_id, e.index - 1)] = (norm[r.row], logits[r.row])
    return out


# -- the store against the validator's own digests ---------------------------------------------------------------------------


class ExactReport(NamedTuple):
    expected: int
    verified: int                                      # declared exactly once and equal bit for bit
    declared: int
    problems: list[str]                                # the first ones; every bad coordinate is counted and in ``bad``
    bad: Mapping[tuple[str, int], str]                 # (sequence, logical position) -> failed | missing, any layer
    problem_count: int

    @property
    def status(self) -> str:
        if self.problem_count or self.bad or not self.expected == self.verified == self.declared:
            return "fail"
        return "pass" if self.expected else "not_applicable"

    def outcome(self, sequence_id: str, position: int) -> str:
        return self.bad.get((sequence_id, position), "verified")


Rows = Callable[[str, int, Sequence[int]], Mapping[int, Any]]          # (sequence, layer, positions) -> stored rows


def verify_store(seen: OriginalObserver, facts: Sequence[SequenceFacts], read: Rows,
                 stored: Mapping[tuple[str, int], Iterable[int]], *, window: int = 256, interrupted: Iterable[str] = ()
                 ) -> ExactReport:
    """:func:`~.reference.verify_coordinates` without the tensors: what must exist, what the store declares and what it
    returns in windows of ``window`` rows, each row against the digest the validator took in the same forward. An
    ``interrupted`` sequence was not completed, so nothing of it is judged here."""
    from collections import Counter

    first = 0 if seen.prompt else None
    where: dict[str, dict[int, tuple[int, int, int]]] = {f.sequence_id: {} for f in facts}
    for e in expected_forwards(facts):
        for r in e.rows:
            for i in range(len(r.ids)):
                if e.index or seen.prompt:
                    where[r.sequence_id][r.logical_start + i] = (e.index, r.row, i + r.column_start if not e.index else 0)
    problems: list[str] = []
    count = expected = verified = 0
    bad: dict[tuple[str, int], str] = {}
    width = next(iter(seen.model.parameters())).element_size() * int(seen.model.config.hidden_size)

    def note(text: str) -> None:
        nonlocal count
        count += 1
        if len(problems) < 50:
            problems.append(text)

    have = {k: Counter(v) for k, v in stored.items()}
    cut = set(interrupted)
    for f in (f for f in facts if f.sequence_id not in cut):
        s, want = f.sequence_id, sorted(where[f.sequence_id])
        if want != list(range(len(f.prompt_ids) if first is None else 0, len(f.logical_ids))):
            note(f"{s}: the observation does not cover the processed positions")
        for L in range(seen.layers):
            expected += len(want)
            declared = have.pop((s, L), Counter())
            for p in sorted(set(declared) - set(want))[:5]:
                note(f"{s} layer {L} position {p}: stored but not expected")
            end = len(f.logical_ids)
            if read(s, L, [end]).get(end) is not None:
                note(f"{s} layer {L} position {end}: returned for a token that was never processed")
            for at in range(0, len(want), window):
                part = want[at:at + window]
                rows = read(s, L, part)
                for p in part:
                    row, (i, r, c) = rows.get(p), where[s][p]
                    if row is None:
                        bad[(s, p)] = "missing" if bad.get((s, p)) != "failed" else "failed"
                        note(f"{s} layer {L} position {p}: missing")
                        continue
                    own = seen.digests[i][r][L][c] if i < len(seen.digests) and seen.digests[i] is not None and \
                        r < len(seen.digests[i]) and c < len(seen.digests[i][r][L]) else None
                    ok = row.dtype == seen.dtype and row.numel() * row.element_size() == width and \
                        own == row_digests(row.reshape(1, -1))[0]
                    if ok and declared[p] == 1:
                        verified += 1
                    else:
                        bad[(s, p)] = "failed"
                        note(f"{s} layer {L} position {p}: " + ("bits, dtype or shape differ" if not ok else
                                                                 f"declared {declared[p]} times"))
    for key in sorted(have, key=str):
        note(f"{key[0]} layer {key[1]}: stored but not expected")
    return ExactReport(expected, verified, sum(sum(1 for _ in v) for v in stored.values()), problems, bad, count)
