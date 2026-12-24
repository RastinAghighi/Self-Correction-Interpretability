"""Validator-owned observation, an independent coordinate oracle and matched references (TV-D2 R1-R12).

The production engine and capture are what is being checked, so nothing here reads their contexts, row maps, manifests
or caches bookkeeping. Expectations are rebuilt from three facts only: the prompt ids, the emitted ids and the
termination rule. :class:`ForwardRecorder` registers its own hooks on every decoder block, on the final RMSNorm and on
the output head, and sees what the model was actually given.

Terms: with prompt length ``P``, generated index ``g`` has logical position ``P + g`` once it was PROCESSED; the token
emitted last is never processed and has no activation. Reference activations and logits produced here are technical
evidence and can never replace an original (:data:`REFERENCE_ORIGIN`).
"""

from __future__ import annotations

import hashlib
import heapq
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Mapping, MutableMapping, NamedTuple, Optional, Sequence

from pydantic import Field, StrictInt, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...errors import SchemaError
from ...storage.ids import content_digest
from .numerics import exact_problem, same_bits

REFERENCE_ORIGIN = "technical_reference_never_an_original"
Fetch = Callable[[str, int, int], Any]                 # (sequence id, layer, logical position) -> stored row or None


@dataclass(frozen=True)
class SequenceFacts:
    sequence_id: str
    prompt_ids: tuple[int, ...]
    emitted_ids: tuple[int, ...]
    cap: int                                           # of the whole live execution, extension included (D-190)
    standard_boundary: Optional[int] = None            # end of the standard VIEW; never a limit of an extended execution

    @property
    def processed_generated(self) -> int:
        return max(len(self.emitted_ids) - 1, 0)

    @property
    def logical_ids(self) -> tuple[int, ...]:
        """Every processed token: the prompt and all emitted tokens except the last."""
        return self.prompt_ids + self.emitted_ids[:self.processed_generated]


class ExpectedRow(NamedTuple):
    sequence_id: str
    row: int
    column_start: int                                  # first non-padding column of this forward's input
    logical_start: int
    ids: tuple[int, ...]


class ExpectedForward(NamedTuple):
    index: int
    width: int
    cache_length_before: int
    rows: tuple[ExpectedRow, ...]
    kept_rows: Optional[tuple[int, ...]]               # rows of the previous forward that survive, in order


def termination_problems(facts: Sequence[SequenceFacts], eos_ids: Iterable[int]) -> list[str]:
    """The assigned cap bounds the emissions whether or not an end-of-sequence token occurs; its placement is judged
    separately. A standard boundary inside an extended execution is a view and ends nothing."""
    def positive(v) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and v > 0

    eos, out = set(eos_ids), []
    for s in facts:
        if not positive(s.cap):
            out.append(f"{s.sequence_id}: the assigned cap {s.cap!r} is not a positive integer")
            continue
        if s.standard_boundary is not None and not (positive(s.standard_boundary) and s.standard_boundary <= s.cap):
            out.append(f"{s.sequence_id}: the standard boundary {s.standard_boundary!r} is outside 1..{s.cap}")
        if len(s.emitted_ids) > s.cap:
            out.append(f"{s.sequence_id}: emitted {len(s.emitted_ids)} tokens, more than its cap {s.cap}")
        first = next((i for i, t in enumerate(s.emitted_ids) if t in eos), None)
        n = len(s.emitted_ids)
        if n == 0:
            out.append(f"{s.sequence_id}: nothing was emitted")
        elif first is not None and first != n - 1:
            out.append(f"{s.sequence_id}: emitted {n - 1 - first} token(s) after its end-of-sequence token")
        elif first is None and n < s.cap:
            out.append(f"{s.sequence_id}: ended after {n} tokens without an end-of-sequence token or its cap {s.cap}")
    return out


def expected_forwards(facts: Sequence[SequenceFacts]) -> list[ExpectedForward]:
    """The forwards a left-padded batch with immediate removal of finished rows must have performed."""
    width = max(len(s.prompt_ids) for s in facts)
    out = [ExpectedForward(0, width, 0, tuple(
        ExpectedRow(s.sequence_id, i, width - len(s.prompt_ids), 0, s.prompt_ids) for i, s in enumerate(facts)), None)]
    live = list(facts)
    for f in range(1, max(len(s.emitted_ids) for s in facts)):
        g = f - 1                                      # generated index processed by this forward
        kept = tuple(i for i, s in enumerate(live) if s.processed_generated > g)
        live = [live[i] for i in kept]
        out.append(ExpectedForward(f, 1, width + g, tuple(
            ExpectedRow(s.sequence_id, i, 0, len(s.prompt_ids) + g, (s.emitted_ids[g],))
            for i, s in enumerate(live)), kept))
    return out


# -- observation --------------------------------------------------------------------------------------------------------------


@dataclass
class ObservedForward:
    input_ids: Any
    attention_mask: Any
    position_ids: Any
    cache_length_before: int
    blocks: dict[int, Any] = field(default_factory=dict)            # layer -> raw block output (batch, columns, hidden)
    norm_input: Any = None
    norm_output: Any = None
    logits: Any = None
    cache_before: Optional[list] = None                             # only kept when the batch size changed
    previous_cache_after: Optional[list] = None


def _cache_tensors(cache) -> Optional[list]:
    if cache is None or not cache.get_seq_length():
        return None
    return [(x.keys.detach().clone(), x.values.detach().clone()) for x in cache.layers]


class ForwardRecorder:
    """Read-only hooks owned by the validator. Bounded use only: it keeps the tensors of every forward in memory."""

    def __init__(self, model):
        self.model = model
        self.forwards: list[ObservedForward] = []
        self._handles: list = []
        self._after: Optional[list] = None

    def __enter__(self) -> "ForwardRecorder":
        core = self.model.model
        add = self._handles.append
        add(self.model.register_forward_pre_hook(self._begin, with_kwargs=True))
        for L, block in enumerate(core.layers):
            add(block.register_forward_hook(self._block(L)))
        add(core.norm.register_forward_hook(self._norm))
        add(self.model.lm_head.register_forward_hook(self._logits))
        add(self.model.register_forward_hook(self._end))
        return self

    def __exit__(self, *exc) -> None:
        while self._handles:
            self._handles.pop().remove()

    def _begin(self, module, args, kw) -> None:
        cache, ids = kw.get("past_key_values"), kw["input_ids"]
        n = 0 if cache is None else int(cache.get_seq_length())
        copy = lambda t: None if t is None else t.detach().clone()       # noqa: E731
        f = ObservedForward(copy(ids), copy(kw.get("attention_mask")), copy(kw.get("position_ids")), n)
        if self.forwards and n and self.forwards[-1].input_ids.shape[0] != ids.shape[0]:
            f.cache_before, f.previous_cache_after = _cache_tensors(cache), self._after
        self.forwards.append(f)

    def _block(self, layer: int):
        def hook(module, args, output) -> None:
            if layer in self.forwards[-1].blocks:
                raise SchemaError(f"block {layer} ran twice in one forward")
            self.forwards[-1].blocks[layer] = output.detach().clone()
        return hook

    def _norm(self, module, args, output) -> None:
        self.forwards[-1].norm_input, self.forwards[-1].norm_output = args[0].detach().clone(), output.detach().clone()

    def _logits(self, module, args, output) -> None:
        self.forwards[-1].logits = output.detach().clone()

    def _end(self, module, args, output) -> None:
        self._after = _cache_tensors(getattr(output, "past_key_values", None))


# -- execution checks ----------------------------------------------------------------------------------------------------------


def removal_problems(o: ObservedForward, e: ExpectedForward, previous_rows: int, num_layers: int) -> list[str]:
    """The cache around one row removal: both observations complete, then every kept row bit for bit. Inventories are
    compared before contents, so a truncated observation cannot shorten the comparison."""
    import torch

    at, kept = f"forward {e.index}", list(e.kept_rows or ())
    problems = []
    for name, cache, rows in (("before", o.previous_cache_after, previous_rows), ("after", o.cache_before, len(kept))):
        if cache is None:
            problems.append(f"{at}: cache contents {name} the removal were not observed")
            continue
        if len(cache) != num_layers:
            problems.append(f"{at}: cache contents {name} the removal cover {len(cache)} of {num_layers} layers")
        for L, layer in enumerate(cache):
            if not isinstance(layer, (tuple, list)) or len(layer) != 2 or any(t is None for t in layer):
                problems.append(f"{at} layer {L}: key and value were not both observed {name} the removal")
                continue
            for part, t in zip(("key", "value"), layer):
                if t.dim() != 4 or t.shape[0] != rows or t.shape[2] != e.cache_length_before:
                    problems.append(f"{at} layer {L} {part}: shape {tuple(t.shape)} {name} the removal, expected "
                                    f"{rows} rows and {e.cache_length_before} columns")
    if problems:
        return problems
    index = torch.tensor(kept, dtype=torch.long)
    for L in range(num_layers):
        for part in (0, 1):
            why = exact_problem(o.previous_cache_after[L][part][index], o.cache_before[L][part])   # type: ignore[index]
            if why:
                problems.append(f"{at} layer {L} {('key', 'value')[part]}: surviving cache rows changed during row "
                                f"removal ({why})")
    return problems


def check_execution(seen: Sequence[ObservedForward], facts: Sequence[SequenceFacts], *, eos_ids: Iterable[int],
                    num_layers: int) -> list[str]:
    """What the model was given against what the prompts, emissions and termination imply: tokens, padding mask,
    position ids, cache length, row removal, raw final-norm input and the exact surviving cache contents."""
    problems = termination_problems(facts, eos_ids)
    want = expected_forwards(facts)
    if len(seen) != len(want):
        return problems + [f"{len(seen)} forwards ran, {len(want)} are implied by the emissions"]
    lengths = {s.sequence_id: len(s.prompt_ids) for s in facts}
    width = want[0].width
    for e, o in zip(want, seen):
        at = f"forward {e.index}"
        if tuple(o.input_ids.shape) != (len(e.rows), e.width):
            problems.append(f"{at}: input shape {tuple(o.input_ids.shape)} != {(len(e.rows), e.width)}")
            continue
        if o.cache_length_before != e.cache_length_before:
            problems.append(f"{at}: cache length {o.cache_length_before} != {e.cache_length_before}")
        for r in e.rows:
            if o.input_ids[r.row, r.column_start:].tolist() != list(r.ids):
                problems.append(f"{at} row {r.row}: input tokens are not those of {r.sequence_id}")
            pos = list(range(r.logical_start, r.logical_start + len(r.ids)))
            if o.position_ids is None or o.position_ids[r.row, r.column_start:].tolist() != pos:
                problems.append(f"{at} row {r.row}: position ids differ from the logical positions of {r.sequence_id}")
            mask = [0] * (width - lengths[r.sequence_id]) + [1] * (r.logical_start + len(r.ids))
            if o.attention_mask is None or o.attention_mask[r.row].tolist() != mask:
                problems.append(f"{at} row {r.row}: attention mask does not cover exactly the context of "
                                f"{r.sequence_id}")
        if sorted(o.blocks) != list(range(num_layers)):
            problems.append(f"{at}: observed blocks {sorted(o.blocks)} of {num_layers}")
        elif not same_bits(o.blocks[num_layers - 1], o.norm_input):
            problems.append(f"{at}: the final RMSNorm input is not the raw output of block {num_layers - 1}")
        before = len(want[e.index - 1].rows) if e.index else len(e.rows)
        if len(e.rows) != before:                      # required here, whatever was or was not observed
            problems += removal_problems(o, e, before, num_layers)
    return problems


class CoordinateReport(NamedTuple):
    expected: int
    verified: int                                      # declared exactly once AND retrieved bit for bit
    problems: list[str]
    declared: int = 0                                  # entries of the stored inventory, duplicates included

    @property
    def status(self) -> str:
        """``not_applicable``: nothing was expected and nothing was found, which verifies nothing (D-217)."""
        if self.problems or self.verified != self.expected or self.declared != self.expected:
            return "fail"
        return "pass" if self.expected else "not_applicable"


def expected_coordinates(facts: Sequence[SequenceFacts], num_layers: int, *, prompt: bool = False
                         ) -> dict[tuple[str, int], list[int]]:
    """(sequence, layer) -> logical positions that must be stored: processed generated tokens, and prompt ones if asked."""
    return {(s.sequence_id, L): list(range(0 if prompt else len(s.prompt_ids), len(s.logical_ids)))
            for s in facts for L in range(num_layers)}


def verify_coordinates(seen: Sequence[ObservedForward], facts: Sequence[SequenceFacts], fetch: Fetch,
                       stored: Mapping[tuple[str, int], Iterable[int]], *, num_layers: int, prompt: bool = False,
                       outcomes: Optional[MutableMapping[tuple[str, int, int], tuple[str, str]]] = None
                       ) -> CoordinateReport:
    """Three inventories are reconciled: what must exist, what the store DECLARES (``stored``, multiplicity intact) and
    what it RETURNS. Every expected coordinate is declared exactly once and equals the validator's own observation of
    the same forward bit for bit; nothing else is declared or returned (padding, terminal token, inactive row).
    ``outcomes``, if given, receives (same-forward, storage) per expected coordinate: the bits, and the inventory."""
    note = {} if outcomes is None else outcomes
    where: dict[tuple[str, int], tuple[int, int, int]] = {}
    for e in expected_forwards(facts):
        for r in e.rows:
            for i in range(len(r.ids)):
                where[(r.sequence_id, r.logical_start + i)] = (e.index, r.row, r.column_start + i)
    want = expected_coordinates(facts, num_layers, prompt=prompt)
    have = {k: Counter(v) for k, v in stored.items()}
    problems = [f"{s}: sequence identity expected {n} times" for s, n in
                Counter(f.sequence_id for f in facts).items() if n > 1]
    verified, total = 0, sum(len(v) for v in want.values())
    for key in sorted(set(have) - set(want), key=str):
        problems.append(f"{key[0]} layer {key[1]}: stored but not expected")
    after = {s.sequence_id: len(s.logical_ids) for s in facts}
    for (seq, L), positions in want.items():
        declared = have.get((seq, L), Counter())
        if positions and (seq, L) not in have:
            problems.append(f"{seq} layer {L}: no stored inventory")
        extra = sorted(set(declared) - set(positions))
        if extra:
            problems.append(f"{seq} layer {L}: unexpected positions {extra[:5]}")
        repeated = sorted(p for p, n in declared.items() if n > 1)
        if repeated:
            problems.append(f"{seq} layer {L}: positions stored more than once {repeated[:5]}")
        absent = [p for p in positions if not declared[p]]
        if absent and (seq, L) in have:
            problems.append(f"{seq} layer {L}: positions missing from the inventory {absent[:5]}")
        if fetch(seq, L, after[seq]) is not None:
            problems.append(f"{seq} layer {L} position {after[seq]}: returned for a token that was never processed")
        for p in positions:
            got = fetch(seq, L, p)
            note[(seq, L, p)] = ("missing", "missing")
            if got is None:
                problems.append(f"{seq} layer {L} position {p}: missing" +
                                (" although the inventory declares it" if declared[p] else ""))
                continue
            f, row, col = where[(seq, p)]
            own = seen[f].blocks.get(L) if f < len(seen) else None
            if own is None or row >= own.shape[0] or col >= own.shape[1]:
                problems.append(f"{seq} layer {L} position {p}: the validator did not observe this forward")
                continue
            why = exact_problem(own[row, col], got)
            note[(seq, L, p)] = ("failed", "failed") if why else (
                "verified", "verified" if declared[p] == 1 else "failed")
            if why:
                problems.append(f"{seq} layer {L} position {p}: {why}")
            elif declared[p] == 1:
                verified += 1
    return CoordinateReport(total, verified, problems, sum(sum(c.values()) for c in have.values()))


# -- checkpoints ------------------------------------------------------------------------------------------------------------------


class CheckpointPolicy(ContractModel):
    """The one checkpoint rule: :func:`select_checkpoints` applies it, :meth:`bound` prices it for the plan. Generated
    indices; a transition at index ``i`` is checked on both sides, ``i - 1`` and ``i``."""

    version: Literal["tv-checkpoint/1"] = "tv-checkpoint/1"
    early: tuple[NonNegStrictInt, ...] = (0, 1, 2, 3, 7, 15, 31)
    geometric_start: PosStrictInt = 63                 # then 2g + 1
    random: NonNegStrictInt = 4
    events: tuple[str, ...] = ("block_transition", "shard_transition", "before_removal", "after_removal",
                               "next_after_removal", "row_change", "extension")
    last_processed: Literal[True] = True

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    def geometric(self, cap: int) -> list[int]:
        out, g = [], self.geometric_start
        while g < cap - 1:
            out.append(g)
            g = 2 * g + 1
        return out

    def planned_events(self, cap: int, *, block_rows: Optional[int] = None, shard_rows: Optional[int] = None,
                       standard_boundary: Optional[int] = None) -> dict[str, list[int]]:
        """Events whose place is known before execution: regular storage boundaries and the end of a standard view."""
        def both_sides(step: int) -> list[int]:
            return [i for b in range(step, cap, step) for i in (b - 1, b) if i < cap - 1]

        out = {}
        if block_rows:
            out["block_transition"] = both_sides(block_rows)
        if shard_rows:
            out["shard_transition"] = both_sides(shard_rows)
        if standard_boundary and standard_boundary < cap:
            out["extension"] = [i for i in (standard_boundary - 1, standard_boundary) if i < cap - 1]
        return out

    def bound(self, prompt_tokens: int, cap: int, events: Optional[Mapping[str, Iterable[int]]] = None, *,
              unplaced: int = 0) -> "ReferenceWork":
        """No realized selection costs more: not for a shorter length, another seed, fewer events, or up to
        ``unplaced`` further event indices at unknown places.

        Let D be the rule-based and event indices below ``cap - 1``. Whatever happens, a selection is a subset of D
        plus at most ``1 + random + unplaced`` other indices (the last processed one, the random ones, the unplaced
        ones). Charging all of D and that many of the LARGEST indices outside D dominates it, in count and in tokens,
        because a reference for index i processes ``prompt + i + 1`` tokens. (For fixed events the cost never falls with
        the length or with a further event, which the tests check exhaustively; the bound does not rely on it.)"""
        if min(prompt_tokens, cap) < 1 or unplaced < 0:
            raise SchemaError("a reference bound needs a positive prompt length and cap")
        fixed = {i for i in (*self.early, *self.geometric(cap), *(i for v in (events or {}).values() for i in v))
                 if 0 <= i < cap - 1}
        free, others = 1 + self.random + unplaced, []
        i = cap - 2
        while i >= 0 and len(others) < free:
            if i not in fixed:
                others.append(i)
            i -= 1
        chosen = [*fixed, *others]
        return ReferenceWork(len(chosen), len(chosen) * (prompt_tokens + 1) + sum(chosen))


    @staticmethod
    def every_prefix(prompt_tokens: int, processed: int) -> "ReferenceWork":
        """The cost of recomputing EVERY processed generated position once. Checkpoints are a set of such positions, so
        no placement of storage boundaries costs more. An accounting envelope for one distinct sequence; it covers no
        repeated reference run."""
        if prompt_tokens < 1 or processed < 0:
            raise SchemaError("an envelope needs a positive prompt length and a non-negative processed length")
        return ReferenceWork(processed, processed * prompt_tokens + processed * (processed + 1) // 2)


class ReferenceWork(NamedTuple):
    forwards: int
    tokens: int                                        # processed by unbatched, uncached forwards

    def __add__(self, other) -> "ReferenceWork":       # type: ignore[override]
        return ReferenceWork(self.forwards + other.forwards, self.tokens + other.tokens)


CHECKPOINTS = CheckpointPolicy()


def reference_work(prompt_tokens: int, selected: Iterable[Mapping[str, Any]]) -> ReferenceWork:
    """The work of one realized selection: one forward of the whole prefix per checkpoint."""
    index = [c["index"] for c in selected]
    return ReferenceWork(len(index), sum(prompt_tokens + i + 1 for i in index))


def _rank(seed: int, sequence_id: str, index: int) -> bytes:
    return hashlib.sha256(f"tv-checkpoint/1|{seed}|{sequence_id}|{index}".encode("utf-8")).digest()


def select_checkpoints(processed: int, *, cap: int, seed: int, sequence_id: str,
                       events: Optional[Mapping[str, Iterable[int]]] = None,
                       policy: CheckpointPolicy = CHECKPOINTS) -> dict[str, list]:
    """Generated indices to verify against an independent reference. The RULE is fixed before execution; it depends on
    the realized length only through which indices exist. Early and geometric indices, both sides of every event, the
    last processed index, and four seeded random others; duplicates are merged with all their reasons."""
    if cap < 1 or not 0 <= processed < cap:
        raise SchemaError(f"{sequence_id}: {processed} processed generated tokens under a cap of {cap}")
    if set(events or {}) - set(policy.events):
        raise SchemaError(f"events outside the checkpoint policy: {sorted(set(events or {}) - set(policy.events))}")
    reasons: dict[int, list[str]] = {}
    unreached: list[dict] = []

    def add(index: int, why: str) -> None:
        if not 0 <= index < cap - 1:                   # the token at the cap is emitted, never processed
            return
        if index < processed:
            reasons.setdefault(index, []).append(why)
        else:
            unreached.append({"index": index, "reason": why})

    for i in policy.early:
        add(i, "early")
    for i in policy.geometric(cap):
        add(i, "geometric")
    for name, indices in (events or {}).items():
        for i in indices:
            add(i, name)
    if processed:
        add(processed - 1, "last_processed")
    others = (i for i in range(processed) if i not in reasons)
    for i in heapq.nsmallest(policy.random, others, key=lambda i: _rank(seed, sequence_id, i)):
        reasons[i] = ["random"]
    return {"selected": [{"index": i, "reasons": sorted(set(r))} for i, r in sorted(reasons.items())],
            "unreached": unreached}


def compaction_events(facts: Sequence[SequenceFacts]) -> dict[str, dict[str, list[int]]]:
    """Per surviving sequence: the generated index processed just before a row removal, just after it, and next."""
    out: dict[str, dict[str, list[int]]] = {s.sequence_id: {} for s in facts}
    previous = expected_forwards(facts)
    for before, now in zip(previous, previous[1:]):
        if len(now.rows) == len(before.rows):
            continue
        old = {r.sequence_id: r.row for r in before.rows}
        for r in now.rows:
            e = out[r.sequence_id]
            i = now.index - 1
            e.setdefault("before_removal", []).append(i - 1)
            e.setdefault("after_removal", []).append(i)
            e.setdefault("next_after_removal", []).append(i + 1)
            if old[r.sequence_id] != r.row:
                e.setdefault("row_change", []).append(i)
    return out


# -- hybrid candidate ----------------------------------------------------------------------------------------------------------------

Method = Literal["same_forward", "storage", "complete_causal", "isolated_prefix"]
METHODS: tuple[str, ...] = ("same_forward", "storage", "complete_causal", "isolated_prefix")
Outcome = Literal["verified", "investigate", "failed", "missing", "blocked", "not_reached", "not_applicable"]
STORAGE_EVENTS = ("block_transition", "shard_transition")


class HybridReferencePolicy(ContractModel):
    """A CANDIDATE for natural cases with a long assigned cap. One complete cache-free forward covers every checkpoint;
    the isolated prefixes of :class:`CheckpointPolicy` stay, except that at most three storage boundaries (first,
    middle, last) are recomputed in isolation instead of all. Every other case keeps the isolated policy. Causal
    equivalence of the two references is a mathematical statement, not a measurement: until calibration measured it and
    the owner reviewed it, nothing may be qualified with this policy."""

    version: Literal["tv-hybrid-reference/1"] = "tv-hybrid-reference/1"
    status: Literal["unqualified candidate"] = "unqualified candidate"
    isolated: CheckpointPolicy = CheckpointPolicy()
    population: Literal["natural"] = "natural"
    min_assigned_cap: PosStrictInt = 8192              # the ASSIGNED cap decides, never the realized length or a result
    sentinels: Literal["first, middle, last; the earlier central boundary of an even count"] = \
        "first, middle, last; the earlier central boundary of an even count"
    boundaries: Literal["ordered union of block and shard boundaries over all layers"] = \
        "ordered union of block and shard boundaries over all layers"
    complete_input: Literal["prompt and processed generated ids"] = "prompt and processed generated ids"

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    def applies(self, cap: int, *, natural: bool) -> bool:
        return natural and cap >= self.min_assigned_cap

    @staticmethod
    def pick(boundaries: Iterable[int]) -> list[int]:
        b = sorted(set(boundaries))
        return sorted({b[0], b[(len(b) - 1) // 2], b[-1]}) if b else []

    def select(self, processed: int, *, cap: int, seed: int, sequence_id: str,
               boundaries: Optional[Mapping[str, Iterable[int]]] = None,
               events: Optional[Mapping[str, Iterable[int]]] = None) -> dict[str, list]:
        """What one realized sequence needs. ``boundaries``: per storage event, the generated index that opens a new
        block or shard, from any layer. A boundary is eligible once both of its sides were processed. ``selected`` are
        the isolated prefixes, ``required`` every index with the methods that must verify it."""
        if not self.applies(cap, natural=True):
            raise SchemaError(f"{sequence_id}: a cap of {cap} keeps the isolated-prefix policy")
        if set(boundaries or {}) - set(STORAGE_EVENTS) or set(events or {}) & set(STORAGE_EVENTS):
            raise SchemaError("storage boundaries and execution events are given apart")
        source = {k: tuple(v) for k, v in (boundaries or {}).items()}               # read once
        events = {k: tuple(v) for k, v in (events or {}).items()}
        opened = {k: {b for b in v if 1 <= b < cap - 1} for k, v in source.items()}
        eligible = {b for v in opened.values() for b in v if b < processed}
        chosen = self.pick(eligible)
        both = lambda v: [i for b in sorted(v) for i in (b - 1, b)]                    # noqa: E731
        got = select_checkpoints(processed, cap=cap, seed=seed, sequence_id=sequence_id, policy=self.isolated, events={
            **events, **{k: both(v & set(chosen)) for k, v in opened.items()}})
        isolated = {c["index"]: c["reasons"] for c in got["selected"]}
        why: dict[int, set[str]] = {i: set(r) for i, r in isolated.items()}
        late = {(u["index"], u["reason"]) for u in got["unreached"]}
        for k, v in opened.items():
            for i in both(v):
                if i < processed:
                    why.setdefault(i, set()).add(k)
                else:
                    late.add((i, k))
        named = lambda given: tuple((k, tuple(sorted(set(v)))) for k, v in sorted(given.items()))      # noqa: E731
        return {"basis": SelectionBasis(policy=self, sequence_id=sequence_id, processed=processed, cap=cap, seed=seed,
                                        boundaries=named(source),
                                        events=named(events)),
                "selected": got["selected"], "sentinels": chosen, "eligible_boundaries": sorted(eligible),
                "required": [{"index": i, "reasons": sorted(r), "methods": [
                    m for m in METHODS if m != "isolated_prefix" or i in isolated]} for i, r in sorted(why.items())],
                "unreached": [{"index": i, "reason": r} for i, r in sorted(late)]}

    def bound(self, prompt_tokens: int, cap: int, events: Optional[Mapping[str, Iterable[int]]] = None, *,
              unplaced: int = 0) -> tuple[ReferenceWork, ReferenceWork]:
        """(isolated prefixes, complete forward). Wherever blocks close, the sentinels are at most six indices, so they
        are priced as six indices at unknown places. The complete forward processes the prompt too."""
        if set(events or {}) & set(STORAGE_EVENTS):
            raise SchemaError("storage boundaries are priced by the sentinel rule")
        isolated = self.isolated.bound(prompt_tokens, cap, events, unplaced=unplaced + 6)
        return isolated, ReferenceWork(1, prompt_tokens + cap - 1) if cap > 1 else ReferenceWork(0, 0)


HYBRID = HybridReferencePolicy()


class SelectionBasis(ContractModel):
    """Everything the obligations of one realized sequence follow from. ``cap`` tokens were assigned, ``processed``
    generated ones were processed, and generated index ``processed`` is the token emitted last, which has no state."""

    policy: HybridReferencePolicy
    sequence_id: str = Field(min_length=1)
    processed: NonNegStrictInt
    cap: PosStrictInt
    seed: StrictInt
    boundaries: tuple[tuple[str, tuple[StrictInt, ...]], ...] = ()
    events: tuple[tuple[str, tuple[StrictInt, ...]], ...] = ()

    def selection(self) -> dict[str, Any]:
        return self.policy.select(self.processed, cap=self.cap, seed=self.seed, sequence_id=self.sequence_id,
                                  boundaries=dict(self.boundaries), events=dict(self.events))


class MethodOutcomes(ContractModel):
    same_forward: Outcome
    storage: Outcome
    complete_causal: Outcome
    isolated_prefix: Outcome

    def __getitem__(self, method: str) -> str:
        return getattr(self, method)

    def values(self) -> tuple[str, ...]:
        return tuple(getattr(self, m) for m in METHODS)


class CoverageRow(ContractModel):
    index: NonNegStrictInt
    reasons: tuple[str, ...]
    outcomes: MethodOutcomes


class Observation(ContractModel):
    """One submitted outcome that no obligation asked for (``why`` empty) or that is invalid (``why`` says so)."""

    method: Method
    index: StrictInt
    outcome: Outcome
    why: Literal["", "that was never processed", "reported more than once"] = ""


def _judge(basis: SelectionBasis, rows: Sequence[CoverageRow], additional: Sequence[Observation],
           rejected: Sequence[Observation]) -> tuple[str, list[str]]:
    """Status and problems, from the obligations of ``basis`` alone. Raises if ``rows`` are not those obligations."""
    want = basis.selection()
    required = {r["index"]: r for r in want["required"]}
    late: dict[int, set[str]] = {}
    for u in want["unreached"]:
        late.setdefault(u["index"], set()).add(u["reason"])
    if [r.index for r in rows] != [*required, *sorted(set(late) - set(required))]:
        raise ValueError("the rows are not the obligations of this sequence")
    asserted = ("not_applicable", "not_reached")       # derived below; as a submitted outcome they establish nothing
    seen, problems = set(), [f"{o.method}: an outcome for index {o.index} {o.why}" for o in rejected]
    for r in rows:
        need = required.get(r.index)
        if sorted(r.reasons) != sorted(need["reasons"] if need else late[r.index]):
            raise ValueError(f"index {r.index}: other reasons than the selection gives")
        for m in METHODS:
            got, methods = r.outcomes[m], need["methods"] if need else ()
            if m not in methods:
                if got != ("not_applicable" if need else "not_reached"):
                    raise ValueError(f"index {r.index} {m}: {got}, although nothing requires it there")
                continue
            seen.add("missing" if got in asserted else got)
            if got != "verified":
                problems.append(f"index {r.index} {m}: {got}" + (" was asserted for a required check" if got in asserted
                                                                  else ""))
    keys = [(o.method, o.index) for o in additional]
    if len(set(keys)) != len(keys):
        raise ValueError("an additional observation is listed twice")
    for o in additional:
        if o.why or not 0 <= o.index < basis.processed or o.index in required and \
                o.method in required[o.index]["methods"]:
            raise ValueError(f"{o.method} index {o.index} is no additional observation")
        seen.add("missing" if o.outcome in asserted else o.outcome)
        if o.outcome != "verified":
            problems.append(f"index {o.index} {o.method}: {o.outcome} (not required)")
    for o in rejected:
        if not o.why or (o.why == "reported more than once") != (0 <= o.index < basis.processed):
            raise ValueError(f"{o.method} index {o.index} is not rejected for the stated reason")
    if rejected or "failed" in seen:
        return "failed", problems
    if seen & {"missing", "blocked"}:
        return "incomplete", problems
    if "investigate" in seen:
        return "investigate", problems
    return ("complete" if required else "not_applicable"), problems


class HybridCoverage(ContractModel):
    """Which method verified which generated index. Technical evidence about one sequence; it qualifies nothing. The
    record carries the basis of its obligations and is judged again whenever it is built or loaded, so a status that
    its own content does not support cannot be stated. It cannot show evidence that was never submitted to it, nor that
    its basis is the realized one: whoever receives a record calls :meth:`check_basis`."""

    basis: SelectionBasis
    policy_sha256: Sha256Hex
    policy_status: Literal["unqualified candidate"] = "unqualified candidate"
    sequence_id: str
    status: Literal["complete", "incomplete", "investigate", "failed", "not_applicable"]
    rows: tuple[CoverageRow, ...]
    additional: tuple[Observation, ...] = ()           # valid observations beyond the obligations
    rejected: tuple[Observation, ...] = ()             # invalid evidence; any of it fails the sequence
    problems: tuple[str, ...]
    qualifies: Literal[False] = False

    @model_validator(mode="after")
    def _supported(self) -> "HybridCoverage":
        if self.policy_sha256 != self.basis.policy.sha256 or self.sequence_id != self.basis.sequence_id:
            raise ValueError("the policy or the sequence is not that of the basis")
        status, problems = _judge(self.basis, self.rows, self.additional, self.rejected)
        if self.status != status or list(self.problems) != problems:
            raise ValueError(f"the content supports {status} with {len(problems)} problem(s), not {self.status} with "
                             f"{len(self.problems)}")
        return self

    def check_basis(self, authoritative: SelectionBasis) -> None:
        """``authoritative`` comes from the execution (realized length, storage boundaries, events), not from a record."""
        wrong = [k for k in SelectionBasis.model_fields if getattr(self.basis, k) != getattr(authoritative, k)]
        if wrong:
            raise SchemaError(f"{self.sequence_id}: the coverage was judged for another {', '.join(wrong)}")


Evidence = Mapping[int, str] | Iterable[tuple[int, str]]
_WORST = ("failed", "missing", "blocked", "not_reached", "not_applicable", "investigate", "verified")


def hybrid_coverage(selection: Mapping[str, Any], evidence: Mapping[str, Evidence], *, sequence_id: str,
                    policy: Optional[HybridReferencePolicy] = None) -> HybridCoverage:
    """Requirements against evidence, method by method: no method stands in for another one, and an unreported index is
    ``missing``. ``evidence``: method -> generated index -> outcome over all layers, or (index, outcome) pairs, where a
    repetition is visible.

    The obligations are derived again from the basis of the selection; a selection that says anything else is refused.
    ``not_applicable`` and ``not_reached`` are derived too: submitting them discharges nothing. Values of a wrong kind
    are refused; an index without a processed position, and a repeated one, are kept and fail the sequence."""
    basis = SelectionBasis.model_validate(selection["basis"].model_dump())
    want = basis.selection()
    if {**selection} != want:
        raise SchemaError(f"{sequence_id}: the selection is not the one its basis gives")
    if sequence_id != basis.sequence_id or policy not in (None, basis.policy):
        raise SchemaError(f"{sequence_id}: the selection belongs to {basis.sequence_id} or to another policy")
    if set(evidence) - set(METHODS):
        raise SchemaError(f"unknown reference methods {sorted(map(str, set(evidence) - set(METHODS)))}")
    found: dict[str, dict[int, str]] = {m: {} for m in METHODS}
    rejected = []
    for method, given in evidence.items():
        for index, outcome in given.items() if isinstance(given, Mapping) else given:
            if type(index) is not int:
                raise SchemaError(f"{method}: {index!r} is no generated index")
            if not isinstance(outcome, str) or outcome not in _WORST:
                raise SchemaError(f"{method} index {index}: {outcome!r} is no outcome")
            if not 0 <= index < basis.processed:
                rejected.append(Observation(method=method, index=index, outcome=outcome,
                                            why="that was never processed"))
                continue
            if index in found[method]:
                rejected.append(Observation(method=method, index=index, outcome=outcome, why="reported more than once"))
                outcome = min(outcome, found[method][index], key=_WORST.index)
            found[method][index] = outcome
    rows, used = [], set()
    for r in want["required"]:
        used |= {(m, r["index"]) for m in r["methods"]}
        rows.append(CoverageRow(index=r["index"], reasons=r["reasons"], outcomes={
            m: found[m].get(r["index"], "missing") if m in r["methods"] else "not_applicable" for m in METHODS}))
    done = {r.index for r in rows}
    late: dict[int, set[str]] = {}
    for u in want["unreached"]:
        if u["index"] not in done:
            late.setdefault(u["index"], set()).add(u["reason"])
    rows += [CoverageRow(index=i, reasons=sorted(w), outcomes={m: "not_reached" for m in METHODS})
             for i, w in sorted(late.items())]
    additional = [Observation(method=m, index=i, outcome=o) for m in METHODS for i, o in sorted(found[m].items())
                  if (m, i) not in used]
    status, problems = _judge(basis, rows, additional, rejected)
    return HybridCoverage(basis=basis, policy_sha256=basis.policy.sha256, sequence_id=sequence_id, status=status, rows=rows,
                          additional=additional, rejected=rejected, problems=problems)


# -- obligations and reuse ----------------------------------------------------------------------------------------------------------


class ReferenceIdentity(ContractModel):
    """What one reference forward computes. ``None`` means not known yet; an identity with unknown parts can be counted
    in a plan, under the condition that the parts turn out equal, but permits no reuse in an execution."""

    input_binding: Optional[str] = Field(default=None, min_length=1)         # the planned token sequence it reads
    input_ids_sha256: Optional[Sha256Hex] = None       # of the exact ids of this forward
    prefix_tokens: PosStrictInt                        # ids this forward processes
    coordinate: Optional[NonNegStrictInt] = None       # logical position verified; None: every position
    method: Literal["isolated_prefix", "complete_causal"]
    model_files_sha256: Optional[Sha256Hex] = None
    tokenizer_files_sha256: Optional[Sha256Hex] = None
    configuration_sha256: Optional[Sha256Hex] = None   # precision, attention implementation, kernels, software, device
    dtype: str = Field(min_length=1)
    attention: Optional[str] = None
    cache: Literal["none"] = "none"
    layout: Literal["one unpadded row, positions from 0, causal mask"] = "one unpadded row, positions from 0, causal mask"
    provenance: Literal["independent recomputation"] = "independent recomputation"
    independent_run: NonNegStrictInt = 0               # deliberate repetitions stay apart

    @model_validator(mode="after")
    def _coordinate(self) -> "ReferenceIdentity":
        if self.coordinate != (self.prefix_tokens - 1 if self.method == "isolated_prefix" else None):
            raise ValueError("an isolated prefix verifies its last position, a complete forward every position")
        return self

    @property
    def unknown(self) -> list[str]:
        return [k for k in ("input_binding", "input_ids_sha256", "model_files_sha256", "tokenizer_files_sha256",
                            "configuration_sha256", "attention") if getattr(self, k) is None]


def reuse_problems(done: ReferenceIdentity, needed: ReferenceIdentity) -> list[str]:
    """Why a finished reference must not serve another obligation (RC4); empty: every relevant part is known and equal.
    Nothing executes this check yet; the pretrained runner (G2) has to."""
    out = [f"{k} is not known" for k in sorted({*done.unknown, *needed.unknown})]
    return out + [f"{k} differs" for k in ReferenceIdentity.model_fields if getattr(done, k) != getattr(needed, k)
                  and None not in (getattr(done, k), getattr(needed, k))]


class ReferenceObligation(ContractModel):
    identity: ReferenceIdentity
    reasons: tuple[str, ...]


def merge_obligations(items: Iterable[ReferenceObligation]) -> list[ReferenceObligation]:
    """Obligations counted once for a plan, in order, each with all its reasons. Only equal identities that name their
    planned input merge; one without a binding is unproven and stays a separate forward."""
    out: dict[Any, ReferenceObligation] = {}
    for n, o in enumerate(items):
        key = o.identity.model_dump_json() if o.identity.input_binding else n
        old = out.get(key)
        out[key] = o if old is None else ReferenceObligation(
            identity=o.identity, reasons=tuple(sorted({*old.reasons, *o.reasons})))
    return list(out.values())


def isolated_obligations(prompt_tokens: int, selection: Mapping[str, Any], *, binding: Optional[str], dtype: str,
                         label: str = "") -> list[ReferenceObligation]:
    return [ReferenceObligation(
        identity=ReferenceIdentity(input_binding=binding, prefix_tokens=prompt_tokens + c["index"] + 1, dtype=dtype,
                                   coordinate=prompt_tokens + c["index"], method="isolated_prefix"),
        reasons=tuple(f"{label}{r}" for r in c["reasons"])) for c in selection["selected"]]


def obligation_work(items: Iterable[ReferenceObligation]) -> ReferenceWork:
    length = [o.identity.prefix_tokens for o in items]
    return ReferenceWork(len(length), sum(length))


# -- independent recomputation ----------------------------------------------------------------------------------------------


class CacheFreeState(NamedTuple):
    blocks: dict[int, Any]                             # layer -> raw block output at the last position
    logits: Any                                        # raw logits predicting the next token
    origin: str = REFERENCE_ORIGIN
    method: str = "isolated_prefix"                    # which reference this is; one never stands in for the other
    norm_input: Any = None                             # raw final decoder output
    norm_output: Any = None                            # normalized final state


def cache_free_state(model, ids: Sequence[int]) -> CacheFreeState:
    """One unbatched, unpadded forward of the original ids, without a cache. Offline fixtures only."""
    import torch

    from ...generation.models import authorize_offline_model

    authorize_offline_model(model)
    with ForwardRecorder(model) as rec, torch.inference_mode():
        model(input_ids=torch.tensor([list(ids)], dtype=torch.long), use_cache=False)
    o = rec.forwards[0]
    return CacheFreeState({L: t[0, -1] for L, t in o.blocks.items()}, o.logits[0, -1],
                          norm_input=o.norm_input[0, -1], norm_output=o.norm_output[0, -1])


@dataclass(frozen=True)
class CompleteCausalReference:
    """One cache-free forward over a whole processed sequence. Recomputed technical evidence, never an original."""

    sequence_id: str
    ids: tuple[int, ...]
    blocks: Mapping[int, Any]                          # layer -> (positions, hidden)
    logits: Any                                        # (positions, vocabulary)
    norm_input: Any
    norm_output: Any
    origin: str = REFERENCE_ORIGIN

    def problems(self, facts: SequenceFacts, num_layers: int) -> list[str]:
        """Why this is not the complete reference of ``facts``; an incomplete one supports no coverage at all."""
        out, n = [], len(facts.logical_ids)
        if self.sequence_id != facts.sequence_id:
            out.append(f"reference of {self.sequence_id}, not of {facts.sequence_id}")
        if self.ids != facts.logical_ids:
            out.append(f"{len(self.ids)} input ids are not the {n} processed ids")
        if sorted(self.blocks) != list(range(num_layers)):
            out.append(f"blocks {sorted(self.blocks)} of {num_layers}")
        parts = {**{f"block {L}": t for L, t in self.blocks.items()}, "logits": self.logits,
                 "final norm input": self.norm_input, "final norm output": self.norm_output}
        out += [f"{k}: {0 if t is None else t.shape[0]} of {n} positions" for k, t in parts.items()
                if t is None or t.shape[0] != n]
        last = self.blocks.get(num_layers - 1)
        if not out and not same_bits(last, self.norm_input):
            out.append("the final norm input is not the raw last block")
        return out

    def state(self, position: int) -> CacheFreeState:
        """The reference at one LOGICAL position (prompt positions included)."""
        if not 0 <= position < len(self.ids):
            raise SchemaError(f"{self.sequence_id}: position {position} is outside the processed sequence")
        return CacheFreeState({L: t[position] for L, t in self.blocks.items()}, self.logits[position],
                              method="complete_causal", norm_input=self.norm_input[position],
                              norm_output=self.norm_output[position])


def complete_causal_reference(model, facts: SequenceFacts) -> CompleteCausalReference:
    """One unbatched, unpadded, cache-free forward over the original prompt ids and the generated ids that were really
    processed; the token emitted last is not among them. Offline fixtures only: it keeps every position in memory,
    which a real run must not do (compare layer by layer and release instead)."""
    import torch

    from ...generation.models import authorize_offline_model

    authorize_offline_model(model)
    ids = facts.logical_ids
    with ForwardRecorder(model) as rec, torch.inference_mode():
        model(input_ids=torch.tensor([list(ids)], dtype=torch.long), use_cache=False)
    o = rec.forwards[0]
    return CompleteCausalReference(facts.sequence_id, ids, {L: t[0] for L, t in o.blocks.items()}, o.logits[0],
                                   o.norm_input[0], o.norm_output[0])


def hidden_state_problems(model, ids: Sequence[int]) -> list[str]:
    """Built-in ``hidden_states`` against the validator's hooks in one forward. Entry ``L + 1`` is raw block ``L`` for
    every block except the last, whose entry is the NORMALIZED state and never stands in for the raw one."""
    import torch

    from ...generation.models import authorize_offline_model

    authorize_offline_model(model)
    with ForwardRecorder(model) as rec, torch.inference_mode():
        hs = model(input_ids=torch.tensor([list(ids)], dtype=torch.long), use_cache=False,
                   output_hidden_states=True).hidden_states
    o, last = rec.forwards[0], len(rec.forwards[0].blocks) - 1
    if len(hs) != last + 2:
        return [f"{len(hs)} built-in hidden states for {last + 1} blocks"]
    out = [f"hidden_states[{L + 1}] is not block {L}" for L in range(last) if not same_bits(hs[L + 1], o.blocks[L])]
    if not same_bits(hs[-1], o.norm_output):
        out.append("hidden_states[-1] is not the final RMSNorm output")
    if same_bits(hs[-1], o.blocks[last]):
        out.append(f"hidden_states[-1] equals raw block {last}: the final norm had no effect")
    return out


# -- independent sampler ----------------------------------------------------------------------------------------------------------


def nucleus_scores(logits, *, temperature: float, top_p: float):
    """Temperature, then the smallest set of most likely tokens whose probability reaches ``top_p``; others -inf.
    Written from the definition; the production path uses the installed Transformers warpers."""
    import torch

    if not (0 < temperature < float("inf") and 0 < top_p <= 1):
        raise SchemaError("the temperature is positive and finite, and top_p lies in (0, 1]")
    s = logits.reshape(-1).to(torch.float32) / temperature
    order = torch.sort(s, descending=True, stable=True).indices
    p = torch.softmax(s.to(torch.float64), dim=0)[order]
    before = torch.cumsum(p, dim=0) - p                # probability of all strictly more likely tokens
    out = torch.full_like(s, float("-inf"))
    keep = order[before < top_p]
    out[keep] = s[keep]
    return out


class SamplerReplay(NamedTuple):
    problems: list[str]
    draws: int
    rng_before: dict[str, list[str]]                   # generator state before each draw


def replay_sampler(seen: Sequence[ObservedForward], facts: Sequence[SequenceFacts], seeds: Mapping[str, int], *,
                   temperature: float, top_p: float) -> SamplerReplay:
    """Draw every token again from the OBSERVED raw logits with one fresh generator per sequence. The emitted ids must
    follow exactly: this ties logits, transformation, generator state and trajectory together, each inspectable."""
    import torch

    problems, draws, rng = [], 0, {}
    forwards = expected_forwards(facts)
    for s in facts:
        gen = torch.Generator().manual_seed(seeds[s.sequence_id])
        states = rng.setdefault(s.sequence_id, [])
        for k, token in enumerate(s.emitted_ids):      # token k is drawn from forward k
            row = next(r.row for r in forwards[k].rows if r.sequence_id == s.sequence_id)
            states.append(hashlib.sha256(gen.get_state().numpy().tobytes()).hexdigest())
            scores = nucleus_scores(seen[k].logits[row, -1], temperature=temperature, top_p=top_p)
            got = int(torch.multinomial(torch.softmax(scores, dim=0), 1, generator=gen))
            draws += 1
            if got != token:
                problems.append(f"{s.sequence_id}: draw {k} gives token {got}, {token} was emitted")
                break
    return SamplerReplay(problems, draws, rng)
