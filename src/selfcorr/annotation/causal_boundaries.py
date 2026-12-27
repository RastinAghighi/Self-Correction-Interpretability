"""Deterministic, versioned, prefix-only causal reasoning-step boundary detection (M6-D3; D-147, D-248, D-260).

The retrospective ``segment_end`` anchors of :mod:`selfcorr.annotation.labels` are chosen with knowledge of where a
segment ENDS, which may depend on later text; they are kept for annotation and description only. This module is the
Version 0 *prospective* training-position selector (owner-approved M6-D3):

* the detector reads the ORIGINAL generated token ids one token at a time (bytes from the tokenizer's byte-level
  table; never re-tokenized text), decodes them incrementally and runs a constant-state machine over the characters;
* a boundary is **established** at the earliest processed token whose characters confirm it; the **causal anchor**
  is that token's generated position ``p``. The activation at ``p`` has processed tokens ``0..p`` (D-099) and nothing
  later: no boundary is ever backdated, and no end-of-stream flush creates anchors;
* only generated positions with an original activation are anchors: ``p < processed_generated_tokens``. The
  emitted-but-unprocessed terminal token (EOS emitted, never fed back) and the prompt are excluded (D-146);
* the decoded text of all stored ids must equal the authoritative ``generated_text`` (verified alignment);
  otherwise the anchor set is ``alignment_unverified`` and empty (abstain, never guess).

Rules of ``prefix-step-boundary-v1`` (provisional, D-160; outside ``$..$``, ``$$..$$``, ``\\(..\\)``, ``\\[..\\]``):

* ``paragraph``: a second line break with only spaces/tabs since the previous one;
* ``sentence``: whitespace following ``.``, ``!``, ``?`` - except a line-initial enumeration marker (``12.``) and a
  dotted abbreviation (``e.g.``), which are recorded as suppressed-ambiguous candidates instead;
* ``think_close``: the last character of ``</think>``.

Work is linear in the number of processed tokens (constant state, bounded look-behind); instrumentation records the
tokens and characters processed and the measured time.
"""

from __future__ import annotations

import codecs
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..contracts.causal_positions import AnchorSetRecord, SelectorRef, anchor_set_id
from ..contracts.positions import PositionSet
from .alignment import ByteLevelAdapter, UnsupportedTokenizer

DETECTOR_ID = "prefix-step-boundary"
DETECTOR_VERSION = "v1-provisional"
_TERMINAL = ".!?"
_THINK_CLOSE = "</think>"


@dataclass
class BoundaryEvent:
    token: int               # generated position of the token whose processing established the boundary
    char: int                # index (in the decoded text) of the confirming character
    rule: str


@dataclass
class DetectorState:
    """Constant-size state; everything a decision needs from the past."""

    math: Optional[str] = None             # None | "$" | "$$" | "\\(" | "\\["
    pending_dollar: bool = False           # a "$" whose meaning ("$" vs "$$") is not known yet
    prev: str = ""                         # previous character
    prev2: str = ""                        # the one before
    newline_run: bool = False              # inside a run of a line break followed only by spaces/tabs
    after_terminal: Optional[str] = None   # "boundary" | "enumeration" | "abbreviation" when the last char was ./!/?
    line_digits_only: bool = True          # the current line so far is only digits (enumeration detection)
    tail: str = ""                         # last len("</think>") - 1 characters


class PrefixBoundaryDetector:
    """Feed tokens in order with :meth:`feed`; boundaries are reported as soon as they are established."""

    def __init__(self, adapter: ByteLevelAdapter):
        self.adapter = adapter
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.state = DetectorState()
        self.text_parts: list[str] = []
        self.chars = 0
        self.tokens = 0
        self.events: list[BoundaryEvent] = []
        self.suppressed: list[BoundaryEvent] = []

    def feed(self, token_id: int) -> list[BoundaryEvent]:
        piece, _ = self.adapter.piece(int(token_id))
        out = self.decoder.decode(piece, final=False)
        pos = self.tokens
        self.tokens += 1
        new = []
        for ch in out:
            ev = self._char(ch, pos)
            if ev is not None:
                new.append(ev)
            self.chars += 1
        self.text_parts.append(out)
        self.events += new
        return new

    def finish_text(self) -> str:
        """Flush the decoder for ALIGNMENT VERIFICATION only (never creates boundaries)."""
        tail = self.decoder.decode(b"", final=True)
        return "".join(self.text_parts) + tail

    # -- the character state machine -------------------------------------------------------------------------------
    def _char(self, ch: str, pos: int) -> Optional[BoundaryEvent]:
        s = self.state
        ev: Optional[BoundaryEvent] = None
        # resolve a pending "$"
        if s.pending_dollar:
            s.pending_dollar = False
            if ch == "$":
                s.math = None if s.math == "$$" else ("$$" if s.math is None else s.math)
                self._advance(ch)
                return None
            s.math = None if s.math == "$" else ("$" if s.math is None else s.math)
        if ch == "$" and s.prev != "\\":
            s.pending_dollar = True
            self._advance(ch)
            return None
        if s.prev == "\\" and s.prev2 != "\\":
            if ch in "([" and s.math is None:
                s.math = "\\" + ch
            elif (ch == ")" and s.math == "\\(") or (ch == "]" and s.math == "\\["):
                s.math = None
        in_math = s.math is not None
        if not in_math:
            if s.after_terminal is not None and ch in " \t\n":
                kind = s.after_terminal
                if kind == "boundary":
                    ev = BoundaryEvent(pos, self.chars, "sentence")
                else:
                    self.suppressed.append(BoundaryEvent(pos, self.chars, f"sentence_suppressed_{kind}"))
            if ch == "\n":
                if s.newline_run and ev is None:
                    ev = BoundaryEvent(pos, self.chars, "paragraph")
                s.newline_run = True
            elif ch not in " \t\r":
                s.newline_run = False
            tail = (s.tail + ch)[-len(_THINK_CLOSE):]
            if tail == _THINK_CLOSE and ev is None:
                ev = BoundaryEvent(pos, self.chars, "think_close")
        s.after_terminal = None
        if not in_math and ch in _TERMINAL:
            if ch == "." and s.line_digits_only and s.prev.isdigit():
                s.after_terminal = "enumeration"
            elif ch == "." and s.prev.isalpha() and s.prev2 == ".":
                s.after_terminal = "abbreviation"
            else:
                s.after_terminal = "boundary"
        self._advance(ch)
        return ev

    def _advance(self, ch: str) -> None:
        s = self.state
        if ch == "\n":
            s.line_digits_only = True
        elif not ch.isdigit() and ch not in " \t":
            s.line_digits_only = False
        s.prev2, s.prev = s.prev, ch
        s.tail = (s.tail + ch)[-(len(_THINK_CLOSE) - 1):]


@dataclass
class DetectionResult:
    anchors: list[int]
    events: list[BoundaryEvent]
    suppressed: list[BoundaryEvent]
    excluded_unprocessed: list[int]
    status: str
    detail: str = ""
    workload: dict = field(default_factory=dict)


def detect_boundaries(generated_ids: Sequence[int], generated_text: str, adapter: Optional[ByteLevelAdapter], *,
                      processed_generated_tokens: Optional[int]) -> DetectionResult:
    """Run the detector over the original generated ids (prefix-only, linear time)."""
    if adapter is None:
        return DetectionResult([], [], [], [], "alignment_unverified", "no tokenizer adapter")
    if processed_generated_tokens is None:
        return DetectionResult([], [], [], [], "processed_tokens_unknown",
                               "processed-token accounting unknown: no activation position can be established")
    t0 = time.perf_counter()
    det = PrefixBoundaryDetector(adapter)
    try:
        for t in generated_ids:
            det.feed(t)
    except UnsupportedTokenizer as exc:
        return DetectionResult([], [], [], [], "alignment_unverified", str(exc))
    seconds = time.perf_counter() - t0
    text = det.finish_text()
    work = {"tokens_processed": det.tokens, "chars_processed": det.chars, "boundary_events": len(det.events),
            "suppressed_candidates": len(det.suppressed), "measured_seconds": seconds,
            "complexity": "O(tokens + chars), constant detector state"}
    if text != generated_text:
        return DetectionResult([], [], [], [], "alignment_unverified",
                               "decoded original ids differ from the authoritative generated_text", work)
    anchors = sorted({e.token for e in det.events if e.token < processed_generated_tokens})
    excluded = sorted({e.token for e in det.events if e.token >= processed_generated_tokens})
    return DetectionResult(anchors, det.events, det.suppressed, excluded, "verified", "", work)


# ------------------------------------------------------------------------------------------------ selectors


def causal_boundary_anchor_set(trace, *, trace_sha256: str, adapter: Optional[ByteLevelAdapter]) -> AnchorSetRecord:
    """Anchor set of one accepted trace (``ReasoningTrace`` or its annotation subject view)."""
    res = detect_boundaries(trace.generated_token_ids, trace.generated_text, adapter,
                            processed_generated_tokens=trace.processed_generated_tokens)
    sel = SelectorRef(kind="causal_boundary", selector_id=DETECTOR_ID, selector_version=DETECTOR_VERSION,
                      params={"tokenizer_id": getattr(adapter, "tokenizer_id", None)})
    return _record(trace, trace_sha256, sel, res.anchors, res.status, res.detail, _unprocessed(trace),
                   {"events": [e.__dict__ for e in res.events], "suppressed": [e.__dict__ for e in res.suppressed],
                    "boundaries_on_unprocessed_tokens": res.excluded_unprocessed}, res.workload)


def fixed_interval_anchor_set(trace, *, trace_sha256: str, interval: int) -> AnchorSetRecord:
    """``interval-1, 2*interval-1, ...`` among processed generated positions (kept available; not compared, D-159)."""
    n = trace.processed_generated_tokens
    sel = SelectorRef(kind="fixed_interval", selector_id="fixed-interval", selector_version="v1",
                      params={"interval": int(interval)})
    if n is None:
        return _record(trace, trace_sha256, sel, [], "processed_tokens_unknown", "", [], {}, {})
    return _record(trace, trace_sha256, sel, list(range(interval - 1, n, interval)), "verified", "",
                   _unprocessed(trace), {}, {"tokens_processed": n})


def every_token_anchor_set(trace, *, trace_sha256: str) -> AnchorSetRecord:
    n = trace.processed_generated_tokens
    sel = SelectorRef(kind="every_token", selector_id="every-processed-token", selector_version="v1", params={})
    if n is None:
        return _record(trace, trace_sha256, sel, [], "processed_tokens_unknown", "", [], {}, {})
    return _record(trace, trace_sha256, sel, list(range(n)), "verified", "", _unprocessed(trace), {},
                   {"tokens_processed": n})


def _unprocessed(trace) -> list[int]:
    n, e = trace.processed_generated_tokens, trace.generation_length
    return list(range(n, e)) if n is not None else []


def _record(trace, trace_sha256, sel, anchors, status, detail, excluded, details, workload) -> AnchorSetRecord:
    ps = PositionSet.of(anchors)
    prompt = len(trace.prompt_token_ids)
    return AnchorSetRecord(
        anchor_set_id=anchor_set_id(trace.trace_id, trace_sha256, sel), trace_id=trace.trace_id,
        trace_sha256=trace_sha256, selector=sel, status=status, detail=detail, anchors=ps,
        prompt_token_count=prompt, generated_token_count=trace.generation_length,
        processed_generated_tokens=trace.processed_generated_tokens,
        excluded_emitted_unprocessed=PositionSet.of(excluded) if excluded else PositionSet.empty(),
        details=details, workload={k: v for k, v in workload.items() if k != "measured_seconds"},
        measured_seconds=workload.get("measured_seconds"))


def full_sequence_positions(anchor_set: AnchorSetRecord) -> PositionSet:
    """Generated-only coordinates -> full-sequence (prompt + generated) coordinates of the same activations."""
    return PositionSet.from_ranges((a + anchor_set.prompt_token_count, b + anchor_set.prompt_token_count)
                                   for a, b in anchor_set.anchors.ranges)


def iter_anchor_positions(anchor_set: AnchorSetRecord) -> Iterable[int]:
    return anchor_set.anchors.iter_positions()
