"""Deterministic segmentation of generated text into numbered annotation segments.

Segments are an *annotation view*: they tile ``generated_text`` exactly (``"".join(segments) == text``), carry
character offsets into it, and never change the stored text or token ids. Trailing whitespace belongs to the
preceding segment.

Method ``paragraph-sentence-v1``:

1. boundaries after blank-line runs (paragraphs; ProcessBench-style paragraph steps);
2. boundaries around configured thinking tags (``<think>``, ``</think>``) so they never share a segment with
   reasoning text;
3. optional sentence boundaries after ``.``, ``!`` or ``?`` + whitespace when the next character starts a sentence
   (upper-case letter, digit, ``\\``, ``(`` or ``$``);
4. optional single-newline boundaries;
5. no boundary inside a LaTeX math region (``$...$``, ``$$...$$``, ``\\(...\\)``, ``\\[...\\]``,
   ``\\begin{env}...\\end{env}``). An unclosed region (e.g. a truncated trace) extends to the end of the text.

Design references (no code copied): ProcessBench paragraph steps and ``<paragraph_i>`` tags; ReasoningFlow
sentence-level "reasoning units" (its LLM segmentation + DP alignment is not used, licence unclear, see
docs/ANNOTATION_UPSTREAM_AUDIT.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from pydantic import Field

from ..contracts.base import ContractModel
from ..errors import ConfigError
from ..storage.ids import content_digest

SEGMENTATION_METHOD = "paragraph-sentence-v1"
SEGMENT_OPEN, SEGMENT_CLOSE = '<segment id="{i}">', "</segment>"


class SegmentationConfig(ContractModel):
    method_id: str = SEGMENTATION_METHOD
    split_paragraphs: bool = True
    split_sentences: bool = True
    split_lines: bool = False
    think_tags: tuple[str, ...] = ("<think>", "</think>")
    min_segment_chars: int = Field(default=1, ge=1)

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


@dataclass(frozen=True)
class TextSegment:
    segment_id: int
    char_start: int
    char_end: int
    text: str


_MATH_OPENERS = [
    (re.compile(r"(?<!\\)\$\$"), re.compile(r"(?<!\\)\$\$")),
    (re.compile(r"\\\["), re.compile(r"\\\]")),
    (re.compile(r"\\\("), re.compile(r"\\\)")),
    (re.compile(r"\\begin\{([^}]*)\}"), None),  # closer depends on the environment name
    (re.compile(r"(?<![\\$])\$(?!\$)"), re.compile(r"(?<![\\$])\$(?!\$)")),
]


def math_regions(text: str) -> list[tuple[int, int]]:
    """Half-open protected LaTeX regions, scanned left to right (earliest opener wins)."""
    regions, pos = [], 0
    while pos < len(text):
        best: Optional[tuple[int, re.Match, Optional[re.Pattern]]] = None
        for opener, closer in _MATH_OPENERS:
            m = opener.search(text, pos)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), m, closer)
        if best is None:
            break
        start, m, closer = best
        if closer is None:  # \begin{env}
            closer = re.compile(r"\\end\{" + re.escape(m.group(1)) + r"\}")
        c = closer.search(text, m.end())
        end = c.end() if c else len(text)
        regions.append((start, end))
        pos = end
    return regions


_PARA = re.compile(r"\n[ \t]*\n\s*")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\\($])")
_LINE = re.compile(r"\n\s*")


def segment_text(text: str, config: SegmentationConfig = SegmentationConfig()) -> list[TextSegment]:
    if config.method_id != SEGMENTATION_METHOD:
        raise ConfigError(f"unknown segmentation method {config.method_id!r}")
    if not text:
        raise ConfigError("cannot segment an empty generation (no annotation segments)")
    protected = math_regions(text)

    def inside(pos: int) -> bool:
        return any(s < pos < e for s, e in protected)

    cuts: set[int] = set()
    if config.split_paragraphs:
        cuts.update(m.end() for m in _PARA.finditer(text))
    if config.split_sentences:
        cuts.update(m.end() for m in _SENT.finditer(text))
    if config.split_lines:
        cuts.update(m.end() for m in _LINE.finditer(text))
    for tag in config.think_tags:
        for m in re.finditer(re.escape(tag) + r"\s*", text):
            cuts.update((m.start(), m.end()))
    bounds = sorted({c for c in cuts if 0 < c < len(text) and not inside(c)})
    edges = [0, *bounds, len(text)]
    # Merge segments shorter than min_segment_chars into their predecessor (deterministic).
    merged = [edges[0]]
    for b in edges[1:-1]:
        if b - merged[-1] >= config.min_segment_chars:
            merged.append(b)
    merged.append(len(text))
    if len(merged) > 2 and merged[-1] - merged[-2] < config.min_segment_chars:
        merged.pop(-2)
    return [TextSegment(i, s, e, text[s:e]) for i, (s, e) in enumerate(zip(merged, merged[1:]))]


def render_numbered(segments: list[TextSegment]) -> str:
    """Numbered annotation view. Fails (rather than escaping silently) if the text contains the delimiters."""
    out = []
    for seg in segments:
        if SEGMENT_CLOSE in seg.text or '<segment id="' in seg.text:
            raise ConfigError("generated text contains the segment delimiter; choose another rendering")
        out.append(SEGMENT_OPEN.format(i=seg.segment_id) + seg.text + SEGMENT_CLOSE)
    return "\n".join(out)
