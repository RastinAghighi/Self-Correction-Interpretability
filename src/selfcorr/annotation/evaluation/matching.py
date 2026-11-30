"""Deterministic one-to-one event matching between a reference and a predicted annotation (D-127).

Works on :class:`TraceAnnotation` and :class:`SemanticAnnotation` alike (events, relations, character evidence).

Algorithm (``event-matching-v1``):

1. *Evidenced events.* Candidate pairs are events of the same kind (``criterion="same_kind"``) or the same dimension
   (``"same_dimension"``, for confusion matrices) whose character evidence overlaps by at least
   ``min_overlap_chars`` and whose span-set IoU is at least ``min_char_iou``; optionally the onsets must lie within
   ``onset_tolerance_chars``. Pairs are taken greedily by (highest IoU, same kind first, reference id, predicted id),
   so each reference event receives at most one prediction and vice versa.
2. *Events without evidence* (``unresolved_error``, ``censored``, ``uncertain``, ``not_applicable`` outcomes) are
   matched when their kinds agree under the criterion and the errors they are ``outcome_of`` are matched to each
   other.

Parameters are recorded in every report through :meth:`MatchingConfig.digest`. They are evaluation choices that
must be fixed on development data; nothing here tunes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import Field

from ...contracts.base import ContractModel
from ...contracts.trace_annotation import Event, dimension_of
from ...storage.ids import content_digest

MATCHING_VERSION = "event-matching-v1"


class MatchingConfig(ContractModel):
    version: str = MATCHING_VERSION
    criterion: Literal["same_kind", "same_dimension"] = "same_kind"
    min_overlap_chars: int = Field(default=1, ge=1)
    min_char_iou: float = Field(default=0.0, ge=0, le=1)
    onset_tolerance_chars: Optional[int] = Field(default=None, ge=0)

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def spans(e: Event) -> list[tuple[int, int]]:
    return sorted((s.char_start, s.char_end) for s in e.evidence if s.char_start is not None)  # type: ignore[misc]


def token_spans(e: Event) -> list[tuple[int, int]]:
    return sorted((s.token_start, s.token_end) for s in e.evidence if s.token_start is not None)  # type: ignore[misc]


def _merge(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def overlap_len(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    a, b = _merge(a), _merge(b)
    return sum(max(0, min(x2, y2) - max(x1, y1)) for x1, x2 in a for y1, y2 in b)


def set_iou(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> Optional[float]:
    """IoU of two (possibly noncontiguous) span sets; None when both are empty."""
    inter = overlap_len(a, b)
    union = sum(y - x for x, y in _merge(a)) + sum(y - x for x, y in _merge(b)) - inter
    return None if union == 0 else inter / union


def onset(e: Event) -> Optional[int]:
    return e.timing.onset_char_start if e.timing else (min(s[0] for s in spans(e)) if spans(e) else None)


@dataclass
class MatchResult:
    pairs: list[tuple[str, str, Optional[float]]] = field(default_factory=list)   # (ref id, pred id, iou)
    unmatched_reference: list[str] = field(default_factory=list)
    unmatched_predicted: list[str] = field(default_factory=list)
    config_digest: str = ""

    @property
    def ref_to_pred(self) -> dict[str, str]:
        return {r: p for r, p, _ in self.pairs}


def _compatible(a: Event, b: Event, criterion: str) -> bool:
    return a.kind == b.kind if criterion == "same_kind" else dimension_of(a.kind) == dimension_of(b.kind)


def match_events(reference, predicted, config: MatchingConfig = MatchingConfig()) -> MatchResult:
    ref_ev, pred_ev = list(reference.events), list(predicted.events)
    cands = []
    for r in ref_ev:
        if not r.evidence:
            continue
        for p in pred_ev:
            if not p.evidence or not _compatible(r, p, config.criterion):
                continue
            ov = overlap_len(spans(r), spans(p))
            iou = set_iou(spans(r), spans(p))
            if ov < config.min_overlap_chars or iou is None or iou < config.min_char_iou:
                continue
            if config.onset_tolerance_chars is not None and abs((onset(r) or 0) - (onset(p) or 0)) > config.onset_tolerance_chars:
                continue
            cands.append((-iou, r.kind != p.kind, r.event_id, p.event_id, iou))
    pairs, used_r, used_p = [], set(), set()
    for _, _, rid, pid, iou in sorted(cands):
        if rid not in used_r and pid not in used_p:
            pairs.append((rid, pid, iou))
            used_r.add(rid)
            used_p.add(pid)
    # events without evidence: match through their matched outcome_of targets
    m = {r: p for r, p, _ in pairs}

    def targets(ann, eid):
        return sorted(rel.target for rel in ann.relations if rel.source == eid and rel.kind == "outcome_of")

    for r in ref_ev:
        if r.evidence or r.event_id in used_r:
            continue
        rt = targets(reference, r.event_id)
        for p in pred_ev:
            if p.evidence or p.event_id in used_p or not _compatible(r, p, config.criterion):
                continue
            pt = targets(predicted, p.event_id)
            if rt and [m.get(t) for t in rt] == pt:
                pairs.append((r.event_id, p.event_id, None))
                used_r.add(r.event_id)
                used_p.add(p.event_id)
                break
    return MatchResult(pairs=sorted(pairs, key=lambda x: x[0]),
                       unmatched_reference=sorted(e.event_id for e in ref_ev if e.event_id not in used_r),
                       unmatched_predicted=sorted(e.event_id for e in pred_ev if e.event_id not in used_p),
                       config_digest=config.digest())
