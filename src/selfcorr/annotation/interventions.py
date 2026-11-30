"""Shared evaluation with the token-level intervention experiment (Stage 5C, D-126). Nothing here intervenes.

Inserted self-correction tokens ("Wait", ...) are *cues*, not evidence of spontaneous recognition. For an
intervention trace:

* :func:`check_inserted_tokens` verifies the declared inserted token positions and ids against the stored
  generated ids (the natural/inserted distinction must hold on the original ids).
* :func:`attribute_evidence` classifies each event's evidence as ``inserted_only`` (every quote lies inside
  inserted text), ``mixed`` or ``model_generated``.
* :func:`spontaneous_behavior_events` returns the behaviour events that count as model-generated evidence of
  recognition, reconsideration or correction. Events supported only by inserted text are excluded, and mixed
  events are listed separately for review.
* :func:`split_by_condition` keeps natural and intervention evaluation items apart (separate reports per
  condition).

Blinding hides condition metadata from annotators. The inserted text itself stays visible, so complete blinding is
not claimed whenever the intervention can be inferred from the reasoning.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Literal, Sequence

from ..contracts.reasoning_source import InterventionProvenance, ReasoningSource
from ..contracts.trace import GenerationTrace
from ..contracts.trace_annotation import BEHAVIOR_KINDS
from ..errors import SchemaError

Attribution = Literal["inserted_only", "mixed", "model_generated", "no_evidence"]
SPONTANEOUS_KINDS = frozenset({"explicit_recognition", "implicit_recognition", "error_suspicion", "reconsideration",
                               "correction_attempt", "verification", "false_recognition", "exploration"})


def check_inserted_tokens(trace: GenerationTrace, prov: InterventionProvenance) -> None:
    n = trace.generation_length
    for sp in prov.inserted_token_spans:
        if sp.token_end > n:
            raise SchemaError(f"inserted token span [{sp.token_start}, {sp.token_end}) exceeds the generation ({n})")
        if sp.token_ids is not None and trace.generated_token_ids[sp.token_start:sp.token_end] != sp.token_ids:
            raise SchemaError(f"declared inserted ids differ from the stored ids at [{sp.token_start}, {sp.token_end})")
    for sp in prov.inserted_spans:
        if sp.char_end > len(trace.generated_text):
            raise SchemaError("an inserted character span exceeds the generated text")
    if prov.generation_budget_tokens is not None and n > prov.generation_budget_tokens:
        raise SchemaError("the generation exceeds the recorded generation budget")


def _inside(span: tuple[int, int], inserted: Sequence[tuple[int, int]]) -> bool:
    return any(a <= span[0] and span[1] <= b for a, b in inserted)


def _touches(span: tuple[int, int], inserted: Sequence[tuple[int, int]]) -> bool:
    return any(min(span[1], b) > max(span[0], a) for a, b in inserted)


def attribute_evidence(annotation, prov: InterventionProvenance) -> dict[str, Attribution]:
    inserted = [(s.char_start, s.char_end) for s in prov.inserted_spans]
    out: dict[str, Attribution] = {}
    for e in annotation.events:
        spans = [(s.char_start, s.char_end) for s in e.evidence if s.char_start is not None]
        if not spans:
            out[e.event_id] = "no_evidence"
        elif all(_inside(sp, inserted) for sp in spans):
            out[e.event_id] = "inserted_only"
        elif any(_touches(sp, inserted) for sp in spans):
            out[e.event_id] = "mixed"
        else:
            out[e.event_id] = "model_generated"
    return out


def spontaneous_behavior_events(annotation, source: ReasoningSource) -> dict[str, list[str]]:
    """Behaviour events usable as evidence of the model's own recognition/reconsideration/recovery."""
    events = [e for e in annotation.events if e.kind in BEHAVIOR_KINDS]
    if source.source_kind != "intervention":
        return {"model_generated": [e.event_id for e in events], "mixed_review": [], "inserted_cue_only": []}
    attr = attribute_evidence(annotation, source.intervention)  # type: ignore[arg-type]
    out = {"model_generated": [], "mixed_review": [], "inserted_cue_only": []}
    for e in events:
        a = attr[e.event_id]
        key = {"inserted_only": "inserted_cue_only", "mixed": "mixed_review"}.get(a, "model_generated")
        out[key].append(e.event_id)
    return out


def split_by_condition(items: Iterable, source_of) -> dict[str, list]:
    """Group evaluation items by ``natural`` or intervention condition; never pooled into one report."""
    groups: dict[str, list] = defaultdict(list)
    for it in items:
        src: ReasoningSource = source_of(it)
        key = "natural" if src.source_kind == "natural_discovery" else (
            f"intervention:{src.intervention.condition}" if src.source_kind == "intervention" else "external")  # type: ignore[union-attr]
        groups[key].append(it)
    return dict(groups)
