"""Reasoning sources for annotation and the natural-quota guard (D-106, D-116).

Natural discovery traces, intervention-generated traces and external records share the annotation contracts but
never share the D-005 collection quotas: :func:`count_natural_quota` refuses anything that is not a natural
discovery trace instead of silently dropping it.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Optional, Union

from ..contracts.external_annotation import ExternalAnnotationRecord
from ..contracts.probe_labels import TracePopulation
from ..contracts.reasoning_source import InterventionProvenance, ReasoningSource
from ..contracts.trace import GenerationTrace
from ..errors import LeakageError

QUOTA_CLASSES = ("successful_correction", "error_without_correction", "directly_correct", "unsuccessful_correction")


def natural_source(trace: GenerationTrace) -> ReasoningSource:
    return ReasoningSource(source_kind="natural_discovery", trace_id=trace.trace_id, experiment_id=trace.experiment_id)


def intervention_source(trace: GenerationTrace, intervention: InterventionProvenance) -> ReasoningSource:
    for span in intervention.inserted_spans:
        if span.char_end > len(trace.generated_text):
            raise ValueError("an inserted span lies outside the generated text")
    return ReasoningSource(source_kind="intervention", trace_id=trace.trace_id, experiment_id=trace.experiment_id,
                           intervention=intervention)


def external_source(record: ExternalAnnotationRecord) -> ReasoningSource:
    return ReasoningSource(source_kind="external", external_record_id=record.external_record_id)


def source_for(trace: GenerationTrace, intervention: Optional[InterventionProvenance] = None) -> ReasoningSource:
    return natural_source(trace) if intervention is None else intervention_source(trace, intervention)


def count_natural_quota(items: Iterable[tuple[Union[ReasoningSource, ExternalAnnotationRecord], TracePopulation]]
                        ) -> dict[str, int]:
    """Counts toward the four D-005 quota classes. Any external record or intervention trace is refused
    (:class:`LeakageError`): mixing them in is a pipeline error, not something to filter quietly."""
    counts: Counter = Counter()
    for source, population in items:
        if isinstance(source, ExternalAnnotationRecord):
            raise LeakageError(f"external record {source.external_record_id} cannot count toward natural quotas")
        if not source.counts_toward_natural_quotas:
            raise LeakageError(f"{source.source_kind} trace {source.trace_id} cannot count toward natural quotas")
        if population.quota_class in QUOTA_CLASSES:
            counts[population.quota_class] += 1
    return {k: counts.get(k, 0) for k in QUOTA_CLASSES}
