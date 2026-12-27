"""Cross-record invariant checks that a single record cannot enforce on its own."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Iterable, Mapping

from ..errors import SchemaError
from .annotation import AnnotationRecord
from .problem import DISCOVERY_SPLITS, ProblemRecord
from .probe import ProbeRecord
from .trace import GenerationTrace

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry


def check_group_disjoint_splits(problems: Iterable[ProblemRecord]) -> None:
    """Every duplicate group and template group must sit in exactly one discovery split."""
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for p in problems:
        if p.split not in DISCOVERY_SPLITS:
            continue
        groups[("duplicate_group", p.duplicate_group_id or "")].add(p.split)
        if p.template_group_id:
            groups[("template_group", p.template_group_id)].add(p.split)
    leaks = sorted(f"{kind} {gid!r} spans {sorted(splits)}" for (kind, gid), splits in groups.items() if len(splits) > 1)
    if leaks:
        raise SchemaError("split leakage: " + "; ".join(leaks))


def check_traces_follow_problem_splits(problems: Mapping[str, ProblemRecord], traces: Iterable[GenerationTrace],
                                       trace_splits: Mapping[str, str]) -> None:
    """All generations of a problem must be assigned to that problem's split."""
    problems_bad = []
    for trace in traces:
        problem = problems.get(trace.problem_id)
        if problem is None:
            problems_bad.append(f"trace {trace.trace_id} references unknown problem {trace.problem_id}")
            continue
        assigned = trace_splits.get(trace.trace_id)
        if assigned is not None and assigned != problem.split:
            problems_bad.append(f"trace {trace.trace_id} in split {assigned!r} but its problem is in {problem.split!r}")
    if problems_bad:
        raise SchemaError("; ".join(problems_bad))


def check_annotation_against_trace(annotation: AnnotationRecord, trace: GenerationTrace) -> None:
    """Evidence offsets must lie inside the trace, and quoted span text must match the generated text."""
    if annotation.trace_id != trace.trace_id:
        raise SchemaError(f"annotation {annotation.annotation_id} is for {annotation.trace_id}, not {trace.trace_id}")
    if annotation.trace_truncated != trace.truncated:
        raise SchemaError("annotation.trace_truncated disagrees with the trace's truncation status")
    text, n_tokens = trace.generated_text, trace.generation_length
    for event in annotation.events:
        for span in event.spans():
            if span.char_end > len(text):
                raise SchemaError(f"event {event.event_id}: span [{span.char_start}, {span.char_end}) exceeds text length {len(text)}")
            if span.token_end is not None and span.token_end > n_tokens:
                raise SchemaError(f"event {event.event_id}: token span ends at {span.token_end} > {n_tokens} tokens")
            if span.text is not None and text[span.char_start:span.char_end] != span.text:
                raise SchemaError(f"event {event.event_id}: span text does not match the generated text at its offsets")


def check_problem_against_registry(problem: ProblemRecord, registry: "Registry") -> None:
    """A problem's protection status and source revision are derived from the registry, never trusted; since M2 no
    record may claim an owning experiment (exclusive dataset ownership, D-001, was superseded by D-133).

    Without this check a record from a protected dataset could declare ``protected_evaluation: false`` and enter a
    training split: record-level validation only sees the self-declared flag. Every stage that ingests or splits
    problems must call this (later-stage enforcement point).
    """
    ds = registry.datasets.get(problem.source_dataset)
    if ds is None:
        raise SchemaError(f"problem {problem.problem_id}: unknown source dataset {problem.source_dataset!r}")
    if problem.protected_evaluation != ds.protected:
        raise SchemaError(
            f"problem {problem.problem_id}: protected_evaluation={problem.protected_evaluation} contradicts the "
            f"registry ({ds.id!r} protected={ds.protected})"
        )
    if problem.owner_experiment is not None:
        raise SchemaError(f"problem {problem.problem_id}: owner_experiment {problem.owner_experiment!r} claims exclusive "
                          "dataset ownership, which no longer exists (D-001 superseded by the shared master pool, "
                          "D-133); the field is kept only for reading historical records")
    if not problem.provenance.synthetic:
        pinned = getattr(ds.source, "revision", None)
        if pinned is not None and problem.source_revision != pinned:
            raise SchemaError(f"problem {problem.problem_id}: source_revision {problem.source_revision} is not the "
                              f"pinned revision {pinned} of {ds.id!r}")


def check_probe_training_data(probe: ProbeRecord, registry: "Registry") -> None:
    """Protected datasets (e.g. Omni-MATH) may never be classifier training data."""
    for dataset_id in probe.training_datasets:
        ds = registry.datasets.get(dataset_id)
        if ds is None:
            raise SchemaError(f"probe {probe.probe_id}: unknown training dataset {dataset_id!r}")
        if not ds.allow_classifier_training:
            raise SchemaError(f"probe {probe.probe_id}: dataset {dataset_id!r} is protected and cannot be training data")
    for dataset_id in probe.external_eval_datasets:
        ds = registry.datasets.get(dataset_id)
        if ds is None or ds.role != "classifier_eval":
            raise SchemaError(f"probe {probe.probe_id}: {dataset_id!r} is not a registered classifier evaluation dataset")
