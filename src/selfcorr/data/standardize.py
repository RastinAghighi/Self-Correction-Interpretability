"""Draft -> versioned ``ProblemRecord``. The only place in the data layer that constructs problem records.

Protection, role and generation clearance are derived from the registry, never from row content or adapter
output; every record is then re-checked with ``check_problem_against_registry`` before it can be written.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ..contracts.checks import check_problem_against_registry
from ..contracts.problem import AnswerCheck, Eligibility, ProblemRecord, question_digest
from ..storage.ids import problem_id
from .adapters import Draft

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry
    from ..config.schema import DatasetConfig


def source_revision_of(ds: "DatasetConfig") -> str:
    src = ds.source
    return src.revision if src.kind == "huggingface" else src.code_revision


def to_problem_record(draft: Draft, ds: "DatasetConfig", registry: "Registry", *, check: AnswerCheck,
                      eligibility: Eligibility, provenance: dict, origin: str,
                      repo_id: Optional[str]) -> ProblemRecord:
    revision = source_revision_of(ds)
    question = draft.question or "<missing question>"  # rejected records keep a placeholder; never generated
    metadata = dict(draft.metadata)
    if ds.source.kind == "procedural":
        metadata["package"] = f"{ds.source.package}=={ds.source.package_version}"
    record = ProblemRecord.model_validate({
        "problem_id": problem_id(ds.id, revision, draft.source_config, draft.source_split, draft.original_row_id),
        "source_dataset": ds.id,
        "source_revision": revision,
        "source_config": draft.source_config,
        "source_split": draft.source_split,
        "original_row_id": draft.original_row_id,
        "question": question,
        "reference_answer": draft.answer,
        "reference_solution": draft.solution,
        "topic": draft.topic,
        "difficulty": draft.difficulty,
        "difficulty_scale": ds.field_map.difficulty_scale if draft.difficulty is not None else None,
        "template_group_id": draft.template_group,
        "protected_evaluation": ds.protected,           # registry-derived, never from the row
        "dataset_role": ds.role,
        "generation_clearance": "protected_eval" if ds.protected else "not_cleared",
        "question_sha256": question_digest(question) if draft.question else None,
        "answer_check": check.model_dump(mode="json"),
        "eligibility": eligibility.model_dump(mode="json"),
        "source_metadata": metadata,
        "source_reference": {
            "kind": "fixture" if origin == "fixture" else ("procedural" if ds.source.kind == "procedural" else "huggingface"),
            "repo_id": repo_id, "revision": revision, "path": draft.source_path, "locator": draft.locator,
        },
        "provenance": provenance,
    })
    check_problem_against_registry(record, registry)
    return record
