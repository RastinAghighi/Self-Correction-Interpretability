"""Problem records: one normalized question from a registered source.

Schema history
--------------
* v1 (Stage 1): identity, question/answer/solution, topic, difficulty, groups, research split, protection.
* v2 (Stage 2): adds ``dataset_role``, ``question_sha256``, ``answer_check``, ``eligibility``,
  ``generation_clearance`` and ``source_reference``. v1 records are upgraded by the registered migration
  (new fields become "unknown"/empty, clearance is derived from the protection flag).

``source_split`` is the upstream split the row came from; ``split`` is the *research* split, which stays
``unassigned`` until global deduplication (Stage 3) has run.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import problem_id as compute_problem_id
from .base import ContractModel, Record, register_migration, register_record
from .common import DatasetId, ProblemId, RecordProvenance, Sha256Hex, StrictBool

ProblemSplit = Literal["unassigned", "train", "validation", "test", "excluded", "external_eval"]
DISCOVERY_SPLITS = frozenset({"train", "validation", "test"})
DatasetRole = Literal["discovery", "discovery_backup", "classifier_eval", "steering_eval"]
AnswerStatus = Literal[
    "parsed",                # Math-Verify parsed the reference answer (parseable, NOT proven correct)
    "choice",                # multiple-choice letter
    "requires_task_scorer",  # verified by a task-specific scorer (Reasoning Gym)
    "requires_unit_tests",   # verified by unit tests in a sandbox (HumanEval+)
    "proof",                 # proof-only: no final answer to verify
    "missing",               # no reference answer available
    "unparseable",           # present but not parseable by Math-Verify
    "multiple_candidates",   # several candidate answers; needs a policy
    "conflicting",           # different reference answers for the same question
    "timeout",               # verification exceeded its time limit
    "error",                 # verifier raised
]
EligibilityStatus = Literal["accepted", "rejected", "quarantined", "unsupported"]
Clearance = Literal["not_cleared", "cleared", "protected_eval"]


class AnswerCheck(ContractModel):
    status: AnswerStatus
    method: Literal["math_verify", "choice_letter", "task_scorer", "unit_tests", "none"]
    raw: Optional[str] = None
    parsed: Optional[str] = None  # string form of the parsed representation, for auditing only
    detail: str = ""
    verifier: Optional[str] = None  # e.g. "math-verify==0.9.0"


class Eligibility(ContractModel):
    status: EligibilityStatus
    reasons: list[str] = []
    flags: list[str] = []

    @model_validator(mode="after")
    def _reasons(self) -> "Eligibility":
        if self.status != "accepted" and not self.reasons:
            raise ValueError("rejected, quarantined and unsupported records need at least one reason")
        if self.status == "accepted" and self.reasons:
            raise ValueError("accepted records carry flags, not rejection reasons")
        return self


class SourceReference(ContractModel):
    """Where the row lives upstream (no content copied): repo, pinned revision, file and row locator."""

    kind: Literal["huggingface", "procedural", "fixture"]
    repo_id: Optional[str] = None
    revision: Optional[str] = None
    path: Optional[str] = None
    locator: str = Field(min_length=1)


@register_record
class ProblemRecord(Record):
    schema_name: Literal["problem"] = "problem"
    schema_version: Literal[2] = 2

    problem_id: ProblemId
    source_dataset: DatasetId
    source_revision: str = Field(min_length=1)
    source_config: Optional[str] = None
    source_split: Optional[str] = None
    original_row_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: Optional[str] = None
    reference_solution: Optional[str] = None
    topic: list[str] = []
    difficulty: Optional[float] = None
    difficulty_scale: Optional[str] = None
    duplicate_group_id: Optional[str] = None
    template_group_id: Optional[str] = None
    owner_experiment: Optional[str] = None
    split: ProblemSplit = "unassigned"
    protected_evaluation: StrictBool
    exclusion_reasons: list[str] = []
    source_metadata: dict[str, JsonValue] = {}
    provenance: RecordProvenance
    # -- v2 ---------------------------------------------------------------------------------------------------
    dataset_role: Optional[DatasetRole] = None
    question_sha256: Optional[Sha256Hex] = None
    answer_check: Optional[AnswerCheck] = None
    eligibility: Optional[Eligibility] = None
    generation_clearance: Clearance
    source_reference: Optional[SourceReference] = None

    @model_validator(mode="before")
    @classmethod
    def _default_clearance(cls, data: Any) -> Any:
        if isinstance(data, dict) and "generation_clearance" not in data:
            data = {**data, "generation_clearance": "protected_eval" if data.get("protected_evaluation") else "not_cleared"}
        return data

    @model_validator(mode="after")
    def _check_split_rules(self) -> "ProblemRecord":
        expected_id = compute_problem_id(self.source_dataset, self.source_revision, self.source_config,
                                         self.source_split, self.original_row_id)
        if self.problem_id != expected_id:
            raise ValueError(f"problem_id {self.problem_id} does not match its source fields (expected {expected_id})")
        if self.protected_evaluation:
            if self.split in DISCOVERY_SPLITS:
                raise ValueError("protected evaluation problems can never enter discovery train/validation/test splits")
            if self.owner_experiment is not None:
                raise ValueError("protected evaluation problems are not owned by a discovery experiment")
            if self.generation_clearance != "protected_eval":
                raise ValueError("protected evaluation problems must have generation_clearance 'protected_eval'")
        else:
            if self.split == "external_eval":
                raise ValueError("only protected evaluation problems may be in the external_eval split")
            if self.generation_clearance == "protected_eval":
                raise ValueError("generation_clearance 'protected_eval' is reserved for protected evaluation problems")
        if self.dataset_role in ("classifier_eval", "steering_eval") and not self.protected_evaluation:
            raise ValueError(f"dataset_role {self.dataset_role!r} implies a protected evaluation problem")
        if self.generation_clearance == "cleared":
            # Clearance is granted only by the (future) global deduplication gate.
            if self.duplicate_group_id is None or self.eligibility is None or self.eligibility.status != "accepted":
                raise ValueError("'cleared' requires a duplicate_group_id and accepted eligibility (dedup gate)")
        if self.split in DISCOVERY_SPLITS and self.duplicate_group_id is None:
            raise ValueError("problems in a discovery split need a duplicate_group_id (splits are group-disjoint)")
        if (self.split == "excluded") != bool(self.exclusion_reasons):
            raise ValueError("exclusion_reasons must be given exactly when split is 'excluded'")
        if self.difficulty is not None and self.difficulty_scale is None:
            raise ValueError("difficulty needs a difficulty_scale describing its source and direction")
        if self.question_sha256 is not None and self.question_sha256 != question_digest(self.question):
            raise ValueError("question_sha256 does not match the question text")
        return self


def question_digest(question: str) -> str:
    """SHA-256 of the exact question text (UTF-8). Exact-duplicate key for Stage 3; no normalization."""
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


@register_migration("problem", 1)
def _problem_v1_to_v2(data: dict) -> dict:
    """v1 -> v2: new fields unknown; clearance follows the v1 protection flag."""
    return {
        **data,
        "schema_version": 2,
        "generation_clearance": "protected_eval" if data.get("protected_evaluation") else "not_cleared",
    }


