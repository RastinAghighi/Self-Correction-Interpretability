"""Interface consumed by Stage 3 global deduplication (not implemented here).

``dedup_candidates`` merges prepared problem streams from any number of datasets into ``DedupCandidate`` rows.
Protection and role are re-derived from the registry for every record (cached or serialized records are never
trusted), so merging cannot launder a protected problem into the discovery side. Nothing here clears a record
for generation: clearance is granted only by the Stage 3 dedup gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Iterator

from ..contracts.checks import check_problem_against_registry
from ..contracts.problem import ProblemRecord, question_digest
from ..errors import SchemaError

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry


@dataclass(frozen=True)
class DedupCandidate:
    problem_id: str
    dataset_id: str
    role: str
    protected: bool          # from the registry, never from the record
    question_sha256: str     # exact-text key; near/semantic matching is Stage 3's job
    eligibility: str
    source_locator: str

    @property
    def side(self) -> str:
        """Which side wins a dedup conflict: protected evaluation data always takes precedence (D-013)."""
        return "protected" if self.protected else "discovery"


def dedup_candidates(records: Iterable[ProblemRecord], registry: "Registry") -> Iterator[DedupCandidate]:
    for rec in records:
        check_problem_against_registry(rec, registry)  # raises if protection/owner/revision is inconsistent
        ds = registry.datasets[rec.source_dataset]
        if rec.question_sha256 is not None and rec.question_sha256 != question_digest(rec.question):
            raise SchemaError(f"{rec.problem_id}: question hash does not match its text")
        yield DedupCandidate(
            problem_id=rec.problem_id, dataset_id=ds.id, role=ds.role, protected=ds.protected,
            question_sha256=rec.question_sha256 or question_digest(rec.question),
            eligibility=rec.eligibility.status if rec.eligibility else "unknown",
            source_locator=rec.source_reference.locator if rec.source_reference else rec.original_row_id,
        )
