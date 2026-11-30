"""Transparent per-record eligibility: accepted / rejected / quarantined / unsupported, always with reasons.

Precedence: any rejection reason -> rejected; else any quarantine reason -> quarantined; else any unsupported
reason -> unsupported; else accepted (with flags). Nothing is dropped silently: every record is written with its
decision so it stays auditable.

Deliberately NOT done here: filtering on difficulty, on (unknown) DeepSeek self-correction rates, or on
answer *correctness* (answer parseability is not correctness). Proposed (undecided) exclusion rules only flag.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..contracts.problem import AnswerCheck, Eligibility
from .adapters import Draft

if TYPE_CHECKING:  # pragma: no cover
    from ..config.schema import DatasetConfig

ANSWER_STATUS_DECISIONS = {
    "missing": ("rejected", "missing_reference_answer"),
    "proof": ("unsupported", "proof_only_no_final_answer"),
    "unparseable": ("unsupported", "reference_answer_unparseable_by_math_verify"),
    "multiple_candidates": ("quarantined", "multiple_candidate_reference_answers"),
    "conflicting": ("quarantined", "conflicting_reference_answers"),
    "timeout": ("quarantined", "answer_verification_timeout"),
    "error": ("quarantined", "answer_verification_error"),
}
ACCEPTED_FLAGS = {
    "choice": "choice_answer",
    "requires_task_scorer": "verified_by_task_scorer",
    "requires_unit_tests": "verified_by_unit_tests_in_sandbox",
}


def decide(draft: Draft, check: AnswerCheck, ds: "DatasetConfig") -> Eligibility:
    rejected: list[str] = list(draft.defects)
    quarantined: list[str] = []
    unsupported: list[str] = []
    flags: list[str] = sorted(set(draft.flags) | set(ds.eligibility_flags))

    for rule in ds.exclusions:
        if rule.matches(draft.match_fields):
            if rule.status == "required":
                quarantined.append(f"exclusion:{rule.id}")
            else:
                flags.append(f"proposed_exclusion:{rule.id}")

    decision = ANSWER_STATUS_DECISIONS.get(check.status)
    if decision:
        bucket, reason = decision
        {"rejected": rejected, "quarantined": quarantined, "unsupported": unsupported}[bucket].append(reason)
    elif check.status in ACCEPTED_FLAGS:
        flags.append(ACCEPTED_FLAGS[check.status])
    if "official_scorer_rejects_own_reference" in draft.flags:
        quarantined.append("official_scorer_rejects_own_reference")
    if "answer_phrase_has_several_numbers" in draft.flags and check.status == "parsed":
        # e.g. 'Ann earned $10 for 50 minutes': Math-Verify extracts *a* number, which may not be the answer.
        quarantined.append("ambiguous_extracted_reference_answer")

    flags = sorted(set(flags))
    if rejected:
        return Eligibility(status="rejected", reasons=sorted(set(rejected + quarantined + unsupported)), flags=flags)
    if quarantined:
        return Eligibility(status="quarantined", reasons=sorted(set(quarantined + unsupported)), flags=flags)
    if unsupported:
        return Eligibility(status="unsupported", reasons=sorted(set(unsupported)), flags=flags)
    return Eligibility(status="accepted", flags=flags)
