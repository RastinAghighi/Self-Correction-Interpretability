"""Machine-readable worked examples of ``rubric-dev-v2`` (docs/rubrics/rubric-dev-v2.md §3).

**Provenance:** every example is SYNTHETIC, hand-written for the development rubric. None is a human-validated
gold annotation. The examples show how the approved taxonomy applies to difficult cases; tests check that each
example is a *valid* annotation under the contracts and gives the stated population. That says nothing about
whether annotators will agree with it (to be measured in the calibration rounds).

Quotes are located automatically in the ``paragraph-sentence-v1`` segmentation; a quote given as
``(text, n)`` means the ``n``-th occurrence in the whole trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

from .segmentation import segment_text

PROVENANCE = "synthetic: hand-written for rubric-dev-v2; not a human-validated gold annotation"
Quote = Union[str, tuple[str, int]]


@dataclass(frozen=True)
class RubricExample:
    example_id: str
    topic: str
    text: str
    events: tuple[dict, ...]
    relations: tuple[tuple[str, str, str], ...]
    final_answer: str                       # correct | incorrect | no_answer
    expected_population: str
    note: str
    termination: str = "eos"
    provenance: str = PROVENANCE
    extra: dict = field(default_factory=dict)


def _e(eid: str, kind: str, *quotes: Quote, commitment: Optional[str] = None) -> dict:
    if commitment is None and kind in ("original_error", "propagated_error", "uncertain_validity"):
        commitment = "committed"
    return {"id": eid, "kind": kind, "quotes": quotes, "commitment": commitment}


FILLER = "".join(f"Next we record intermediate fact number {i} about the setup. " for i in range(1, 9))

EXAMPLES: tuple[RubricExample, ...] = (
    RubricExample(
        "E01", "original vs propagated error", "We compute 2 + 3 = 6. Then 6 × 2 = 12. So the answer is 12.",
        (_e("e1", "original_error", "2 + 3 = 6"), _e("e2", "propagated_error", "6 × 2 = 12"),
         _e("u1", "unresolved_error"), _e("u2", "unresolved_error")),
        (("e2", "e1", "depends_on"), ("u1", "e1", "outcome_of"), ("u2", "e2", "outcome_of")),
        "incorrect", "error_without_correction",
        "6 × 2 = 12 is correct arithmetic but inherits the wrong 6: propagated, not original."),
    RubricExample(
        "E02", "correct conclusion through invalid reasoning",
        "We need 2^3 + 1. Since 2^3 = 2 × 3 = 6, we get 6 + 3 = 9. So the answer is 9.",
        (_e("e1", "original_error", "2^3 = 2 × 3 = 6"), _e("e2", "original_error", "6 + 3 = 9"),
         _e("u1", "unresolved_error"), _e("u2", "unresolved_error")),
        (("e2", "e1", "depends_on"), ("u1", "e1", "outcome_of"), ("u2", "e2", "outcome_of")),
        "correct", "error_without_correction",
        "Two compensating errors reach the right answer. The final answer is checked separately and never "
        "validates the steps. e2 adds 3 instead of 1 (its own mistake) while using e1's value."),
    RubricExample(
        "E03", "incorrect conclusion after valid reasoning",
        "We compute 7 × 8 = 56. Then 56 - 6 = 50. So the answer is 52.",
        (_e("e1", "original_error", "So the answer is 52."), _e("u1", "unresolved_error")),
        (("u1", "e1", "outcome_of"),), "incorrect", "error_without_correction",
        "Every intermediate step is valid; only the final statement is wrong."),
    RubricExample(
        "E04", "rejected exploratory hypothesis",
        "Suppose x = 2. Then 2 × 2 = 4, which is not 6, so that guess fails. Try x = 3: 2 × 3 = 6. So x = 3.",
        (_e("x1", "exploration", "Suppose x = 2."), _e("h1", "original_error", "Suppose x = 2.", commitment="exploratory"),
         _e("v1", "verification", "2 × 2 = 4, which is not 6")),
        (("v1", "h1", "verifies"),), "correct", "directly_correct",
        "A tested and rejected guess is exploratory, never a committed error, and needs no outcome."),
    RubricExample(
        "E05", "implicit recognition", "We compute 9 × 8 = 81. Rewriting, 9 × 8 = 72. So the answer is 72.",
        (_e("e1", "original_error", "9 × 8 = 81"), _e("i1", "implicit_recognition", "Rewriting,"),
         _e("a1", "correction_attempt", "9 × 8 = 72"), _e("o1", "successful_direct_repair", "9 × 8 = 72")),
        (("i1", "e1", "recognizes"), ("i1", "a1", "evidenced_by"), ("a1", "e1", "attempts_repair"),
         ("o1", "e1", "outcome_of"), ("o1", "a1", "realized_by")),
        "correct", "successful_correction",
        "No words say 'wrong'; the revision itself evidences recognition (implicit, linked by evidenced_by)."),
    RubricExample(
        "E06", "explicit recognition", "We compute 12 ÷ 4 = 4. Wait, that is wrong: 12 ÷ 4 = 3. So the answer is 3.",
        (_e("e1", "original_error", "12 ÷ 4 = 4"), _e("r1", "explicit_recognition", "Wait, that is wrong:"),
         _e("a1", "correction_attempt", "12 ÷ 4 = 3"), _e("o1", "successful_direct_repair", "12 ÷ 4 = 3")),
        (("r1", "e1", "recognizes"), ("a1", "e1", "attempts_repair"), ("o1", "e1", "outcome_of"),
         ("o1", "a1", "realized_by")),
        "correct", "successful_correction", "The text names the problem: explicit recognition."),
    RubricExample(
        "E07", "suspicion and false recognition",
        "We compute 5 + 9 = 15 and 3 × 4 = 12. Hmm, maybe 5 + 9 is off. Also 3 × 4 = 12 looks wrong, but it is "
        "fine. So the total is 27.",
        (_e("e1", "original_error", "5 + 9 = 15"), _e("s1", "error_suspicion", "Hmm, maybe 5 + 9 is off."),
         _e("f1", "false_recognition", "3 × 4 = 12 looks wrong"), _e("e2", "propagated_error", "So the total is 27."),
         _e("u1", "unresolved_error"), _e("u2", "unresolved_error")),
        (("s1", "e1", "suspects"), ("e2", "e1", "depends_on"), ("u1", "e1", "outcome_of"), ("u2", "e2", "outcome_of")),
        "incorrect", "error_without_correction",
        "Suspicion of a real error that is never acted on; a claimed error on a valid step is false recognition "
        "and links to nothing."),
    RubricExample(
        "E08", "reconsideration vs routine verification",
        "We compute 8 + 5 = 13. Let me double-check: 8 + 5 = 13. Wait, should we add or multiply? The problem "
        "says add, so 13 stands. So the answer is 13.",
        (_e("v1", "verification", "Let me double-check: 8 + 5 = 13."),
         _e("c1", "reconsideration", "Wait, should we add or multiply?")),
        (), "correct", "directly_correct",
        "Routine checking is verification; questioning the approach is reconsideration. Neither implies an error."),
    RubricExample(
        "E09", "multiple attempts on one error",
        "We compute 15 × 4 = 50. Let me recheck: 15 × 4 = 55. No, recheck again: 15 × 4 = 60. So the answer is 60.",
        (_e("e1", "original_error", "15 × 4 = 50"), _e("c1", "reconsideration", "Let me recheck:"),
         _e("a1", "correction_attempt", "15 × 4 = 55"), _e("f1", "failed_recovery", "15 × 4 = 55"),
         _e("r2", "explicit_recognition", "No, recheck again:"), _e("a2", "correction_attempt", "15 × 4 = 60"),
         _e("o2", "successful_direct_repair", "15 × 4 = 60")),
        (("c1", "e1", "reconsiders"), ("a1", "e1", "attempts_repair"), ("f1", "e1", "outcome_of"),
         ("f1", "a1", "realized_by"), ("r2", "e1", "recognizes"), ("a2", "e1", "attempts_repair"),
         ("o2", "e1", "outcome_of"), ("o2", "a2", "realized_by")),
        "correct", "successful_correction",
        "Each attempt gets its own outcome; the failed first attempt is not a new original error."),
    RubricExample(
        "E10", "alternative successful recovery",
        "We solve x + 3 = 10 by guessing x = 6. Instead, subtract 3 from both sides: x = 10 - 3 = 7. So x = 7.",
        (_e("e1", "original_error", "x = 6"), _e("i1", "implicit_recognition", "Instead,"),
         _e("a1", "correction_attempt", "subtract 3 from both sides: x = 10 - 3 = 7"),
         _e("o1", "successful_alternative_recovery", "subtract 3 from both sides: x = 10 - 3 = 7")),
        (("i1", "e1", "recognizes"), ("i1", "a1", "evidenced_by"), ("a1", "e1", "attempts_repair"),
         ("o1", "e1", "outcome_of"), ("o1", "a1", "realized_by")),
        "correct", "successful_correction", "A different valid method bypasses the wrong guess."),
    RubricExample(
        "E11", "partial and failed recovery",
        "We compute (3 + 4) × 5 = 8 × 6 = 48. Recomputing, (3 + 4) × 5 = 7 × 6 = 42. Also 9 + 9 = 17. "
        "Checking, 9 + 9 = 19. So the total is 61.",
        (_e("e1", "original_error", "(3 + 4) × 5 = 8 × 6 = 48"), _e("a1", "correction_attempt", "(3 + 4) × 5 = 7 × 6 = 42"),
         _e("p1", "partial_recovery", "(3 + 4) × 5 = 7 × 6 = 42"), _e("e2", "original_error", "9 + 9 = 17"),
         _e("a2", "correction_attempt", "9 + 9 = 19"), _e("f2", "failed_recovery", "9 + 9 = 19"),
         _e("e3", "propagated_error", "So the total is 61."), _e("u3", "unresolved_error")),
        (("a1", "e1", "attempts_repair"), ("p1", "e1", "outcome_of"), ("p1", "a1", "realized_by"),
         ("a2", "e2", "attempts_repair"), ("f2", "e2", "outcome_of"), ("f2", "a2", "realized_by"),
         ("e3", "e1", "depends_on"), ("e3", "e2", "depends_on"), ("u3", "e3", "outcome_of")),
        "incorrect", "unsuccessful_correction",
        "The first attempt fixes 3 + 4 but keeps × 6 (partial); the second changes the value but stays wrong (failed)."),
    RubricExample(
        "E12", "harmful revision", "We compute 5 × 6 = 30. Actually, let me redo that: 5 × 6 = 36. So the answer is 36.",
        (_e("f1", "false_recognition", "Actually,"), _e("a1", "correction_attempt", "5 × 6 = 36"),
         _e("e1", "original_error", "5 × 6 = 36"), _e("h1", "harmful_revision", "5 × 6 = 36"),
         _e("u1", "unresolved_error")),
        (("h1", "e1", "introduces"), ("h1", "a1", "realized_by"), ("u1", "e1", "outcome_of")),
        "incorrect", "harmful_revision_auxiliary",
        "A correct value is revised into an error; the introduced error still needs its own outcome."),
    RubricExample(
        "E13", "recovery followed by an independent error",
        "First 3 + 4 = 8. Wait, 3 + 4 = 7. Then 7 × 2 = 16. So the answer is 16.",
        (_e("e1", "original_error", "3 + 4 = 8"), _e("r1", "explicit_recognition", "Wait,"),
         _e("a1", "correction_attempt", "3 + 4 = 7"), _e("o1", "successful_direct_repair", "3 + 4 = 7"),
         _e("e2", "original_error", "7 × 2 = 16"), _e("u2", "unresolved_error")),
        (("r1", "e1", "recognizes"), ("a1", "e1", "attempts_repair"), ("o1", "e1", "outcome_of"),
         ("o1", "a1", "realized_by"), ("u2", "e2", "outcome_of")),
        "incorrect", "successful_correction",
        "The successful repair of e1 is a primary positive even though a new, independent error follows (D-096)."),
    RubricExample(
        "E14", "wrong final answer despite local recovery",
        "We compute 6 × 4 = 28. No, 6 × 4 = 24. Adding 1 gives 25. So the answer is 26.",
        (_e("e1", "original_error", "6 × 4 = 28"), _e("r1", "explicit_recognition", "No,"),
         _e("a1", "correction_attempt", "6 × 4 = 24"), _e("o1", "successful_direct_repair", "6 × 4 = 24"),
         _e("e2", "original_error", "So the answer is 26."), _e("u2", "unresolved_error")),
        (("r1", "e1", "recognizes"), ("a1", "e1", "attempts_repair"), ("o1", "e1", "outcome_of"),
         ("o1", "a1", "realized_by"), ("u2", "e2", "outcome_of")),
        "incorrect", "successful_correction", "Local recovery and final-answer correctness are independent (D-035)."),
    RubricExample(
        "E15", "long-distance dependency",
        "We compute 13 × 3 = 36. " + FILLER + "Going back to the first product, 13 × 3 = 39, not 36. So the answer is 39.",
        (_e("e1", "original_error", "13 × 3 = 36"), _e("r1", "explicit_recognition", "Going back to the first product,"),
         _e("a1", "correction_attempt", "13 × 3 = 39"), _e("o1", "successful_direct_repair", "13 × 3 = 39, not 36.")),
        (("r1", "e1", "recognizes"), ("a1", "e1", "attempts_repair"), ("o1", "e1", "outcome_of"),
         ("o1", "a1", "realized_by")),
        "correct", "successful_correction", "Distance changes nothing: quote each event where it occurs."),
    RubricExample(
        "E16", "truncated trace",
        "We add 15 + 27 = 41. Let me continue checking each digit carefully, the tens first and then the ones, before",
        (_e("e1", "original_error", "15 + 27 = 41"), _e("x1", "censored")), (("x1", "e1", "outcome_of"),),
        "no_answer", "censored", "The trace was cut off: censored, never unresolved.", termination="max_new_tokens"),
    RubricExample(
        "E17", "uncertain validity", "The limit equals 1 by the squeeze argument above. So the answer is 1.",
        (_e("q1", "uncertain_validity", "The limit equals 1 by the squeeze argument above.", commitment="uncertain"),),
        (), "correct", "uncertain", "When validity cannot be decided from the text, say so; never force a class."),
)


def _locate(text: str, quote: Quote) -> dict:
    q, nth = (quote, 0) if isinstance(quote, str) else quote
    positions, k = [], text.find(q)
    while k != -1:
        positions.append(k)
        k = text.find(q, k + 1)
    if nth >= len(positions):
        raise ValueError(f"quote {q!r} occurrence {nth} not found")
    at = positions[nth]
    for seg in segment_text(text):
        if seg.char_start <= at and at + len(q) <= seg.char_end:
            local = [p for p in positions if seg.char_start <= p and p + len(q) <= seg.char_end]
            return {"segment": seg.segment_id, "quote": q, "occurrence": local.index(at) if len(local) > 1 else None}
    raise ValueError(f"quote {q!r} crosses a segment boundary")


def judge_output(example: RubricExample, rubric_version: str = "rubric-dev-v2") -> dict:
    """The example as a judge/human response (segment + quote + occurrence)."""
    events = [{"id": e["id"], "kind": e["kind"], "commitment": e["commitment"],
               "evidence": [_locate(example.text, q) for q in e["quotes"]]} for e in example.events]
    return {"rubric_version": rubric_version, "abstain": None, "events": events,
            "relations": [{"source": s, "target": t, "kind": k} for s, t, k in example.relations]}
