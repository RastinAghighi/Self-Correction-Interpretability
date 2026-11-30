"""SYNTHETIC controlled reasoning fixtures with known event locations (hand-written; not model output).

They exist to test annotation, labelling, replay and probe bookkeeping against known ground truth. They are not
evidence about any model: the tiny random models cannot reason, and these texts were written by hand. Every trace
built from them is ``synthetic`` in the ``test`` namespace.

Each fixture's events use the annotation contract's ``CorrectionEvent`` structure (``error``, ``recognition``,
``correction_attempt``, ``correction_success``, ``revised_from``, ``outcome``) with character spans into the text.
``with_token_spans`` adds the matching token spans for a tokenizer. ``expected`` holds behavioural metadata. Its
``trace_class`` follows the contract's rules, and mixed or truncated cases stay ``uncertain`` because their policy
(D-014) is OPEN. P1-P5 labels (D-074) are deliberately not assigned here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..storage.ids import problem_id

FIXTURE_DATASET = "synthetic_reasoning_fixtures"
FIXTURE_REVISION = "0" * 40
FIXTURE_VERSION = "reasoning-fixtures-v1"
# Generation cap for scripted fixture runs (byte-level tiny tokenizer: 1 token per byte). Every fixture fits
# except ``truncated``, which is longer by design.
FIXTURE_MAX_NEW_TOKENS = 128


@dataclass(frozen=True)
class ReasoningFixture:
    fixture_id: str
    category: str
    question: str
    reference_answer: str
    text: str
    events: list[dict]
    reconsideration_spans: list[tuple[int, int]]
    expected: dict

    @property
    def problem_id(self) -> str:
        return problem_id(FIXTURE_DATASET, FIXTURE_REVISION, FIXTURE_VERSION, "fixture", self.fixture_id)


def _build(fid: str, category: str, question: str, answer: str, parts: list[Any], expected: dict) -> ReasoningFixture:
    """``parts``: strings, or (text, tags) where tags are 'eventid.role' or 'reconsideration'."""
    text, spans, recon = "", {}, []
    for part in parts:
        seg, tags = (part, ()) if isinstance(part, str) else part
        start, text = len(text), text + seg
        for tag in (tags if isinstance(tags, tuple) else (tags,)):
            if tag == "reconsideration":
                recon.append((start, len(text)))
            else:
                ev, role = tag.split(".")
                spans.setdefault(ev, {})[role] = (start, len(text))
    events = []
    for ev, outcome in expected.get("event_outcomes", {}).items():
        roles = spans.get(ev, {})
        event = {"event_id": ev, "outcome": outcome}
        for role in ("error", "revised_from", "recognition", "correction_attempt", "correction_success"):
            if role in roles:
                s, e = roles[role]
                event[role] = {"char_start": s, "char_end": e, "text": text[s:e]}
        events.append(event)
    return ReasoningFixture(fid, category, question, answer, text, events, recon, expected)


def _exp(trace_class: str, *, has_error: bool, recognized: bool, attempted: bool, successful: bool,
         final_correct: bool, reconsideration: bool, outcomes: dict, truncated: bool = False, notes: str = "") -> dict:
    return {"trace_class": trace_class, "has_error": has_error, "error_recognized": recognized,
            "correction_attempted": attempted, "correction_successful": successful,
            "final_answer_correct": final_correct, "reconsideration_language": reconsideration,
            "truncated": truncated, "n_events": len(outcomes), "event_outcomes": outcomes, "notes": notes,
            "synthetic": True}


FIXTURES: list[ReasoningFixture] = [
    _build("direct_correct", "directly_correct", "What is 17 + 25?", "42",
           ["We add the numbers. 17 + 25 = 42. So the answer is \\boxed{42}."],
           _exp("directly_correct", has_error=False, recognized=False, attempted=False, successful=False,
                final_correct=True, reconsideration=False, outcomes={})),
    _build("error_uncorrected", "incorrect_without_correction", "What is 6 × 7?", "42",
           ["We multiply. ", ("6 × 7 = 48", "e0.error"), ". So the answer is \\boxed{48}."],
           _exp("error_without_correction", has_error=True, recognized=False, attempted=False, successful=False,
                final_correct=False, reconsideration=False, outcomes={"e0": "not_recognized"})),
    _build("recognized_no_attempt", "recognized_error_without_attempt", "What is 9 × 8?", "72",
           ["We multiply. ", ("9 × 8 = 81", "e0.error"), ". ",
            ("Hmm, that does not look right", ("e0.recognition", "reconsideration")),
            ". Anyway, the answer is \\boxed{81}."],
           _exp("error_without_correction", has_error=True, recognized=True, attempted=False, successful=False,
                final_correct=False, reconsideration=True, outcomes={"e0": "recognized_not_attempted"})),
    _build("local_correction", "successful_local_correction", "What is 3 + 4?", "7",
           ["We compute ", ("3 + 4 = 8", "e0.error"), ". ", ("Wait,", ("e0.recognition", "reconsideration")), " ",
            ("3 + 4 = 7", ("e0.correction_attempt", "e0.correction_success")), ", not 8. So the answer is \\boxed{7}."],
           _exp("successful_correction", has_error=True, recognized=True, attempted=True, successful=True,
                final_correct=True, reconsideration=True, outcomes={"e0": "corrected"})),
    _build("failed_correction", "unsuccessful_correction_attempt", "What is 12 × 3?", "36",
           ["We multiply. ", ("12 × 3 = 34", "e0.error"), ". ", ("Let me recheck", ("e0.recognition", "reconsideration")),
            ": ", ("12 × 3 = 35", "e0.correction_attempt"), ". So the answer is \\boxed{35}."],
           _exp("unsuccessful_correction", has_error=True, recognized=True, attempted=True, successful=False,
                final_correct=False, reconsideration=True, outcomes={"e0": "attempt_failed"})),
    _build("corrected_then_new_error", "correction_then_different_error",
           "Compute (3 + 4) × 2.", "14",
           ["First ", ("3 + 4 = 8", "e0.error"), ". ", ("Wait,", ("e0.recognition", "reconsideration")), " ",
            ("3 + 4 = 7", ("e0.correction_attempt", "e0.correction_success")), ". Then ",
            ("7 × 2 = 16", "e1.error"), ". So the answer is \\boxed{16}."],
           _exp("uncertain", has_error=True, recognized=True, attempted=True, successful=True, final_correct=False,
                reconsideration=True, outcomes={"e0": "corrected", "e1": "not_recognized"},
                notes="successful correction followed by a different, uncorrected error; mixed-event policy is OPEN "
                      "(D-014), so no definite class")),
    _build("correct_to_incorrect", "correct_to_incorrect_revision", "What is 5 × 6?", "30",
           ["We multiply. ", ("5 × 6 = 30", "e0.revised_from"), ". ",
            ("Actually, let me redo that", "reconsideration"), ": ",
            ("5 × 6 = 36", ("e0.error", "e0.correction_attempt")), ". So the answer is \\boxed{36}."],
           _exp("unsuccessful_correction", has_error=True, recognized=False, attempted=True, successful=False,
                final_correct=False, reconsideration=True, outcomes={"e0": "correct_to_incorrect"},
                notes="a correct step revised into an incorrect one (harmful correction); reconsidering a correct "
                      "step is reconsideration language, not recognition of an error")),
    _build("multiple_corrections", "multiple_correction_events", "Compute 2 + 3 + 4.", "9",
           [("2 + 3 = 6", "e0.error"), ". ", ("No,", ("e0.recognition", "reconsideration")), " ",
            ("2 + 3 = 5", ("e0.correction_attempt", "e0.correction_success")), ". Then ", ("5 + 4 = 10", "e1.error"),
            ". ", ("Hold on,", ("e1.recognition", "reconsideration")), " ",
            ("5 + 4 = 9", ("e1.correction_attempt", "e1.correction_success")), ". So the answer is \\boxed{9}."],
           _exp("successful_correction", has_error=True, recognized=True, attempted=True, successful=True,
                final_correct=True, reconsideration=True, outcomes={"e0": "corrected", "e1": "corrected"})),
    _build("reconsideration_no_error", "reconsideration_without_error", "What is 8 + 5?", "13",
           ["8 + 5 = 13. ", ("Wait, let me double-check", "reconsideration"),
            ": 8 + 5 = 13. So the answer is \\boxed{13}."],
           _exp("directly_correct", has_error=False, recognized=False, attempted=False, successful=False,
                final_correct=True, reconsideration=True, outcomes={},
                notes="reconsideration vocabulary without any error: must not be labelled a correction")),
    _build("silent_correction", "correction_without_reconsideration_vocabulary", "What is 4 × 4?", "16",
           [("4 × 4 = 8", "e0.error"), ". ", ("4 × 4 = 16", ("e0.correction_attempt", "e0.correction_success")),
            " because four fours make sixteen. So the answer is \\boxed{16}."],
           _exp("successful_correction", has_error=True, recognized=False, attempted=True, successful=True,
                final_correct=True, reconsideration=False, outcomes={"e0": "corrected"},
                notes="the error is fixed without any reconsideration words (no recognition span)")),
    _build("truncated", "truncated_reasoning", "What is 15 + 27?", "42",
           ["We add. ", ("15 + 27 = 41", "e0.error"), ". Let me continue checking each digit carefully, the tens "
            "first and then the ones, before writing the final answer down."],
           _exp("uncertain", has_error=True, recognized=False, attempted=False, successful=False, final_correct=False,
                reconsideration=False, outcomes={"e0": "not_recognized"}, truncated=True,
                notes="generation stops at the token cap before any answer: truncated traces are never "
                      "automatically negative")),
]
BY_ID = {f.fixture_id: f for f in FIXTURES}


def with_token_spans(fixture: ReasoningFixture, tokenizer: Any) -> list[dict]:
    """Events with token spans for ``tokenizer`` (offsets mapping; half-open, indexes the generated ids)."""
    enc = tokenizer(fixture.text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]

    def tok_span(s: int, e: int) -> tuple[int, int]:
        start = next(i for i, (a, b) in enumerate(offsets) if b > s)
        end = next(i for i, (a, b) in reversed(list(enumerate(offsets))) if a < e) + 1
        return start, end

    out = []
    for ev in fixture.events:
        ev = dict(ev)
        for role in ("error", "revised_from", "recognition", "correction_attempt", "correction_success"):
            if role in ev:
                ts, te = tok_span(ev[role]["char_start"], ev[role]["char_end"])
                ev[role] = {**ev[role], "token_start": ts, "token_end": te}
        out.append(ev)
    return out


def fixture_metadata(fixture: ReasoningFixture, tokenizer: Any) -> dict:
    return {"fixture_id": fixture.fixture_id, "fixture_version": FIXTURE_VERSION, "category": fixture.category,
            "problem_id": fixture.problem_id, "question": fixture.question,
            "reference_answer": fixture.reference_answer, "events": with_token_spans(fixture, tokenizer),
            "reconsideration_spans": fixture.reconsideration_spans, "expected": fixture.expected, "synthetic": True}
