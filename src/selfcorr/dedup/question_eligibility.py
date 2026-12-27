"""Version 0 question eligibility for the discovery pool (GD-I1; D-133, D-136, D-171, D-184).

Three questions are kept apart for every source record:

* **participation** - does the record take part in deduplication and leakage detection? Every record with a question
  text does, whatever its scientific disposition: an excluded copy still shows a duplicate or a protected overlap;
* **generation eligibility** - ``eligible``, ``excluded``, ``quarantined`` or ``pending``, with every applicable reason.
  The strongest reason decides (excluded > quarantined > pending), so a record is counted once;
* **pilot sampling** - never open here: it needs resolved relationships, admission and a measured prompt length.

Text rules are conservative patterns. A false match costs a review; nothing is rewritten, cut or repaired, and the
absence of a match does not prove that a question is complete (D-177). Behaviour of the subject model is no input.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence

from ..contracts.problem import ProblemRecord, question_digest
from .task_context import _OPTION_MARKERS, IMAGE_PLACEHOLDER, TaskContext

ELIGIBILITY_VERSION = "question-eligibility-v0.2"      # 0.1: the prompt budget is that of the rendered input (GD-I1.1, D3)
#                                                        0.2: a published field counts only in its published type (GD-P1, PR1-PR18)
EXCLUDED, QUARANTINED, PENDING, ELIGIBLE = "excluded", "quarantined", "pending", "eligible"
DISPOSITIONS = (ELIGIBLE, EXCLUDED, QUARANTINED, PENDING)
FORMATS = ("integer", "fraction", "decimal", "expression", "assignment", "tuple", "set", "interval")
# reasons that concern the wording or the task itself; a record without any of them may supply a canonical wording
WORDING_REASONS = frozenset({
    "multiple_choice", "proof_only", "synthetic_origin", "incomplete_or_invalid_problem", "missing_question",
    "missing_context", "several_questions_in_one_task", "answer_revealing_hint", "hint_in_question",
    "artificial_reasoning_instruction", "prompt_budget_exceeded", "problem_validity_not_affirmed"})
INSTRUCTION_REASONS = frozenset({"artificial_reasoning_instruction", "answer_revealing_hint", "hint_in_question"})


MEASURED = "complete_rendered_generation_input"
VALIDATION_PENDING = ("tuple", "set", "interval")       # a reference in one of these forms needs a format-specific comparison first (D4)


class PromptTokenizer(Protocol):
    """Measures what a model would receive: the question inside its prompt template and chat template with every special token (D3)."""

    tokenizer_id: str
    synthetic: bool

    def spec(self) -> dict: ...

    def count_rendered(self, question: str) -> int: ...


class RenderedPromptCounter:
    """:class:`PromptTokenizer` over a tokenizer with a chat template, through the rendering that the generation uses. Nothing is cut. Whether
    the tokenizer is the approved one is not decided here; ``synthetic`` is stated by whoever built it, and a profile accepts only a synthetic one."""

    def __init__(self, tokenizer: Any, template_id: str, template: Any, *, tokenizer_id: str, synthetic: bool, expected_suffix: str):
        from ..generation.prompts import check_template, template_sha256

        report = check_template(tokenizer, template, expected_suffix)
        if not report["ok"]:
            raise ValueError("the chat template or the special tokens are not the required ones")
        self.tokenizer_id, self.synthetic, self._tokenizer, self._template = tokenizer_id, synthetic, tokenizer, template
        self._template_sha256 = template_sha256(template_id, template, getattr(tokenizer, "chat_template", None))

    def spec(self) -> dict:
        import hashlib
        import json

        words = json.dumps(sorted(self._tokenizer.get_vocab().items()), ensure_ascii=False)
        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        whole = words if backend is None else backend.to_str()
        return {"tokenizer_id": self.tokenizer_id, "synthetic": self.synthetic, "measured": MEASURED, "template_sha256": self._template_sha256,
                "tokenizer_sha256": hashlib.sha256(whole.encode("utf-8")).hexdigest()}

    def count_rendered(self, question: str) -> int:
        from ..generation.prompts import render_prompt

        return len(render_prompt(self._tokenizer, self._template, question).token_ids)


@dataclass(frozen=True)
class Reason:
    code: str
    disposition: str
    detail: str = ""


@dataclass(frozen=True)
class Assessment:
    record_id: str
    dataset_id: str
    protected: bool
    question_sha256: Optional[str]
    participates: bool
    participation_note: str
    disposition: str
    reasons: tuple[Reason, ...]
    origin: str                      # natural | synthetic | unresolved
    reference_basis: str             # source_validated | not_validated | unresolved | model_generated | majority_vote | missing
    answer_format: Optional[str]
    context_status: str
    prompt: dict
    characters: int
    topic: Optional[str]
    difficulty: Optional[float]
    notes: tuple[str, ...] = ()

    @property
    def codes(self) -> frozenset[str]:
        return frozenset(r.code for r in self.reasons)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["reasons"], d["notes"] = [asdict(r) for r in self.reasons], list(self.notes)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Assessment":
        return cls(**{**d, "reasons": tuple(Reason(**r) for r in d["reasons"]), "notes": tuple(d["notes"])})


# -- answer formats ---------------------------------------------------------------------------------------------------

_INT = r"[+-]?\d+"
_WRAP = [re.compile(p, re.DOTALL) for p in (r"^\$\$?(.*?)\$?\$$", r"^\\\((.*)\\\)$", r"^\\\[(.*)\\\]$", r"^\\boxed\{(.*)\}$")]
_WORDS = re.compile(r"\\(?:text|mathrm|textbf|mbox)\s*\{\s*[^}]*[A-Za-z]{2}[^}]*\}|(?<![\\A-Za-z])[A-Za-z]{3,}"
                    r"|(?<![\\A-Za-z])(?:or|and|mm|cm|km|kg|mg|ml|hr|ft|in|no)(?![A-Za-z])", re.IGNORECASE)
_FUNCTIONS = re.compile(r"(?<![\\A-Za-z])(?:sin|cos|tan|cot|sec|csc|log|ln|exp|sqrt|arctan|arcsin|arccos|max|min|gcd|lcm)(?![A-Za-z])")


def answer_format(raw: Optional[str]) -> tuple[Optional[str], str]:
    """(format, note). ``None`` with a note: the format is unsupported or ambiguous and stays so. The shape of a
    reference is judged, never its correctness."""
    if raw is None or not str(raw).strip():
        return None, "missing"
    s = str(raw).strip()
    for _ in range(3):
        for rx in _WRAP:
            m = rx.match(s)
            if m and "$" not in m.group(1):
                s = m.group(1).strip()
    s = re.sub(r"\\(?:left|right|,|;|!|displaystyle)", "", s).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").strip()
    flat = re.sub(r"\s+", "", s)
    if not flat:
        return None, "missing"
    if re.search(r"\\approx|\\sim|\.\.\.|\\ldots|\\dots|≈|…", s):
        return None, "ambiguous: approximate or open-ended value"
    if re.search(r"\\pm|±|\\mp", s):
        return None, "ambiguous: several values in one expression"
    if re.fullmatch(_INT, flat):
        return "integer", ""
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", flat):
        return None, "ambiguous: thousands separators or a list"
    if re.fullmatch(r"[+-]?(\d+\.\d*|\.\d+)", flat):
        return "decimal", ""
    if re.fullmatch(rf"{_INT}/\d+|[+-]?\\frac\{{{_INT}\}}\{{{_INT}\}}", flat):
        return "fraction", ""
    if _WORDS.search(_FUNCTIONS.sub("", s)):
        return None, "unsupported: words or units in the answer"
    if re.search(r"%|\\%|\^\\circ|°", flat):
        return None, "ambiguous: percentage or unit"
    if re.search(r"<|>|\\leq?|\\geq?|\\neq?|≤|≥|≠|\\in(?![a-z])", flat):
        return None, "unsupported: inequality or membership statement"
    if flat.startswith(("\\{", "{")) and flat.endswith("}") and not flat.startswith("{}"):
        return "set", ""
    if flat[0] in "([" and flat[-1] in ")]" and _top_level_commas(flat[1:-1]):
        if flat[0] == "[" or flat[-1] == "]":
            return ("interval", "") if _top_level_commas(flat[1:-1]) == 1 else (None, "ambiguous: brackets")
        if "\\infty" in flat:
            return "interval", ""
        return "tuple", "a pair in round brackets may also be an open interval" if _top_level_commas(flat[1:-1]) == 1 else ""
    if "\\cup" in flat or "\\cap" in flat:
        return None, "unsupported: union or intersection of sets"
    if _top_level_commas(flat) or ";" in flat:
        return None, "ambiguous: several values without a container"
    if "=" in flat:
        if re.fullmatch(r"[A-Za-z](_\{?\w+\}?)?=[^=]+", flat):
            inner, note = answer_format(flat.split("=", 1)[1])
            if inner in ("integer", "fraction", "decimal", "expression"):
                return "assignment", ""
            return None, note or "unsupported: value of an equation"
        return None, "unsupported: general equation"
    return "expression", ""


def _top_level_commas(s: str) -> int:
    depth = n = 0
    for ch in s:
        depth += (ch in "([{") - (ch in ")]}")
        n += ch == "," and depth == 0
    return n


# -- text rules -------------------------------------------------------------------------------------------------------

_PROOF = re.compile(r"^\W*(?:\w+[\w\s,$\\{}^=<>+\-*/().]*?[.,:;]\s*)?(?:prove|show|verify|demonstrate)\s+(?:that|the|by|each|every|:)",
                    re.IGNORECASE)
_ASKS = re.compile(r"\?|\b(?:find|compute|calculate|evaluate|determine|simplify|solve|express|how many|how much|what|which value|give|"
                   r"factor|expand|write|name|convert|multiply)\b", re.IGNORECASE)
_PARTS = re.compile(r"(?:^|[\n.;:?]\s*)\(?(?:[a-c]|i{1,3}|[1-3])[).]\s+(?=\S)", re.IGNORECASE)
_HINT = re.compile(r"\bhints?\s*[:.\-(]|\bhint\b", re.IGNORECASE)
_ANSWER_GIVEN = re.compile(r"\b(?:the\s+)?(?:final\s+|correct\s+)?answer\s*(?:is|[:=])\s*\$?\s*(?P<a>[^\s,;)]+)", re.IGNORECASE)
_BEHAVIOUR = re.compile(
    r"\bstep[- ]by[- ]step\b|\b(?:double|re)-?\s?check\b|\bcheck your (?:work|answer|reasoning|solution)\b"
    r"|\bverify your (?:work|answer|reasoning|solution|result)\b|\breflect on\b|\breconsider\b"
    r"|\bthink (?:carefully|hard|again|aloud|out loud|before|deeply|about whether)\b|\blook for (?:mistakes|errors)\b"
    r"|\bcorrect any (?:mistakes|errors)\b|\bif you (?:make|made|notice|find) (?:a |an |any )?(?:mistake|error)s?\b|\bsay ['\"]?wait\b"
    r"|\bwithout (?:showing|explaining|giving) (?:any |your )?(?:work|reasoning|steps|explanation|thinking)\b"
    r"|\b(?:do not|don't) (?:explain|show|think|reason|reflect)\b|\bno (?:explanation|reasoning|thinking)\b"
    r"|\b(?:only|just) (?:give|output|return|state|reply with) the (?:final )?answer\b"
    r"|\b(?:output|return|reply with|give) only the (?:final )?answer\b", re.IGNORECASE)
_ROUNDED = re.compile(r"\b(?:round(?:ed)?|approximate(?:ly)?|nearest|estimate|decimal places?|significant figures?)\b", re.IGNORECASE)


def _strip_answer(s: str) -> str:
    return re.sub(r"[\s$.{}\\]", "", s).lower()


def text_reasons(question: str, reference: Optional[str]) -> list[Reason]:
    out = []
    if _PROOF.search(question) and not _ASKS.search(question):
        out.append(Reason("proof_only", EXCLUDED, "the text asks for a proof"))
    if len(set(m.strip("()[].: ").upper() for m in _OPTION_MARKERS.findall(question)) & set("ABCD")) >= 3 or \
            re.search(r"\(A\).*\(B\)|\bA[).]\s.*\bB[).]\s.*\bC[).]\s", question, re.DOTALL):
        out.append(Reason("multiple_choice", EXCLUDED, "answer options in the text"))
    elif len({m.strip(" \n.;:?()").lower() for m in _PARTS.findall(question)}) >= 2:
        out.append(Reason("several_questions_in_one_task", QUARANTINED, "numbered parts"))
    if IMAGE_PLACEHOLDER.search(question):
        out.append(Reason("missing_context", QUARANTINED, "an image is referenced and not present"))
    given = [_strip_answer(m.group("a")) for m in _ANSWER_GIVEN.finditer(question)]
    if reference and _strip_answer(reference) and _strip_answer(reference) in given:
        out.append(Reason("answer_revealing_hint", EXCLUDED, "the reference answer is stated in the question"))
    elif _HINT.search(question):
        out.append(Reason("hint_in_question", QUARANTINED, "a hint may reveal the answer"))
    if _BEHAVIOUR.search(question):
        out.append(Reason("artificial_reasoning_instruction", EXCLUDED, "the wording steers how to reason"))
    if not question.strip()[-1:] or len(question.split()) < 2 or question.count("$") % 2:
        out.append(Reason("incomplete_or_invalid_problem", QUARANTINED, "cut off or unbalanced mathematics"))
    return out


# -- assessment ---------------------------------------------------------------------------------------------------------


def _row_field(rec: ProblemRecord, rule: Mapping[str, Any]) -> tuple[str, str]:
    value = rec.source_metadata.get(rule["field"])
    if value is None or (isinstance(value, float) and value != value) or str(value) in ("", "NaN", "nan", "None"):
        return "missing", f"{rule['field']} is missing"
    # The rule files write booleans as "True" and "False". Only a real boolean is one, and only a text is a text: the string "False", a 0 or
    # a "yes" is a value that nobody published, and it is never taken for evidence.
    text = str(value)
    if isinstance(value, bool) != (text in ("True", "False")) or not isinstance(value, (bool, str)):
        return "other", f"{rule['field']} is {type(value).__name__} {text[:40]!r}, not the published form"
    if text in rule.get("accepted", ()):
        return "accepted", f"{rule['field']}={text}"
    return ("rejected" if text in rule.get("rejected", ()) else "other"), f"{rule['field']}={text}"


def assess_record(rec: ProblemRecord, context: TaskContext, *, source_rules: Mapping[str, Any],
                  supported_formats: Sequence[str], validated_formats: Sequence[str] = (),
                  max_prompt_tokens: Optional[int] = None, tokenizer: Optional[PromptTokenizer] = None) -> Assessment:
    """One record under the rules of its source (``origin``, ``reference`` and ``validity`` of the profile config)."""
    out: list[Reason] = []
    notes: list[str] = []
    protected = rec.protected_evaluation
    flags = set(rec.eligibility.flags) if rec.eligibility else set()
    defects = set(rec.eligibility.reasons) if rec.eligibility else set()
    has_text = rec.question_sha256 is not None
    question = rec.question if has_text else ""
    status = rec.answer_check.status if rec.answer_check else None
    if protected:
        out.append(Reason("protected_evaluation_source", EXCLUDED, "protected data is screened against, never collected"))

    # question
    if not has_text:
        out.append(Reason("missing_question", EXCLUDED, "no question text"))
    else:
        out += text_reasons(question, rec.reference_answer)
        if context.status != "complete":
            out.append(Reason("missing_context", QUARANTINED, "; ".join(context.reasons)))
    for d in sorted(defects):
        if d.startswith("malformed"):
            out.append(Reason("incomplete_or_invalid_problem", EXCLUDED, d))
    validity = source_rules.get("validity")
    if validity:
        got, why = _row_field(rec, validity)
        if got == "missing":
            out.append(Reason("problem_validity_not_affirmed", PENDING, why))
        elif got != "accepted":
            out.append(Reason("incomplete_or_invalid_problem", EXCLUDED, why))
    question_type = str(rec.source_metadata.get("question_type") or "")
    if status == "proof" or question_type == "proof":
        out.append(Reason("proof_only", EXCLUDED, "the source marks a proof"))
    if question_type == "MCQ" or status == "choice" or (rec.answer_check and rec.answer_check.method == "choice_letter"):
        out.append(Reason("multiple_choice", EXCLUDED, "the source marks a choice question"))

    # origin
    rule = source_rules.get("origin") or {"basis": "unresolved", "note": "no rule for this source"}
    origin = "unresolved"
    if rule["basis"] == "row_field":
        got, why = _row_field(rec, rule)
        origin = {"accepted": "natural", "rejected": "synthetic"}.get(got, "unresolved")
        if origin == "synthetic":
            out.append(Reason("synthetic_origin", EXCLUDED, why))
    elif rule["basis"] == "source_statement":
        origin, why = "natural", rule["note"]
    else:
        why = rule.get("note", "")
    if origin == "unresolved" and not protected:
        out.append(Reason("origin_unresolved", PENDING, why))

    # reference
    fmt, fmt_note = answer_format(rec.reference_answer)
    basis = "unresolved"
    if status == "missing" or (rec.reference_answer is None and status != "proof"):
        basis, fmt = "missing", None
        out.append(Reason("reference_missing", EXCLUDED, "no reference answer"))
    elif status not in ("proof", "choice"):
        if status in ("conflicting", "multiple_candidates"):
            out.append(Reason("reference_disagreement", QUARANTINED, f"answer check: {status}"))
        elif status != "parsed":
            out.append(Reason("answer_format_unsupported", QUARANTINED, f"answer check: {status}"))
        if "ambiguous_extracted_reference_answer" in defects:
            out.append(Reason("answer_format_unsupported", QUARANTINED, "ambiguous extracted answer"))
        if fmt is None:
            out.append(Reason("answer_format_unsupported", QUARANTINED, fmt_note))
        elif fmt in VALIDATION_PENDING and fmt not in validated_formats:
            out.append(Reason("answer_format_not_validated", PENDING, f"{fmt}: format-specific validation is required"))
        elif fmt not in supported_formats and fmt not in validated_formats:
            out.append(Reason("answer_format_unsupported", QUARANTINED, fmt))
        if fmt == "decimal" and _ROUNDED.search(question):
            out.append(Reason("answer_format_unsupported", QUARANTINED, "a rounded decimal is not an exact reference"))
        ref = source_rules.get("reference") or {"basis": "unresolved", "note": "no rule for this source"}
        if flags & {"model_generated_reference", "answer_extracted_from_model_completion"}:
            basis = "model_generated"
            out.append(Reason("reference_model_generated", QUARANTINED, "an unverified generated answer establishes nothing"))
        elif "reference_is_majority_vote" in flags:
            basis = "majority_vote"
            out.append(Reason("reference_majority_vote", QUARANTINED, "a vote does not resolve a reference"))
        elif ref["basis"] == "row_field":
            got, why = _row_field(rec, ref)
            basis = "source_validated" if got == "accepted" else "unresolved" if got == "missing" else "not_validated"
            if basis != "source_validated":
                out.append(Reason("reference_reliability_unestablished", PENDING if got == "missing" else QUARANTINED, why))
        elif ref["basis"] == "source_statement":
            basis = "source_validated"
        elif not protected:
            out.append(Reason("reference_reliability_unestablished", PENDING, ref.get("note", "")))

    # prompt length: that of the complete rendered input, measured only with a tokenizer; compliance is established only by the approved one.
    # A question over the budget is never cut or rewritten: it is excluded from generation and still takes part in the deduplication
    prompt: dict = {"measured": MEASURED, "budget_tokens": max_prompt_tokens, "tokens": None, "tokenizer_id": None, "synthetic_tokenizer": None,
                    "compliance": "unverified"}
    if tokenizer is not None and has_text:
        n = tokenizer.count_rendered(question)
        prompt.update(tokens=n, tokenizer_id=tokenizer.tokenizer_id, synthetic_tokenizer=bool(tokenizer.synthetic))
        if max_prompt_tokens is not None and n > max_prompt_tokens:
            prompt["compliance"] = "exceeded_in_synthetic_tokens" if tokenizer.synthetic else "exceeded"
            out.append(Reason("prompt_budget_exceeded", EXCLUDED, f"{n} > {max_prompt_tokens} tokens of the rendered input ({tokenizer.tokenizer_id})"))

    if "upstream_contains_protected_source" in flags:
        notes.append("the upstream source contains a protected benchmark")
    if rec.source_metadata.get("reference_traces"):
        notes.append("published solutions exist upstream; they are never part of a prompt")
    unique: dict[tuple[str, str], Reason] = {}
    for r in out:
        key = (r.code, r.disposition)
        unique[key] = Reason(r.code, r.disposition, "; ".join(dict.fromkeys(
            x for x in (unique[key].detail if key in unique else "", r.detail) if x)))
    reasons = tuple(sorted(unique.values(), key=lambda r: (r.code, r.disposition)))
    return Assessment(
        rec.problem_id, rec.source_dataset, protected, question_digest(question) if has_text else None, has_text,
        "question text present" if has_text else "no question text: kept for provenance, nothing to compare",
        strongest(r.disposition for r in reasons), reasons, origin, basis, fmt, context.status, prompt, len(question),
        rec.topic[0] if rec.topic else None, rec.difficulty, tuple(notes))


def strongest(found: Iterable[str]) -> str:
    found = set(found)
    return next((d for d in (EXCLUDED, QUARANTINED, PENDING) if d in found), ELIGIBLE)


# -- reports --------------------------------------------------------------------------------------------------------------


def _counts(values: Iterable[Any]) -> dict:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def _spread(values: Sequence[float]) -> Optional[dict]:
    if not values:
        return None
    s = sorted(values)
    return {"n": len(s), "min": s[0], "median": (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2, "max": s[-1],
            "mean": sum(s) / len(s)}


def summarize(rows: Sequence[Assessment]) -> dict:
    """Counts of records. ``reasons`` counts a record under each of its reasons, so those numbers may add up to more than
    the excluded records; ``reason_combinations`` counts every record once and adds up exactly."""
    known = [r for r in rows if r.prompt["tokens"] is not None]
    dispositions = {d: sum(r.disposition == d for r in rows) for d in DISPOSITIONS}
    combos = _counts("+".join(sorted(r.codes)) or "none" for r in rows)
    pairs: dict[str, int] = {}
    for r in rows:
        codes = sorted(r.codes)
        for i, a in enumerate(codes):
            for b in codes[i + 1:]:
                pairs[f"{a} & {b}"] = pairs.get(f"{a} & {b}", 0) + 1
    return {
        "records": len(rows), "participating": sum(r.participates for r in rows), "dispositions": dispositions,
        "records_with_a_reason": sum(bool(r.reasons) for r in rows),
        "reasons": _counts(c for r in rows for c in r.codes), "reason_combinations": combos,
        "reason_intersections": dict(sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))),
        "missing": {"question": sum(not r.participates for r in rows), "topic": sum(r.topic is None for r in rows),
                    "difficulty": sum(r.difficulty is None for r in rows),
                    "reference": sum(r.reference_basis == "missing" for r in rows),
                    "origin": sum(r.origin == "unresolved" for r in rows)},
        "origin": _counts(r.origin for r in rows), "reference_basis": _counts(r.reference_basis for r in rows),
        "answer_formats": _counts(r.answer_format or "none" for r in rows),
        "answer_formats_pending_validation": {f: {
            "records": sum(r.answer_format == f for r in rows),
            "eligible_but_for_the_format": sum(r.answer_format == f and r.codes == {"answer_format_not_validated"} for r in rows)}
            for f in VALIDATION_PENDING},
        "topics": _counts(r.topic for r in rows if r.topic is not None),
        "difficulty": _spread([r.difficulty for r in rows if r.difficulty is not None]),
        "characters": _spread([r.characters for r in rows if r.participates]),
        "prompt_tokens": {"measured": len(known), "values": _spread([r.prompt["tokens"] for r in known]),
                          "synthetic_tokenizer": any(r.prompt["synthetic_tokenizer"] for r in known) if known else None,
                          "real_budget_compliance": "unverified"},
    }


def eligibility_report(rows: Sequence[Assessment]) -> dict:
    discovery = [r for r in rows if not r.protected]
    return {"version": ELIGIBILITY_VERSION,
            "sources": {d: summarize([r for r in rows if r.dataset_id == d]) for d in sorted({r.dataset_id for r in rows})},
            "discovery_total": summarize(discovery),
            "note": "difficulty values keep the scale of their source and are not comparable between sources; "
                    "'eligible' covers what can be judged from one record and is final for none: relationships, "
                    "admission and the real prompt length stay open"}


def suitable_wording(a: Assessment) -> int:
    """Rank of a member's wording (lower is better): 0 no objection to task or wording, 1 no steering instruction or hint and
    complete context, 2 no steering instruction or hint, 3 anything else."""
    if not a.participates or a.codes & INSTRUCTION_REASONS:
        return 3
    if not a.codes & WORDING_REASONS and a.context_status == "complete":
        return 0 if a.origin != "synthetic" else 1
    return 1 if a.context_status == "complete" and "missing_context" not in a.codes else 2
