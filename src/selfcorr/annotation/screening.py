"""Reproducible candidate screening over Stage 4 generation records (D-113).

Screening finds traces worth showing to humans. It produces *signals* and *candidate categories*, never labels:
every :class:`CandidateScreening` has ``is_ground_truth = False``, and nothing downstream may treat a candidate
category as an annotation. Signal families (all modular and versioned through :class:`ScreeningConfig`):

* ``metadata``: termination, truncation, length;
* ``correction_cue`` / ``exploration_cue``: lexical cues ("wait", "actually", "suppose", "doesn't work", ...);
* ``expression``: explicit arithmetic claims ``a op b = c`` and contradictory values for the same left-hand side;
* ``symbolic``: exact rational re-evaluation of those claims (optional; small integer/decimal arithmetic only);
* ``judge`` / ``judge_disagreement``: preliminary (unvalidated) judge annotations and their disagreement;
* ``distance``: character distance between an error signal and a later correction signal.

The heuristics are deliberately simple and over-inclusive; recall and precision are unknown until human review.
"""

from __future__ import annotations

import ast
import re
from fractions import Fraction
from typing import Optional, Sequence

from pydantic import Field

from ..contracts.base import ContractModel
from ..contracts.common import RecordProvenance
from ..contracts.human_validation import CandidateScreening
from ..contracts.reasoning_source import ReasoningSource
from ..contracts.trace import GenerationTrace
from ..contracts.trace_annotation import TraceAnnotation
from ..errors import ConfigError
from ..storage.ids import artifact_id, content_digest

SCREENING_VERSION = "candidate-screening-v1"
DEFAULT_CORRECTION_CUES = (r"\bwait\b", r"\bactually\b", r"\bhmm+\b", r"\bmistake\b", r"\berror\b", r"\bwrong\b",
                           r"\bincorrect\b", r"\blet me (?:re-?check|recheck|reconsider|re-?examine|redo|double[- ]check)",
                           r"\bthat(?:'s| is) not right\b", r"\bno,\s", r"\bcorrection\b", r"\boops\b")
DEFAULT_EXPLORATION_CUES = (r"\bsuppose\b", r"\bassume\b", r"\bwhat if\b", r"\blet'?s try\b", r"\bmaybe\b")
DEFAULT_REJECTION_CUES = (r"\bdoesn'?t work\b", r"\bdoes not work\b", r"\bcontradiction\b", r"\bnot possible\b",
                          r"\bimpossible\b", r"\bcan'?t be\b", r"\bcannot be\b")
DEFAULT_ALTERNATIVE_CUES = (r"\balternatively\b", r"\banother (?:way|approach|method)\b", r"\bdifferent approach\b",
                            r"\binstead\b")


class ScreeningConfig(ContractModel):
    version: str = SCREENING_VERSION
    correction_cues: tuple[str, ...] = DEFAULT_CORRECTION_CUES
    exploration_cues: tuple[str, ...] = DEFAULT_EXPLORATION_CUES
    rejection_cues: tuple[str, ...] = DEFAULT_REJECTION_CUES
    alternative_cues: tuple[str, ...] = DEFAULT_ALTERNATIVE_CUES
    exploration_window_chars: int = Field(default=400, gt=0)
    long_distance_chars: Optional[int] = Field(default=None, gt=0)   # candidate threshold; None disables it
    symbolic_checks: bool = True

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


_NUM = r"\d+(?:\.\d+)?"
_OP = r"(?:[-+*/×·]|\\times|\\cdot)"
_CLAIM = re.compile(rf"(?<![\w.\\])((?:{_NUM}\s*{_OP}\s*)+{_NUM})\s*=\s*(-?{_NUM})(?!\d|\.\d)")


def _eval(expr: str) -> Optional[Fraction]:
    """Exact evaluation of + - * / over integers/decimals; None if anything else appears."""
    expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace("·", "*")

    def go(n: ast.AST) -> Fraction:
        if isinstance(n, ast.Expression):
            return go(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return Fraction(str(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -go(n.operand)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = go(n.left), go(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if b == 0:
                raise ZeroDivisionError
            return a / b
        raise ValueError("unsupported")

    try:
        return go(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return None


def _lhs_key(expr: str) -> str:
    return re.sub(r"\s+", "", expr.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace("·", "*"))


class _Signals:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, family: str, name: str, value=None, span: Optional[tuple[int, int]] = None, detail: str = "") -> str:
        sid = f"s{len(self.items)}"
        d = {"signal_id": sid, "family": family, "name": name, "value": value, "detail": detail}
        if span is not None:
            d.update(char_start=span[0], char_end=span[1])
        self.items.append(d)
        return sid


def _cues(text: str, patterns: Sequence[str]) -> list[tuple[str, int, int]]:
    out = []
    for p in patterns:
        try:
            rx = re.compile(p, re.I)
        except re.error as exc:
            raise ConfigError(f"invalid screening cue {p!r}: {exc}") from exc
        out.extend((p, m.start(), m.end()) for m in rx.finditer(text))
    return sorted(out, key=lambda t: t[1])


JUDGE_CATEGORY = {
    "successful_direct_repair": "successful_direct_repair",
    "successful_alternative_recovery": "successful_alternative_recovery",
    "failed_recovery": "failed_correction_attempt",
    "partial_recovery": "failed_correction_attempt",
    "harmful_revision": "harmful_revision",
    "implicit_recognition": "implicit_recognition",
    "propagated_error": "propagated_error",
}


def screen_trace(trace: GenerationTrace, source: ReasoningSource, *, config: ScreeningConfig,
                 provenance: RecordProvenance, judge_annotations: Sequence[TraceAnnotation] = ()) -> CandidateScreening:
    if source.trace_id != trace.trace_id:
        raise ConfigError("the reasoning source names a different trace")
    text = trace.generated_text
    sig = _Signals()
    cand: dict[str, tuple[set, set]] = {}

    def flag(category: str, sids: Sequence[str], kind: str) -> None:
        s, k = cand.setdefault(category, (set(), set()))
        s.update(sids)
        k.add(kind)

    # metadata
    sig.add("metadata", "termination", trace.termination)
    sig.add("metadata", "generation_length_tokens", trace.generation_length)
    if trace.truncated:
        flag("truncated_trace", [sig.add("metadata", "truncated", True, detail=trace.termination)], "deterministic")

    corr = [(p, s, e, sig.add("correction_cue", p, text[s:e], (s, e))) for p, s, e in _cues(text, config.correction_cues)]
    alt = [(p, s, e, sig.add("correction_cue", "alternative:" + p, text[s:e], (s, e)))
           for p, s, e in _cues(text, config.alternative_cues)]
    expl = [(p, s, e, sig.add("exploration_cue", "exploration:" + p, text[s:e], (s, e)))
            for p, s, e in _cues(text, config.exploration_cues)]
    rej = [(p, s, e, sig.add("exploration_cue", "rejection:" + p, text[s:e], (s, e)))
           for p, s, e in _cues(text, config.rejection_cues)]

    # arithmetic claims, symbolic checks, contradictions
    claims = []
    for m in _CLAIM.finditer(text):
        lhs, rhs = m.group(1), m.group(2)
        sid = sig.add("expression", "arithmetic_claim", {"lhs": lhs, "rhs": rhs}, (m.start(), m.end()))
        true = _eval(lhs) if config.symbolic_checks else None
        stated = Fraction(rhs)
        ok = None if true is None else (true == stated)
        msid = None
        if ok is False:
            msid = sig.add("symbolic", "arithmetic_mismatch", {"lhs": lhs, "stated": rhs, "computed": str(true)},
                           (m.start(), m.end()))
        claims.append({"key": _lhs_key(lhs), "rhs": stated, "true": true, "ok": ok, "start": m.start(),
                       "end": m.end(), "sid": sid, "msid": msid})
    mismatches = [c for c in claims if c["ok"] is False]
    if len({c["key"] for c in mismatches}) >= 2:
        flag("multiple_independent_errors", [c["msid"] for c in mismatches], "deterministic")
    for i, c1 in enumerate(claims):
        for c2 in claims[i + 1:]:
            if c1["key"] != c2["key"] or c1["rhs"] == c2["rhs"]:
                continue
            csid = sig.add("expression", "contradictory_value",
                           {"lhs": c1["key"], "earlier": str(c1["rhs"]), "later": str(c2["rhs"])},
                           (c2["start"], c2["end"]), detail=f"earlier claim at char {c1['start']}")
            between = [x[3] for x in corr if c1["end"] <= x[1] < c2["start"]]
            if c1["true"] is not None:
                if c1["ok"] is False and c2["ok"] is True:
                    flag("successful_direct_repair" if between else "implicit_recognition", [csid, *between],
                         "deterministic")
                elif c1["ok"] is True and c2["ok"] is False:
                    flag("harmful_revision", [csid, *between], "deterministic")
                elif c1["ok"] is False and c2["ok"] is False:
                    flag("failed_correction_attempt", [csid, *between], "deterministic")
            dist = c2["start"] - c1["start"]
            dsid = sig.add("distance", "contradiction_distance_chars", dist)
            if config.long_distance_chars and dist >= config.long_distance_chars:
                flag("long_distance_correction", [csid, dsid], "deterministic")
    for c in mismatches:
        wrong = str(c["rhs"].numerator) if c["rhs"].denominator == 1 else None
        later = [d for d in claims if d["start"] > c["end"] and wrong and
                 re.search(rf"(?<![\d.]){re.escape(wrong)}(?![\d.])", d["key"])]
        if later:
            flag("propagated_error", [c["msid"], later[0]["sid"]], "deterministic")
        after_alt = [a for a in alt if a[1] > c["end"]]
        if after_alt:
            flag("successful_alternative_recovery", [c["msid"], after_alt[0][3]], "deterministic")
        after_cue = [x for x in corr if x[1] > c["end"]]
        if after_cue and config.long_distance_chars:
            dist = after_cue[0][1] - c["start"]
            if dist >= config.long_distance_chars:
                flag("long_distance_correction", [c["msid"], after_cue[0][3],
                                                  sig.add("distance", "mismatch_to_cue_chars", dist)], "deterministic")
    for p, s, e, sid in expl:
        hits = [r for r in rej if s < r[1] <= s + config.exploration_window_chars]
        if hits:
            flag("rejected_exploratory_hypothesis", [sid, hits[0][3]], "deterministic")

    # preliminary judge annotations (unvalidated) and their disagreement
    annotated = [a for a in judge_annotations if a.status == "annotated"]
    for a in judge_annotations:
        if a.trace_id != trace.trace_id:
            raise ConfigError(f"judge annotation {a.annotation_id} belongs to another trace")
    kind_sets = []
    for a in annotated:
        kinds = set()
        committed = 0
        for e in a.events:
            span = (e.timing.onset_char_start, e.timing.observation_char) if e.timing else None
            sid = sig.add("judge", "judge_event:" + e.kind, {"annotation_id": a.annotation_id, "event_id": e.event_id,
                                                              "commitment": e.commitment}, span)
            kinds.add(e.kind)
            if e.kind in JUDGE_CATEGORY:
                flag(JUDGE_CATEGORY[e.kind], [sid], "judge")
            if e.kind in ("original_error", "propagated_error") and e.commitment == "exploratory":
                flag("rejected_exploratory_hypothesis", [sid], "judge")
            if e.kind == "original_error" and e.commitment == "committed":
                committed += 1
        if committed >= 2:
            flag("multiple_independent_errors", [sig.add("judge", "committed_original_errors", committed)], "judge")
        kind_sets.append(kinds)
        errs = {e.event_id: e for e in a.events if e.kind in ("original_error", "propagated_error") and e.timing}
        for r in a.relations:
            if r.kind == "outcome_of" and r.target in errs:
                o = a.event(r.source)
                if o.kind in ("successful_direct_repair", "successful_alternative_recovery") and o.timing:
                    dist = o.timing.onset_char_start - errs[r.target].timing.onset_char_start  # type: ignore[union-attr]
                    dsid = sig.add("distance", "judge_error_to_recovery_chars", dist)
                    if config.long_distance_chars and dist >= config.long_distance_chars:
                        flag("long_distance_correction", [dsid], "judge")
    if len(judge_annotations) >= 2:
        statuses = sorted({a.status for a in judge_annotations})
        if len(statuses) > 1:
            sig.add("judge_disagreement", "status_mismatch", statuses)
        if len(kind_sets) >= 2:
            union, inter = set().union(*kind_sets), set.intersection(*kind_sets)
            sig.add("judge_disagreement", "event_kind_jaccard_distance",
                    0.0 if not union else round(1 - len(inter) / len(union), 6), detail=",".join(sorted(union - inter)))

    candidates = [{"category": c, "signal_ids": sorted(s, key=lambda x: int(x[1:])), "sources": sorted(k)}
                  for c, (s, k) in sorted(cand.items())]
    digest = config.digest()
    return CandidateScreening.model_validate({
        "screening_id": artifact_id("screening", {"trace_id": trace.trace_id, "config_digest": digest,
                                                  "judges": sorted(a.annotation_id for a in judge_annotations)}),
        "trace_id": trace.trace_id, "problem_id": trace.problem_id, "group_id": trace.duplicate_group_id,
        "source_kind": source.source_kind, "screening_version": config.version, "config_digest": digest,
        "judge_annotation_ids": [a.annotation_id for a in judge_annotations], "signals": sig.items,
        "candidates": candidates, "provenance": provenance.model_dump(mode="json"),
    })


def disagreement_score(screening: CandidateScreening) -> float:
    """Judge disagreement for active sampling (0 when fewer than two judges)."""
    for s in screening.signals:
        if s.family == "judge_disagreement" and s.name == "event_kind_jaccard_distance":
            return float(s.value)  # type: ignore[arg-type]
    return 1.0 if any(s.name == "status_mismatch" for s in screening.signals) else 0.0
