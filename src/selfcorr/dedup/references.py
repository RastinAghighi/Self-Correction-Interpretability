"""Reference-answer comparison for canonical questions (M2.4; D-136, D-057..D-060).

Agreement between claims is established only within the verifier's established capabilities:

* both answers were parsed by Math-Verify at preparation time (``AnswerCheck.status == "parsed"``) -> symmetric
  Math-Verify equivalence (Math-Verify is asymmetric, so both directions must agree): ``equivalent`` when both hold,
  ``different`` when both fail, otherwise ``unsupported``;
* anything else - multiple-choice letters (option order may differ between sources), proof-only problems, disjunctive
  or multiple-candidate answers, task scorers, unit tests, unparseable answers, timeouts - is ``unsupported``.

``unsupported`` is never evidence that a reference is wrong; the canonical question stays pending review until an
independent resolution (:class:`~selfcorr.contracts.pool.ReferenceResolution`) is recorded. No LLM judge is used.
"""

from __future__ import annotations

from typing import Mapping, Optional

from ..data.answers import AnswerVerifier, math_verify_version


class MathVerifyComparator:
    def __init__(self, verifier: AnswerVerifier):
        self.verifier = verifier
        self.method_id = f"{math_verify_version() or 'math-verify'} symmetric equivalence of parsed references"

    def compare(self, a: tuple[str, Optional[str]], b: tuple[str, Optional[str]]) -> str:
        (ra, sa), (rb, sb) = a, b
        if sa != "parsed" or sb != "parsed":
            return "unsupported"
        ab, ba = self.verifier.equivalent(ra, rb), self.verifier.equivalent(rb, ra)
        if ab is True and ba is True:
            return "equivalent"
        if ab is False and ba is False:
            return "different"
        return "unsupported"


class ScriptedComparator:
    """Test-only comparator: outcomes keyed by the unordered pair of raw answers (default ``unsupported``)."""

    method_id = "scripted-reference-comparator"

    def __init__(self, outcomes: Mapping[frozenset, str]):
        self.outcomes = {frozenset(k): v for k, v in outcomes.items()}

    def compare(self, a: tuple[str, Optional[str]], b: tuple[str, Optional[str]]) -> str:
        return self.outcomes.get(frozenset((a[0], b[0])), "unsupported")
