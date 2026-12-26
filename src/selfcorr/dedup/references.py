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

from typing import Any, Mapping, Optional

from ..data.answers import AnswerVerifier, math_verify_version
from ..storage.ids import content_digest


def describes_itself(obj: Any, *methods: str, on_object: bool = True) -> bool:
    """Whether ``obj.spec()`` can speak for ``methods``: a class that replaces one of them, or an object that carries its own, needs
    its own ``spec``; an inherited one describes something else. Without ``on_object`` only the classes are looked at."""
    order = type(obj).__mro__
    where = lambda name: next((i for i, c in enumerate(order) if name in vars(c)), None)  # noqa: E731
    spec = where("spec")
    mine = {"spec", *methods} & set(vars(obj)) if on_object else set()
    return spec is not None and not mine and all((at := where(m)) is not None and spec <= at for m in methods)


def comparator_identity(comparator: Any) -> Optional[dict]:
    """What decides the outcomes of a comparator, or ``None`` if that cannot be said. The name of its method alone identifies nothing (GD-I1.1)."""
    if not describes_itself(comparator, "compare"):
        return None
    try:
        spec = comparator.spec()
        return None if spec is None else {"class": f"{type(comparator).__module__}.{type(comparator).__qualname__}", **spec,
                                          "sha256": content_digest(spec)}
    except (AttributeError, TypeError, ValueError):
        return None


class MathVerifyComparator:
    def __init__(self, verifier: AnswerVerifier):
        self.verifier = verifier
        self.method_id = f"{math_verify_version() or 'math-verify'} symmetric equivalence of parsed references"

    def spec(self) -> Optional[dict]:
        if not describes_itself(self.verifier, "equivalent", "_ask", "_start"):
            return None
        return {"method": self.method_id, "rule": "both directions agree; only parsed references are compared (v1)", "verifier": self.verifier.spec()}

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
    default = "unsupported"

    def __init__(self, outcomes: Mapping[frozenset, str]):
        self.outcomes = {frozenset(k): v for k, v in outcomes.items()}

    def spec(self) -> dict:
        return {"method": self.method_id, "entries": len(self.outcomes), "default": self.default,
                "outcomes_sha256": content_digest(sorted([sorted(k), v] for k, v in self.outcomes.items()))}

    def compare(self, a: tuple[str, Optional[str]], b: tuple[str, Optional[str]]) -> str:
        return self.outcomes.get(frozenset((a[0], b[0])), self.default)
