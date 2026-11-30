"""Step-verifier output adapters and the verifier/annotation cross-check (D-124).

Parsers turn the audited upstream output formats into :class:`StepVerdicts` over *our* numbered segments (the
segments are given to the verifier as its steps). They never invent labels:

* ProcessBench-style critique: the last ``\\boxed{k}`` is the earliest wrong step (``-1`` = none). Steps before
  ``k`` are ``valid``, ``k`` is ``invalid``, later steps are ``unlabelled``.
* GenPRM: one call per step, ``\\boxed{Yes}`` (correct) / ``\\boxed{No}``; an optional score (P(Yes)) is passed
  through from the backend's log-probabilities.
* ThinkPRM: ``Step N: ... \\boxed{correct|incorrect}`` in one critique. Steps without a verdict stay
  ``unlabelled``: the upstream padding with ``incorrect`` is deliberately not reproduced.
* Step scores (SPARE-PRM and others): scores only; without a reviewed threshold no binary label is derived.

:func:`cross_check` compares verdicts with an annotation's validity events and returns flags for the escalation
policy. It never creates or deletes annotation events.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Optional, Sequence

from pydantic import Field

from ...contracts.base import ContractModel

PARSER_VERSION = "step-verifier-parsers-v1"


class StepVerdict(ContractModel):
    segment_id: int = Field(ge=0)
    label: Literal["valid", "invalid", "unlabelled"]
    score: Optional[float] = None
    critique: Optional[str] = None


class StepVerdicts(ContractModel):
    judge_id: str
    output_kind: Literal["binary_validity", "step_scores"]
    verdicts: list[StepVerdict]
    earliest_error: Optional[int] = None          # None = not reported; -1 = no error reported
    raw_sha256: Optional[str] = None
    parser_version: str = PARSER_VERSION
    limitations: list[str] = []


class VerifierParseError(ValueError):
    pass


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_processbench_critique(text: str, n_steps: int, judge_id: str = "processbench-critic") -> StepVerdicts:
    boxes = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    if not boxes:
        raise VerifierParseError("no \\boxed{index} in the critique")
    k = int(boxes[-1])
    if not -1 <= k < n_steps:
        raise VerifierParseError(f"earliest-error index {k} outside -1..{n_steps - 1}")
    labels = ["valid"] * n_steps if k == -1 else ["valid"] * k + ["invalid"] + ["unlabelled"] * (n_steps - k - 1)
    return StepVerdicts(judge_id=judge_id, output_kind="binary_validity", earliest_error=k, raw_sha256=_sha(text),
                        verdicts=[StepVerdict(segment_id=i, label=lab) for i, lab in enumerate(labels)],
                        limitations=["earliest error only: later steps unlabelled; no recovery information"])


def parse_genprm_steps(outputs: Sequence[str], scores: Optional[Sequence[Optional[float]]] = None,
                       judge_id: str = "genprm") -> StepVerdicts:
    verdicts = []
    for i, out in enumerate(outputs):
        m = re.findall(r"\\boxed\{\s*(Yes|No)\s*\}", out, flags=re.IGNORECASE)
        label = "unlabelled" if not m else ("valid" if m[-1].lower() == "yes" else "invalid")
        verdicts.append(StepVerdict(segment_id=i, label=label, score=None if scores is None else scores[i],
                                    critique=out))
    first = next((v.segment_id for v in verdicts if v.label == "invalid"), None)
    return StepVerdicts(judge_id=judge_id, output_kind="binary_validity", verdicts=verdicts,
                        earliest_error=first if first is not None else (-1 if all(v.label == "valid" for v in verdicts) else None),
                        raw_sha256=_sha("\n\x00".join(outputs)),
                        limitations=["per-step correctness only; no original/propagated distinction"])


_THINK = re.compile(r"Step\s+(\d+)\s*:(.*?)\\boxed\{\s*(correct|incorrect)\s*\}", re.S | re.I)


def parse_thinkprm(text: str, n_steps: int, prefix_score: Optional[float] = None,
                   judge_id: str = "thinkprm") -> StepVerdicts:
    found: dict[int, tuple[str, str]] = {}
    for m in _THINK.finditer(text):
        idx = int(m.group(1)) - 1                  # ThinkPRM numbers steps from 1
        if 0 <= idx < n_steps and idx not in found:
            found[idx] = ("valid" if m.group(3).lower() == "correct" else "invalid", m.group(2).strip())
    if not found:
        raise VerifierParseError("no 'Step N: ... \\boxed{correct|incorrect}' verdicts")
    verdicts = [StepVerdict(segment_id=i, label=found.get(i, ("unlabelled", None))[0],
                            critique=found.get(i, (None, None))[1]) for i in range(n_steps)]
    first = next((v.segment_id for v in verdicts if v.label == "invalid"), None)
    lim = ["steps without a verdict stay unlabelled (upstream pads them as incorrect; not reproduced)"]
    if prefix_score is not None:
        lim.append(f"prefix score {prefix_score} is not a per-step label")
    return StepVerdicts(judge_id=judge_id, output_kind="binary_validity", verdicts=verdicts,
                        earliest_error=first if first is not None else (-1 if len(found) == n_steps else None),
                        raw_sha256=_sha(text), limitations=lim)


def from_step_scores(scores: Sequence[Optional[float]], judge_id: str, *, threshold: Optional[float] = None) -> StepVerdicts:
    verdicts = []
    for i, s in enumerate(scores):
        label = "unlabelled" if s is None or threshold is None else ("valid" if s >= threshold else "invalid")
        verdicts.append(StepVerdict(segment_id=i, label=label, score=s))
    return StepVerdicts(judge_id=judge_id, output_kind="step_scores", verdicts=verdicts,
                        limitations=["no reviewed threshold: scores only, no binary labels"] if threshold is None
                        else [f"labels from threshold {threshold} (must be selected on development data)"])


def cross_check(verdicts: StepVerdicts, annotation) -> list[str]:
    """Flags where a verifier and an annotation's committed validity events disagree, per segment."""
    n = len(annotation.segmentation.segments)
    if len(verdicts.verdicts) != n:
        raise VerifierParseError(f"verifier judged {len(verdicts.verdicts)} steps; the annotation has {n} segments")
    err_segments: set[int] = set()
    for e in annotation.events:
        if e.kind in ("original_error", "propagated_error") and e.commitment == "committed":
            err_segments.update(s.segment_id for s in e.evidence)
    flags = []
    for v in verdicts.verdicts:
        if v.label == "invalid" and v.segment_id not in err_segments:
            flags.append(f"verifier_invalid_unannotated:{v.segment_id}")
        if v.label == "valid" and v.segment_id in err_segments:
            flags.append(f"verifier_valid_annotated_error:{v.segment_id}")
    return flags
