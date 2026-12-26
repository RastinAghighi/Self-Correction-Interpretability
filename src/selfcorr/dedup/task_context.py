"""Task-defining context for automatic exact identity (M2.1, D1 / D-177).

Byte-identical *displayed* question text is not enough to call two records the same mathematical task: the task can
depend on information an adapter keeps outside the question string (LEMMA's ``input`` field, HumanEval+'s hidden
tests and entry point, a Reasoning Gym task family) or on information no adapter has (a diagram, an image, a preceding
passage, answer options that are not inline). Automatic identity is therefore granted only when

1. the complete task-defining representation is identical (``task_sha256`` = hash of the question text plus every
   context field the adapter preserves for that purpose), and
2. both records are classified ``complete``: the adapter is audited as preserving all task-defining context and the
   record shows no sign of depending on absent context.

Otherwise identical text is only *candidate* evidence (``identical_text``) that needs the relationship verifier.
Classification is deliberately conservative and pattern-based: a false "incomplete" only costs one verification; a
false "complete" would merge different tasks. Nothing here reconstructs missing diagrams, options or passages, and
nothing normalizes text. Reference answers play no role: identical complete tasks with different answers are one
canonical question whose references are quarantined (D-136).

Audit basis (local adapter code and dataset configs; upstream content not re-verified, see the M2 report §E):

=========================  ====================================  ==========================================
adapter                    context outside the question string   identity representation
=========================  ====================================  ==========================================
hf_qa, hf_gsm8k,           none mapped                           question text (+ inline-option check for
hf_s1_metadata,                                                  choice answers, external-reference check)
hf_deepscaler_csv,
hf_openmathreasoning
hf_alpaca_prompt_completion  none (the whole Instruction section  question text
                           incl. any ``### Input`` is kept)
hf_lemma_instruction       ``input`` (retained metadata)          question text + ``input``
evalplus_humaneval         ``entry_point``, hidden ``test``      prompt + entry point + test digest
                           (only its sha256 is kept)
reasoning_gym              task family (scorer selection)        question text + task family
=========================  ====================================  ==========================================
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

TASK_CONTEXT_VERSION = "task-context-v2"   # v2 (GD-I1): image placeholders count as absent context

# adapter -> source_metadata keys that define the task in addition to the question text
CONTEXT_FIELDS: dict[str, tuple[str, ...]] = {
    "hf_qa": (), "hf_gsm8k": (), "hf_s1_metadata": (), "hf_deepscaler_csv": (), "hf_openmathreasoning": (),
    "hf_alpaca_prompt_completion": (),
    "hf_lemma_instruction": ("input",),
    "evalplus_humaneval": ("entry_point", "test_sha256"),
    "reasoning_gym": ("task_family",),
}
# Phrases that point at information a text-only record does not carry. Inline Asymptote/TikZ code counts as present.
_EXTERNAL = [
    ("figure_or_diagram", re.compile(r"\b(?:in|from|see|shown in|according to|refer to) (?:the|this|a) "
                                     r"(?:figure|diagram|picture|image|graph|drawing|illustration)\b"
                                     r"|\b(?:figure|diagram|picture|image|drawing) (?:below|above|shown|provided)\b"
                                     r"|\bas shown\b", re.IGNORECASE)),
    ("passage_or_table", re.compile(r"\b(?:the|this) (?:passage|article|text|excerpt|table) (?:above|below)\b"
                                    r"|\b(?:read|based on) the (?:passage|article|excerpt)\b", re.IGNORECASE)),
    ("previous_item", re.compile(r"\b(?:previous|preceding|prior|last) (?:problem|question|part|exercise)\b"
                                 r"|\bpart \(?[a-d]\)? above\b", re.IGNORECASE)),
]
# An image placeholder or link in the text: the picture itself is never part of the record. Inline drawing code elsewhere in
# the question does not supply it.
IMAGE_PLACEHOLDER = re.compile(r"!\[[^\]]*\]\([^)]*\)|<\s*(?:image|img)\b[^>]*>|\[\s*(?:image|figure|diagram)\s*\]"
                               r"|\\includegraphics", re.IGNORECASE)
_INLINE_DRAWING = re.compile(r"\[asy\]|\\begin\{tikzpicture\}", re.IGNORECASE)
_OPTION_MARKERS = re.compile(r"(?:^|[\s(\[])\(?[A-Ea-e][).:]\s|\([A-Ea-e]\)|\\textbf\{\(?[A-E]\)?", re.MULTILINE)


@dataclass(frozen=True)
class TaskContext:
    task_sha256: str
    status: str                     # complete | incomplete | unknown
    reasons: tuple[str, ...] = ()
    version: str = TASK_CONTEXT_VERSION

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    def to_dict(self) -> dict:
        return {"task_sha256": self.task_sha256, "status": self.status, "reasons": list(self.reasons),
                "version": self.version}


def assess(question: str, *, adapter: Optional[str], answer_kind: Optional[str] = None,
           metadata: Optional[Mapping[str, Any]] = None) -> TaskContext:
    """Task identity and context completeness of one standardized record."""
    metadata = metadata or {}
    reasons: list[str] = []
    fields = CONTEXT_FIELDS.get(adapter or "")
    if fields is None:
        reasons.append(f"adapter {adapter!r} not audited for task-defining context")
        fields = ()
    context = {f: metadata.get(f) for f in fields}
    if adapter == "reasoning_gym" and context.get("task_family") is None:
        context["task_family"] = metadata.get("task_family")
    for f, v in context.items():
        if v is None:
            reasons.append(f"task-defining field {f!r} absent")
    if not _INLINE_DRAWING.search(question):
        for label, rx in _EXTERNAL:
            if rx.search(question):
                reasons.append(f"refers to external context ({label})")
    if IMAGE_PLACEHOLDER.search(question):
        reasons.append("refers to external context (image_placeholder)")
    if answer_kind == "choice" and len(_OPTION_MARKERS.findall(question)) < 2:
        reasons.append("multiple-choice answer without inline answer options")
    payload = json.dumps({"v": TASK_CONTEXT_VERSION, "question": question, "context": context},
                         sort_keys=True, ensure_ascii=False)
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    status = "unknown" if any("not audited" in r for r in reasons) else ("incomplete" if reasons else "complete")
    return TaskContext(sha, status, tuple(reasons))
