"""Annotation judge interfaces: run configuration, request building, structured responses, backends.

Backends are interchangeable behind :class:`AnnotationBackend`:

* :class:`ScriptedJudgeBackend` - deterministic canned responses for offline tests (synthetic only);
* :class:`ManualExchangeBackend` - writes request files for a human operator to run against a frontier model and
  imports the operator's response files (no web-interface automation, no API calls, no spending);
* :class:`ModelInferenceBackend` - the extension point for future local or hosted inference. No concrete
  implementation exists yet: production judge selection is Stage 5B/5C (D-011, D-019, D-094 ff.).

Only the ``full_trace`` strategy is implemented. ``contextual_segmented`` and ``hybrid`` are accepted as
configuration values but refused at request time (:class:`UnsupportedAnnotationConfig`) until a validated design
exists (D-055). Nothing is ever truncated: an over-budget request is reported as ``context_overflow``.

The prompt template below is a *development* template (frontier-assisted prompt development and human-verified
few-shot examples are Stage 5B work); its hash enters every record.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Protocol, Sequence, Union

from pydantic import Field, JsonValue, ValidationError, model_validator

from ..contracts.base import ContractModel
from ..contracts.trace_annotation import EventKind, RelationKind
from ..errors import ConfigError
from ..storage.ids import content_digest
from .segmentation import SegmentationConfig, TextSegment, render_numbered


class UnsupportedAnnotationConfig(ConfigError):
    pass


ReferenceCondition = Literal["reference_free", "answer_guided", "solution_guided"]
Strategy = Literal["full_trace", "contextual_segmented", "hybrid"]
IMPLEMENTED_STRATEGIES = frozenset({"full_trace"})


class JudgeConfig(ContractModel):
    backend_kind: Literal["scripted", "manual_exchange", "local_inference", "hosted_api"]
    model_id: Optional[str] = None
    model_revision: Optional[str] = None
    model_snapshot: Optional[str] = None
    quantization: Optional[str] = None
    precision: Optional[str] = None
    serving_backend: Optional[str] = None
    context_window_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    decoding: dict[str, JsonValue] = {}
    token_counting: Literal["judge_tokenizer", "utf8_bytes_upper_bound"]


class AnnotationRunConfig(ContractModel):
    rubric_version: str = Field(min_length=1)
    prompt_template_id: str = Field(min_length=1)
    reference_condition: ReferenceCondition
    strategy: Strategy
    segmentation: SegmentationConfig = SegmentationConfig()
    max_attempts: int = Field(ge=1, le=10)
    judge: JudgeConfig

    @model_validator(mode="after")
    def _check(self) -> "AnnotationRunConfig":
        if self.prompt_template_id not in PROMPT_TEMPLATES:
            raise ValueError(f"unknown prompt template {self.prompt_template_id!r}; known {sorted(PROMPT_TEMPLATES)}")
        return self

    def digest(self) -> str:
        return content_digest({"config": self.model_dump(mode="json"),
                               "template_sha256": template_sha256(self.prompt_template_id)})

    def require_implemented(self) -> None:
        if self.strategy not in IMPLEMENTED_STRATEGIES:
            raise UnsupportedAnnotationConfig(
                f"annotation strategy {self.strategy!r} is an experimental configuration without a validated "
                "implementation (D-055); only 'full_trace' runs in Stage 5A")


@dataclass(frozen=True)
class ReferenceMaterial:
    answer: Optional[str] = None
    answer_source: Optional[str] = None
    solution: Optional[str] = None
    solution_source: Optional[str] = None
    reliability: Literal["verified", "unverified", "model_generated", "unknown"] = "unknown"


class MissingReference(ConfigError):
    pass


def select_reference(condition: str, ref: Optional[ReferenceMaterial]) -> dict:
    """Material actually shown to the judge. A condition that needs missing material raises (never downgraded)."""
    ref = ref or ReferenceMaterial()
    if condition == "reference_free":
        return {"answer": None, "solution": None, "answer_source": None, "solution_source": None,
                "reliability": "not_applicable"}
    if condition == "answer_guided":
        if not ref.answer or not ref.answer_source:
            raise MissingReference("answer_guided annotation needs a reference answer with its source")
        return {"answer": ref.answer, "solution": None, "answer_source": ref.answer_source,
                "solution_source": None, "reliability": ref.reliability}
    if not ref.solution or not ref.solution_source:
        raise MissingReference("solution_guided annotation needs a reference solution with its source")
    answer = ref.answer if ref.answer and ref.answer_source else None
    return {"answer": answer, "solution": ref.solution, "answer_source": ref.answer_source if answer else None,
            "solution_source": ref.solution_source, "reliability": ref.reliability}


# ------------------------------------------------------------------------------------------------- prompt

PROMPT_TEMPLATES: dict[str, str] = {
    "selfcorr-annotation-dev-v1": """You annotate a model's reasoning trace for a research study of self-correction.
The trace is split into numbered segments <segment id="N">...</segment>. The numbering is only a view; quote the
text exactly as it appears inside the segment tags.

Annotate three independent dimensions:
1. Mathematical validity: original_error (a new mistake; it may also depend on earlier errors),
   propagated_error (only inherits an earlier error), uncertain_validity. Give each a commitment: "committed"
   (asserted and used) or "exploratory" (a hypothesis that is tried or rejected). Rejected hypotheses are not
   committed errors.
2. Reasoning behaviour (may overlap): exploration, explicit_recognition, implicit_recognition (only when evidenced
   by a revision), error_suspicion, false_recognition (claims an error where there is none), reconsideration,
   correction_attempt, verification (routine checking). Describe only what the text shows; never claim awareness.
3. Outcome per error: successful_direct_repair, successful_alternative_recovery, partial_recovery,
   failed_recovery, harmful_revision (valid content revised into an error), unresolved_error, censored (the trace
   ends before resolution), uncertain, not_applicable. Every committed error needs at least one outcome.
   Several attempts on the same error each get their own outcome. Do not judge the final answer here.
{reference_block}
Link events with relations: depends_on, recognizes, suspects, evidenced_by, attempts_repair, outcome_of,
realized_by, introduces, reconsiders, verifies.

Evidence: for every quote give the segment number, the exact quoted text, and the zero-based occurrence when the
quote appears more than once in that segment. Never give character offsets. Optional "onset_from" marks the
earliest place an event may have begun when its onset is uncertain; optional "confirmed_by" is the index of the
evidence item that confirms the event (default 0).

If you cannot annotate reliably, abstain. Respond with one JSON object only:
{{"rubric_version": "{rubric_version}", "abstain": null | {{"reason": "..."}},
  "events": [{{"id": "e1", "kind": "...", "commitment": "committed|exploratory|uncertain|null",
              "evidence": [{{"segment": 0, "quote": "...", "occurrence": null}}], "onset_from": null,
              "confirmed_by": null, "error_category": null, "confidence": null, "rationale": "..."}}],
  "relations": [{{"source": "e2", "target": "e1", "kind": "recognizes"}}]}}

[Problem]
{problem}
{reference_material}
[Reasoning trace]
{segments}
""",
}
# Stage 5C experimental long-context templates (D-125). Development versions; not validated.
PROMPT_TEMPLATES["selfcorr-annotation-window-dev-v1"] = (
    PROMPT_TEMPLATES["selfcorr-annotation-dev-v1"].split("[Problem]")[0]
    + """This request shows a WINDOW of the trace: {window_info}. Segment numbers are global. Events already
annotated in earlier windows are listed under [Earlier events] with ids g1, g2, ...; refer to them by id in
relations (e.g. a correction here that repairs an earlier error) instead of re-annotating them. Annotate only
events whose evidence lies in this window. {global_info}
[Problem]
{problem}
{reference_material}
[Earlier events]
{ledger}
{global_view}
[Reasoning trace window]
{segments}
""")
PROMPT_TEMPLATES["selfcorr-annotation-global-dev-v1"] = (
    PROMPT_TEMPLATES["selfcorr-annotation-dev-v1"].split("[Problem]")[0]
    + """This is a GLOBAL pass over an outline of the complete trace: {window_info}. Each segment is shown at most
{outline_chars} characters; omitted text is marked explicitly and must not be quoted. Propose the main events
(errors, recognitions, attempts, outcomes) with relations. Proposals are checked against the full text later.
[Problem]
{problem}
{reference_material}
[Trace outline]
{segments}
""")
_REFERENCE_BLOCK = ("Reference material is provided for orientation only. Alternative valid methods are correct and "
                    "must not be marked as errors; judge each step on its own validity.\n")


def template_sha256(template_id: str) -> str:
    return hashlib.sha256(PROMPT_TEMPLATES[template_id].encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AnnotationRequest:
    request_id: str
    trace_id: str
    prompt: str
    prompt_sha256: str
    prompt_tokens: int
    budget_tokens: int
    config_digest: str

    @property
    def fits(self) -> bool:
        return self.prompt_tokens <= self.budget_tokens


TokenCounter = Callable[[str], int]


def utf8_bytes_upper_bound(text: str) -> int:
    """Upper bound on the token count for byte-level BPE judges (every token holds at least one byte)."""
    return len(text.encode("utf-8"))


def build_request(*, trace_id: str, problem: str, segments: Sequence[TextSegment], config: AnnotationRunConfig,
                  reference: dict, count_tokens: Optional[TokenCounter] = None) -> AnnotationRequest:
    config.require_implemented()
    if config.judge.token_counting == "judge_tokenizer":
        if count_tokens is None:
            raise ConfigError("token_counting 'judge_tokenizer' needs the judge's tokenizer as count_tokens")
        counter = count_tokens
    else:
        counter = utf8_bytes_upper_bound
    ref_lines = []
    if reference.get("answer") is not None:
        ref_lines.append(f"[Reference answer] (source: {reference['answer_source']}; reliability: "
                         f"{reference['reliability']})\n{reference['answer']}")
    if reference.get("solution") is not None:
        ref_lines.append(f"[Reference solution] (source: {reference['solution_source']}; reliability: "
                         f"{reference['reliability']})\n{reference['solution']}")
    prompt = PROMPT_TEMPLATES[config.prompt_template_id].format(
        reference_block=_REFERENCE_BLOCK if ref_lines else "", rubric_version=config.rubric_version,
        problem=problem, reference_material=("\n".join(ref_lines) + "\n") if ref_lines else "",
        segments=render_numbered(list(segments)))
    sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    digest = config.digest()
    budget = config.judge.context_window_tokens - config.judge.max_output_tokens
    return AnnotationRequest(request_id="areq_" + content_digest({"trace": trace_id, "prompt": sha, "cfg": digest})[:24],
                             trace_id=trace_id, prompt=prompt, prompt_sha256=sha, prompt_tokens=int(counter(prompt)),
                             budget_tokens=budget, config_digest=digest)


# ------------------------------------------------------------------------------------------------- responses


class EvidenceRef(ContractModel):
    segment: int = Field(ge=0)
    quote: str = Field(min_length=1)
    occurrence: Optional[int] = Field(default=None, ge=0)


class JudgeEvent(ContractModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    kind: EventKind
    commitment: Optional[Literal["committed", "exploratory", "uncertain"]] = None
    evidence: list[EvidenceRef] = []
    onset_from: Optional[EvidenceRef] = None
    confirmed_by: Optional[int] = Field(default=None, ge=0)
    error_category: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    rationale: str = ""

    @model_validator(mode="after")
    def _check(self) -> "JudgeEvent":
        if self.confirmed_by is not None and self.confirmed_by >= len(self.evidence):
            raise ValueError(f"{self.id}: confirmed_by indexes a missing evidence item")
        return self


class JudgeRelation(ContractModel):
    source: str
    target: str
    kind: RelationKind


class Abstention(ContractModel):
    reason: str = Field(min_length=1)


class JudgeOutput(ContractModel):
    rubric_version: str
    abstain: Optional[Abstention] = None
    events: list[JudgeEvent] = []
    relations: list[JudgeRelation] = []

    @model_validator(mode="after")
    def _check(self) -> "JudgeOutput":
        if self.abstain is not None and (self.events or self.relations):
            raise ValueError("an abstention carries no events")
        return self


class MalformedResponse(Exception):
    pass


_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.S)


def parse_response(text: str, rubric_version: str) -> JudgeOutput:
    """Strict: one JSON object (optionally inside one ```json fence); unknown fields are rejected."""
    m = _FENCE.match(text)
    body = m.group(1) if m else text
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise MalformedResponse(f"response is not a single JSON object: {exc}") from exc
    if not isinstance(data, dict):
        raise MalformedResponse("response must be a JSON object")
    try:
        out = JudgeOutput.model_validate(data)
    except ValidationError as exc:
        raise MalformedResponse(f"response does not match the schema: {exc.errors()[:3]}") from exc
    if out.rubric_version != rubric_version:
        raise MalformedResponse(f"response rubric_version {out.rubric_version!r} != {rubric_version!r}")
    return out


# ------------------------------------------------------------------------------------------------- backends


@dataclass(frozen=True)
class BackendReply:
    status: Literal["ok", "pending", "error"]
    text: Optional[str] = None
    error: Optional[str] = None


class AnnotationBackend(Protocol):
    kind: str

    def submit(self, request: AnnotationRequest, attempt: int) -> BackendReply: ...


class ScriptedJudgeBackend:
    """Canned responses per trace id: a string, or a list consumed by attempt index (for retry tests)."""

    kind = "scripted"

    def __init__(self, responses: Mapping[str, Union[str, Sequence[str]]]):
        self.responses = dict(responses)
        self.calls: list[tuple[str, int]] = []

    def submit(self, request: AnnotationRequest, attempt: int) -> BackendReply:
        self.calls.append((request.trace_id, attempt))
        r = self.responses.get(request.trace_id)
        if r is None:
            return BackendReply("error", error=f"no scripted response for {request.trace_id}")
        if isinstance(r, str):
            return BackendReply("ok", r)
        if attempt >= len(r):
            return BackendReply("error", error=f"scripted responses exhausted at attempt {attempt}")
        return BackendReply("ok", r[attempt])


class ManualExchangeBackend:
    """File exchange for operator-run frontier comparisons.

    ``submit`` writes ``<root>/requests/<request_id>.json`` (never overwritten) and returns ``pending`` until the
    operator places ``<root>/responses/<request_id>.a<attempt>.txt``."""

    kind = "manual_exchange"

    def __init__(self, root: Path, judge_label: str):
        self.root, self.judge_label = Path(root), judge_label

    def request_path(self, request: AnnotationRequest) -> Path:
        return self.root / "requests" / f"{request.request_id}.json"

    def response_path(self, request: AnnotationRequest, attempt: int) -> Path:
        return self.root / "responses" / f"{request.request_id}.a{attempt}.txt"

    def submit(self, request: AnnotationRequest, attempt: int) -> BackendReply:
        path = self.request_path(request)
        payload = {"request_id": request.request_id, "trace_id": request.trace_id, "judge": self.judge_label,
                   "prompt_sha256": request.prompt_sha256, "prompt": request.prompt,
                   "response_file": f"responses/{request.request_id}.a{attempt}.txt",
                   "instructions": "Paste the model's complete, unedited reply into response_file (UTF-8)."}
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("prompt_sha256") != request.prompt_sha256:
                raise ConfigError(f"{path} exists with a different prompt; refusing to overwrite")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        resp = self.response_path(request, attempt)
        resp.parent.mkdir(parents=True, exist_ok=True)  # ready for the operator
        if not resp.exists():
            return BackendReply("pending")
        return BackendReply("ok", resp.read_text(encoding="utf-8"))


class ModelInferenceBackend:
    """Extension point for local (vLLM/HF) or hosted inference. Subclasses implement :meth:`generate`; deployment
    must record the exact quantization, precision, serving backend and context configuration (validated in
    Stage 5B/5C). Unvalidated subclasses must not be used for scientific annotation."""

    kind = "local_inference"

    def generate(self, prompt: str, *, max_output_tokens: int, decoding: Mapping[str, Any]) -> str:
        raise NotImplementedError("no inference judge is implemented or validated in Stage 5A")

    def __init__(self, config: JudgeConfig):
        self.config = config

    def submit(self, request: AnnotationRequest, attempt: int) -> BackendReply:
        try:
            text = self.generate(request.prompt, max_output_tokens=self.config.max_output_tokens,
                                 decoding=self.config.decoding)
        except NotImplementedError:
            raise
        except Exception as exc:  # backend failures become attempt failures
            return BackendReply("error", error=f"{type(exc).__name__}: {exc}")
        return BackendReply("ok", text)
