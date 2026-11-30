"""Candidate judge specifications and the audited capability catalogue (Stage 5C, D-124).

Output kinds are kept distinct; none is assumed to yield another:

* ``binary_validity``: a correct/incorrect verdict per step (or the earliest wrong step);
* ``step_scores``: a numeric score per step (e.g. P(Yes) from token log-probabilities);
* ``generative_critique``: free-text reasoning about each step;
* ``structured_events``: our complete three-dimensional event annotation with relations and quotes.

A process reward model produces validity verdicts or scores only. It cannot produce recognition, attempts,
outcomes or relations, so it can serve only as a validity verifier next to a behavioural judge (architecture 2).

Catalogue entries were audited from the upstream repositories on 2026-11-30 (revision, licence, output format).
Model weight revisions are **not** pinned: no weights were downloaded. Every entry must be pinned before any run,
and ``production_selected`` is always ``False`` (D-011/D-105 remain open).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue

from ...contracts.base import ContractModel

OutputKind = Literal["binary_validity", "step_scores", "generative_critique", "structured_events"]
JudgeFamily = Literal["general_reasoning", "math_process_verifier", "reference_guided_verifier", "frontier_manual"]


class Upstream(ContractModel):
    repo: str
    revision: Optional[str] = None
    license: Optional[str] = None


class CandidateJudgeSpec(ContractModel):
    judge_id: str = Field(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")
    family: JudgeFamily
    output_kinds: list[OutputKind] = Field(min_length=1)
    backend_kind: Literal["scripted", "manual_exchange", "local_inference", "hosted_api"]
    model_id: Optional[str] = None
    model_revision: Optional[str] = None        # must be pinned (40-hex) before a scientific run
    model_snapshot: Optional[str] = None
    serving_backend: Optional[str] = None
    quantization: Optional[str] = None
    precision: Optional[str] = None
    context_window_tokens: Optional[int] = Field(default=None, gt=0)
    max_output_tokens: Optional[int] = Field(default=None, gt=0)
    decoding: dict[str, JsonValue] = {}
    prompt_template_id: Optional[str] = None
    reference_conditions: list[Literal["reference_free", "answer_guided", "solution_guided"]] = ["reference_free"]
    requires_code_execution: bool = False       # untrusted generated code needs an isolated sandbox (D-017)
    upstream: Optional[Upstream] = None
    notes: str = ""
    production_selected: Literal[False] = False

    @property
    def structured(self) -> bool:
        return "structured_events" in self.output_kinds


CATALOGUE: tuple[CandidateJudgeSpec, ...] = (
    CandidateJudgeSpec(
        judge_id="qwen3-32b-structured", family="general_reasoning", output_kinds=["structured_events"],
        backend_kind="local_inference", model_id="Qwen/Qwen3-32B",
        model_revision="9216db5781bf21249d130ec9da846c4624c16137", context_window_tokens=40960,
        prompt_template_id="selfcorr-annotation-dev-v1",
        reference_conditions=["reference_free", "answer_guided", "solution_guided"],
        notes="D-011 candidate (SELECTED_PENDING_VALIDATION). Long traces exceed the native window (D-055)."),
    CandidateJudgeSpec(
        judge_id="genprm-7b", family="math_process_verifier",
        output_kinds=["binary_validity", "step_scores", "generative_critique"], backend_kind="local_inference",
        model_id="GenPRM/GenPRM-7B", requires_code_execution=True,
        upstream=Upstream(repo="https://github.com/RyanLiu112/GenPRM",
                          revision="a08da3f6b636be370e0d53f9bdbdc455cdece939", license="MIT"),
        notes="Per-step call: <analyze> critique, optional <verify> Python that the upstream code exec()s, "
              "<output> '**Judgement**: $\\boxed{Yes|No}'. Reward = softmax P(Yes) over the Yes/No log-probs. Its "
              "code execution must run in an isolated sandbox (D-017) or be disabled (execute=False)."),
    CandidateJudgeSpec(
        judge_id="thinkprm-7b", family="math_process_verifier",
        output_kinds=["binary_validity", "step_scores", "generative_critique"], backend_kind="local_inference",
        model_id="launch/ThinkPRM-7B",
        upstream=Upstream(repo="https://github.com/mukhal/thinkprm",
                          revision="045b1aed5d72301690a8fc08e846c90b757672c8", license="MIT"),
        notes="Long verification CoT, 'Step N: ... \\boxed{correct|incorrect}', prefix score from P(Yes) after "
              "'Is the solution correct?'. Upstream pads steps after an incorrect step with 0 (incorrect); our "
              "parser keeps them unlabelled instead."),
    CandidateJudgeSpec(
        judge_id="spare-prm-qwen2.5-3b", family="math_process_verifier", output_kinds=["step_scores"],
        backend_kind="local_inference", model_id="UKPLab/Qwen2.5-3b-spare-prm-math",
        upstream=Upstream(repo="https://github.com/UKPLab/aaai2026-spare-prm",
                          revision="d1076e02de3a326bca2a2c3dc92c8821c078175b", license="Apache-2.0"),
        notes="PRM trained on SPARE reference-guided labels; step scores at step-tag positions. Its annotation "
              "corpus is not released (Stage 5B)."),
    CandidateJudgeSpec(
        judge_id="spare-style-reference-guided", family="reference_guided_verifier",
        output_kinds=["binary_validity", "generative_critique"], backend_kind="manual_exchange",
        reference_conditions=["solution_guided"],
        upstream=Upstream(repo="https://github.com/UKPLab/aaai2026-spare-prm",
                          revision="d1076e02de3a326bca2a2c3dc92c8821c078175b", license="Apache-2.0"),
        notes="SPARE method (single pass, aligns steps to a reference solution, error category + binary label per "
              "step) run as a prompt; needs reference solutions with provenance (D-101)."),
    CandidateJudgeSpec(
        judge_id="processbench-critic", family="general_reasoning", output_kinds=["binary_validity", "generative_critique"],
        backend_kind="local_inference",
        upstream=Upstream(repo="https://github.com/QwenLM/ProcessBench",
                          revision="e8024636bcabdf8bd514440551b531d3f90dd18b", license=None),
        notes="Critique template: paragraphs tagged <paragraph_i>, earliest wrong paragraph in \\boxed{} (-1 = none). "
              "Earliest error only; template not vendored (no licence)."),
    CandidateJudgeSpec(
        judge_id="reasoningflow-discourse", family="general_reasoning", output_kinds=["generative_critique"],
        backend_kind="hosted_api",
        upstream=Upstream(repo="https://github.com/jinulee-v/reasoningflow",
                          revision="4087f15ec1078a80b8fdc33a49200b2ef6b9f433", license=None),
        notes="LLM discourse-DAG pipeline (node/edge labels). Behaviour cues only; no validity. Not runnable here."),
    CandidateJudgeSpec(
        judge_id="frontier-manual", family="frontier_manual", output_kinds=["structured_events"],
        backend_kind="manual_exchange", prompt_template_id="selfcorr-annotation-dev-v1",
        reference_conditions=["reference_free", "answer_guided", "solution_guided"],
        notes="Operator-run frontier comparison via request/response files; no API calls or spend (Stage 5A)."),
)
CATALOGUE_BY_ID = {s.judge_id: s for s in CATALOGUE}
