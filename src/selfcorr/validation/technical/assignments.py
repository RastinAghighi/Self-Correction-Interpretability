"""Technical assignments and the exact binding of every execution (TV-I2.2; P1-P14, IR foundation).

The builder turns planned cases of a frozen plan into the existing contracts: a
:class:`~selfcorr.contracts.collection.CollectionAssignment` with research role ``excluded``, a
:class:`~selfcorr.contracts.collection.GenerationAttempt`, a trace, and the :class:`~.work.LogicalUnit` that the
campaign accounts for. It has no parameter for a purpose: the execution document fixes it, a scientific one is refused,
and question, group, release and role identifiers are derived from technical content, so none of them can name a record
of the scientific pool.

A batch is one physical operation of several sequences. Each has its own unit, attempt, seed and state. The slot comes
from the plan (case, planned run, sequence number), so splitting, regrouping or renaming gives no new attempt."""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Optional, Sequence

from ...contracts.base import ContractModel
from ...contracts.collection import (CandidateOrdering, CollectionAssignment, CollectionRound, ExecutionRecord,
                                     GenerationAttempt, GenerationPolicyRef, RetryDeclaration, TechnicalFailure,
                                     collection_assignment_id, generation_attempt_id)
from ...contracts.common import Hex40, NonNegStrictInt, RecordProvenance, SamplingParams, Sha256Hex
from ...contracts.purpose import ExecutionIdentity
from ...contracts.reasoning_trace import ReasoningTrace, TraceBinding, reasoning_trace_id
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .execution import PretrainedExecutionPlan
from .fixture import FixtureManifest
from .plan import PlannedCase, TechnicalPlan
from .preflight import MeasuredPrompt
from .supplement import LongDecodeSupplement
from .work import LogicalUnit, WorkSlot

COMPOSITION = "tv-controlled-composition/1"            # a proposal until the ids of the verified tokenizer are frozen
ROW_STRIDE = 977                                       # rows start at different places of the same text


def input_digest(prompt: Sequence[int], fed: Optional[Sequence[int]] = None) -> str:
    return content_digest({"prompt": list(prompt), "fed": None if fed is None else list(fed)})


class TechnicalBinding(ContractModel):
    """Everything one physical sequence attempt depends on. It is stored beside the result, and its digest is in the
    provenance of the logical unit, so a changed dependency is never a retry of the same work."""

    schema_version: int = 1
    campaign_id: str
    technical_plan_sha256: Sha256Hex
    planned_by_sha256: Sha256Hex
    execution_sha256: Sha256Hex
    phase: str
    case_id: str
    run_index: NonNegStrictInt
    warmup: bool
    sequence_index: NonNegStrictInt
    unit_id: str
    assignment_id: str
    prompt_id: Optional[str]
    input_sha256: Sha256Hex
    execution: ExecutionIdentity
    model_id: str
    model_revision: Hex40
    tokenizer_revision: Hex40
    model_files_sha256: Sha256Hex
    tokenizer_files_sha256: Sha256Hex
    configuration_sha256: Sha256Hex
    numerical_policy_sha256: Sha256Hex
    reference_policy_sha256: Sha256Hex
    capture_config_sha256: Sha256Hex
    storage_config_sha256: Sha256Hex


class AssignedSequence(NamedTuple):
    unit: LogicalUnit
    assignment: CollectionAssignment
    binding: TechnicalBinding
    prompt: tuple[int, ...]
    fed: Optional[tuple[int, ...]]
    sampling: SamplingParams
    standard_boundary: int
    seed: int
    prompt_text: str

    @property
    def cap(self) -> int:
        return self.sampling.max_new_tokens

    def request(self, number: int):
        from ...generation.engine import SequenceRequest

        return SequenceRequest(generation_attempt_id(self.assignment.assignment_id, number), self.assignment.assignment_id,
                               self.prompt, self.sampling, self.standard_boundary, self.seed,
                               "natural" if self.fed is None else "controlled", self.fed)


def _id(prefix: str, content: Any) -> str:
    return f"{prefix}_" + content_digest({"technical_validation_only": content})[:24]


class Row(NamedTuple):
    prefix: int
    steps: int                                         # assigned positions; the last one is emitted and never processed
    content: int                                       # which text the row reads


def controlled_rows(c: PlannedCase) -> tuple[list[Row], int]:
    """(rows, rows per batch) of a controlled case, from its settings. The planned number of fed steps is the assigned
    cap: its last id is never processed, so a row stays one position below the planned bound and an assigned context of
    36,864 is never exceeded."""
    s, n = c.settings, c.sequences
    steps, prefix = [c.fed_decode_tokens // n] * n, [c.controlled_prefix_tokens // n] * n
    if "row_steps" in s:
        steps = [int(x) for x in s["row_steps"]]                                                       # type: ignore[union-attr]
    if "prefix_lengths" in s:
        prefix = [int(x) for x in s["prefix_lengths"]]                                                 # type: ignore[union-attr]
    first = 0
    if c.case_id.startswith("solo-batch-"):            # "...rows3to4": the rows that a wider batch adds
        first = int(c.case_id.rpartition("rows")[2].partition("to")[0]) - 1
    content = [first + i for i in range(n)]
    if c.group == "padding" and c.case_id.endswith("identical_inputs"):
        content = [0] * n
    elif c.group == "padding" and len(set(prefix)) == n:
        content = [0] * n                              # different lengths of one text, as the solo references read it
    if (sum(steps), sum(prefix)) != (c.fed_decode_tokens, c.controlled_prefix_tokens):
        raise SchemaError(f"{c.case_id}: its settings do not give the planned work")
    return [Row(p, t, r) for p, t, r in zip(prefix, steps, content)], int(s.get("batch", n))           # type: ignore[arg-type]


def controlled_ids(prompts: Mapping[str, MeasuredPrompt], order: Sequence[str], row: Row, *, bos: int,
                   special: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """BOS and ordinary ids of the rendered questions of one partition, read cyclically from a place that depends on the
    row (:data:`COMPOSITION`). Technical input: it is no prompt, and no special id occurs after BOS."""
    skip = set(special)
    text = [t for p in order for t in prompts[p].token_ids if t not in skip]
    if not text:
        raise SchemaError("the partition gives no ordinary ids")
    at, need = row.content * ROW_STRIDE, row.prefix - 1 + row.steps
    ids = (bos, *(text[(at + k) % len(text)] for k in range(need)))
    return ids[:row.prefix], ids[row.prefix:]


class TechnicalAssignments:
    """The assignments of one execution document. ``prompts`` are measured ids (:func:`~.preflight.measure_prompts`)."""

    def __init__(self, document: PretrainedExecutionPlan, manifest: FixtureManifest, plan: TechnicalPlan,
                 prompts: Mapping[str, MeasuredPrompt], *, campaign_id: str, provenance: RecordProvenance,
                 storage_config_sha256: str, supplement: Optional[LongDecodeSupplement] = None, engine: str,
                 template_sha256: str, prompt_text: Optional[Mapping[str, str]] = None):
        document = type(document).model_validate(document.model_dump(mode="json"))
        if document.execution.purpose == "scientific_collection":
            raise SafetyGateError("a technical assignment never collects scientific data")
        if document.technical_plan_sha256 != plan.plan_sha256 or plan.fixture_sha256 != manifest.manifest_sha256:
            raise SchemaError("the execution document, the plan and the fixture do not belong together")
        env = document.environment
        if env.model_files_sha256 is None or env.tokenizer_files_sha256 is None or env.special_tokens is None:
            raise SafetyGateError("assignments bind verified files; the environment of the document is unresolved")
        if provenance.namespace != document.execution.namespace:
            raise SchemaError(f"records of this execution belong to the namespace {document.execution.namespace}")
        self.document, self.manifest, self.plan, self.prompts = document, manifest, plan, dict(prompts)
        self.campaign_id, self.provenance, self.storage = campaign_id, provenance, storage_config_sha256
        self.supplement, self.engine, self.template = supplement, engine, template_sha256
        self.text = dict(prompt_text or {})
        self.cases = {c.case_id: c for c in plan.cases}
        self.special = env.special_tokens

    # -- identities
    def execution(self, origin: str) -> ExecutionIdentity:
        """The purpose of the document with the origin of this input."""
        return ExecutionIdentity(purpose=self.document.execution.purpose, input_origin=origin)       # type: ignore[arg-type]

    def configuration(self, **settings: Any) -> str:
        """Everything outside the input that can change a state of this sequence."""
        d = self.document
        return content_digest({"environment": d.environment.model_dump(mode="json"), "precision": d.precision,
                               "cache": d.kv_cache, "generation": d.generation_config_sha256,
                               "capture": d.capture_config_sha256, "storage": self.storage, "engine": self.engine,
                               "settings": settings})

    def reference_configuration(self) -> str:
        """Of a cache-free forward: no sampling, capture, storage or batch. Equal for every case of one environment."""
        d = self.document
        return content_digest({"environment": d.environment.model_dump(mode="json"), "precision": d.precision,
                               "cache": "none", "engine": "bounded-reference/1"})

    def _pins(self) -> dict[str, Optional[str]]:
        test = self.provenance.namespace == "test"
        return {"model_revision": None if test else self.document.model_revision,
                "tokenizer_revision": None if test else self.document.tokenizer_revision}

    def _sequence(self, *, case_id: str, phase: str, run: int, warmup: bool, index: int, method: str, origin: str,
                  planned_by: str, prompt_id: Optional[str], prompt: tuple[int, ...], fed: Optional[tuple[int, ...]],
                  sampling: SamplingParams, standard: int, seed: int, settings: Mapping[str, Any]) -> AssignedSequence:
        d, execution = self.document, self.execution(origin)
        if origin != d.execution.input_origin:
            raise SafetyGateError(f"{case_id}: {origin} input in an execution document for {d.execution.input_origin}")
        w, given, cap = d.workload, len(prompt), sampling.max_new_tokens
        allowed = w.natural_prompt_tokens if fed is None else w.controlled_context_tokens
        if given > allowed or cap > w.generated_positions or given + cap > w.context:
            raise SafetyGateError(f"{case_id}: {given} + {cap} positions exceed the workload of the execution document")
        slot = WorkSlot(campaign_id=self.campaign_id, case_id=case_id, run_index=run, sequence_index=index, method=method)
        configuration, digest = self.configuration(**settings, sampling_parameters=sampling.model_dump(mode="json"),
                                                   standard=standard), input_digest(prompt, fed)
        source = prompt_id or digest
        question, protocol = _id("cq", source), f"technical/{self.campaign_id}/{case_id}/run-{run}/sequence-{index}"
        policy = GenerationPolicyRef(
            policy_id="technical-generation", policy_version="1", model_id=d.model_id, prompt_template_id=self.manifest.prompt_template if prompt_id else "technical_controlled_input",
            sampling=sampling, standard_boundary_tokens=standard, backend="hf_transformers", **self._pins())
        manifest_id, round_id = _id("rolemf", self.plan.plan_sha256), "technical"
        aid = collection_assignment_id(protocol, question, manifest_id, round_id, research_role="excluded",
                                       generation_policy=policy, execution=execution) if \
            execution.purpose == "technical_validation" else collection_assignment_id(
                protocol, question, manifest_id, round_id, research_role="training", generation_policy=policy,
                execution=execution)
        a = CollectionAssignment(
            assignment_id=aid, protocol_id=protocol, canonical_question_id=question, leakage_group_id=_id("lgrp", source),
            # a synthetic record has no role of its own: the namespace "test" excludes it from every population
            research_role="excluded" if execution.purpose == "technical_validation" else "training",
            dedup_release_id=_id("drel", self.manifest.manifest_sha256), role_manifest_id=manifest_id,
            round=CollectionRound(round_id=round_id, kind="initial", index=0),
            ordering=CandidateOrdering(policy_id="technical-plan-order", policy_version="1", seed=0, position=index),
            generation_policy=policy, technical_retry_limit=1, execution=execution, provenance=self.provenance)
        unit = LogicalUnit(slot=slot, execution=execution, planned_by_sha256=planned_by, assignment_id=aid, seed=seed,
                           question_id=prompt_id if method == "generation" else None, input_sha256=digest,
                           configuration_sha256=configuration)
        env = d.environment
        b = TechnicalBinding(
            campaign_id=self.campaign_id, technical_plan_sha256=self.plan.plan_sha256, planned_by_sha256=planned_by,
            execution_sha256=d.binding_sha256, phase=phase, case_id=case_id, run_index=run, warmup=warmup,
            sequence_index=index, unit_id=unit.unit_id, assignment_id=aid, prompt_id=prompt_id, input_sha256=digest,
            execution=execution, model_id=d.model_id, model_revision=d.model_revision,
            tokenizer_revision=d.tokenizer_revision, model_files_sha256=env.model_files_sha256,
            tokenizer_files_sha256=env.tokenizer_files_sha256, configuration_sha256=configuration,
            numerical_policy_sha256=d.numerical_policy_sha256, reference_policy_sha256=d.reference_policy_sha256,
            capture_config_sha256=d.capture_config_sha256, storage_config_sha256=self.storage)
        return AssignedSequence(unit, a, b, prompt, fed, sampling, standard, seed, self.text.get(prompt_id or "", ""))

    # -- cases
    def _case(self, case_id: str, run: int) -> PlannedCase:
        c = self.cases.get(case_id)
        if c is None:
            raise SchemaError(f"{case_id} is no case of the plan")
        if case_id not in self.document.case_ids:
            raise SafetyGateError(f"{case_id} is not in the scope of this execution document")
        if not c.counted:
            raise SafetyGateError(f"{case_id}: optional or separately scoped work needs its own authorization")
        if type(run) is not int or not 0 <= run < c.runs:
            raise SchemaError(f"{case_id}: {c.runs} runs are planned, not a run {run}")
        return c

    def natural(self, case_id: str, run: int = 0) -> list[AssignedSequence]:
        """The naturally sampled sequences of one case; a control repeats the question, seed and cap of its source."""
        c = self._case(case_id, run)
        if c.evidence == "controlled_feed" or not c.sequences or c.evidence not in (
                "natural_generation", "independent_reference"):
            raise SchemaError(f"{case_id} samples nothing")
        sources = [c.case_id] if c.group == "natural" else [
            d for d in (c.compare_with or c.depends_on) if self.cases[d].group == "natural"]
        out, caps = [], [c.sampled_tokens] if c.sequences == 1 else [self.cases[s].sampled_tokens for s in sources]
        for i, (source, cap) in enumerate(zip(sources, caps, strict=True)):
            pid = source.removeprefix("natural-")
            p = self.prompts.get(pid)
            if p is None:
                raise SafetyGateError(f"{pid}: its real token ids were not measured")
            sampling = self.manifest.sampling_params(cap)
            if c.settings.get("sampling") == "greedy":
                sampling = sampling.model_copy(update={"temperature": 0.0})
            seed = self.manifest.seed(pid)
            if "seed" in c.settings and int(c.settings["seed"]) != seed:                               # type: ignore[arg-type]
                raise SchemaError(f"{case_id}: the plan and the fixture give different seeds")
            out.append(self._sequence(
                case_id=case_id, phase=c.phase, run=run, warmup=run < c.warmups, index=i, method="generation",
                origin="natural_sampled", planned_by=self.plan.plan_sha256, prompt_id=pid, prompt=p.token_ids, fed=None,
                sampling=sampling, standard=cap, seed=seed, settings={k: c.settings[k] for k in sorted(c.settings)}))
        return out

    def controlled(self, case_id: str, run: int = 0) -> list[list[AssignedSequence]]:
        """Batches of controlled sequences. Cases that read the same row get the same ids."""
        c = self._case(case_id, run)
        if c.evidence != "controlled_feed":
            raise SchemaError(f"{case_id} is no controlled feed")
        rows, size = controlled_rows(c)
        order = [p.id for p in self.manifest.partition(c.partition)]                                   # type: ignore[arg-type]
        missing = [p for p in order if p not in self.prompts]
        if missing:
            raise SafetyGateError(f"{case_id}: the ids of {missing} were not measured")
        out = []
        for i, r in enumerate(rows):
            prompt, fed = controlled_ids(self.prompts, order, r, bos=self.special.bos_id, special=self.special.all_special_ids)
            standard = min(int(c.settings.get("standard_boundary", r.steps)), r.steps)                 # type: ignore[arg-type]
            out.append(self._sequence(
                case_id=case_id, phase=c.phase, run=run, warmup=run < c.warmups, index=i, method="controlled_feed",
                origin="controlled_incremental_feed", planned_by=self.plan.plan_sha256, prompt_id=None, prompt=prompt,
                fed=fed, sampling=self.manifest.sampling_params(r.steps), standard=standard, seed=0,
                settings={**{k: c.settings[k] for k in sorted(c.settings)}, "composition": COMPOSITION}))
        return [out[k:k + size] for k in range(0, len(out), size)]

    def long_decode(self, ids: Sequence[int], run: int = 0) -> AssignedSequence:
        """The one uninterrupted feed of the supplement, up to its longest regime."""
        from .supplement import regime_facts, stream_problems

        s = self.supplement
        if s is None or not 0 <= run < s.warmups + s.repetitions:
            raise SafetyGateError("no such planned run of a long-decode supplement in this execution")
        problems = stream_problems(s, ids, bos_id=self.special.bos_id, special_ids=self.special.all_special_ids)
        if problems:
            raise SchemaError("; ".join(problems))
        f = regime_facts(s, ids, s.assigned_caps[-1])
        return self._sequence(
            case_id=s.supplement_id, phase="supplement", run=run, warmup=run < s.warmups, index=0, method="controlled_feed",
            origin="controlled_incremental_feed", planned_by=s.supplement_sha256, prompt_id=None, prompt=f.prompt_ids,
            fed=f.emitted_ids, sampling=self.manifest.sampling_params(f.cap), standard=f.cap, seed=0,
            settings={"supplement": s.supplement_sha256})

    def reference(self, *, case_id: str, method: str, ids: Sequence[int], planned_by: str, sequence_index: int = 0,
                  coordinate: Optional[int] = None, regime: Optional[int] = None) -> LogicalUnit:
        return LogicalUnit(
            slot=WorkSlot(campaign_id=self.campaign_id, case_id=case_id, run_index=0, sequence_index=sequence_index,
                          method=method, coordinate=coordinate, regime=regime),                        # type: ignore[arg-type]
            execution=self.execution("reference_computation"), planned_by_sha256=planned_by,
            input_sha256=input_digest(ids), configuration_sha256=self.reference_configuration())


# -- records of a finished or failed attempt ------------------------------------------------------------------------------------------------


def _execution_record(a: AssignedSequence, document: PretrainedExecutionPlan, outcome, engine: str, attention: str
                      ) -> ExecutionRecord:
    from ...generation.models import library_versions

    fed = a.fed is not None
    return ExecutionRecord(
        backend="hf_transformers", device=document.environment.device, precision=document.precision,
        attn_implementation=attention, batch_size=outcome.batch_size, batch_row=outcome.batch_row, seed=a.seed,
        rng_scope="unknown" if fed else "per_question_stream", rng_stream_id=None if fed else f"technical/{a.unit.unit_id}",
        library_versions=library_versions(), extra={
            "engine": engine, "execution_sha256": document.binding_sha256, "unit_id": a.unit.unit_id,
            "generation_kind": outcome.generation_kind, "physical_batch": outcome.session_id})


def build_attempt(a: AssignedSequence, number: int, outcome, *, document: PretrainedExecutionPlan, engine: str,
                  attention: str, capture=None, previous_failure: Optional[str] = None) -> GenerationAttempt:
    """The durable record of one sequence attempt. A failed one keeps its reason; it has no trace."""
    pol, failed = a.assignment.generation_policy, outcome.termination == "error"
    fields: dict[str, Any] = {} if failed else dict(
        termination=outcome.termination, emitted_generated_tokens=outcome.emitted_generated_tokens,
        processed_generated_tokens=outcome.processed_generated_tokens, trace_id=reasoning_trace_id(outcome.sequence_id),
        capture_manifest_ids=[capture.capture_manifest_id] if capture else [])
    if capture is not None and not failed:
        fields.update(capture_policy_id=capture.policy.policy_id, capture_plan_sha256=capture.capture_plan_sha256)
    return GenerationAttempt(
        attempt_id=generation_attempt_id(a.assignment.assignment_id, number), assignment_id=a.assignment.assignment_id,
        canonical_question_id=a.assignment.canonical_question_id, attempt_number=number,
        retry=None if number == 1 else RetryDeclaration(
            previous_attempt_id=generation_attempt_id(a.assignment.assignment_id, number - 1),
            reason=TechnicalFailure(reason_code=previous_failure or "process_interrupted"),
            retry_policy_id="technical-retry/limit=1"),
        model_revision=pol.model_revision, tokenizer_revision=pol.tokenizer_revision,
        execution=_execution_record(a, document, outcome, engine, attention),
        status="failed_technical" if failed else "completed",
        failure=TechnicalFailure(reason_code=outcome.failure_reason or "runtime_exception",
                                 detail=(outcome.error or "")[:500]) if failed else None,
        provenance=a.assignment.provenance, **fields)


def build_technical_trace(a: AssignedSequence, attempt: GenerationAttempt, outcome, *, document: PretrainedExecutionPlan,
                          template_sha256: str, decode, capture=None) -> ReasoningTrace:
    """The trace of a technical execution. ``controlled`` for fed ids, and permanently outside every scientific
    population through its assignment (:mod:`selfcorr.authorization.eligibility`)."""
    from ...generation.natural import TRACE_CAPTURE_STATE, _effective_sampling, _trace_views

    pol, q, n = a.assignment.generation_policy, a.assignment, outcome.emitted_generated_tokens
    done = outcome.processed_generated_tokens
    kind = "natural" if a.fed is None else "controlled"
    if outcome.generation_kind != kind:
        raise SchemaError(f"{attempt.attempt_id}: a {outcome.generation_kind} execution of a {kind} assignment")
    status = "not_captured" if capture is None else TRACE_CAPTURE_STATE[capture.capture_status]
    return ReasoningTrace(
        trace_id=reasoning_trace_id(attempt.attempt_id), trace_origin="revised_pipeline",
        binding=TraceBinding(canonical_question_id=q.canonical_question_id, leakage_group_id=q.leakage_group_id,
                             collection_assignment_id=q.assignment_id, attempt_id=attempt.attempt_id,
                             research_role=q.research_role, role_manifest_id=q.role_manifest_id,
                             dedup_release_id=q.dedup_release_id),
        problem_id=_id("prob", a.binding.prompt_id or a.binding.input_sha256), generation_kind=kind,
        model_id=pol.model_id, model_revision=pol.model_revision, tokenizer_revision=pol.tokenizer_revision,
        prompt_template_id=pol.prompt_template_id, prompt_template_sha256=template_sha256 if a.fed is None else None,
        prompt_text=a.prompt_text or None, prompt_token_ids=list(a.prompt),
        generated_token_ids=list(outcome.generated_token_ids), generated_text=decode(outcome.generated_token_ids),
        sampling=pol.sampling, effective_sampling=_effective_sampling(pol) if a.fed is None else {"source": "predetermined ids"},
        seed=a.seed, effective_seed=a.seed if a.fed is None else None, seed_scope="per_question_stream" if a.fed is None else None,
        backend="hf_transformers", precision=document.precision, device=document.environment.device,
        batch_size=outcome.batch_size, generation_length=n, termination=outcome.termination, eos_emitted=outcome.eos_emitted,
        truncated=outcome.termination == "max_new_tokens", processed_generated_tokens=done,
        terminal_token="processed_in_active_trajectory" if done == n else "emitted_not_processed",
        views=_trace_views(outcome.views), activation_capture=status,
        capture_manifest_ids=[capture.capture_manifest_id] if capture else [], provenance=a.assignment.provenance)
