"""Annotation of accepted revised-pipeline ``ReasoningTrace`` records (M6-D1; D-246, D-259).

The existing, validated machinery (segmentation, request construction, structured judge parsing, evidence
resolution, exact original-token alignment, ``TraceAnnotation`` validation) is reused unchanged; this module adds:

* :func:`accepted_subject` - the annotation subject of ONE accepted trace, obtained only through the unified
  generation-acceptance validator (D-202/D-208) and bound to the exact trace bytes (completion digest), attempt,
  canonical question, leakage group, role manifest, release and exact problem wording. Activation data are never
  read: annotation works when activations are absent, partial or unavailable;
* :class:`AnnotationHistoryStore` - immutable request / version / selection records with an evidence index;
  idempotent resume (an existing version for a request is never recomputed), conflicting versions refused, a
  correction recorded as a superseding version, nothing ever deleted or rewritten;
* :func:`annotate_accepted` - bounded sequential or asynchronous annotation scheduling; pending replies leave no
  record (resume later); failures, abstentions and deferrals are recorded as such. Nothing here can regenerate a
  trace: the module has no access to generation;
* :func:`select_authoritative` - an explicit, versioned selection per dataset release (never "latest wins").

A semantically valid annotation whose token alignment is not verified stays usable for semantic research only;
original-activation eligibility is decided separately (:mod:`selfcorr.research.eligibility`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from ..contracts.annotation_history import (AnnotationRequestRecord, AnnotationSelectionRecord,
                                            AnnotationVersionRecord, SelectionEntry, SelectionGap,
                                            annotation_request_id, annotation_version_id, selection_digest,
                                            selection_record_id)
from ..contracts.common import RecordProvenance
from ..contracts.collection import CollectionAssignment
from ..contracts.purpose import UNSTATED, ExecutionIdentity, lineage_problems, require_population_scope
from ..contracts.reasoning_trace import ReasoningTrace
from ..contracts.trace_annotation import RevisedAnnotationSubject, TraceAnnotation
from ..errors import ConfigError, SafetyGateError, SchemaError
from ..storage.evidence_index import Entry, EvidenceIndex, scandir_files
from ..storage.ids import artifact_id, canonical_json, content_digest
from .alignment import ByteLevelAdapter
from .judges import AnnotationBackend, AnnotationRunConfig, TokenCounter
from .pipeline import AnnotateResult, AnnotationContext, RawResponseStore, annotate_trace, validate_against_trace

SELECTION_POLICY_ID = "authoritative-annotation-selection"
SELECTION_POLICY_VERSION = "v1-provisional"
_SOURCE_PRIORITY = {"human_adjudication": 0, "automated_judge": 1}


class AnnotationConflict(SafetyGateError):
    """Two different annotation outcomes claim the same basis (request or adjudication) without supersession."""


class NotAccepted(SafetyGateError):
    """The trace is not an accepted natural generation; it is never annotated as one."""


# ------------------------------------------------------------------------------------------------ subjects


@dataclass(frozen=True)
class RevisedTraceSubject:
    """A ``GenerationTrace``-shaped read-only view of an accepted ``ReasoningTrace`` for the annotation pipeline."""

    trace: ReasoningTrace = field(repr=False, compare=False)
    revised_subject: RevisedAnnotationSubject
    problem_text: str
    assignment: Optional[CollectionAssignment] = field(default=None, repr=False, compare=False)   # it was accepted for

    @property
    def execution(self) -> Optional[ExecutionIdentity]:
        """The purpose, only through the assignment the trace is bound to (TV-I2.1); a subject without it, or with
        another one, is refused. ``None``: that assignment predates the purpose."""
        problems = [p for p in lineage_problems(self.assignment, trace=self.trace) if p != UNSTATED]
        if problems:
            raise NotAccepted(f"{self.trace_id}: {'; '.join(problems)}")
        return self.assignment.execution

    # attributes the existing pipeline reads
    @property
    def trace_id(self) -> str:
        return self.trace.trace_id

    problem_id = None
    experiment_id = None
    dataset_split = None

    @property
    def duplicate_group_id(self) -> str:
        return self.revised_subject.leakage_group_id

    @property
    def generated_text(self) -> str:
        return self.trace.generated_text

    @property
    def generated_token_ids(self) -> list[int]:
        return list(self.trace.generated_token_ids)

    @property
    def prompt_token_ids(self) -> list[int]:
        return list(self.trace.prompt_token_ids)

    @property
    def prompt_text(self) -> Optional[str]:
        return self.trace.prompt_text

    @property
    def generation_length(self) -> int:
        return self.trace.generation_length

    @property
    def termination(self) -> str:
        return self.trace.termination

    @property
    def processed_generated_tokens(self) -> Optional[int]:
        return self.trace.processed_generated_tokens


def accepted_subject(store, assignment, pool, *, render=None) -> RevisedTraceSubject:
    """Subject of the ONE accepted generation of ``assignment`` (unified validator; raises :class:`NotAccepted`)."""
    from ..generation.natural import AcceptanceError, check_generation_acceptance, text_sha256

    require_population_scope([assignment], assignment.provenance, what="annotation subject")
    marker = store.read_marker(assignment.protocol_id, assignment.canonical_question_id)
    if marker is None:
        raise NotAccepted(f"{assignment.assignment_id}: no accepted natural generation (pending, failed, deferred or "
                          "unresolved); annotation never substitutes or triggers a generation")
    try:
        ev = check_generation_acceptance(store, assignment, marker["attempt_id"], pool=pool, render=render,
                                         marker=marker)
    except AcceptanceError as exc:
        raise NotAccepted(f"{assignment.assignment_id}: accepted generation does not validate: {exc}") from None
    q = pool.question(assignment.canonical_question_id)
    if q.wording_text is None:
        raise NotAccepted(f"{assignment.canonical_question_id}: no original wording (nothing is synthesized)")
    t = ev.trace
    b = t.binding
    subj = RevisedAnnotationSubject(
        protocol_id=assignment.protocol_id, attempt_id=b.attempt_id, collection_assignment_id=assignment.assignment_id,
        canonical_question_id=b.canonical_question_id, leakage_group_id=b.leakage_group_id,
        research_role=b.research_role, dedup_release_id=b.dedup_release_id, role_manifest_id=b.role_manifest_id,
        trace_sha256=ev.trace_sha256, question_wording_sha256=text_sha256(q.wording_text), model_id=t.model_id,
        model_revision=t.model_revision, tokenizer_revision=t.tokenizer_revision)
    return RevisedTraceSubject(t, subj, q.wording_text, assignment)


# ------------------------------------------------------------------------------------------------ history store


class AnnotationHistoryStore:
    """``<root>/requests``, ``versions``, ``selections``, ``raw`` (content-addressed replies), ``index/``."""

    def __init__(self, root: Path, *, fault=None, repair_index: bool = False):
        """Opening reconciles an unclean session, rebuilds a lost index from the immutable records and otherwise
        verifies the index bidirectionally (D-264): a missing, stale, alias or phantom row fails closed
        (:class:`IndexInconsistent`) unless ``repair_index`` explicitly rebuilds it from the records."""
        self.root = Path(root)
        self.fault = fault                    # test seam: called with after_intent / after_evidence / after_apply
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw = RawResponseStore(self.root)
        self.index = EvidenceIndex(self.root, self.root / "index" / "annotation_index.sqlite")
        try:
            self.session_report = self.index.open_session(self.enumerate_evidence, repair=repair_index)
        except BaseException:
            self.index.close()
            raise

    def close(self) -> None:
        self.index.end_session()
        self.index.close()

    def _publish(self, kind: str, key: str, rel: str, record, g1=None, g2=None, g3=None) -> bool:
        from ..generation.natural import _bytes, create_exclusive

        path = self.root / rel
        data = record.to_dict()
        payload = _bytes(data)
        if path.exists():
            if path.read_bytes() != payload:
                raise AnnotationConflict(f"{rel} exists with different content; immutable records are never "
                                         "overwritten")
            if self.index.get(kind, key) is not None:
                return False
        import hashlib

        self.index.publish(Entry(kind, key, rel, hashlib.sha256(payload).hexdigest(), None, g1, g2, g3),
                           lambda: create_exclusive(path, data), fault=self.fault)
        return True

    def _load(self, model, e: Optional[Entry]):
        if e is None:
            return None
        return model.from_dict(json.loads((self.root / e.relpath).read_text(encoding="utf-8")))

    # requests
    def put_request(self, req: AnnotationRequestRecord) -> None:
        self._publish("request", req.request_id, f"requests/{req.request_id}.json", req, req.trace_id)

    def request(self, request_id: str) -> Optional[AnnotationRequestRecord]:
        return self._load(AnnotationRequestRecord, self.index.get("request", request_id))

    # attempts (M6.1, D-270): every outcome is durable
    def attempts_for(self, request_id: str) -> list:
        from ..contracts.annotation_history import AnnotationAttemptRecord

        return sorted((self._load(AnnotationAttemptRecord, e) for e in self.index.by("attempt", "g1", request_id)),
                      key=lambda a: a.attempt_number)

    def put_attempt(self, req: AnnotationRequestRecord, outcome: str, *, provenance: RecordProvenance,
                    status: Optional[str] = None, version_id: Optional[str] = None, detail: str = ""):
        from ..contracts.annotation_history import AnnotationAttemptRecord, annotation_attempt_id

        n = len(self.index.by("attempt", "g1", req.request_id)) + 1
        a = AnnotationAttemptRecord(attempt_id=annotation_attempt_id(req.request_id, n), request_id=req.request_id,
                                    trace_id=req.trace_id, attempt_number=n, outcome=outcome, status=status,
                                    annotation_version_id=version_id, detail=detail[:2000], provenance=provenance)
        self._publish("attempt", a.attempt_id, f"attempts/{a.attempt_id}.json", a, req.request_id, req.trace_id,
                      outcome)
        return a

    # human evidence (M6.1, D-270): adjudications and the submissions they adjudicate
    def put_adjudication(self, adj, submissions: Sequence) -> None:
        for sub in submissions:
            self._publish("submission", sub.submission_id, f"human/submissions/{sub.submission_id}.json", sub,
                          adj.subject_id)
        self._publish("adjudication", adj.adjudication_id, f"human/adjudications/{adj.adjudication_id}.json", adj,
                      adj.subject_id)

    def adjudication(self, adjudication_id: str):
        from ..contracts.human_validation import AdjudicationRecord

        return self._load(AdjudicationRecord, self.index.get("adjudication", adjudication_id))

    def submission(self, submission_id: str):
        from ..contracts.human_validation import HumanAnnotationSubmission

        return self._load(HumanAnnotationSubmission, self.index.get("submission", submission_id))

    # versions
    def put_version(self, v: AnnotationVersionRecord) -> AnnotationVersionRecord:
        """Idempotent for identical content; a different outcome for the same basis without supersession is a
        conflict (refused, nothing overwritten)."""
        if v.supersedes is None:
            for other in self.versions_for(v.trace_id):
                if other.basis_id == v.basis_id and other.supersedes is None and \
                        other.annotation_version_id != v.annotation_version_id:
                    raise AnnotationConflict(f"{v.trace_id}: basis {v.basis_id} already produced "
                                             f"{other.annotation_version_id}; a different outcome is recorded only as "
                                             "an explicit superseding version")
        else:
            old = self.version(v.supersedes)
            if old is None or old.trace_id != v.trace_id:
                raise AnnotationConflict(f"{v.annotation_version_id}: supersedes an unknown version of another trace")
        self._publish("version", v.annotation_version_id, f"versions/{v.annotation_version_id}.json", v, v.trace_id,
                      v.basis_id, v.source)
        return v

    def version(self, version_id: str) -> Optional[AnnotationVersionRecord]:
        return self._load(AnnotationVersionRecord, self.index.get("version", version_id))

    def versions_for(self, trace_id: str) -> list[AnnotationVersionRecord]:
        return [self._load(AnnotationVersionRecord, e) for e in self.index.by("version", "g1", trace_id)]

    def versions_for_basis(self, basis_id: str) -> list[AnnotationVersionRecord]:
        return [self._load(AnnotationVersionRecord, e) for e in self.index.by("version", "g2", basis_id)]

    # selections
    def put_selection(self, s: AnnotationSelectionRecord) -> None:
        self._publish("selection", s.selection_id, f"selections/{s.selection_id}.json", s, s.release_label)

    def selection(self, selection_id: str) -> Optional[AnnotationSelectionRecord]:
        return self._load(AnnotationSelectionRecord, self.index.get("selection", selection_id))

    # verification
    def enumerate_evidence(self) -> Iterable[Entry]:
        import hashlib

        from ..storage.evidence_index import IndexInconsistent

        from ..contracts.annotation_history import AnnotationAttemptRecord
        from ..contracts.human_validation import AdjudicationRecord, HumanAnnotationSubmission

        for kind, sub, model, ident, gs in (
                ("request", "requests", AnnotationRequestRecord, lambda r: r.request_id,
                 lambda r: (r.trace_id, None, None)),
                ("attempt", "attempts", AnnotationAttemptRecord, lambda r: r.attempt_id,
                 lambda r: (r.request_id, r.trace_id, r.outcome)),
                ("adjudication", "human/adjudications", AdjudicationRecord, lambda r: r.adjudication_id,
                 lambda r: (r.subject_id, None, None)),
                ("submission", "human/submissions", HumanAnnotationSubmission, lambda r: r.submission_id,
                 lambda r: (r.annotation.trace_id, None, None)),
                ("version", "versions", AnnotationVersionRecord, lambda r: r.annotation_version_id,
                 lambda r: (r.trace_id, r.basis_id, r.source)),
                ("selection", "selections", AnnotationSelectionRecord, lambda r: r.selection_id,
                 lambda r: (r.release_label, None, None))):
            for p in scandir_files(self.root / sub):
                data = p.read_bytes()
                r = model.from_dict(json.loads(data.decode("utf-8")))
                if ident(r) != p.stem:               # the canonical identity comes from the content, never the name
                    raise IndexInconsistent([f"{p}: the record's identity {ident(r)} differs from its file name"])
                yield Entry(kind, ident(r), p.relative_to(self.root).as_posix(), hashlib.sha256(data).hexdigest(),
                            None, *gs(r))

    def verify(self) -> dict:
        return self.index.verify(self.enumerate_evidence)

    def rebuild_index(self) -> int:
        """Explicit recovery: rebuild every row from the immutable records (they are never changed)."""
        return self.index.rebuild_from(self.enumerate_evidence)


# ------------------------------------------------------------------------------------------------ records


def _version_from_annotation(ann: TraceAnnotation, subject: RevisedAnnotationSubject, *, source: str, basis_id: str,
                             provenance: RecordProvenance, config: Optional[AnnotationRunConfig] = None,
                             escalation_state: Optional[str] = None, supersedes: Optional[str] = None,
                             reason: Optional[str] = None, config_digest: Optional[str] = None,
                             reference_condition: Optional[str] = None) -> AnnotationVersionRecord:
    data = ann.to_dict()
    sha = content_digest(data)
    return AnnotationVersionRecord(
        annotation_version_id=annotation_version_id(ann.trace_id, source, basis_id, sha, supersedes),
        trace_id=ann.trace_id, subject=subject, source=source, basis_id=basis_id, status=ann.status,
        annotation=data, annotation_sha256=sha, config_digest=config.digest() if config else config_digest,
        reference_condition=config.reference_condition if config else reference_condition,
        escalation_state=escalation_state,
        supersedes=supersedes, supersession_reason=reason, provenance=provenance)


def _jsonable(x):
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json")
    import dataclasses

    if dataclasses.is_dataclass(x):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return repr(x)


def request_inputs(subject: RevisedTraceSubject, context: AnnotationContext, config: AnnotationRunConfig) -> dict:
    """The exact judge inputs a request binds (D-270). The problem wording shown must be the accepted trace's."""
    from ..generation.natural import text_sha256

    wording = text_sha256(context.problem_text)
    if wording != subject.revised_subject.question_wording_sha256:
        raise ConfigError(f"{subject.trace_id}: the judge would be shown other problem wording than the question the "
                          "trace answered")
    return {"problem_wording_sha256": wording, "final_answer": _jsonable(context.final_answer),
            "reference": _jsonable(context.reference), "judge": config.judge.model_dump(mode="json"),
            "config_digest": config.digest()}


def request_for(subject: RevisedTraceSubject, config: AnnotationRunConfig, provenance: RecordProvenance,
                context: Optional[AnnotationContext] = None) -> AnnotationRequestRecord:
    s = subject.revised_subject
    inputs = request_inputs(subject, context, config) if context is not None else {}
    sha = content_digest(inputs) if context is not None else None
    return AnnotationRequestRecord(
        request_id=annotation_request_id(subject.trace_id, s.trace_sha256, config.digest(),
                                         config.reference_condition, sha),
        trace_id=subject.trace_id, subject=s, config_digest=config.digest(),
        reference_condition=config.reference_condition, rubric_version=config.rubric_version,
        judge=config.judge.model_dump(mode="json"), inputs_sha256=sha, inputs=inputs, provenance=provenance)


def check_annotation_binding(ann: TraceAnnotation, subject: RevisedTraceSubject) -> None:
    """Cross-record binding of an annotation to the exact accepted trace (text, ids, identity, digest)."""
    if ann.revised_subject != subject.revised_subject:
        raise SchemaError(f"{ann.annotation_id}: annotation is bound to another trace version or identity")
    validate_against_trace(ann, subject)


# ------------------------------------------------------------------------------------------------ scheduling


@dataclass
class AnnotationItem:
    subject: RevisedTraceSubject
    context: AnnotationContext


@dataclass
class AnnotationRunReport:
    counts: dict = field(default_factory=dict)
    skipped_existing: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    recorded: dict = field(default_factory=dict)        # trace_id -> annotation_version_id, in scientific order
    errors: list[str] = field(default_factory=list)
    scheduler: Optional[object] = None


def annotate_accepted(history: AnnotationHistoryStore, items: Sequence[AnnotationItem], *,
                      config: AnnotationRunConfig, backend: AnnotationBackend, provenance: RecordProvenance,
                      adapter: Optional[ByteLevelAdapter] = None, count_tokens: Optional[TokenCounter] = None,
                      scheduler=None, ledger=None, storage_records: Optional[dict] = None) -> AnnotationRunReport:
    """Annotate accepted traces in their given (scientific) order; idempotent resume. Judge calls may run in worker
    threads; every record is published by the calling thread in scientific order.

    M6.1 (D-270): the request (bound to the exact inputs) is published BEFORE any judge work, and every attempt
    outcome - recorded, pending reply, invalid output, worker failure - is a durable attempt record. With ``ledger``
    and ``storage_records`` (trace id -> storage record), every stored trace is protected by a pending-annotation
    obligation before its request is made (the integrated lifecycle; closed only by a selection)."""
    from ..research.readiness import require_m6_operation
    from ..research.scheduler import BoundedScheduler

    require_m6_operation("offline_annotation_integration", namespace=provenance.namespace,
                         synthetic=provenance.synthetic,
                         pretrained=getattr(backend, "kind", None) == "local_inference",
                         paid_service=getattr(backend, "paid_service", False) is True
                         or getattr(backend, "kind", None) in ("hosted_inference", "hosted_api"))
    require_population_scope([it.subject for it in items], provenance, what="annotation subject")
    sched = scheduler or BoundedScheduler()
    rep = AnnotationRunReport()
    todo = []
    for it in items:
        req = request_for(it.subject, config, provenance, it.context)
        if history.versions_for_basis(req.request_id):
            rep.skipped_existing.append(it.subject.trace_id)
            continue
        if ledger is not None and storage_records is not None and it.subject.trace_id in storage_records:
            from ..activations.store.retention_plan import obligations_for_pending

            obligations_for_pending(ledger, storage_records[it.subject.trace_id], reference=req.request_id)
        history.put_request(req)                       # durable BEFORE consequential work
        todo.append((req, it))

    def work(payload):
        req, it = payload
        return annotate_trace(it.subject, it.context, config=config, backend=backend, raw_store=history.raw,
                              provenance=provenance, adapter=adapter, count_tokens=count_tokens)

    def on_result(out):
        req, it = payload_of[out.key]
        if out.status == "error":
            rep.errors.append(f"{it.subject.trace_id}: {out.error}")
            history.put_attempt(req, "worker_error", provenance=provenance, detail=out.error or "error")
            return
        res: AnnotateResult = out.value
        rep.counts[res.status] = rep.counts.get(res.status, 0) + 1
        if res.record is None:                          # pending (manual exchange) or invalid: no version
            rep.pending.append(it.subject.trace_id)
            history.put_attempt(req, "pending_reply" if res.status == "pending" else "invalid_output",
                                provenance=provenance, status=res.status)
            return
        check_annotation_binding(res.record, it.subject)
        v = history.put_version(_version_from_annotation(res.record, it.subject.revised_subject,
                                                         source="automated_judge", basis_id=req.request_id,
                                                         provenance=provenance, config=config))
        history.put_attempt(req, "recorded", provenance=provenance, status=res.status,
                            version_id=v.annotation_version_id)
        rep.recorded[it.subject.trace_id] = v.annotation_version_id

    payload_of = {req.request_id: (req, it) for req, it in todo}
    rep.scheduler = sched.run(((req.request_id, (req, it)) for req, it in todo), work, on_result)
    return rep


def check_adjudication(adjudication, submissions: Sequence, subject: RevisedTraceSubject) -> TraceAnnotation:
    """An adjudication is usable only as an authoritative record of THIS trace with a resolved annotation, whose
    referenced submissions are supplied, are independent participants' judgements of the same trace and match the
    digests the adjudication recorded (D-270)."""
    from ..contracts.human_validation import AdjudicationRecord

    if not isinstance(adjudication, AdjudicationRecord):
        raise ConfigError("record_adjudicated needs the AdjudicationRecord itself, not a bare identifier")
    if adjudication.trace_id != subject.trace_id:
        raise ConfigError(f"{adjudication.adjudication_id} adjudicates {adjudication.subject_id}, not "
                          f"{subject.trace_id}")
    if adjudication.outcome not in ("resolved", "no_disagreement") or adjudication.adjudicated_annotation is None:
        raise ConfigError(f"{adjudication.adjudication_id}: outcome {adjudication.outcome!r} has no adjudicated "
                          "annotation to record")
    by_id = {s.submission_id: s for s in submissions}
    people = set()
    for ref in adjudication.submissions:
        sub = by_id.get(ref.submission_id)
        if sub is None:
            raise ConfigError(f"{adjudication.adjudication_id}: referenced submission {ref.submission_id} was not "
                              "supplied (authoritative judgements are required)")
        if (sub.participant_id, sub.annotation_sha256) != (ref.participant_id, ref.annotation_sha256):
            raise ConfigError(f"{ref.submission_id}: the submission differs from what the adjudication recorded")
        if getattr(sub.annotation, "revised_subject", None) != subject.revised_subject:
            raise ConfigError(f"{ref.submission_id}: the judgement is of another trace version")
        people.add(sub.participant_id)
    if len(people) < 2:
        raise ConfigError(f"{adjudication.adjudication_id}: needs independent judgements of at least two participants")
    ann = adjudication.adjudicated_annotation
    check_annotation_binding(ann, subject)
    return ann


def record_adjudicated(history: AnnotationHistoryStore, adjudication, subject: RevisedTraceSubject, *,
                       submissions: Sequence, provenance: RecordProvenance, supersedes: Optional[str] = None,
                       reason: Optional[str] = None) -> AnnotationVersionRecord:
    """Record a human-adjudicated annotation (from :mod:`selfcorr.annotation.human.adjudication`) as a version.
    The adjudication and its submissions are validated (:func:`check_adjudication`) and published as immutable
    evidence in the history before the version that names them."""
    ann = check_adjudication(adjudication, submissions, subject)
    refs = {r.submission_id for r in adjudication.submissions}
    history.put_adjudication(adjudication, [s for s in submissions if s.submission_id in refs])
    return history.put_version(_version_from_annotation(ann, subject.revised_subject, source="human_adjudication",
                                                        basis_id=adjudication.adjudication_id,
                                                        provenance=provenance, supersedes=supersedes, reason=reason))


def verify_adjudicated_version(history: AnnotationHistoryStore, version_id: str, trace_id: str, *,
                               reviewed_version_id: Optional[str] = None) -> AnnotationVersionRecord:
    """M6.2 (D-277): the DURABLE evidence of an adjudicated resolution - an existing ``human_adjudication`` version of
    the same trace (and of the same trace version as the reviewed one), its adjudication record with a resolving
    outcome, every adjudicated submission, and digests that agree. Anything else is refused."""
    v = history.version(version_id) if version_id else None
    if v is None:
        raise ConfigError(f"{version_id}: no such annotation version; an adjudicated resolution names a recorded "
                          "human-adjudication version")
    if v.source != "human_adjudication":
        raise ConfigError(f"{version_id}: an {v.source} version is not a human adjudication")
    if v.trace_id != trace_id:
        raise ConfigError(f"{version_id}: adjudicates trace {v.trace_id}, not {trace_id}")
    if reviewed_version_id is not None:
        reviewed = history.version(reviewed_version_id)
        if reviewed is None or reviewed.subject != v.subject:
            raise ConfigError(f"{version_id}: not an adjudication of the reviewed trace version")
    adj = history.adjudication(v.basis_id)
    if adj is None:
        raise ConfigError(f"{version_id}: its adjudication record {v.basis_id} is not in the history")
    if adj.trace_id != trace_id or adj.outcome not in ("resolved", "no_disagreement") or \
            adj.adjudicated_annotation is None:
        raise ConfigError(f"{adj.adjudication_id}: not a resolving adjudication of {trace_id}")
    if content_digest(adj.adjudicated_annotation.to_dict()) != v.annotation_sha256:
        raise ConfigError(f"{version_id}: the version's content is not the adjudicated annotation")
    people = set()
    for ref in adj.submissions:
        sub = history.submission(ref.submission_id)
        if sub is None or (sub.participant_id, sub.annotation_sha256) != (ref.participant_id, ref.annotation_sha256):
            raise ConfigError(f"{ref.submission_id}: adjudicated submission missing or different in the history")
        people.add(sub.participant_id)
    if len(people) < 2:
        raise ConfigError(f"{adj.adjudication_id}: needs independent judgements of at least two participants")
    return v


def supersede(history: AnnotationHistoryStore, old: AnnotationVersionRecord, ann: TraceAnnotation,
              subject: RevisedTraceSubject, *, reason: str, provenance: RecordProvenance,
              source: Optional[str] = None) -> AnnotationVersionRecord:
    """A corrected annotation as a NEW version naming ``old`` (``old`` and every frozen selection are unchanged)."""
    check_annotation_binding(ann, subject)
    return history.put_version(_version_from_annotation(ann, subject.revised_subject, source=source or old.source,
                                                        basis_id=old.basis_id, provenance=provenance,
                                                        supersedes=old.annotation_version_id, reason=reason,
                                                        config_digest=old.config_digest,
                                                        reference_condition=old.reference_condition))


# ------------------------------------------------------------------------------------------------ selection


@dataclass(frozen=True)
class JudgeAcceptance:
    """The judge-acceptance basis of a selection (D-270; M6.2 D-281).

    No authoritative judge acceptance-RESULT workflow exists yet (a Stage 5 freeze manifest and an acceptance
    partition say what would be evaluated, not that a configuration passed). Genuine frozen acceptance is therefore
    REFUSED - :meth:`from_frozen` always raises and a hand-built or deserialized frozen basis is rejected - until an
    acceptance-result contract exists (documented missing dependency). The only basis is the explicit
    ``unvalidated_fixture`` assertion for offline synthetic fixtures; it is never scientific evidence."""

    basis: str
    accepted_config_digests: frozenset = frozenset()
    ref: Optional[str] = None
    reason: str = ""

    def __post_init__(self):
        if self.basis != "unvalidated_fixture":
            raise ConfigError(f"judge acceptance basis {self.basis!r} is refused: no authoritative acceptance-result "
                              "evidence exists to verify frozen acceptance (missing dependency, D-281)")
        if not self.reason or self.accepted_config_digests or self.ref is not None:
            raise ConfigError("an unvalidated fixture acceptance states why and claims no accepted configuration")

    @classmethod
    def from_frozen(cls, freeze_manifest, acceptance_partition, accepted_config_digests: Sequence[str]
                    ) -> "JudgeAcceptance":
        raise ConfigError("frozen judge acceptance is refused: a freeze manifest and an acceptance partition do not "
                          "establish that a configuration PASSED independent acceptance, and no authoritative "
                          "acceptance-result workflow exists yet (missing dependency, D-281); arbitrary digests are "
                          "never accepted")

    @classmethod
    def unvalidated_fixture(cls, reason: str) -> "JudgeAcceptance":
        if not reason:
            raise ConfigError("an unvalidated fixture acceptance states why")
        return cls("unvalidated_fixture", frozenset(), None, reason)


def request_states(history: AnnotationHistoryStore, trace_id: str) -> dict:
    """Durable request-level annotation state of one trace (M6.2, D-282): request id -> ``recorded`` (a version
    exists for it), ``failed`` (its latest attempt produced invalid output; a retry is a NEW request) or
    ``outstanding`` (no version and no terminal attempt: not yet attempted, pending reply or worker error)."""
    out = {}
    for e in history.index.by("request", "g1", trace_id):
        rid = e.key
        if history.versions_for_basis(rid):
            out[rid] = "recorded"
            continue
        atts = history.attempts_for(rid)
        out[rid] = "failed" if atts and atts[-1].outcome == "invalid_output" else "outstanding"
    return out


def annotation_request_state(history: AnnotationHistoryStore, trace_id: str,
                             selection: Optional[AnnotationSelectionRecord] = None) -> tuple[str, list[str]]:
    """The eligibility ``annotation_state`` of a trace and its durable evidence ids (requests and attempts)."""
    states = request_states(history, trace_id)
    ev = sorted(states) + sorted(a.attempt_id for r in states for a in history.attempts_for(r))
    if selection is not None and selection.version_for(trace_id) is not None:
        return "selected", ev
    if not states:
        return "not_requested", ev
    if any(v == "outstanding" for v in states.values()):
        return "pending", ev
    gap = next((g for g in (selection.gaps if selection else []) if g.trace_id == trace_id), None)
    if gap is not None and gap.reason == "conflicting_versions":
        return "unresolved", ev
    if all(v == "failed" for v in states.values()):
        return "failed", ev
    return "abstained" if gap is not None and gap.reason == "not_annotated" else "deferred", ev


def select_authoritative(history: AnnotationHistoryStore, trace_ids: Sequence[str], *, release_label: str,
                         provenance: RecordProvenance, require_status: str = "annotated",
                         previous: Optional[AnnotationSelectionRecord] = None,
                         pending: Iterable[str] = (), acceptance: Optional[JudgeAcceptance] = None,
                         ledger=None, storage_records: Optional[dict] = None, fault=None) -> AnnotationSelectionRecord:
    """Deterministic, explicit selection (policy ``authoritative-annotation-selection/v1-provisional``): drop
    superseded versions; prefer human adjudication over the automated judge; require ``require_status``; two
    remaining candidates of the same priority are a conflict and the trace is listed as a gap (nothing is picked).

    M6.2 (D-282): a trace with an OUTSTANDING request (durable request state, :func:`request_states`; or named in
    the caller's ``pending``) is a gap ``pending`` even when an older version exists - no preference between an old
    and a not-yet-available new outcome is invented. ``acceptance`` is required (:class:`JudgeAcceptance`; only the
    explicit fixture basis exists, D-281); a human-adjudication version is selectable only with its adjudication
    evidence in the history. With ``ledger`` and ``storage_records``, only the pending-annotation obligations whose
    reference is a RESOLVED request of a selected trace are closed, with the selection as evidence, after the
    selection is durable (:func:`close_pending_protection`); every other obligation is untouched."""
    if not isinstance(acceptance, JudgeAcceptance):
        raise ConfigError("an authoritative selection states its judge-acceptance basis (an explicit "
                          "JudgeAcceptance.unvalidated_fixture; frozen acceptance is refused, D-281)")
    pend = set(pending)
    entries, gaps = [], []
    for tid in sorted(set(trace_ids)):
        states = request_states(history, tid)
        outstanding = sorted(r for r, st in states.items() if st == "outstanding")
        if outstanding or tid in pend:
            gaps.append(SelectionGap(trace_id=tid, reason="pending",
                                     detail="outstanding request(s): " + ", ".join(outstanding) if outstanding
                                     else "pending (caller evidence)"))
            continue
        vs = history.versions_for(tid)
        superseded = {v.supersedes for v in vs if v.supersedes}
        live = [v for v in vs if v.annotation_version_id not in superseded]
        unverified = [v for v in live if v.source == "human_adjudication" and history.adjudication(v.basis_id) is None]
        if unverified:
            gaps.append(SelectionGap(trace_id=tid, reason="basis_unverified",
                                     detail=", ".join(v.annotation_version_id for v in unverified)))
            continue
        if not live:
            gaps.append(SelectionGap(trace_id=tid, reason="no_annotation"))
            continue
        best = min(_SOURCE_PRIORITY[v.source] for v in live)
        top = [v for v in live if _SOURCE_PRIORITY[v.source] == best]
        if len(top) > 1:
            gaps.append(SelectionGap(trace_id=tid, reason="conflicting_versions",
                                     detail=", ".join(sorted(v.annotation_version_id for v in top))))
            continue
        v = top[0]
        if v.status != require_status:
            gaps.append(SelectionGap(trace_id=tid, reason="not_annotated", detail=f"{v.annotation_version_id}: "
                                                                                  f"{v.status}"))
            continue
        entries.append(SelectionEntry(trace_id=tid, annotation_version_id=v.annotation_version_id,
                                      annotation_sha256=v.annotation_sha256, source=v.source))
    sha = selection_digest(entries, gaps)
    prev = previous.selection_id if previous else None
    digests = sorted(acceptance.accepted_config_digests)
    sel = AnnotationSelectionRecord(
        selection_id=selection_record_id(release_label, f"{SELECTION_POLICY_ID}/{SELECTION_POLICY_VERSION}", sha,
                                         prev, acceptance.basis, acceptance.ref, digests),
        release_label=release_label, policy_id=SELECTION_POLICY_ID, policy_version=SELECTION_POLICY_VERSION,
        entries=entries, gaps=gaps, entries_sha256=sha, previous_selection_id=prev,
        acceptance_basis=acceptance.basis, acceptance_ref=acceptance.ref, accepted_config_digests=digests,
        provenance=provenance)
    history.put_selection(sel)                      # durable BEFORE any protection closes
    if fault:
        fault("after_selection")
    if ledger is not None and storage_records is not None:
        close_pending_protection(ledger, storage_records, sel, history=history)
    return sel


def close_pending_protection(ledger, storage_records: dict, selection: AnnotationSelectionRecord, *,
                             history: Optional[AnnotationHistoryStore] = None) -> list:
    """Close the pending-annotation obligations of RESOLVED requests of the traces the selection chose (evidence:
    the selection id; M6.2, D-282). An obligation is closed only if its reference is a request of that trace whose
    durable state is ``recorded`` or ``failed`` and the trace has no outstanding request; obligations of outstanding
    requests, of gaps, of other purposes or with other references are untouched. Idempotent (a resumed call after
    an interruption closes what remains)."""
    if history is None:
        raise ConfigError("request-level protection is closed from the durable request state (history=)")
    if history.selection(selection.selection_id) is None:
        raise ConfigError(f"{selection.selection_id}: protection closes only after the selection is durable")
    closed = []
    chosen = {e.trace_id for e in selection.entries}
    for tid, rec in sorted(storage_records.items()):
        if tid not in chosen:
            continue
        states = request_states(history, tid)
        if any(st == "outstanding" for st in states.values()):
            continue
        for o in ledger.active_for(rec.capture_manifest_id):
            if o.purpose == "pending_annotation" and states.get(o.reference) in ("recorded", "failed"):
                ledger.close(o.obligation_id, reason="request resolved; authoritative annotation selected",
                             evidence=selection.selection_id)
                closed.append(o.obligation_id)
    return closed


def selected_annotation(history: AnnotationHistoryStore, selection: AnnotationSelectionRecord, trace_id: str
                        ) -> Optional[TraceAnnotation]:
    vid = selection.version_for(trace_id)
    if vid is None:
        return None
    v = history.version(vid)
    if v is None or v.annotation_sha256 != next(e.annotation_sha256 for e in selection.entries
                                                if e.trace_id == trace_id):
        raise SchemaError(f"{trace_id}: selected annotation version missing or altered")
    return TraceAnnotation.from_dict(v.annotation)


def selected_binding(history: AnnotationHistoryStore, selection: AnnotationSelectionRecord, trace_id: str) -> dict:
    """The authoritative annotation inputs of :func:`~selfcorr.research.eligibility.task_eligibility` for one
    trace (M6.1, D-265): the selected annotation content together with the version record and the selection that
    chose it. A trace without a selected version yields no annotation (never a substituted one)."""
    vid = selection.version_for(trace_id)
    if vid is None:
        return {"annotation": None, "annotation_version": None, "annotation_selection": selection}
    v = history.version(vid)
    return {"annotation": selected_annotation(history, selection, trace_id), "annotation_version": v,
            "annotation_selection": selection}


def canonical(obj) -> str:
    return canonical_json(obj)
