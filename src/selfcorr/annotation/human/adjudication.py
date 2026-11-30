"""Disagreement detection and evidence-based adjudication of independent human annotations (D-116).

:func:`find_disagreements` compares the independent submissions for one trace:

* ``status``: annotated vs abstained;
* events are matched within a dimension by overlapping evidence (same kind preferred); unmatched events are
  ``event_missing``; matched events can differ in ``kind``, ``commitment`` or ``evidence_boundary`` (different spans
  or onset/observation timing);
* ``relation``: different links between matched events;
* ``error_resolution``: different per-error resolutions (the Stage 5A population rule input);
* ``event_uncertainty``: one annotator flagged an event as uncertain and the other did not.

:func:`adjudicate` records decisions with reviewer comments and mathematical justifications. The originals are
never modified: the adjudicated annotation is a *new* :class:`TraceAnnotation` (new id, ``review_status``
``adjudicated``), unresolved disagreements leave no definitive annotation, and partially resolved cases can only
hold a ``disputed`` annotation. Uncertain judgements stay uncertain.
"""

from __future__ import annotations

from datetime import datetime
from itertools import combinations
from typing import Any, Mapping, Optional, Sequence

from pydantic import ValidationError

from ...contracts.common import RecordProvenance
from ...contracts.human_validation import AdjudicationRecord, HumanAnnotationSubmission
from ...contracts.trace_annotation import Event, TraceAnnotation, annotation_id_for
from ...errors import ConfigError, SchemaError
from ...storage.ids import artifact_id, content_digest
from ..alignment import ByteLevelAdapter
from ..labels import error_resolutions
from .tasks import AnyItem, TaskConfig, annotation_id_for_subject, build_human_annotation, human_judge_ref

PANEL_ID = "adjudication-panel"


def _spans(e: Event) -> set[tuple[int, int]]:
    return {(s.char_start, s.char_end) for s in e.evidence if s.char_start is not None}  # type: ignore[misc]


def _overlap(a: Event, b: Event) -> int:
    return sum(max(0, min(x2, y2) - max(x1, y1)) for x1, x2 in _spans(a) for y1, y2 in _spans(b))


def _timing(e: Event) -> Optional[tuple]:
    t = e.timing
    return None if t is None else (t.onset_char_start, t.onset_char_end, t.observation_char)


def _uncertain(ann: TraceAnnotation) -> set[str]:
    return {f.event_id for f in ann.review_flags if f.code == "annotator_uncertain" and f.event_id}


def match_events(a: TraceAnnotation, b: TraceAnnotation) -> dict[str, str]:
    """Greedy one-to-one matching a.event_id -> b.event_id within a dimension by evidence overlap."""
    pairs = []
    for ea in a.events:
        for eb in b.events:
            if ea.dimension != eb.dimension:
                continue
            ov = _overlap(ea, eb)
            unevidenced = not ea.evidence and not eb.evidence and ea.kind == eb.kind
            if ov or unevidenced:
                pairs.append((ea.kind != eb.kind, -ov, ea.event_id, eb.event_id))
    out, used = {}, set()
    for _, _, ia, ib in sorted(pairs):
        if ia not in out and ib not in used:
            out[ia] = ib
            used.add(ib)
    return out


def find_disagreements(subs: Sequence[HumanAnnotationSubmission]) -> list[dict]:
    if len(subs) < 2:
        raise ConfigError("disagreement detection needs at least two independent submissions")
    if len({s.annotation.subject_id for s in subs}) != 1:
        raise ConfigError("submissions concern different traces")
    out: list[dict] = []

    def add(category: str, detail: str, refs: Mapping[str, list[str]], dimension: Optional[str] = None) -> None:
        out.append({"disagreement_id": f"d{len(out) + 1}", "category": category, "dimension": dimension,
                    "detail": detail, "refs": {k: list(v) for k, v in refs.items()}})

    for sa, sb in combinations(subs, 2):
        a, b = sa.annotation, sb.annotation
        ida, idb = sa.submission_id, sb.submission_id
        if a.status != b.status:
            add("status", f"{a.status} vs {b.status}", {ida: [], idb: []}, "trace")
            continue
        m = match_events(a, b)
        back = {v: k for k, v in m.items()}
        for e in a.events:
            if e.event_id not in m:
                add("event_missing", f"{e.kind} only in {sa.participant_id}", {ida: [e.event_id], idb: []}, e.dimension)
        for e in b.events:
            if e.event_id not in back:
                add("event_missing", f"{e.kind} only in {sb.participant_id}", {ida: [], idb: [e.event_id]}, e.dimension)
        ua, ub = _uncertain(a), _uncertain(b)
        for ia, ib in m.items():
            ea, eb = a.event(ia), b.event(ib)
            refs = {ida: [ia], idb: [ib]}
            if ea.kind != eb.kind:
                add("kind", f"{ea.kind} vs {eb.kind}", refs, ea.dimension)
            if ea.commitment != eb.commitment:
                add("commitment", f"{ea.commitment} vs {eb.commitment}", refs, ea.dimension)
            if _spans(ea) != _spans(eb) or _timing(ea) != _timing(eb):
                add("evidence_boundary", f"evidence {sorted(_spans(ea))} vs {sorted(_spans(eb))}", refs, ea.dimension)
            if (ia in ua) != (ib in ub):
                add("event_uncertainty", "flagged uncertain by only one annotator", refs, ea.dimension)
        rel_a = {(r.source, r.target, r.kind) for r in a.relations if r.source in m and r.target in m}
        rel_b = {(back[r.source], back[r.target], r.kind) for r in b.relations if r.source in back and r.target in back}
        for s_, t_, k_ in sorted(rel_a ^ rel_b):
            who = sa.participant_id if (s_, t_, k_) in rel_a else sb.participant_id
            add("relation", f"{s_} --{k_}--> {t_} only in {who}", {ida: [s_, t_], idb: [m[s_], m[t_]]})
        res_a, res_b = error_resolutions(a), error_resolutions(b)
        for ia, ra in res_a.items():
            ib = m.get(ia)
            if ib is not None and ib in res_b and res_b[ib] != ra:
                add("error_resolution", f"{ra} vs {res_b[ib]}", {ida: [ia], idb: [ib]}, "outcome")
    return out


def _derived_copy(ann: TraceAnnotation, *, judge: dict, review_status: str) -> TraceAnnotation:
    data = ann.to_dict()
    data.update(judge=judge, review_status=review_status,
                annotation_id=annotation_id_for_subject(ann.subject_id, judge["config_digest"])
                if ann.schema_name == "semantic_annotation" else annotation_id_for(ann.trace_id, judge["config_digest"]))
    return type(ann).model_validate(data)


def adjudicate(subs: Sequence[HumanAnnotationSubmission], *, plan_id: str, resolutions: Sequence[Mapping[str, Any]],
               adjudicators: Sequence[str], completed_at: datetime, provenance: RecordProvenance,
               item: AnyItem, config: TaskConfig, adjudicated_output: Optional[Mapping[str, Any]] = None,
               adopt_submission_id: Optional[str] = None, started_at: Optional[datetime] = None,
               active_seconds: Optional[float] = None, rubric_change_refs: Sequence[str] = (),
               adapter: Optional[ByteLevelAdapter] = None) -> AdjudicationRecord:
    """Build a validated adjudication. The adjudicated content is either ``adjudicated_output`` (judge response
    schema, validated against the trace exactly like a human response) or a whole adopted submission
    (``adopt_submission_id``); with no disagreements and neither given, the first submission is adopted verbatim."""
    disagreements = find_disagreements(subs)
    subject = subs[0].annotation.subject_id
    external = subs[0].annotation.schema_name == "semantic_annotation"
    adj_id = artifact_id("adjudication", {"plan_id": plan_id, "trace_id": subject,
                                          "submissions": sorted(s.submission_id for s in subs)})
    res_by = {r["disagreement_id"]: r for r in resolutions}
    unresolved = {d["disagreement_id"] for d in disagreements
                  if d["disagreement_id"] not in res_by or res_by[d["disagreement_id"]]["decision"] == "unresolved"}
    ids = {d["disagreement_id"] for d in disagreements}
    outcome = ("no_disagreement" if not ids else "unresolved" if unresolved == ids
               else "partially_resolved" if unresolved else "resolved")
    review = {"resolved": "adjudicated", "no_disagreement": "adjudicated", "partially_resolved": "disputed"}.get(outcome)
    judge = human_judge_ref(PANEL_ID, config, adj_id)
    annotation = None
    if outcome != "unresolved" and (adjudicated_output is not None or adopt_submission_id is not None
                                    or outcome == "no_disagreement"):
        if adjudicated_output is not None and adopt_submission_id is not None:
            raise ConfigError("give an adjudicated output or an adopted submission, not both")
        if adjudicated_output is not None:
            annotation = build_human_annotation(adjudicated_output, item=item, config=config, annotator_id=PANEL_ID,
                                                identity=adj_id, provenance=provenance, adapter=adapter,
                                                review_status=review)
        else:
            src = next((s for s in subs if s.submission_id == adopt_submission_id), None) if adopt_submission_id \
                else subs[0]
            if src is None:
                raise ConfigError(f"unknown submission {adopt_submission_id}")
            annotation = _derived_copy(src.annotation, judge=judge, review_status=review)  # type: ignore[arg-type]
    payload = {
        "adjudication_id": adj_id, "trace_id": None if external else subject,
        "external_record_id": subject if external else None, "plan_id": plan_id,
        "submissions": [{"submission_id": s.submission_id, "participant_id": s.participant_id,
                         "annotation_id": s.annotation.annotation_id, "annotation_sha256": s.annotation_sha256}
                        for s in subs],
        "disagreements": disagreements, "resolutions": list(resolutions), "outcome": outcome,
        "adjudicated_annotation": None if annotation is None else annotation.to_dict(),
        "adjudicators": list(adjudicators), "rubric_version": config.rubric_version,
        "rubric_change_refs": list(rubric_change_refs), "started_at": started_at, "completed_at": completed_at,
        "active_seconds": active_seconds, "provenance": provenance.model_dump(mode="json")}
    try:
        return AdjudicationRecord.model_validate(payload)
    except ValidationError as exc:
        raise SchemaError(f"invalid adjudication: {exc}") from exc


def content_hash(ann: TraceAnnotation) -> str:
    return content_digest(ann.to_dict())
