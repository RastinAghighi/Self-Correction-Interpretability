"""Stage 5C semantic (char-only) annotations: external human annotation without token coordinates, strict
activation eligibility, token-free views, and external adjudication."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from selfcorr.annotation.eligibility import EligibilityError, activation_eligibility, require_activation_eligible
from selfcorr.annotation.external import AdapterContext, processbench
from selfcorr.annotation.human.adjudication import adjudicate, find_disagreements
from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments
from selfcorr.annotation.human.store import HumanAnnotationStore
from selfcorr.annotation.human.tasks import ExternalItemContext, TaskConfig, export_tasks, submission_from_response, task_id_for
from selfcorr.annotation.labels import LabelDerivationError, derive_labels, load_label_config
from selfcorr.annotation.sources import intervention_source, natural_source
from selfcorr.contracts.human_validation import AdjudicationRecord, HumanAnnotationSubmission, HumanResponse, SampleItem
from selfcorr.contracts.reasoning_source import InterventionProvenance
from selfcorr.contracts.semantic_annotation import SemanticAnnotation, semantic_view
from selfcorr.errors import SchemaError
from selfcorr.testing import external_fixtures as xf
from selfcorr.testing.annotation_fixtures import annotate_text, ev, provenance_record, q, rel

P = provenance_record()
T0 = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
CFG = TaskConfig(rubric_version="rubric-dev-v2")


@pytest.fixture
def external(tmp_path):
    ctx = AdapterContext.create(P)
    (rec,) = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "o.json", xf.processbench_rows()[:1]), "olympiadbench"))
    acfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="rubric-dev-v2",
                            purposes={"calibration": PurposeSpec(mode="shared", per_participant=1)})
    pool = [SampleItem(unit_id=rec.external_record_id, group_id=rec.problem_group_key, source_kind="external",
                       selection_reasons=["calibration example"], rank=0)]
    plan = plan_assignments(acfg, {"calibration": pool}, provenance=P)
    return rec, plan


def _out(outcome="successful_direct_repair"):
    # segments: [0] "We compute $3 \cdot 4 = 12$." [1] "Then $2 + 12 = 15$." [2] "Wait, $2 + 12 = 14$. The answer is 14."
    return {"rubric_version": "rubric-dev-v2", "abstain": None, "events": [
        ev("e1", "original_error", q(1, "$2 + 12 = 15$"), q(2, "Wait,")),      # noncontiguous across segments
        ev("r1", "explicit_recognition", q(2, "Wait,")), ev("a1", "correction_attempt", q(2, "$2 + 12 = 14$")),
        ev("o1", outcome, q(2, "$2 + 12 = 14$"))],
        "relations": [rel("r1", "e1", "recognizes"), rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"),
                      rel("o1", "a1", "realized_by")]}


def _sub(plan, rec, who, output, **kw):
    a = plan.for_participant(who)[0]
    resp = HumanResponse(task_id=task_id_for(a), participant_id=who, rubric_version="rubric-dev-v2", started_at=T0,
                         submitted_at=T0 + timedelta(minutes=5), output=output, **kw)
    return submission_from_response(resp, plan=plan, item=ExternalItemContext(rec), config=CFG, provenance=P)


def test_external_items_are_exported_blind_with_source_segments(external):
    rec, plan = external
    (task,) = export_tasks(plan, "P01", {}, {}, config=CFG, external={rec.external_record_id: rec})
    assert [s["text"] for s in task["segments"]] == xf.processbench_rows()[0]["steps"]
    assert task["problem"] == rec.problem_text and task["reference"] == {}
    assert rec.external_record_id not in str(task) and "earliest_error" not in str(task)


def test_external_human_annotation_is_semantic_without_tokens(external):
    rec, plan = external
    sub = _sub(plan, rec, "P01", _out())
    ann = sub.annotation
    assert isinstance(ann, SemanticAnnotation) and ann.activation_eligible is False and ann.token_coordinates == "none"
    assert ann.subject.source_kind == "external" and ann.subject_id == rec.external_record_id
    e1 = ann.event("e1")
    assert [rec.reasoning_text[s.char_start:s.char_end] for s in e1.evidence] == ["$2 + 12 = 15$", "Wait,"]
    assert all(s.token_start is None and s.token_alignment == "unavailable" for e in ann.events for s in e.evidence)
    assert e1.timing is not None and not e1.timing.has_tokens
    assert HumanAnnotationSubmission.from_json(sub.to_json()) == sub          # union round-trips by schema_name
    data = ann.to_dict()
    data["events"][0]["evidence"][0].update(token_alignment="exact", token_start=0, token_end=1,
                                            full_token_start=4, full_token_end=5)
    with pytest.raises(SchemaError, match="no token"):
        SemanticAnnotation.from_dict(data)


def test_semantic_annotations_use_the_same_event_rules(external):
    rec, plan = external
    bad = _out()
    bad["relations"] = [r for r in bad["relations"] if r["kind"] != "outcome_of"]
    with pytest.raises(SchemaError, match="requires relation"):
        _sub(plan, rec, "P01", bad)
    cens = _out(outcome="censored")
    cens["relations"] = [r for r in cens["relations"] if r["kind"] != "realized_by"]
    with pytest.raises(SchemaError, match="censored"):
        _sub(plan, rec, "P01", cens)                                         # completion unknown: never censored


def test_external_adjudication_and_independence(external, tmp_path):
    rec, plan = external
    store = HumanAnnotationStore(tmp_path, plan)
    a, b = _sub(plan, rec, "P01", _out()), _sub(plan, rec, "P02", _out("failed_recovery"))
    store.submit(a)
    store.submit(b)
    subs = store.for_adjudication(rec.external_record_id)
    dis = find_disagreements(subs)
    adj = adjudicate(subs, plan_id=plan.plan_id, adjudicators=["P03"], item=ExternalItemContext(rec), config=CFG,
                     completed_at=T0, provenance=P, adopt_submission_id=a.submission_id,
                     resolutions=[{"disagreement_id": d["disagreement_id"], "decision": "adopt_one",
                                   "adopted_submission_id": a.submission_id,
                                   "mathematical_justification": "2 + 12 = 14, so the revision repairs the error"}
                                  for d in dis])
    assert adj.external_record_id == rec.external_record_id and adj.trace_id is None
    assert isinstance(adj.adjudicated_annotation, SemanticAnnotation)
    assert adj.adjudicated_annotation.review_status == "adjudicated"
    store.record_adjudication(adj)
    assert AdjudicationRecord.from_json(adj.to_json()) == adj


def test_activation_eligibility_is_strict(tmp_path, external):
    text = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
    res, trace = annotate_text(text, [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
                                      ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
                               [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")],
                               raw_root=tmp_path)
    ann = res.record
    src = natural_source(trace)
    assert activation_eligibility(ann, src, trace).eligible
    view = semantic_view(ann, src)
    assert view.derived_from_annotation_id == ann.annotation_id and not activation_eligibility(view, src).eligible
    with pytest.raises(EligibilityError, match="semantic"):
        require_activation_eligible(view, src)
    iv = intervention_source(trace, InterventionProvenance(intervention_id="i", condition="periodic_insertion", method="m"))
    assert any("not natural" in r for r in activation_eligibility(ann, iv).reasons)
    rec, plan = external
    ext = _sub(plan, rec, "P01", _out()).annotation
    assert not activation_eligibility(ext, ext.subject).eligible
    cfg = load_label_config({"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
                             "tasks": [{"task": "P2"}], "include_incomplete_traces": False})
    with pytest.raises(LabelDerivationError, match="original token coordinates"):
        derive_labels(ext, cfg, P, group_id="g")
    unverified, t2 = annotate_text(text, [], [], vocab=None, raw_root=tmp_path / "u", ids=[1, 2, 3])
    assert not activation_eligibility(unverified.record, natural_source(t2)).eligible


def test_stage5b_trace_submissions_still_parse(tmp_path):
    """A Stage 5B submission (TraceAnnotation) validates unchanged under the union type."""
    from selfcorr.annotation.human.tasks import ItemContext
    from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, synthetic_trace, toy_vocab

    v = toy_vocab()
    text = "We compute 3 + 4 = 7."
    trace = synthetic_trace(text, v.encode(text))
    acfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="rubric-dev-v2",
                            purposes={"acceptance": PurposeSpec(mode="paired", per_participant=1)})
    plan = plan_assignments(acfg, {"acceptance": [SampleItem(unit_id=trace.trace_id, group_id="grp_a",
                                                             source_kind="natural_discovery", selection_reasons=["t"], rank=0)]},
                            provenance=P)
    a = plan.for_participant("P01")[0]
    sub = submission_from_response(HumanResponse(task_id=task_id_for(a), participant_id="P01", rubric_version="rubric-dev-v2",
                                                 submitted_at=T0, output={"rubric_version": "rubric-dev-v2", "abstain": None,
                                                                          "events": [], "relations": []}),
                                   plan=plan, item=ItemContext(trace, natural_source(trace), MOCK_CORRECT), config=CFG,
                                   provenance=P, adapter=v.adapter)
    assert sub.annotation.schema_name == "trace_annotation"
    assert HumanAnnotationSubmission.from_json(sub.to_json()).annotation == sub.annotation
