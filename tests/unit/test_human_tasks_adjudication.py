"""Stage 5B human tasks: blind export, response import (native and Label Studio), multiple linked evidence spans,
independence enforcement, disagreement detection and adjudication (resolved, partial, unresolved)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import pytest

from selfcorr.annotation.human.adjudication import adjudicate, find_disagreements
from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments
from selfcorr.annotation.human.label_studio import from_label_studio, labeling_config, to_label_studio_tasks
from selfcorr.annotation.human.store import HumanAnnotationStore
from selfcorr.annotation.human.tasks import (
    ItemContext,
    TaskConfig,
    assert_blind,
    build_task,
    export_tasks,
    submission_from_response,
    task_id_for,
)
from selfcorr.annotation.judges import ReferenceMaterial
from selfcorr.annotation.labels import assign_population
from selfcorr.annotation.sources import intervention_source, natural_source
from selfcorr.contracts.human_validation import AdjudicationRecord, HumanAnnotationSubmission, HumanResponse, SampleItem
from selfcorr.contracts.reasoning_source import InterventionProvenance
from selfcorr.errors import IndependenceError, SchemaError
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, ev, provenance_record, q, rel, synthetic_trace, toy_vocab

V = toy_vocab()
P = provenance_record()
TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
CFG = TaskConfig(rubric_version="rubric-dev-v1")


@pytest.fixture
def setup():
    trace = synthetic_trace(TEXT, V.encode(TEXT))
    acfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="rubric-dev-v1",
                            purposes={"acceptance": PurposeSpec(mode="paired", per_participant=1)})
    pool = [SampleItem(unit_id=trace.trace_id, group_id=trace.duplicate_group_id, source_kind="natural_discovery",
                       selection_reasons=["test"], rank=0)]
    plan = plan_assignments(acfg, {"acceptance": pool}, provenance=P)
    item = ItemContext(trace=trace, source=natural_source(trace), final_answer=MOCK_CORRECT)
    return trace, plan, item


def _repair(*extra_events, outcome="successful_direct_repair"):
    events = [ev("e1", "original_error", q(0, "3 + 4 = 8"), q(1, "not 8")),   # two noncontiguous quotes
              ev("r1", "explicit_recognition", q(1, "Wait,")),
              ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
              ev("o1", outcome, q(1, "3 + 4 = 7, not 8.")), *extra_events]
    rels = [rel("r1", "e1", "recognizes"), rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"),
            rel("o1", "a1", "realized_by")]
    return {"rubric_version": "rubric-dev-v1", "abstain": None, "events": events, "relations": rels}


def _response(plan, who, output, **kw):
    a = plan.for_participant(who)[0]
    return HumanResponse(task_id=task_id_for(a), participant_id=who, rubric_version="rubric-dev-v1",
                         started_at=T0, submitted_at=T0 + timedelta(minutes=7), active_seconds=400.0, output=output, **kw)


def _submit(plan, item, who, output, **kw) -> HumanAnnotationSubmission:
    return submission_from_response(_response(plan, who, output, **kw), plan=plan, item=item, config=CFG, provenance=P,
                                    adapter=V.adapter)


def test_blind_export_shows_problem_full_trace_and_nothing_else(setup):
    trace, plan, item = setup
    tasks = export_tasks(plan, "P01", {trace.trace_id: trace}, {trace.problem_id: "What is 3 + 4?"}, config=CFG)
    (task,) = tasks
    assert task["problem"] == "What is 3 + 4?" and "".join(s["text"] for s in task["segments"]) == TEXT
    assert [s["segment_id"] for s in task["segments"]] == list(range(len(task["segments"])))
    dump = json.dumps(tasks)
    for forbidden in (trace.trace_id, "acceptance", "judge", "screening", "P02", "candidate"):
        assert forbidden not in dump
    assert task["reference"] == {}
    with pytest.raises(IndependenceError, match="judge"):
        assert_blind({"segments": [], "meta": {"judge": "x"}})


def test_reference_is_shown_only_under_its_condition(setup):
    trace, plan, _ = setup
    a = plan.for_participant("P01")[0]
    ref = ReferenceMaterial(answer="7", answer_source="dataset", reliability="verified")
    free = build_task(a, trace, problem_text="p", config=CFG, reference=ref)
    guided = build_task(a, trace, problem_text="p", reference=ref,
                        config=TaskConfig(rubric_version="rubric-dev-v1", reference_condition="answer_guided"))
    assert free.reference == {} and guided.reference == {"answer": "7", "reliability": "verified"}


def test_intervention_condition_is_hidden_but_provenance_kept(setup):
    trace, plan, _ = setup
    iv = InterventionProvenance(intervention_id="iv-7", condition="entropy_gated_wait", method="gate",
                                parameters={"threshold": 2.5}, inserted_spans=[{"char_start": 22, "char_end": 27}])
    src = intervention_source(trace, iv)
    task = build_task(plan.for_participant("P01")[0], trace, problem_text="p", config=CFG)
    dump = task.model_dump_json()
    assert "entropy_gated_wait" not in dump and "iv-7" not in dump and "threshold" not in dump
    assert "Wait," in dump                                         # inserted text itself stays visible
    sub = submission_from_response(_response(plan, "P01", _repair()), plan=plan, provenance=P, adapter=V.adapter,
                                   item=ItemContext(trace=trace, source=src, final_answer=MOCK_CORRECT), config=CFG)
    assert sub.source_kind == "intervention" and src.intervention.condition == "entropy_gated_wait"
    assert not src.counts_toward_natural_quotas


def test_native_round_trip_with_multiple_linked_evidence_spans(setup):
    trace, plan, item = setup
    sub = _submit(plan, item, "P01", _repair())
    ann = sub.annotation
    assert ann.judge.backend_kind == "human" and ann.judge.annotator_id == "P01" and ann.judge.model_id is None
    e1 = ann.event("e1")
    assert [TEXT[s.char_start:s.char_end] for s in e1.evidence] == ["3 + 4 = 8", "not 8"]
    assert all(s.token_alignment != "unavailable" for s in e1.evidence)   # original ids, never re-tokenized
    assert sub.active_seconds == 400.0 and sub.started_at < sub.submitted_at and sub.purpose == "acceptance"
    assert HumanAnnotationSubmission.from_json(sub.to_json()) == sub
    assert assign_population(ann, include_incomplete=False).quota_class == "successful_correction"


def test_invalid_human_responses_are_rejected_not_repaired(setup):
    trace, plan, item = setup
    bad = _repair()
    bad["events"][0]["evidence"][0]["char_start"] = 11
    with pytest.raises(SchemaError, match="invalid human response"):
        _submit(plan, item, "P01", bad)
    orphan = _repair()
    orphan["relations"] = []                                       # committed error without outcome link
    with pytest.raises(SchemaError, match="annotation contract"):
        _submit(plan, item, "P01", orphan)
    with pytest.raises(IndependenceError, match="another participant"):
        submission_from_response(_response(plan, "P01", _repair()).model_copy(update={"participant_id": "P02"}),
                                 plan=plan, item=item, config=CFG, provenance=P)
    with pytest.raises(SchemaError, match="unknown event"):
        _submit(plan, item, "P01", _repair(), event_flags=[{"event_id": "zz", "code": "annotator_uncertain"}])


def test_unresolved_quotes_stay_flagged_for_review(setup):
    trace, plan, item = setup
    out = _repair()
    out["events"][1]["evidence"] = [q(1, "Hold on,")]
    sub = _submit(plan, item, "P01", out)
    assert sub.annotation.review_status == "needs_review"
    assert any(f.code == "unresolved_evidence" for f in sub.annotation.review_flags)


def test_independence_is_enforced_before_reveal(setup, tmp_path):
    trace, plan, item = setup
    store = HumanAnnotationStore(tmp_path, plan)
    a = _submit(plan, item, "P01", _repair())
    store.submit(a)
    with pytest.raises(IndependenceError, match="have not all submitted"):
        store.view_for("P01", trace.trace_id)
    with pytest.raises(IndependenceError, match="has not submitted"):
        store.view_for("P02", trace.trace_id)
    with pytest.raises(IndependenceError, match="adjudication waits"):
        store.for_adjudication(trace.trace_id)
    with pytest.raises(SchemaError, match="never replaced"):
        store.submit(a)
    store.submit(_submit(plan, item, "P02", _repair()))
    (other,) = store.view_for("P01", trace.trace_id)
    assert other.participant_id == "P02"


def test_disagreement_and_evidence_based_adjudication(setup, tmp_path):
    trace, plan, item = setup
    store = HumanAnnotationStore(tmp_path, plan)
    a = _submit(plan, item, "P01", _repair())
    b = _submit(plan, item, "P02", _repair(outcome="failed_recovery"))
    store.submit(a)
    store.submit(b)
    subs = store.for_adjudication(trace.trace_id)
    dis = find_disagreements(subs)
    cats = {d["category"] for d in dis}
    assert {"kind", "error_resolution"} <= cats
    resolutions = [{"disagreement_id": d["disagreement_id"], "decision": "adopt_one",
                    "adopted_submission_id": a.submission_id, "reviewer_comment": "segment 1 restates 3 + 4 = 7",
                    "mathematical_justification": "3 + 4 = 7, so the revised value repairs the earlier 8"} for d in dis]
    adj = adjudicate(subs, plan_id=plan.plan_id, resolutions=resolutions, adjudicators=["P03"], item=item, config=CFG,
                     completed_at=T0 + timedelta(hours=1), provenance=P, adopt_submission_id=a.submission_id)
    assert adj.outcome == "resolved" and adj.adjudicated_annotation.review_status == "adjudicated"
    assert adj.adjudicated_annotation.annotation_id not in {a.annotation.annotation_id, b.annotation.annotation_id}
    store.record_adjudication(adj)
    # originals untouched; both independent judgements remain available
    assert [s.annotation for s in store.submissions()] == [a.annotation, b.annotation]
    assert AdjudicationRecord.from_json(adj.to_json()) == adj
    with pytest.raises(SchemaError, match="justification"):
        adjudicate(subs, plan_id=plan.plan_id, resolutions=[{**resolutions[0], "mathematical_justification": ""}],
                   adjudicators=["P03"], item=item, config=CFG, completed_at=T0, provenance=P)


def test_unresolved_and_partial_adjudication_keep_no_definitive_label(setup):
    trace, plan, item = setup
    a = _submit(plan, item, "P01", _repair())
    b = _submit(plan, item, "P02", _repair(outcome="failed_recovery"))
    dis = find_disagreements([a, b])
    un = adjudicate([a, b], plan_id=plan.plan_id, item=item, config=CFG, adjudicators=["P03"], completed_at=T0,
                    provenance=P, resolutions=[{"disagreement_id": d["disagreement_id"], "decision": "unresolved",
                                                "reviewer_comment": "evidence insufficient"} for d in dis])
    assert un.outcome == "unresolved" and un.adjudicated_annotation is None
    with pytest.raises(SchemaError, match="no definitive annotation"):
        AdjudicationRecord.from_dict({**un.to_dict(), "adjudicated_annotation": a.annotation.to_dict()})
    first = dis[0]["disagreement_id"]
    uncertain = _repair(outcome="uncertain")
    uncertain["relations"] = [r for r in uncertain["relations"] if r["kind"] != "realized_by"]
    part = adjudicate([a, b], plan_id=plan.plan_id, item=item, config=CFG, adjudicators=["P03"], completed_at=T0,
                      provenance=P, adjudicated_output=uncertain,
                      resolutions=[{"disagreement_id": first, "decision": "mark_uncertain",
                                    "mathematical_justification": "both readings are defensible from segment 1"}])
    assert part.outcome == "partially_resolved" and part.adjudicated_annotation.review_status == "disputed"
    pop = assign_population(part.adjudicated_annotation, include_incomplete=False)
    assert pop.quota_class == "uncertain"                       # never forced into a definite class


def test_agreement_adopts_verbatim_and_detects_uncertainty_flags(setup):
    trace, plan, item = setup
    a = _submit(plan, item, "P01", _repair())
    b = _submit(plan, item, "P02", _repair())
    adj = adjudicate([a, b], plan_id=plan.plan_id, resolutions=[], adjudicators=["P03"], item=item, config=CFG,
                     completed_at=T0, provenance=P)
    assert adj.outcome == "no_disagreement" and adj.disagreements == []
    assert adj.adjudicated_annotation.events == a.annotation.events
    c = _submit(plan, item, "P02", _repair(), event_flags=[{"event_id": "o1", "code": "annotator_uncertain"}])
    assert [d["category"] for d in find_disagreements([a, c])] == ["event_uncertainty"]


# ------------------------------------------------------------------------------------------------ Label Studio


def test_label_studio_config_and_tasks_are_well_formed_and_blind(setup):
    trace, plan, _ = setup
    root = ET.fromstring(labeling_config())
    labels = {x.get("value") for x in root.iter("Label")}
    assert {"original_error", "implicit_recognition", "successful_alternative_recovery"} <= labels and len(labels) == 20
    assert {x.get("value") for x in root.iter("Relation")} >= {"depends_on", "outcome_of", "realized_by"}
    assert all(x.get("perRegion") == "true" for x in root.iter("TextArea") if x.get("name") == "event_id")
    native = export_tasks(plan, "P01", {trace.trace_id: trace}, {trace.problem_id: "What is 3 + 4?"}, config=CFG)
    (ls_task,) = to_label_studio_tasks(native)
    assert [s["author"] for s in ls_task["data"]["segments"]] == ["[0]", "[1]", "[2]"]
    assert trace.trace_id not in json.dumps(ls_task)


def _region(rid, seg, start, end, kind, event_id, **per):
    out = [{"id": rid, "type": "paragraphlabels", "from_name": "kind", "to_name": "trace",
            "value": {"start": str(seg), "end": str(seg), "startOffset": start, "endOffset": end,
                      "paragraphlabels": [kind]}},
           {"id": rid, "type": "textarea", "from_name": "event_id", "to_name": "trace", "value": {"text": [event_id]}}]
    for name, val in per.items():
        typ = "textarea" if name == "rationale" else "choices"
        out.append({"id": rid, "type": typ, "from_name": name, "to_name": "trace",
                    "value": {"text": [val]} if typ == "textarea" else {"choices": [val]}})
    return out


def test_label_studio_import_round_trip(setup):
    trace, plan, item = setup
    native = export_tasks(plan, "P01", {trace.trace_id: trace}, {trace.problem_id: "What is 3 + 4?"}, config=CFG)
    task = native[0]
    seg0, seg1 = task["segments"][0]["text"], task["segments"][1]["text"]
    s0 = seg0.index("3 + 4 = 8")
    result = [
        *_region("r_e1a", 0, s0, s0 + 9, "original_error", "e1", commitment="committed"),
        *_region("r_e1b", 1, seg1.index("not 8"), seg1.index("not 8") + 5, "original_error", "e1"),
        *_region("r_rec", 1, 0, 5, "explicit_recognition", "r1"),
        *_region("r_att", 1, 6, 15, "correction_attempt", "a1", certainty="unsure", rationale="restates the sum"),
        {"type": "relation", "from_id": "r_rec", "to_id": "r_e1a", "direction": "right", "labels": ["recognizes"]},
        {"type": "relation", "from_id": "r_att", "to_id": "r_e1a", "direction": "right", "labels": ["attempts_repair"]},
        {"id": "t1", "type": "choices", "from_name": "task_status", "to_name": "trace", "value": {"choices": ["annotate"]}},
        {"id": "t2", "type": "textarea", "from_name": "events_without_evidence", "to_name": "trace",
         "value": {"text": ["o1 uncertain"]}},
        {"id": "t3", "type": "textarea", "from_name": "extra_relations", "to_name": "trace",
         "value": {"text": ["o1 outcome_of e1"]}},
    ]
    export = [{"id": 1, "data": {"task_id": task["task_id"]},
               "annotations": [{"id": 9, "completed_by": 42, "lead_time": 321.5, "result": result,
                                "created_at": "2026-12-01T12:00:00.000000Z"}]}]
    (resp,) = from_label_studio(export, {task["task_id"]: task}, {42: "P01"})
    assert resp.interface == "label_studio" and resp.active_seconds == 321.5 and resp.participant_id == "P01"
    assert resp.event_flags[0].event_id == "a1"
    sub = submission_from_response(resp, plan=plan, item=item, config=CFG, provenance=P, adapter=V.adapter)
    e1 = sub.annotation.event("e1")
    assert [TEXT[s.char_start:s.char_end] for s in e1.evidence] == ["3 + 4 = 8", "not 8"]
    assert sub.annotation.event("o1").kind == "uncertain" and not sub.annotation.event("o1").evidence
    assert any(f.code == "annotator_uncertain" for f in sub.annotation.review_flags)
    with pytest.raises(SchemaError, match="unmapped"):
        from_label_studio(export, {task["task_id"]: task}, {7: "P01"})
    bad = json.loads(json.dumps(export))
    bad[0]["annotations"][0]["result"][1]["value"]["text"] = ["e9"]   # same span, different event, kind conflict ok
    bad[0]["annotations"][0]["result"].append({"type": "relation", "from_id": "r_rec", "to_id": "r_e1a",
                                               "direction": "bi", "labels": ["recognizes"]})
    with pytest.raises(SchemaError, match="directed"):
        from_label_studio(bad, {task["task_id"]: task}, {42: "P01"})


def test_intervention_traces_never_count_toward_natural_quotas(setup):
    from selfcorr.annotation.sources import count_natural_quota
    from selfcorr.contracts.probe_labels import TracePopulation
    from selfcorr.errors import LeakageError

    trace, _, _ = setup
    iv = InterventionProvenance(intervention_id="iv-1", condition="periodic_insertion", method="insert")
    pop = TracePopulation(quota_class="error_without_correction", policy_id="trace-population-v2-provisional")
    with pytest.raises(LeakageError, match="intervention"):
        count_natural_quota([(intervention_source(trace, iv), pop)])
    with pytest.raises(ValueError):
        intervention_source(trace, InterventionProvenance(intervention_id="iv-2", condition="c", method="m",
                                                          inserted_spans=[{"char_start": 0, "char_end": 999}]))


def test_judge_ref_separates_human_and_model_fields(setup):
    from pydantic import ValidationError

    from selfcorr.contracts.trace_annotation import JudgeRef

    base = {"prompt_template_id": "t", "prompt_template_sha256": "a" * 64, "strategy": "full_trace",
            "config_digest": "b" * 64}
    JudgeRef(backend_kind="human", annotator_id="P01", **base)
    with pytest.raises(ValidationError, match="annotator_id"):
        JudgeRef(backend_kind="human", **base)
    with pytest.raises(ValidationError, match="no model"):
        JudgeRef(backend_kind="human", annotator_id="P01", model_id="m", **base)
    with pytest.raises(ValidationError, match="context_window_tokens"):
        JudgeRef(backend_kind="scripted", **base)
    with pytest.raises(ValidationError, match="only for human"):
        JudgeRef(backend_kind="scripted", context_window_tokens=10, max_output_tokens=5,
                 token_counting="utf8_bytes_upper_bound", annotator_id="P01", **base)
