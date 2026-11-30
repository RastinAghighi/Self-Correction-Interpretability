"""Stage 5B offline smoke test:

Stage 4 generation record -> candidate screening -> sampling -> human assignment -> blind annotation export ->
independent response import (native JSON and Label Studio) -> evidence validation -> adjudication -> validated
annotation record.

Synthetic fixtures, scripted generation and the tiny CPU tokenizer only. The human responses are hand-written, so
this tests plumbing and safeguards, not annotation quality."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("torch", reason="the Stage 4 generation path needs the 'models' extra")
pytest.importorskip("transformers")

from selfcorr.annotation.alignment import hf_byte_level_adapter  # noqa: E402
from selfcorr.annotation.human.adjudication import adjudicate, find_disagreements  # noqa: E402
from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments  # noqa: E402
from selfcorr.annotation.human.label_studio import from_label_studio, to_label_studio_tasks  # noqa: E402
from selfcorr.annotation.human.store import HumanAnnotationStore  # noqa: E402
from selfcorr.annotation.human.tasks import ItemContext, TaskConfig, export_tasks, submission_from_response  # noqa: E402
from selfcorr.annotation.labels import assign_population  # noqa: E402
from selfcorr.annotation.pipeline import validate_against_trace  # noqa: E402
from selfcorr.annotation.sampling import (  # noqa: E402
    SamplingUnit,
    active_sample,
    check_sample_isolation,
    enrichment_sample,
    probability_sample,
    sample_groups,
)
from selfcorr.annotation.screening import ScreeningConfig, screen_trace  # noqa: E402
from selfcorr.annotation.sources import count_natural_quota, natural_source  # noqa: E402
from selfcorr.contracts.common import SamplingParams  # noqa: E402
from selfcorr.contracts.human_validation import HumanResponse  # noqa: E402
from selfcorr.contracts.trace_annotation import FinalAnswerVerification  # noqa: E402
from selfcorr.errors import IndependenceError  # noqa: E402
from selfcorr.generation.backends import ScriptedBackend  # noqa: E402
from selfcorr.generation.collection import Budget, CollectionSpec, GenerationItem, collect, iter_traces  # noqa: E402
from selfcorr.generation.models import tiny_tokenizer  # noqa: E402
from selfcorr.generation.prompts import load_generation_config, template_sha256  # noqa: E402
from selfcorr.testing.annotation_fixtures import ev, provenance_record, q, rel  # noqa: E402
from selfcorr.testing.reasoning_fixtures import BY_ID, FIXTURE_DATASET, FIXTURE_MAX_NEW_TOKENS, FIXTURE_REVISION  # noqa: E402

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
P = provenance_record()


def test_generation_to_validated_adjudicated_annotation(registry, tmp_path):
    # -- 1. Stage 4 generation records (scripted backend, tiny tokenizer) ---------------------------------------
    tok = tiny_tokenizer()
    template = load_generation_config()[0].prompt_templates["tiny_test_v1"]
    fixtures = list(BY_ID.values())
    items = [GenerationItem(f.problem_id, f.question, FIXTURE_DATASET, FIXTURE_REVISION, None, f"grp_{f.fixture_id}",
                            f.fixture_id) for f in fixtures]
    sampling = SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=FIXTURE_MAX_NEW_TOKENS)
    spec = CollectionSpec(mode="test", namespace="test", synthetic=True, experiment_key="unassigned_fixtures",
                          dataset_id=None, source="fixtures:v1", source_digest="v1", model_id="tiny_llama_4l",
                          model_revision=None, tokenizer_revision=None, template_id="tiny_test_v1",
                          template_sha256=template_sha256("tiny_test_v1", template, tok.chat_template),
                          sampling=sampling, samples_per_question=1, base_seed=0, backend="scripted_fixture",
                          precision="fp32", max_prompt_tokens=256, max_context_tokens=512)
    gen = collect(registry=registry, spec=spec, backend=ScriptedBackend(tok, {f.problem_id: f.text for f in fixtures}),
                  tokenizer=tok, template=template, artifact_root=tmp_path / "gen", max_questions=None, batch_size=4,
                  shard_size=8, max_attempts=1, budget=Budget(), items=items)
    traces = {t.trace_id: t for t in iter_traces(gen.run_dir)}
    by_fixture = {t.synthetic_fixture_id: t for t in traces.values()}
    assert len(traces) == len(fixtures) and all(t.duplicate_group_id for t in traces.values())

    # -- 2. candidate screening (signals only) ------------------------------------------------------------------
    scfg = ScreeningConfig(long_distance_chars=2000)
    screenings = {tid: screen_trace(t, natural_source(t), config=scfg, provenance=P) for tid, t in traces.items()}
    cats = {t.synthetic_fixture_id: {c.category for c in screenings[t.trace_id].candidates} for t in traces.values()}
    assert "successful_direct_repair" in cats["local_correction"]
    assert "truncated_trace" in cats["truncated"]
    assert all(s.is_ground_truth is False for s in screenings.values())

    # -- 3. sampling: active development first, acceptance excludes its groups, plus an enrichment set ----------
    scr = list(screenings.values())
    dev = active_sample(scr, n=1, seed=3, provenance=P, score=lambda s: float(len(s.candidates)))
    units = [SamplingUnit(unit_id=t.trace_id, problem_id=t.problem_id, group_id=t.duplicate_group_id,
                          source_kind="natural_discovery", stratum="truncated" if t.truncated else "complete")
             for t in traces.values()]
    acc = probability_sample(units, per_stratum={"complete": 2}, seed=1, provenance=P,
                             exclude_groups=sample_groups([dev]))
    check_sample_isolation([acc], [dev])
    enr = enrichment_sample(scr, per_category={"harmful_revision": 1}, seed=2, provenance=P,
                            exclude_groups=sample_groups([dev, acc]))
    assert all(i.inclusion_probability is not None for i in acc.items)
    assert all(i.inclusion_probability is None for i in [*dev.items, *enr.items])
    # make sure the acceptance pool starts with the trace whose responses are scripted below
    local = by_fixture["local_correction"]
    acc_items = sorted(acc.items, key=lambda i: i.unit_id != local.trace_id)
    if acc_items[0].unit_id != local.trace_id:
        pytest.skip("seeded sample did not include the scripted trace")  # pragma: no cover - fixed seed includes it

    # -- 4. human assignment -------------------------------------------------------------------------------------
    cfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="rubric-dev-v1",
                           purposes={"development": PurposeSpec(mode="paired", per_participant=1),
                                     "acceptance": PurposeSpec(mode="paired", per_participant=1)})
    plan = plan_assignments(cfg, {"development": dev.items, "acceptance": acc_items[:1]}, provenance=P)
    assert plan.summary["acceptance"].unique_items == 1 and plan.summary["acceptance"].assignments == 2

    # -- 5. blind export --------------------------------------------------------------------------------------------
    tcfg = TaskConfig(rubric_version="rubric-dev-v1")
    problems = {f.problem_id: f.question for f in fixtures}
    exports = {p: export_tasks(plan, p, traces, problems, config=tcfg) for p in plan.participants}
    for p, tasks in exports.items():
        dump = json.dumps(tasks)
        assert local.trace_id not in dump and "acceptance" not in dump and "candidate" not in dump
    acc_task = {p: next(t for t, a in zip(exports[p], plan.for_participant(p)) if a.purpose == "acceptance")
                for p in plan.participants}
    seg_texts = [s["text"] for s in acc_task["P01"]["segments"]]
    assert "".join(seg_texts) == local.generated_text

    # -- 6. independent responses: P01 native JSON, P02 through Label Studio ----------------------------------------
    p01 = {"rubric_version": "rubric-dev-v1", "abstain": None, "events": [
        ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("r1", "explicit_recognition", q(1, "Wait,")),
        ev("a1", "correction_attempt", q(1, "3 + 4 = 7")), ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
        "relations": [rel("r1", "e1", "recognizes"), rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"),
                      rel("o1", "a1", "realized_by")]}
    r01 = HumanResponse(task_id=acc_task["P01"]["task_id"], participant_id="P01", rubric_version="rubric-dev-v1",
                        started_at=T0, submitted_at=T0 + timedelta(minutes=6), active_seconds=330.0, output=p01)
    s0, s1 = seg_texts[0], seg_texts[1]

    def region(rid, seg, text_, kind, eid):
        start = (s0 if seg == 0 else s1).index(text_)
        return [{"id": rid, "type": "paragraphlabels", "from_name": "kind", "to_name": "trace",
                 "value": {"start": seg, "end": seg, "startOffset": start, "endOffset": start + len(text_),
                           "paragraphlabels": [kind]}},
                {"id": rid, "type": "textarea", "from_name": "event_id", "to_name": "trace", "value": {"text": [eid]}},
                *([{"id": rid, "type": "choices", "from_name": "commitment", "to_name": "trace",
                    "value": {"choices": ["committed"]}}] if kind == "original_error" else [])]

    ls_tasks = to_label_studio_tasks([acc_task["P02"]])
    ls_export = [{**ls_tasks[0], "annotations": [{"completed_by": 2, "lead_time": 250.0,
                                                  "created_at": "2026-12-01T09:30:00Z", "result": [
        *region("x1", 0, "3 + 4 = 8", "original_error", "e1"), *region("x2", 1, "3 + 4 = 7", "correction_attempt", "a1"),
        *region("x3", 1, "3 + 4 = 7, not 8.", "failed_recovery", "o1"),
        {"type": "relation", "from_id": "x2", "to_id": "x1", "direction": "right", "labels": ["attempts_repair"]},
        {"type": "relation", "from_id": "x3", "to_id": "x1", "direction": "right", "labels": ["outcome_of"]},
        {"type": "relation", "from_id": "x3", "to_id": "x2", "direction": "right", "labels": ["realized_by"]},
        {"id": "t", "type": "choices", "from_name": "task_status", "to_name": "trace", "value": {"choices": ["annotate"]}},
    ]}]}]
    (r02,) = from_label_studio(ls_export, {acc_task["P02"]["task_id"]: acc_task["P02"]}, {2: "P02"})

    # -- 7. evidence validation against the original generation record -----------------------------------------
    adapter = hf_byte_level_adapter(tok, "tiny_tokenizer")
    item = ItemContext(trace=local, source=natural_source(local),
                       final_answer=FinalAnswerVerification(status="correct", method="mock", extracted_answer="7"))
    store = HumanAnnotationStore(tmp_path / "human", plan)
    subs = [submission_from_response(r, plan=plan, item=item, config=tcfg, provenance=P, adapter=adapter)
            for r in (r01, r02)]
    for s in subs:
        validate_against_trace(s.annotation, local)
        assert s.annotation.coordinates.token_alignment_status == "verified"
        for e in s.annotation.events:
            for sp in e.evidence:
                assert local.generated_text[sp.char_start:sp.char_end] == sp.quote
                assert local.full_token_ids[sp.full_token_start:sp.full_token_end] == \
                    local.generated_token_ids[sp.token_start:sp.token_end]
    store.submit(subs[0])
    with pytest.raises(IndependenceError):
        store.view_for("P01", local.trace_id)                   # P02 has not submitted yet
    store.submit(subs[1])

    # -- 8. adjudication -------------------------------------------------------------------------------------------
    both = store.for_adjudication(local.trace_id)
    dis = find_disagreements(both)
    assert {d["category"] for d in dis} >= {"event_missing", "kind", "error_resolution"}
    res = [{"disagreement_id": d["disagreement_id"], "decision": "adopt_one", "adopted_submission_id": subs[0].submission_id,
            "reviewer_comment": "segment 1 replaces 8 by the correct 7",
            "mathematical_justification": "3 + 4 = 7; the revised value is correct and the error is repaired"}
           for d in dis]
    adj = adjudicate(both, plan_id=plan.plan_id, resolutions=res, adjudicators=["P03"], item=item, config=tcfg,
                     completed_at=T0 + timedelta(hours=2), provenance=P, adopt_submission_id=subs[0].submission_id,
                     rubric_change_refs=["rubric-dev-v1"])
    store.record_adjudication(adj)

    # -- 9. validated annotation record --------------------------------------------------------------------------
    final = adj.adjudicated_annotation
    validate_against_trace(final, local)
    assert final.review_status == "adjudicated" and final.judge.backend_kind == "human"
    assert [s.annotation for s in store.submissions()] == [subs[0].annotation, subs[1].annotation]   # originals kept
    pop = assign_population(final, include_incomplete=False)
    assert pop.quota_class == "successful_correction"
    assert count_natural_quota([(natural_source(local), pop)])["successful_correction"] == 1
