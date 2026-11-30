"""Stage 5C offline smoke test:

generation -> screening -> sampling -> independent human annotations (native file + browser-tool file) ->
adjudication -> candidate judge annotations (unified and verifier-plus-behaviour architectures, scripted) ->
lifecycle partition -> exploratory benchmark -> freeze -> independent acceptance (event matching, per-dimension
metrics, group bootstrap) -> readiness report (production stays blocked).

All annotations and judge outputs are hand-written synthetic fixtures; the numbers produced say nothing about real
judges. The freeze thresholds below are test-only values in the test namespace, not proposals.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("torch", reason="the Stage 4 generation path needs the 'models' extra")
pytest.importorskip("transformers")

from selfcorr.annotation.alignment import hf_byte_level_adapter  # noqa: E402
from selfcorr.annotation.escalation import load_escalation_policy  # noqa: E402
from selfcorr.annotation.evaluation.benchmark import BenchItem, BenchmarkGrid, run_benchmark  # noqa: E402
from selfcorr.annotation.evaluation.metrics import EvalConfig, EvalItem  # noqa: E402
from selfcorr.annotation.human.adjudication import adjudicate, find_disagreements  # noqa: E402
from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments  # noqa: E402
from selfcorr.annotation.human.store import HumanAnnotationStore  # noqa: E402
from selfcorr.annotation.human.tasks import ItemContext, TaskConfig, export_tasks, submission_from_response  # noqa: E402
from selfcorr.annotation.human.webtool import import_tool_response, render_annotation_tool  # noqa: E402
from selfcorr.annotation.judges import AnnotationRunConfig, JudgeConfig, ScriptedJudgeBackend  # noqa: E402
from selfcorr.annotation.judging.architectures import run_unified, run_verifier_plus_behavior  # noqa: E402
from selfcorr.annotation.judging.verifiers import parse_processbench_critique  # noqa: E402
from selfcorr.annotation.lifecycle import build_freeze_manifest, build_partition  # noqa: E402
from selfcorr.annotation.pipeline import AnnotationContext, RawResponseStore, annotate_trace, validate_against_trace  # noqa: E402
from selfcorr.annotation.readiness import readiness_report  # noqa: E402
from selfcorr.annotation.rubric_examples import _locate  # noqa: E402
from selfcorr.annotation.rubrics import verify_rubric  # noqa: E402
from selfcorr.annotation.sampling import SamplingUnit, active_sample, check_sample_isolation, probability_sample, sample_groups  # noqa: E402
from selfcorr.annotation.screening import ScreeningConfig, screen_trace  # noqa: E402
from selfcorr.annotation.sources import natural_source  # noqa: E402
from selfcorr.contracts.common import SamplingParams  # noqa: E402
from selfcorr.contracts.human_validation import HumanResponse  # noqa: E402
from selfcorr.contracts.trace_annotation import FinalAnswerVerification  # noqa: E402
from selfcorr.generation.backends import ScriptedBackend  # noqa: E402
from selfcorr.generation.collection import Budget, CollectionSpec, GenerationItem, collect, iter_traces  # noqa: E402
from selfcorr.generation.models import tiny_tokenizer  # noqa: E402
from selfcorr.generation.prompts import load_generation_config, template_sha256  # noqa: E402
from selfcorr.testing.annotation_fixtures import provenance_record  # noqa: E402
from selfcorr.testing.reasoning_fixtures import BY_ID, FIXTURE_DATASET, FIXTURE_MAX_NEW_TOKENS, FIXTURE_REVISION  # noqa: E402

P = provenance_record()
T0 = datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)
RUBRIC = "rubric-dev-v2"
SPECS = {   # fixture -> (events [(id, kind, quote, commitment)], relations)
    "local_correction": ([("e1", "original_error", "3 + 4 = 8", "committed"), ("r1", "explicit_recognition", "Wait,", None),
                          ("a1", "correction_attempt", "3 + 4 = 7", None), ("o1", "successful_direct_repair", "3 + 4 = 7, not 8.", None)],
                         [("r1", "e1", "recognizes"), ("a1", "e1", "attempts_repair"), ("o1", "e1", "outcome_of"), ("o1", "a1", "realized_by")]),
    "failed_correction": ([("e1", "original_error", "12 × 3 = 34", "committed"), ("c1", "reconsideration", "Let me recheck:", None),
                           ("a1", "correction_attempt", "12 × 3 = 35", None), ("f1", "failed_recovery", "12 × 3 = 35", None)],
                          [("c1", "e1", "reconsiders"), ("a1", "e1", "attempts_repair"), ("f1", "e1", "outcome_of"), ("f1", "a1", "realized_by")]),
    "correct_to_incorrect": ([("f1", "false_recognition", "Actually,", None), ("a1", "correction_attempt", "5 × 6 = 36", None),
                              ("e1", "original_error", "5 × 6 = 36", "committed"), ("h1", "harmful_revision", "5 × 6 = 36", None),
                              ("u1", "unresolved_error", None, None)],
                             [("h1", "e1", "introduces"), ("h1", "a1", "realized_by"), ("u1", "e1", "outcome_of")]),
}


def output(text, spec, drop=()):
    events, rels = spec
    evs = [{"id": i, "kind": k, "commitment": c, "evidence": [] if qt is None else [_locate(text, qt)]}
           for i, k, qt, c in events if i not in drop]
    keep = {e["id"] for e in evs}
    return {"rubric_version": RUBRIC, "abstain": None, "events": evs,
            "relations": [{"source": s, "target": t, "kind": k} for s, t, k in rels if s in keep and t in keep]}


def test_stage5c_generation_to_readiness(registry, tmp_path):
    # 1. generation ------------------------------------------------------------------------------------------
    tok = tiny_tokenizer()
    template = load_generation_config()[0].prompt_templates["tiny_test_v1"]
    fixtures = [BY_ID[k] for k in SPECS]
    items = [GenerationItem(f.problem_id, f.question, FIXTURE_DATASET, FIXTURE_REVISION, None, f"grp_{f.fixture_id}",
                            f.fixture_id) for f in fixtures]
    spec = CollectionSpec(mode="test", namespace="test", synthetic=True, experiment_key="unassigned_fixtures",
                          dataset_id=None, source="fixtures:v1", source_digest="v1", model_id="tiny_llama_4l",
                          model_revision=None, tokenizer_revision=None, template_id="tiny_test_v1",
                          template_sha256=template_sha256("tiny_test_v1", template, tok.chat_template),
                          sampling=SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=FIXTURE_MAX_NEW_TOKENS),
                          samples_per_question=1, base_seed=0, backend="scripted_fixture", precision="fp32",
                          max_prompt_tokens=256, max_context_tokens=512)
    gen = collect(registry=registry, spec=spec, backend=ScriptedBackend(tok, {f.problem_id: f.text for f in fixtures}),
                  tokenizer=tok, template=template, artifact_root=tmp_path / "gen", max_questions=None, batch_size=4,
                  shard_size=8, max_attempts=1, budget=Budget(), items=items)
    traces = {t.synthetic_fixture_id: t for t in iter_traces(gen.run_dir)}
    adapter = hf_byte_level_adapter(tok, "tiny_tokenizer")

    # 2. screening + 3. sampling (development first; acceptance excludes its groups) ---------------------------
    scr = {k: screen_trace(t, natural_source(t), config=ScreeningConfig(), provenance=P) for k, t in traces.items()}
    assert all(s.is_ground_truth is False for s in scr.values())
    dev = active_sample([scr["correct_to_incorrect"]], n=1, seed=0, provenance=P)
    units = [SamplingUnit(unit_id=traces[k].trace_id, group_id=traces[k].duplicate_group_id, source_kind="natural_discovery")
             for k in ("local_correction", "failed_correction")]
    acc = probability_sample(units, n=2, seed=0, provenance=P, exclude_groups=sample_groups([dev]))
    check_sample_isolation([acc], [dev])

    # 4. independent human annotations ------------------------------------------------------------------------
    plan = plan_assignments(AssignmentConfig(participants=participants(2), seed=0, rubric_version=RUBRIC, purposes={
        "development": PurposeSpec(mode="paired", per_participant=1), "acceptance": PurposeSpec(mode="paired", per_participant=2)}),
        {"development": dev.items, "acceptance": acc.items}, provenance=P)
    tcfg = TaskConfig(rubric_version=RUBRIC)
    by_id = {t.trace_id: (k, t) for k, t in traces.items()}
    problems = {f.problem_id: f.question for f in fixtures}
    tasks = {p: export_tasks(plan, p, {t.trace_id: t for t in traces.values()}, problems, config=tcfg) for p in plan.participants}
    render_annotation_tool(tasks["P01"], "P01", tmp_path / "tool_P01.html")          # what P01 would open
    store = HumanAnnotationStore(tmp_path / "human", plan)
    items_ctx = {t.trace_id: ItemContext(t, natural_source(t), FinalAnswerVerification(status="correct", method="mock"))
                 for t in traces.values()}
    for p in plan.participants:
        for a, task in zip(plan.for_participant(p), tasks[p]):
            k, t = by_id[a.item_id]
            drop = ("c1",) if (p == "P02" and k == "failed_correction") else ()          # one genuine disagreement
            out = output(t.generated_text, SPECS[k], drop)
            if p == "P01":                                                                # exported from the browser tool
                f = tmp_path / f"resp_{task['task_id']}.json"
                f.write_text(json.dumps({"task_id": task["task_id"], "participant_id": p, "rubric_version": RUBRIC,
                                         "submitted_at": T0.isoformat(), "output": out, "interface": "native_json"}),
                             encoding="utf-8")
                sub = import_tool_response(f, plan=plan, item=items_ctx[a.item_id], config=tcfg, provenance=P, adapter=adapter)
            else:
                resp = HumanResponse(task_id=task["task_id"], participant_id=p, rubric_version=RUBRIC,
                                     submitted_at=T0 + timedelta(minutes=3), output=out)
                sub = submission_from_response(resp, plan=plan, item=items_ctx[a.item_id], config=tcfg, provenance=P,
                                               adapter=adapter)
            validate_against_trace(sub.annotation, items_ctx[a.item_id].trace)
            store.submit(sub)

    # 5. adjudication -> references ---------------------------------------------------------------------------
    refs = {}
    for tid in {a.item_id for a in plan.assignments}:
        subs = store.for_adjudication(tid)
        dis = find_disagreements(subs)
        p01 = next(s for s in subs if s.participant_id == "P01")
        adj = adjudicate(subs, plan_id=plan.plan_id, adjudicators=["P03"], item=items_ctx[tid], config=tcfg,
                         completed_at=T0 + timedelta(hours=1), provenance=P,
                         adopt_submission_id=p01.submission_id if dis else None,
                         resolutions=[{"disagreement_id": d["disagreement_id"], "decision": "adopt_one",
                                       "adopted_submission_id": p01.submission_id,
                                       "mathematical_justification": "the recheck phrase questions the earlier product"} for d in dis])
        store.record_adjudication(adj)
        refs[tid] = adj.adjudicated_annotation
    assert any(a.outcome == "resolved" for a in store.adjudications())

    # 6. candidate judges (scripted), two architectures --------------------------------------------------------
    judge_cfg = AnnotationRunConfig(rubric_version=RUBRIC, prompt_template_id="selfcorr-annotation-dev-v1",
                                    reference_condition="reference_free", strategy="full_trace", max_attempts=2,
                                    judge=JudgeConfig(backend_kind="scripted", context_window_tokens=100_000,
                                                      max_output_tokens=4096, token_counting="utf8_bytes_upper_bound"))
    raw = RawResponseStore(tmp_path / "raw")

    def judge(drop_kinds):
        responses = {t.trace_id: json.dumps(output(t.generated_text, SPECS[k],
                                                   [e[0] for e in SPECS[k][0] if e[1] in drop_kinds]))
                     for k, t in traces.items()}
        backend = ScriptedJudgeBackend(responses)
        return lambda ctx: annotate_trace(ctx.trace, AnnotationContext("q", ctx.final_answer), config=judge_cfg,
                                          backend=backend, raw_store=raw, provenance=P, adapter=adapter).record

    judge_a, judge_b = judge(()), judge(("reconsideration", "explicit_recognition"))
    policy = load_escalation_policy()
    ctx_l = items_ctx[traces["local_correction"].trace_id]
    unified = run_unified(ctx_l, ctx_l.trace.trace_id, judge_a, policy, provenance=P)
    assert unified.decision.final_state == "accepted"
    n = len(unified.accepted.segmentation.segments)
    vpb = run_verifier_plus_behavior(ctx_l, ctx_l.trace.trace_id, judge_a,
                                     lambda i: parse_processbench_critique(f"\\boxed{{{n - 1}}}", n), policy, provenance=P)
    assert vpb.decision.final_state == "unresolved" and vpb.decision.history[0].triggers  # verifier disagreed: escalated

    # 7. lifecycle partition, exploratory benchmark, freeze, independent acceptance ---------------------------
    roles = {traces["correct_to_incorrect"].trace_id: "judge_development",
             traces["local_correction"].trace_id: "independent_acceptance",
             traces["failed_correction"].trace_id: "independent_acceptance"}
    part = build_partition([{"item_id": tid, "source_kind": "natural_discovery", "problem_text": problems[t.problem_id],
                             "duplicate_group_id": t.duplicate_group_id} for tid, (_, t) in by_id.items()], roles, provenance=P)

    def bench(role):
        return [BenchItem(item=items_ctx[tid], eval_item=EvalItem(item_id=tid, group_id=by_id[tid][1].duplicate_group_id,
                                                                  reference=refs[tid], role=role))
                for tid, r in roles.items() if r == role]

    systems = {"judge-a": judge_a, "judge-b": judge_b}
    ecfg = EvalConfig(n_boot=100, seed=0)
    explore = run_benchmark(BenchmarkGrid(judges=["judge-a", "judge-b"]), bench("judge_development"),
                            lambda cell, rep: systems[cell["judge"]], phase="exploratory", partition=part, eval_config=ecfg)
    assert len(explore["comparisons"]) == 1
    components = {"judge": {"architecture": "unified", "components": [{"judge_id": "judge-a", "backend_kind": "scripted"}]},
                  "prompt_template_id": "selfcorr-annotation-dev-v1", "prompt_template_sha256": "0" * 64,
                  "rubric_version": RUBRIC, "rubric_sha256": verify_rubric(RUBRIC), "strategy": "full_trace",
                  "reference_condition": "reference_free", "inference": {}, "evaluation_config_digest": ecfg.digest(),
                  "acceptance_thresholds": {"test_only_placeholder": 0.0}, "escalation_policy_digest": policy.digest(),
                  "selected_on": ["judge_development"]}
    manifest = build_freeze_manifest(components, frozen_at=T0, provenance=P)
    accepted = run_benchmark(BenchmarkGrid(judges=["judge-b"]), bench("independent_acceptance"),
                             lambda cell, rep: systems["judge-b"], phase="acceptance", partition=part, eval_config=ecfg,
                             manifest=manifest, current_components=components)
    rep = accepted["cells"][0]["reports"][0]
    beh = rep["all_items"]["behavior"]
    assert rep["report_kind"] == "independent_acceptance" and rep["n_groups"] == 2
    assert beh["explicit_recognition"]["recall"] == 0.0 and beh["correction_attempt"]["f1"] == 1.0  # B misses recognitions
    assert rep["all_items"]["validity"]["committed_error_detection"]["f1"] == 1.0
    assert rep["localization"]["matched_events"] > 0 and rep["coverage"]["completion_rate"] == 1.0

    # 8. readiness: synthetic success never makes production ready -------------------------------------------
    ready = readiness_report(offline_suite={"passed": 1, "failed": 0}, adjudications=store.adjudications(),
                             freeze_manifest=manifest, acceptance_reports=[rep])
    assert ready["production_annotation_allowed"] is False
    assert {c["id"]: c["status"] for c in ready["levels"]["independent_acceptance"]}["freeze_manifest"] != "pass"
