"""Stage 5C rubric versioning (no silent drift), worked examples as valid annotations, calibration rounds."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments
from selfcorr.annotation.human.calibration import build_round, disagreement_trend
from selfcorr.annotation.human.tasks import ItemContext, TaskConfig, submission_from_response, task_id_for
from selfcorr.annotation.labels import assign_population
from selfcorr.annotation.rubric_examples import EXAMPLES, PROVENANCE, judge_output
from selfcorr.annotation.rubrics import RubricDriftError, check_acceptance_rubric, load_registry, verify_rubric
from selfcorr.annotation.sources import natural_source
from selfcorr.contracts.calibration import CalibrationRound
from selfcorr.contracts.human_validation import HumanResponse, SampleItem
from selfcorr.contracts.trace_annotation import FinalAnswerVerification
from selfcorr.errors import SchemaError
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, annotate_text, provenance_record, run_config, synthetic_trace, toy_vocab

P = provenance_record()
T0 = datetime(2026, 12, 4, tzinfo=timezone.utc)


def test_registered_rubrics_match_their_documents(repo_root):
    reg = load_registry()
    assert set(reg) >= {"rubric-dev-v1", "rubric-dev-v2"}
    for version in reg:
        verify_rubric(version, root=repo_root)
    hv = yaml.safe_load((repo_root / "configs/annotation/human_validation.yaml").read_text(encoding="utf-8"))
    ann = yaml.safe_load((repo_root / "configs/annotation/annotation.yaml").read_text(encoding="utf-8"))
    assert hv["rubric_version"] == ann["rubric_version"] == "rubric-dev-v2" and reg["rubric-dev-v2"]["status"] == "development"


def test_editing_a_rubric_without_a_new_version_is_detected(tmp_path, repo_root):
    root = tmp_path / "repo"
    (root / "docs/rubrics").mkdir(parents=True)
    for f in ("rubric-dev-v1.md", "rubric-dev-v2.md"):
        shutil.copy(repo_root / "docs/rubrics" / f, root / "docs/rubrics" / f)
    reg = load_registry()
    verify_rubric("rubric-dev-v2", registry=reg, root=root)
    p = root / "docs/rubrics/rubric-dev-v2.md"
    p.write_text(p.read_text(encoding="utf-8").replace("E02", "E2", 1), encoding="utf-8")
    with pytest.raises(RubricDriftError, match="without a new rubric version"):
        verify_rubric("rubric-dev-v2", registry=reg, root=root)
    sha = reg["rubric-dev-v1"]["sha256"]
    check_acceptance_rubric("rubric-dev-v1", sha, ["rubric-dev-v1"], registry=reg, root=repo_root)
    with pytest.raises(RubricDriftError, match="not the frozen"):
        check_acceptance_rubric("rubric-dev-v1", sha, ["rubric-dev-v1", "rubric-dev-v2"], registry=reg, root=repo_root)
    with pytest.raises(RubricDriftError, match="unknown rubric"):
        verify_rubric("rubric-dev-v9", registry=reg, root=repo_root)


def test_crlf_checkouts_hash_identically(tmp_path, repo_root):
    from selfcorr.annotation.rubrics import rubric_text_sha256

    src = (repo_root / "docs/rubrics/rubric-dev-v2.md").read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "lf.md").write_bytes(src)
    (tmp_path / "crlf.md").write_bytes(src.replace(b"\n", b"\r\n"))
    assert rubric_text_sha256(tmp_path / "lf.md") == rubric_text_sha256(tmp_path / "crlf.md")


@pytest.mark.parametrize("ex", EXAMPLES, ids=[e.example_id for e in EXAMPLES])
def test_worked_examples_are_valid_annotations_with_stated_populations(ex, tmp_path):
    assert ex.provenance == PROVENANCE and "not a human-validated" in ex.provenance
    res, _ = annotate_text(ex.text, response=json.dumps(judge_output(ex)), raw_root=tmp_path,
                           config=run_config(rubric_version="rubric-dev-v2"),
                           final=FinalAnswerVerification(status=ex.final_answer, method="mock"), termination=ex.termination,
                           max_new_tokens=len(ex.text.encode()) if ex.termination == "max_new_tokens" else 4096)
    assert res.status == "annotated", res.detail
    assert assign_population(res.record, include_incomplete=True).quota_class == ex.expected_population


def test_worked_examples_cover_all_requested_topics():
    topics = " ".join(e.topic for e in EXAMPLES)
    for needed in ("propagated", "invalid reasoning", "valid reasoning", "exploratory", "implicit", "explicit",
                   "false recognition", "verification", "multiple attempts", "alternative", "partial and failed",
                   "harmful", "independent error", "wrong final answer", "long-distance", "truncated", "uncertain"):
        assert needed in topics, needed


def _calibration_subs(rubric="rubric-dev-v2"):
    v = toy_vocab()
    text = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
    trace = synthetic_trace(text, v.encode(text))
    acfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version=rubric,
                            purposes={"calibration": PurposeSpec(mode="shared", per_participant=1)})
    plan = plan_assignments(acfg, {"calibration": [SampleItem(unit_id=trace.trace_id, group_id="grp_a",
                                                              source_kind="natural_discovery", selection_reasons=["c"], rank=0)]},
                            provenance=P)
    from selfcorr.testing.annotation_fixtures import ev, q, rel

    outs = {
        "P01": [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
                ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
        "P02": [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
                ev("o1", "failed_recovery", q(1, "3 + 4 = 7, not 8."))],
    }
    rels = [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")]
    subs = []
    for who, events in outs.items():
        a = plan.for_participant(who)[0]
        r = HumanResponse(task_id=task_id_for(a), participant_id=who, rubric_version=rubric, submitted_at=T0,
                          output={"rubric_version": rubric, "abstain": None, "events": events, "relations": rels})
        subs.append(submission_from_response(r, plan=plan, item=ItemContext(trace, natural_source(trace), MOCK_CORRECT),
                                             config=TaskConfig(rubric_version=rubric), provenance=P, adapter=v.adapter))
    return plan, trace, subs


def test_calibration_round_records_agreement_feedback_and_proposals():
    plan, trace, subs = _calibration_subs()
    r0 = build_round(round_index=0, rubric_version="rubric-dev-v2", rubric_sha256="f" * 64, plan_id=plan.plan_id,
                     item_ids=[trace.trace_id], submissions=subs, closed_at=T0 + timedelta(days=1), provenance=P,
                     feedback=[{"participant_id": "P02", "item_id": trace.trace_id, "category": "unclear_definition",
                                "text": "partial vs failed is unclear when the value changes but stays wrong"}],
                     proposals=[{"proposal_id": "rc1", "description": "add a failed-vs-partial example",
                                 "motivated_by": ["kind", "error_resolution"], "decision": "accepted",
                                 "resulting_version": "rubric-dev-v3"}])
    assert r0.status == "closed" and r0.disagreement_counts["kind"] >= 1
    assert r0.agreement["annotator_pairs"] == 1 and 0 < r0.agreement["mean_event_f1"] <= 1
    assert CalibrationRound.from_json(r0.to_json()) == r0
    r1 = r0.model_copy(update={"round_index": 1, "disagreement_counts": {"kind": 0}})
    assert disagreement_trend([r1, r0])["kind"] == [r0.disagreement_counts["kind"], 0]
    with pytest.raises(SchemaError, match="new rubric version"):
        CalibrationRound.from_dict({**r0.to_dict(), "rubric_change_proposals": [
            {"proposal_id": "rc2", "description": "edit in place", "motivated_by": ["kind"], "decision": "accepted",
             "resulting_version": "rubric-dev-v2"}]})
    with pytest.raises(SchemaError, match="closed round"):
        CalibrationRound.from_dict({**r0.to_dict(), "agreement": {}})
    with pytest.raises(ValueError, match="another rubric"):
        build_round(round_index=2, rubric_version="rubric-dev-v1", rubric_sha256="f" * 64, plan_id=plan.plan_id,
                    item_ids=[trace.trace_id], submissions=subs, provenance=P)
