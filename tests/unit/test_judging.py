"""Stage 5C judge interoperability: audited capabilities, step-verifier adapters (no invented labels), the three
experimental architectures, escalation (no majority voting) and model-judge annotation of external records."""

from __future__ import annotations

import pytest

from selfcorr.annotation.escalation import AnnotationDecision, EscalationPolicy, evaluate_triggers, load_escalation_policy
from selfcorr.annotation.external import AdapterContext, processbench
from selfcorr.annotation.judges import ScriptedJudgeBackend
from selfcorr.annotation.judging.architectures import Stage, run_multi_stage, run_unified, run_verifier_plus_behavior
from selfcorr.annotation.judging.capabilities import CATALOGUE, CATALOGUE_BY_ID
from selfcorr.annotation.judging.semantic import annotate_external
from selfcorr.annotation.judging.verifiers import (
    VerifierParseError,
    cross_check,
    from_step_scores,
    parse_genprm_steps,
    parse_processbench_critique,
    parse_thinkprm,
)
from selfcorr.annotation.pipeline import RawResponseStore
from selfcorr.contracts.semantic_annotation import SemanticAnnotation
from selfcorr.errors import ConfigError, SchemaError
from selfcorr.testing import external_fixtures as xf
from selfcorr.testing.annotation_fixtures import annotate_text, ev, judge_json, provenance_record, q, rel, run_config

P = provenance_record()
TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
REPAIR = ([ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
           ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
          [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")])


def _policy(**over) -> EscalationPolicy:
    data = load_escalation_policy().model_dump()
    data.update(over)
    return EscalationPolicy(**data)


def test_catalogue_distinguishes_output_kinds_and_selects_nothing():
    assert all(s.production_selected is False for s in CATALOGUE)
    prms = [s for s in CATALOGUE if s.family == "math_process_verifier"]
    assert prms and not any(s.structured for s in prms)            # PRMs never claim our full taxonomy
    assert CATALOGUE_BY_ID["genprm-7b"].requires_code_execution     # sandbox required (D-017)
    assert "pads" in CATALOGUE_BY_ID["thinkprm-7b"].notes and CATALOGUE_BY_ID["thinkprm-7b"].upstream.license == "MIT"
    assert CATALOGUE_BY_ID["spare-style-reference-guided"].reference_conditions == ["solution_guided"]


def test_processbench_critique_parser():
    v = parse_processbench_critique("... the first wrong paragraph is \\boxed{1}", 3)
    assert [x.label for x in v.verdicts] == ["valid", "invalid", "unlabelled"] and v.earliest_error == 1
    assert [x.label for x in parse_processbench_critique("\\boxed{-1}", 2).verdicts] == ["valid", "valid"]
    with pytest.raises(VerifierParseError):
        parse_processbench_critique("no box", 2)
    with pytest.raises(VerifierParseError):
        parse_processbench_critique("\\boxed{5}", 2)


def test_genprm_and_thinkprm_parsers_never_pad_labels():
    g = parse_genprm_steps(["<analyze>ok</analyze><output>**Judgement**: $\\boxed{Yes}$", "**Judgement**: $\\boxed{No}$",
                            "no verdict"], scores=[0.9, 0.1, None])
    assert [x.label for x in g.verdicts] == ["valid", "invalid", "unlabelled"] and g.verdicts[0].score == 0.9
    t = parse_thinkprm("Step 1: fine \\boxed{correct}\nStep 2: wrong sum \\boxed{incorrect}\nIs the solution correct? No", 4)
    assert [x.label for x in t.verdicts] == ["valid", "invalid", "unlabelled", "unlabelled"]
    assert any("not reproduced" in x for x in t.limitations)
    s = from_step_scores([0.9, 0.2], "spare-prm")
    assert {x.label for x in s.verdicts} == {"unlabelled"}               # no reviewed threshold, no labels


def test_cross_check_flags_disagreements_without_editing_events(tmp_path):
    res, _ = annotate_text(TEXT, *REPAIR, raw_root=tmp_path)
    ann = res.record
    v = parse_processbench_critique("\\boxed{-1}", len(ann.segmentation.segments))
    flags = cross_check(v, ann)
    assert flags == ["verifier_valid_annotated_error:0"]
    assert len(res.record.events) == 3
    with pytest.raises(VerifierParseError, match="segments"):
        cross_check(parse_processbench_critique("\\boxed{-1}", 2), ann)


def test_architectures_and_escalation_states(tmp_path):
    good, _ = annotate_text(TEXT, *REPAIR, raw_root=tmp_path / "g")
    unsure, _ = annotate_text(TEXT, [ev("q1", "uncertain_validity", q(0, "3 + 4 = 8"), commitment="uncertain")], [],
                              raw_root=tmp_path / "u")
    pol = _policy()
    r = run_unified("item", "trace-x", lambda item: good.record, pol, provenance=P)
    assert r.decision.final_state == "accepted" and r.accepted is good.record
    n = len(good.record.segmentation.segments)
    r2 = run_verifier_plus_behavior("item", "trace-x", lambda i: good.record,
                                    lambda i: parse_processbench_critique("\\boxed{-1}", n), pol, provenance=P)
    assert r2.decision.final_state == "unresolved" and r2.decision.history[0].route == "specialized_judge"
    # multi-stage: verifier disagreement escalates to the next stage, whose answer is accepted
    r3 = run_multi_stage("item", "trace-x", [Stage("cheap", lambda i: good.record,
                                                   lambda i: parse_processbench_critique("\\boxed{-1}", n)),
                                             Stage("strong", lambda i: good.record)], pol, provenance=P)
    assert [h.state for h in r3.decision.history] == ["escalated", "accepted"]
    assert len(r3.decision.stage_annotation_ids) == 2                  # every response kept
    r4 = run_unified("item", "trace-x", lambda i: unsure.record, pol, provenance=P)
    assert r4.decision.final_state == "escalated" and r4.decision.final_route == "human_review"
    r5 = run_unified("item", "trace-x", lambda i: None, pol, provenance=P)
    assert r5.decision.final_state == "escalated" and r5.decision.history[0].triggers[0].trigger == "invalid_response"


def test_disagreement_is_never_resolved_by_vote(tmp_path):
    a, _ = annotate_text(TEXT, *REPAIR, raw_root=tmp_path / "a")
    b, _ = annotate_text(TEXT, [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("u1", "unresolved_error")],
                         [rel("u1", "e1", "outcome_of")], raw_root=tmp_path / "b")
    triggers = {k: v.model_dump() for k, v in _policy().triggers.items()}
    triggers["multiple_interpretations"] = {"enabled": True, "route": "human_review", "threshold": 0.2}
    triggers["rare_category"] = {"enabled": True, "route": "specialized_judge"}   # forces stage 1 to escalate
    pol = _policy(triggers=triggers, rare_kinds=["successful_direct_repair"])
    r = run_multi_stage("item", "trace-x", [Stage("one", lambda i: a.record), Stage("two", lambda i: b.record),
                                            Stage("three", lambda i: a.record)], pol, provenance=P)
    assert r.decision.history[1].triggers[0].trigger == "multiple_interpretations"
    assert r.decision.final_state == "escalated" and r.decision.final_route == "human_review"
    assert r.decision.accepted_annotation_id is None                    # 2-of-3 agreement is not accepted as truth
    assert len(r.decision.stage_annotation_ids) == 2                    # stage three never ran: a human decides


def test_threshold_triggers_refuse_unset_thresholds_and_audits_are_seeded(tmp_path):
    triggers = {k: v.model_dump() for k, v in _policy().triggers.items()}
    triggers["multiple_interpretations"] = {"enabled": True, "threshold": None}
    pol = _policy(triggers=triggers)
    with pytest.raises(ConfigError, match="no reviewed threshold"):
        evaluate_triggers(None, pol)
    good, _ = annotate_text(TEXT, *REPAIR, raw_root=tmp_path)
    assert not any(run_unified("i", f"s{k}", lambda i: good.record, _policy(), provenance=P).decision.audit_selected
                   for k in range(20))                                   # audit rate unset: no audits
    audited = [run_unified("i", f"s{k}", lambda i: good.record, _policy(random_audit_rate=0.5), provenance=P)
               .decision.audit_selected for k in range(40)]
    assert 0 < sum(audited) < 40
    dec = run_unified("i", "s0", lambda i: good.record, _policy(), provenance=P).decision
    with pytest.raises(SchemaError):
        AnnotationDecision.from_dict({**dec.to_dict(), "accepted_annotation_id": None})


def test_model_judge_annotates_external_records_semantically(tmp_path):
    ctx = AdapterContext.create(P)
    (rec,) = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "m.json", xf.processbench_rows()[:1]), "olympiadbench"))
    resp = judge_json([ev("e1", "original_error", q(1, "$2 + 12 = 15$")), ev("a1", "correction_attempt", q(2, "$2 + 12 = 14$")),
                       ev("o1", "successful_direct_repair", q(2, "$2 + 12 = 14$"))],
                      [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")])
    out = annotate_external(rec, config=run_config(), backend=ScriptedJudgeBackend({rec.external_record_id: resp}),
                            raw_store=RawResponseStore(tmp_path / "raw"), provenance=P)
    assert isinstance(out, SemanticAnnotation) and out.status == "annotated" and out.subject_id == rec.external_record_id
    assert all(s.token_start is None for e in out.events for s in e.evidence)
    tiny = run_config(judge={"context_window_tokens": 300, "max_output_tokens": 100})
    deferred = annotate_external(rec, config=tiny, backend=ScriptedJudgeBackend({}), raw_store=RawResponseStore(tmp_path / "r2"),
                                 provenance=P)
    assert deferred.status == "deferred" and "context_overflow" in deferred.status_reason
    guided = run_config(reference_condition="solution_guided")
    d2 = annotate_external(rec, config=guided, backend=ScriptedJudgeBackend({}), raw_store=RawResponseStore(tmp_path / "r3"),
                           provenance=P)
    assert d2.status == "deferred"                                      # ProcessBench ships no reference solution
