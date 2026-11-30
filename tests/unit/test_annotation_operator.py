"""Stage 5C operator CLI: render a participant page from record files, import an exported response into the
append-only store, and refuse the adjudication page until every independent submission exists."""

from __future__ import annotations

import json

import pytest

from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments
from selfcorr.annotation.human.operator import main, operator_provenance
from selfcorr.annotation.human.tasks import task_id_for
from selfcorr.contracts.human_validation import SampleItem
from selfcorr.contracts.io import write_jsonl
from selfcorr.errors import IndependenceError
from selfcorr.testing import builders as b
from selfcorr.testing.annotation_fixtures import ev, provenance_record, q, synthetic_trace, toy_vocab

V = toy_vocab()


def test_operator_render_import_and_adjudication_gate(tmp_path, capsys):
    text = "We compute 3 + 4 = 7. So the answer is 7."
    trace = synthetic_trace(text, V.encode(text))
    problem = b.make_problem() if hasattr(b, "make_problem") else None
    plan = plan_assignments(AssignmentConfig(participants=participants(2), seed=0, rubric_version="rubric-dev-v2",
                                             purposes={"acceptance": PurposeSpec(mode="paired", per_participant=1)}),
                            {"acceptance": [SampleItem(unit_id=trace.trace_id, group_id="grp_a", source_kind="natural_discovery",
                                                       selection_reasons=["t"], rank=0)]}, provenance=provenance_record())
    (tmp_path / "plan.json").write_text(plan.to_json(), encoding="utf-8")
    write_jsonl(tmp_path / "traces.jsonl", [trace])
    from selfcorr.contracts.problem import ProblemRecord

    prob = ProblemRecord.model_validate(b.problem_dict()) if problem is None else problem
    assert prob.problem_id == trace.problem_id
    write_jsonl(tmp_path / "problems.jsonl", [prob])
    common = ["--plan", str(tmp_path / "plan.json"), "--traces", str(tmp_path / "traces.jsonl")]
    assert main(["render", *common, "--problems", str(tmp_path / "problems.jsonl"), "--participant", "P01",
                 "--out", str(tmp_path / "P01.html")]) == 0
    assert (tmp_path / "P01.html").exists() and trace.trace_id not in (tmp_path / "P01.html").read_text(encoding="utf-8")
    a = plan.for_participant("P01")[0]
    resp = {"task_id": task_id_for(a), "participant_id": "P01", "rubric_version": "rubric-dev-v2",
            "submitted_at": "2026-12-01T10:00:00Z", "interface": "native_json",
            "output": {"rubric_version": "rubric-dev-v2", "abstain": None,
                       "events": [ev("v1", "verification", q(1, "So the answer is 7."))], "relations": []}}
    (tmp_path / "resp.json").write_text(json.dumps(resp), encoding="utf-8")
    assert main(["import", *common, "--response", str(tmp_path / "resp.json"), "--store", str(tmp_path / "store")]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("hsub_")
    with pytest.raises(IndependenceError, match="adjudication waits"):
        main(["adjudicate", *common, "--problems", str(tmp_path / "problems.jsonl"), "--item", trace.trace_id,
              "--store", str(tmp_path / "store"), "--adjudicator", "P03", "--out", str(tmp_path / "adj.html")])
    assert operator_provenance("test").namespace == "test"
