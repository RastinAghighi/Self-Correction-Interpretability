"""Stage 5C offline annotation tool: rendering (blind, script-safe embedding), rules generated from the contracts,
browser validation and quote selection executed under Node (automated logic tests, not browser usability), and
response/adjudication round trips through the canonical importers."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from selfcorr.annotation.human.assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments
from selfcorr.annotation.human.store import HumanAnnotationStore
from selfcorr.annotation.human.tasks import ItemContext, TaskConfig, export_tasks
from selfcorr.annotation.human.webtool import (
    ASSETS,
    adjudication_from_tool,
    import_tool_response,
    render_adjudication_tool,
    render_annotation_tool,
    required_relations,
    rules_payload,
)
from selfcorr.annotation.rubric_examples import EXAMPLES, judge_output
from selfcorr.annotation.sources import natural_source
from selfcorr.contracts.human_validation import SampleItem
from selfcorr.errors import IndependenceError
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, ev, provenance_record, q, rel, synthetic_trace, toy_vocab

NODE = shutil.which("node")
V = toy_vocab()
P = provenance_record()
TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7. </script><b>x</b>"
CFG = TaskConfig(rubric_version="rubric-dev-v2")


@pytest.fixture
def setup():
    trace = synthetic_trace(TEXT, V.encode(TEXT))
    acfg = AssignmentConfig(participants=participants(2), seed=0, rubric_version="rubric-dev-v2",
                            purposes={"acceptance": PurposeSpec(mode="paired", per_participant=1)})
    plan = plan_assignments(acfg, {"acceptance": [SampleItem(unit_id=trace.trace_id, group_id="grp_a",
                                                             source_kind="natural_discovery", selection_reasons=["t"], rank=0)]},
                            provenance=P)
    tasks = {p: export_tasks(plan, p, {trace.trace_id: trace}, {trace.problem_id: "What is 3 + 4?"}, config=CFG)
             for p in plan.participants}
    return trace, plan, tasks


def test_rules_match_the_contracts():
    from selfcorr.contracts.trace_annotation import BEHAVIOR_KINDS, OUTCOME_KINDS, RELATION_RULES, VALIDITY_KINDS

    r = rules_payload()
    assert set(r["kinds"]) == VALIDITY_KINDS | BEHAVIOR_KINDS | OUTCOME_KINDS and set(r["relation_rules"]) == set(RELATION_RULES)
    assert required_relations()["successful_direct_repair"] == ["outcome_of", "realized_by"]
    assert required_relations()["implicit_recognition"] == ["recognizes", "evidenced_by"]


def test_rendered_tool_is_self_contained_blind_and_script_safe(setup, tmp_path):
    trace, plan, tasks = setup
    out = render_annotation_tool(tasks["P01"], "P01", tmp_path / "P01.html")
    html = out.read_text(encoding="utf-8")
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html and "<link" not in html
    assert trace.trace_id not in html and "acceptance" not in html.split("var DATA =")[1]
    data = html.split("var DATA = ")[1].split(";\n(function")[0]
    assert "</script>" not in data and json.loads(data.replace("<\\/", "</"))["tasks"][0]["task_id"] == tasks["P01"][0]["task_id"]
    with pytest.raises(IndependenceError):
        render_annotation_tool([{**tasks["P01"][0], "judge": {"x": 1}}], "P01", tmp_path / "bad.html")


@pytest.mark.skipif(NODE is None, reason="Node.js not available: browser-logic tests skipped")
def test_browser_validation_logic_under_node(setup, tmp_path):
    trace, plan, tasks = setup
    task = tasks["P01"][0]
    good = judge_output(EXAMPLES[5], rubric_version="rubric-dev-v2")        # E06 explicit recognition (own text)
    ex_task = {"task_id": task["task_id"], "rubric_version": "rubric-dev-v2",
               "segments": [{"segment_id": i, "text": s.text} for i, s in enumerate(
                   __import__("selfcorr.annotation.segmentation", fromlist=["segment_text"]).segment_text(EXAMPLES[5].text))]}
    missing = json.loads(json.dumps(good))
    missing["relations"] = [r for r in missing["relations"] if r["kind"] != "outcome_of"]
    wrong_quote = json.loads(json.dumps(good))
    wrong_quote["events"][0]["evidence"][0]["quote"] = "12 / 4 = 4"
    bad_rel = json.loads(json.dumps(good))
    bad_rel["relations"].append({"source": "e1", "target": "r1", "kind": "recognizes"})
    payload = {"rules": rules_payload(), "task": ex_task, "cases": {"good": good, "missing": missing,
                                                                     "wrong_quote": wrong_quote, "bad_rel": bad_rel,
                                                                     "abstain": {"rubric_version": "rubric-dev-v2",
                                                                                 "abstain": {"reason": ""}, "events": [],
                                                                                 "relations": []}}}
    (tmp_path / "in.json").write_text(json.dumps(payload), encoding="utf-8")
    script = """
const C = require(process.argv[2]); const fs = require('fs');
const d = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')); const out = {};
for (const [k, v] of Object.entries(d.cases)) out[k] = C.validate(d.task, v, d.rules, []);
const seg = d.task.segments[1].text; const at = seg.indexOf('12 ÷ 4 = 3');
out.sel = C.quoteFromSelection(d.task.segments, 1, at, at + '12 ÷ 4 = 3'.length);
out.next = C.nextEventId([{id: 'e1'}, {id: 'e2'}]);
out.resp = C.buildResponse({task_id: 'htask_x', rubric_version: 'r'}, 'P01', {events: [], relations: [], flags: [], abstain: false},
                           {submitted_at: '2026-12-01T00:00:00Z'});
console.log(JSON.stringify(out));
"""
    (tmp_path / "t.js").write_text(script, encoding="utf-8")
    res = subprocess.run([NODE, str(tmp_path / "t.js"), str(ASSETS / "core.js"), str(tmp_path / "in.json")],
                         capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["good"]["errors"] == []
    assert any("requires a 'outcome_of'" in e for e in out["missing"]["errors"])
    assert any("not found verbatim" in e for e in out["wrong_quote"]["errors"])
    assert any("impossible relation" in e for e in out["bad_rel"]["errors"])
    assert any("needs a reason" in e for e in out["abstain"]["errors"])
    assert out["sel"] == {"segment": 1, "quote": "12 ÷ 4 = 3", "occurrence": None}
    assert out["next"] == "e3" and out["resp"]["interface"] == "native_json"


def _response_file(tmp_path, task, who, events, relations):
    data = {"task_id": task["task_id"], "participant_id": who, "rubric_version": "rubric-dev-v2",
            "started_at": "2026-12-01T10:00:00Z", "submitted_at": "2026-12-01T10:07:00Z", "active_seconds": 420,
            "output": {"rubric_version": "rubric-dev-v2", "abstain": None, "events": events, "relations": relations},
            "event_flags": [], "comments": "", "interface": "native_json"}
    p = tmp_path / f"response_{who}.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_tool_outputs_import_through_the_canonical_path(setup, tmp_path):
    trace, plan, tasks = setup
    item = ItemContext(trace, natural_source(trace), MOCK_CORRECT)
    base = [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
            ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))]
    rels = [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")]
    s1 = import_tool_response(_response_file(tmp_path, tasks["P01"][0], "P01", base, rels), plan=plan, item=item,
                              config=CFG, provenance=P, adapter=V.adapter)
    other = [dict(e) for e in base]
    other[2] = ev("o1", "failed_recovery", q(1, "3 + 4 = 7, not 8."))
    s2 = import_tool_response(_response_file(tmp_path, tasks["P02"][0], "P02", other, rels), plan=plan, item=item,
                              config=CFG, provenance=P, adapter=V.adapter)
    store = HumanAnnotationStore(tmp_path / "store", plan)
    store.submit(s1)
    with pytest.raises(IndependenceError):
        render_adjudication_tool(tasks["P01"][0], [s1], "P03", tmp_path / "adj.html", complete=store.complete(trace.trace_id))
    store.submit(s2)
    html = render_adjudication_tool(tasks["P01"][0], store.for_adjudication(trace.trace_id), "P03", tmp_path / "adj.html",
                                    complete=store.complete(trace.trace_id)).read_text(encoding="utf-8")
    assert '"mode": "adjudicate"' in html and "disagreement_id" in html
    from selfcorr.annotation.human.adjudication import find_disagreements

    dis = find_disagreements([s1, s2])
    adj_file = tmp_path / "adjudication.json"
    adj_file.write_text(json.dumps({
        "subject_id": trace.trace_id, "adjudicator_id": "P03",
        "resolutions": [{"disagreement_id": d["disagreement_id"], "decision": "new_judgement", "adopted_submission_id": None,
                         "reviewer_comment": "", "mathematical_justification": "3 + 4 = 7 repairs the 8"} for d in dis],
        "adjudicated_output": {"rubric_version": "rubric-dev-v2", "abstain": None, "events": base, "relations": rels},
        "started_at": "2026-12-01T11:00:00Z", "completed_at": "2026-12-01T11:20:00Z", "active_seconds": 1200}),
        encoding="utf-8")
    adj = adjudication_from_tool(adj_file, [s1, s2], plan_id=plan.plan_id, item=item, config=CFG, provenance=P,
                                 adapter=V.adapter)
    assert adj.outcome == "resolved" and adj.adjudicated_annotation.review_status == "adjudicated"
    assert adj.active_seconds == 1200 and adj.adjudicators == ["P03"]
    store.record_adjudication(adj)


@pytest.mark.skipif(NODE is None, reason="Node.js not available")
def test_rendered_inline_scripts_parse(setup, tmp_path):
    """Syntax check of every inline script in the rendered page (the UI script itself is only exercised by the
    manual browser smoke test in docs/HUMAN_ANNOTATION_GUIDE.md)."""
    import re

    trace, plan, tasks = setup
    html = render_annotation_tool(tasks["P01"], "P01", tmp_path / "t.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
    assert len(scripts) == 2
    for i, body in enumerate(scripts):
        f = tmp_path / f"s{i}.js"
        f.write_text(body, encoding="utf-8")
        res = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, res.stderr
