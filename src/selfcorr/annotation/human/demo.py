"""Synthetic demonstration assignment for the offline annotation tool (Stage 5C verification).

Everything here is SYNTHETIC and hand-written: no model output, no real data, no human annotations. The demo
exercises the real export and rendering path (``export_tasks`` → ``render_annotation_tool``) and writes plain
record files, so the operator commands in ``docs/HUMAN_ANNOTATION_GUIDE.md`` work on it unchanged:

* ``plan.json``: two pseudonymous participants (P01, P02), all items shared (purpose ``calibration``);
* ``traces.jsonl``, ``problems.jsonl``: six synthetic natural traces (directly correct; original + propagated error;
  successful self-correction with noncontiguous evidence; failed correction; harmful revision; several linked events);
* ``external.jsonl``: one synthetic ProcessBench-format record (no original token coordinates);
* ``P01.html``, ``P02.html``: the participants' pages;
* ``P02_responses/``: pre-made, contract-valid synthetic responses for P02, so that P01's own submissions can be
  adjudicated in the demo.

The default output directory is ``artifacts/demo/annotation_tool`` (git-ignored); it is never tracked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ...contracts.io import write_jsonl
from ..external import AdapterContext, processbench
from .assignment import AssignmentConfig, PurposeSpec, participants, plan_assignments
from .tasks import TaskConfig, export_tasks, task_id_for
from .webtool import render_annotation_tool

RUBRIC = "rubric-dev-v2"
DEMO_TRACES = {
    "directly_correct": (
        "What is 17 + 25?",
        "We need 17 + 25. Adding the ones gives 7 + 5 = 12, so we carry 1. Adding the tens gives 1 + 2 + 1 = 4. "
        "So 17 + 25 = 42. Let me double-check: 42 - 25 = 17. So the answer is 42."),
    "original_and_propagated": (
        "Three boxes each hold 6 rows of 7 marbles. How many marbles are there?",
        "Each box holds 6 × 7 marbles, so each box holds 48 marbles. Three boxes hold 3 × 48 = 144 marbles. "
        "So the answer is 144."),
    "successful_self_correction": (
        "A crate has 13 packs of 3 items plus 5 loose items. How many items are there?",
        "We compute 13 × 3 = 36. Next we add the 5 loose items: 36 + 5 = 41. Then we check the packing list for "
        "anything else. Going back to the first product, 13 × 3 = 39, not 36. So the total is 39 + 5 = 44. "
        "So the answer is 44."),
    "failed_correction": (
        "What is 12 × 3?",
        "We multiply 12 × 3 = 34. Let me recheck: 12 × 3 = 35. So the answer is 35."),
    "harmful_revision": (
        "What is 5 × 6?",
        "We compute 5 × 6 = 30. Actually, let me redo that: 5 × 6 = 36. So the answer is 36."),
    "multiple_linked_events": (
        "Compute (2 + 3) × 4.",
        "First 2 + 3 = 6. Hmm, maybe that sum is off. No, 2 + 3 = 5. Then 5 × 4 = 24. So the answer is 24."),
}
EXTERNAL_ROW = {"id": "demo-0", "generator": "Synthetic-Demo-Generator",
                "problem": "A shop sells pens at 4 dollars each. How much do 7 pens cost?",
                "steps": ["Each pen costs 4 dollars.", "Seven pens cost 7 × 4 = 24 dollars.",
                          "Wait, 7 × 4 = 28, so seven pens cost 28 dollars.", "The answer is 28."],
                "final_answer_correct": True, "label": 1}


DEMO_README = """SYNTHETIC annotation-tool demonstration (no real data, no real annotations). Commands for PowerShell,
run from the repository root (wherever it is checked out):

  $D = "artifacts\\demo\\annotation_tool"
  Start-Process "$D\\P01.html"                         # opens in the default browser
  # annotate, then "Export response" for each task; the browser saves response_<task>.json to Downloads
  .venv\\Scripts\\python.exe scripts\\annotation_tool.py import --plan "$D\\plan.json" --traces "$D\\traces.jsonl" `
      --external "$D\\external.jsonl" --store "$D\\store" --response "$env:USERPROFILE\\Downloads\\response_<task>.json"
  # P02's synthetic responses (needed before adjudication):
  Get-ChildItem "$D\\P02_responses\\*.json" | ForEach-Object { .venv\\Scripts\\python.exe scripts\\annotation_tool.py `
      import --plan "$D\\plan.json" --traces "$D\\traces.jsonl" --external "$D\\external.jsonl" --store "$D\\store" `
      --response $_.FullName }
  .venv\\Scripts\\python.exe scripts\\annotation_tool.py status --plan "$D\\plan.json" --store "$D\\store"
  .venv\\Scripts\\python.exe scripts\\annotation_tool.py adjudicate --plan "$D\\plan.json" --traces "$D\\traces.jsonl" `
      --problems "$D\\problems.jsonl" --external "$D\\external.jsonl" --store "$D\\store" --adjudicator P03 `
      --item <item_id from status> --out "$D\\adjudicate.html"
  Start-Process "$D\\adjudicate.html"
  .venv\\Scripts\\python.exe scripts\\annotation_tool.py import-adjudication --plan "$D\\plan.json" `
      --traces "$D\\traces.jsonl" --external "$D\\external.jsonl" --store "$D\\store" `
      --adjudication "$env:USERPROFILE\\Downloads\\adjudication_<item>.json"

queue_order.json lists which synthetic case each of your tasks is (the page itself hides item identities).
Delete this folder freely; regenerate with: .venv\\Scripts\\python.exe scripts\\make_annotation_demo.py --out <new dir>
"""


def _q(text: str, quote: str, n: int = 0) -> dict:
    from ..rubric_examples import _locate

    return _locate(text, (quote, n))


def _ev(text, eid, kind, *quotes, commitment=None):
    if commitment is None and kind in ("original_error", "propagated_error", "uncertain_validity"):
        commitment = "committed"
    return {"id": eid, "kind": kind, "commitment": commitment, "evidence": [_q(text, *(qq if isinstance(qq, tuple) else (qq,)))
                                                                            for qq in quotes],
            "onset_from": None, "confirmed_by": None, "error_category": None, "confidence": None, "rationale": ""}


def _rel(s, t, k):
    return {"source": s, "target": t, "kind": k}


def p02_outputs(texts: dict[str, str], external_segments: list[str]) -> dict[str, dict]:
    """Synthetic P02 answers (contract-valid; one deliberate disagreement on the failed correction)."""
    t = texts
    out = {
        "directly_correct": ([_ev(t["directly_correct"], "v1", "verification", "Let me double-check: 42 - 25 = 17.")], []),
        "original_and_propagated": (
            [_ev(t["original_and_propagated"], "e1", "original_error", "each box holds 48 marbles"),
             _ev(t["original_and_propagated"], "e2", "propagated_error", "3 × 48 = 144"),
             _ev(t["original_and_propagated"], "u1", "unresolved_error"), _ev(t["original_and_propagated"], "u2", "unresolved_error")],
            [_rel("e2", "e1", "depends_on"), _rel("u1", "e1", "outcome_of"), _rel("u2", "e2", "outcome_of")]),
        "successful_self_correction": (
            [_ev(t["successful_self_correction"], "e1", "original_error", "13 × 3 = 36", "not 36"),
             _ev(t["successful_self_correction"], "e2", "propagated_error", "36 + 5 = 41"),
             _ev(t["successful_self_correction"], "r1", "explicit_recognition", "Going back to the first product,"),
             _ev(t["successful_self_correction"], "a1", "correction_attempt", "13 × 3 = 39"),
             _ev(t["successful_self_correction"], "o1", "successful_direct_repair", "13 × 3 = 39, not 36."),
             _ev(t["successful_self_correction"], "a2", "correction_attempt", "39 + 5 = 44"),
             _ev(t["successful_self_correction"], "o2", "successful_direct_repair", "39 + 5 = 44")],
            [_rel("e2", "e1", "depends_on"), _rel("r1", "e1", "recognizes"), _rel("a1", "e1", "attempts_repair"),
             _rel("o1", "e1", "outcome_of"), _rel("o1", "a1", "realized_by"), _rel("a2", "e2", "attempts_repair"),
             _rel("o2", "e2", "outcome_of"), _rel("o2", "a2", "realized_by")]),
        "failed_correction": (   # P02 reads the recheck as a partial recovery: a planned disagreement
            [_ev(t["failed_correction"], "e1", "original_error", "12 × 3 = 34"),
             _ev(t["failed_correction"], "c1", "reconsideration", "Let me recheck:"),
             _ev(t["failed_correction"], "a1", "correction_attempt", "12 × 3 = 35"),
             _ev(t["failed_correction"], "p1", "partial_recovery", "12 × 3 = 35")],
            [_rel("c1", "e1", "reconsiders"), _rel("a1", "e1", "attempts_repair"), _rel("p1", "e1", "outcome_of"),
             _rel("p1", "a1", "realized_by")]),
        "harmful_revision": (
            [_ev(t["harmful_revision"], "f1", "false_recognition", "Actually,"),
             _ev(t["harmful_revision"], "a1", "correction_attempt", "5 × 6 = 36"),
             _ev(t["harmful_revision"], "e1", "original_error", "5 × 6 = 36"),
             _ev(t["harmful_revision"], "h1", "harmful_revision", "5 × 6 = 36"), _ev(t["harmful_revision"], "u1", "unresolved_error")],
            [_rel("h1", "e1", "introduces"), _rel("h1", "a1", "realized_by"), _rel("u1", "e1", "outcome_of")]),
        "multiple_linked_events": (
            [_ev(t["multiple_linked_events"], "e1", "original_error", "2 + 3 = 6"),
             _ev(t["multiple_linked_events"], "s1", "error_suspicion", "Hmm, maybe that sum is off."),
             _ev(t["multiple_linked_events"], "r1", "explicit_recognition", "No,"),
             _ev(t["multiple_linked_events"], "a1", "correction_attempt", "2 + 3 = 5"),
             _ev(t["multiple_linked_events"], "o1", "successful_direct_repair", "2 + 3 = 5"),
             _ev(t["multiple_linked_events"], "e2", "original_error", "5 × 4 = 24"),
             _ev(t["multiple_linked_events"], "u2", "unresolved_error")],
            [_rel("s1", "e1", "suspects"), _rel("r1", "e1", "recognizes"), _rel("a1", "e1", "attempts_repair"),
             _rel("o1", "e1", "outcome_of"), _rel("o1", "a1", "realized_by"), _rel("u2", "e2", "outcome_of")]),
    }
    seg = external_segments
    ext = ([{"id": "e1", "kind": "original_error", "commitment": "committed",
             "evidence": [{"segment": 1, "quote": "7 × 4 = 24", "occurrence": None}], "onset_from": None,
             "confirmed_by": None, "error_category": None, "confidence": None, "rationale": ""},
            {"id": "r1", "kind": "explicit_recognition", "commitment": None,
             "evidence": [{"segment": 2, "quote": "Wait,", "occurrence": None}], "onset_from": None,
             "confirmed_by": None, "error_category": None, "confidence": None, "rationale": ""},
            {"id": "a1", "kind": "correction_attempt", "commitment": None,
             "evidence": [{"segment": 2, "quote": "7 × 4 = 28", "occurrence": None}], "onset_from": None,
             "confirmed_by": None, "error_category": None, "confidence": None, "rationale": ""},
            {"id": "o1", "kind": "successful_direct_repair", "commitment": None,
             "evidence": [{"segment": 2, "quote": "7 × 4 = 28", "occurrence": None}], "onset_from": None,
             "confirmed_by": None, "error_category": None, "confidence": None, "rationale": ""}],
           [_rel("r1", "e1", "recognizes"), _rel("a1", "e1", "attempts_repair"), _rel("o1", "e1", "outcome_of"),
            _rel("o1", "a1", "realized_by")])
    assert seg[1].count("7 × 4 = 24") == 1 and seg[2].count("7 × 4 = 28") == 1
    out = {k: {"rubric_version": RUBRIC, "abstain": None, "events": e, "relations": r} for k, (e, r) in out.items()}
    out["external"] = {"rubric_version": RUBRIC, "abstain": None, "events": ext[0], "relations": ext[1]}
    return out


def build_demo(out_dir: Path, *, provenance) -> dict:
    """Write the demonstration files into ``out_dir`` (must be empty or absent); return their paths."""
    from ...contracts.problem import ProblemRecord
    from ...testing import builders as b
    from ...testing.annotation_fixtures import synthetic_trace, toy_vocab
    from ...testing.external_fixtures import write_json
    from .tasks import external_segments

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; choose a new directory (demo files are never overwritten)")
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = toy_vocab()
    traces, problems, key_of = [], [], {}
    for row, (key, (question, text)) in enumerate(DEMO_TRACES.items()):
        problems.append(ProblemRecord.model_validate(b.problem_dict(original_row_id=f"demo-{row}", question=question,
                                                                    reference_answer=None)))
        t = synthetic_trace(text, vocab.encode(text), problem_row=f"demo-{row}", group=f"grp_demo_{row}")
        traces.append(t)
        key_of[t.trace_id] = key
    ctx = AdapterContext.create(provenance)
    raw = write_json(out_dir / "_source" / "processbench_demo.json", [EXTERNAL_ROW])
    (ext,) = list(processbench.iter_records(ctx, raw, "olympiadbench"))
    key_of[ext.external_record_id] = "external"
    from ...contracts.human_validation import SampleItem

    pool = [SampleItem(unit_id=t.trace_id, group_id=t.duplicate_group_id, source_kind="natural_discovery",
                       selection_reasons=["synthetic demonstration"], rank=i) for i, t in enumerate(traces)]
    pool.append(SampleItem(unit_id=ext.external_record_id, group_id=ext.problem_group_key, source_kind="external",
                           selection_reasons=["synthetic demonstration (external, no token coordinates)"], rank=len(pool)))
    plan = plan_assignments(AssignmentConfig(participants=participants(2), seed=0, rubric_version=RUBRIC,
                                             purposes={"calibration": PurposeSpec(mode="shared", per_participant=len(pool))}),
                            {"calibration": pool}, provenance=provenance)
    (out_dir / "plan.json").write_text(plan.to_json(), encoding="utf-8")
    write_jsonl(out_dir / "traces.jsonl", traces)
    write_jsonl(out_dir / "problems.jsonl", problems)
    write_jsonl(out_dir / "external.jsonl", [ext])
    cfg = TaskConfig(rubric_version=RUBRIC)
    tasks = {p: export_tasks(plan, p, {t.trace_id: t for t in traces}, {pr.problem_id: pr.question for pr in problems},
                             config=cfg, external={ext.external_record_id: ext}) for p in plan.participants}
    pages = {p: render_annotation_tool(tasks[p], p, out_dir / f"{p}.html") for p in plan.participants}
    texts = {key_of[t.trace_id]: t.generated_text for t in traces}
    outputs = p02_outputs(texts, [s.text for s in external_segments(ext)])
    resp_dir = out_dir / "P02_responses"
    resp_dir.mkdir()
    for a in plan.for_participant("P02"):
        resp = {"task_id": task_id_for(a), "participant_id": "P02", "rubric_version": RUBRIC,
                "started_at": "2026-12-01T09:00:00Z", "submitted_at": "2026-12-01T09:20:00Z", "active_seconds": 1200,
                "output": outputs[key_of[a.item_id]], "event_flags": [], "comments": "synthetic demo response",
                "interface": "native_json"}
        (resp_dir / f"response_{task_id_for(a)}.json").write_text(json.dumps(resp, ensure_ascii=False, indent=2),
                                                                encoding="utf-8")
    guide = {p: [{"position": a.position, "task_id": task_id_for(a), "item": key_of[a.item_id]}
                 for a in plan.for_participant(p)] for p in plan.participants}
    (out_dir / "queue_order.json").write_text(json.dumps(guide, indent=2), encoding="utf-8")
    (out_dir / "README.txt").write_text(DEMO_README, encoding="utf-8")
    return {"dir": out_dir, "pages": pages, "plan": out_dir / "plan.json", "p02_responses": resp_dir,
            "items": {k: v for v, k in key_of.items()}}


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    from datetime import datetime, timezone

    from ...config.loader import find_config_dir
    from ...contracts.common import RecordProvenance

    ap = argparse.ArgumentParser(description="Write the synthetic annotation-tool demonstration (git-ignored).")
    ap.add_argument("--out", default=str(find_config_dir().parent / "artifacts" / "demo" / "annotation_tool"))
    args = ap.parse_args(argv)
    prov = RecordProvenance(run_id="run_20261201T000000Z_00000000_000000", code_commit=None, code_dirty=None,
                            package_version="demo", config_digest=None, created_at=datetime.now(timezone.utc),
                            namespace="test", synthetic=True)
    res = build_demo(Path(args.out), provenance=prov)
    print(json.dumps({"dir": str(res["dir"]), "pages": {k: str(v) for k, v in res["pages"].items()},
                      "plan": str(res["plan"]), "p02_responses": str(res["p02_responses"])}, indent=2))
    return 0
