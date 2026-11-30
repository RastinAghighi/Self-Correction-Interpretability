"""Operator commands for the human annotation workflow (Stage 5C, D-121). Used by ``scripts/annotation_tool.py``.

Inputs are plain record files: the assignment plan (``AssignmentPlan`` JSON), generation traces (``GenerationTrace``
JSONL), problems (``ProblemRecord`` JSONL) and, optionally, external records (``ExternalAnnotationRecord`` JSONL).
Submissions and adjudications go to an append-only ``HumanAnnotationStore`` directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from ...contracts.external_annotation import ExternalAnnotationRecord
from ...contracts.human_validation import AssignmentPlan
from ...contracts.io import read_jsonl
from ...contracts.problem import ProblemRecord
from ...contracts.trace import GenerationTrace
from ...contracts.trace_annotation import FinalAnswerVerification
from ..sources import natural_source
from .store import HumanAnnotationStore
from .tasks import ExternalItemContext, ItemContext, TaskConfig, export_tasks, task_id_for
from .webtool import adjudication_from_tool, import_tool_response, render_adjudication_tool, render_annotation_tool


def _load(plan_path, traces_path, problems_path, external_path):
    plan = AssignmentPlan.from_json(Path(plan_path).read_text(encoding="utf-8"))
    traces = {t.trace_id: t for t in read_jsonl(Path(traces_path), GenerationTrace)} if traces_path else {}
    problems = {p.problem_id: p.question for p in read_jsonl(Path(problems_path), ProblemRecord)} if problems_path else {}
    external = {r.external_record_id: r for r in read_jsonl(Path(external_path), ExternalAnnotationRecord)} if external_path else {}
    return plan, traces, problems, external


def render(plan_path: Path, participant: str, out: Path, *, traces: Optional[Path] = None,
           problems: Optional[Path] = None, external: Optional[Path] = None) -> Path:
    plan, tr, pr, ex = _load(plan_path, traces, problems, external)
    tasks = export_tasks(plan, participant, tr, pr, config=TaskConfig(rubric_version=plan.rubric_version), external=ex)
    return render_annotation_tool(tasks, participant, out)


def _item(plan, task_id, tr, ex):
    a = next(a for a in plan.assignments if task_id_for(a) == task_id)
    if a.item_id in ex:
        return ExternalItemContext(ex[a.item_id])
    t = tr[a.item_id]
    # Final-answer verification is independent of annotation (D-035); not_run until the verifier has run.
    return ItemContext(t, natural_source(t), FinalAnswerVerification(status="not_run", method="not_run"))


def import_response(plan_path: Path, response: Path, store_dir: Path, *, provenance, traces: Optional[Path] = None,
                    external: Optional[Path] = None, adapter=None) -> str:
    plan, tr, _, ex = _load(plan_path, traces, None, external)
    task_id = json.loads(Path(response).read_text(encoding="utf-8"))["task_id"]
    sub = import_tool_response(response, plan=plan, item=_item(plan, task_id, tr, ex),
                               config=TaskConfig(rubric_version=plan.rubric_version), provenance=provenance, adapter=adapter)
    HumanAnnotationStore(store_dir, plan).submit(sub)
    return sub.submission_id


def render_adjudication(plan_path: Path, item_id: str, store_dir: Path, adjudicator: str, out: Path, *,
                        traces: Optional[Path] = None, problems: Optional[Path] = None,
                        external: Optional[Path] = None) -> Path:
    plan, tr, pr, ex = _load(plan_path, traces, problems, external)
    store = HumanAnnotationStore(store_dir, plan)
    subs = store.for_adjudication(item_id)                       # refuses until every submission exists
    first = next(a for a in plan.assignments if a.item_id == item_id)
    task = export_tasks(plan, first.participant_id, tr, pr, config=TaskConfig(rubric_version=plan.rubric_version),
                        external=ex)
    task = next(t for t, a in zip(task, plan.for_participant(first.participant_id)) if a.item_id == item_id)
    return render_adjudication_tool(task, subs, adjudicator, out, complete=store.complete(item_id))


def import_adjudication(plan_path: Path, adjudication_file: Path, store_dir: Path, *, provenance,
                        traces: Optional[Path] = None, external: Optional[Path] = None, adapter=None) -> str:
    """Validate an adjudication file exported by the adjudication page and append it to the store."""
    plan, tr, _, ex = _load(plan_path, traces, None, external)
    subject = json.loads(Path(adjudication_file).read_text(encoding="utf-8"))["subject_id"]
    store = HumanAnnotationStore(store_dir, plan)
    subs = store.for_adjudication(subject)
    if subject in ex:
        item = ExternalItemContext(ex[subject])
    else:
        item = ItemContext(tr[subject], natural_source(tr[subject]), FinalAnswerVerification(status="not_run", method="not_run"))
    adj = adjudication_from_tool(adjudication_file, subs, plan_id=plan.plan_id, item=item,
                                 config=TaskConfig(rubric_version=plan.rubric_version), provenance=provenance,
                                 adapter=adapter)
    store.record_adjudication(adj)
    return f"{adj.adjudication_id} {adj.outcome}"


def status(plan_path: Path, store_dir: Path) -> list[dict]:
    """Per item: id, purpose, assigned and submitted participants, adjudication outcome (operator view only;
    never shown to annotators)."""
    plan = AssignmentPlan.from_json(Path(plan_path).read_text(encoding="utf-8"))
    store = HumanAnnotationStore(store_dir, plan)
    subs = store.submissions() if store.submissions_path.exists() else []
    adjs = {a.subject_id: a.outcome for a in store.adjudications()} if store.adjudications_path.exists() else {}
    rows = []
    for item in sorted({a.item_id for a in plan.assignments}):
        assigned = sorted({a.participant_id for a in plan.assignments if a.item_id == item})
        done = sorted({s.participant_id for s in subs if s.annotation.subject_id == item})
        purpose = next(a.purpose for a in plan.assignments if a.item_id == item)
        rows.append({"item_id": item, "purpose": purpose, "assigned": assigned, "submitted": done,
                     "ready_for_adjudication": set(done) >= set(assigned), "adjudication": adjs.get(item)})
    return rows


def tokenizer_adapter(tokenizer_dir: Optional[str], model_id: str):
    """Byte-level adapter for the pinned research tokenizer (tokenizer files only; needs the 'models' extra).
    Without it, natural traces are annotated at character level only (token alignment ``not_attempted``)."""
    if not tokenizer_dir:
        return None
    from ...config.loader import find_config_dir
    from ...config.registry import Registry
    from ...generation.models import load_research_tokenizer
    from ..alignment import hf_byte_level_adapter

    cfg = Registry.load(find_config_dir()).models[model_id]
    return hf_byte_level_adapter(load_research_tokenizer(cfg, local_files_only=True, local_dir=tokenizer_dir), model_id)


def operator_provenance(namespace: str):
    """Provenance for operator imports: ``scientific`` records the clean git commit and refuses a dirty tree."""
    from datetime import datetime, timezone

    from ... import __version__
    from ...config.loader import find_config_dir
    from ...contracts.common import RecordProvenance
    from ...orchestration.provenance import git_state
    from ...storage.ids import content_digest, new_run_id

    root = find_config_dir().parent
    git = git_state(root)
    digest = content_digest({"operator": "human_annotation_import", "namespace": namespace})
    return RecordProvenance(run_id=new_run_id(digest), code_commit=git["commit"], code_dirty=git["dirty"],
                            package_version=__version__, config_digest=digest, created_at=datetime.now(timezone.utc),
                            namespace=namespace, synthetic=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="annotation_tool", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="write one participant's offline annotation page")
    r.add_argument("--plan", required=True)
    r.add_argument("--participant", required=True)
    r.add_argument("--out", required=True)
    for p in (r,):
        p.add_argument("--traces")
        p.add_argument("--problems")
        p.add_argument("--external")
    i = sub.add_parser("import", help="validate an exported response and store it (append-only)")
    i.add_argument("--plan", required=True)
    i.add_argument("--response", required=True)
    i.add_argument("--store", required=True)
    i.add_argument("--traces")
    i.add_argument("--external")
    j = sub.add_parser("import-adjudication", help="validate an exported adjudication file and store it")
    j.add_argument("--plan", required=True)
    j.add_argument("--adjudication", required=True)
    j.add_argument("--store", required=True)
    j.add_argument("--traces")
    j.add_argument("--external")
    for p in (i, j):
        p.add_argument("--namespace", choices=["test", "scientific"], default="test",
                       help="scientific requires a clean committed checkout (recorded commit)")
        p.add_argument("--tokenizer-dir", help="local pinned tokenizer files: adds original-token alignment")
        p.add_argument("--model", default="deepseek_r1_distill_llama_8b", help="model config id of the tokenizer")
    st = sub.add_parser("status", help="list items, submissions and adjudication state (operator only)")
    st.add_argument("--plan", required=True)
    st.add_argument("--store", required=True)
    a = sub.add_parser("adjudicate", help="write the adjudication page once every independent submission exists")
    a.add_argument("--plan", required=True)
    a.add_argument("--item", required=True)
    a.add_argument("--store", required=True)
    a.add_argument("--adjudicator", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--traces")
    a.add_argument("--problems")
    a.add_argument("--external")
    args = ap.parse_args(argv)
    if args.cmd == "render":
        print(render(args.plan, args.participant, Path(args.out), traces=args.traces, problems=args.problems,
                     external=args.external))
    elif args.cmd == "import":
        print(import_response(args.plan, Path(args.response), Path(args.store), provenance=operator_provenance(args.namespace),
                              traces=args.traces, external=args.external,
                              adapter=tokenizer_adapter(args.tokenizer_dir, args.model)))
    elif args.cmd == "import-adjudication":
        print(import_adjudication(args.plan, Path(args.adjudication), Path(args.store),
                                  provenance=operator_provenance(args.namespace), traces=args.traces,
                                  external=args.external, adapter=tokenizer_adapter(args.tokenizer_dir, args.model)))
    elif args.cmd == "status":
        print(json.dumps(status(args.plan, Path(args.store)), indent=2))
    else:
        print(render_adjudication(args.plan, args.item, Path(args.store), args.adjudicator, Path(args.out),
                                  traces=args.traces, problems=args.problems, external=args.external))
    return 0
