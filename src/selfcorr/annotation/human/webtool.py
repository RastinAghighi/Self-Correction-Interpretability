"""Offline browser annotation tool: rendering and import (Stage 5C, D-121).

:func:`render_annotation_tool` writes **one self-contained HTML file** (no network, no dependencies) holding one
participant's blind tasks, the annotation rules generated from the contracts and the tool code
(``webtool_assets/core.js`` + ``webtool_assets/tool.html``). Researchers select exact text in numbered segments, build events
(several noncontiguous quotes each), relations, uncertainty flags and abstentions, and save drafts (browser local
storage or a downloaded draft file). The browser checks the same taxonomy and relation rules live. The exported
file is a canonical :class:`HumanResponse`, and :func:`import_tool_response` validates it again against the full
contracts through ``submission_from_response``.

:func:`render_adjudication_tool` is available only after every independent submission for the item exists
(``HumanAnnotationStore.for_adjudication``). It shows the submissions and the detected disagreements, and exports
resolutions plus an adjudicated output for :func:`adjudication_from_tool`.

What has been tested automatically: rendering, embedding, the core validation/selection logic under Node, and
round trips through import. **Not tested:** interactive use in a real browser by researchers (see
``docs/HUMAN_ANNOTATION_GUIDE.md`` for the manual smoke-test procedure).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ...contracts.human_validation import AdjudicationRecord, HumanAnnotationSubmission, HumanResponse
from ...contracts.trace_annotation import (
    BEHAVIOR_KINDS,
    ERROR_KINDS,
    EVIDENCE_OPTIONAL,
    OUTCOME_KINDS,
    REALIZED_OUTCOMES,
    RELATION_RULES,
    SUCCESS_KINDS,
    TERMINAL_UNRESOLVED,
    VALIDITY_KINDS,
)
from ...errors import IndependenceError, SchemaError
from .adjudication import adjudicate, find_disagreements
from .tasks import AnyItem, TaskConfig, assert_blind, submission_from_response

ASSETS = Path(__file__).resolve().parent / "webtool_assets"
TOOL_VERSION = "annotation-webtool-v1"


def required_relations() -> dict[str, list[str]]:
    """Mirror of ``check_event_graph``'s required relations, exported to the browser."""
    need = {"propagated_error": ["depends_on"], "explicit_recognition": ["recognizes"],
            "implicit_recognition": ["recognizes", "evidenced_by"], "error_suspicion": ["suspects"],
            "harmful_revision": ["introduces", "realized_by"]}
    for k in OUTCOME_KINDS - {"harmful_revision", "not_applicable"}:
        need[k] = ["outcome_of"] + (["realized_by"] if k in REALIZED_OUTCOMES else [])
    return need


def rules_payload() -> dict:
    return {
        "tool_version": TOOL_VERSION,
        "kinds": sorted(VALIDITY_KINDS | BEHAVIOR_KINDS | OUTCOME_KINDS),
        "validity_kinds": sorted(VALIDITY_KINDS), "behavior_kinds": sorted(BEHAVIOR_KINDS),
        "outcome_kinds": sorted(OUTCOME_KINDS), "error_kinds": sorted(ERROR_KINDS),
        "evidence_optional": sorted(EVIDENCE_OPTIONAL), "success_kinds": sorted(SUCCESS_KINDS),
        "terminal_unresolved": sorted(TERMINAL_UNRESOLVED), "relation_kinds": sorted(RELATION_RULES),
        "relation_rules": {k: {"sources": sorted(s), "targets": sorted(t), "ordered": o}
                           for k, (s, t, o) in RELATION_RULES.items()},
        "required_relations": required_relations(),
    }


def _embed(data: Any) -> str:
    """JSON safe inside a <script> element (no '</', no U+2028/2029 line terminators)."""
    return (json.dumps(data, ensure_ascii=False).replace("</", "<\\/").replace(" ", "\\u2028")
            .replace(" ", "\\u2029"))


def _render(data: dict, out_path: Path) -> Path:
    html = (ASSETS / "tool.html").read_text(encoding="utf-8")
    core = (ASSETS / "core.js").read_text(encoding="utf-8")
    if "/*__CORE_JS__*/" not in html or "/*__TOOL_DATA__*/null" not in html:
        raise SchemaError("annotation tool template is missing its placeholders")
    html = html.replace("/*__CORE_JS__*/", core.replace("</", "<\\/")).replace("/*__TOOL_DATA__*/null", _embed(data))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def render_annotation_tool(tasks: Sequence[Mapping], participant_id: str, out_path: Path) -> Path:
    """``tasks``: the participant's blind exported tasks (``export_tasks``). Re-checked for blindness here."""
    for t in tasks:
        assert_blind(dict(t))
    return _render({"mode": "annotate", "participant_id": participant_id, "tasks": list(tasks), "rules": rules_payload()},
                   out_path)


def output_from_annotation(ann) -> dict:
    """Judge-format output reconstructed from a stored annotation (adjudication prefill). Onset hints whose quote
    is not stored are not reconstructed."""
    return {"rubric_version": ann.rubric_version, "abstain": None,
            "events": [{"id": e.event_id, "kind": e.kind, "commitment": e.commitment,
                        "evidence": [{"segment": s.segment_id, "quote": s.quote, "occurrence": s.occurrence}
                                     for s in e.evidence],
                        "onset_from": None, "confirmed_by": None, "error_category": e.error_category,
                        "confidence": e.confidence, "rationale": e.rationale} for e in ann.events],
            "relations": [{"source": r.source, "target": r.target, "kind": r.kind} for r in ann.relations]}


def render_adjudication_tool(task: Mapping, submissions: Sequence[HumanAnnotationSubmission], adjudicator_id: str,
                             out_path: Path, *, complete: bool) -> Path:
    """``complete`` must come from ``HumanAnnotationStore.complete(item)`` (or ``for_adjudication``)."""
    if not complete:
        raise IndependenceError("adjudication opens only after every independent submission exists")
    subs = sorted(submissions, key=lambda s: s.participant_id)
    packet = {"subject_id": subs[0].annotation.subject_id,
              "submissions": [{"submission_id": s.submission_id, "participant_id": s.participant_id,
                               "output": output_from_annotation(s.annotation)} for s in subs],
              "disagreements": find_disagreements(subs)}
    return _render({"mode": "adjudicate", "participant_id": adjudicator_id, "tasks": [dict(task)],
                    "rules": rules_payload(), "packet": packet}, out_path)


def import_tool_response(path: Path, *, plan, item: AnyItem, config: TaskConfig, provenance, adapter=None
                         ) -> HumanAnnotationSubmission:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        response = HumanResponse.model_validate(data)
    except Exception as exc:
        raise SchemaError(f"{Path(path).name} is not a valid human response: {exc}") from exc
    return submission_from_response(response, plan=plan, item=item, config=config, provenance=provenance,
                                    adapter=adapter)


def adjudication_from_tool(path: Path, submissions: Sequence[HumanAnnotationSubmission], *, plan_id: str,
                           item: AnyItem, config: TaskConfig, provenance, adapter=None) -> AdjudicationRecord:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("subject_id") != submissions[0].annotation.subject_id:
        raise SchemaError("adjudication file belongs to another item")
    resolutions = [r for r in data.get("resolutions", []) if r.get("decision")]
    out = data.get("adjudicated_output")
    decided = [r for r in resolutions if r["decision"] != "unresolved"]
    return adjudicate(list(submissions), plan_id=plan_id, resolutions=resolutions,
                      adjudicators=[data["adjudicator_id"]], item=item, config=config,
                      completed_at=datetime.fromisoformat(data["completed_at"].replace("Z", "+00:00")),
                      started_at=datetime.fromisoformat(data["started_at"].replace("Z", "+00:00")) if data.get("started_at") else None,
                      active_seconds=data.get("active_seconds"), provenance=provenance, adapter=adapter,
                      adjudicated_output=out if (decided and out is not None) else None)
