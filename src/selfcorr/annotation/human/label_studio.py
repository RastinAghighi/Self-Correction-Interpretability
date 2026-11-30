"""Optional Label Studio bridge (files only; Label Studio is *not* a dependency and was not installed).

Assessment summary (docs/STAGE_05B_REPORT.md, D-117): Label Studio Community can show the numbered segments
(``<Paragraphs>``), label exact character spans inside them (``<ParagraphLabels>``: paragraph index + offset),
attach per-region choices and text (``perRegion``) and draw labelled relations between regions. It cannot, in the
Community edition, distribute one task to several annotators with overlap, hide other annotators' work, assign
reviewers or compute agreement (Starter Cloud / Enterprise features), and a region is one contiguous span.

Hence the division of labour: our backend does assignment, blinding, independence, validation and adjudication;
Label Studio is only an optional span editor, used as **one project per participant** (so nobody can see anyone
else's annotations). Workarounds encoded here:

* noncontiguous evidence: several regions that share the same per-region ``event_id`` form one event;
* events without evidence (``unresolved_error``, ``censored``, ``uncertain``, ``not_applicable`` outcomes) and
  relations touching them are typed into the task-level ``events_without_evidence`` / ``extra_relations`` boxes;
* onset and confirmation: per-region ``evidence_role`` (``evidence`` / ``onset_from`` / ``confirming``);
* uncertainty: per-region ``certainty: unsure`` becomes an ``annotator_uncertain`` flag (no invented numbers).

Not validated against a running Label Studio instance: the import format follows the documented export JSON
(``annotations[].result[]`` with ``paragraphlabels``/``choices``/``textarea`` regions sharing an ``id`` and
``relation`` items with ``from_id``/``to_id``/``direction``/``labels``) and must be checked on a pilot export.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence
from xml.sax.saxutils import quoteattr

from ...contracts.human_validation import HumanResponse
from ...contracts.trace_annotation import BEHAVIOR_KINDS, OUTCOME_KINDS, VALIDITY_KINDS, RelationKind
from ...errors import SchemaError
from .tasks import assert_blind

_COLORS = {"validity": "#d62728", "behavior": "#1f77b4", "outcome": "#2ca02c"}
_ORDER = [("validity", sorted(VALIDITY_KINDS)), ("behavior", sorted(BEHAVIOR_KINDS)), ("outcome", sorted(OUTCOME_KINDS))]
RELATIONS = list(RelationKind.__args__)  # type: ignore[attr-defined]


def labeling_config() -> str:
    labels = "\n".join(f'    <Label value={quoteattr(k)} background={quoteattr(_COLORS[d])}/>'
                       for d, kinds in _ORDER for k in kinds)
    rels = "\n".join(f"    <Relation value={quoteattr(r)}/>" for r in RELATIONS)

    def choices(name: str, values: Sequence[str], extra: str = "") -> str:
        body = "\n".join(f"    <Choice value={quoteattr(v)}/>" for v in values)
        return f'  <Choices name="{name}" toName="trace" {extra}>\n{body}\n  </Choices>'

    return "\n".join([
        "<View>",
        '  <Header value="Problem"/>', '  <Text name="problem" value="$problem"/>',
        '  <Header value="Reference material (only when provided)"/>', '  <Text name="reference" value="$reference_text"/>',
        '  <Header value="Reasoning trace: numbered segments (complete)"/>',
        '  <Paragraphs name="trace" value="$segments" layout="dialogue" nameKey="author" textKey="text"/>',
        '  <ParagraphLabels name="kind" toName="trace">', labels, "  </ParagraphLabels>",
        '  <TextArea name="event_id" toName="trace" perRegion="true" required="true" maxSubmissions="1" '
        'placeholder="event id (e1, e2 ...); reuse it for every quote of the same event"/>',
        choices("commitment", ["committed", "exploratory", "uncertain"], 'perRegion="true"'),
        choices("evidence_role", ["evidence", "onset_from", "confirming"], 'perRegion="true"'),
        choices("certainty", ["confident", "unsure"], 'perRegion="true"'),
        '  <TextArea name="rationale" toName="trace" perRegion="true" placeholder="mathematical justification"/>',
        "  <Relations>", rels, "  </Relations>",
        choices("task_status", ["annotate", "abstain"], 'choice="single" required="true"'),
        '  <TextArea name="abstain_reason" toName="trace" placeholder="why you abstain"/>',
        '  <TextArea name="events_without_evidence" toName="trace" placeholder="one per line: id kind"/>',
        '  <TextArea name="extra_relations" toName="trace" placeholder="one per line: source relation target"/>',
        '  <TextArea name="comments" toName="trace"/>',
        "</View>",
    ])


def to_label_studio_tasks(tasks: Sequence[Mapping[str, Any]]) -> list[dict]:
    out = []
    for t in tasks:
        ref = t.get("reference") or {}
        ref_lines = [f"{k}: {ref[k]}" for k in ("answer", "solution") if k in ref]
        if ref_lines:
            ref_lines.append(f"reliability: {ref.get('reliability')}")
        data = {"task_id": t["task_id"], "rubric_version": t["rubric_version"], "problem": t["problem"],
                "reference_text": "\n".join(ref_lines) or "(none)", "text_sha256": t["text_sha256"],
                "segments": [{"author": f"[{s['segment_id']}]", "text": s["text"]} for s in t["segments"]]}
        assert_blind(data)
        out.append({"data": data})
    return out


def _positions(hay: str, needle: str) -> list[int]:
    out, k = [], hay.find(needle)
    while k != -1:
        out.append(k)
        k = hay.find(needle, k + 1)
    return out


def _quotes(value: Mapping[str, Any], segments: Sequence[str], where: str) -> list[dict]:
    try:
        a, b = int(value["start"]), int(value["end"])
        so, eo = int(value["startOffset"]), int(value["endOffset"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SchemaError(f"{where}: paragraph region without start/end/startOffset/endOffset") from exc
    if not (0 <= a <= b < len(segments)):
        raise SchemaError(f"{where}: paragraph index out of range")
    out = []
    for i in range(a, b + 1):
        seg = segments[i]
        s = so if i == a else 0
        e = eo if i == b else len(seg)
        if not (0 <= s < e <= len(seg)):
            raise SchemaError(f"{where}: empty or out-of-range offsets in segment {i}")
        quote = seg[s:e]
        out.append({"segment": i, "quote": quote, "occurrence": _positions(seg, quote).index(s)})
    if "text" in value and isinstance(value["text"], str) and a == b and value["text"] != out[0]["quote"]:
        raise SchemaError(f"{where}: exported region text does not match the segment offsets")
    return out


def _text(r: Mapping[str, Any]) -> str:
    t = r.get("value", {}).get("text", [])
    return ("\n".join(t) if isinstance(t, list) else str(t)).strip()


def from_label_studio(export: Sequence[Mapping[str, Any]], tasks: Mapping[str, Mapping[str, Any]],
                      participants: Mapping[Any, str]) -> list[HumanResponse]:
    """Convert a Label Studio JSON export into :class:`HumanResponse` objects. ``tasks`` maps task_id to the
    exported native task (for the segment texts and rubric version); ``participants`` maps Label Studio user ids
    (``completed_by``) to pseudonymous participant ids."""
    responses = []
    for item in export:
        tid = item.get("data", {}).get("task_id")
        if tid not in tasks:
            raise SchemaError(f"export item for unknown task {tid!r}")
        task = tasks[tid]
        segs = [s["text"] for s in task["segments"]]
        for ann in item.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            who = ann.get("completed_by")
            who = who.get("id") if isinstance(who, Mapping) else who
            if who not in participants:
                raise SchemaError(f"task {tid}: annotation by unmapped Label Studio user {who!r}")
            where = f"task {tid} annotation {ann.get('id')}"
            regions: dict[str, dict] = {}
            task_level: dict[str, str] = {}
            rels = []
            for r in ann.get("result", []):
                typ, name = r.get("type"), r.get("from_name")
                if typ == "relation":
                    rels.append(r)
                    continue
                rid = r.get("id")
                if typ == "paragraphlabels":
                    labels = r["value"].get("paragraphlabels", [])
                    if len(labels) != 1:
                        raise SchemaError(f"{where}: region {rid} needs exactly one kind")
                    regions.setdefault(rid, {})["kind"] = labels[0]
                    regions[rid]["value"] = r["value"]
                elif name in ("event_id", "commitment", "evidence_role", "certainty", "rationale"):
                    val = r["value"].get("choices", [None])[0] if typ == "choices" else _text(r)
                    regions.setdefault(rid, {})[name] = val
                elif name in ("task_status", "abstain_reason", "events_without_evidence", "extra_relations", "comments"):
                    task_level[name] = r["value"].get("choices", [""])[0] if typ == "choices" else _text(r)
                else:
                    raise SchemaError(f"{where}: unexpected result {name!r} ({typ})")
            events: dict[str, dict] = {}
            region_event: dict[str, str] = {}
            flags = []
            for rid, reg in regions.items():
                if "kind" not in reg:
                    raise SchemaError(f"{where}: per-region answer for region {rid} without a span label")
                eid = reg.get("event_id")
                if not eid:
                    raise SchemaError(f"{where}: region {rid} has no event_id")
                ev = events.setdefault(eid, {"id": eid, "kind": reg["kind"], "commitment": None, "evidence": [],
                                             "onset_from": None, "confirmed_by": None, "rationale": ""})
                if ev["kind"] != reg["kind"]:
                    raise SchemaError(f"{where}: event {eid} has regions with different kinds")
                if reg.get("commitment"):
                    if ev["commitment"] not in (None, reg["commitment"]):
                        raise SchemaError(f"{where}: event {eid} has conflicting commitments")
                    ev["commitment"] = reg["commitment"]
                quotes = _quotes(reg["value"], segs, f"{where} region {rid}")
                role = reg.get("evidence_role") or "evidence"
                if role == "onset_from":
                    if ev["onset_from"] is not None or len(quotes) != 1:
                        raise SchemaError(f"{where}: event {eid} needs one single-segment onset_from region")
                    ev["onset_from"] = quotes[0]
                else:
                    if role == "confirming":
                        if ev["confirmed_by"] is not None:
                            raise SchemaError(f"{where}: event {eid} has two confirming regions")
                        ev["confirmed_by"] = len(ev["evidence"])
                    ev["evidence"].extend(quotes)
                if reg.get("rationale"):
                    ev["rationale"] = (ev["rationale"] + "\n" + reg["rationale"]).strip()
                if reg.get("certainty") == "unsure" and not any(f["event_id"] == eid for f in flags):
                    flags.append({"event_id": eid, "code": "annotator_uncertain", "detail": "Label Studio: unsure"})
                region_event[rid] = eid
            for line in filter(None, (x.strip() for x in task_level.get("events_without_evidence", "").splitlines())):
                parts = line.split()
                if len(parts) != 2 or parts[0] in events:
                    raise SchemaError(f"{where}: bad events_without_evidence line {line!r}")
                events[parts[0]] = {"id": parts[0], "kind": parts[1], "commitment": None, "evidence": [],
                                    "onset_from": None, "confirmed_by": None, "rationale": ""}
            relations = []
            for r in rels:
                labels = r.get("labels") or []
                if len(labels) != 1:
                    raise SchemaError(f"{where}: every relation needs exactly one relation label")
                if r.get("direction", "right") == "bi":
                    raise SchemaError(f"{where}: relations are directed")
                a, b = region_event.get(r.get("from_id")), region_event.get(r.get("to_id"))
                if a is None or b is None:
                    raise SchemaError(f"{where}: relation between unknown regions")
                src, tgt = (a, b) if r.get("direction", "right") == "right" else (b, a)
                relations.append({"source": src, "target": tgt, "kind": labels[0]})
            for line in filter(None, (x.strip() for x in task_level.get("extra_relations", "").splitlines())):
                parts = line.split()
                if len(parts) != 3:
                    raise SchemaError(f"{where}: bad extra_relations line {line!r}")
                relations.append({"source": parts[0], "kind": parts[1], "target": parts[2]})
            relations = [dict(t) for t in {tuple(sorted(r.items())) for r in relations}]
            relations.sort(key=lambda r: (r["source"], r["target"], r["kind"]))
            abstain = task_level.get("task_status") == "abstain"
            if abstain and (events or relations):
                raise SchemaError(f"{where}: an abstention carries no events")
            output = {"rubric_version": task["rubric_version"],
                      "abstain": {"reason": task_level.get("abstain_reason") or "not stated"} if abstain else None,
                      "events": [] if abstain else list(events.values()), "relations": [] if abstain else relations}
            submitted = ann.get("updated_at") or ann.get("created_at")
            responses.append(HumanResponse(
                task_id=tid, participant_id=participants[who], rubric_version=task["rubric_version"],
                submitted_at=_parse_ts(submitted, where), active_seconds=ann.get("lead_time"), output=output,
                event_flags=flags, comments=task_level.get("comments", ""), interface="label_studio"))
    return responses


def _parse_ts(value: Optional[str], where: str) -> datetime:
    if not value:
        raise SchemaError(f"{where}: no submission timestamp")
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
