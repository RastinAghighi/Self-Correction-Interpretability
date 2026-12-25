"""Incidents of a campaign and what a verified decision does to them (TV-I2.3; D6 Option C, IR1-IR22).

Nothing is stored as a state. :func:`open_incidents` derives every incident again from the settled history, its results
and the comparisons of batch rows, of the current campaign and of its predecessors; then it asks for each one whether an
authentic decision fits AND the evidence supports the route that it names. So replay, a restart, the order of the inputs
and a decision that is supplied twice change nothing, and a decision whose support disappears stops having an effect,
while the decision itself remains.

* A FAILURE is settled only through D-328 (:func:`~.records.incident_state`): the owner signs which failed evidence and
  which passing evidence. The passing evidence is derived HERE from committed results of the corrected campaign.
* An open question is disposed of by ``dispose_finding`` over one of :data:`ROUTES`. A signature alone, or a later green
  repetition alone, disposes of nothing.

Neither grants an attempt, a budget or a permission. Original observations keep their classification."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Optional, Sequence

from ...contracts.execution_plan import (DecisionSubject, EvidenceDecision, ResearcherDecision, SignedReconciliation,
                                         read_decision)
from ...contracts.operation_readiness import GateEvidence, content_identifier
from ...errors import SchemaError
from ...storage.ids import canonical_json, content_digest
from .budget import PEAKS
from .evidence import Incident
from .outputs import REQUIREMENT, findings
from .qualification import (INDEPENDENT, PROCEDURE_SHA256, CaseEvidence, EvidenceReader, QualificationSource, _decided,
                            _documents, configuration_identity, subject_problems)
from .records import RETENTION, TechnicalIncident, incident_state, retention_category
from .results import ResultStore

ROUTES = {
    "frozen_methodology": "the unchanged comparison, repeated from the original stored states, does not give the finding",
    "corrective_implementation": "another implementation, whose own campaign shows the same cases without a finding",
    "scope_exclusion": "the affected cells, established as isolated, are given up; they stay unsupported",
    "methodology_amendment": "another approved policy or procedure, confirmed by independent evidence under it",
    "completed_retry": "an external interruption whose one permitted retry completed"}
# Categories whose incidents concern the execution they occurred in. Every other one speaks about something shared:
# authority, environment, integrity, generation, capture, storage, evidence.
OWN_SCOPE = {"F4", "F8", "F9", "F11"}
EVERYTHING = ("everything",)


class Affected(NamedTuple):
    cells: tuple[str, ...]                             # empty: everything
    basis: str


class IncidentStatus(NamedTuple):
    incident: TechnicalIncident
    campaign_id: str
    case_id: str
    affected: Affected
    state: str                                         # open | excluded | resolved
    decision_id: Optional[str]
    route: Optional[str]
    replacement: tuple[str, ...]
    reasons: tuple[str, ...]                           # why it is open
    waived: tuple[tuple[str, int, int, str, str], ...]      # observations that no longer count, still reported

    @property
    def blocks(self) -> bool:
        return self.state != "resolved"

    def incident_for_judge(self) -> Incident:
        i = self.incident
        return Incident(category=i.category, severity=i.severity, summary=i.summary, cells=self.affected.cells,
                        blocking_rule=i.blocking_rule)

    def record(self) -> dict[str, Any]:
        i = self.incident
        return {"incident_id": i.incident_id, "campaign_id": self.campaign_id, "category": i.category, "severity": i.severity,
                "action": i.action, "disposition": i.disposition, "blocking_rule": i.blocking_rule, "summary": i.summary,
                "case_id": self.case_id, "attempt_id": i.attempt_id, "failed_evidence_id": i.failed_evidence_id,
                "original_evidence": list(i.diagnostics_sha256), "coordinates": [c.model_dump(mode="json") for c in i.coordinates],
                "numerical_policy_sha256": i.numerical_policy_sha256, "cells": list(self.affected.cells),
                "scope_basis": self.affected.basis, "state": self.state, "decision_id": self.decision_id, "route": self.route,
                "replacement_evidence": list(self.replacement), "reasons": list(self.reasons), "consumed": i.consumed.model_dump(mode="json")}


def affected(source: QualificationSource, category: str, case_id: str) -> Affected:
    """Which cells an incident concerns, from the dependencies of the plan. Isolation is established, never assumed: the
    category speaks about this execution only, and the case and everything that depends on it or is compared with it
    belong to batch cells. Otherwise it is everything (IR7, IR8)."""
    if category not in OWN_SCOPE:
        return Affected((), "this category concerns shared infrastructure, so every cell depends on it")
    reached, cells = {case_id}, set()                  # type: tuple[set[str], set[str]]
    known = {c.case_id for c in source.plan.cases}
    if case_id not in known:
        return Affected((), "it belongs to no case of the plan alone")
    for c in source.plan.cases:                        # planned in order: what a case names comes before it
        if reached & {*c.depends_on, *c.compare_with}:
            reached.add(c.case_id)
    for c in source.plan.cases:
        if c.case_id in reached:
            mine = {x.removeprefix("batch:") for x in c.covers if x.startswith("batch:")}
            if not mine:
                return Affected((), f"{c.case_id} depends on it and belongs to no single cell")
            cells |= mine
    return Affected(tuple(sorted(cells)), "in the plan only these cells contain, depend on or are compared with "
                                          f"{case_id}; the category concerns this execution alone")


def _derived(source: QualificationSource, readers: Mapping[str, EvidenceReader]) -> Iterator[tuple[TechnicalIncident, Optional[GateEvidence]]]:
    """Every incident of one campaign, from its records alone."""
    history = source.ledger.history()
    for r in readers.values():
        for f in findings(history, r.results.require, execution=r.document.execution, document=r.document,
                          provenance=r.assignments.provenance, more=r.rows_against_twins):
            yield f


def corrective_evidence(source: QualificationSource, e: CaseEvidence, incident: TechnicalIncident, case_id: str, origin: EvidenceReader
                        ) -> tuple[Optional[GateEvidence], tuple[str, ...], str]:
    """(the passing evidence that a D-328 decision may rely on, the results behind it, why there is none). It exists only
    while every planned run of the same case is complete and without a finding in THIS campaign, under the SAME policies
    and in a configuration that is not the failed one: a repetition corrects nothing, and other limits judge anew."""
    rows = e.found.get(case_id, [])
    bad = [o for o in rows if o.status != "pass"]
    if not rows or bad:
        return None, (), f"{case_id} has no complete result without a finding: {bad[0].detail if bad else 'not performed'}"
    results = tuple(sorted({x for o in rows for x in o.results} - set(incident.diagnostics_sha256)))
    if not results:
        return None, (), "there is no other evidence than the incident's own"
    reader = next(r for r in e.readers.values() if case_id in r.document.case_ids)
    d = reader.document
    if d.operation != incident.operation:
        return None, (), "the corrected evidence belongs to another operation"
    if (d.numerical_policy_sha256, d.reference_policy_sha256) != (incident.numerical_policy_sha256, incident.reference_policy_sha256):
        return None, (), "the policy changed as well: another limit does not correct a failure"
    if configuration_identity(d, reader.assignments.storage) == configuration_identity(origin.document, origin.assignments.storage):
        return None, (), "nothing was corrected: the implementation did not change, nor did anything else in the configuration"
    when = max(datetime.fromisoformat(x["detail"]["at"]) for x in source.ledger.history() if x["detail"].get("result_sha256") in results)
    requirement, kind = REQUIREMENT[d.operation]
    data = {"operation": d.operation, "requirement_id": requirement, "kind": kind, "infrastructure_track": d.infrastructure_track,
            "status": "passed", "implementation_version": d.environment.implementation_commit, "bound": {},
            "procedure": "tv-i2.3 evidence derived from committed results", "evidence_date": when.date(),
            "report_ref": f"campaign {source.ledger.campaign_id}: {case_id}", "details": {
                "corrects": incident.incident_id, "case_id": case_id, "campaign_id": source.ledger.campaign_id, "results": list(results),
                "configuration_sha256": configuration_identity(d, reader.assignments.storage)}, "provenance": reader.assignments.provenance}
    return GateEvidence.model_validate({**data, "evidence_id": content_identifier(GateEvidence, data)}), results, ""


class _Case(NamedTuple):
    """One incident with everything the routes ask about."""

    source: QualificationSource                        # the current campaign
    evidence: CaseEvidence
    origin: QualificationSource                        # the campaign in which it occurred
    reader: EvidenceReader                             # ... and the execution
    incident: TechnicalIncident
    failed: Optional[GateEvidence]
    slot: Any
    where: Affected
    criteria_ok: bool

    @property
    def earlier(self) -> bool:
        return self.origin is not self.source

    @property
    def policies(self) -> tuple[str, str]:
        """Those the current campaign was judged under."""
        d = next(iter(self.evidence.readers.values())).document
        return d.numerical_policy_sha256, d.reference_policy_sha256


def _replacement(c: _Case, route: str) -> tuple[tuple[str, ...], list[str]]:
    """(evidence that supports the route now, why the route is not available)."""
    i, case = c.incident, c.slot.case_id
    rows = c.evidence.found.get(case, [])
    commit = c.reader.document.environment.implementation_commit
    if route == "scope_exclusion":
        return (), [] if c.where.cells else ["the incident is not isolated, so no scope can be excluded for it: " + c.where.basis]
    if route == "completed_retry":
        mine = [a for a in c.origin.ledger.attempts if a.unit.unit_id == i.unit_id]
        done = [a for a in mine if a.number == 2 and a.state == "completed"]
        if i.category != "F9" or c.earlier or not done:
            return (), ["there is no completed retry of an external interruption"]
        good = tuple(sorted({x for o in rows if o.status == "pass" and o.sequence_index == c.slot.sequence_index for x in o.results}))
        return good, [] if good else ["the retry gave no usable evidence"]
    if route == "frozen_methodology":
        if c.earlier or i.category != "F4" or i.disposition not in ("investigation", "undefined"):
            return (), ["only an open numerical question of this campaign can be answered by its own stored states"]
        planned = c.evidence.source.plan
        source_case = next(x for x in planned.cases if x.case_id == case)
        if source_case.group != "cache_free" or planned.reference_policy is not None:
            return (), ["the states behind every pair of this comparison were not kept, so it cannot be repeated"]
        again = c.evidence.repeated(source_case, c.slot.sequence_index)
        if again is None or set(z for z, n in again["zones"].items() if n) != {"green"}:
            return (), ["the comparison repeated from the stored states gives the same finding"]
        return (content_digest(again),), []
    # both remaining routes need another campaign: a later pass of the same one never answers it
    if not c.earlier:
        return (), ["the finding stands in this campaign; a correction or an amendment needs its own"]
    commits = {r.document.environment.implementation_commit for r in c.evidence.readers.values()}
    if route == "corrective_implementation":
        _, results, why = corrective_evidence(c.source, c.evidence, i, case, c.reader)
        out = [why] if why else []
        if commits == {commit} or len(commits) != 1:
            out.append("the implementation did not change")
        if (i.numerical_policy_sha256, i.reference_policy_sha256) != c.policies:
            out.append("the policy changed as well: that is an amendment")
        return results, out
    current = c.policies                        # methodology_amendment
    out = []
    if (i.numerical_policy_sha256, i.reference_policy_sha256) == current:
        out.append("no policy was amended")
    if not c.criteria_ok:
        out.append("the amended criteria were not approved before the observations they judge")
    group = next((x.group for x in c.origin.plan.cases if x.case_id == case), None)
    independent = [x for x in c.source.plan.cases if x.phase in INDEPENDENT and x.group == group and x.case_id in c.evidence.found and
                   (not c.where.cells or {f"batch:{k}" for k in c.where.cells} & set(x.covers))]
    found = [o for x in independent for o in c.evidence.found[x.case_id]]
    if not found or any(o.status != "pass" for o in found):
        out.append("there is no independent evidence without a finding under the amended criteria")
    return tuple(sorted({x for o in found for x in o.results} - set(i.diagnostics_sha256))), out


def _subject(c: _Case, route: str, replacement: Sequence[str], outcome: str = "approved") -> DecisionSubject:
    i, d = c.incident, c.reader.document
    return DecisionSubject(
        subject_id=i.incident_id, outcome=outcome, campaign_id=c.origin.ledger.campaign_id, technical_plan_sha256=i.technical_plan_sha256,
        configuration_sha256=configuration_identity(d, c.reader.assignments.storage), numerical_policy_sha256=i.numerical_policy_sha256,
        reference_policy_sha256=i.reference_policy_sha256, procedure_sha256=PROCEDURE_SHA256, scope=c.where.cells or EVERYTHING,
        evidence=tuple(sorted(set(i.diagnostics_sha256))), route=route, replacement=tuple(replacement))


def _cases(source: QualificationSource, e: CaseEvidence, criteria_ok: bool) -> Iterator[_Case]:
    todo, seen = [source], set()                       # type: tuple[list[QualificationSource], set[int]]
    while todo:
        s = todo.pop(0)
        if id(s) in seen:
            continue
        seen.add(id(s))
        todo += s.predecessors
        readers = e.readers if s is source else {k: EvidenceReader(s, d) for k, d in _documents(s)[0].items()}
        slots = {a.unit.unit_id: a.unit.slot for a in s.ledger.attempts}
        for incident, failed in _derived(s, readers):
            slot = slots[incident.unit_id]             # type: ignore[index]
            yield _Case(source, e, s, readers[incident.execution_plan_sha256], incident, failed, slot,
                        affected(s, incident.category, slot.case_id), criteria_ok)


def _status(c: _Case, decisions: Sequence[SignedReconciliation], disposals: Mapping[str, EvidenceDecision], refused: Sequence[str],
            trust, now) -> IncidentStatus:
    i, case, reasons = c.incident, c.slot.case_id, []

    def result(state: str, d: Optional[str] = None, route: Optional[str] = None, replacement=(), waived=()) -> IncidentStatus:
        return IncidentStatus(i, c.origin.ledger.campaign_id, case, c.where, state, d, route, tuple(replacement),
                              () if state == "resolved" else tuple(dict.fromkeys(reasons)), tuple(waived))

    if not i.blocks:
        return result("resolved")
    mine = sorted((d for d in disposals.values() if d.subject is not None and d.subject.subject_id == i.incident_id),
                  key=lambda d: d.reconciliation_id)
    if any(d.subject.outcome == "rejected" for d in mine):                                          # type: ignore[union-attr]
        reasons.append("the owner rejected a disposition of it; a later approval has to supersede that by revoking it")
        return result("open")
    if i.disposition == "failure":                     # D-328, over evidence that is derived here
        relied, results, why = corrective_evidence(c.source, c.evidence, i, case, c.reader) if c.earlier else (
            None, (), "a failure is answered by the evidence of a corrected campaign, not by this one")
        if relied is not None:
            s = incident_state(i, [c.failed, relied], decisions, trust, now=now)                     # type: ignore[list-item]
            if s.state == "resolved_by_verified_decision":
                return result("resolved", s.decision_id, "resolve_failure (D-328)", results)
            reasons += [x for x in s.reasons]
        else:
            reasons.append(why)
    for d in mine:
        s, route = d.subject, str(d.subject.route)                                                   # type: ignore[union-attr]
        if i.disposition == "failure" and route != "scope_exclusion":
            reasons.append(f"{d.reconciliation_id}: a failure is settled by a decision about its failed evidence (D-328)")
            continue
        replacement, why_not = _replacement(c, route)
        problems = [*why_not]
        if not problems:
            problems = subject_problems(d, _subject(c, route, replacement))
            if route == "corrective_implementation":
                new = next(iter(c.evidence.readers.values())).document.environment.implementation_commit
                if (d.from_implementation, d.to_implementation) != (c.reader.document.environment.implementation_commit, new):
                    problems.append("another implementation")
        if problems:
            reasons += [f"{d.reconciliation_id} ({route}): {p}" for p in problems]
            continue
        at = (case, c.slot.run_index, c.slot.sequence_index)
        waived = [(*at, *x) for x in {"frozen_methodology": [("numerical", k) for k in ("fail", "investigate", "undefined")],
                                      "completed_retry": [("execution", "incomplete")]}.get(route, ())]
        return result("excluded" if route == "scope_exclusion" else "resolved", d.reconciliation_id, route, replacement, waived)
    reasons += [x for x in refused if any(x.startswith(str(d.decision.reconciliation_id)) and d.decision.subject is not None and
                                          d.decision.subject.subject_id == i.incident_id for d in decisions)]
    return result("open") if reasons else IncidentStatus(i, c.origin.ledger.campaign_id, case, c.where, "open", None, None, (), (
        "no verified decision disposes of it",), ())


def open_incidents(source: QualificationSource, e: CaseEvidence, decisions: Sequence[SignedReconciliation] = (), trust=None, *,
                   now: Optional[datetime] = None) -> list[IncidentStatus]:
    """Every incident of the campaign and its predecessors with the state that evidence and decisions give it now."""
    from .qualification import _criteria_problems

    ok = not _criteria_problems(source, decisions, trust, now)[0]
    disposals, refused = _decided("dispose_finding", decisions, trust, now)
    out = [_status(c, decisions, disposals, refused, trust, now) for c in _cases(source, e, ok)]
    if len({s.incident.incident_id for s in out}) != len(out):
        raise SchemaError("two incidents with one identity")
    return sorted(out, key=lambda s: s.incident.incident_id)


def evidence_of(source: QualificationSource) -> CaseEvidence:
    return CaseEvidence(source, {k: EvidenceReader(source, d) for k, d in _documents(source)[0].items()})


def proposal_for(source: QualificationSource, incident_id: str, route: str, *, outcome: str = "approved") -> dict[str, Any]:
    """What the owner would have to sign, or why the evidence does not support that route. It signs nothing."""
    e = evidence_of(source)
    c = next((x for x in _cases(source, e, True) if x.incident.incident_id == incident_id), None)
    if c is None:
        raise SchemaError(f"{incident_id} is no incident of these campaigns")
    if route == "resolve_failure":
        relied, results, why = corrective_evidence(c.source, e, c.incident, c.slot.case_id, c.reader) if c.earlier else (None, (), "it needs a corrected campaign")
        return {"kind": "resolve_failure", "problems": [why] if why else [], "failed": c.failed, "relied_on": relied, "results": results,
                "operation": c.incident.operation}
    replacement, why = _replacement(c, route)
    return {"kind": "dispose_finding", "problems": why, "subject": None if why else _subject(c, route, replacement, outcome),
            "from_implementation": c.reader.document.environment.implementation_commit if route == "corrective_implementation" else None,
            "to_implementation": next(iter(e.readers.values())).document.environment.implementation_commit if
            route == "corrective_implementation" else None, "operation": c.incident.operation}


# -- reports, history of decisions, retention --------------------------------------------------------------------------------------------


def incident_report(states: Sequence[IncidentStatus]) -> tuple[str, str]:
    """(machine, human). Both are renderings of what was derived now; a stored copy establishes nothing."""
    rows = [s.record() for s in states]
    out = ["# Technical incidents", "", f"{len(rows)} incidents, {sum(s.state == 'open' for s in states)} open, "
           f"{sum(s.state == 'excluded' for s in states)} with an excluded scope, {sum(s.state == 'resolved' for s in states)} resolved.", ""]
    for r in rows:
        out += [f"## {r['incident_id']}", "", f"- Category {r['category']}, severity {r['severity']} ({r['action']}), {r['disposition']}, "
                f"rule: {r['blocking_rule']}", f"- Finding: {r['summary']}", f"- Campaign {r['campaign_id']}, case {r['case_id']}, attempt "
                f"{r['attempt_id']}", f"- Affected: {', '.join(r['cells']) or 'everything'} ({r['scope_basis']})",
                f"- Original evidence: {', '.join(r['original_evidence'])}" + (f"; failed record {r['failed_evidence_id']}" if
                                                                               r["failed_evidence_id"] else ""),
                f"- State: {r['state']}" + (f" by {r['decision_id']}, {r['route']}, relying on {', '.join(r['replacement_evidence']) or 'no replacement'}"
                                            if r["decision_id"] else ""), *(f"- Open because: {x}" for x in r["reasons"]), ""]
    return canonical_json({"incidents": rows}) + "\n", "\n".join(out)


def keep_decision(root: Path, item: SignedReconciliation | ResearcherDecision, *, room: Optional[Callable[[int, str], None]] = None) -> Path:
    """Append one decision to the history. The same one again changes nothing; none is ever replaced or removed.
    ``room``: :meth:`~.campaign_ledger.CampaignLedger.admit_administrative` of the campaign, asked before a new one is
    written (TV-1-P2)."""
    from ...generation.natural import _bytes, create_exclusive

    item = type(item).model_validate(item.model_dump(mode="json"))
    if not isinstance(item, (SignedReconciliation, ResearcherDecision)):
        raise TypeError("only a signed or recorded decision is kept")
    data = item.model_dump(mode="json")
    p = Path(root) / f"{item.decision.reconciliation_id}-{content_digest(data)[:12]}.json"
    if room is not None and not p.exists():
        room(len(_bytes(data)), "a decision")
    p.parent.mkdir(parents=True, exist_ok=True)
    create_exclusive(p, data)
    return p


def kept_decisions(root: Path) -> list[SignedReconciliation | ResearcherDecision]:
    """Every decision of the history. Whether one has an effect is derived where it is used."""
    import json

    return [read_decision(json.loads(p.read_bytes())) for p in sorted(Path(root).glob("*.json"))]


def retention_plan(source: QualificationSource, *, decisions: Sequence[SignedReconciliation] = (), trust=None,
                   now: Optional[datetime] = None) -> dict[str, Any]:
    """What each file is kept as, and which temporary ones COULD be released (IR19). Nothing is released here, and an
    original activation is never temporary. The obligations are closed when the verdict derived now is supported and
    accepted by the owner, and no incident blocks; what belongs to an incident stays mandatory."""
    from .qualification import accepted_by, qualify

    q = qualify(source, decisions=decisions, trust=trust, now=now)
    accepted, _ = accepted_by(q, decisions, trust, now)
    closed = q.supported and accepted is not None and all(i["state"] == "resolved" for i in q.incidents)
    rows = []
    places = [(area, base, p) for area, base in (("results", Path(source.results)), ("store", Path(source.store.root)))
              for p in sorted(base.rglob("*")) if p.is_file()]
    for area, base, p in places:
        where = p.relative_to(base).parts[0]
        staged = p.name.startswith("staged-") or (area, where) == ("store", "staging")
        kind = {"references": "reference_activations", "sessions": "resource_history", "incidents": "incident",
                "comparisons": "comparison_summary"}.get(where, "staging_shard" if staged else "original_activations" if
                                                         p.suffix in (".safetensors", ".shard") else "storage_record" if
                                                         area == "store" else "sequence_evidence")
        category = retention_category(kind, failed=bool(q.incidents))
        rows.append({"file": f"{area}/{p.relative_to(base).as_posix()}", "bytes": p.stat().st_size, "kind": kind, "category": category,
                     "releasable": category == "C" and closed})
    size = lambda keep: sum(r["bytes"] for r in rows if keep(r))  # noqa: E731
    return {"categories": RETENTION, "files": rows, "bytes": {k: size(lambda r, k=k: r["category"] == k) for k in RETENTION},
            "releasable_bytes": size(lambda r: r["releasable"]), "released": 0, "obligations_closed": closed,
            "accepted_by": accepted}


def storage_account(source: QualificationSource, *, reports: Optional[Path] = None, decisions: Optional[Path] = None) -> dict[str, Any]:
    """Every byte the campaign holds, also what no operation reserved: ledger records, decisions and reports. The sum is
    compared with the approved storage; a bound for the metadata is still not established (G6)."""
    areas = {k: int(v) for k, v in source.store.disk_usage().items()}
    trusted = [source.ledger.campaign_root, source.ledger.trust.accounting_root / "technical"]
    held = {**{f"store:{k}": v for k, v in areas.items()}, "results": ResultStore(Path(source.results)).bytes(),
            "ledger": sum(ResultStore(p).bytes() for p in trusted), "decisions": ResultStore(decisions).bytes() if decisions else 0,
            "reports": ResultStore(reports).bytes() if reports else 0}
    volumes: dict[str, Any] = {}                       # what every operation measured; peaks are not added up
    results = ResultStore(Path(source.results) / "operations")
    for e in source.ledger.history():
        if e["kind"] != "settle" or not e["detail"].get("result_sha256"):
            continue
        for x in results.require(e["key"], e["detail"]["result_sha256"]).content["accounting"].get("work", ()):
            k, v = x["kind"], x["value"]
            if k in ("dense_capture_bytes", "retained_bytes", "cumulative_written_bytes", "temporary_peak_bytes", "live_peak_bytes"):
                old = volumes.setdefault(k, {"bytes": 0, "operations_not_established": 0})
                if v is None:
                    old["operations_not_established"] += 1
                else:
                    old["bytes"] = max(old["bytes"], v) if k in PEAKS else old["bytes"] + v
    limit = source.ledger.configuration.allocation.total.storage_bytes or 0
    reserved = sum((a.charge.storage_bytes or 0) for a in source.ledger.attempts)
    outside = held["ledger"] + held["decisions"] + held["reports"]
    return {"held_bytes": held, "volumes": volumes, "total_bytes": sum(held.values()), "charged_to_operations_bytes": reserved,
            "evidence_metadata_outside_operations_bytes": outside, "metadata_allowance_bytes": source.ledger.configuration.metadata_allowance_bytes,
            "allowance_exceeded": outside > source.ledger.configuration.metadata_allowance_bytes, "limit_bytes": limit,
            "within_limit": sum(held.values()) <= limit, "bound": None,
            "note": "measured, not bounded: the owner decision G6 about metadata is open"}
