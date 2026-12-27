"""What a technical campaign hands to the evidence layer (TV-I2.2; consumed by TV-I2.3).

Work by kind, separate timings, and one :class:`~.records.TechnicalIncident` for every failure or open question that the
settled history and its durable results contain. Everything here is DERIVED from those records: deriving it again gives
the same incidents, and nothing here resolves one, qualifies anything or answers a readiness gate."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Optional, Sequence

from ...contracts.common import RecordProvenance
from ...contracts.operation_readiness import GateEvidence, content_identifier
from ...errors import SchemaError
from ...storage.ids import content_digest
from .budget import UnitAttempt, Work, total
from .records import Coordinate, Scope, TechnicalIncident, build_incident

# failure class -> (incident category, severity, disposition). Every one of them blocks (R7); severity 3 is not used.
CLASSES: dict[str, tuple[str, int, str]] = {
    "integrity": ("F3", 0, "failure"), "checksum_failure": ("F7", 0, "failure"), "storage_write_failure": ("F7", 1, "failure"),
    "capture_failure": ("F6", 1, "failure"), "out_of_memory": ("F8", 1, "failure"), "runtime_exception": ("F5", 1, "failure"),
    "execution_time_limit": ("F8", 2, "incomplete"), "resource_ceiling": ("F8", 2, "incomplete"),
    "owner_stop": ("F1", 2, "blocked"), "authorization_ended": ("F1", 2, "blocked"),
    "hardware_fault": ("F9", 2, "incomplete"), "process_interrupted": ("F9", 2, "incomplete"),
    "infrastructure_timeout": ("F9", 2, "incomplete")}
UNKNOWN = ("F5", 1, "failure")
ZONES = {"fail": ("F4", 1, "failure"), "undefined": ("F4", 1, "undefined"), "investigate": ("F4", 2, "investigation")}
OUTSTANDING = ("F11", 2, "incomplete")
# the requirement that a failure of the runner speaks against (existing gates; none is added)
REQUIREMENT = {"bounded_pretrained_validation": ("hf_generation_and_capture", "implementation"),
               "bounded_pretrained_generation_validation": ("transformers_decoding_engine", "implementation"),
               "execution_configuration_validation": ("pretrained_capture_parity", "pretrained_validation")}


class Finding(NamedTuple):
    incident: TechnicalIncident
    evidence: Optional[GateEvidence]                   # the failed evidence, only for a failure


def work_items(content: Mapping[str, Any], *, state_bytes: int, layers: int, retained: int, temporary: int) -> list[Work]:
    """Consumption of one operation by kind. Kinds are never added to each other; ``None`` was not established."""
    out = []

    def add(kind: str, value: Optional[int], source: str) -> None:
        out.append(Work(kind=kind, figure="consumed", value=value, source=source))                    # type: ignore[arg-type]

    facts = content.get("facts", [])
    if facts:
        origin = {s["binding"]["execution"]["input_origin"] for s in content["sequences"]}
        natural = origin == {"natural_sampled"}
        add("natural_prompt_tokens" if natural else "controlled_context_tokens", sum(len(f["prompt"]) for f in facts), "facts")
        add("sampled_tokens" if natural else "controlled_feed_tokens", sum(len(f["emitted"]) for f in facts), "facts")
        rows = sum(layers * (max(len(f["emitted"]) - 1, 0) + (len(f["prompt"]) if _with_prompt(s["capture"]) else 0))
                   for s, f in zip(content["sequences"], facts) if "capture" in s)
        add("dense_capture_bytes", rows * state_bytes, "captured rows of all layers in their native type")
    settled = content.get("settlement", [])
    if any(x["references"][0] for x in settled):
        add("reference_forwards", sum(x["references"][0] for x in settled), "settlement")
        add("reference_tokens", sum(x["references"][1] for x in settled), "settlement")
    add("retained_bytes", retained, "growth of the store and the results, before the result file")
    add("cumulative_written_bytes", retained + temporary, "retained and temporary files; rewritten journal pages are not visible here")
    add("temporary_peak_bytes", temporary, "spilled complete forward")
    peak = content.get("peak_host_bytes") or (content.get("verification") or {}).get("validator_peak_host_bytes")
    add("live_peak_bytes", peak, "host bytes held by the observer; no device peak is known here")
    return out


def _with_prompt(capture: Mapping[str, Any]) -> bool:
    return str(capture["policy"]["scope"]).startswith("prompt")


def timings(m: Mapping[str, Any]) -> dict[str, Optional[float]]:
    """Categories of the H13 comparison from the capture and storage of Stage 6."""
    def g(*names: str) -> Optional[float]:
        found = [float(m[n]) for n in names if n in m]
        return sum(found) if found else None

    return {"capture": g("hook_seconds", "finalize_seconds"), "device_to_host_transfer": g("sink_storage_transfer_seconds"),
            "compression": g("sink_storage_encode_seconds"),
            "storage": g("sink_storage_write_seconds", "sink_storage_sync_payload_sync_seconds", "sink_storage_sync_journal_seconds"),
            "storage_verification": g("sink_storage_verify_seconds"), "storage_wait": g("sink_storage_wait_seconds")}


def _evidence(operation: str, class_: str, detail: Mapping[str, Any], when: datetime, commit: Optional[str],
              provenance: RecordProvenance) -> GateEvidence:
    requirement, kind = REQUIREMENT[operation]
    data = {"operation": operation, "requirement_id": requirement, "kind": kind, "infrastructure_track": "target_shared_pool",
            "status": "failed", "implementation_version": commit, "bound": {}, "procedure": "tv-i2.2 bounded technical runner",
            "evidence_date": when.date(), "details": {"failure": class_, **detail}, "provenance": provenance}
    return GateEvidence.model_validate({**data, "evidence_id": content_identifier(GateEvidence, data)})


def _open_outcomes(content: Mapping[str, Any]) -> dict[str, list[int]]:
    """Outcome -> generated indices, for everything that is not verified."""
    ev, out = content.get("evidence") or {}, {}                                                       # type: ignore[var-annotated]
    for c in ev.get("comparisons", []):
        if c["outcome"] != "verified":
            out.setdefault(c["outcome"], set()).add(c["index"])
    for i, _, o in ev.get("outcomes") or content.get("outcomes", []):
        if o != "verified":
            out.setdefault(o, set()).add(i)
    return {k: sorted(v) for k, v in out.items()}


def judged(content: Mapping[str, Any]) -> Iterator[tuple[str, tuple[str, int, str], str, Sequence[int]]]:
    """(class, rule, summary, generated indices) of everything in one judged comparison that is not verified."""
    if not content.get("blockers"):
        control = content.get("control") or {}
        if control and control.get("binding", True) and not control["same_ids"]:
            yield "changed trajectory", ("F5", 1, "failure"), "a control did not reproduce its source", ()
        return
    outcomes = _open_outcomes(content)
    zones: dict[str, int] = {}
    for t in [*(content.get("comparisons") or {}).values(), content.get("suffix") or {}]:
        for z, n in (t.get("zones") or {}).items():
            zones[z] = zones.get(z, 0) + n
    named = False
    for z, rule in ZONES.items():
        if zones.get(z):
            named = True
            at = outcomes.get({"fail": "failed", "investigate": "investigate", "undefined": "undefined"}[z], [])
            yield f"numerical {z}", rule, f"{zones[z]} comparisons: {z}", at
    rest = {k: v for k, v in outcomes.items() if k not in ("failed", "investigate", "undefined")}
    if rest or not named:                              # nothing measured is wrong, but something required is absent
        yield "outstanding evidence", OUTSTANDING, "; ".join(map(str, content["blockers"][:5])), sorted(
            {i for v in rest.values() for i in v})


def findings(events: Sequence[Mapping[str, Any]], result_of, *, execution, document, provenance: RecordProvenance,
             more: Optional[Callable[[Mapping[str, Any]], Iterable[Mapping[str, Any]]]] = None) -> Iterator[Finding]:
    """Incidents of one execution's settled operations. ``result_of(key, sha)`` returns the verified durable result.
    ``more(content)`` adds comparisons that a reader derives from it later (batch rows against their solo twins); each
    names its ``sequence_index``."""
    for e in events:
        d = e["detail"]
        if e["kind"] != "settle" or "units" not in d or d["units"][0]["execution_plan_sha256"] != document.binding_sha256:
            continue
        when, content = datetime.fromisoformat(d["at"]), None
        if d.get("result_sha256"):
            content = result_of(e["key"], d["result_sha256"]).content
        units = [UnitAttempt.model_validate(u) for u in d["units"]]
        used = total(u.charge for u in units)          # what is unknown stays charged with its reservation

        def build(class_: str, rule: tuple[str, int, str], unit: UnitAttempt, summary: str, indices=(), **also) -> Finding:
            category, severity, disposition = rule
            detail = {"operation": e["key"], "result_sha256": d.get("result_sha256"), "attempt_id": unit.attempt_id,
                      "observation": d.get("observation"), **also}
            ev = _evidence(document.operation, class_, detail, when, document.environment.implementation_commit, provenance) if \
                disposition == "failure" else None
            slot = unit.unit.slot
            return Finding(build_incident(
                execution=execution, category=category, severity=severity, disposition=disposition, summary=summary[:500],
                blocking_rule=f"unresolved {class_}", execution_plan_sha256=document.binding_sha256,
                technical_plan_sha256=document.technical_plan_sha256, unit_id=unit.unit.unit_id,
                attempt_id=unit.attempt_id, operation=document.operation, requirement_id=REQUIREMENT[document.operation][0],
                failed_evidence_id=ev.evidence_id if ev else None, scope=Scope(resolved=False),
                configuration_sha256=unit.unit.configuration_sha256, numerical_policy_sha256=document.numerical_policy_sha256,
                reference_policy_sha256=document.reference_policy_sha256,
                coordinates=tuple(Coordinate(sequence_id=f"{slot.case_id}#{slot.sequence_index}", position=i) for i in indices),
                consumed=used, diagnostics_sha256=tuple(x for x in (d.get("result_sha256"), d.get("observation")) if x),
                provenance=provenance), ev)

        for u in units:
            if u.state == "failed":
                yield build(str(u.failure), CLASSES.get(str(u.failure), UNKNOWN), u, f"{u.unit.slot.case_id}: {u.failure}")
        if content is None:
            continue
        for class_, rule, summary, at in judged(content):
            yield build(class_, rule, units[0], summary, at)
        for x in more(content) if more is not None else ():
            unit = next(u for u in units if (u.unit.slot.case_id, u.unit.slot.sequence_index) == (
                x["case_id"], x["sequence_index"]))
            for class_, rule, summary, at in judged(x):
                yield build(class_, rule, unit, f"{x['case_id']} row {x['sequence_index']}: {summary}", at, twin=content_digest(x))


def publish(root: Path, found: Sequence[Finding]) -> list[str]:
    """Each incident and each failed evidence once, by its own id. An existing record is compared and never replaced."""
    from ...generation.natural import create_exclusive

    out = []
    for f in found:
        for record, key in ((f.evidence, "evidence_id"), (f.incident, "incident_id")):
            if record is None:
                continue
            data = record.model_dump(mode="json")
            p = Path(root) / f"{data[key]}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            create_exclusive(p, data)
        out.append(f.incident.incident_id)
    if len(set(out)) != len(out):
        raise SchemaError("two findings with one identity")
    return out
