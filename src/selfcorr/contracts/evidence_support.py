"""Integrity of the report behind a readiness evidence record (M8.1; D-348).

A :class:`~selfcorr.contracts.operation_readiness.GateEvidence` record is a claim; the report it refers to is what
supports it. A passing record supports operational readiness only while that report

* exists below the artifact location the evaluator names (``artifact_root``),
* has exactly the content whose SHA-256 the record states (``details["report_sha256"]``), and
* says itself which result it reports: one line written by :func:`subject_line`, naming the operation, the requirement
  and a digest of the context and outcome (track, implementation, bindings, component identities, thresholds,
  measurements, status). A report of another requirement, context or outcome therefore never supports this record,
  even if the record was given its digest.

One report may carry the lines of several results. This is the only definition of "the report is intact": readiness,
freshness, prerequisites, reconciliation and authorization all use :func:`support_problems`.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from ..storage.ids import content_digest

_LINE = re.compile(r"selfcorr-evidence: ([a-z0-9_]+)/([a-z0-9_]+) ([0-9a-f]{64})")
NOT_CHECKED = "its supporting report was not checked (no artifact location was supplied); structural evaluation only"


def _plain(v: Any) -> dict:
    v = v.model_dump(mode="json") if hasattr(v, "model_dump") else v
    return {k: x for k, x in dict(v or {}).items() if x is not None}


def subject_line(*, operation: str, requirement_id: str, infrastructure_track: str, status: str,
                 implementation_version: Optional[str], bound: Any, dependencies: Optional[Mapping] = None,
                 thresholds_applied: Optional[Mapping] = None, measurements: Optional[Mapping] = None) -> str:
    """The line a report contains to state which result it documents (anywhere in a text, Markdown or JSON file)."""
    numbers = {k: {a: float(b) for a, b in _plain(v).items()} for k, v in (("thresholds", thresholds_applied),
                                                                           ("measurements", measurements))}
    digest = content_digest({"track": infrastructure_track, "status": status,
                             "implementation": implementation_version, "bound": _plain(bound),
                             "dependencies": _plain(dependencies), **numbers})
    return f"selfcorr-evidence: {operation}/{requirement_id} {digest}"


def stated_dependencies(ev) -> dict:
    d = ev.details.get("dependencies")
    return d if isinstance(d, dict) else {}


def subject_line_of(ev) -> str:
    return subject_line(operation=ev.operation, requirement_id=ev.requirement_id, status=ev.status,
                        infrastructure_track=ev.infrastructure_track, bound=ev.bound,
                        implementation_version=ev.implementation_version, dependencies=stated_dependencies(ev),
                        thresholds_applied=ev.thresholds_applied, measurements=ev.measurements)


def support_problems(ev, artifact_root: Optional[Path]) -> list[str]:
    """Why the report behind ``ev`` cannot support it now (empty: intact and about exactly this result)."""
    if artifact_root is None:
        return [NOT_CHECKED]
    root = Path(artifact_root).resolve()
    name = str(ev.report_ref)
    p = (root / name).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        return [f"its supporting report {name} is missing; restore it or repeat the check"]
    want = ev.details.get("report_sha256")
    if want is None:
        return [f"it does not state the digest of its supporting report {name}: integrity is not established"]
    data = p.read_bytes()
    if hashlib.sha256(data).hexdigest() != want:
        return [f"its supporting report {name} was modified after the evidence was recorded; restore the original "
                "or repeat the check"]
    lines = _LINE.findall(data.decode("utf-8", errors="replace"))
    op, req, digest = _LINE.match(subject_line_of(ev)).groups()
    mine = [d for o, r, d in lines if (o, r) == (op, req)]
    if not mine:
        other = ", ".join(sorted({f"{o}/{r}" for o, r, _ in lines})) or "nothing"
        return [f"its supporting report {name} documents {other}, not {op}/{req}"]
    if digest not in mine:
        return [f"its supporting report {name} documents {op}/{req} for another context or outcome"]
    return []
