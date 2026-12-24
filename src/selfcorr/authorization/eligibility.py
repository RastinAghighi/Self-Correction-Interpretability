"""Derived scientific eligibility of one collected trace (TV-I2.1; P3-P5).

Nobody states eligibility: there is no field, flag or argument for it. :func:`scientific_blockers` derives it from the
records themselves - the lineage from the assignment to the stored activations, the purpose and input origin fixed
before execution, the trace-level requirements that existed before, complete capture and storage, acceptance - and
from an owner-signed SCIENTIFIC plan whose approved candidate frame contains the assignment. The signature is what a
fabricated but self-consistent chain cannot provide.

That signature verifies authorized INPUTS only. It covers the candidates, not what a run produced from them: nothing
here proves that the attempt, trace and activations are the output of the authorized execution. Before any scientific
consumer opens, that link from execution to output has to be verified as well (E17, RCX22); until then they stay closed.

An empty list means that nothing here speaks against the trace. Annotation, alignment, current verification, role and
lifecycle rules are judged by their own consumers as before. Qualification of a configuration, reconciliation of an
incident, relocation or republication is no input and changes nothing.

No production identity is enrolled and no scientific consumer is open, so every real answer is a refusal today."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ..contracts.purpose import lineage_problems
from ..contracts.reasoning_trace import primary_corpus_blockers
from ..errors import SafetyGateError
from .trust import TrustConfiguration
from .verify import AuthorizationRefused, verify_approval

SCIENTIFIC_COLLECTIONS = ("pilot_2k", "bulk_natural_generation")


def _authorization_blockers(assignment, candidates: Sequence[Any], approval, trust: Optional[TrustConfiguration]
                            ) -> list[str]:
    from ..research.rounds import admission_frame

    if approval is None:
        return ["authorization: no owner-signed scientific plan"]
    try:                                               # finished work outlives the expiry of its plan, not a revocation
        plan = verify_approval(approval, trust, completed_work_only=True)
    except AuthorizationRefused as exc:
        return [f"authorization: {p}" for p in exc.problems]
    out = []
    revoked = trust.revocations()                                                             # type: ignore[union-attr]
    if plan.plan_id in revoked["plans"] or plan.execution_id in revoked["executions"]:
        out.append("the approval was revoked")
    if trust.purpose != "production" or plan.purpose != "scientific":                          # type: ignore[union-attr]
        out.append(f"a {plan.purpose} plan under {trust.purpose} trust authorizes no scientific collection")  # type: ignore[union-attr]
    if plan.operation not in SCIENTIFIC_COLLECTIONS:
        out.append(f"{plan.operation} is no scientific collection")
    policy = assignment.generation_policy
    for name, want, got in (("release", plan.bound.release_id, assignment.dedup_release_id),
                            ("model", plan.bound.model_id, policy.model_id),
                            ("model revision", plan.bound.model_revision, policy.model_revision),
                            ("tokenizer revision", plan.bound.tokenizer_revision, policy.tokenizer_revision)):
        if want != got:
            out.append(f"{name}: approved {want!r}, collected with {got!r}")
    if assignment.assignment_id not in {a.assignment_id for a in candidates}:
        out.append("the assignment is not in the supplied candidate frame")
    else:
        frame = admission_frame(candidates)[1]
        if not plan.policies.get("collection.candidates", "").endswith(f"sha256 {frame}"):
            out.append("the candidate frame is not the approved one")
    return [f"authorization: {x}" for x in out]


def scientific_blockers(assignment, attempt, trace, manifest, storage, *, candidates: Sequence[Any] = (),
                        approval=None, trust: Optional[TrustConfiguration] = None) -> list[str]:
    """Every reason against scientific use. Missing records, a missing purpose and a missing authorization are
    reasons like any other; nothing is assumed."""
    names = ("assignment", "attempt", "trace", "capture manifest", "storage record")
    records = (assignment, attempt, trace, manifest, storage)
    out = [f"lineage: no {n}" for n, r in zip(names, records) if r is None]
    out += [f"lineage: {p}" for p in lineage_problems(*records)]
    execution = getattr(assignment, "execution", None)
    if execution is not None and execution.purpose != "scientific_collection":
        out.append(f"purpose: {execution.purpose} is permanently excluded from scientific use")
    if trace is not None:
        out += [f"trace: {p}" for p in primary_corpus_blockers(trace)]
    if attempt is not None and attempt.acceptance.status != "accepted":
        out.append(f"attempt: acceptance is {attempt.acceptance.status}")
    if manifest is not None and (manifest.activation_origin, manifest.capture_status) != (
            "original_generation", "complete"):
        out.append(f"capture: {manifest.activation_origin}, {manifest.capture_status}")
    if storage is not None and storage.storage_status != "complete":
        out.append(f"storage: {storage.storage_status}")
    if assignment is not None:
        out += _authorization_blockers(assignment, candidates, approval, trust)
    return out


def require_scientific(*records, **authorization) -> None:
    problems = scientific_blockers(*records, **authorization)
    if problems:
        raise SafetyGateError("not scientifically eligible: " + "; ".join(problems))
