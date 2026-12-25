"""Verification of owner-signed plans and evidence decisions (M8; D-338).

Signatures are checked by the system OpenSSH (``ssh-keygen -Y verify``); there is no cryptography here. The text that
is verified is re-rendered from the record (:func:`~selfcorr.contracts.execution_plan.signing_text`), so a signature
covers every field. Every other check compares the verified plan with what is actually about to run; anything that
differs, is missing or cannot be checked refuses.

TV-1-P3: the same functions verify researcher-controlled execution against a
:class:`~.researcher.ResearcherWorkspace`. Which rules apply follows from the kind of trust AND the kind of record; a pair
of different kinds is refused, so neither mode ever stands in for the other. In place of a signature a launch or decision
has to be the durable record of that workspace. Validity, withdrawal and every comparison with what runs are the same.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from ..contracts.execution_plan import (DECISION_NAMESPACE, PLAN_NAMESPACE, EvidenceDecision, ExecutionPlan,
                                        TECHNICAL_DECISIONS, ResearcherDecision, ResearcherLaunch, SignedApproval,
                                        SignedReconciliation, signing_text)
from ..contracts.operation_readiness import BINDING_FIELDS, OperationContext
from ..errors import SafetyGateError
from .researcher import ResearcherWorkspace
from .trust import TrustConfiguration

# Fixed system locations first: a program found through the caller's PATH is not used to establish trust.
_SSH_KEYGEN = ("C:/Windows/System32/OpenSSH/ssh-keygen.exe", "C:/Program Files/Git/usr/bin/ssh-keygen.exe") \
    if os.name == "nt" else ("/usr/bin/ssh-keygen", "/usr/local/bin/ssh-keygen", "/opt/homebrew/bin/ssh-keygen")


class AuthorizationRefused(SafetyGateError):
    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("owner authorization refused:\n  - " + "\n  - ".join(self.problems))


def ssh_keygen() -> Path:
    for p in _SSH_KEYGEN:
        if Path(p).is_file():
            return Path(p)
    raise AuthorizationRefused(["no system OpenSSH ssh-keygen found: signatures cannot be verified"])


def signature_valid(text: str, signature: str, *, namespace: str, trust: TrustConfiguration) -> bool:
    """Whether ``signature`` is the trusted identity's signature of exactly ``text`` in ``namespace``."""
    with tempfile.TemporaryDirectory(prefix="selfcorr-verify-") as d:
        allowed, sig = Path(d) / "allowed_signers", Path(d) / "signature"
        # the line validated when the trust configuration was loaded, not the file re-read
        allowed.write_bytes((trust.allowed_signers + "\n").encode("utf-8"))
        sig.write_bytes(signature.encode("utf-8"))
        try:
            r = subprocess.run([str(ssh_keygen()), "-Y", "verify", "-f", str(allowed), "-I", trust.identity,
                                "-n", namespace, "-s", str(sig)], input=text.encode("utf-8"), capture_output=True,
                               timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            raise AuthorizationRefused([f"signature verification could not run ({type(exc).__name__})"]) from None
    return r.returncode == 0


Governance = Union[TrustConfiguration, ResearcherWorkspace]


def _purpose_problem(document: str, purpose: str, trust: Governance, production: str = "scientific"
                     ) -> Optional[str]:
    want = "synthetic_test" if trust.purpose == "synthetic_test" else production
    if purpose != want:
        return f"a {purpose} {document} cannot be verified with a {trust.purpose} " + (
            "trust configuration" if isinstance(trust, TrustConfiguration) else "workspace")
    return None


def _clock(trust: Governance, now: Optional[datetime]) -> datetime:
    """A caller-supplied time is a test seam; every real execution uses the current time."""
    return datetime.now(timezone.utc) if now is None or trust.purpose != "synthetic_test" else now


def validity_problems(plan: ExecutionPlan, trust: Governance, *, now: Optional[datetime] = None,
                      completed_work_only: bool = False) -> list[str]:
    """Why an authentic approval is not in force at this moment: too early, expired or revoked."""
    problems, at = [], _clock(trust, now)
    if at < plan.valid_from:
        problems.append(f"the approval is not valid before {plan.valid_from.isoformat()}")
    if at >= plan.expires_at and not completed_work_only:
        problems.append(f"the approval expired at {plan.expires_at.isoformat()}")
    rev = trust.revocations()
    if (plan.plan_id in rev["plans"] or plan.execution_id in rev["executions"]) and not completed_work_only:
        problems.append("the approval was revoked")
    return problems


def _verify_launch(launch: Any, workspace: ResearcherWorkspace, now: Optional[datetime], completed_work_only: bool,
                   production_purpose: str) -> ExecutionPlan:
    """The plan of a recorded launch (TV-1-P3). It is never evidence of an owner's consent and says so nowhere."""
    if not isinstance(launch, ResearcherLaunch):
        raise AuthorizationRefused([f"{type(launch).__name__} is no recorded launch of a researcher; a managed approval is "
                                    "executed under the managed identity only"])
    try:
        launch = ResearcherLaunch.model_validate(launch.model_dump(mode="json"))
    except ValueError as exc:
        raise AuthorizationRefused([f"the launch is not valid: {exc}"]) from None
    plan, problems = launch.plan, []
    if production_purpose != "technical_validation":
        problems.append("researcher-controlled execution covers technical validation; nothing scientific accepts it")
    p = _purpose_problem("plan", plan.purpose, workspace, "technical_validation")
    if p:
        problems.append(p)
    why = workspace.record_problem(launch)
    if why:
        problems.append(f"no launch of this researcher workspace: {why}")
    problems += validity_problems(plan, workspace, now=now, completed_work_only=completed_work_only)
    if problems:
        raise AuthorizationRefused(problems)
    return plan


def verify_approval(approval: Union[SignedApproval, ResearcherLaunch], trust: Optional[Governance], *,
                    now: Optional[datetime] = None, completed_work_only: bool = False,
                    production_purpose: str = "scientific") -> ExecutionPlan:
    """The approved plan, if the approval itself is authentic and currently valid. Raises otherwise.

    ``completed_work_only`` (M8.1, D-347) ignores expiry and revocation: the result identifies the execution whose
    finished work is still to be accounted for and permits nothing else.

    ``production_purpose`` (TV-I2.2) is the one purpose a caller executes under the production identity. Every
    scientific consumer keeps the default; only the technical campaign asks for ``technical_validation``. Neither
    accepts the other's plan, and synthetic trust verifies ``synthetic_test`` plans in both cases."""
    if isinstance(trust, ResearcherWorkspace):
        return _verify_launch(approval, trust, now, completed_work_only, production_purpose)
    if not isinstance(approval, SignedApproval):
        raise AuthorizationRefused([f"{type(approval).__name__} is not a signed owner approval (structural records "
                                    "and dictionaries are not consent)"])
    if not isinstance(trust, TrustConfiguration):
        raise AuthorizationRefused(["missing trust configuration: no trusted owner identity to verify against"])
    # re-validated from its content, so a plan altered through a non-validating copy is refused here
    try:
        plan = ExecutionPlan.model_validate(approval.plan.model_dump(mode="json"))
    except ValueError as exc:
        raise AuthorizationRefused([f"the plan is not valid: {exc}"]) from None
    problems = []
    if plan.execution_mode is not None:
        problems.append(f"a {plan.execution_mode} plan is no managed plan, signed or not")
    p = _purpose_problem("plan", plan.purpose, trust, production_purpose)
    if p:
        problems.append(p)
    if not signature_valid(signing_text(plan), approval.signature, namespace=PLAN_NAMESPACE, trust=trust):
        problems.append("the signature is not the trusted owner's signature of this exact plan")
    problems += validity_problems(plan, trust, now=now, completed_work_only=completed_work_only)
    if problems:
        raise AuthorizationRefused(problems)
    return plan


def context_problems(plan: ExecutionPlan, context: OperationContext) -> list[str]:
    """Every way the approved plan differs from what is about to run."""
    out = []
    for name, want, got in (("operation", plan.operation, context.operation),
                            ("infrastructure track", plan.infrastructure_track, context.infrastructure_track),
                            ("scope", plan.scope, context.execution_scope),
                            ("implementation", plan.implementation_version, context.implementation_version)):
        if want != got:
            out.append(f"{name}: approved {want!r}, about to run {got!r}")
    for f in BINDING_FIELDS:
        a, b = getattr(plan.bound, f), getattr(context.bound, f)
        if a != b:
            out.append(f"{f}: approved {a!r}, about to run {b!r}")
    current = {k: v for k, v in context.thresholds.items() if v is not None}
    if plan.thresholds != current:
        out.append(f"thresholds: approved {plan.thresholds}, about to run {current}")
    if plan.dependencies != context.dependencies:
        out.append(f"component identities: approved {plan.dependencies}, about to run {context.dependencies}")
    return out


def verify_for_context(approvals: Sequence[Any], trust: Optional[Governance], context: OperationContext, *,
                       now: Optional[datetime] = None) -> tuple[bool, bool, list[str]]:
    """``(verified, authorized, problems)`` for the readiness evaluation. ``authorized`` additionally needs the
    production trust configuration; an approval verified with synthetic test trust never authorizes execution."""
    problems: list[str] = []
    for a in approvals:
        try:
            plan = verify_approval(a, trust, now=now)
        except AuthorizationRefused as exc:
            problems += exc.problems
            continue
        diff = context_problems(plan, context)
        if diff:
            problems += [f"approval {plan.plan_id} does not cover this execution: {x}" for x in diff]
            continue
        if trust.purpose == "production":
            return True, True, []
        return True, False, ["the approval was verified with synthetic test trust: it never authorizes a scientific "
                             "execution"]
    return False, False, problems


def _authentic(item: Union[SignedReconciliation, ResearcherDecision], trust: Optional[Governance], now: Optional[datetime],
               production: str = "scientific") -> tuple[Optional[EvidenceDecision], Optional[str]]:
    """``(decision, why it has no effect)`` from the signature or the durable record, the identity, revocation and time alone."""
    mine = isinstance(trust, ResearcherWorkspace)
    if not isinstance(trust, (TrustConfiguration, ResearcherWorkspace)):
        return None, "missing trust configuration (an unverified supersession has no effect)"
    try:
        d = EvidenceDecision.model_validate(item.decision.model_dump(mode="json"))
    except ValueError:
        return None, "the decision was modified after it was created"
    if isinstance(item, ResearcherDecision) != mine or (d.execution_mode is not None) != mine:
        return d, "it was made under the other governance: a researcher's record is no owner decision, and the reverse"
    why = _purpose_problem("decision", d.purpose, trust, "technical_validation" if mine else production)
    if why is None and isinstance(item, ResearcherDecision):
        why = trust.record_problem(item)                                                              # type: ignore[union-attr]
    elif why is None and not signature_valid(signing_text(d), item.signature, namespace=DECISION_NAMESPACE, trust=trust):
        why = "not signed by the trusted owner (unauthorized supersession)"
    if why is None and d.reconciliation_id in trust.revocations()["decisions"]:
        why = "the decision was revoked"
    if why is None and d.decided_at > _clock(trust, now):
        why = "the decision is dated in the future"
    return d, why


def verified_decisions(items: Sequence[Any], trust: Optional[Governance], *, now: Optional[datetime] = None
                       ) -> tuple[dict[str, EvidenceDecision], list[str]]:
    """``(id -> technical decision, refusals)`` (TV-I2.3). Authentic is all they are: whether a decision fits the
    evidence it names is derived where that evidence is read. The same decision supplied twice is one decision."""
    found: dict[str, EvidenceDecision] = {}
    refused: list[str] = []
    for item in items:
        if not isinstance(item, (SignedReconciliation, ResearcherDecision)):
            raise TypeError("decisions must be SignedReconciliation or ResearcherDecision records")
        if item.decision.kind not in TECHNICAL_DECISIONS:
            continue
        d, why = _authentic(item, trust, now, "technical_validation")
        if why is not None or d is None:
            refused.append(f"{item.decision.reconciliation_id}: {why}")
        else:
            found[d.reconciliation_id] = d
    return found, refused


def verified_reconciliations(items: Sequence[Any], trust: Optional[Governance], evidence: Sequence[Any], *,
                             now: Optional[datetime] = None) -> tuple[dict[str, EvidenceDecision],
                                                                     list[EvidenceDecision], list[str]]:
    """``(failure id -> decision, implementation equivalences, refusals)``. A decision that is unsigned, signed by
    someone else, revoked, or about evidence that is absent or of another requirement has no effect."""
    by_id = {e.evidence_id: e for e in evidence}
    settled: dict[str, EvidenceDecision] = {}
    equivalences: list[EvidenceDecision] = []
    refused: list[str] = []
    for item in items:
        if not isinstance(item, (SignedReconciliation, ResearcherDecision)):
            raise TypeError("reconciliations must be SignedReconciliation or ResearcherDecision records")
        if item.decision.kind in TECHNICAL_DECISIONS:  # settles no gate evidence (:func:`verified_decisions`)
            continue
        rid = item.decision.reconciliation_id
        d, why = _authentic(item, trust, now)
        if d is None:
            refused.append(f"{rid}: {why}")
            continue
        if why is None and d.kind == "resolve_failure":
            failed, relied = by_id.get(d.failed_evidence_id), by_id.get(d.relied_on_evidence_id)
            if failed is None or relied is None:
                why = "it names evidence that was not supplied"
            elif (failed.status, relied.status) != ("failed", "passed"):
                why = "it must name one failed and one passing record"
            elif len({(e.operation, e.requirement_id) for e in (failed, relied)} | {
                    (d.operation, failed.requirement_id)}) != 1:
                why = "the failed and the relied-on evidence are not about the same operation and requirement"
            elif trust.purpose == "synthetic_test" and any(e.provenance.namespace != "test"
                                                           for e in (failed, relied)):
                why = "synthetic test trust cannot settle scientific evidence"
            elif isinstance(trust, ResearcherWorkspace) and trust.purpose != "synthetic_test" and any(
                    (e.provenance.namespace, e.provenance.synthetic) != ("technical", False) for e in (failed, relied)):
                why = "a researcher-controlled decision settles real technical evidence only"
        if why is not None:
            refused.append(f"{rid}: {why}")
        elif d.kind == "resolve_failure":
            settled[d.failed_evidence_id] = d
        else:
            equivalences.append(d)
    return settled, equivalences, refused
