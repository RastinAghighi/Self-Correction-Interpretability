"""Operation-specific readiness at the M2 runtime entry points (M2.8; D-153, D-158, D-165).

Each deduplication operation is evaluated with :func:`~selfcorr.contracts.operation_readiness.evaluate_operation`
under its own mandatory bindings (an omitted binding is never a wildcard):

* ``dataset_inventory_inspection`` / ``synthetic_fixture_dedup`` - engineering operations; permitted offline and in
  the test namespace without scientific evidence; they never authorize anything scientific;
* ``bounded_dedup_validation`` - bound to the dedup configuration, the inventory digest and the relationship-verifier
  fingerprint. *Permission* to run it (implementation evidence, offline-suite prerequisite, matching authorization)
  is separate from *evidence that it succeeded*, which it produces and never requires. **M2.1: execution is
  temporarily refused** (real-data profiling, real models and external judges are not authorized; a structurally valid
  authorization record is not trusted owner consent). Its gate is still evaluated and reported, so the noncircular
  prerequisite structure stays testable;
* ``global_dedup_execution`` - production execution; needs approved thresholds, source admission and relationship
  policy, an accepted verifier and reviewed bounded-validation results. **Refused in M2** in any case;
* ``global_dedup_release`` / ``research_role_assignment`` - publication and allocation, bound to the release.
  **Refused in M2** for science: thresholds and policies are unset and no production owner identity is enrolled (M8).

Subject-model identities (model, tokenizer) are never required for these operations, and future activation-capture
requirements never block them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

from ..contracts.operation_readiness import (OPERATION_GATES, EvidenceBinding, ExecutionAuthorization, GateEvidence,
                                             OperationContext, OperationReadinessReport, evaluate_operation)
from ..errors import SafetyGateError
from .release import TRUSTED_AUTHORIZATION_AVAILABLE

TRACK = "target_shared_pool"
# Scientific operations that M2/M2.1 never execute, whatever records are supplied: no production owner
# identity is enrolled (M8) and no real-data, real-model or external-judge execution is authorized. M2.1 adds bounded validation.
M2_REFUSED_SCIENTIFIC = frozenset({"bounded_dedup_validation", "global_dedup_execution", "global_dedup_release",
                                   "research_role_assignment"})


def dedup_context(operation: str, *, implementation_version: Optional[str], config_sha256: Optional[str] = None,
                  inventory_sha256: Optional[str] = None, verifier_config_sha256: Optional[str] = None,
                  release_id: Optional[str] = None, scope: Optional[str] = None,
                  thresholds: Optional[Mapping[str, Optional[float]]] = None) -> OperationContext:
    return OperationContext(operation=operation, infrastructure_track=TRACK,
                            implementation_version=implementation_version, execution_scope=scope,
                            bound=EvidenceBinding(config_sha256=config_sha256, inventory_sha256=inventory_sha256,
                                                  verifier_config_sha256=verifier_config_sha256,
                                                  release_id=release_id),
                            thresholds=dict(thresholds or {}))


def evaluate_dedup_operation(operation: str, *, implementation_version: Optional[str],
                             evidence: Sequence[GateEvidence] = (), authorizations: Sequence[ExecutionAuthorization] = (),
                             prerequisite_contexts: Optional[Mapping[str, OperationContext]] = None,
                             artifact_root: Optional[Path] = None, **bindings) -> OperationReadinessReport:
    ctx = dedup_context(operation, implementation_version=implementation_version, **bindings)
    if prerequisite_contexts is None:
        prerequisite_contexts = {"offline_infrastructure_tests": dedup_context(
            "offline_infrastructure_tests", implementation_version=implementation_version)}
    return evaluate_operation(ctx, evidence, authorizations, prerequisite_contexts, artifact_root=artifact_root)


def require_dedup_operation(operation: str, *, config_sha256: Optional[str], inventory_sha256: Optional[str] = None,
                            verifier_config_sha256: Optional[str] = None, release_id: Optional[str] = None,
                            implementation_version: Optional[str], scope: Optional[str],
                            evidence: Sequence[GateEvidence] = (), authorizations: Sequence[ExecutionAuthorization] = (),
                            thresholds: Optional[Mapping[str, Optional[float]]] = None,
                            prerequisite_contexts: Optional[Mapping[str, OperationContext]] = None,
                            artifact_root: Optional[Path] = None) -> OperationReadinessReport:
    """Fail closed unless the operation is ready *and* explicitly authorized; M2-refused operations always fail."""
    spec = OPERATION_GATES[operation]
    report = evaluate_dedup_operation(operation, implementation_version=implementation_version, evidence=evidence,
                                      authorizations=authorizations, prerequisite_contexts=prerequisite_contexts,
                                      config_sha256=config_sha256, inventory_sha256=inventory_sha256,
                                      verifier_config_sha256=verifier_config_sha256, release_id=release_id,
                                      scope=scope, thresholds=thresholds, artifact_root=artifact_root)
    blockers = list(report.blockers)
    if operation in M2_REFUSED_SCIENTIFIC:
        blockers.append(f"{operation} is not executed in M2: bounded real-data validation, production deduplication, "
                        "scientific publication and scientific role assignment need separate authorization, approved "
                        "parameters and trusted owner authorization (M8)")
        if not TRUSTED_AUTHORIZATION_AVAILABLE:
            blockers.append("no production owner identity is enrolled: a signed owner approval cannot be trusted yet (M8)")
    if spec.scientific and (operation in M2_REFUSED_SCIENTIFIC or not report.ready
                            or not report.authorized_for_execution):
        raise SafetyGateError(f"{operation} refused:\n  - " + "\n  - ".join(dict.fromkeys(blockers)))
    return report


def readiness_overview(*, implementation_version: Optional[str], config_sha256: Optional[str],
                       inventory_sha256: Optional[str], release_id: Optional[str] = None,
                       verifier_config_sha256: Optional[str] = None,
                       thresholds: Optional[Mapping[str, Optional[float]]] = None,
                       evidence: Sequence[GateEvidence] = (),
                       authorizations: Sequence[ExecutionAuthorization] = (),
                       artifact_root: Optional[Path] = None) -> dict:
    """Readiness of every M2 operation from the supplied evidence (CLI ``selfcorr dedup readiness``)."""
    out = {}
    common = {"implementation_version": implementation_version, "evidence": evidence,
              "authorizations": authorizations, "artifact_root": artifact_root}
    offline = dedup_context("offline_infrastructure_tests", implementation_version=implementation_version)
    execution = dedup_context("global_dedup_execution", implementation_version=implementation_version,
                              config_sha256=config_sha256, inventory_sha256=inventory_sha256,
                              verifier_config_sha256=verifier_config_sha256, thresholds=thresholds)
    release = dedup_context("global_dedup_release", implementation_version=implementation_version,
                            config_sha256=config_sha256, release_id=release_id, thresholds=thresholds)
    prereqs = {"offline_infrastructure_tests": offline, "global_dedup_execution": execution,
               "global_dedup_release": release}
    for op, binds in (("dataset_inventory_inspection", {}), ("synthetic_fixture_dedup", {}),
                      ("bounded_dedup_validation", {"config_sha256": config_sha256, "inventory_sha256": inventory_sha256,
                                                    "verifier_config_sha256": verifier_config_sha256}),
                      ("global_dedup_execution", {"config_sha256": config_sha256, "inventory_sha256": inventory_sha256,
                                                  "verifier_config_sha256": verifier_config_sha256,
                                                  "thresholds": thresholds}),
                      ("global_dedup_release", {"config_sha256": config_sha256, "release_id": release_id,
                                                "thresholds": thresholds}),
                      ("research_role_assignment", {"config_sha256": config_sha256, "release_id": release_id})):
        rep = evaluate_dedup_operation(op, prerequisite_contexts=prereqs, **common, **binds)
        blockers = list(rep.blockers)
        if op in M2_REFUSED_SCIENTIFIC:
            blockers.append("not executed in M2 (no approved parameters; no production owner identity is enrolled)")
        out[op] = {"scientific": OPERATION_GATES[op].scientific, "ready": rep.ready,
                   "structurally_ready": rep.structurally_ready,
                   "authorized_for_execution": rep.authorized_for_execution and op not in M2_REFUSED_SCIENTIFIC,
                   "missing_prerequisites": rep.missing_prerequisites, "blockers": blockers}
    return {"track": TRACK, "operations": out,
            "note": "offline test success never implies scientific readiness; structural release validation is "
                    "not scientific approval"}
