"""Operation-specific readiness at the M3 generation entry points (M3.8; D-153, D-158, D-192).

* ``offline_scripted_generation`` / ``offline_tiny_model_generation`` - engineering operations: synthetic or
  infrastructure-test inputs only, test namespace only, scripted fixtures or random-weight tiny models. They need no
  scientific evidence and never authorize anything scientific.
* ``bounded_pretrained_generation_validation`` - a bounded run of the pinned subject model. Permission to run it
  (implementation evidence, verified pinned model files, the offline-suite prerequisite, explicit authorization) is
  separate from the results it produces; it never requires its own success (the M3 correction of the circular M1
  gate, which now also applies to ``bounded_pretrained_validation``). **Refused in M3**: no pinned model is loaded or
  downloaded, and a locally created authorization record is not trusted owner consent (M8: only a signed approval
  verified against an enrolled production owner identity is, and none is enrolled).
* ``target_storage_validation`` (M8, D-334) - the bounded run that produces the target-storage round-trip evidence;
  refused like every scientific operation.
* ``bounded_pretrained_validation``, ``original_activation_capture``, ``execution_configuration_validation``,
  ``pilot_2k``, ``bulk_natural_generation`` - **refused in M3** whatever records are supplied.

Subject-model identities are mandatory bindings for the pinned-model operations; an omitted binding is never a
wildcard. Offline test success never implies scientific readiness.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

from ..contracts.operation_readiness import (OPERATION_GATES, EvidenceBinding, ExecutionAuthorization, GateEvidence,
                                             OperationContext, OperationReadinessReport, evaluate_operation,
                                             prerequisite_closure)
from ..dedup.release import TRUSTED_AUTHORIZATION_AVAILABLE
from ..errors import SafetyGateError

TRACK = "target_shared_pool"
ENGINEERING_GENERATION = frozenset({"offline_scripted_generation", "offline_tiny_model_generation"})
# Scientific operations that M3 never executes, whatever records are supplied.
M3_REFUSED_SCIENTIFIC = frozenset({"bounded_pretrained_generation_validation", "bounded_pretrained_validation",
                                   "original_activation_capture", "execution_configuration_validation", "pilot_2k",
                                   "bulk_natural_generation", "target_storage_validation"})
GENERATION_OPERATIONS = ("offline_scripted_generation", "offline_tiny_model_generation",
                         "bounded_pretrained_generation_validation", "bounded_pretrained_validation",
                         "target_storage_validation", "original_activation_capture",
                         "execution_configuration_validation", "pilot_2k", "bulk_natural_generation")


def generation_context(operation: str, *, implementation_version: Optional[str], config_sha256: Optional[str] = None,
                       model_id: Optional[str] = None, model_revision: Optional[str] = None,
                       tokenizer_revision: Optional[str] = None, release_id: Optional[str] = None,
                       scope: Optional[str] = None,
                       thresholds: Optional[Mapping[str, Optional[float]]] = None) -> OperationContext:
    return OperationContext(operation=operation, infrastructure_track=TRACK,
                            implementation_version=implementation_version, execution_scope=scope,
                            bound=EvidenceBinding(config_sha256=config_sha256, model_id=model_id,
                                                  model_revision=model_revision, tokenizer_revision=tokenizer_revision,
                                                  release_id=release_id),
                            thresholds=dict(thresholds or {}))


def evaluate_generation_operation(operation: str, *, implementation_version: Optional[str],
                                  evidence: Sequence[GateEvidence] = (),
                                  authorizations: Sequence[ExecutionAuthorization] = (),
                                  prerequisite_contexts: Optional[Mapping[str, OperationContext]] = None,
                                  artifact_root: Optional[Path] = None, **bindings) -> OperationReadinessReport:
    ctx = generation_context(operation, implementation_version=implementation_version, **bindings)
    if prerequisite_contexts is None:
        prerequisite_contexts = {"offline_infrastructure_tests": generation_context(
            "offline_infrastructure_tests", implementation_version=implementation_version)}
    return evaluate_operation(ctx, evidence, authorizations, prerequisite_contexts, artifact_root=artifact_root)


def require_generation_operation(operation: str, *, namespace: str, synthetic: bool, release_kind: str,
                                 backend: str, pretrained: bool = False, implementation_version: Optional[str] = None,
                                 evidence: Sequence[GateEvidence] = (),
                                 authorizations: Sequence[ExecutionAuthorization] = (),
                                 **bindings) -> Optional[OperationReadinessReport]:
    """Fail closed before any assignment is executed.

    Engineering operations are checked structurally (they are permitted offline without evidence): test namespace,
    synthetic marking, an infrastructure-test release, the matching backend and no pretrained weights. Scientific
    operations are always refused in M3; their gate is still evaluated so the report lists every blocker."""
    if operation not in GENERATION_OPERATIONS:
        raise SafetyGateError(f"{operation!r} is not a generation operation")
    spec = OPERATION_GATES[operation]
    if not spec.scientific:
        problems = []
        if namespace != "test" or not synthetic:
            problems.append("offline generation writes only synthetic records in the test namespace")
        if release_kind != "infrastructure_test":
            problems.append("offline generation reads only an infrastructure-test master-pool release")
        if pretrained:
            problems.append("offline generation uses scripted fixtures or random-weight tiny models only")
        want = "scripted_fixture" if operation == "offline_scripted_generation" else "hf_transformers"
        if backend != want:
            problems.append(f"{operation} runs the {want} backend, not {backend!r}")
        if problems:
            raise SafetyGateError(f"{operation} refused:\n  - " + "\n  - ".join(problems))
        return None
    report = evaluate_generation_operation(operation, implementation_version=implementation_version,
                                           evidence=evidence, authorizations=authorizations, **bindings)
    blockers = list(report.blockers)
    if operation in M3_REFUSED_SCIENTIFIC:
        blockers.append(f"{operation} is not executed in M3: pinned-model, pilot and production generation need "
                        "separate explicit authorization, approved production parameters and trusted owner "
                        "authorization (M8); a locally created authorization record is not permission")
    if not TRUSTED_AUTHORIZATION_AVAILABLE:
        blockers.append("no production owner identity is enrolled: a signed owner approval cannot be trusted yet (M8)")
    raise SafetyGateError(f"{operation} refused:\n  - " + "\n  - ".join(dict.fromkeys(blockers)))


def readiness_overview(*, implementation_version: Optional[str], config_sha256: Optional[str] = None,
                       model_id: Optional[str] = None, model_revision: Optional[str] = None,
                       tokenizer_revision: Optional[str] = None, release_id: Optional[str] = None,
                       evidence: Sequence[GateEvidence] = (),
                       authorizations: Sequence[ExecutionAuthorization] = (),
                       artifact_root: Optional[Path] = None) -> dict:
    """Readiness of every generation operation from the supplied evidence (CLI ``selfcorr generate readiness``)."""
    binds = {"config_sha256": config_sha256, "model_id": model_id, "model_revision": model_revision,
             "tokenizer_revision": tokenizer_revision}
    prereqs = {"offline_infrastructure_tests": generation_context("offline_infrastructure_tests",
                                                                  implementation_version=implementation_version)}
    # M8 (D-337): a context for EVERY prerequisite in the closure, so the overview reports what is really missing (as
    # enforcement would) instead of "no context supplied". Unknown bindings stay unset and block.
    for op in sorted(set().union(*(prerequisite_closure(o) for o in GENERATION_OPERATIONS))
                     - {"offline_infrastructure_tests"}):
        need = OPERATION_GATES[op].required_bindings
        known = {**binds, "release_id": release_id}
        prereqs[op] = generation_context(op, implementation_version=implementation_version,
                                         **{k: v for k, v in known.items() if k in need})
    out = {}
    for op in GENERATION_OPERATIONS:
        b = {} if not OPERATION_GATES[op].scientific else dict(binds)
        if "release_id" in OPERATION_GATES[op].required_bindings:
            b["release_id"] = release_id
        rep = evaluate_generation_operation(op, implementation_version=implementation_version, evidence=evidence,
                                            authorizations=authorizations, prerequisite_contexts=prereqs,
                                            artifact_root=artifact_root, **b)
        blockers = list(rep.blockers)
        if op in M3_REFUSED_SCIENTIFIC:
            blockers.append("not executed in M3 (pinned-model and production generation are not authorized; "
                            "no production owner identity is enrolled)")
        out[op] = {"scientific": OPERATION_GATES[op].scientific, "ready": rep.ready,
                   "structurally_ready": rep.structurally_ready,
                   "authorized_for_execution": rep.authorized_for_execution and op not in M3_REFUSED_SCIENTIFIC,
                   "missing_prerequisites": rep.missing_prerequisites, "blockers": blockers,
                   "prerequisites": list(OPERATION_GATES[op].prerequisites),
                   "requirements": [r.requirement_id for r in OPERATION_GATES[op].requirements]}
    return {"track": TRACK, "operations": out,
            "note": "offline scripted and tiny-model generation never imply pinned-model or scientific readiness"}
