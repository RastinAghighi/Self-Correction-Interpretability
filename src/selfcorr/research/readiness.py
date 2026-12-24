"""M6 operation readiness (M6-D12; D-257, D-263).

Engineering operations that M6 implements may run ONLY offline (synthetic/test namespace, scripted or random-weight
tiny models, scripted judges). Every scientific operation M6 touches is evaluated through the existing gate table
(:data:`~selfcorr.contracts.operation_readiness.OPERATION_GATES`) and is additionally REFUSED in M6 whatever
evidence or authorization is supplied. Release execution (deletion of original activations) is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

from ..contracts.operation_readiness import (OPERATION_GATES, ExecutionAuthorization, GateEvidence,
                                             OperationContext, evaluate_operation)
from ..errors import SafetyGateError

M6_ENGINEERING = ("offline_annotation_integration", "offline_eligibility_and_populations",
                  "offline_collection_rounds", "offline_retention_planning", "offline_streaming_verification")
# Scientific operations M6 never executes (mapped to the existing gates where one exists).
M6_REFUSED_SCIENTIFIC = {"production_annotation": "independent_judge_acceptance",
                         "human_annotation_campaign": "human_annotation_calibration",
                         "supervised_corpus_release": "supervised_corpus_release",
                         "sae_training": "sae_training",
                         "classifier_training": "classifier_training",
                         "production_collection_rounds": "bulk_natural_generation",
                         "activation_release_execution": None}


def require_m6_operation(operation: str, *, namespace: str, synthetic: bool, pretrained: bool = False,
                         paid_service: bool = False) -> None:
    """Raise unless ``operation`` is an offline M6 engineering operation on synthetic test data."""
    if operation in M6_REFUSED_SCIENTIFIC:
        raise SafetyGateError(f"{operation}: scientific operation refused in M6 (production is NO-GO; no evidence or "
                              "authorization changes this checkpoint)")
    if operation not in M6_ENGINEERING:
        raise SafetyGateError(f"{operation}: unknown M6 operation")
    problems = []
    if namespace != "test" or not synthetic:
        problems.append("M6 engineering operations write only synthetic records in the test namespace")
    if pretrained:
        problems.append("M6 uses scripted fixtures or random-weight tiny models only")
    if paid_service:
        problems.append("M6 calls no paid service or external annotation API")
    if problems:
        raise SafetyGateError(f"{operation} refused:\n  - " + "\n  - ".join(problems))


LEVELS = ("implemented", "offline_validated", "scientifically_specified", "empirically_validated", "human_validated",
          "owner_authorized")


def _levels(operation: str) -> dict:
    """Six distinct readiness levels (M6-D12). Synthetic evidence never establishes a real-model empirical gate."""
    eng = operation in M6_ENGINEERING
    return {"implemented": operation != "activation_release_execution", "offline_validated": eng or operation in (
        "production_annotation", "supervised_corpus_release", "production_collection_rounds",
        "human_annotation_campaign"), "scientifically_specified": False, "empirically_validated": False,
        "human_validated": False, "owner_authorized": False}


def m6_readiness(operation: str, *, evidence: Sequence[GateEvidence] = (),
                 authorizations: Sequence[ExecutionAuthorization] = (),
                 context: Optional[OperationContext] = None,
                 prerequisite_contexts: Optional[Mapping[str, OperationContext]] = None,
                 artifact_root: Optional[Path] = None) -> dict:
    """Readiness view: always ``ready: False`` for scientific operations in M6 (with the existing gate's blockers)."""
    if operation in M6_ENGINEERING:
        return {"operation": operation, "scientific": False, "ready": True, "scope": "offline engineering only",
                "levels": _levels(operation), "blockers": []}
    if operation not in M6_REFUSED_SCIENTIFIC:
        raise SafetyGateError(f"{operation}: unknown M6 operation")
    gate = M6_REFUSED_SCIENTIFIC[operation]
    blockers = ["M6 checkpoint: scientific production is NO-GO"]
    if gate is None:
        blockers.append("deletion of original activation data is unavailable in M6")
    elif context is not None:
        report = evaluate_operation(context, evidence, authorizations, prerequisite_contexts,
                                    artifact_root=artifact_root)
        blockers += list(report.blockers)
    else:
        spec = OPERATION_GATES[gate]
        blockers += [f"{gate}: requires {r.requirement_id} ({r.kind})" for r in spec.requirements]
    return {"operation": operation, "scientific": True, "gate": gate, "ready": False, "levels": _levels(operation),
            "blockers": blockers}
