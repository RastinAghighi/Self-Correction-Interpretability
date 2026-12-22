"""M7 operation readiness (D-153, D-287..D-298).

M7 implements OFFLINE engineering only: synthetic records in the ``test`` namespace, random-weight tiny CPU models or
scripted fixtures. Every scientific operation it touches is refused here whatever evidence, record or configuration
is supplied - trusted operation-specific execution authorization is an M8 responsibility. The existing gate table
(:data:`~selfcorr.contracts.operation_readiness.OPERATION_GATES`) is reused to report what each refused operation
would require; nothing here evaluates or grants an authorization.

Entry points call :func:`require_m7_operation` themselves (callers are not trusted to remember), and every M7 record
carries ``authorization="offline_engineering_only"``; :func:`refuse_scientific_export` is the single exit through
which a fixture result could be presented as scientific, and it always refuses.
"""

from __future__ import annotations

from typing import Literal, Optional

from ..contracts.operation_readiness import OPERATION_GATES
from ..errors import SafetyGateError

M7_AUTHORIZATION = "offline_engineering_only"
Authorization = Literal["offline_engineering_only"]

M7_ENGINEERING = ("offline_downstream_consumption", "offline_downstream_statistics", "offline_coordinate_mathematics",
                  "offline_retention_coverage", "offline_sae_consumption", "offline_intervention_provenance",
                  "offline_compute_instrumentation")
# Scientific operations M7 never executes -> the existing gate that would govern them (None: unavailable by design).
M7_REFUSED_SCIENTIFIC = {"classifier_training": "classifier_training",
                         "sae_training": "sae_training",
                         "activation_steering": "steering_evaluation",
                         "final_scientific_evaluation": "final_scientific_evaluation",
                         "pretrained_execution": "bounded_pretrained_validation",
                         "scientific_dataset_export": "supervised_corpus_release",
                         "scientific_judge_acceptance": "independent_judge_acceptance",
                         "human_annotation_campaign": "human_annotation_calibration",
                         "activation_release_execution": None}


class M7Refused(SafetyGateError):
    """An M7 entry point refused an operation (scientific, non-synthetic, pretrained, GPU or paid)."""


def require_m7_operation(operation: str, *, provenance=None, namespace: Optional[str] = None,
                         synthetic: Optional[bool] = None, pretrained: bool = False, gpu: bool = False,
                         paid_service: bool = False) -> None:
    """Raise unless ``operation`` is an M7 offline engineering operation on synthetic test-namespace data."""
    if operation in M7_REFUSED_SCIENTIFIC:
        raise M7Refused(f"{operation}: scientific operation refused in M7 (production is NO-GO; no record, evidence "
                        "or configuration authorizes it; trusted authorization is M8)")
    if operation not in M7_ENGINEERING:
        raise M7Refused(f"{operation}: unknown M7 operation")
    if provenance is not None:
        namespace, synthetic = provenance.namespace, provenance.synthetic
    problems = []
    if namespace != "test" or synthetic is not True:
        problems.append("M7 engineering operations accept only synthetic records in the test namespace")
    if pretrained:
        problems.append("M7 uses scripted fixtures or random-weight tiny CPU models only")
    if gpu:
        problems.append("M7 uses no GPU")
    if paid_service:
        problems.append("M7 calls no paid service")
    if problems:
        raise M7Refused(f"{operation} refused:\n  - " + "\n  - ".join(problems))


def refuse_scientific_export(artifact=None, *, purpose: str = "scientific result") -> None:
    """Fixture-based M7 outputs can never be exported as scientifically authorized results."""
    what = type(artifact).__name__ if artifact is not None else "artifact"
    raise M7Refused(f"{what}: export as a {purpose} is refused (M7 artifacts are offline engineering evidence only; "
                    "scientific production is NO-GO)")


LEVELS = ("implemented", "offline_validated", "scientifically_specified", "empirically_validated", "human_validated",
          "owner_authorized")


def m7_readiness(operation: str) -> dict:
    """Readiness view in the six M6 levels. Engineering operations are implemented and offline validated only;
    scientific operations are never ready in M7 (with the existing gate's requirements as blockers)."""
    if operation in M7_ENGINEERING:
        return {"operation": operation, "scientific": False, "ready": True, "scope": "offline engineering only",
                "levels": {k: k in ("implemented", "offline_validated") for k in LEVELS}, "blockers": []}
    if operation not in M7_REFUSED_SCIENTIFIC:
        raise M7Refused(f"{operation}: unknown M7 operation")
    gate = M7_REFUSED_SCIENTIFIC[operation]
    blockers = ["M7 checkpoint: scientific production is NO-GO"]
    if gate is None:
        blockers.append("deletion of original activation data is unavailable")
    else:
        blockers += [f"{gate}: requires {r.requirement_id} ({r.kind})" for r in OPERATION_GATES[gate].requirements]
    return {"operation": operation, "scientific": True, "gate": gate, "ready": False,
            "levels": {k: False for k in LEVELS}, "blockers": blockers}
