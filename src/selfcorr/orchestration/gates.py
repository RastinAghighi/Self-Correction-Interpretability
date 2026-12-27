"""Safety gates for run requests.

Gates never silently downgrade a request: pilot and full runs cannot fall back to synthetic data or mock
backends, test runs cannot touch research weights, and anything expensive needs explicit authorization, persistent
storage and a resource budget.

M2 (D-133, D-137, D-158): the slot-era gates were retired. ``experiment_assignment`` (dataset ownership, D-001) is
replaced by ``shared_pool_prerequisites``, which refuses every pilot/full per-dataset collection: primary scientific
collection draws from a validated master-pool release and an outcome-blind research-role assignment through the
revised generation/capture pipeline (M3-M6), none of which this legacy per-dataset path provides. Full-run
authorization is no longer tied to an experiment slot (D-049), and the 50,000-question per-experiment candidate pool
(D-004) is no longer a gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional

from ..errors import SafetyGateError
from ..storage.paths import is_within

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry
    from ..config.schema import DatasetConfig, ModelConfig, ProfileConfig

GateStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class Gate:
    name: str
    status: GateStatus
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass(frozen=True)
class RunRequest:
    dataset: str
    mode: str
    resume: bool = False
    authorize_pilot: bool = False
    authorize_full: Optional[str] = None   # authorization scope label (no longer an experiment slot id)
    use_backup: bool = False
    artifact_root: Optional[str] = None


def guard_model_load(model: "ModelConfig", profile: "ProfileConfig") -> None:
    """Call before instantiating any model. Refuses research weights under a profile that forbids them."""
    if model.is_research_weights and not profile.allow_research_weights:
        raise SafetyGateError(
            f"profile {profile.id!r} forbids research model weights; refusing to load {model.id!r} ({model.hf_repo})"
        )
    if not model.is_research_weights and profile.mode != "test":
        raise SafetyGateError(
            f"profile {profile.id!r} requires real research models; refusing to substitute test model {model.id!r}"
        )


def evaluate_gates(
    registry: "Registry",
    request: RunRequest,
    *,
    dataset: "DatasetConfig",
    profile: "ProfileConfig",
    subject: "ModelConfig",
    annotator: Optional["ModelConfig"],
    artifact_root: Path,
    artifact_root_source: str,
    repo_root: Path,
) -> list[Gate]:
    gates: list[Gate] = []
    add = lambda name, status, detail: gates.append(Gate(name, status, detail))  # noqa: E731
    scientific = profile.mode in ("pilot", "full")

    # 1. Dataset role: protected evaluation data never enters discovery; backup only when deliberately activated.
    if dataset.protected:
        add("dataset_role", "fail", f"{dataset.id!r} is a protected {dataset.role} dataset; discovery runs never use it")
    elif dataset.role == "discovery_backup":
        if profile.mode == "test":
            add("dataset_role", "warn", f"{dataset.id!r} is the backup dataset (allowed in test mode)")
        elif request.use_backup:
            add("dataset_role", "warn", f"{dataset.id!r} is the backup dataset, activated with --use-backup")
        else:
            add("dataset_role", "fail", f"{dataset.id!r} is a backup dataset; activate it deliberately with --use-backup")
    else:
        add("dataset_role", "pass", f"{dataset.id!r} is an active discovery dataset")

    # 2. Shared-pool prerequisites (M2: replaces the retired experiment-assignment gate; D-133, D-137, D-158).
    if scientific:
        add("shared_pool_prerequisites", "fail",
            f"per-dataset {profile.mode} collection of {dataset.id!r} is not a revised scientific path: primary "
            "collection needs a validated scientific master-pool release (D-133), an outcome-blind research-role "
            "assignment (D-137/D-138) and the M3-M6 generation, capture, storage and annotation integration (D-158)")
    else:
        add("shared_pool_prerequisites", "warn",
            f"test run of {dataset.id!r} is not bound to a master-pool release or research-role assignment "
            "(legacy per-dataset development path)")

    # 3. Model weights and pins.
    problems = []
    for model in (subject, annotator):
        if model is None:
            continue
        try:
            guard_model_load(model, profile)
        except SafetyGateError as exc:
            problems.append(str(exc))
    if problems:
        add("model_weights", "fail", "; ".join(problems))
    elif scientific:
        add("model_weights", "pass", f"research models {subject.id} @ {subject.revision} and "
                                     f"{annotator.id if annotator else '-'} @ {annotator.revision if annotator else '-'}")
    else:
        add("model_weights", "pass", f"test model {subject.id} (random init, no download); annotation backend "
                                     f"{profile.annotation_backend}")

    # 4. Explicit authorization for expensive modes.
    if profile.mode == "pilot":
        if request.authorize_pilot:
            add("authorization", "pass", "--authorize-pilot given")
        else:
            add("authorization", "fail", "pilot runs require --authorize-pilot")
    elif profile.mode == "full":
        if request.authorize_full and request.authorize_full.strip():
            add("authorization", "pass", f"--authorize-full {request.authorize_full!r} given (scope label; not tied to "
                                         "an experiment slot, D-049/D-133)")
        else:
            add("authorization", "fail", "full runs require an explicit --authorize-full <scope> (D-049)")
    else:
        if request.authorize_pilot or request.authorize_full:
            add("authorization", "warn", "authorization flags are ignored in test mode")
        else:
            add("authorization", "pass", "test mode needs no authorization")

    # 5. Resume.
    if request.resume and not profile.resume_supported:
        add("resume", "fail", f"profile {profile.id!r} does not support --resume")
    elif request.resume:
        add("resume", "pass", "resume requested; checkpoint discovery happens at execution time")

    # 6. Persistent storage.
    if profile.require_persistent_storage:
        if artifact_root_source == "default":
            add("persistent_storage", "fail",
                "set SELFCORR_ARTIFACT_ROOT or --artifact-root to persistent storage (e.g. the RunPod network volume)")
        elif is_within(artifact_root, repo_root):
            add("persistent_storage", "fail", f"artifact root {artifact_root} is inside the source checkout")
        else:
            add("persistent_storage", "pass", f"artifact root from {artifact_root_source}")
    else:
        add("persistent_storage", "pass", f"test artifacts under {artifact_root} ({artifact_root_source})")

    # 7. Resource budget.
    if scientific:
        limits = profile.resource_limits
        unset = [n for n in ("max_wall_clock_hours", "max_gpu_hours", "max_storage_gb") if getattr(limits, n) is None]
        if unset:
            add("resource_budget", "fail", f"profile {profile.id!r} has no explicit budget for {unset}")
        else:
            add("resource_budget", "pass", "explicit wall-clock, GPU and storage budgets configured")
        add("generation_cap", "warn",
            f"operational generation cap is OPEN (D-020); configured cap {limits.max_new_tokens} tokens")
        gates.extend(context_gates(profile, subject, annotator))

    # 8. Candidate source availability (the per-experiment 50,000-question pool of D-004 is retired: D-139).
    available = dataset.available_rows()
    if dataset.is_procedural and not available:
        status: GateStatus = "fail" if scientific else "warn"
        add("candidate_pool", status, f"{dataset.id!r}: no procedural generators configured (generator selection is OPEN)")
    else:
        add("candidate_pool", "pass", f"{available if available is not None else 'unknown'} rows available before exclusions")

    # 9. Access requirements.
    source = dataset.source
    if getattr(source, "gated", False):
        add("dataset_access", "warn", f"{dataset.id!r} is gated on the Hub: needs an HF token with accepted terms")

    # 10. Network policy (enforced by planner.execution_environment, not merely recorded).
    if not profile.allow_network:
        add("network", "pass", "network disabled: execution blocks Python sockets/DNS and sets Hugging Face offline mode")
    return gates


def context_gates(profile: "ProfileConfig", subject: "ModelConfig", annotator: Optional["ModelConfig"]) -> list[Gate]:
    """Refuse plans whose prompt + generation (or annotation input + output) could exceed a verified context limit.

    Token counts are subject-tokenizer counts; the judge tokenizes the same text differently, so the annotation
    check is an estimate that must be re-measured on real traces (D-055).
    """
    out: list[Gate] = []
    limits = profile.resource_limits
    prompt = limits.max_prompt_tokens
    subject_limit = subject.architecture.max_position_embeddings if subject.architecture else None
    if prompt is None or subject_limit is None:
        out.append(Gate("generation_context", "fail",
                        "max_prompt_tokens and the subject's max_position_embeddings must both be known"))
    else:
        total = prompt + limits.max_new_tokens
        status: GateStatus = "pass" if total <= subject_limit else "fail"
        out.append(Gate("generation_context", status,
                        f"prompt {prompt} + generation {limits.max_new_tokens} = {total} tokens vs subject limit "
                        f"{subject_limit}; the serving engine's max_model_len must be set to at least {total}"))
    if annotator is not None:
        judge_limit = annotator.architecture.max_position_embeddings if annotator.architecture else None
        overhead = limits.annotation_overhead_tokens
        if prompt is None or judge_limit is None or overhead is None:
            out.append(Gate("annotation_context", "fail",
                            "annotation context budget unknown (max_prompt_tokens, annotation_overhead_tokens and the "
                            "judge's max_position_embeddings are required)"))
        else:
            need = prompt + limits.max_new_tokens + overhead
            if need <= judge_limit:
                out.append(Gate("annotation_context", "pass", f"annotation input+output ~{need} <= judge limit {judge_limit}"))
            else:
                out.append(Gate("annotation_context", "fail",
                                f"a maximal trace needs ~{need} judge tokens (problem/prompt {prompt} + trace "
                                f"{limits.max_new_tokens} + instructions/response {overhead}) but {annotator.id} "
                                f"supports {judge_limit} at its pinned configuration; traces are never truncated, so a "
                                f"long-context strategy must be decided first (D-055)"))
    return out


def failures(gates: list[Gate]) -> list[Gate]:
    return [g for g in gates if g.status == "fail"]


def enforce(gates: list[Gate]) -> None:
    failed = failures(gates)
    if failed:
        raise SafetyGateError(
            "run refused by safety gates:\n  - " + "\n  - ".join(f"{g.name}: {g.detail}" for g in failed)
        )
