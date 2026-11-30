"""Dry-run planning: resolve a run request into a plan, a gate report and a run manifest."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Optional

from .. import __version__
from ..config.loader import repo_root_from_package
from ..config.registry import Registry
from ..config.schema import DatasetConfig, ExperimentSlot, ModelConfig, ProfileConfig
from ..contracts.manifest import RunManifest
from ..errors import ConfigError
from ..storage.ids import new_run_id
from ..storage.paths import ArtifactLayout, resolve_artifact_root
from ..testing.guards import block_network, offline_environment
from .gates import Gate, RunRequest, enforce, evaluate_gates
from .provenance import environment_info, git_state
from .stages import PIPELINE, StageSpec, require_implemented

MODES = ("test", "pilot", "full")


@dataclass
class RunPlan:
    request: RunRequest
    dataset: DatasetConfig
    profile: ProfileConfig
    experiment: Optional[ExperimentSlot]
    experiment_key: str
    subject_model: ModelConfig
    annotator_model: Optional[ModelConfig]
    question_budget: Optional[int]
    available_rows: Optional[int]
    artifact_root: Path
    artifact_root_source: str
    layout: ArtifactLayout
    gates: list[Gate]
    stages: tuple[StageSpec, ...] = PIPELINE
    warnings: list[str] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return any(g.status == "fail" for g in self.gates)

    def to_dict(self) -> dict:
        return {
            "dataset": {"id": self.dataset.id, "display_name": self.dataset.display_name, "role": self.dataset.role},
            "mode": self.profile.mode,
            "profile": self.profile.id,
            "experiment": None if self.experiment is None else {"id": self.experiment.id, "owner": self.experiment.owner},
            "experiment_key": self.experiment_key,
            "subject_model": _model_dict(self.subject_model),
            "annotator_model": None if self.annotator_model is None else _model_dict(self.annotator_model),
            "annotation_backend": self.profile.annotation_backend,
            "generation_backend": self.profile.generation_backend,
            "question_budget": self.question_budget,
            "available_rows": self.available_rows,
            "max_new_tokens": self.profile.resource_limits.max_new_tokens,
            "artifact_namespace": self.profile.artifact_namespace,
            "artifact_root": str(self.artifact_root),
            "artifact_root_source": self.artifact_root_source,
            "resume": self.request.resume,
            "gates": [g.to_dict() for g in self.gates],
            "refused": self.refused,
            "stages": [
                {"name": s.name, "roadmap_stage": s.roadmap_stage, "implemented": s.implemented, "description": s.description}
                for s in self.stages
            ],
            "warnings": list(self.warnings),
        }


def _model_dict(model: ModelConfig) -> dict:
    return {"id": model.id, "role": model.role, "hf_repo": model.hf_repo, "revision": model.revision}


def _question_budget(registry: Registry, dataset: DatasetConfig, profile: ProfileConfig) -> Optional[int]:
    cap = profile.resource_limits.max_questions_per_dataset
    if cap is None:
        cap = registry.collection.initial_candidate_pool
    available = dataset.available_rows()
    if available is None:
        return cap
    return min(cap, available)


def build_plan(registry: Registry, request: RunRequest, *, repo_root: Optional[Path] = None,
               env: Optional[dict] = None) -> RunPlan:
    if request.mode not in MODES:
        raise ConfigError(f"unknown mode {request.mode!r}; expected one of {MODES}")
    dataset = registry.dataset(request.dataset)
    profile = registry.profile(request.mode)
    experiment = registry.experiment_for_dataset(dataset.id)
    subject = registry.model(profile.subject_model)
    annotator = registry.model(profile.annotator_model) if profile.annotator_model else None
    repo_root = repo_root or repo_root_from_package()
    root, source = resolve_artifact_root(request.artifact_root, default=repo_root / "artifacts", env=env)
    layout = ArtifactLayout.for_namespace(root, profile.artifact_namespace)
    experiment_key = experiment.id if experiment else f"unassigned_{dataset.id}"
    gates = evaluate_gates(
        registry, request, dataset=dataset, profile=profile, experiment=experiment, subject=subject,
        annotator=annotator, artifact_root=root, artifact_root_source=source, repo_root=repo_root,
    )
    warnings = [f"{dataset.id}: {issue}" for issue in dataset.unresolved]
    required = [r.id for r in dataset.exclusions if r.status == "required"]
    if required:
        warnings.append(f"{dataset.id}: required exclusions {required} must be applied by the adapter")
    return RunPlan(
        request=request, dataset=dataset, profile=profile, experiment=experiment, experiment_key=experiment_key,
        subject_model=subject, annotator_model=annotator, question_budget=_question_budget(registry, dataset, profile),
        available_rows=dataset.available_rows(), artifact_root=root, artifact_root_source=source, layout=layout,
        gates=gates, warnings=warnings,
    )


def _model_ref(model: Optional[ModelConfig]) -> Optional[dict]:
    if model is None:
        return None
    return {"id": model.id, "role": model.role, "hf_repo": model.hf_repo, "revision": model.revision,
            "tokenizer_revision": model.tokenizer_revision}


def build_manifest(plan: RunPlan, registry: Registry, *, dry_run: bool, repo_root: Optional[Path] = None,
                   now: Optional[datetime] = None, run_id: Optional[str] = None) -> RunManifest:
    now = now or datetime.now(timezone.utc)
    run_id = run_id or new_run_id(registry.config_digest, now)
    repo_root = repo_root or repo_root_from_package()
    stage_entries = [
        {"name": s.name, "roadmap_stage": s.roadmap_stage, "implemented": s.implemented,
         "status": "pending" if s.implemented else "not_implemented"}
        for s in plan.stages
    ]
    collection = registry.collection
    return RunManifest.model_validate(
        {
            "run_id": run_id,
            "status": "planned",
            "dry_run": dry_run,
            "mode": plan.profile.mode,
            "profile_id": plan.profile.id,
            "dataset_id": plan.dataset.id,
            "experiment_id": plan.experiment.id if plan.experiment else None,
            "experiment_key": plan.experiment_key,
            "resume_requested": plan.request.resume,
            "created_at": now,
            "package_version": __version__,
            "config_digest": registry.config_digest,
            "config_files": dict(registry.file_digests),
            "subject_model": _model_ref(plan.subject_model),
            "annotator_model": _model_ref(plan.annotator_model),
            "question_budget": plan.question_budget,
            "collection_targets": {
                "class_targets": dict(collection.class_targets),
                "split_allocations": {k: dict(v) for k, v in collection.split_allocations.items()},
                "initial_candidate_pool": collection.initial_candidate_pool,
            },
            "stages": stage_entries,
            "gates": [g.to_dict() for g in plan.gates],
            "artifact_namespace": plan.profile.artifact_namespace,
            "artifact_root_source": plan.artifact_root_source,
            "run_relpath": str(plan.layout.run_relpath(plan.experiment_key, run_id)),
            "git": git_state(repo_root),
            "environment": environment_info(),
            "warnings": list(plan.warnings),
        }
    )


StageRunner = Callable[[StageSpec, RunPlan], None]


def _no_op_runner(stage: StageSpec, plan: RunPlan) -> None:
    """validate_configuration already happened while building the plan; nothing else is implemented."""


@contextmanager
def execution_environment(profile: ProfileConfig) -> Iterator[None]:
    """Enforce the profile's network policy for the duration of execution (not merely record it).

    Profiles with ``allow_network: false`` (the test profile) run with outbound Python sockets and DNS refused and
    the Hugging Face offline variables set, so neither direct nor indirect (library-internal) Hub downloads can
    happen. See ``selfcorr.testing.guards.block_network`` for the scope of the socket block.
    """
    if profile.allow_network:
        yield
        return
    with offline_environment(), block_network():
        yield


def execute(plan: RunPlan, runner: Optional[StageRunner] = None) -> None:
    """Execute a plan: enforce the gates, then run stages in order inside the profile's execution environment.

    In Stage 1 only ``validate_configuration`` is implemented; the next stage raises StageNotImplementedError.
    ``runner`` executes implemented stages (default: no-op); it exists so tests can observe the environment.
    """
    enforce(plan.gates)
    run_stage = runner or _no_op_runner
    with execution_environment(plan.profile):
        for stage in plan.stages:
            run_stage(require_implemented(stage.name), plan)
