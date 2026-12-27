"""Inactive target-architecture configuration schemas (M1; D-139, D-160).

Three draft files describe the shared-pool architecture without activating it:

* ``configs/pool/master_pool.yaml`` - candidate source inventory, relationship definition version, dedup
  parameters (unset);
* ``configs/pool/research_roles.yaml`` - research roles, compatibility, frozen roles, allocation (unset sizes);
* ``configs/collection/targets.yaml`` - planning information and every provisional parameter (unset).

M2: the shared-pool runtime reads them (inventory, deduplication release, research-role assignment). The draft files
stay drafts: they describe candidates and keep every provisional value unset, so they can drive offline fixtures and
inspection but never scientific execution. Synthetic admissions and test-only parameters live in ``test``
configurations confined to the test namespace.

Statuses: ``draft`` (planning, never executable), ``test`` (test-only values, test namespace), ``approved``
(executable only when every required provisional parameter is set). :func:`require_executable` rejects anything
else explicitly; there are no implicit fallbacks.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal, Optional, Union

from pydantic import Field, PositiveInt, model_validator

from ..errors import ConfigError
from .loader import find_config_dir, parse_config
from .schema import Identifier, StrictModel

ConfigStatus = Literal["draft", "test", "approved"]
Unset = None


class _Target(StrictModel):
    schema_version: Literal[1]
    config_status: ConfigStatus
    runtime_status: Literal["inactive", "active"]

    @model_validator(mode="after")
    def _inactive_in_m1(self) -> "_Target":
        if self.runtime_status == "active" and self.config_status == "draft":
            raise ValueError("only an approved (or test-only) configuration can be active")
        return self


# -- master pool ---------------------------------------------------------------------------------------------------


AdmissionState = Literal["candidate", "pending_inventory_review", "pending_metadata_review", "pending_license_review",
                         "pending_lifecycle_review", "pending_adapter_validation",
                         "pending_protected_overlap_screening", "admitted", "excluded", "quarantined", "rejected"]
ADMISSION_STATES: tuple[str, ...] = AdmissionState.__args__  # type: ignore[attr-defined]


class PoolSource(StrictModel):
    """Admission state of one resource (M2.1). Registration or an implemented adapter never implies admission."""

    dataset_id: Identifier
    admission: AdmissionState
    note: str = ""


class DedupParameters(StrictModel):
    near_duplicate_threshold: Optional[float] = Unset        # D-008 OPEN
    semantic_threshold: Optional[float] = Unset              # D-008 OPEN
    related_problem_verification_policy: Optional[str] = Unset
    grouping_method_id: Optional[str] = Unset                # connected components is a candidate, not approved


class MasterPoolConfig(_Target):
    relationship_definition_version: Literal["leakage-relevance-v1"]
    protected_precedence: Literal["locked"]
    complete_dedup_required_before_collection: Literal[True]
    equal_source_representation_required: Literal[False]
    source_specific_primary_classifiers_required: Literal[False]
    sources: list[PoolSource] = Field(min_length=1)
    dedup: DedupParameters = DedupParameters()

    REQUIRED_FOR_EXECUTION: ClassVar[tuple[str, ...]] = ("dedup.near_duplicate_threshold", "dedup.semantic_threshold",
                              "dedup.related_problem_verification_policy", "dedup.grouping_method_id")

    @model_validator(mode="after")
    def _check(self) -> "MasterPoolConfig":
        ids = [s.dataset_id for s in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("each source is listed once")
        if self.config_status == "draft" and any(s.admission == "admitted" for s in self.sources):
            raise ValueError("sources are admitted only in an approved configuration (inventory review, M2) or, "
                             "synthetically, in a test configuration confined to the test namespace")
        return self


# -- research roles ------------------------------------------------------------------------------------------------


class AllocationParameters(StrictModel):
    policy_id: Optional[str] = Unset
    method: Optional[Literal["seeded_group_hash", "stratified_seeded_group_hash"]] = Unset
    stratification_keys: Optional[list[str]] = Unset
    seed: Optional[int] = Unset
    role_sizes: dict[str, Optional[float]] = {}               # all null until decided


class LifecycleCompatibilityConfig(StrictModel):
    """Documents the approved policy (D-161); the schema checks it against the contract implementation."""

    development_roles: list[Identifier]
    development_with_training: Literal["compatible_pending_eligibility"]
    development_with_final_evaluation: Literal["prohibited"]
    independent_acceptance_with_training_or_sae_reservoir: Literal["prohibited"]
    undecided: list[str] = []


class DerivedPopulationConfig(StrictModel):
    derived_role: Literal["balanced_final_evaluation"]
    parent_role: Literal["natural_final_evaluation"]
    relationship: Literal["nested_subset_of_parent"]
    independent_replication: Literal[False]
    permitted_selection_inputs: list[Identifier]


class ResearchRolesConfig(_Target):
    roles: list[Identifier] = Field(min_length=1)
    compatible_pairs: list[tuple[Identifier, Identifier]] = []
    frozen_roles: list[Identifier] = []
    lifecycle_relationship: str = Field(min_length=1)
    lifecycle_compatibility: LifecycleCompatibilityConfig
    derived_populations: list[DerivedPopulationConfig] = []
    independent_balanced_and_natural_evaluation_supported: Literal[True]
    evaluation_design: Optional[Literal["nested", "independent"]] = Unset
    historical_split_ratios_approved: Literal[False]
    allocation: AllocationParameters = AllocationParameters()

    REQUIRED_FOR_EXECUTION: ClassVar[tuple[str, ...]] = ("allocation.policy_id", "allocation.method", "allocation.seed",
                                                        "evaluation_design")

    @model_validator(mode="after")
    def _check(self) -> "ResearchRolesConfig":
        from ..contracts.roles import COMPATIBLE_ROLE_PAIRS, FROZEN_ROLES, RESEARCH_ROLES

        if set(self.roles) != set(RESEARCH_ROLES):
            raise ValueError(f"roles must match the contract vocabulary {sorted(RESEARCH_ROLES)}")
        if {frozenset(p) for p in self.compatible_pairs} != set(COMPATIBLE_ROLE_PAIRS):
            raise ValueError("compatible role pairs must match the approved contract (D-138)")
        if set(self.frozen_roles) != set(FROZEN_ROLES):
            raise ValueError("frozen roles must match the contract (D-138)")
        unknown = set(self.allocation.role_sizes) - set(self.roles)
        if unknown:
            raise ValueError(f"role sizes for unknown roles {sorted(unknown)}")
        from ..contracts.annotation_lifecycle import DEVELOPMENT_ROLES
        from ..contracts.roles import PERMITTED_SELECTION_INPUTS, lifecycle_compatibility

        lc = self.lifecycle_compatibility
        if set(lc.development_roles) != set(DEVELOPMENT_ROLES):
            raise ValueError(f"development roles must match the lifecycle contract {sorted(DEVELOPMENT_ROLES)}")
        for dev in lc.development_roles:
            if lifecycle_compatibility(dev, "training") != lc.development_with_training or \
                    lifecycle_compatibility(dev, "natural_final_evaluation") != lc.development_with_final_evaluation:
                raise ValueError("lifecycle compatibility differs from the contract policy (D-161)")
        for rr in ("training", "natural_training_reservoir"):
            if lifecycle_compatibility("independent_acceptance", rr) != \
                    lc.independent_acceptance_with_training_or_sae_reservoir:
                raise ValueError("independent-acceptance protection differs from the contract policy (D-161)")
        for d in self.derived_populations:
            if set(d.permitted_selection_inputs) - PERMITTED_SELECTION_INPUTS:
                raise ValueError("derived-population selection inputs exceed the contract's permitted inputs")
        if self.config_status != "approved" and self.evaluation_design is not None:
            raise ValueError("the evaluation design is selected only in an approved configuration")
        return self


# -- collection targets and provisional parameters -----------------------------------------------------------------


class PlanningInformation(StrictModel):
    """Planning estimates. They are not thresholds, quotas, caps or stopping rules."""

    initial_selected_traces_estimate: PositiveInt
    positive_fraction_estimate: float = Field(gt=0, lt=1)
    probe_tasks: list[Literal["P1", "P2", "P3", "P4", "P5"]]
    base_pooled_classifiers: PositiveInt
    pilot_questions_estimate: PositiveInt
    accepted_natural_generations_per_canonical_question: Literal[1]
    candidate_training_position_policies: list[Literal["causal_step_boundary", "fixed_interval",
                                                       "every_processed_token"]]

    @model_validator(mode="after")
    def _check(self) -> "PlanningInformation":
        if sorted(self.probe_tasks) != ["P1", "P2", "P3", "P4", "P5"]:
            raise ValueError("the five approved probe tasks")
        if sorted(self.candidate_training_position_policies) != ["causal_step_boundary", "every_processed_token",
                                                                 "fixed_interval"]:
            raise ValueError("the three approved candidate training-position policies, none selected")
        return self


class ProvisionalParameters(StrictModel):
    """Every value stays null until a recorded decision sets it (D-160)."""

    final_corpus_size: Optional[int] = Unset
    negative_population_fractions: dict[str, Optional[float]] = {}
    minimum_distinct_events: Optional[int] = Unset
    task_eligibility_quotas: Optional[dict[str, int]] = Unset
    natural_evaluation_size: Optional[int] = Unset
    natural_reservoir_size: Optional[int] = Unset
    confirmation_population_size: Optional[int] = Unset
    additional_dataset_admission: Optional[list[str]] = Unset
    production_judge: Optional[str] = Unset
    reference_condition: Optional[str] = Unset
    annotation_acceptance_thresholds: Optional[dict[str, float]] = Unset
    long_context_strategy: Optional[str] = Unset
    operational_generation_boundary_tokens: Optional[int] = Unset
    extended_generation_boundary_tokens: Optional[int] = Unset
    gpu_inference_batch_size: Optional[int] = Unset
    candidate_processing_batch_size: Optional[int] = Unset
    rng_execution_policy: Optional[str] = Unset
    storage_format: Optional[str] = Unset
    physical_layout: Optional[str] = Unset
    shard_size: Optional[int] = Unset
    queue_and_buffer_sizes: Optional[dict[str, int]] = Unset
    retention_duration: Optional[str] = Unset
    final_extraction_policy: Optional[str] = Unset
    causal_boundary_detector: Optional[str] = Unset
    production_extraction_intervals: Optional[list[int]] = Unset
    prediction_horizons: Optional[dict[str, list[int]]] = Unset
    classifier_optimizer: Optional[str] = Unset
    classifier_regularization: Optional[str] = Unset
    normalization_method: Optional[str] = Unset
    adaptive_collection_increments: Optional[int] = Unset
    statistical_stopping_criteria: Optional[str] = Unset
    temporal_context_architecture: Optional[str] = Unset
    direction_construction_method: Optional[str] = Unset
    intervention_strength_and_schedule: Optional[str] = Unset
    sae_training_distribution: Optional[str] = Unset
    sae_architecture_and_hyperparameters: Optional[str] = Unset
    cost_aware_optimization_objective: Optional[str] = Unset


class ExperimentalCandidates(StrictModel):
    """Documented candidates for Stage 7 studies. Never defaults."""

    extraction_intervals_tokens: list[PositiveInt] = []
    temporal_context_lengths_tokens: list[PositiveInt] = []
    storage_format_benchmarks: list[str] = []


class CollectionTargetsConfig(_Target):
    planning: PlanningInformation
    provisional: ProvisionalParameters = ProvisionalParameters()
    experimental_candidates: ExperimentalCandidates = ExperimentalCandidates()

    REQUIRED_FOR_EXECUTION: ClassVar[tuple[str, ...]] = tuple(f"provisional.{k}" for k in (
        "final_corpus_size", "operational_generation_boundary_tokens", "gpu_inference_batch_size",
        "rng_execution_policy", "storage_format", "shard_size", "final_extraction_policy"))


TargetConfig = Union[MasterPoolConfig, ResearchRolesConfig, CollectionTargetsConfig]
TARGET_FILES = {"master_pool": ("pool/master_pool.yaml", MasterPoolConfig),
                "research_roles": ("pool/research_roles.yaml", ResearchRolesConfig),
                "collection_targets": ("collection/targets.yaml", CollectionTargetsConfig)}


def load_target_configs(config_dir: Optional[Union[str, Path]] = None) -> dict[str, TargetConfig]:
    root = find_config_dir(config_dir)
    return {name: parse_config(root / rel, model) for name, (rel, model) in TARGET_FILES.items()}


def _get(cfg: StrictModel, dotted: str):
    obj = cfg
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def missing_required(cfg: TargetConfig) -> list[str]:
    missing = [k for k in cfg.REQUIRED_FOR_EXECUTION if _get(cfg, k) is None]
    if isinstance(cfg, ResearchRolesConfig):
        missing += [f"allocation.role_sizes.{r}" for r in cfg.roles
                    if r != "excluded" and cfg.allocation.role_sizes.get(r) is None]
    if isinstance(cfg, CollectionTargetsConfig):
        fr = cfg.provisional.negative_population_fractions
        for pop in ("error_without_correction", "directly_correct", "unsuccessful_correction"):
            if fr.get(pop) is None:
                missing.append(f"provisional.negative_population_fractions.{pop}")
    return missing


def require_executable(cfg: TargetConfig, *, namespace: Literal["test", "scientific"]) -> None:
    """Explicit rejection of drafts and incomplete configurations; test configurations only in the test namespace."""
    if cfg.config_status == "draft":
        raise ConfigError("draft target configuration is planning information, not an executable configuration")
    if cfg.config_status == "test" and namespace != "test":
        raise ConfigError("a test configuration cannot drive scientific execution")
    if cfg.config_status == "approved":
        missing = missing_required(cfg)
        if missing:
            raise ConfigError(f"approved configuration is incomplete; unset required parameters: {missing}")
    if cfg.runtime_status != "active":
        raise ConfigError("target configuration is inactive (it describes the shared-pool design but is not approved "
                          "to drive execution)")


def check_planning_against_model(cfg: CollectionTargetsConfig, num_layers: int) -> None:
    expected = num_layers * len(cfg.planning.probe_tasks)
    if cfg.planning.base_pooled_classifiers != expected:
        raise ConfigError(f"base_pooled_classifiers {cfg.planning.base_pooled_classifiers} != {num_layers} layers x "
                          f"{len(cfg.planning.probe_tasks)} tasks = {expected}")
