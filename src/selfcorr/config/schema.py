"""Pydantic models for every configuration file under ``configs/``.

All models forbid unknown keys, so a typo in a YAML file is an error rather than a silently ignored setting.
Cross-file consistency (profiles referring to models, experiments referring to datasets, adapters existing, quota
arithmetic) is checked in :mod:`selfcorr.config.registry`.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal, Mapping, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
Hex40 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
HubRepoId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+$")]

DatasetRole = Literal["discovery", "discovery_backup", "classifier_eval", "steering_eval"]
PROTECTED_ROLES = frozenset({"classifier_eval", "steering_eval"})
ModelRole = Literal["subject", "annotator", "embedding", "test"]
Mode = Literal["test", "pilot", "full"]
ArtifactNamespace = Literal["test", "scientific"]
TraceClassName = Literal[
    "successful_correction", "error_without_correction", "directly_correct", "unsuccessful_correction"
]
SplitName = Literal["train", "validation", "test"]
SPLITS: tuple[str, ...] = ("train", "validation", "test")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------------------------------------------


class UpstreamRepository(StrictModel):
    url: str
    commit: Optional[Hex40] = None
    license: Optional[str] = None


class DataFileSpec(StrictModel):
    """Which repository files hold one (config, split). Patterns are fnmatch globs relative to the repo root."""

    config: str
    split: str
    pattern: str = Field(min_length=1)
    format: Literal["parquet", "jsonl", "csv"]


class HuggingFaceSource(StrictModel):
    kind: Literal["huggingface"]
    repo_id: HubRepoId
    revision: Hex40
    revision_verified_on: date
    configs: list[str] = Field(min_length=1)
    splits: list[str] = Field(min_length=1)
    gated: bool
    upstream_repositories: list[UpstreamRepository] = []
    # Stage 2: explicit file layout per (config, split), verified against the pinned revision's file tree.
    data_files: list[DataFileSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _data_files_cover_splits(self) -> "HuggingFaceSource":
        declared = {(d.config, d.split) for d in self.data_files}
        unknown = sorted(k for k in declared if k[0] not in self.configs or k[1] not in self.splits)
        if unknown:
            raise ValueError(f"data_files name unregistered (config, split) pairs {unknown}")
        missing = sorted({s for s in self.splits} - {d.split for d in self.data_files})
        if missing:
            raise ValueError(f"registered splits {missing} have no data_files entry")
        return self


class GeneratorSpec(StrictModel):
    name: str = Field(min_length=1)
    size: PositiveInt
    seed: NonNegativeInt
    config: dict[str, Any] = {}


class ProceduralSource(StrictModel):
    kind: Literal["procedural"]
    package: str = Field(min_length=1)
    package_version: str = Field(min_length=1)
    code_repository: str
    code_revision: Hex40
    revision_verified_on: date
    # Research distribution: OPEN (D-045). Pilot/full refuse an empty list.
    generators: list[GeneratorSpec] = []
    # Bounded validation-only generators (Stage 2). Never a research distribution.
    validation_generators: list[GeneratorSpec] = []
    base_seed: Optional[NonNegativeInt] = None

    @model_validator(mode="after")
    def _unique_generators(self) -> "ProceduralSource":
        for name, specs in (("generators", self.generators), ("validation_generators", self.validation_generators)):
            keys = [(g.name, g.seed) for g in specs]
            if len(keys) != len(set(keys)):
                raise ValueError(f"{name}: (name, seed) pairs must be unique")
        return self

    @property
    def total_size(self) -> int:
        return sum(g.size for g in self.generators)


Source = Annotated[Union[HuggingFaceSource, ProceduralSource], Field(discriminator="kind")]


class FieldMap(StrictModel):
    """Upstream column names for each record field (None = absent upstream)."""

    question: Optional[str]
    answer: Optional[str]
    answer_extraction: Optional[str] = None
    solution: Optional[str] = None
    reasoning_traces: list[str] = []
    topic: Optional[str] = None
    difficulty: Optional[str] = None
    source: Optional[str] = None
    row_id: Optional[str] = None
    retained_metadata: list[str] = []
    # Stage 2 additions (all optional, defaults preserve Stage 1 behaviour).
    row_id_fields: list[str] = []  # composite row id (joined with '#'); overrides row_id
    difficulty_scale: Optional[str] = None  # what the difficulty number means and its direction
    answer_kind: Literal["math", "choice", "task_scorer", "unit_tests"] = "math"
    answer_kind_rules: list["AnswerKindRule"] = []  # first match wins; overrides answer_kind per row
    answer_sentinels: dict[str, Literal["proof", "missing"]] = {}  # literal answer values that are not answers


class AnswerKindRule(StrictModel):
    field: str
    values: list[str] = Field(min_length=1)
    kind: Literal["math", "choice", "proof", "task_scorer", "unit_tests"]


class ParityReference(StrictModel):
    """An official upstream copy used to check the registered source (e.g. EvalPlus's own HumanEval+ release)."""

    url: str
    format: Literal["jsonl.gz"]
    key_field: str
    compare_fields: list[str] = Field(min_length=1)
    max_bytes: PositiveInt
    sha256: Optional[Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]] = None
    provenance: str


FieldMap.model_rebuild()  # resolve the forward reference to AnswerKindRule


class LicenseInfo(StrictModel):
    spdx: Optional[str]
    claim_source: str = Field(min_length=1)
    verified: bool
    noncommercial: bool
    share_alike: bool = False
    notes: str = ""


class SizeInfo(StrictModel):
    published_rows: dict[str, NonNegativeInt]
    rows_source: str
    unique_questions: Optional[NonNegativeInt] = None
    unique_questions_note: str = ""
    repo_bytes: Optional[NonNegativeInt] = None
    download_bytes: Optional[NonNegativeInt] = None

    @property
    def total_rows(self) -> int:
        return sum(self.published_rows.values())


class StreamingInfo(StrictModel):
    status: Literal["expected", "verified", "unverified", "unsupported", "not_applicable"]
    notes: str = ""


class ExclusionRule(StrictModel):
    """Row-level exclusion. A row is excluded when the rule matches it."""

    id: Identifier
    field: str = Field(min_length=1)
    operator: Literal["in", "not_in", "equals", "startswith_any"]
    values: list[str] = Field(min_length=1)
    status: Literal["required", "proposed"]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _equals_single(self) -> "ExclusionRule":
        if self.operator == "equals" and len(self.values) != 1:
            raise ValueError("operator 'equals' takes exactly one value")
        return self

    def matches(self, row: Mapping[str, Any]) -> bool:
        raw = row.get(self.field)
        value = None if raw is None else str(raw)
        if self.operator == "in":
            return value in self.values
        if self.operator == "not_in":
            return value not in self.values
        if self.operator == "equals":
            return value == self.values[0]
        return value is not None and any(value.startswith(prefix) for prefix in self.values)


class DatasetConfig(StrictModel):
    # The YAML key is "fields"; the attribute is field_map so it cannot collide with pydantic internals.
    schema_version: Literal[1]
    id: Identifier
    display_name: str = Field(min_length=1)
    aliases: list[Identifier] = []
    role: DatasetRole
    protected: bool
    protected_splits: list[str] = []
    allow_classifier_training: bool
    allow_hyperparameter_selection: bool
    selection_status: Literal["locked", "provisional"]
    adapter: Identifier
    source: Source
    field_map: FieldMap = Field(alias="fields")
    license: LicenseInfo
    size: SizeInfo
    streaming: StreamingInfo
    exclusions: list[ExclusionRule] = []
    transformations: list[str] = []
    known_issues: list[str] = []
    unresolved: list[str] = []
    # Stage 2: flags attached to every record of this dataset (e.g. model_generated_reference).
    eligibility_flags: list[Identifier] = []
    parity_reference: Optional[ParityReference] = None

    @model_validator(mode="after")
    def _check_consistency(self) -> "DatasetConfig":
        if (self.role in PROTECTED_ROLES) != self.protected:
            raise ValueError(
                f"role {self.role!r} requires protected={self.role in PROTECTED_ROLES} (evaluation datasets are "
                "protected; discovery and backup datasets are not)"
            )
        if self.protected:
            if self.allow_classifier_training or self.allow_hyperparameter_selection:
                raise ValueError("protected datasets may not be used for classifier training or hyperparameter selection")
            if not self.protected_splits:
                raise ValueError("protected datasets must list protected_splits")
        elif self.protected_splits:
            raise ValueError("protected_splits is only allowed on protected datasets")
        if isinstance(self.source, HuggingFaceSource):
            unknown = sorted(set(self.protected_splits) - set(self.source.splits))
            if unknown:
                raise ValueError(f"protected_splits {unknown} are not registered source splits")
            if not self.field_map.question:
                raise ValueError("Hugging Face datasets must map a question field")
        if not (self.field_map.answer or self.field_map.answer_extraction):
            raise ValueError("either fields.answer or fields.answer_extraction must be set")
        if self.id in self.aliases or len(set(self.aliases)) != len(self.aliases):
            raise ValueError("aliases must be unique and differ from the id")
        rule_ids = [r.id for r in self.exclusions]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("exclusion rule ids must be unique")
        return self

    @property
    def lookup_keys(self) -> tuple[str, ...]:
        return (self.id, *self.aliases)

    @property
    def is_active_discovery(self) -> bool:
        return self.role == "discovery"

    @property
    def is_procedural(self) -> bool:
        return isinstance(self.source, ProceduralSource)

    def available_rows(self) -> Optional[int]:
        """Questions available before exclusions: procedural item count, else the documented unique-question count,
        else published rows (which may count several solutions per question); None if unknown."""
        if isinstance(self.source, ProceduralSource):
            return self.source.total_size
        if self.size.unique_questions is not None:
            return self.size.unique_questions
        return self.size.total_rows if self.size.published_rows else None


# ---------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------


class Architecture(StrictModel):
    model_type: str
    num_hidden_layers: PositiveInt
    hidden_size: PositiveInt
    intermediate_size: Optional[PositiveInt] = None
    num_attention_heads: Optional[PositiveInt] = None
    num_key_value_heads: Optional[PositiveInt] = None
    vocab_size: Optional[PositiveInt] = None
    max_position_embeddings: Optional[PositiveInt] = None


class SamplingDefaults(StrictModel):
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    top_k: NonNegativeInt
    max_new_tokens: PositiveInt


class ChatTemplateInfo(StrictModel):
    generation_suffix: str = Field(min_length=1)
    verified: bool
    source: str


class ModelConfig(StrictModel):
    schema_version: Literal[1]
    id: Identifier
    display_name: str
    role: ModelRole
    hf_repo: Optional[HubRepoId]
    revision: Optional[Hex40]
    tokenizer_revision: Optional[Hex40]
    revision_verified_on: Optional[date]
    random_init: bool
    random_seed: Optional[NonNegativeInt] = None
    license: Optional[str]
    license_notes: str = ""
    architecture: Optional[Architecture]
    architecture_verified: bool
    architecture_source: str
    parameters: Optional[PositiveInt] = None
    precision: Literal["bf16", "fp16", "fp32"]
    generation_defaults: Optional[SamplingDefaults] = None
    chat_template: Optional[ChatTemplateInfo] = None
    special_tokens: Optional[dict[str, Union[int, str]]] = None
    # SHA-256 of the tokenizer files at ``tokenizer_revision``; checked by ``load_research_tokenizer`` when set.
    tokenizer_files_sha256: Optional[dict[str, Sha256Hex]] = None
    notes: list[str] = []

    @model_validator(mode="after")
    def _check_role(self) -> "ModelConfig":
        if self.role == "test":
            if not self.random_init or self.hf_repo is not None or self.revision is not None:
                raise ValueError("test models must be randomly initialized locally (random_init true, no hf_repo/revision)")
            if self.random_seed is None or self.architecture is None:
                raise ValueError("test models need a fixed random_seed and an architecture")
        else:
            if self.random_init:
                raise ValueError("research models are pretrained (random_init must be false)")
            missing = [
                name
                for name in ("hf_repo", "revision", "tokenizer_revision", "revision_verified_on")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(f"research models must pin {missing} before scientific execution")
        if self.role == "subject":
            if self.architecture is None or not self.architecture_verified:
                raise ValueError("the subject model's architecture must be verified against upstream config.json")
            if self.generation_defaults is None or self.chat_template is None:
                raise ValueError("the subject model needs generation_defaults and chat_template")
        return self

    @property
    def is_research_weights(self) -> bool:
        return self.role != "test"

    @property
    def num_layers(self) -> Optional[int]:
        return self.architecture.num_hidden_layers if self.architecture else None


# ---------------------------------------------------------------------------------------------------------------
# Runtime profiles
# ---------------------------------------------------------------------------------------------------------------


class ResourceLimits(StrictModel):
    max_questions_per_dataset: Optional[PositiveInt]
    max_new_tokens: PositiveInt
    # Upper bound on the rendered prompt (chat template + problem) in subject-tokenizer tokens.
    max_prompt_tokens: Optional[PositiveInt] = None
    # Judge instructions + reference material + structured response + any judge reasoning, beyond the trace itself.
    annotation_overhead_tokens: Optional[PositiveInt] = None
    max_wall_clock_hours: Optional[NonNegativeFloat] = None
    max_gpu_hours: Optional[NonNegativeFloat] = None
    max_storage_gb: Optional[NonNegativeFloat] = None


TEST_PROFILE_MAX_QUESTIONS = 64


class ProfileConfig(StrictModel):
    schema_version: Literal[1]
    id: Mode
    mode: Mode
    description: str
    device: Literal["cpu", "cuda"]
    allow_research_weights: bool
    allow_network: bool
    allow_synthetic_data: bool
    allow_mock_backends: bool
    require_authorization: bool
    authorization_flag: Optional[str]
    artifact_namespace: ArtifactNamespace
    subject_model: Identifier
    annotator_model: Optional[Identifier]
    annotation_backend: Literal["mock", "vllm", "hf_transformers"]
    generation_backend: Literal["scripted_fixture", "vllm", "hf_transformers"]
    resource_limits: ResourceLimits
    checkpointing: bool
    resume_supported: bool
    require_persistent_storage: bool

    @model_validator(mode="after")
    def _check_mode_rules(self) -> "ProfileConfig":
        errors: list[str] = []
        if self.id != self.mode:
            errors.append(f"profile id {self.id!r} must equal its mode {self.mode!r}")
        limits = self.resource_limits
        if self.mode == "test":
            if self.device != "cpu":
                errors.append("test profile must run on cpu")
            if self.allow_research_weights:
                errors.append("test profile must not allow research model weights")
            if self.allow_network:
                errors.append("test profile must not allow network access")
            if self.artifact_namespace != "test":
                errors.append("test profile must write to the 'test' artifact namespace")
            if self.require_authorization:
                errors.append("test profile must not require authorization")
            if limits.max_questions_per_dataset is None or limits.max_questions_per_dataset > TEST_PROFILE_MAX_QUESTIONS:
                errors.append(f"test profile must cap questions per dataset at <= {TEST_PROFILE_MAX_QUESTIONS}")
            if limits.max_gpu_hours not in (None, 0):
                errors.append("test profile must not budget GPU time")
        else:
            if self.device != "cuda":
                errors.append(f"{self.mode} profile must run on cuda")
            if not self.allow_research_weights:
                errors.append(f"{self.mode} profile must use the real research models")
            if self.allow_synthetic_data or self.allow_mock_backends:
                errors.append(f"{self.mode} profile must not allow synthetic data or mock backends")
            if self.annotation_backend == "mock" or self.generation_backend == "scripted_fixture":
                errors.append(f"{self.mode} profile must not use mock annotation or scripted generation")
            if self.artifact_namespace != "scientific":
                errors.append(f"{self.mode} profile must write to the 'scientific' artifact namespace")
            if not self.require_authorization or not (self.authorization_flag or "").startswith("--"):
                errors.append(f"{self.mode} profile must require an explicit --authorize-* flag")
            if self.annotator_model is None:
                errors.append(f"{self.mode} profile must name an annotator model")
        if self.mode == "pilot" and limits.max_questions_per_dataset is None:
            errors.append("pilot profile must cap questions per dataset")
        if self.mode == "full" and not (self.checkpointing and self.resume_supported and self.require_persistent_storage):
            errors.append("full profile requires checkpointing, resume support and persistent storage")
        if self.resume_supported and not self.checkpointing:
            errors.append("resume_supported requires checkpointing")
        if errors:
            raise ValueError("; ".join(errors))
        return self


# ---------------------------------------------------------------------------------------------------------------
# Experiments and collection targets
# ---------------------------------------------------------------------------------------------------------------


class ExperimentSlot(StrictModel):
    schema_version: Literal[1]
    id: Annotated[str, StringConstraints(pattern=r"^slot_[0-9]{2}$")]
    owner: str = Field(min_length=1)
    responsibilities: list[str] = Field(min_length=1)
    dataset: Optional[Identifier]
    assignment_status: Literal["open", "locked"]
    candidate_datasets: list[Identifier] = []
    candidate_note: str = ""

    @model_validator(mode="after")
    def _check_assignment(self) -> "ExperimentSlot":
        if (self.dataset is None) != (self.assignment_status == "open"):
            raise ValueError("dataset must be null exactly when assignment_status is 'open'")
        if len(set(self.candidate_datasets)) != len(self.candidate_datasets):
            raise ValueError("candidate_datasets must be unique")
        if self.dataset is not None and self.candidate_datasets and self.dataset not in self.candidate_datasets:
            raise ValueError(f"dataset {self.dataset!r} is not among candidate_datasets {self.candidate_datasets}")
        return self


class ExpectedAggregate(StrictModel):
    candidate_questions: NonNegativeInt
    positive_traces: NonNegativeInt
    negative_traces: NonNegativeInt
    labelled_traces: NonNegativeInt
    train_traces: NonNegativeInt
    validation_traces: NonNegativeInt
    test_traces: NonNegativeInt
    layer_classifiers_per_extraction_position: NonNegativeInt


class CollectionTargets(StrictModel):
    schema_version: Literal[1]
    status: Literal["locked"]
    num_discovery_experiments: PositiveInt
    initial_candidate_pool: PositiveInt
    candidate_pool_expandable: bool
    positive_classes: list[TraceClassName] = Field(min_length=1)
    class_targets: dict[TraceClassName, PositiveInt]
    split_ratios: dict[SplitName, float]
    split_allocations: dict[TraceClassName, dict[SplitName, NonNegativeInt]]
    split_grouping: Literal["duplicate_group"]
    expected_aggregate: ExpectedAggregate
    learning_curve_train_sizes: list[PositiveInt] = Field(min_length=1)  # PROVISIONAL (D-067)
    preserve_all_traces: Literal[True]
    protected_evaluation_datasets: list[Identifier] = Field(min_length=1)
