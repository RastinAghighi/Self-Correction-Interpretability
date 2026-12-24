"""Operation-specific readiness gates, evidence and execution authorization (M1; D-153, D-158; corrected M1.1, D-165).

This is the target-architecture gate registry. M2 wires the deduplication operations into their runtime entry points
(``selfcorr.dedup.readiness``: inventory inspection, synthetic fixture deduplication, bounded real-data validation,
production execution, release publication, role assignment); M3/M4 generation and capture, M6 annotation and corpus
release and M7 consumption call it from their own readiness modules. The Stage 5C annotation readiness report
(``annotation/readiness.py``, D-130) keeps working unchanged as the legacy annotation gate report.

Rules encoded here:

* every operation has its own prerequisites; later research (steering, SAE) never blocks an earlier operation, and
  operations of separate families (primary mechanistic collection, annotation/dedup judges, the separate token-level
  intervention experiment) do not inherit each other's requirements;
* requirement kinds are kept apart: methodological approval, implementation, offline regression, pretrained-model
  validation, empirical execution validation, human validation, scientific readiness, explicit authorization;
* test-namespace or synthetic evidence satisfies only offline engineering requirements, never scientific ones;
* evidence from the legacy slot architecture never satisfies a target-architecture requirement, and the legacy track
  can never be scientifically ready (D-158);
* **M1.1** every operation declares its mandatory bindings (configuration, model, tokenizer, release, …). A context
  that omits one is blocked; evidence and authorization must carry the same values (an omitted value is never a
  wildcard), and implementation-dependent evidence must match the current implementation version;
* **M1.1** threshold requirements need the current approved values *and* evidence evaluated against exactly those
  values; where a requirement names a comparison rule, the recorded status must agree with the measurement;
* **M1.1** prerequisites are re-evaluated from evidence under their own typed :class:`OperationContext`; supplied
  readiness dictionaries are never accepted, and shared identity bindings (model, tokenizer, release) must agree;
* **M1.1** evidence and authorization identifiers are derived from their complete content;
* passing every evidence requirement makes an operation *scientifically ready*; running it additionally needs an
  explicit authorization matching operation, track, scope, bindings and implementation version. A structurally valid
  :class:`ExecutionAuthorization` is not proof of authentic owner consent: it is reported as
  ``authorization_record_matches`` and never authorizes execution (M8, see below).

M8 (D-334..D-337):

* **Noncircular validation runs.** A validation run's own outcome is declared in :attr:`OperationGateSpec.results`,
  never among the requirements for permission to run it. ``ready`` answers "may this bounded run be performed";
  ``result_state`` answers whether it was performed and passed; an operation that depends on the run needs both.
  Evidence records keep their operation and requirement ids (no serialized-format change), with one exception: the
  target-storage round trip is now the result of ``target_storage_validation``.
* **Conflicting evidence blocks.** A failed record that applies to the same operation, requirement, implementation,
  bindings and thresholds as a passing one is an unresolved conflict, in either order. Only a verified owner
  reconciliation naming the failed record resolves it; the failure stays in ``conflicts`` / ``reconciled``.
* **Transitive identities.** Subject-model, judge-model and release identities must agree across the whole supplied
  prerequisite closure, including through operations that do not bind them. A prerequisite established with another
  implementation needs a verified owner equivalence decision.
* **Trusted authorization.** ``authorized_for_execution`` requires an owner approval whose signature is verified
  against a production trust configuration (:mod:`selfcorr.authorization`). None is enrolled in this repository.

M8.1 (D-348, D-349):

* **Verified and structural readiness.** ``ready`` (and everything derived from it, authorization included) needs the
  supporting report of every relied-on record to be present, unmodified and about exactly that result
  (:mod:`~selfcorr.contracts.evidence_support`), here and in every prerequisite. ``structurally_ready`` answers the
  narrower question whether the records alone would suffice; it permits nothing. Without ``artifact_root`` nothing
  can be verified, so ``ready`` is false for every operation that needs evidence.
* **Unknown is not equal.** A component a result depends on must be stated by the evidence AND by the current
  context. A missing statement on either side makes a pass unusable, and never dismisses a failure: only a KNOWN
  difference shows that a failure is about something else.
* **Criteria come first.** A run that is judged against a threshold may be started only after that threshold is set
  and approved (:class:`OperationGateSpec` refuses a result criterion no requirement establishes).

TV-I2.3 (G1; Q1-Q24): the numerical component of ``execution_configuration_validation`` has two versions.

* :data:`SCALAR` (one maximum difference against one tolerance) is historical. Its records and contexts are read and
  evaluated as before, and it never satisfies an operation that depends on the validation.
* :data:`MULTI_METRIC` is judged against IDENTITIES (numerical policy, reference policy, measurement procedure) instead
  of numbers, so no threshold is copied here. Its passing record is a claim like every other one: it counts only while
  :mod:`selfcorr.validation.technical.qualification` derives the same verdict again from the supplied live evidence
  (``qualifications``), and never from the record, a stored report or a caller's word.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Mapping, NamedTuple, Optional, Sequence

from pydantic import Field, JsonValue, ValidationInfo, field_validator, model_validator

from ..storage.ids import artifact_id, content_digest
from .base import ContractModel, Record, register_record
from .common import RecordProvenance, Sha256Hex
from .evidence_support import stated_dependencies, support_problems

Operation = Literal[
    "offline_infrastructure_tests", "dataset_inventory_inspection", "synthetic_fixture_dedup",
    "bounded_dedup_validation", "global_dedup_execution", "global_dedup_release", "research_role_assignment",
    "offline_scripted_generation", "offline_tiny_model_generation", "bounded_pretrained_generation_validation",
    "bounded_pretrained_validation", "execution_configuration_validation", "human_annotation_calibration",
    "judge_development", "independent_judge_acceptance", "pilot_2k", "target_storage_validation",
    "original_activation_capture",
    "bulk_natural_generation", "supervised_corpus_release", "classifier_training", "steering_evaluation",
    "sae_training", "final_scientific_evaluation", "token_level_intervention_experiment",
]
OperationFamily = Literal["engineering", "deduplication", "primary_mechanistic", "annotation_judge",
                          "activation_intervention", "token_level_experiment"]
RequirementKind = Literal[
    "methodological_approval", "implementation", "offline_regression", "pretrained_validation",
    "empirical_execution", "human_validation", "scientific_readiness", "authorization",
]
OFFLINE_KINDS = frozenset({"implementation", "offline_regression"})
IMPLEMENTATION_BOUND_KINDS = frozenset({"implementation", "offline_regression", "pretrained_validation",
                                        "empirical_execution"})
BindingField = Literal["config_sha256", "model_id", "model_revision", "tokenizer_revision", "release_id",
                       "inventory_sha256", "verifier_config_sha256"]
BINDING_FIELDS: tuple[str, ...] = BindingField.__args__  # type: ignore[attr-defined]
# Identity bindings a prerequisite must share with the operation that depends on it (configurations differ by design).
SHARED_IDENTITY_BINDINGS = ("model_id", "model_revision", "tokenizer_revision", "release_id")
InfrastructureTrack = Literal["legacy_slot_architecture", "target_shared_pool"]
ValidationLevel = Literal[1, 2, 3, 4, 5]
VALIDATION_LEVELS = {1: "offline engineering tests", 2: "pinned pretrained-model capture validation",
                     3: "batching and execution-configuration validation", 4: "~2K-question end-to-end pilot",
                     5: "downstream classifier and steering validation"}


# M8 (D-335): component identities evidence can depend on, beyond the mandatory bindings. ``config_sha256`` already
# covers them as a whole; stating them individually explains WHICH component changed and which evidence it affects.
DEPENDENCY_FIELDS = ("prompt_template", "capture_implementation", "precision", "backend", "storage_backend",
                     "judge_config", "annotation_policy", "label_derivation", "population", "training_membership",
                     "numerical_policy", "reference_policy", "measurement_procedure", "execution_environment",
                     "qualified_scope")
SCALAR, MULTI_METRIC = "scalar/1", "multi-metric/2"     # versions of the numerical component (TV-I2.3)
POLICY_IDENTITIES = ("numerical_policy", "reference_policy", "measurement_procedure")
_GENERATION = ("prompt_template", "precision", "backend")
REQUIREMENT_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "pretrained_capture_parity": ("capture_implementation", "precision", "backend"),
    "batching_numerics": ("capture_implementation", "precision", "backend"),
    "multi_metric_criteria": POLICY_IDENTITIES,
    "multi_metric_numerics": ("capture_implementation", "precision", "backend", *POLICY_IDENTITIES,
                              "execution_environment", "qualified_scope"),
    "storage_round_trip": ("storage_backend",),
    "pilot_review": (*_GENERATION, "capture_implementation", "storage_backend", "annotation_policy"),
    "calibration_round": ("annotation_policy",),
    "development_benchmark": ("judge_config", "annotation_policy"),
    "acceptance_labels": ("annotation_policy",),
    "acceptance_run": ("judge_config", "annotation_policy"),
    "corpus_audit": ("annotation_policy", "label_derivation", "population"),
    "classifier_results": ("label_derivation", "population", "training_membership"),
}


class ThresholdComparison(ContractModel):
    threshold_key: str = Field(min_length=1)
    measurement_key: str = Field(min_length=1)
    rule: Literal["measurement_at_most_threshold", "measurement_at_least_threshold"]

    def satisfied(self, measurement: float, threshold: float) -> bool:
        return measurement <= threshold if self.rule == "measurement_at_most_threshold" else measurement >= threshold


class RequirementSpec(ContractModel):
    requirement_id: str = Field(min_length=1)
    kind: RequirementKind
    description: str = Field(min_length=1)
    threshold_keys: tuple[str, ...] = ()
    comparisons: tuple[ThresholdComparison, ...] = ()
    validation_level: Optional[ValidationLevel] = None
    decisions: tuple[str, ...] = ()
    component: Optional[str] = None                    # version of the numerical component it belongs to; None: always

    @model_validator(mode="after")
    def _check(self) -> "RequirementSpec":
        if {c.threshold_key for c in self.comparisons} - set(self.threshold_keys):
            raise ValueError("comparison rules refer to declared thresholds only")
        return self


class OperationGateSpec(ContractModel):
    operation: Operation
    family: OperationFamily
    scientific: bool                                   # False: engineering-only operation
    prerequisites: tuple[Operation, ...] = ()
    requirements: tuple[RequirementSpec, ...]
    # M8 (D-334): what the operation's own run establishes. Never needed to run it; needed by every dependent.
    results: tuple[RequirementSpec, ...] = ()
    required_bindings: tuple[BindingField, ...] = ()
    implementation_checkpoint: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "OperationGateSpec":
        ids = [r.requirement_id for r in (*self.requirements, *self.results)]
        if any(r.kind == "authorization" for r in self.results):
            raise ValueError("an authorization is never the result of a run")
        # M8.1 (D-349): a result is judged against criteria fixed before the run
        open_criteria = {k for r in self.results for k in r.threshold_keys} - \
            {k for r in self.requirements for k in r.threshold_keys}
        if open_criteria:
            raise ValueError(f"result criteria {sorted(open_criteria)} are not established by any requirement")
        named = [{f for r in rs for f in REQUIREMENT_DEPENDENCIES.get(r.requirement_id, ()) if f in POLICY_IDENTITIES}
                 for rs in (self.results, self.requirements)]
        if named[0] - named[1]:                        # the same rule for criteria that are identities (TV-I2.3)
            raise ValueError(f"result policies {sorted(named[0] - named[1])} are not established by any requirement")
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate requirement id")
        if self.scientific and not any(r.kind == "authorization" for r in self.requirements):
            raise ValueError("scientific operations need explicit execution authorization")
        if self.scientific and "config_sha256" not in self.required_bindings:
            raise ValueError("scientific operations bind their configuration")
        return self


def _r(rid: str, kind: str, desc: str, *, thresholds: tuple[str, ...] = (), level: Optional[int] = None,
       decisions: tuple[str, ...] = (), comparisons: tuple[ThresholdComparison, ...] = (),
       component: Optional[str] = None) -> RequirementSpec:
    return RequirementSpec(requirement_id=rid, kind=kind, description=desc, threshold_keys=thresholds,
                           validation_level=level, decisions=decisions, comparisons=comparisons, component=component)


_AUTH = _r("authorization", "authorization", "explicit resource and execution authorization by the project owner")
# Result of a bounded pinned-model capture-validation run; required by the operations that depend on it, never by the
# permission to perform that run (M3, D-192).
_PARITY = _r("pretrained_capture_parity", "pretrained_validation",
             "pinned-model capture equals an independent hooked forward; layer 31 is pre-RMSNorm", level=2)
_SUBJECT = ("config_sha256", "model_id", "model_revision", "tokenizer_revision")
_JUDGE = ("config_sha256", "model_id", "model_revision")
OPERATION_GATES: dict[str, OperationGateSpec] = {g.operation: g for g in (
    OperationGateSpec(operation="offline_infrastructure_tests", family="engineering", scientific=False,
                      implementation_checkpoint="M1-M8",
                      requirements=(_r("contracts_implemented", "implementation", "contracts and code exist"),
                                    _r("offline_suite", "offline_regression", "safe offline suite passes",
                                       level=1))),
    # -- M2 deduplication family. Permission to run a bounded validation is separate from evidence that it succeeded;
    # the release never authorizes the verification work that establishes it (execution binds the inventory and the
    # verifier, publication binds the release produced by that execution).
    OperationGateSpec(operation="dataset_inventory_inspection", family="engineering", scientific=False,
                      implementation_checkpoint="M2",
                      requirements=(_r("inventory_reader", "implementation", "local inventory and admission reader"),)),
    OperationGateSpec(operation="synthetic_fixture_dedup", family="engineering", scientific=False,
                      implementation_checkpoint="M2", prerequisites=("offline_infrastructure_tests",),
                      requirements=(_r("master_pool_engine", "implementation", "M2 master-pool engine"),)),
    OperationGateSpec(operation="bounded_dedup_validation", family="deduplication", scientific=True,
                      implementation_checkpoint="M2", prerequisites=("offline_infrastructure_tests",),
                      required_bindings=("config_sha256", "inventory_sha256", "verifier_config_sha256"),
                      requirements=(_r("master_pool_engine", "implementation", "M2 master-pool engine"), _AUTH)),
    OperationGateSpec(operation="global_dedup_execution", family="deduplication", scientific=True,
                      implementation_checkpoint="M2", prerequisites=("offline_infrastructure_tests",),
                      required_bindings=("config_sha256", "inventory_sha256", "verifier_config_sha256"),
                      requirements=(_r("dedup_thresholds", "methodological_approval", "D-008 thresholds approved",
                                       thresholds=("near_duplicate_threshold", "semantic_threshold"),
                                       decisions=("D-008",)),
                                    _r("source_admission", "methodological_approval",
                                       "approved discovery-source admission (inventory review)",
                                       decisions=("D-133", "D-160")),
                                    _r("relationship_policy", "methodological_approval",
                                       "relationship-verification and grouping policy approved",
                                       decisions=("D-135", "D-160")),
                                    _r("master_pool_engine", "implementation", "M2 master-pool engine"),
                                    _r("verifier_acceptance", "empirical_execution",
                                       "production relationship verifier accepted for this configuration",
                                       decisions=("D-011", "D-105")),
                                    _r("bounded_validation_results", "empirical_execution",
                                       "bounded real-data validation reviewed (recall, verification volume, cost)"),
                                    _r("production_readiness_checkpoint", "scientific_readiness",
                                       "mandatory production deduplication readiness checkpoint passed: approved "
                                       "inventory, current revisions/licences, protected sources, retrieval recall "
                                       "and thresholds, accepted verification methodology and verifier, grouping, "
                                       "uncertainty and reference policies, production-scalable release construction "
                                       "and bounded-memory validation, validated semantic retrieval, bounded "
                                       "real-data profiling, verification volume/cost, trusted authorization",
                                       decisions=("D-185",)),
                                    _AUTH)),
    OperationGateSpec(operation="global_dedup_release", family="deduplication", scientific=True,
                      implementation_checkpoint="M2", prerequisites=("global_dedup_execution",),
                      required_bindings=("config_sha256", "release_id"),
                      requirements=(_r("dedup_thresholds", "methodological_approval", "D-008 thresholds approved",
                                       thresholds=("near_duplicate_threshold", "semantic_threshold"),
                                       decisions=("D-008",)),
                                    _r("master_pool_engine", "implementation", "M2 master-pool engine"),
                                    _r("complete_verified_run", "empirical_execution",
                                       "complete run with every candidate pair verified",
                                       thresholds=("near_duplicate_threshold", "semantic_threshold")),
                                    _AUTH)),
    OperationGateSpec(operation="research_role_assignment", family="deduplication", scientific=True,
                      implementation_checkpoint="M2", prerequisites=("global_dedup_release",),
                      required_bindings=("config_sha256", "release_id"),
                      requirements=(_r("role_sizes", "methodological_approval", "role allocation sizes approved",
                                       decisions=("D-138", "D-160")),
                                    _r("role_allocator", "implementation", "M2 role allocator"), _AUTH)),
    # -- M3 generation family (D-192). Offline engineering operations run only synthetic/test inputs with scripted or
    # random-weight models and never authorize anything scientific. Permission to run a bounded pinned-model run is
    # separate from the evidence that run produces: a validation run never requires its own successful results
    # (M3 correction of the M1 circular prerequisite); the results are required by the operations that depend on them.
    OperationGateSpec(operation="offline_scripted_generation", family="engineering", scientific=False,
                      implementation_checkpoint="M3", prerequisites=("offline_infrastructure_tests",),
                      requirements=(_r("revised_generation_pipeline", "implementation",
                                       "M3 pool-driven assignment, attempt and ReasoningTrace pipeline"),)),
    OperationGateSpec(operation="offline_tiny_model_generation", family="engineering", scientific=False,
                      implementation_checkpoint="M3", prerequisites=("offline_infrastructure_tests",),
                      requirements=(_r("revised_generation_pipeline", "implementation",
                                       "M3 pool-driven assignment, attempt and ReasoningTrace pipeline"),
                                    _r("transformers_decoding_engine", "implementation",
                                       "M3 Transformers decoding engine (per-question RNG, accounting, views)"))),
    OperationGateSpec(operation="bounded_pretrained_generation_validation", family="primary_mechanistic",
                      scientific=True, implementation_checkpoint="M3", prerequisites=("offline_infrastructure_tests",),
                      required_bindings=_SUBJECT,
                      requirements=(_r("transformers_decoding_engine", "implementation",
                                       "M3 Transformers decoding engine (per-question RNG, accounting, views)"),
                                    _r("pinned_model_files_verified", "pretrained_validation",
                                       "pinned model and tokenizer files present locally and verified against their "
                                       "pinned revisions and hashes (a precondition, not the run's result)"),
                                    _AUTH)),
    OperationGateSpec(operation="bounded_pretrained_validation", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="M3/M4", prerequisites=("offline_infrastructure_tests",),
                      required_bindings=_SUBJECT,
                      requirements=(_r("hf_generation_and_capture", "implementation", "HF generation with capture"),
                                    _r("pinned_model_files_verified", "pretrained_validation",
                                       "pinned model and tokenizer files present locally and verified against their "
                                       "pinned revisions and hashes (a precondition, not the run's result)"),
                                    _AUTH)),
    OperationGateSpec(operation="execution_configuration_validation", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="M3", prerequisites=("bounded_pretrained_validation",),
                      required_bindings=_SUBJECT,
                      # M8.1 (D-349): the tolerance is approved before the run it judges; no value is selected here
                      requirements=(_PARITY,
                                    _r("numerical_tolerance", "methodological_approval",
                                       "comparison procedure and numerical tolerance approved before the validation",
                                       thresholds=("activation_tolerance",), component=SCALAR),
                                    _r("multi_metric_criteria", "methodological_approval",
                                       "numerical policy, reference policy and measurement procedure approved by a "
                                       "verified owner decision before the observations they judge",
                                       component=MULTI_METRIC),
                                    _AUTH),
                      results=(_r("batching_numerics", "empirical_execution",
                                  "batched vs unbatched numerics within frozen tolerances",
                                  thresholds=("activation_tolerance",), level=3,
                                  comparisons=(ThresholdComparison(
                                      threshold_key="activation_tolerance",
                                      measurement_key="max_abs_activation_difference",
                                      rule="measurement_at_most_threshold"),), component=SCALAR),
                               _r("multi_metric_numerics", "empirical_execution",
                                  "every applicable metric, exact check and obligation of the approved scope, derived "
                                  "again from committed evidence", level=3, component=MULTI_METRIC))),
    OperationGateSpec(operation="human_annotation_calibration", family="annotation_judge", scientific=True,
                      implementation_checkpoint="Stage 5", prerequisites=("offline_infrastructure_tests",),
                      required_bindings=("config_sha256",),
                      requirements=(_r("annotation_workflow", "implementation", "human annotation workflow"), _AUTH),
                      results=(_r("calibration_round", "human_validation", "closed calibration round"),)),
    OperationGateSpec(operation="judge_development", family="annotation_judge", scientific=True,
                      implementation_checkpoint="Stage 5", prerequisites=("human_annotation_calibration",),
                      required_bindings=_JUDGE,
                      requirements=(_r("benchmark_runner", "implementation", "judge benchmark runner"), _AUTH),
                      results=(_r("development_benchmark", "empirical_execution", "development benchmark run"),)),
    OperationGateSpec(operation="independent_judge_acceptance", family="annotation_judge", scientific=True,
                      implementation_checkpoint="Stage 5", prerequisites=("judge_development",),
                      required_bindings=_JUDGE,
                      requirements=(_r("acceptance_thresholds", "methodological_approval",
                                       "class-specific acceptance criteria", thresholds=("acceptance_thresholds",),
                                       decisions=("D-019",)),
                                    _r("acceptance_labels", "human_validation", "independent acceptance labels"),
                                    _AUTH),
                      results=(_r("acceptance_run", "empirical_execution", "frozen-configuration acceptance run",
                                  thresholds=("acceptance_thresholds",)),)),
    # M8 (D-334): bounded validation of the target storage itself - the producer of the round-trip evidence that
    # original activation capture depends on. It writes validation data only and never needs its own success.
    OperationGateSpec(operation="target_storage_validation", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="M5/M8", prerequisites=("offline_infrastructure_tests",),
                      required_bindings=("config_sha256",),
                      requirements=(_r("activation_storage", "implementation", "transactional activation storage"),
                                    _AUTH),
                      results=(_r("storage_round_trip", "empirical_execution",
                                  "native-dtype bitwise round trip on the target storage"),)),
    OperationGateSpec(operation="original_activation_capture", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="M4/M5",
                      prerequisites=("bounded_pretrained_validation", "target_storage_validation"),
                      required_bindings=_SUBJECT,
                      requirements=(_r("capture_and_storage", "implementation", "capture and transactional storage"),
                                    _PARITY, _AUTH)),
    OperationGateSpec(operation="pilot_2k", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="M8",
                      prerequisites=("research_role_assignment", "original_activation_capture",
                                     "execution_configuration_validation"),
                      required_bindings=(*_SUBJECT, "release_id"),
                      requirements=(_r("pilot_design", "methodological_approval", "pilot design and caps approved",
                                       decisions=("D-142", "D-020")),
                                    _r("integrated_pipeline", "implementation", "integrated offline pipeline (M8)"),
                                    _AUTH)),
    OperationGateSpec(operation="bulk_natural_generation", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="M8", prerequisites=("pilot_2k",),
                      required_bindings=(*_SUBJECT, "release_id"),
                      requirements=(_r("collection_targets", "methodological_approval", "collection targets approved",
                                       decisions=("D-139", "D-160")),
                                    _r("pilot_review", "scientific_readiness", "pilot reviewed and accepted",
                                       level=4),
                                    _AUTH)),
    OperationGateSpec(operation="supervised_corpus_release", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="M6",
                      prerequisites=("bulk_natural_generation", "independent_judge_acceptance"),
                      required_bindings=("config_sha256", "release_id"),
                      requirements=(_r("eligibility_integration", "implementation", "capture-aware eligibility"),
                                    _r("corpus_audit", "empirical_execution", "corpus integrity and isolation audit"),
                                    _AUTH)),
    OperationGateSpec(operation="classifier_training", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="Stage 7", prerequisites=("supervised_corpus_release",),
                      required_bindings=("config_sha256", "model_id", "model_revision", "release_id"),
                      requirements=(_r("training_protocol", "methodological_approval",
                                       "positions, horizons, regularization", decisions=("D-021", "D-023", "D-027")),
                                    _r("read_paths", "implementation", "M7 read paths"), _AUTH)),
    OperationGateSpec(operation="steering_evaluation", family="activation_intervention", scientific=True,
                      implementation_checkpoint="Stage 8", prerequisites=("classifier_training",),
                      required_bindings=("config_sha256", "model_id", "model_revision", "release_id"),
                      requirements=(_r("steering_protocol", "methodological_approval", "steering protocol",
                                       decisions=("D-024", "D-025", "D-026")),
                                    _r("classifier_results", "scientific_readiness", "classifier results reviewed",
                                       level=5),
                                    _AUTH)),
    OperationGateSpec(operation="sae_training", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="future SAE stage",
                      prerequisites=("classifier_training", "steering_evaluation"),
                      required_bindings=("config_sha256", "model_id", "model_revision", "release_id"),
                      requirements=(_r("layer_selection", "methodological_approval",
                                       "SAE layers selected after probing and steering", decisions=("D-152",)),
                                    _AUTH)),
    OperationGateSpec(operation="final_scientific_evaluation", family="primary_mechanistic", scientific=True,
                      implementation_checkpoint="Stage 9", prerequisites=("classifier_training",),
                      required_bindings=("config_sha256", "model_id", "model_revision", "release_id"),
                      requirements=(_r("statistics_policy", "methodological_approval", "statistics policy",
                                       decisions=("D-026",)),
                                    _AUTH)),
    # The separate team's token-level intervention experiment (D-118, D-126, D-165): its own protocol and pipeline;
    # no original activation capture, pretrained capture validation or primary collection prerequisites.
    OperationGateSpec(operation="token_level_intervention_experiment", family="token_level_experiment",
                      scientific=True, implementation_checkpoint="separate team pipeline",
                      prerequisites=("offline_infrastructure_tests",), required_bindings=_SUBJECT,
                      requirements=(_r("experiment_protocol", "methodological_approval",
                                       "token-level intervention protocol approved", decisions=("D-118", "D-126")),
                                    _r("experiment_pipeline", "implementation", "token-level experiment pipeline"),
                                    _AUTH)),
)}


def prerequisite_closure(operation: str) -> set[str]:
    out: set[str] = set()
    stack = list(OPERATION_GATES[operation].prerequisites)
    while stack:
        op = stack.pop()
        if op not in out:
            out.add(op)
            stack.extend(OPERATION_GATES[op].prerequisites)
    return out


# Status of infrastructure components after M8 (documentation and tests; nothing here is scientifically validated).
# "target_offline_implemented": implemented and offline-tested on synthetic fixtures only (no empirical validation).
INFRASTRUCTURE_STATUS: dict[str, str] = {
    "legacy_slot_registry_and_quotas": "legacy_retired_historical",
    "legacy_dedup_allocation": "legacy_retired_historical",
    "legacy_generation_writer": "legacy_operational",          # test-namespace historical regression only
    "revised_generation_pipeline": "target_offline_implemented",
    "transformers_decoding_engine": "target_offline_implemented",
    "legacy_annotation_readiness_report": "legacy_operational",
    "shared_pool_contracts": "target_offline_implemented",
    "role_assignment_contracts": "target_offline_implemented",
    "derived_population_contracts": "target_offline_implemented",
    "collection_attempt_contracts": "target_offline_implemented",
    "reasoning_trace_contract": "target_offline_implemented",
    "historical_claim_contracts": "target_contract_only",
    "capture_and_index_contracts": "target_offline_implemented",
    "retention_contracts": "target_offline_implemented",
    "operation_readiness_registry": "target_offline_implemented",
    "master_pool_engine": "target_offline_implemented",
    "research_role_allocator": "target_offline_implemented",
    "master_pool_inventory": "target_offline_implemented",
    "hf_capture_generation": "target_offline_implemented",      # M4 (tiny random-weight CPU models only)
    "activation_storage": "target_offline_implemented",         # M5 local reference backend; format still open
    "owner_authorization_verification": "target_offline_implemented",   # M8; no production owner identity enrolled
    "integrated_validation_and_audit": "target_offline_implemented",    # M8
}


# -- evidence and authorization -------------------------------------------------------------------------------------


class EvidenceBinding(ContractModel):
    config_sha256: Optional[Sha256Hex] = None
    model_id: Optional[str] = None
    model_revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None
    release_id: Optional[str] = None
    inventory_sha256: Optional[Sha256Hex] = None          # M2: master-pool inventory identity
    verifier_config_sha256: Optional[Sha256Hex] = None    # M2: relationship-verifier fingerprint


def _content_id(kind: str, record: Record, id_field: str) -> str:
    payload = record.model_dump(mode="json", exclude={id_field, "provenance"})
    return artifact_id(kind, {"content": content_digest(payload)})


_COMPUTE_ID = "compute_content_id"


def content_identifier(model: type[Record], data: Mapping[str, Any]) -> str:
    """Identifier a record of ``model`` with ``data`` must carry (validated with every other rule). Records read
    through ``load_record`` never skip the identifier check."""
    id_field, kind = {GateEvidence: ("evidence_id", "gate_evidence"),
                      ExecutionAuthorization: ("authorization_id", "execution_authorization")}[model]
    placeholder = {"evidence_id": "gev_" + "0" * 24, "authorization_id": "xauth_" + "0" * 24}[id_field]
    record = model.model_validate({**data, id_field: placeholder}, context={_COMPUTE_ID: True})
    return _content_id(kind, record, id_field)


@register_record
class GateEvidence(Record):
    schema_name: Literal["gate_evidence"] = "gate_evidence"
    schema_version: Literal[1] = 1

    evidence_id: str = Field(pattern=r"^gev_[0-9a-f]{24}$")
    operation: Operation
    requirement_id: str = Field(min_length=1)
    kind: RequirementKind
    infrastructure_track: InfrastructureTrack
    status: Literal["passed", "failed", "not_run"]
    implementation_version: Optional[str] = None       # code commit the evidence was produced with
    bound: EvidenceBinding = EvidenceBinding()
    procedure: str = Field(min_length=1)
    report_ref: Optional[str] = None
    evidence_date: Optional[date] = None
    measurements: dict[str, float] = {}
    thresholds_applied: dict[str, Optional[float]] = {}
    details: dict[str, JsonValue] = {}
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "GateEvidence":
        if self.kind == "authorization":
            raise ValueError("authorization is an ExecutionAuthorization record, not evidence")
        if self.status == "passed" and (not self.report_ref or self.evidence_date is None):
            raise ValueError("passed evidence needs a dated report reference")
        if self.status == "passed" and any(v is None for v in self.thresholds_applied.values()):
            raise ValueError("evidence cannot pass against an unset threshold")
        spec = OPERATION_GATES[self.operation]
        req = next((r for r in (*spec.requirements, *spec.results) if r.requirement_id == self.requirement_id), None)
        if req is None or req.kind != self.kind:
            raise ValueError(f"{self.operation} has no {self.kind} requirement {self.requirement_id!r}")
        for cmp in req.comparisons:
            m, t = self.measurements.get(cmp.measurement_key), self.thresholds_applied.get(cmp.threshold_key)
            if self.status in ("passed", "failed") and (m is None or t is None):
                raise ValueError(f"{self.requirement_id}: a decided result records {cmp.measurement_key} and the "
                                 f"applied {cmp.threshold_key}")
            if m is not None and t is not None and self.status in ("passed", "failed") and \
                    cmp.satisfied(m, t) != (self.status == "passed"):
                raise ValueError(f"{self.requirement_id}: status {self.status} contradicts {cmp.measurement_key}={m} "
                                 f"vs {cmp.threshold_key}={t} ({cmp.rule})")
        if not (info.context or {}).get(_COMPUTE_ID) and                 self.evidence_id != _content_id("gate_evidence", self, "evidence_id"):
            raise ValueError("evidence_id must be derived from the complete evidence content")
        return self


@register_record
class ExecutionAuthorization(Record):
    schema_name: Literal["execution_authorization"] = "execution_authorization"
    schema_version: Literal[1] = 1

    authorization_id: str = Field(pattern=r"^xauth_[0-9a-f]{24}$")
    operation: Operation
    infrastructure_track: InfrastructureTrack
    authorized_by: str = Field(min_length=1)
    authorized_at: datetime
    scope: str = Field(min_length=1)                   # the specific execution authorized (e.g. "pilot-2k round 1")
    implementation_version: str = Field(min_length=1)
    bound: EvidenceBinding = EvidenceBinding()
    resource_budget_ref: Optional[str] = None
    provenance: RecordProvenance

    @field_validator("authorized_at")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "ExecutionAuthorization":
        if not OPERATION_GATES[self.operation].scientific:
            raise ValueError(f"{self.operation} is an engineering operation; it is not authorized for science")
        if not (info.context or {}).get(_COMPUTE_ID) and                 self.authorization_id != _content_id("execution_authorization", self, "authorization_id"):
            raise ValueError("authorization_id must be derived from the complete authorization content")
        return self


class OperationContext(ContractModel):
    """What is about to run: the bindings every piece of evidence and the authorization must match."""

    operation: Operation
    infrastructure_track: InfrastructureTrack
    implementation_version: Optional[str] = None
    execution_scope: Optional[str] = None
    bound: EvidenceBinding = EvidenceBinding()
    thresholds: dict[str, Optional[float]] = {}        # current approved values; None = unset
    # M8 (D-335): current component identities (:data:`DEPENDENCY_FIELDS`), e.g. precision or prompt template. Every
    # one stated here must also be stated, equal, by the evidence of a requirement that depends on it.
    dependencies: dict[str, str] = {}

    @field_validator("dependencies")
    @classmethod
    def _known(cls, v: dict) -> dict:
        unknown = sorted(set(v) - set(DEPENDENCY_FIELDS))
        if unknown:
            raise ValueError(f"unknown evidence dependencies {unknown}")
        return v


class OperationReadinessReport(ContractModel):
    """Typed evaluation result, bound to its context and the evidence it used. It is an output, never an input:
    prerequisites are re-evaluated from evidence, so a report cannot be supplied to satisfy another gate."""

    operation: Operation
    context: OperationContext
    scientific_operation: bool
    checks: list[dict[str, Any]]
    by_kind: dict[str, Optional[bool]]
    missing_prerequisites: list[str]
    evidence_ids: list[str]
    # M8.1 (D-348): every relied-on record has an intact supporting report of exactly that result
    ready: bool
    # the records alone would suffice (their reports were not, or could not be, verified). Permits nothing.
    structurally_ready: bool = False
    scientifically_ready: bool
    engineering_validated: bool
    # M8: a structural authorization record that matches the context. Informative only.
    authorization_record_matches: bool = False
    # M8: an owner approval verified against a trust configuration (synthetic test trust included).
    authorization_verified: bool = False
    # M8: verified against the PRODUCTION trust configuration, for a scientific plan.
    authorized_for_execution: bool
    # M8 (D-334): outcome of the operation's own run (separate from permission to run it)
    results: list[dict[str, Any]] = []
    result_state: Literal["not_applicable", "not_performed", "passed", "failed", "conflicting", "not_established"] = \
        "not_applicable"
    structural_result_state: Literal["not_applicable", "not_performed", "passed", "failed", "conflicting",
                                     "not_established"] = "not_applicable"
    conflicts: list[dict[str, Any]] = []
    reconciled: list[dict[str, Any]] = []
    blockers: list[str]
    report_sha256: Sha256Hex

    def __getitem__(self, key: str) -> Any:   # mapping-style read access (M1 callers)
        return getattr(self, key)


def _scientific(record) -> bool:
    return record.provenance.namespace == "scientific" and not record.provenance.synthetic


def _admissible(req: RequirementSpec, ev: GateEvidence) -> bool:
    """Real evidence of the kind the requirement asks for. The multi-metric result is produced by technical validation
    itself, so its records are technical and never scientific (P1-P14); a synthetic or test record is neither."""
    if req.component == MULTI_METRIC and req.kind == "empirical_execution":
        return ev.provenance.namespace == "technical" and not ev.provenance.synthetic
    return _scientific(ev)


def numerical_component(context: OperationContext) -> Optional[str]:
    """Which version of the numerical component a context of the validation is about: the historical one only if it
    states that one's tolerance and no policy identity. Other operations have none."""
    if not any(r.component for r in OPERATION_GATES[context.operation].requirements):
        return None
    old = context.thresholds.get("activation_tolerance") is not None and "numerical_policy" not in context.dependencies
    return SCALAR if old else MULTI_METRIC


def scope_problems(claimed: Mapping[str, str], qualified: Mapping[str, str]) -> list[str]:
    """Why a dependent operation would leave what was qualified (Q18): nothing is extrapolated to another environment
    or to a cell that is not in the supported scope."""
    cells, have = (set(filter(None, x.get("qualified_scope", "").split(","))) for x in (claimed, qualified))
    out = [] if cells else ["it states no batch and context cells"]
    if cells - have:
        out.append(f"cells {sorted(cells - have)} are not in the qualified scope")
    a, b = claimed.get("execution_environment"), qualified.get("execution_environment")
    return out + ([] if a is not None and a == b else [f"execution environment {a!r}, qualified {b!r}"])


def _binding_problems(spec: OperationGateSpec, context: OperationContext, bound: EvidenceBinding) -> list[str]:
    out = []
    for field in BINDING_FIELDS:
        want, got = getattr(context.bound, field), getattr(bound, field)
        if field in spec.required_bindings or want is not None:
            if got != want:
                out.append(f"{field} {got!r} != {want!r}")
    return out


# Model identities of an annotation judge and of the subject model are different things: a judge gate's ``model_id``
# never has to equal the subject model of the operations that later depend on the accepted judge.
def _identity_scope(operation: str, field: str) -> str:
    if field in ("model_id", "model_revision", "tokenizer_revision"):
        return "judge" if OPERATION_GATES[operation].family == "annotation_judge" else "subject"
    return "shared"


def transitive_identity_conflicts(context: OperationContext, contexts: Mapping[str, OperationContext]) -> list[str]:
    """M8 (D-336): shared identities that disagree anywhere in the supplied prerequisite closure, including through
    intermediate operations that do not bind them (a corpus release binds no model, its generation run does)."""
    seen: dict[tuple[str, str], dict] = {}
    closure = [context.operation, *sorted(prerequisite_closure(context.operation))]
    for op in closure:
        ctx = context if op == context.operation else contexts.get(op)
        if ctx is None:
            continue
        for f in SHARED_IDENTITY_BINDINGS:
            if f in OPERATION_GATES[op].required_bindings:
                seen.setdefault((_identity_scope(op, f), f), {}).setdefault(getattr(ctx.bound, f), []).append(op)
    out = []
    for (scope, f), values in sorted(seen.items()):
        if len(values) > 1:
            detail = "; ".join(f"{v!r} in {', '.join(ops)}" for v, ops in sorted(values.items(), key=str))
            out.append(f"{scope} {f} differs across the prerequisite chain: {detail}")
    return out


class EvidenceProblem(NamedTuple):
    """One way a record fails to describe the current context. ``differs``: both sides are known and disagree.
    ``unstated``: at least one side is unknown."""

    category: Literal["differs", "unstated"]
    field: str
    previous: Optional[str]                            # what the evidence states
    current: Optional[str]                             # what the context states
    text: str


def evidence_problems(req: RequirementSpec, spec: OperationGateSpec, context: OperationContext,
                      ev: GateEvidence) -> list[EvidenceProblem]:
    """Every way ``ev`` does not describe the current context (empty: it applies, whatever its status). The one
    definition of applicability, for readiness and for the freshness report (M8.1, D-348)."""
    out = []

    def add(field: str, was, now, text: str) -> None:
        out.append(EvidenceProblem("unstated" if was is None or now is None else "differs", field,
                                   None if was is None else str(was), None if now is None else str(now), text))

    if ev.infrastructure_track != context.infrastructure_track:
        add("infrastructure_track", ev.infrastructure_track, context.infrastructure_track,
            f"evidence from {ev.infrastructure_track}")
    if req.kind not in OFFLINE_KINDS and not _admissible(req, ev):
        add("provenance", "test-namespace or synthetic", "scientific",
            "test-namespace or synthetic evidence cannot satisfy a scientific requirement")
    if req.kind in IMPLEMENTATION_BOUND_KINDS and ev.implementation_version != context.implementation_version:
        add("implementation", ev.implementation_version, context.implementation_version,
            f"implementation {ev.implementation_version!r} != {context.implementation_version!r}")
    for f in BINDING_FIELDS:
        was, now = getattr(ev.bound, f), getattr(context.bound, f)
        if (f in spec.required_bindings or now is not None) and was != now:
            add(f, was, now, f"{f} {was!r} != {now!r}")
    for key in req.threshold_keys:
        was, now = ev.thresholds_applied.get(key), context.thresholds.get(key)
        if was != now:
            add(f"threshold {key}", was, now, f"evaluated against {key}={was!r}, current {now!r}")
    stated = stated_dependencies(ev)
    for f in REQUIREMENT_DEPENDENCIES.get(req.requirement_id, ()):
        was, now = stated.get(f), context.dependencies.get(f)
        if was is None and now is None:
            add(f, None, None, f"dependency {f}: stated neither by the evidence nor by the current context")
        elif was != now:
            add(f, was, now, f"dependency {f}: evidence states {was!r}, current {now!r}")
    return out


def _check_requirement(req: RequirementSpec, spec: OperationGateSpec, context: OperationContext,
                       evidence: Sequence[GateEvidence], reconciled: Mapping[str, Any],
                       support: Mapping[str, list[str]]) -> dict[str, Any]:
    """One requirement from EVERY record that names it: the order of the records never matters (M8, D-335).
    ``support`` holds, per passing record, what is wrong with its supporting report (M8.1, D-348)."""
    reasons: list[str] = []
    claimed, failures = [], []
    for ev in evidence:
        if ev.operation != context.operation or ev.requirement_id != req.requirement_id:
            continue
        problems = evidence_problems(req, spec, context, ev)
        why = [p.text for p in problems]
        if ev.status != "passed":
            reasons += [f"status {ev.status}", *why]
            # a failure is dismissed only by a KNOWN difference; an unstated identity does not dismiss it
            if ev.status == "failed" and not any(p.category == "differs" for p in problems):
                failures.append(ev)
        elif why:
            reasons += why
        else:
            claimed.append(ev)
            reasons += [f"{ev.evidence_id}: {x}" for x in support[ev.evidence_id]]
    claimed = sorted({e.evidence_id: e for e in claimed}.values(), key=lambda e: e.evidence_id)
    passes = [e for e in claimed if not support[e.evidence_id]]
    failures = sorted({e.evidence_id: e for e in failures}.values(), key=lambda e: e.evidence_id)

    def unsettled(relied: set) -> list:
        # a reconciliation counts only if the evidence it relies on is one of the usable passing records
        return [e for e in failures if e.evidence_id not in reconciled
                or reconciled[e.evidence_id].relied_on_evidence_id not in relied]

    pass_ids = {e.evidence_id for e in passes}
    open_failures = unsettled(pass_ids)
    settled = {e.evidence_id: reconciled[e.evidence_id] for e in failures if e not in open_failures}
    unset = [k for k in req.threshold_keys if context.thresholds.get(k) is None]
    ok = bool(passes) and not open_failures and not unset
    structural_open = unsettled({e.evidence_id for e in claimed})
    structural = bool(claimed) and not structural_open and not unset
    if passes and open_failures:
        reasons = [f"unresolved conflicting evidence: {len(open_failures)} applicable failure(s) "
                   f"{[e.evidence_id for e in open_failures]} against {len(passes)} passing record(s); a newer or "
                   "additional pass never erases a failure (owner reconciliation required)"]
    if unset:
        reasons = reasons + [f"thresholds unset: {unset}"]
    if not ok and not reasons:
        reasons = ["no evidence"]
    state = "passed" if ok else "conflicting" if passes and open_failures else "failed" if open_failures else \
        "not_performed" if reasons == ["no evidence"] else "not_established"
    structural_state = "passed" if structural else "conflicting" if claimed and structural_open else \
        "not_established" if claimed else state
    return {"requirement_id": req.requirement_id, "kind": req.kind, "passed": ok, "reasons": [] if ok else reasons,
            "structural": structural, "structural_state": structural_state,
            "state": state, "used": [passes[0].evidence_id] if ok else [],
            "conflicts": [{"requirement_id": req.requirement_id, "failed": [e.evidence_id for e in open_failures],
                           "passed": sorted(pass_ids)}] if passes and open_failures else [],
            "reconciled": [{"requirement_id": req.requirement_id, "failed": k, "reconciliation_id":
                            v.reconciliation_id, "relied_on": v.relied_on_evidence_id} for k, v in settled.items()]}


def _check_record_identities(records: Sequence[Record], kind: str, id_field: str) -> None:
    """A record altered after validation (e.g. by a copy that skips validation) is refused, never evaluated."""
    for r in records:
        if getattr(r, id_field) != _content_id(kind, r, id_field):
            raise ValueError(f"{getattr(r, id_field)}: content was modified after the record was created (its "
                             "identifier no longer matches); modified evidence is never evaluated")


def evaluate_operation(context: OperationContext, evidence: Sequence[GateEvidence] = (),
                       authorizations: Sequence[ExecutionAuthorization] = (),
                       prerequisite_contexts: Optional[Mapping[str, OperationContext]] = None, *,
                       approvals: Sequence[Any] = (), reconciliations: Sequence[Any] = (), trust: Any = None,
                       now: Optional[datetime] = None, artifact_root: Optional[Path] = None,
                       qualifications: Sequence[Any] = ()) -> OperationReadinessReport:
    """Readiness of one operation from its own requirements and its declared prerequisites, which are re-evaluated
    from the same evidence under their own contexts.

    ``approvals`` (:class:`~selfcorr.contracts.execution_plan.SignedApproval`) and ``reconciliations``
    (:class:`~selfcorr.contracts.execution_plan.SignedReconciliation`) are owner-signed documents; both are verified
    HERE against ``trust`` (a :class:`~selfcorr.authorization.trust.TrustConfiguration`). Without a trust
    configuration neither has any effect: the caller's word that something was verified is never accepted.

    ``artifact_root`` (M8.1) is where the reports the evidence refers to are kept. Every report is read here; without
    it no evidence is verified and only ``structurally_ready`` can be true.

    ``qualifications`` (TV-I2.3) are live :class:`~selfcorr.validation.technical.qualification.QualificationSource`
    objects. A multi-metric record counts only if one of them derives its verdict again HERE."""
    if not isinstance(context, OperationContext):
        raise TypeError("context must be an OperationContext")
    for e in evidence:
        if not isinstance(e, GateEvidence):
            raise TypeError(f"evidence must be GateEvidence records, got {type(e).__name__} (legacy release metadata "
                            "or readiness dictionaries are not evidence)")
    for a in authorizations:
        if not isinstance(a, ExecutionAuthorization):
            raise TypeError("authorizations must be ExecutionAuthorization records")
    contexts = dict(prerequisite_contexts or {})
    for op, ctx in contexts.items():
        if not isinstance(ctx, OperationContext) or ctx.operation != op:
            raise TypeError(f"prerequisite {op!r} needs a typed OperationContext for that operation; readiness "
                            "dictionaries or reports are not accepted")
    _check_record_identities(evidence, "gate_evidence", "evidence_id")
    _check_record_identities(authorizations, "execution_authorization", "authorization_id")
    settled: dict[str, Any] = {}
    equivalences: list[Any] = []
    refused: list[str] = []
    if reconciliations:
        from ..authorization.verify import verified_reconciliations

        settled, equivalences, refused = verified_reconciliations(reconciliations, trust, evidence, now=now)
    support = {e.evidence_id: record_problems(e, artifact_root, qualifications=qualifications,
                                              decisions=reconciliations, trust=trust, now=now)
               for e in evidence if e.status == "passed"}
    return _evaluate(context, evidence, authorizations, contexts, settled, equivalences, support, approvals, trust,
                     now, refused)


def record_problems(ev: GateEvidence, artifact_root: Optional[Path], *, qualifications: Sequence[Any] = (),
                    decisions: Sequence[Any] = (), trust: Any = None, now: Optional[datetime] = None) -> list[str]:
    """What is wrong with the support of a passing record: its report and, for the multi-metric component, the decision
    and the live evidence behind it. The one definition for readiness and freshness."""
    out = support_problems(ev, artifact_root)
    if ev.requirement_id in ("multi_metric_criteria", "multi_metric_numerics"):
        from ..validation.technical.qualification import gate_problems

        out = [*out, *gate_problems(ev, qualifications, decisions, trust, now=now)]
    return out


def _evaluate(context, evidence, authorizations, contexts, settled, equivalences, support, approvals=(), trust=None,
              now=None, refused=(), top: bool = True) -> OperationReadinessReport:
    spec = OPERATION_GATES[context.operation]
    legacy = context.infrastructure_track == "legacy_slot_architecture"
    blockers: list[str] = []
    missing_bindings = [f for f in spec.required_bindings if getattr(context.bound, f) is None]
    if missing_bindings:
        blockers.append(f"required operation bindings unset: {missing_bindings}")
    if context.implementation_version is None:
        blockers.append("implementation version unset")
    version = numerical_component(context)
    checks = [_check_requirement(r, spec, context, evidence, settled, support) for r in spec.requirements
              if r.kind != "authorization" and r.component in (None, version)]
    results = [_check_requirement(r, spec, context, evidence, settled, support) for r in spec.results
               if r.component in (None, version)]
    missing_prereqs = []
    unmet_structurally = []                            # prerequisites that not even the records alone satisfy
    for p in spec.prerequisites:
        pctx = contexts.get(p)
        if pctx is None:
            missing_prereqs.append(p)
            unmet_structurally.append(p)
            blockers.append(f"prerequisite {p}: no typed context supplied")
            continue
        shared = [f for f in SHARED_IDENTITY_BINDINGS if f in spec.required_bindings
                  and f in OPERATION_GATES[p].required_bindings]
        mismatch = [f for f in shared if getattr(pctx.bound, f) != getattr(context.bound, f)]
        if pctx.infrastructure_track != context.infrastructure_track:
            mismatch.append("infrastructure_track")
        if mismatch:
            missing_prereqs.append(p)
            unmet_structurally.append(p)
            blockers.append(f"prerequisite {p} evaluated in a different context ({mismatch})")
            continue
        if pctx.implementation_version != context.implementation_version and not any(
                e.operation == p and e.from_implementation == pctx.implementation_version
                and e.to_implementation == context.implementation_version for e in equivalences):
            missing_prereqs.append(p)
            unmet_structurally.append(p)
            blockers.append(f"prerequisite {p} was established with implementation {pctx.implementation_version!r}, "
                            f"current {context.implementation_version!r}: evidence is not transferred without a "
                            "verified equivalence decision")
            continue
        component = numerical_component(pctx)
        beyond = scope_problems(context.dependencies, pctx.dependencies) if component == MULTI_METRIC else [
            "it was judged by one maximum difference; such a historical outcome keeps its meaning and establishes no "
            "multi-metric qualification"] if component == SCALAR else []
        if beyond:
            missing_prereqs.append(p)
            unmet_structurally.append(p)
            blockers.append(f"prerequisite {p}: {'; '.join(beyond)}")
            continue
        rep = _evaluate(pctx, evidence, authorizations, contexts, settled, equivalences, support, top=False)
        if not rep.structurally_ready or rep.structural_result_state not in ("not_applicable", "passed"):
            unmet_structurally.append(p)
        if not rep.ready:
            missing_prereqs.append(p)
            blockers.append(f"prerequisite {p} not ready")
            blockers += [b for b in rep.blockers if "supporting report" in b and b not in blockers]
        elif rep.result_state not in ("not_applicable", "passed"):
            missing_prereqs.append(p)
            why = "; ".join(f"{c['requirement_id']}: {'; '.join(c['reasons'])}" for c in rep.results
                            if not c["passed"])
            blockers.append(f"prerequisite {p} may be run but its result is {rep.result_state} ({why})")
    identity = transitive_identity_conflicts(context, contexts) if top else []
    blockers += identity
    by_kind: dict[str, Optional[bool]] = {}
    for kind in ("methodological_approval", "implementation", "offline_regression", "pretrained_validation",
                 "empirical_execution", "human_validation", "scientific_readiness"):
        sel = [c for c in checks if c["kind"] == kind]
        by_kind[kind] = None if not sel else all(c["passed"] for c in sel)
    blockers = [f"{c['requirement_id']}: {'; '.join(c['reasons'])}" for c in checks if not c["passed"]] + blockers
    if legacy and spec.scientific:
        blockers.append("legacy slot architecture is not approved for revised scientific production (D-158)")
    stated = not missing_bindings and not identity and context.implementation_version is not None and \
        not (legacy and spec.scientific)
    ready = all(c["passed"] for c in checks) and not missing_prereqs and stated
    structurally_ready = all(c["structural"] for c in checks) and not unmet_structurally and stated
    structural = verified = authorized = False
    if spec.scientific and ready:
        structural = any(
            a.operation == context.operation and a.infrastructure_track == context.infrastructure_track and
            _scientific(a) and not _binding_problems(spec, context, a.bound) and
            a.implementation_version == context.implementation_version and
            context.execution_scope is not None and a.scope == context.execution_scope for a in authorizations)
        why_not: list[str] = []
        if approvals:
            from ..authorization.verify import verify_for_context

            verified, authorized, why_not = verify_for_context(approvals, trust, context, now=now)
        if not authorized and top:
            if structural and not verified:
                blockers.append("a structural authorization record matches, but it is not proof of owner consent: a "
                                "signed owner approval verified against the production trust configuration is "
                                "required")
            elif not structural and not verified:
                blockers.append("no matching explicit execution authorization (operation, track, scope, bindings, "
                                "implementation)")
            blockers += why_not
    def outcome(key: str) -> str:
        states = [c[key] for c in results]
        return "not_applicable" if not states else "passed" if all(x == "passed" for x in states) else next(
            x for x in ("conflicting", "failed", "not_established", "not_performed") if x in states)

    result_state = outcome("state")
    blockers += [f"reconciliation refused: {x}" for x in refused]
    both = [*checks, *results]
    keep = ("requirement_id", "kind", "passed", "reasons")
    body = {"operation": context.operation, "context": context, "scientific_operation": spec.scientific,
            "checks": [{k: c[k] for k in keep} for c in checks], "by_kind": by_kind,
            "missing_prerequisites": missing_prereqs, "evidence_ids": [x for c in both for x in c["used"]],
            "ready": ready, "structurally_ready": structurally_ready, "scientifically_ready": ready and spec.scientific,
            "engineering_validated": ready and not spec.scientific, "authorization_record_matches": structural,
            "authorization_verified": verified, "authorized_for_execution": authorized,
            "results": [{**{k: c[k] for k in keep}, "state": c["state"]} for c in results],
            "result_state": result_state, "structural_result_state": outcome("structural_state"),
            "conflicts": [x for c in both for x in c["conflicts"]],
            "reconciled": [x for c in both for x in c["reconciled"]], "blockers": blockers}
    digest = content_digest({**body, "context": context.model_dump(mode="json")})
    return OperationReadinessReport(**body, report_sha256=digest)
