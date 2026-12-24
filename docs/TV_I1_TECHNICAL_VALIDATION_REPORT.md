# TV-I1 Technical Validation: Offline Preparation Report

> Reviewed 2026-12-22. `docs/TV_I1_1_CORRECTIVE_REVIEW_REPORT.md` corrects this increment and takes precedence: sections 3
> to 5 below are the historical TV-I1 figures, and their reference totals were too low. Only test names in section 6 were
> updated here.

Phase TV-0 (preparation). Date: 2026-12-22. Implements the owner-approved design decisions TV-D1 to TV-D8 (with the
revised TV-D7 and the H13 clarification) as far as they can be prepared offline.

**OFFLINE / SYNTHETIC. Validation levels 2-5 unestablished. Scientific execution NO-GO.** Independent review pending.
No pretrained file, tokenizer, GPU, network connection, signature or payment was used. This report assigns no decision
numbers; where a TV decision needs an entry in `docs/RESEARCH_DECISIONS.md`, the owner makes it.

## 1. Gap assessment

| Needed | Already there and reused | Added |
|---|---|---|
| Generation, removal, extension | `generation.engine.DecodingSession`, `generation.sampling` | nothing |
| Capture, storage, read-back | `activations.capture`, `activations.store` | nothing |
| Frozen technical prompts | `SeedPolicy`, `SamplingParams` | `configs/validation/tv_technical_fixture_v1.yaml`, `technical.fixture` |
| Independent oracle | temporary hooks inside single tests | `technical.reference` |
| Numerical limits and zones | one maximum-difference comparison in a gate | `technical.numerics` |
| Case plan, coverage, resources | `validation.preflight.Estimate`, `encoded_rows_bound`, seven limit dimensions | `technical.plan` |
| Evidence states, verdict | `GateEvidence`, `SubCheck`, `readiness_overview` | `technical.evidence` |
| Offline demonstration | M4 and M5 test support, network guard | `testing.tv_fixtures`, `scripts/tv_offline_validation.py` |

`technical` stands for `src/selfcorr/validation/technical/`. No existing source file was changed.

## 2. Reproduce

    python scripts/tv_offline_validation.py --out <new directory outside the repository>

It writes `plan.json`, `coverage.json`, `coverage.md`, `resources.json`, `resources.txt`, `evidence_summary.json` and
`evidence_summary.md`. It refuses a directory that exists or lies inside the repository, and refuses to run unless the
Hub is offline, outbound connections are blocked and GPUs are hidden.

Digests: fixture `0744c30ce35dbed6…`, limits `fe8533b5dd872cc3…`, plan `b7bb2d0e9e4d03c9…`.

## 3. What the plan contains (calculated)

| Quantity | Value |
|---|---|
| Prompts; capped emissions of one natural suite; processed at most | 32; 99,456; 99,424 |
| Cases: required, target, optional, separately scoped | 272, 30, 39, 1 (342 in total) |
| Runs of required and target cases, with warm-ups and repetitions | 440 |
| Generated tokens, sampled and controlled, of a 1,000,000 ceiling | 179,398 |
| Reference tokens; reference forwards (separate) | 1,407,774; 587 |
| Prompt tokens, upper bound | 1,653,042 |
| Durable storage, worst case, without metadata, of 500 GiB | 60,182,716,160 bytes |
| Optional cases in addition | 49,152 tokens; 5,904,793,600 bytes |
| GPU seconds, money, metadata bytes, real prompt lengths | unknown; admission blocked |

One BF16 layer row is 8,192 bytes and one 32-layer position 262,144 bytes. Prompt bounds count UTF-8 bytes and are not
token lengths. Nothing is shortened to fit a ceiling; an exceeded ceiling is reported and blocks admission.

Choices made here that the brief left open, for review: 128 controlled decode steps per batch cell and 64 per padding,
removal or extension case; repetitions only for the 12 required cells and the profiles; controlled activations of batch
cells are compared in memory and not stored; each controlled group runs once in calibration and once in qualification;
storage cases reuse one 2,048-token calibration trace.

## 4. Offline demonstration (measured on a CPU fixture)

A random-weight four-layer model, FP32, ran three unequal prompts in one batch. The middle row ended after 3 tokens and
was removed; the others continued past their standard boundary to the cap of 14.

| Check | Result |
|---|---|
| Assigned, emitted, processed tokens | 42, 31, 28 |
| Coordinates verified bitwise through a new store handle | 112 of 112 |
| Final token of each sequence | emitted, no activation |
| Sampler replay | 31 of 31 draws |
| Cached against cache-free prefixes | 112 layer comparisons; worst relative L2 2.8e-07, peak 8.3e-07 |
| Injected errors | 9 of 9 detected |

A second run in BF16 verifies the same bitwise properties. These numbers test the checking code. They do not indicate
what the subject model will show, and they do not support the provisional limits.

The middle row ends early because the fixture picks its end-of-sequence id. No planned natural case does this.

## 5. Findings, gaps and owner decisions

| | Finding | Effect | Decision needed |
|---|---|---|---|
| G1 | The gate `execution_configuration_validation` judges one number, `max_abs_activation_difference` against `activation_tolerance`. TV-D4 uses relative L2, cosine, normalized peak and probability TV. | A TV-D4 pass cannot be expressed by that gate. Gate unchanged; TV-4 qualification stays blocked. | How the gate should state the TV-D4 criteria |
| G2 | The engine accepts offline fixtures only and at most 4,096 new tokens; the suite needs 32,768. | No real case can run. | A gated runner and its limit, as a later increment |
| G3 | No contract field marks a future real trace as technical-only. The fixture says so, and collection accepts pool questions only. | Exclusion is structural, not recorded on the trace. | Whether to add a purpose marker before TV-1 |
| G4 | The near-zero reference-norm rule is open. A zero norm is undefined and never passes; a small norm is reported. | Visible, not decided. | The limit, before TV-3 results |
| G5 | No reviewed CUDA environment, model file hashes, owner identity, price or throughput. | Admission blocked. | Provisioning scope for TV-1 |
| G6 | Metadata bytes have no allowance. | Storage total not established. | An allowance or a measured bound |

## 6. Traceability of the 148 conditions

Status: *offline*: the rule or mechanism is implemented and tested on fixtures; *partial*: mechanism tested offline, real
measurement still planned; *planned*: in the plan only; *conditional*: applies only if a later condition or approval
occurs; *gap*: named above. No status is a result about the subject model.
Counts: 63 offline, 47 partial, 26 planned, 11 conditional, 1 gap.

| ID | Status | Condition and evidence |
|---|---|---|
| D1.1 | planned | one pinned subject, one environment: plan names one subject; files and environment unobserved |
| D1.2 | partial | input, capture, execution, feasibility gates; smoke first: phases in `test_tv_fixture_plan.py::test_phases_partitions_and_dependencies`; feasibility needs the real run |
| D1.3 | partial | layers 0-31, raw last block: `test_m4_capture_runtime.py::test_32_layer_fixture_captures_every_block_and_raw_final_output_before_final_norm`; subject planned |
| D1.4 | partial | same-forward and storage bits: `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate`, `test_tv_offline_run.py::test_native_bf16_bits_survive_capture_storage_and_read_back` |
| D1.5 | offline | limits fixed before measurements: `src/selfcorr/validation/technical/numerics.py`, digest bound into the plan, `test_tv_fixture_plan.py::test_the_plan_is_deterministic_and_bound_to_fixture_and_criteria` |
| D1.6 | offline | technical prompts apart from scientific questions: separate fixture; only pool questions reach collection, `test_m8_workflow_a.py::test_questions_reach_generation_only_through_release_groups_and_roles` |
| D1.7 | planned | resources beside correctness: matched inference and capture profiles in the plan; nothing measured |
| D1.8 | offline | claims limited to achieved coverage: `test_tv_corrections.py::test_cells_are_derived_from_their_own_evidence` |
| D1.9 | partial | failures kept and investigated: `test_m8_freshness_and_release.py::test_a_signed_reconciliation_unblocks_and_keeps_the_history`; no real failure exists yet |
| D1.10 | offline | independent of accuracy, correction rate, probes: no such input exists in `src/selfcorr/validation/technical/evidence.py` |
| R1 | partial | validation-owned hooks on every block: `ForwardRecorder`, `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate` (4 layers); 32 real layers planned |
| R2 | partial | every captured coordinate bitwise: `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate`, `test_tv_offline_run.py::test_native_bf16_bits_survive_capture_storage_and_read_back` |
| R3 | offline | own reconstruction of positions, rows, cache: `test_tv_reference.py::test_the_oracle_by_hand`, `test_tv_offline_run.py::test_wrong_execution_records_are_detected` |
| R4 | partial | built-in hidden states: `test_tv_reference.py::test_hidden_states_never_replace_the_raw_last_block`; ten real cases planned |
| R5 | partial | raw final RMSNorm input: `test_tv_reference.py::test_hidden_states_never_replace_the_raw_last_block`, `test_tv_offline_run.py::test_every_injected_error_is_detected` |
| R6 | partial | cache-free prefixes from original ids: `test_tv_offline_run.py::test_cache_free_prefixes_and_a_first_divergence` |
| R7 | partial | `generate()` as reference only: `test_m3_generation.py::test_engine_matches_hf_generate_token_for_token_at_batch_size_one`; four smoke cases planned |
| R8 | partial | logits, transforms, RNG, trajectory apart: `test_tv_numerics.py::test_distribution_metrics_by_hand`, `test_tv_offline_run.py::test_cache_free_prefixes_and_a_first_divergence` |
| R9 | partial | capture does not interfere: `test_m4_capture_runtime.py::test_capture_is_an_observational_no_op`; matched smoke controls planned |
| R10 | offline | validator sensitivity: `test_tv_offline_run.py::test_every_injected_error_is_detected`, `test_tv_offline_run.py::test_wrong_execution_records_are_detected` |
| R11 | offline | expectations independent of production logic: `src/selfcorr/validation/technical/reference.py` imports no capture, alignment or storage code, `test_tv_reference.py::test_the_oracle_shares_no_code_with_production_capture_or_storage` |
| R12 | offline | reference states never originals: `test_tv_reference.py::test_references_run_on_offline_fixtures_only`, `test_m4_capture_collection.py::test_fixture_captures_never_claim_a_scientific_corpus` |
| C1 | offline | authored questions: `configs/validation/tv_technical_fixture_v1.yaml`, `test_tv_fixture_plan.py::test_long_inputs_are_deterministic_and_the_text_is_raw` |
| C2 | offline | frozen content: `test_tv_fixture_plan.py::test_a_changed_manifest_is_refused` |
| C3 | offline | 32 prompts, eight categories: `test_tv_fixture_plan.py::test_the_suite_has_32_prompts_and_99456_capped_emissions` |
| C4 | partial | caps to 32,768: counts in `test_tv_fixture_plan.py::test_the_suite_has_32_prompts_and_99456_capped_emissions`; the engine's offline limit is 4,096 (gap G2) |
| C5 | partial | short, medium, long inputs: repeatable construction exists; real token lengths unverified |
| C6 | offline | natural and controlled kept apart: evidence type of each case, `test_tv_fixture_plan.py::test_every_approved_item_is_planned_and_a_removed_case_shows_as_missing` |
| C7 | offline | natural end-of-sequence never suppressed: the plan has no such setting; only the miniature run controls it |
| C8 | partial | every coordinate, 32 layers: `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate`; real run planned |
| C9 | partial | dense capture and intended configuration apart: two separate case groups; `test_m4_capture_runtime.py::test_fixed_interval_selection_and_unselected_versus_missing` |
| C10 | planned | four smoke, four short, two medium hidden-state cases: `test_tv_fixture_plan.py::test_natural_suite_counts_and_matrix_sizes` |
| C11 | offline | checkpoint rule: `test_tv_reference.py::test_checkpoint_rule` |
| C12 | partial | sixteen edge cases, evidence types distinguished: `test_tv_fixture_plan.py::test_every_approved_item_is_planned_and_a_removed_case_shows_as_missing`; five have no offline test named in the coverage table |
| C13 | offline | planned against achieved coverage: `test_tv_fixture_plan.py::test_every_approved_item_is_planned_and_a_removed_case_shows_as_missing`, `test_tv_corrections.py::test_cells_are_derived_from_their_own_evidence` |
| C14 | partial | technical traces never scientific: manifest field and pool-only collection; no purpose marker on a future trace (gap G3) |
| N1 | planned | BF16 candidate: checkpoint and hardware unverified |
| N2 | partial | no silent casts: `test_tv_numerics.py::test_comparison_in_fp64_keeps_native_bits_apart` |
| N3 | partial | exact native bits: `test_tv_offline_run.py::test_native_bf16_bits_survive_capture_storage_and_read_back`, `test_m5_storage_format.py::test_bf16_bits_are_not_converted_through_float32` |
| N4 | offline | FP64 metrics: `test_tv_numerics.py::test_metrics_by_hand_and_independent_gates` |
| N5 | offline | integrity, numerical, behavioural apart: `test_tv_numerics.py::test_first_divergence_ends_the_comparable_prefix_and_keeps_the_generator_context` |
| N6 | offline | zero exact mismatches: `test_tv_offline_run.py::test_every_injected_error_is_detected` |
| N7 | offline | relative L2: `test_tv_numerics.py::test_error_limits_at_and_on_both_sides` |
| N8 | offline | cosine and peak gated on their own: `test_tv_numerics.py::test_cosine_limits_at_and_on_both_sides`, `test_tv_numerics.py::test_metrics_by_hand_and_independent_gates` |
| N9 | offline | max error, RMSE, norm drift: `test_tv_numerics.py::test_metrics_by_hand_and_independent_gates` |
| N10 | offline | three zones: `test_tv_numerics.py::test_error_limits_at_and_on_both_sides`; suitability for the subject is unmeasured |
| N11 | offline | TV limits, JSD, logit diagnostics: `test_tv_numerics.py::test_error_limits_at_and_on_both_sides`, `test_tv_numerics.py::test_distribution_metrics_by_hand` |
| N12 | offline | 8 calibration, 24 qualification: `test_tv_fixture_plan.py::test_the_suite_has_32_prompts_and_99456_capped_emissions`, `test_tv_fixture_plan.py::test_qualification_results_stay_sealed_until_calibration_closes_under_frozen_criteria` |
| N13 | offline | criteria frozen before results: `test_tv_fixture_plan.py::test_qualification_results_stay_sealed_until_calibration_closes_under_frozen_criteria` |
| N14 | partial | aligned sampler is deterministic: `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate`, `test_m3_generation.py::test_per_question_rng_makes_sampling_independent_of_batch_composition` |
| N15 | offline | first divergence kept: `test_tv_numerics.py::test_first_divergence_ends_the_comparable_prefix_and_keeps_the_generator_context` |
| N16 | offline | distributions and single violations: `test_tv_numerics.py::test_averages_never_hide_a_violation` |
| N17 | offline | block on failure or missing evidence: `test_tv_corrections.py::test_a_passing_check_never_covers_for_another_mandatory_one` |
| N18 | conditional | probe sensitivity belongs to Stage 7: nothing here fits a probe |
| B1 | offline | thin loop, DynamicCache, left padding, row removal: unchanged engine, `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate` |
| B2 | conditional | continuous batching and other engines deferred: none added |
| B3 | planned | batch 1 reference: solo cases in every group |
| B4 | planned | batch and context matrix: 28 cells, `test_tv_fixture_plan.py::test_natural_suite_counts_and_matrix_sizes` |
| B5 | planned | 1, 2, 4, 8 first; 16 and 32 optional: `test_tv_fixture_plan.py::test_natural_suite_counts_and_matrix_sizes` |
| B6 | offline | claims limited to supported cells: `test_tv_corrections.py::test_cells_are_derived_from_their_own_evidence` |
| B7 | partial | eight padding cases: all planned; unequal lengths run in `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate` |
| B8 | partial | cache-free and solo references: `test_tv_offline_run.py::test_cache_free_prefixes_and_a_first_divergence`; solo runs planned |
| B9 | partial | cache rows exact across compaction: `test_tv_offline_run.py::test_wrong_execution_records_are_detected` |
| B10 | partial | twelve removal cases: all planned; middle row run in `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate` |
| B11 | partial | identity, RNG, masks, positions, cache: `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate`, `test_tv_reference.py::test_identical_prompts_keep_their_own_identity` |
| B12 | partial | live extension against uninterrupted: `test_m3_generation.py::test_live_continuation_resumes_cache_and_rng`; real pair planned |
| B13 | planned | SDPA, bounded eager diagnostics: two eager cases |
| B14 | planned | backend and kernel evidence: offline summary records backend and precision only |
| B15 | conditional | FlashAttention deferred: none added |
| B16 | planned | universal pilot batch size: decided after TV-3; open |
| B17 | offline | order independent of outcomes: `test_m8_integrated.py::test_reservoir_is_independent_of_outcomes_and_batching` |
| B18 | planned | four separate profiles: inference, capture, durable storage, full validation, `test_tv_fixture_plan.py::test_every_approved_item_is_planned_and_a_removed_case_shows_as_missing` |
| B19 | planned | one warm-up, three repetitions: `test_tv_fixture_plan.py::test_phases_partitions_and_dependencies` |
| B20 | partial | no silent fallback or reseeding: `test_m8_authorization.py::test_only_the_owner_reconciles_a_failure_and_history_stays_visible`; out-of-memory fails the cell, `test_tv_fixture_plan.py::test_occupancy_zones` |
| S1 | partial | every processed position on the technical path: `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate` |
| S2 | offline | capture, selection, retention apart: `test_m7_consumers.py::test_boundary_window_uses_the_traces_own_sparse_boundaries`, `test_m8_integrated.py::test_retention_obligations_are_part_of_the_chain` |
| S3 | partial | selected prefill states: `test_m4_capture_runtime.py::test_prompt_capture_is_optional_scoped_and_excludes_padding`; four real cases planned |
| S4 | offline | fixed-interval fixture only: `test_m4_capture_runtime.py::test_fixed_interval_selection_and_unselected_versus_missing` |
| S5 | offline | lossless primary storage: `test_m5_storage_format.py::test_lossy_or_converting_encodings_are_refused` |
| S6 | partial | four codecs on the same bytes: `test_m5_storage_format.py::test_bitwise_round_trip_every_dtype_codec_and_distribution`; technical payload planned |
| S7 | partial | synchronous reference, bounded asynchronous candidate: `test_m5_capture_storage.py::test_storage_backed_capture_is_bitwise_the_reference` |
| S8 | partial | completion, ownership, bounds, backpressure: `test_m5_transfer_writer.py::test_async_queue_is_bounded_and_cancel_records_every_job`; a real GPU transfer does not exist |
| S9 | partial | modes A and C, B diagnostic: `test_m5p1_sync_experiments.py::test_grouped_modes_store_the_identical_logical_corpus`; six writer cases planned |
| S10 | planned | 256 KiB blocks, 64 KiB and 1 MiB optional: plan cases |
| S11 | partial | end-to-end bits: `test_tv_offline_run.py::test_native_bf16_bits_survive_capture_storage_and_read_back`, `test_tv_offline_run.py::test_every_injected_error_is_detected` |
| S12 | partial | complete coverage in clean runs: `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate` |
| S13 | partial | reopen in a fresh process, repack, copy: new store handle in `test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate`; `test_m5_copy_backup.py::test_verified_copy_keeps_logical_identity`; target planned |
| S14 | partial | six retrieval workloads: all planned; `test_m7_alignment_retrieval.py::test_single_and_multi_layer_values_equal_independent_hooks_at_exact_offsets` |
| S15 | planned | read amplification, throughput, memory: nothing measured on a target |
| S16 | partial | fourteen recovery scenarios: each maps to an existing fixture test in the coverage table, checked by `test_tv_fixture_plan.py::test_offline_evidence_names_existing_tests` |
| S17 | planned | file-system capabilities on the target: hard-link publication verified by operation there; OS crash and power loss stay unestablished |
| S18 | offline | valid generation kept after isolated capture failure: `test_m4_capture_collection.py::test_isolated_capture_failure_generation_is_accepted_and_never_regenerated` |
| S19 | offline | capture, storage, availability apart: `test_m5_storage_edges.py::test_availability_is_a_current_assessment_that_goes_stale` |
| S20 | offline | retention union and backup: `test_m8_integrated.py::test_retention_obligations_are_part_of_the_chain`, `test_m5_copy_backup.py::test_release_is_refused_without_authorization_or_for_the_last_copy` |
| S21 | partial | storage bounds: `test_tv_fixture_plan.py::test_codec_cases_are_charged_their_worst_case`; metadata unknown |
| S22 | planned | throughput, occupancy, duration in the cost model: unknown and listed as such, `test_tv_fixture_plan.py::test_reconciliation_counts_everything_and_never_guesses` |
| H1 | planned | minimise total research time: decided from TV-3 profiles |
| H2 | planned | one H200 SXM: nothing provisioned |
| H3 | conditional | B300 or B200 comparison: one separately scoped case, outside every total |
| H4 | conditional | H100 and A100 fallbacks: own qualification |
| H5 | planned | single GPU: the plan has no multi-GPU case |
| H6 | planned | precision rules unchanged on any hardware: same limits digest |
| H7 | gap | reviewed CUDA environment: not yet defined (gap G5) |
| H8 | planned | actual GPU, driver, kernels: first verification case |
| H9 | planned | host target 16+ vCPU, 128+ GiB: to be stated in the provisioning request |
| H10 | partial | occupancy zones: `test_tv_fixture_plan.py::test_occupancy_zones`; host memory judged apart; no peak measured |
| H11 | partial | 500 GiB local NVMe: known bound 60.2 GB, metadata unknown, `test_tv_fixture_plan.py::test_reconciliation_counts_everything_and_never_guesses` |
| H12 | planned | capture overhead apart from disk: matched profiles without a writer |
| H13 | offline | inference first, then synchronous capture; no asynchronous build: `test_tv_fixture_plan.py::test_asynchronous_transfer_is_undecided_without_matched_measurements` |
| H14 | planned | separate stage profiles: four profiles; hashing and compression from storage cases |
| H15 | conditional | codec by total time: after measurement |
| H16 | offline | references scheduled apart: own cases with own counts, `test_tv_fixture_plan.py::test_phases_partitions_and_dependencies` |
| H17 | offline | 1,000,000 token ceiling: 179,398 bounded; references counted apart, `test_tv_fixture_plan.py::test_reconciliation_counts_everything_and_never_guesses` |
| H18 | planned | 20 H200 hours: GPU time unknown, admission blocked |
| H19 | planned | USD 150: cost unknown, admission blocked |
| H20 | partial | seven dimensions: `test_tv_fixture_plan.py::test_reconciliation_counts_everything_and_never_guesses`; two stay unknown |
| H21 | conditional | 20 % rule for hardware migration: not used by the transfer decision |
| H22 | conditional | independent replicas: future work |
| H23 | conditional | multi-worker coordination: needs its own approval |
| H24 | offline | capture, temporary, retained, cumulative storage apart: resource notes, `test_tv_fixture_plan.py::test_reconciliation_counts_everything_and_never_guesses` |
| H25 | conditional | annotation backlog in later scheduling: Stage 7 planning |
| H26 | offline | validation, pilot, production authorized apart: `test_m8_authorization.py::test_an_approval_covers_only_what_it_names` |
| V1 | offline | bounded phases with checkpoints: `test_tv_fixture_plan.py::test_phases_partitions_and_dependencies` |
| V2 | offline | existing gates reused: `test_tv_offline_run.py::test_synthetic_evidence_never_satisfies_a_scientific_gate` |
| V3 | offline | permission, execution, evidence, readiness apart: `test_m8_readiness.py::test_a_validation_run_never_needs_its_own_result_but_every_dependent_does` |
| V4 | offline | owner review before qualification: `test_tv_fixture_plan.py::test_phases_partitions_and_dependencies`, `test_tv_fixture_plan.py::test_qualification_results_stay_sealed_until_calibration_closes_under_frozen_criteria` |
| V5 | offline | twelve categories, four severities: `test_tv_offline_run.py::test_incident_categories_and_the_blocking_rule` |
| V6 | partial | critical failure stops work: `test_m8_readiness.py::test_an_unresolved_failure_blocks_whatever_the_order`; no live runner exists |
| V7 | partial | unaffected work inside valid authority: `test_m8_freshness_and_release.py::test_each_component_change_reaches_exactly_the_results_that_depend_on_it` |
| V8 | offline | invalidate by dependency: `test_m8_freshness_and_release.py::test_each_component_change_reaches_exactly_the_results_that_depend_on_it` |
| V9 | offline | failures and reconciliations immutable: `test_m8_freshness_and_release.py::test_a_signed_reconciliation_unblocks_and_keeps_the_history` |
| V10 | offline | no automatic regeneration: zero retries planned; `test_m4_capture_collection.py::test_unclassified_capture_failure_interrupts_and_is_never_retried` |
| V11 | offline | repetition, attempt, recovery, new generation apart: repetitions are plan fields, `test_tv_fixture_plan.py::test_seeds_follow_the_existing_policy_and_differ_per_prompt` |
| V12 | offline | reservations and resume: `test_m8_recovery.py::test_a_killed_authorized_round_never_doubles_or_loses_budget` |
| V13 | partial | eight evidence categories: named, all `not_run`; intact reports: `test_m81_evidence_integrity.py::test_an_unusable_report_blocks_its_result_and_every_dependent` |
| V14 | partial | tables and readable report: `test_tv_offline_run.py::test_the_entry_point_is_labelled_reproducible_and_claims_nothing`; qualification report later |
| V15 | offline | eight acceptance areas: `test_tv_corrections.py::test_a_passing_check_never_covers_for_another_mandatory_one` |
| V16 | offline | six outcomes mapped to contract states: `test_tv_offline_run.py::test_status_mapping_never_strengthens_an_outcome` |
| V17 | offline | full, restricted, none: `test_tv_corrections.py::test_cells_are_derived_from_their_own_evidence` |
| V18 | offline | no change of pilot budget or method: the verdict has no such field, `test_tv_corrections.py::test_cells_are_derived_from_their_own_evidence` |
| V19 | offline | benchmarks before CUDA work: `test_tv_fixture_plan.py::test_asynchronous_transfer_is_undecided_without_matched_measurements` |
| V20 | offline | net time after all effort and delay: `test_tv_fixture_plan.py::test_asynchronous_transfer_is_undecided_without_matched_measurements` |
| V21 | offline | integrity kept by any optimization: same bitwise checks apply, `test_tv_offline_run.py::test_every_injected_error_is_detected` |
| V22 | offline | bounded owner authorization for real work: `test_tv_offline_run.py::test_synthetic_evidence_never_satisfies_a_scientific_gate`, `test_m8_readiness.py::test_no_entry_point_runs_a_scientific_operation_whatever_is_supplied` |
| V23 | offline | no repeated confirmation inside a valid plan: `test_m81_collection_identity.py::test_smaller_rounds_pauses_and_resumes_need_no_new_approval` |
| V24 | conditional | B300 and replicas scoped apart: `test_tv_fixture_plan.py::test_phases_partitions_and_dependencies` |
| V25 | offline | Stage 6 reused: no existing source file changed |
| V26 | offline | D-185, pilot, production, Stages 7 and 8 stay separate: `test_tv_offline_run.py::test_synthetic_evidence_never_satisfies_a_scientific_gate` |

## 7. Limits of this increment

- Conditions tested on a four-layer FP32 or BF16 CPU model say nothing about GPU kernels, long contexts or large batches.
- The sixteen edge cases, eight padding and twelve removal cases are planned in full; only those named in the coverage
  table have an offline test.
- The storage recovery references are fixture tests of a local file system. OS crash and power loss are not covered.
- `PartitionedOutcomes` seals results inside one process. A real run also needs the sealed files and the owner's review.
- The incident and qualification rules are functions tested on examples; no live run is connected to them.

## 8. Verification (measured)

Windows 11, Python 3.12.10, torch 2.14.0+cpu, transformers 5.20.2, pytest 9.2.0; offline flags set by the test support.

| Run | Result |
|---|---|
| Full suite in one process, first attempt | stopped from outside at about 62 % for low system memory; no failure until then; not counted |
| Full suite as 18 consecutive file groups, one process at a time, 400 MB watchdog | 2,178 passed, 1 skipped, 21 deselected; 1,535 s; lowest free memory 644 MB; no watchdog stop |

The groups cover every collected test once. The split differs from the single-process reference command, so an
interaction between tests of different groups would not show. The skip needs `reasoning-gym`, which is not installed. The
deselected tests need real data or a browser. After these runs only this report section and the file inventory changed;
the tests that read documentation were repeated.

Recommendation: independent review of this increment. It authorizes neither TV-1 nor any later phase.
