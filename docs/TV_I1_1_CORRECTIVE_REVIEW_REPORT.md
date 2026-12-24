# TV-I1.1 Corrective Review Report

Date: 2026-12-22. Corrects TV-I1 (`docs/TV_I1_TECHNICAL_VALIDATION_REPORT.md`) after its independent review: findings
R1-R5, safeguards A1-A4 and owner decisions G1-G6. It takes precedence over that report where they differ.

**OFFLINE / SYNTHETIC. Validation levels 2-5 unestablished. Scientific execution NO-GO.** Independent review pending;
TV-I1 is not accepted and TV-I2 has not started. No decision number is assigned here.

## A. Summary

All nine reviewed defects were reproduced on the unchanged TV-I1 sources, corrected and covered by tests. The largest
consequence is the reference workload: the earlier total of 1,407,774 reference tokens was too low. The known part of the
corrected bound is **72,809,876 tokens in 8,346 forwards**, and one component stays unknown. Two long prompts account for
75 % of it. Generated tokens and stored payload do not change.

Gap assessment: everything needed was already in `technical.evidence`, `technical.reference`, `technical.plan`,
`technical.fixture` and `technical.numerics` (`src/selfcorr/validation/technical/`). No Stage 6 source file, gate,
contract or decision was changed.

## B. Corrections

Tests are in `tests/unit/test_tv_corrections.py` unless another file is named.

| | Defect, reproduced before the change | Correction | Tests | Remaining limitation |
|---|---|---|---|---|
| R1 | `evidence.qualification` returned `full` with a mandatory A4 check marked inapplicable and cells merely claimed | `qualification_scope` derives 270 checks from the verified plan (102 shared, 28 cells with 6 each); reported membership must match exactly, once each; cells are derived; inapplicability is a fixed list of two; shared defects block everything, cell defects block the cell and the cells compared with it | `test_a_passing_check_never_covers_for_another_mandatory_one`, `test_missing_duplicate_conflicting_and_unplanned_reports`, `test_cells_are_derived_from_their_own_evidence`, `test_optional_target_and_shared_defects`, `test_incidents_block_their_scope`, `test_only_predetermined_checks_are_inapplicable`, `test_synthetic_checks_and_altered_plans_qualify_nothing` | The rule reads reported checks. Linking each one to intact evidence belongs to the later gate integration (G1) |
| R2 | `reference.verify_coordinates` accepted `[1, 1]` and an empty inventory | Expected, declared and retrieved inventories are reconciled with multiplicity; `verified` needs all three; an empty expected set is `not_applicable`; the fixture reads the inventory block by block | `test_a_wrong_inventory_is_reported_although_every_fetch_succeeds`, `test_verified_counts_need_inventory_and_payload`, `test_wrong_payloads`, `test_an_empty_expected_set_is_not_a_verified_one` | A payload returned for an undeclared coordinate is probed only at the unprocessed terminal position |
| R3 | tv1-ari-2 was planned with 13 forwards and 1,916 tokens; with block events it needs 17 and 2,634 | One `CheckpointPolicy` selects checkpoints and prices them; see section D | `test_the_reviewed_discrepancy_and_its_bound`, `test_the_bound_holds_for_every_length_seed_and_event_subset_of_a_small_domain`, `test_controlled_references_recompute_every_sequence`, `test_reference_totals_count_runs_and_stay_unknown` | Early block closure under backpressure is unknown |
| R4 | A caller changed a sealed failure to a pass; the criteria digest could be reassigned | `PartitionedOutcomes` copies on recording and on reading; criteria and partitions are read-only | `test_outcomes_are_snapshots_in_both_directions`, `test_criteria_and_partitions_cannot_be_reassigned` | Private attributes of a Python object are not a security boundary |
| R5 | cap 2 with emissions (4, 5, EOS) had no problem | The cap is checked with or without EOS, apart from EOS placement; a standard boundary is a view | `test_cap_and_end_of_sequence_are_judged_separately` (20 cases) | none known |
| A1 | Cache comparison stopped at the shorter list; a removal nobody observed passed | `removal_problems` compares layers, components, rows and columns first, then bits, whenever a removal is implied | `test_a_truncated_cache_observation_never_passes` (14 cases) | Four-layer CPU fixture |
| A2 | `read-matched_cross_trace` depended on one trace | Two natural calibration traces, or two controlled ones; `storage_claim_problems` accepts only observed identities, blocks and shards | `test_cross_trace_retrieval_needs_two_observed_traces`, `test_a_short_natural_trace_establishes_no_transition` | Real shard layout is unobserved |
| A3 | `prompt_tokens` reached 36,736 for one sequence | Separate `natural_prompt_tokens` (at most 4,096 each) and `controlled_prefix_tokens`; the case refuses a mixture | `test_a_controlled_prefix_is_no_natural_prompt` | Real prompt lengths are unverified |
| A4 | NaN and reversed limits were accepted; a NaN time gave a decision | Finite, ordered, in-domain limits; every timing, fraction and count is checked, also when others are missing | `test_malformed_limits_are_refused`, `test_limits_outside_their_domain_are_refused`, `test_malformed_measurements_are_refused_even_when_others_are_missing` | none known |

Further findings while correcting: `verify_coordinates` raised an exception on a truncated observation and now reports
it. `hidden_state_problems` did not check the number of built-in states and now does.

Intentional interface changes (offline code of TV-I1 only): `qualification` takes the plan, the manifest and the checks;
`verify_coordinates` reports `declared` and `status`; `prompt_tokens` was replaced as in A3; the effort argument of
`async_transfer_decision` was split into implementation, testing, qualification, and maintenance with delay; the plan
has schema version 2 and binds the checkpoint policy.

## C. Decisions G1-G6

| | In this increment | Approved, deferred | Still needs evidence or authorization |
|---|---|---|---|
| G1 | Direction recorded; the gate `execution_configuration_validation` is unchanged and listed as a blocker | Versioned multi-metric policy: policy identity, configuration, reference method, exact integrity, relative L2, cosine, peak, raw and transformed TV, coverage, investigation state, dependencies. Older maximum-error results keep their meaning; maximum error stays a diagnostic | Real comparisons |
| G2 | Direction recorded; the offline limit of 4,096 tokens is unchanged | Bounded pretrained technical runner with its own prerequisites | Execution authorization |
| G3 | Synthetic isolation unchanged; the missing purpose identity is a blocker | Versioned technical-only purpose through plans, assignments, attempts, traces, manifests, storage and admission, before TV-1 | Contract integration |
| G4 | Implemented: `Limits.reference_rms_floor` = 1e-8, inclusive, for the actual width (6.4e-7 as an L2 norm at width 4,096). Zero reference: undefined. It softens nothing and replaces no denominator | none | Provisional: review during calibration, before qualification |
| G5 | No value changed or invented | Hardware and software candidates as approved | File hashes, environment, owner enrolment, prices, throughput |
| G6 | 10 GiB planning allowance shown apart from the verified bound, which is unknown and still blocks | Structural model: fixed, per question, attempt, coordinate, block, shard, journal and index, recovery and quarantine records | A justified bound |

## D. Workload before and after (calculated)

| Quantity | TV-I1 | TV-I1.1 | Why |
|---|---|---|---|
| Prompts; calibration, qualification | 32; 8, 24 | same | |
| Natural capped emissions | 99,456 | same | |
| Cases: required, target, optional, separate | 272, 30, 39, 1 | 288, 40, 57, 1 | 42 references for further batch rows, 2 for the extension pair |
| Counted runs | 440 | 466 | the 26 counted ones of these |
| Generation attempts | 667 | same | |
| Sampled tokens | 117,444 | same | |
| Controlled decode tokens | 61,954 | same | |
| Natural prompt tokens, bound | 1,653,042 together | 34,934 | split (A3) |
| Controlled prefix tokens | | 1,618,108 | split; the sum is unchanged |
| Reference forwards | 587 | 8,346 + unknown | below |
| Reference tokens | 1,407,774 | 72,809,876 + unknown | below |
| Stored payload, worst case | 60,182,716,160 bytes | same | references are not stored |
| Metadata | unknown | unknown; allowance 10 GiB | G6 |
| Planned occupancy with staging and allowance | | 70,932,979,456 bytes of 500 GiB | planning only |
| GPU time; money | unknown | unknown | |
| Optional cases in addition | 49,152 tokens, 5,904,793,600 bytes | same; 8,112,896 reference tokens | |

**Reference bound.** For one sequence, let D be all early, geometric and planned event indices below the cap. Any realized
selection lies in D plus at most five others (the last processed index and four random ones), plus the indices of events
whose place is unknown. The bound charges all of D and that many of the largest other indices. It therefore holds for
every shorter length, seed and subset of events. This was checked exhaustively for caps 1 to 22.

| Part | Forwards | Tokens | Reason for the change |
|---|---|---|---|
| Natural | 6,568 | 65,826,529 | both sides of every 32-row block; every shard boundary is a block boundary. The standard boundary is not configured, so two indices at an unknown place are charged |
| Controlled | 1,768 | 6,980,046 | the former three forwards per case followed no rule and covered one sequence even where a case has two or eight |
| Built-in hidden states | 10 | 3,301 | unchanged |
| Early block closure under backpressure | unknown | unknown | needs the buffer bound of the real sink; it blocks admission |

The cap-32,768 prompt alone needs 42,185,733 tokens and the cap-16,384 prompt 12,726,789. Coverage was not reduced.

**For the owner to consider, not applied:** one cache-free forward over a complete realized sequence yields the state at
every checkpoint, because attention is causal. That would replace up to 2,059 forwards by one for the longest prompt.
It changes the approved method of recomputing each prefix and could hide length-dependent kernel effects, so it would
need approval and a comparison on short cases.

Applicable blockers: unverified prompt lengths, rendered ids and model files; unknown metadata, GPU time, money and early
block closure; the offline engine limit; the single-metric gate (G1); the missing purpose identity (G3); no
authorization, owner identity or environment.

Claims that stay limited: a batch cell covers its 128 tested decode steps, not long decoding, and its in-memory
comparison is no storage evidence. Controlled feeds are bound to the question texts of their own partition; how a long
prefix is composed from them must be frozen before execution.

## E. Offline evidence (measured, CPU fixture)

| Check | Result |
|---|---|
| Coordinates expected, declared, verified | 112, 112, 112 |
| Injected errors detected | 12 of 12 (new: duplicate coordinate, missing inventory, returned terminal token) |
| Reference work of the miniature run | 28 of at most 39 forwards; 3,009 of at most 4,186 tokens |
| Assigned, emitted, processed tokens | 42, 31, 28 |

| Digest | Value |
|---|---|
| Fixture (unchanged) | `0744c30ce35dbed6f0a11ebf48d26c8a57effff2b75cd25a6c12ad8ddec25ea6` |
| Numerical policy | `33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d` |
| Checkpoint policy (new) | `4ddc5deb8365c97759cf48af3ce88222747e3b65736fa6e1d69b4e63333c562e` |
| Plan | `00ae0db271d87b895dcf75b514f24c30452727dceda57503e2485bdf1a11735e` |

The numerical policy changed only by the G4 field; all approved thresholds are the same.

## F. Regression results

Windows 11, Python 3.12.10, torch 2.14.0+cpu, transformers 5.20.2, pytest 9.2.0. Runs were sequential, under the 400 MB
available-memory watchdog, with `-q -p no:cacheprovider -W default`.

| Run | Result |
|---|---|
| All TV tests together | 166 passed, 35 s |
| Generation, capture, storage, evidence and readiness (8 modules) | 162 passed, 56 s |
| Complete suite, 20 consecutive file groups | **2,272 passed, 1 skipped, 21 deselected**; every exit 0; 1,300 s; lowest free memory 807 MB; no watchdog stop |

Membership was reconciled by test id: 2,272 collected, 2,272 executed, none missing, unexpected or repeated. The skip is
the module `tests/unit/test_reasoning_gym_library.py` (its library cannot be installed here). The 21 deselected tests are
the default exclusions: 20 need real datasets, samples or tokenizer files, one needs a browser. The TV-I1 baseline was
2,178 passed.

Limits: each group is its own process, so an interaction between tests of different groups would not show. A single
process was not attempted, because one was stopped for low memory in TV-I1. After the complete run only this section and
the file inventory changed; the tests that read documentation were repeated.

Existing tests changed: five in the TV-I1 modules, because the corrected behaviour or interface differs (near-zero rule,
event name, effort arguments, coordinate report, fault membership). The qualification test was replaced by the tests in
section B. No Stage 6 test changed.

## G. Traceability amendment

The table of 148 conditions in section 6 of `docs/TV_I1_TECHNICAL_VALIDATION_REPORT.md` stays complete. These rows change;
all others keep their classification and evidence. New counts: 62 offline, 48 partial, 26 planned, 11 conditional, 1 gap.

| ID | Before | Now | Additional evidence |
|---|---|---|---|
| D1.8 | offline | offline | `test_cells_are_derived_from_their_own_evidence` |
| R2 | partial | partial | `test_a_wrong_inventory_is_reported_although_every_fetch_succeeds` |
| R6 | partial | partial | `test_controlled_references_recompute_every_sequence` |
| R10 | offline | offline | `test_a_truncated_cache_observation_never_passes` |
| C5 | partial | partial | `test_a_controlled_prefix_is_no_natural_prompt` |
| C11 | offline | offline | `test_overlapping_events_change_the_random_selection_and_keep_all_reasons` |
| C13 | offline | offline | `test_optional_target_and_shared_defects` |
| N9 | offline | offline | `test_the_reference_rms_floor_uses_the_actual_width` |
| N10 | offline | offline | `test_the_approved_limits_are_unchanged`, `test_the_floor_excuses_nothing` |
| N12 | offline | offline | `test_controlled_content_comes_from_its_own_partition` |
| N13 | offline | offline | `test_outcomes_are_snapshots_in_both_directions`, `test_criteria_and_partitions_cannot_be_reassigned` |
| N17 | offline | offline | `test_a_passing_check_never_covers_for_another_mandatory_one` |
| B6 | offline | offline | `test_cells_are_derived_from_their_own_evidence` |
| B8 | partial | partial | `test_controlled_references_recompute_every_sequence` |
| B9 | partial | partial | `test_a_truncated_cache_observation_never_passes` |
| S12 | partial | partial | `test_verified_counts_need_inventory_and_payload` |
| S14 | partial | partial | `test_cross_trace_retrieval_needs_two_observed_traces` |
| S21 | partial | partial | `test_the_metadata_allowance_is_no_bound` |
| H13 | offline | offline | `test_malformed_measurements_are_refused_even_when_others_are_missing` |
| H17 | offline | partial | `test_reference_totals_count_runs_and_stay_unknown`: reference work is counted apart, and one component is unknown |
| V15 | offline | offline | `test_missing_duplicate_conflicting_and_unplanned_reports` |
| V17 | offline | offline | `test_optional_target_and_shared_defects` |
| V20 | offline | offline | `test_malformed_measurements_are_refused_even_when_others_are_missing` |

## H. Prerequisites

Before TV-I2: independent acceptance of TV-I1 with these corrections; an owner instruction naming its scope; the owner's
view on the reference workload in section D.

Before TV-1: the gated runner (G2); the purpose identity (G3); a buffer bound of the sink or an accepted treatment of early
block closure; a standard boundary; a metadata bound; the frozen composition of controlled prefixes; verified files,
environment, prices and throughput; an enrolled owner identity and a signed bounded plan. Before TV-4: the gate policy of
G1 and the owner review after calibration.
