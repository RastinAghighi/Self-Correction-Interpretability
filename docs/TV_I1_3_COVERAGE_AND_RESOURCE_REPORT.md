# TV-I1.3 Coverage and Resource Report

Date: 2026-12-22. Corrects hybrid coverage (R8), proposes a long-decode calibration supplement (LC1-LC8) and accounts for
reference work conservatively (RC1-RC7). The reports of TV-I1, TV-I1.1 and TV-I1.2 stay unchanged as historical evidence;
this one takes precedence where it differs.

**OFFLINE / SYNTHETIC. The hybrid reference is an unqualified candidate. Validation levels 2-5 unestablished. Scientific
execution NO-GO.** Independent review pending; TV-I2 has not started. No decision number is assigned here.

## A. Summary

- Corrected: a hybrid coverage record could be `complete` although a required method was only declared inapplicable or
  unreached, and evidence at impossible positions was ignored. Both were reproduced on the unchanged sources first.
- Found with it and corrected: a record built or loaded directly could state any status.
- Added: a separate proposal of one controlled calibration sequence with regimes of 8,192, 16,384 and 32,768 assigned
  positions, its workload, and a miniature that exercises its mechanics on tiny random CPU models.
- Added: scenario totals with ceilings, identities for reuse, a binding of resource figures to what they were computed for,
  and a table of what blocks which stage.
- Settled for planning: early block closure no longer leaves reference work without a ceiling. Nothing was admitted.
- Deferred: G1, G2, G3, reconciliation with incident evidence, RP11 execution, every pretrained or GPU run.

## B. R8

Root cause: the status was computed from the set of all outcomes after removing `not_applicable` and `not_reached`,
whether or not a pair was required, and out-of-range evidence was compared only with planned but unreached indices. The
selection did not carry the processed length, so the function could not know the valid range. The record had no validator.

One processed position, all four methods required (package: `evidence/evidence/reproduction_before.txt` and `reproduction_after.txt`):

| Submitted | TV-I1.2 | TV-I1.3 |
|---|---|---|
| all verified | complete | complete |
| isolated prefix `not_applicable` | complete, with a problem | incomplete |
| isolated prefix `not_reached` | complete, with a problem | incomplete |
| isolated prefix missing or blocked | incomplete | incomplete |
| isolated prefix `investigate` / `failed` | investigate / failed | investigate / failed |
| extra evidence at index 1 | failed | failed |
| extra evidence at 999999 or -1 | **complete, no problem** | failed |
| extra evidence at `"0"` | **complete, no problem** | refused |
| extra evidence at `True` | taken as index 1 | refused |
| record built directly as complete: with a problem, without rows, or with failed outcomes | accepted | refused |

Now (`src/selfcorr/validation/technical/reference.py`):

- `HybridReferencePolicy.select` returns a `SelectionBasis`: policy, sequence, assigned cap, processed length, seed,
  storage boundaries and events. `hybrid_coverage` derives the obligations again from it and refuses any other selection.
- Every required pair of method and index needs `verified`. `not_applicable` and `not_reached` are derived for the report;
  submitting them for a required pair counts as missing evidence.
- Unknown methods, unknown outcomes and indices that are no integers are refused. A negative index, an index at or beyond the
  processed length (the token emitted last included) and a repeated observation are kept in `rejected` and fail the sequence.
- Valid extra observations are kept in `additional`. They satisfy nothing that is required, and a bad one shows.
- Precedence: failed (or any rejected evidence), incomplete, investigate, complete. No obligation at all: `not_applicable`.
- `HybridCoverage` is judged again whenever it is built or deserialized. Rows, reasons, outcomes, problems and status must
  be exactly what its basis gives. It stays immutable, and `qualifies` can only be false.

Limits of the guarantee: a record cannot show evidence that was never submitted, and a record of a shorter sequence is
consistent in itself. The receiver therefore calls `check_basis` with the basis from the execution. `model_copy` skips
validation in this library, so a copied record has to be validated again before it is trusted.

| ID | Tests in `tests/unit/test_tv_coverage.py` |
|---|---|
| R8 | `test_an_asserted_inapplicability_discharges_no_requirement`, `test_evidence_outside_the_processed_positions_is_never_ignored`, `test_every_required_pair_needs_a_verified_outcome`, `test_simultaneous_defects_take_the_worst_status_and_are_all_reported`, `test_random_evidence_agrees_with_an_independent_rule`, `test_empty_sequences_and_absent_evidence_are_no_success`, `test_early_termination_keeps_planned_positions_apart`, `test_only_integers_are_generated_indices`, `test_malformed_outcomes_and_unknown_methods_are_refused`, `test_repeated_observations_never_resolve_to_the_better_one`, `test_additional_dense_observations_are_kept_and_hide_nothing`, `test_the_evidence_and_the_selection_cannot_define_the_obligations`, `test_a_record_cannot_state_what_its_content_does_not_support`, `test_an_additional_observation_of_a_record_is_checked_too`, `test_a_loaded_record_is_compared_with_the_realized_sequence` |

## C. Long-decode calibration supplement

Specification: `configs/validation/tv_long_decode_supplement_v1.yaml`; code: `supplement.py`. **A proposal for owner
review.** Every number in this section that the accepted plan does not already fix is part of the proposal.

| ID | How it is met |
|---|---|
| LC1 | The fixture and both plans keep their digests; no prompt was added or moved. `test_the_material_is_new_calibration_text` |
| LC2 | Own name, version and digest, bound to the fixture and to the numerical, checkpoint and hybrid policies. `test_the_supplement_is_separate_bound_and_frozen` |
| LC3 | New numbered text written for this file. BOS and its ids form one stream; the first 4,096 are the starting context, the rest is fed one by one. A stream that is too short, or that contains a special id after BOS, is refused, so no end of sequence is ever fed or ignored. `test_the_token_stream_is_never_forced_past_an_end_of_sequence` |
| LC4 | Three regimes, table below. `test_processed_lengths_and_workload_follow_from_the_specification` |
| LC5 | The hybrid selection is applied to the controlled feed with all its checkpoint kinds and both sides of three sentinels. The policy still applies to natural cases only. `test_the_hybrid_policy_is_exercised_without_being_widened` |
| LC6 | A-B, A-C and B-C directly, per layer, with G4, zones and distributions under the unchanged limits; one changed suffix of equal length per regime. `test_the_miniature_supplement_exercises_every_comparison` |
| LC7 | Separate accounting, section E. `test_the_accepted_totals_are_reproduced_and_the_supplement_stays_apart`, `test_repetitions_and_warmups_of_the_supplement_multiply` |
| LC8 | `unsupported_cases` names every long case without a completed regime for its own cap and context. `test_shorter_evidence_never_covers_a_longer_case` |

| Assigned | Processed | Largest context | Isolated prefixes | Complete forwards | Sentinel boundaries |
|---|---|---|---|---|---|
| 8,192 | 8,191 | 12,287 | 23 | 1 + 1 changed suffix | 32, 4,096, 8,160 |
| 16,384 | 16,383 | 20,479 | 24 | 1 + 1 changed suffix | 32, 8,192, 16,352 |
| 32,768 | 32,767 | 36,863 | 25 | 1 + 1 changed suffix | 32, 16,384, 32,736 |

**One sequence, one cached execution.** A fed token does not depend on a cap, so the shorter regimes are beginnings of the
longest one, with the same configuration and the same captured states. The regimes need 72
isolated prefixes, of which 37 are distinct; the other 35 repeat an equal identity and are computed once. **Complete forwards are not nested**: each regime has
its own, because dependence on the length is what is being tested. The start of 4,096 tokens is the longest approved
prompt, so the largest context is the longest one that the approved limits allow (36,864 less the unprocessed token).

What the comparisons separate: same forward against storage gives storage fidelity (bitwise); the changed suffix has the
same length and shape, so a difference would come from later content; complete against isolated, and the longer complete
forwards against the shorter one, show effects of the forward length; both against the cached state show effects of
caching. The changed suffix starts after the middle processed index. Single ids may agree by chance, so at least half of
the suffix has to differ; this fraction is a proposal.

Relation to RP11: RP11 takes 15 existing calibration sequences with assigned caps up to 2,048 and stays complete. The
supplement has another sequence and longer regimes, so no forward is shared and none is counted twice.

Miniature (16 starting tokens; 32, 64 and 128 assigned positions; real engine, capture, storage and read-back; the engine
is given the controlled ids while the raw logits are still observed):

| Comparisons (green / investigate / failed) | FP32 | BF16 |
|---|---|---|
| A-B, cached against isolated | 336 / 0 / 0 | 336 / 0 / 0 |
| A-C, cached against complete | 896 / 0 / 0 | 872 / 24 / 0 |
| B-C, isolated against complete | 336 / 0 / 0 | 327 / 9 / 0 |
| changed suffix, equal length | 960 of 960 activations bit-identical | 960 of 960 bit-identical |
| coverage of the three regimes | complete | investigate |

The realized reference work, 35 forwards and 2,231 tokens, equals the plan of the miniature exactly. As in TV-I1.2, BF16
needs investigation in places; nothing was relaxed for it. These numbers say nothing about the subject model.

Not resolved offline: token ids, whether the text is long enough, model and tokenizer files, attention implementation,
memory, a standard boundary, and whether 36,863 positions fit the approved device. All outcomes are absent.

## D. Conservative accounting

| ID | How it is met |
|---|---|
| RC1 | Isolated: N prefixes of P+1 ... P+N tokens give `N` forwards and `N*P + N*(N+1)/2` tokens. Checkpoints are a set of processed positions, so no block schedule exceeds this, and a block for every row attains it. Hybrid: its fixed rule plus eight indices at the most expensive free places (two sides of three sentinels, two for a standard boundary) and one complete forward. `test_the_isolated_ceiling_counts_every_prefix_once`, `test_no_block_schedule_exceeds_the_isolated_ceiling`, `test_no_block_schedule_exceeds_the_hybrid_ceiling`, `test_random_early_closures_at_long_lengths_stay_below_both_ceilings`, `test_each_case_is_charged_by_its_own_policy` |
| RC2 | `accounting.scenarios`: regular, ceiling, calibration, optional and separately scoped work in separate rows. `test_regular_work_never_exceeds_its_ceiling_and_the_parts_add_up` |
| RC3 | `ReferenceObligation` merges only equal identities with a named input and keeps all reasons. `test_merging_keeps_all_reasons_and_never_merges_the_unproven`, `test_coinciding_events_cost_one_forward` |
| RC4 | `ReferenceIdentity` and `reuse_problems`: reuse needs every part known and equal. A longer forward never replaces a shorter one. `test_a_reference_is_reused_only_for_an_equal_and_known_identity` |
| RC5 | Warmups, repetitions and independent reference runs multiply. Without a retry allowance the ceiling of an execution is `None`, never the figure without retries. `test_repetitions_multiply_and_unspecified_retries_stay_unknown` |
| RC6 | `ResourceBasis`: a changed or missing part makes a figure stale or provisional. All present figures are provisional. `test_a_changed_assumption_makes_the_resource_figures_stale` |
| RC7 | Section F. `test_bounding_early_closure_clears_no_other_blocker`, `test_the_entry_point_writes_the_supplement_and_the_accounting` |

The ceilings hold only under these assumptions (`BOUND_ASSUMPTIONS`): each distinct prefix is computed at most once per
planned reference run; reuse needs an equal, known identity; no sequence is longer than planned; all runs of a repeated
controlled feed have the same ids; a hybrid case has at most three sentinels, one complete forward and two event indices at
unknown places; no reference is retried. Any violation invalidates them. **No runner enforces them yet**; that is a
prerequisite of execution, not something this increment provides.

## E. Resources

Calculated planning figures for required and target cases, without retries. Ceilings are for admission and are no expected
workload. 1: isolated baseline. 2: hybrid candidate. 3: RP11 proposal. 4: this supplement. 5: 1+3+4. 6: 2+3+4. 7: optional
cases, in addition to any column.

| Quantity | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Natural prompt tokens | 34,934 | 34,934 | 0 | 0 | 34,934 | 34,934 | 0 |
| Controlled prefix tokens | 1,618,108 | 1,618,108 | 0 | 4,096 | 1,622,204 | 1,622,204 | 1,327,104 |
| Controlled incremental tokens | 61,954 | 61,954 | 0 | 32,767 | 94,721 | 94,721 | 49,152 |
| Sampled tokens | 117,444 | 117,444 | 0 | 0 | 117,444 | 117,444 | 0 |
| Processed generated positions | 179,322 | 179,322 | 0 | 32,767 | 212,089 | 212,089 | 49,152 |
| Reference forwards, regular | 8,346 | 3,331 | 30 | 43 | 8,419 | 3,404 | 2,304 |
| Reference tokens, regular | 72,809,876 | 10,280,078 | 215,764 | 611,021 | 73,636,661 | 11,106,863 | 8,112,896 |
| Reference forwards, ceiling | 109,802 | 28,059 | 30 | 90 | 109,922 | 28,179 | 16,384 |
| Reference tokens, ceiling | 1,088,753,992 | 75,379,152 | 215,764 | 1,285,871 | 1,090,255,627 | 76,880,787 | 57,679,872 |
| Isolated forwards, regular | 8,336 | 3,315 | 0 | 37 | 8,373 | 3,352 | 2,304 |
| Isolated tokens, regular | 72,806,575 | 10,185,659 | 0 | 471,763 | 73,278,338 | 10,657,422 | 8,112,896 |
| Complete causal forwards | 0 | 6 | 30 | 6 | 36 | 42 | 0 |
| Complete causal tokens | 0 | 91,118 | 215,764 | 139,258 | 355,022 | 446,140 | 0 |
| Dense capture, bytes | 37,325,897,728 | 37,325,897,728 | 0 | 8,589,672,448 | 45,915,570,176 | 45,915,570,176 | 4,294,967,296 |
| Stored payload bound, bytes | 60,182,716,160 | 60,182,716,160 | 0 | 8,589,672,448 | 68,772,388,608 | 68,772,388,608 | 5,904,793,600 |

The remaining 10 forwards (3,301 tokens) of columns 1, 2, 5 and 6 are the hidden-state comparisons. No release of stored
data is planned, so everything stored stays. Metadata has no bound; the 10 GiB allowance is planning only. GPU time, cost,
peak device memory and the work of retries are **unknown in every column**. The separately scoped hardware comparison has no
specified cases, so its workload is unknown and it has no column. Prompt and prefix figures are upper bounds from text sizes.

Counted against the 1,000,000 generated-token ceiling, columns 1 and 2 use 179,398 and columns 5 and 6 use 212,165: the
controlled feed of the supplement is included like the existing controlled feeds, but it is no sampled token. Reference
tokens are never generated tokens.

**The supplement does not materially change the benefit of the hybrid method.** Column 6 against column 1: 84.75 % fewer
reference tokens and 59.21 % fewer forwards (regular), 92.94 % and 74.34 % (ceiling). Without any calibration the regular
figures were 85.88 % and 60.09 %. These are token counts, not a speedup.

## F. Admission

**Early block placement: the planning uncertainty is resolved by a finite ceiling, under the assumptions of section D. It no
longer blocks by itself. Nothing is admitted by that, and every other blocker below stands.**

| Open item | Kind | Smoke (TV-1) | Calibration | Qualification (TV-4) | Scientific |
|---|---|---|---|---|---|
| Reuse and deduplication enforced at run time | implementation | x | x | x | x |
| G2 pretrained runner; G3 technical-only identity | implementation | x | x | x | x |
| GPU time, cost, peak device memory, metadata bound | measurement | x | x | x | x |
| Real prompt lengths; model and tokenizer files | binding | x | x | x | x |
| Standard boundary; retry allowance; figures of the final plan | binding | x | x | x | x |
| Environment; owner identity; signed authorization of the stage | authorization | x | x | x | x |
| Composition of the controlled prefixes | binding | | x | x | x |
| Approval and verified token stream of this supplement (if used) | authorization, binding | | x | | |
| G1; reconciliation bound to incident evidence | implementation | | | x | x |
| Results of smoke and calibration; owner review after them | evidence, authorization | | | x | x |
| RP11 calibration (hybrid plan only) | evidence | | | x | x |
| Independent qualification on natural outputs; readiness gates; pilot authorization | evidence, authorization | | | | x |

Smoke needs a time limit and an approved memory reserve; it is also what first measures both. No stage waits for its own
result. In `plan.admission_blockers` the two entries "storage boundaries at unplanned positions" were replaced by two others:
the unenforced reuse assumption and the missing retry allowance. No other entry changed.

## G. Identities

| Object | SHA-256 | Status |
|---|---|---|
| Fixture | `0744c30ce35dbed6f0a11ebf48d26c8a57effff2b75cd25a6c12ad8ddec25ea6` | unchanged |
| Numerical policy | `33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d` | unchanged |
| Isolated checkpoint policy | `4ddc5deb8365c97759cf48af3ce88222747e3b65736fa6e1d69b4e63333c562e` | unchanged |
| Isolated plan | `00ae0db271d87b895dcf75b514f24c30452727dceda57503e2485bdf1a11735e` | unchanged |
| Hybrid policy | `88182476684ab16040a0a08fe6313fedad5dab344ef79c5e0a5a65375e639be4` | unchanged |
| Hybrid plan | `504749bc097859b7d8554e76bd1eaa1a5336e4938deac08fff49c3d1cfe7619f` | unchanged |
| Long-decode supplement, version 1 | `70126130602cbd66c8f7fca932699aa5296e60864ba127778fac1a913e5a242a` | new |
| Planning basis with the supplement, isolated plan / hybrid plan | `bed6eb7e1426db37063be2d56a78910c6f46c3e45ef9eb8280c19637f58a6eee` / `51410752a302a3c86ad4f478f27f2f2d34dc903e1020e77b07a31298c92b180a` | new, provisional |

Two runs of `scripts/tv_offline_validation.py` in new directories gave byte-identical files.

## H. Tests

Existing environment, CPU only, network blocked by the test guards, test groups strictly one after another.

| Run | Result |
|---|---|
| All TV tests | 296 passed (before the report test was added) |
| Generation, capture, storage, readiness and freshness tests | 178 passed |
| Complete suite, 21 groups | **2,402 passed, 1 module skipped, 21 deselected** |
| Documentation, hygiene and TV-I1.3 tests after the last report edit | passed; log `docs` in the package |

Test ids: 2,402 collected and 2,402 executed; none missing, unexpected, repeated or failed; the deselected and skipped sets
agree. Skipped: `tests/unit/test_reasoning_gym_library.py`, a library that is not installable here. Deselected by the
standard configuration: 20 real-data tests and one browser test. The complete suite took 1,393 s; the lowest free memory
was 1,116 MB with a watchdog limit of 400 MB. The source tree was byte-identical before and after it; afterwards only
this report changed.

**One aborted attempt.** In the first run of group 12, `test_process_kill_with_group_commit_recovers_only_verified_originals`
(`after_group_commit-3`) hit its subprocess timeout (128 passed, 1 failed). The computer had entered standby at 23:21:35 and
left it at 23:33:56, during that test. The test, its fixture and the storage code are unchanged by this increment. The whole
group was repeated and passed, 129 of 129. Log and system events are kept as `aborted1_*`.

Not covered: groups run in separate processes, so interactions between groups are not tested. Nothing here ran pretrained
weights, a GPU, real token ids, or a sequence of the proposed lengths.

## I. Changes

| File | Purpose |
|---|---|
| `src/selfcorr/validation/technical/reference.py` | R8; reuse identities and obligations |
| `src/selfcorr/validation/technical/supplement.py` (new) | supplement: specification, checks, construction, workload, supported cases |
| `src/selfcorr/validation/technical/accounting.py` (new) | scenarios, resource basis, open items per stage |
| `src/selfcorr/validation/technical/plan.py` | ceiling also for optional cases; the two blocker texts of section F; no plan content |
| `configs/validation/tv_long_decode_supplement_v1.yaml` (new) | the proposal |
| `src/selfcorr/testing/tv_fixtures.py`, `tv_reference_fixtures.py` | one shared storage run, controlled feed, miniature supplement |
| `scripts/tv_offline_validation.py` | five more output files |
| `tests/unit/test_tv_coverage.py`, `test_tv_admission.py` (new) | R8; LC and RC |
| `tests/unit/test_tv_hybrid.py`, `test_tv_corrections.py`, `test_tv_offline_run.py` | see below; new outputs |
| `docs/ARCHITECTURE.md`, `TESTING_STRATEGY.md`, `REPOSITORY_INVENTORY.md`, this report | documentation |

Existing assertions that changed: two in `test_tv_hybrid.py` compare the same content in its new immutable form, and one in
`test_tv_corrections.py` expects the replaced blocker of section F. No Stage 6 source, contract, gate, threshold, plan or
decision was changed, and the three earlier reports are byte-identical.

Further defects: besides the unvalidated direct record of section B none was found.

## J. Decisions for the owner

1. **The supplement**: one sequence, a start of 4,096 tokens, one run without warmup, one changed suffix per regime.
   Recommended as specified. A second sequence would show dependence on content, at about the same cost again.
2. **Its classification**: the 32,767 fed tokens are counted against the generated-token ceiling like the existing controlled
   feeds. Recommended; the total stays far below the ceiling.
3. **A retry allowance** for technical runs. Until one exists, no complete execution ceiling can be stated.

None of these is needed to review this increment. TV-I1 is ready for an independent closure review; this report does not
declare it approved.
