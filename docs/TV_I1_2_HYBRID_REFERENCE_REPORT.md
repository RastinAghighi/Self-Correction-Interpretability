# TV-I1.2 Hybrid Reference Report

Date: 2026-12-22. Corrects findings R6 and R7 and prepares the conditional hybrid reference method (RP1-RP12). The
reports of TV-I1 and TV-I1.1 stay unchanged as historical evidence; this one takes precedence where it differs.

**OFFLINE / SYNTHETIC. The hybrid reference is an unqualified candidate. Validation levels 2-5 unestablished. Scientific
execution NO-GO.** Independent review pending; TV-I2 has not started. No decision number is assigned here.

## A. Summary

- R6 and R7 were reproduced on the unchanged TV-I1.1 sources and corrected.
- The hybrid method exists as a second, separately identified policy and plan. The accepted isolated-prefix policy, its
  plan digest, the fixture and the numerical policy are unchanged.
- The known reference work falls from 72,809,876 tokens in 8,346 forwards to **10,280,078 tokens in 3,331 forwards**
  (calculated: -85.9 % and -60.1 %). No runtime was measured.
- For both methods there is now also a finite ceiling that holds wherever storage blocks close: 1,088,753,992 tokens for
  the isolated method and 75,379,152 for the hybrid one.
- On tiny CPU models the three paths agree in FP32. In BF16 no comparison failed, but some need investigation, also
  between the two references. Equivalence of the subject model is therefore an open question, not a formality.

Gap assessment: `CheckpointPolicy`, `ReferenceWork`, the validator hooks, the coordinate check and the comparisons could
all be reused. Missing were the second policy, the complete forward, coverage by method, and a finite ceiling. No Stage 6
source file, gate, contract or decision was changed.

## B. Corrections and requirements

| ID | Defect or requirement; what was done; tests in `tests/unit/test_tv_hybrid.py` |
|---|---|
| R6 | Before: `claimed_cells=[]` gave `restricted` with no supported cell, and a repeated claim passed. Now: `None` is the planned scope; an empty, repeated or unsupported claim gives `none`; support is checked after every filter; `QualificationVerdict` itself refuses a positive verdict without a cell. `test_an_omitted_scope_is_the_planned_one_and_an_empty_scope_supports_nothing`, `test_unsupported_mixed_and_repeated_claims`, `test_a_claim_narrows_and_never_adds`, `test_no_positive_verdict_can_be_built_without_a_supported_cell` |
| R7 | Before: a severity-0 incident with `resolved_by=""` or any other text allowed `full`. Now: blank references are refused; any other reference is kept for the report and lifts nothing. `test_a_blank_reference_is_refused`, `test_no_reference_lifts_a_blocking_incident`, `test_a_signed_decision_record_is_no_reference_and_diagnostics_stay_diagnostics`, `test_a_synthetic_report_stays_ineligible_with_a_reference` |
| RP1 | Implemented. Every coordinate is still compared bit for bit with the validator's own observation of the same forward. `test_the_stored_mini_run_is_completely_covered`, `test_storage_and_same_forward_outcomes_are_told_apart` |
| RP2 | Implemented. Inventory and read-back checks are unchanged, and every boundary side requires them. `test_no_method_stands_in_for_another` |
| RP3 | Implemented. Natural cases with a cap below 8,192 keep the isolated policy. `test_only_long_natural_references_change` |
| RP4 | Implemented. Only the assigned cap decides; an early end changes positions, not the method. `test_eligibility_follows_the_assigned_cap_and_nothing_else` |
| RP5 | Implemented for offline fixtures. One forward over prompt and processed ids, without the terminal token, marked as technical evidence. `test_the_complete_input_is_the_processed_sequence`, `test_a_complete_reference_fills_no_missing_original` |
| RP6 | Implemented. All early, geometric, random, last and execution-event indices stay isolated, with their reasons. No kernel-transition checkpoint is configured in the frozen policy, so none is planned. `test_mandatory_isolated_checkpoints_stay_isolated` |
| RP7 | Implemented. First, middle and last eligible boundary, both sides, at most six indices for the sequence. `test_first_middle_and_last_boundary`, `test_boundaries_outside_the_processed_range_are_never_observations`, `test_coincident_layers_and_events_share_one_budget_and_keep_their_reasons` |
| RP8 | Implemented. `hybrid_coverage` records an outcome for each method and index: verified, investigate, failed, missing, blocked, not reached or not applicable. `test_no_method_stands_in_for_another`, `test_an_outcome_for_an_unreached_position_is_an_error` |
| RP9 | Implemented. Controlled references and their cost are unchanged. `test_workload_of_both_methods` |
| RP10 | Implemented, section D. `test_three_paths_are_compared_directly_at_every_layer`, `test_every_defect_of_a_complete_reference_is_detected`, `test_later_tokens_do_not_change_earlier_states` |
| RP11 | Deferred. Pretrained calibration needs its own authorization; until then a hybrid plan yields `none` even if every check passed. `test_candidate_evidence_qualifies_nothing`, `test_future_calibration_is_apart_and_unauthorized` |
| RP12 | Implemented. Each policy has its own digest and plan; any other policy content is refused. `test_the_isolated_policy_and_plan_keep_their_accepted_identity`, `test_every_policy_change_gives_another_plan_and_only_the_approved_ones_are_accepted` |

**R7, why the conservative solution.** The existing machinery (`authorization.verify.verified_reconciliations`, D-328)
verifies an owner-signed decision about two identified evidence records. A technical `Incident` carries no such record, so
nothing can be verified for it here. Binding incidents to evidence belongs to TV-I2. One earlier test expectation changed
for this reason: `test_incidents_block_their_scope` accepted `reconciliation-1` as a resolution and now expects `none`.

One more gap was found while testing: a hybrid plan stripped of its policy still validated by itself, although
`check_plan` refused it. The plan contract now refuses it too.

## C. The two methods

| | Isolated prefixes (accepted) | Hybrid (candidate) |
|---|---|---|
| Applies to | every case | natural cases with an assigned cap of at least 8,192: six, all in the qualification partition |
| Early, geometric, random, last, execution events | isolated | isolated |
| Storage boundaries | both sides of every one, isolated | both sides of at most three, isolated; all by the complete forward |
| Same-forward and storage checks | every coordinate | every coordinate |
| Complete cache-free forward | none | one, compared with the original execution and with the isolated prefixes |

A boundary is the generated index that opens a new block or shard, in any layer. It is eligible once both of its sides
were processed. For an even number of boundaries the earlier central one is the middle. Nothing switches between the
methods by itself; returning to isolated prefixes means the other plan, with its own cost and authorization.

## D. Offline equivalence (measured, tiny random-weight CPU models)

A: cached execution. B: isolated prefixes. C: complete forward. Four worlds, eight sequences: a stored left-padded batch
with row removal and extension, one unpadded sequence with 69 processed tokens, unequal lengths with repeated tokens, and
a single emission. All four layers, the raw final output, the normalized final state, and the logits where the original
execution has them (the engine requests only those of the last prompt position).

| Precision | Pair | Positions | Comparisons | Green | Investigate | Fail, undefined | Relative L2 | Cosine | Peak | Max. abs. | Raw TV | Transformed TV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | A-B | 91 | 622 | 622 | 0 | 0, 0 | 4.48e-07 | 1.0000000 | 1.20e-06 | 9.54e-07 | 2.16e-08 | 3.55e-08 |
| FP32 | A-C | 508 | 3,210 | 3,210 | 0 | 0, 0 | 4.48e-07 | 1.0000000 | 1.10e-06 | 9.54e-07 | 2.32e-08 | 3.91e-08 |
| FP32 | B-C | 91 | 637 | 637 | 0 | 0, 0 | 3.54e-07 | 1.0000000 | 1.20e-06 | 9.54e-07 | 2.52e-08 | 4.27e-08 |
| BF16 | A-B | 91 | 622 | 617 | 5 | 0, 0 | 5.78e-03 | 0.9999835 | 2.78e-02 | 1.56e-02 | 3.84e-04 | 3.14e-03 |
| BF16 | A-C | 508 | 3,210 | 3,174 | 36 | 0, 0 | 5.78e-03 | 0.9999833 | 3.13e-02 | 3.12e-02 | 4.00e-04 | 3.23e-03 |
| BF16 | B-C | 91 | 637 | 633 | 4 | 0, 0 | 5.78e-03 | 0.9999833 | 3.13e-02 | 3.12e-02 | 4.00e-04 | 3.01e-03 |

Each value is the worst one. The approved limits were applied as they are.

- **FP32:** everything is green, including the hybrid coverage of the stored run.
- **BF16:** nothing failed, but A-C has 36 and B-C has 4 comparisons between the green and the failure limit. The hybrid
  coverage of one of three sequences is `investigate`: at index 0 the isolated prefix is green and the complete forward is
  not. The complete forward is compared at more positions, so a real run may produce more cases to investigate.
- **Injected defects:** all detected in both precisions: shifted positions, swapped layers, changed ids (also when declared
  as the original ones), another sequence, a missing layer, position or logits, the normalized state as raw output, and a
  five percent error in one layer.

**Suffix invariance.** Prefixes of 1, 3, 12 and 64 tokens, three pairs of continuations of equal length, every prefix
position. All 1,440 activation comparisons in each precision were bitwise identical. With continuations of different
length, a separate diagnostic of the execution shape, 1,284 (FP32) and 1,430 (BF16) of 1,440 were identical and the rest
green. The negative control, an attention mask that shows the future, failed at all 448 comparisons.

These results test the checking code. They do not show that the subject model behaves the same way.

## E. Reference workload (calculated)

| | Isolated | Hybrid |
|---|---|---|
| **Regular boundaries: forwards; tokens** | 8,346; 72,809,876 | 3,331; 10,280,078 |
| Short natural cases (26) | 1,382; 1,798,471 | same |
| Long natural cases (6), isolated part | 5,186; 64,028,058 | 165; 1,407,142 |
| of which storage sentinels | | 36; 546,366 |
| Long natural cases, complete forwards | none | 6; 91,118 |
| Controlled cases | 1,768; 6,980,046 | same |
| Built-in hidden states | 10; 3,301 | same |
| Unknown in this figure | blocks closed early, all cases | blocks closed early, short natural and controlled cases |
| **Any boundaries (ceiling): forwards; tokens** | 109,802; 1,088,753,992 | 28,059; 75,379,152 |
| Reduction, regular; ceiling | | tokens 85.88 %, forwards 60.09 %; tokens 93.08 %, forwards 74.45 % |
| Optional cases in addition | 2,304; 8,112,896 | same |
| Planned cases | 386 | 392 |

- **Agreement with the reviewer.** The totals equal the reviewer's sensitivity estimate of 10,280,078 and 3,331. They were
  derived from the policy: the sentinels are priced as six indices at the most expensive free places.
- **Hybrid cases.** Their bound does not depend on where blocks close, because the sentinels are never more than six.
  Irregular boundaries were tested for every subset in small domains, with shorter lengths and several seeds.
- **Ceiling.** With prompt length P and N processed positions, all N prefixes together cost N forwards and
  N * P + N * (N + 1) / 2 tokens. Checkpoints are distinct positions among these, and repeated runs of one controlled feed
  share its reference, so no block placement costs more. It would not cover repeated reference runs.
- **What stays open.** The regular figure remains the planning figure, and the unknown component remains an admission
  blocker for both methods. Accepting the ceiling in its place is an owner decision.
- **Generation, storage and prompts** are unchanged: 179,398 generated tokens and 60,182,716,160 bytes before metadata.

**Memory of a complete forward.** Keeping every position would take 19,421,197,824 bytes for the longest case (decoder
outputs, normalized states and logits); attention workspace, temporaries and allocator are unknown. A real run should
compare and release one layer at a time (301,981,696 bytes) and request logits only at required positions. That keeps the
coverage. It is a design note; nothing was implemented.

**Future calibration, a proposal outside every total:** one complete forward for each of 15 calibration sequences that
already have isolated references, and a second one of equal shape with other later tokens: 30 forwards, 215,764 tokens.
Repetitions for timing are not included.

A forward or token count is not a duration. One long forward and many short ones use a device differently.

## F. Identities

| | Digest |
|---|---|
| Fixture (unchanged) | `0744c30ce35dbed6f0a11ebf48d26c8a57effff2b75cd25a6c12ad8ddec25ea6` |
| Numerical policy (unchanged) | `33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d` |
| Isolated checkpoint policy (unchanged) | `4ddc5deb8365c97759cf48af3ce88222747e3b65736fa6e1d69b4e63333c562e` |
| Isolated plan (unchanged) | `00ae0db271d87b895dcf75b514f24c30452727dceda57503e2485bdf1a11735e` |
| Hybrid policy `tv-hybrid-reference/1` (new) | `88182476684ab16040a0a08fe6313fedad5dab344ef79c5e0a5a65375e639be4` |
| Hybrid plan (new) | `504749bc097859b7d8554e76bd1eaa1a5336e4938deac08fff49c3d1cfe7619f` |

The plan contract has one new optional field, the reference policy. Plans written before it still load and keep their
meaning.

## G. Regression results

Windows 11, Python 3.12.10, torch 2.14.0+cpu, transformers 5.20.2, pytest 9.2.0. Runs were sequential, under the 400 MB
available-memory watchdog, with `-q -p no:cacheprovider -W default`.

| Run | Result |
|---|---|
| All TV tests together (6 modules) | 239 passed, 51 s |
| Generation, capture, storage, evidence, freshness and readiness (9 modules) | 178 passed, 49 s |
| Complete suite, 20 consecutive file groups | **2,344 passed, 1 skipped, 21 deselected**; every exit 0; 1,008 s; lowest free memory 1,503 MB; largest process tree 914 MB; no watchdog stop |

Membership was reconciled by test id in both directions: 2,344 collected, 2,344 executed, none missing, unexpected or
repeated. The skip is the module `tests/unit/test_reasoning_gym_library.py` (its library cannot be installed here). The 21
deselected tests are the default exclusions: 20 need real datasets, samples or tokenizer files, one needs a browser. The
TV-I1.1 baseline was 2,272 passed; the 72 further tests are those of `tests/unit/test_tv_hybrid.py`.

The offline demonstration was generated twice in new directories; all files, measurements included, were byte-identical.

Limits: each group is its own process, so an interaction between tests of different groups would not show. After the
complete run only this section and the file inventory changed; the tests that read documentation were repeated.

During development three new tests failed once and were corrected: one expected another order of cells, one read this
report before it existed, and one exposed the missing contract check named in section B. No Stage 6 test changed.

## H. Traceability

The 148 conditions and their classifications are unchanged (62 offline, 48 partial, 26 planned, 11 conditional, 1 gap).
RP1-RP12 refine these readings, for the hybrid candidate only:

| Condition | Refinement |
|---|---|
| R6, cache-free prefixes | isolated prefixes stay at every mandatory checkpoint; the complete forward is added, not substituted |
| C11, checkpoint rule | storage boundaries: at most three in isolation, all by the complete forward |
| C8, S12, every coordinate | unchanged; the outcome is recorded for each method |
| N10, three zones | unchanged; also applied to A-C and B-C |
| H17, workload | reference work is given for two methods, each with a regular figure and a ceiling |
| V9, reconciliations | a reference in an incident report is not a reconciliation (R7) |
| V17, full, restricted, none | a positive verdict needs a supported cell (R6); a candidate method gives none |

In this table R6 is the TV-D2 condition, not the finding of section B.

## I. Prerequisites

- **Before TV-I2:** independent acceptance of TV-I1 with its corrections, and an owner instruction naming the scope.
- **Before TV-1:** the gated runner (G2), the technical purpose identity (G3), a sink buffer bound or acceptance of the
  ceiling, a standard boundary, a metadata bound, frozen composition of controlled prefixes, verified files, environment,
  prices and throughput, an enrolled owner identity and a signed bounded plan.
- **Before TV-4:** the gate policy of G1, incident reconciliation bound to evidence (R7), the calibration of RP11 with the
  owner's review if the hybrid method is to be used, and the choice between the two plans.

## J. Decisions for the owner

1. **Calibration length.** No calibration question has a cap of 8,192 or more. Long contexts are covered in calibration only
   by controlled prefixes with 128 processed positions. Is that enough to qualify the method for generated lengths of up to
   32,768, or should a long calibration case be added? The second would change the frozen fixture.
2. **Early block closure.** Is the ceiling of section E acceptable for admission, or should the unknown wait for a buffer
   bound of the real sink?
