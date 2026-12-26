# GD-I1.1: retrieval completeness and checkpoint corrections

OFFLINE / SYNTHETIC. No real dataset, tokenizer or model was read, nothing was downloaded, and no global scientific deduplication was performed. No empirical qualification follows
from any figure here. Scientific execution remains NO-GO. The corrections of technical validation: `docs/TV_1_P5_1_ACCOUNTING_AND_LOADING_CORRECTIONS_REPORT.md`.

## 1. Baseline

The tree of TV-1-P5 (637 files) with GD-I1 inside; both archives have the stated SHA-256.

| Before the correction, on the unchanged tree | Result |
|---|---|
| R1: the native MinHash search leaves pairs of a collision group out | reported in `candidates.json`, and the affected questions **stayed usable** |
| R2: the comparator changes its outcomes under the same `method_id`, then `--resume` | the old grouping **was used again** |

Evidence: `evidence/baseline_reproductions.txt` of the package.

## 2. R1: every contributing search answers for what it left out (T1 MEDIUM; D-184)

**Cause.** The pairs of both MinHash searches are candidates, but only the group cap of DataTrove blocked anything.

**Correction.** `profile.search_gaps` lists the gaps of each contributing channel: three semantic directions, both MinHash searches, questions too long to embed, texts too short for DataTrove, and discovery
questions that an unsearched protected question may overlap with. Each record in them blocks its canonical question, and D-184 its leakage group, including a sibling that would
be usable otherwise. `candidates.json` names the contributing and the purely diagnostic channels; there is none of the second kind, and a channel whose pairs are merged cannot
become one by its name. Any capped channel that is not listed as diagnostic blocks.

`pool.json` and the report have `incomplete_search`: channel, reason, records and questions of each reported omission, and the questions closed by a member or by a sibling. A
silent omission is counted apart (`safety_targets`), now also when a question looks usable although a search left one of its members out. That count reads the stored lists again.

| Example: native cap of two members in each group | Before | After |
|---|---|---|
| questions with an affected member | usable | blocked with `lexical_group_cap_exceeded` |
| usable sibling in the leakage group | usable | blocked through the group |

## 3. R2: a grouping belongs to the comparator that made it (T1 HIGH; D-136)

**Cause.** The key of the grouping had the name of the comparison method and nothing about its behaviour.

**Correction.** The key has `references.comparator_identity`:

- scripted comparator: digest of its outcomes in a fixed order, and its default;
- Math-Verify: method, rule, versions of Math-Verify, SymPy and its LaTeX parser, time limit, extraction and fallback;
- a class or object that replaces the comparison and inherits the description of another one, or has none, cannot be identified. Its key is new each time, so its grouping is never
  used again.

`pool.json` and the report name the comparator that was used. A checkpoint from before this correction has another key and is computed again from the grouping on. Earlier stages
are kept.

**The same defect elsewhere**, found in the review of the other keys and corrected:

| Component | What was missing |
|---|---|
| verifier and escalation | the limit on the length of their input |
| tokenizer | everything but its name; now its description with template and frame |
| embedder of the fixtures | the order of its topics, which decides |
| MinHash | the version of DataTrove, which is not in the configuration |
| deduplication configuration | the content itself, where a caller supplies it beside a digest |

A description that is missing, or inherited from something else, has the same consequence for embedder, verifiers and tokenizer as for the comparator.

## 4. The approved decisions

| Decision | Status |
|---|---|
| D1 | Recorded. DeepMath-103K and DeepScaleR-Difficulty are profiled and searched for contamination; generation and pilot stay pending. Plan and report have origin, reliability of the reference and protected overlap apart (`sources`); nothing about a dataset settles a question |
| D2 | Recorded; numbers unchanged. Measurements for each source; across sources only weighted by population, and absent if a source has no estimate (`population_weighted_eligible_fraction`, `source_weighted_neighbors_per_query`). Shortfalls are reported and not filled |
| D3 | Recorded in `configs/dedup/profile_v0.yaml`: 4,096 tokens for the complete rendered input. The plan resolves the pinned tokenizer, its files, special tokens and templates from the existing registry. The counter renders with the code of the generation. A longer question stays in the deduplication and is excluded from generation; nothing is cut. **Compliance is unverified**, because the real tokenizer is absent |
| D4 | Tuples, sets and intervals stay in the profile and pending. The report has their number and how many are eligible but for the format. No validator was built |
| D5 | The global blocker is unchanged. The report names each affected protected record with source and length, and what a future exception needs. No exception exists |
| D6 | Recorded: bounds, families, partitions and the 800 / 1,200 allocation are unchanged. Individual bounds are no simultaneous statement; a formal qualification first fixes the joint metrics and the procedure |

Not implemented, as decided: real tokenizer, validators, another backend, a simultaneous procedure.

## 5. Tests

`tests/end_to_end/test_gd_i11_corrections.py` works on files and through the real resume. Affected records are derived by grouping the signatures in plain dictionaries; blocked
questions and groups by a separate rule.

| Requirement | Test |
|---|---|
| native only, member and group, complete control | `test_a_capped_native_search_blocks_every_member_it_did_not_compare`, `test_the_comparison_without_a_cap_closes_nothing_for_this_reason` |
| DataTrove only, both, several kinds at once, with 205 real collisions | `test_a_natural_crowd_exceeds_the_caps` |
| wording or other member, usable sibling | `test_one_incomplete_member_closes_question_and_group`, `test_every_kind_of_member_and_a_sibling_close_what_depends_on_them` |
| restart; silent omission | `test_an_interrupted_search_keeps_what_it_left_out`, `test_a_usable_question_with_an_omission_counts_as_silent` |
| changed outcomes against a clean computation, byte by byte | `test_a_changed_comparator_with_the_same_name_is_not_answered_from_the_checkpoint` (five changes), `test_a_clean_run_in_one_piece_agrees_with_the_resumed_one` |
| order, history, no identity, interruption, configuration of Math-Verify | the five tests after them |
| other identities | `test_other_components_are_identified_by_what_they_do` |
| decisions | the last three tests there, and four in `tests/unit/test_gd_i1_core.py` |

## 6. Changed accepted assertions

`test_gd_i1_core.py::test_prompt_budget_is_only_ever_measured_with_a_tokenizer`: the invented tokenizer now counts the rendered input, two words more than the question, so the two budgets in the test are two higher (D3).

No other accepted assertion changed.

## 7. Adversarial verification

One read-only reviewer looked for reachable counterexamples to the four corrected invariants of both tracks, after implementation and focused tests.

| Finding | Class | Disposition |
|---|---|---|
| An embedder or verifier that replaces its method and inherits the description was answered from the checkpoint and from the cache of verdicts: 8 questions stayed usable, a clean run gave 4 | T1 Medium, D-136 | corrected in `profile.component_identity`, for key and cache; `test_an_inherited_description_of_embedder_or_verifier_is_not_believed` |
| DataTrove gives no signature to a text of fewer than three words, and nobody said so | T1 Low, D-184 | reported and blocked as `lexical_search_not_possible_too_short`; `test_a_text_too_short_for_datatrove_is_an_omission_too` |
| A subclass of the Math-Verify wrapper that starts another worker kept its identity. None exists | T4 | corrected, one word |

The last kind of gap blocks questions that the native and the semantic search did compare. That is conservative, like the rule for texts that are too long to embed.

No counterexample was found for the reported caps, the semantic directions, the protected blocker or the prompt budget.

## 8. Regression and identities

The tree was frozen before the first group: 641 files, SHA-256 of the list `003d6697045bb1d049ca8462b264133957694dfdf957aceb629545f318d38f9c`. It was the same after the last one. The groups
ran one after the other; afterwards only the reports were completed. One regression covers both increments.

| Group | Result | Accepted before |
|---|---|---|
| models, once | 4,246 passed, 2 skipped (symbolic links), one optional module skipped, 21 network tests deselected | 4,139 passed; all are there and pass |
| core, twice | 1,548 passed, equal both times | 1,531 passed; none changed |
| data, twice | 1,859 passed, equal both times | 1,812 passed; none changed |

Three things happened on the way, and their logs are in the package:

- The system stopped the runner for low memory after 145 of 186 files. The tree was unchanged, and the interrupted file was repeated in full.
- **One accepted test failed in its first run** and passed when its file was repeated in full: `test_m8_workflow_a.py::test_one_real_chain_from_generation_to_a_weighted_normalized_stream`. It is
  intermittent, and the unchanged baseline fails in this file as well (one of six runs; the final tree one of three further runs). The release id and with it the seeds differ in
  each run. The random model can end a trace at its first token; then nothing is there to store, and the test expects a stored trace. It is no part of either increment and was not changed.
- The first data run reached a time limit of the shell and overlapped the second core run. Neither counts; data 1, core 2 and data 2 were run again in sequence.

All 13 accepted identities and the resource policy `4a9ac588...` match. The workload is unchanged: TV-1 33 cases, 30 operations, at most 580 sampled tokens; references 56 / 9,430
planned, 128 / 21,276 conservative, 256 / 42,552 with retries.

## 9. What remains

- Real sources, the real tokenizer, BGE-M3 and a real verifier; see section 14 of the GD-I1 report.
- A method that code replaces on one verifier or embedder object is not noticed; a class that replaces it is. An accepted test counts calls that way. For the comparator both are refused.
- The engine of the production deduplication (`dedup/engine.py`) reports a MinHash group cap and does not block by it. It runs nothing at present; that belongs to its own increment.
- `overlength_protected` can be long on real data, because it names each record.
- No decision is needed for this increment.
