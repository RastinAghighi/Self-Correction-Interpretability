# GD-I2: production deduplication, relationship verification and release infrastructure

Baseline `6116b84` on `activations`. Date 2026-12-28. This report holds no text of a dataset.

> Corrected by GD-I2.1 (`GD_I2_1_EVIDENCE_INTEGRITY_AND_VALIDATION_CORRECTIONS_REPORT.md`) after the independent review found four defects. Where the two differ, the later report holds; the numbers below describe the state of GD-I2.

> OFFLINE, CPU, SYNTHETIC EVIDENCE. The only work on genuine evidence was the read-only reconciliation of the active inventory and the plans derived from it.
> **No model, provider, accelerator or scientific result is established by anything here.** Scientific execution remains NO-GO.

## 1. Result

1. **The active population of Version 0 is 123,967 records**, inside the expected range. It follows from the accepted evidence by record identity and can be repeated with one command.
2. **The complete path exists and runs offline**: inventory, vectors, blockwise search, recovery, lexical channels, Batch verification, conservative exclusion, grouping, release, validation, successor release.
3. **Nothing real can run.** Nine separate permissions refuse every inventory that is not synthetic, and this version cannot verify any such permission.
4. **The internal review found four defects against approved requirements and more of lower weight.** All were fixed and have regression tests (section 9).
5. **Regression:** models once, core twice, data twice; no failure, no missing test, no changed outcome (section 10).

**Recommendation:** independent offline review of this increment. The next steps with an effect outside this computer each need a decision of the researcher (section 12).

## 2. What was reused and what is new

| Part | Reused | New |
|---|---|---|
| Relationships, questions, groups, wording, references | `master_pool.py`, `relationships.py`, `references.py`, `task_context.py`, pool contracts | streaming construction in SQLite, `dedup/v0/grouping.py` |
| Lexical channels | DataTrove and native MinHash with the accepted settings | functions split so that groups can be streamed; no result changes |
| Semantic search | ranking of GD-I1 as the reference | blockwise search with exact decisions, `dedup/v0/search.py` |
| Verification | rubric, verdict contract, parser rules | request files, evidence store, submission, reconciliation, import, `dedup/v0/processing.py` |
| Release | publication rules, strict contract | second contract `contracts/scoped_release.py`, streaming validator |
| Evaluation | challenge design, metrics, statistics, projection | designs for Version 0, `dedup/v0/qualify.py` |
| State | operating-system lock, atomic files | sealed stages, `dedup/v0/state.py` |

Entry point: `selfcorr dedup v0 STEP`. Settings: `configs/dedup/v0_scope.yaml`, `v0_pipeline.yaml`, `external_processing.yaml`. Decisions: D-355 to D-363.

### Changed existing files

| File | Why |
|---|---|
| `src/selfcorr/dedup/backends.py` | the embedder and the verifier refuse what does not fit instead of cutting it; no FP16 in the older search; `UncutInputs` |
| `src/selfcorr/dedup/relationships.py` | the verifier refuses what does not fit |
| `src/selfcorr/dedup/minhash.py` | steps of both channels can be used one by one; same candidates (tests against the accepted functions) |
| `src/selfcorr/dedup_cli.py` | command `v0`; the older `run` refuses texts that may have been cut |
| `src/selfcorr/testing/acquisition_world.py` | synthetic files with supplied content |
| `README.md`, six files in `docs/`, `docs/REPOSITORY_INVENTORY.md` | decisions, architecture, roadmap, tests, links, inventory |

New: three configuration files, one contract, the package `dedup/v0` (15 files), three synthetic-test modules, six test files, this report. The archive lists every file with its digest.
**No accepted test was changed.**

## 3. Design in short

A run is a directory with one SQLite file, vector shards and a file of seals:

```
inventory -> records -> vectors -> search -> recovery -> lexical -> pairs -> verdicts -> groups -> release
```

* **Seals.** Each stage binds the count and digest of all its rows, its units, its settings and the stages before it. A flag, a file or `PRAGMA integrity_check` proves nothing. Expected units follow from the
  populations of earlier stages. A stage made under other deciding settings is never continued.
* **Search.** The score is the FP64 cosine of the stored normalized FP32 vectors, rounded to 9 decimals; equal scores go to the lower record identity. The FP32 product decides only outside a proven error bound.
  Everything near a threshold or a rank is computed again. Another device than the CPU stays blocked until equal decisions are shown on it.
* **Verification.** One canonical order of the two texts, one key over both complete texts, rubric, model, provider, settings, implementation and campaign. A lost acknowledgement is reconciled before anything is
  sent again. Exactly-once execution by a provider is not claimed.
* **Conservative exclusion.** An open question closes its canonical component and its complete leakage group. The validator derives this closure again from the published files.
* **Global blockers** stay global: missing or unsearchable protected questions, unfinished work, systematic failure of the verifier, unaccounted omissions, damaged evidence.

**Storage assumptions.** One writer, held by an operating-system lock; journal mode WAL with `synchronous=FULL`; a local disk. Paths on recognizable network file systems are refused. An unrecognizable one is a remaining risk.
Loss of power was not tested.

## 4. Reconciliation of the active inventory

Read-only, from the accepted files, 87 s. The digests of the evidence were equal before and after.

| Step | Records |
|---|---|
| Candidates of GD-P2.1 | 127,504 |
| Unique exclusions of GD-P3, with the seven quarantines | 2,568 |
| Remaining | 124,936 |
| E1 reference with gaps (listed / still retained) | 240 / 232 |
| E2 reference is an option letter | 675 / 638 |
| C6 missing attachment | 99 / 99 |
| Records with more than one of the three codes | 0 |
| Union removed | 969 |
| **Active population** | **123,967** |

| Collection | Records | | Shard | Records |
|---|---|---|---|---|
| cn_k12 | 60,266 | | 0 | 60,471 |
| olympiads | 46,346 | | 1 | 56,141 |
| aops_forum | 8,919 | | 2 | 7,355 |
| cn_contest | 6,540 | | | |
| amc_aime | 681 | | | |
| inequalities | 651 | | | |
| olympiads_ref | 400 | | | |
| number_theory | 164 | | | |

| Identity | SHA-256 |
|---|---|
| Active record ids | `21d7240933bff5d4655fc917d4d14ca247b4c0caa695b1dadd8c3d31b02997b8` |
| Inventory | `c1f3d98a24056044c1c3e93f539dc4f84256bfc5bd52b6af75b6438fdb76644e` |

* Protected: all six sources, 102,927 records, one entry per membership. Historical inventory: 1,142,472 rows, unchanged.
* 70,471 deterministic links to archived records are kept: 14,200 with an identical complete task, 27,073 with an identical question, 29,198 with the same normalized text.
* No active record has the exact or normalized text of an excluded record.
* The accepted counts are configuration (`v0_scope.yaml`), not code.
* After the review the scope also binds every row of `work.sqlite`. The three record files stayed byte-identical; only the identity of the inventory changed.

**Limit.** Statements about duplicates and leakage hold for this scope. Relationships through archived records, also indirect ones, may be unknown.

## 5. Retrieval evidence

* **Against the accepted reference:** same neighbors, counts and ranks in all 24 combinations and three directions, over several block sizes and orders.
* **At the boundary:** scores within 1e-9 of a threshold agree with exact rational arithmetic. A better neighbor whose fast value is too low is still found.
* **Truncation, corrected:** the embedding model cut at its sequence length, both verifiers cut at a character limit, the older search used FP16 on a GPU. All of these now refuse or use FP32.
* **Not corrected, but closed:** the older engine still cuts at `max_chars` before it asks for vectors. That file belongs to the identity of the accepted characterization, so it was not touched. Its command now refuses
  every text that may have been cut.
* **Recovery:** every neighbor above the selected threshold is listed for a query over its capacity. The policy with recovery has an identity of its own.

Not established: token lengths with the real tokenizer, recall, equal decisions on a GPU, throughput.

## 6. Verification, cache and permission evidence

* The request holds the two complete tasks, the rubric and the schema. Tests search it for ids, sources, protected status, answers, scores and paths.
* All seven sources have `status: unresolved`. Both sides of a pair need an approval that names provider, revision, document and expiry. It is checked at preparation and again at submission.
* A comparison that may not be sent stays required and closes both questions.
* Unusual results are covered: order, missing, repeated, unknown, wrong model, refusal, invalid JSON, cut answers, errors, expiry, lost acknowledgement, two batches for one manifest, two processes at once.
* An expired request uses no attempt. An answer uses one. A contradiction, inside one answer or between two, is never resolved by choosing a side.
* **The provider is unverified.** Interface, limits, prices, model names and capabilities are marked as assumptions. No SDK, credential or connection exists.

## 7. The refinement of D-172

The strict contract keeps its name, version and tests. The second contract, `conservative-exclusion-v1`, binds the processing evidence, the inventory, the retained and the excluded population with reasons,
every unresolved relationship with its attempts, all search gaps, groups and earlier uses.

* Compared with `build_master_pool` on random populations: same questions, groups, references and statuses. The one difference is intended: a group with an open question is closed.
* 33 consistent forgeries (all digests repaired) are refused by the validator, among them a neighbor of an open question that was moved to the retained list.
* One limit is stated openly: somebody who removes an unresolved relationship from all files *and* repairs every digest is only noticed against the processing evidence, whose seals the release names.

## 8. Demonstration and measurements

`selfcorr dedup v0 demonstrate` ran 109 steps in separate processes that share only files, in 251 s. All 19 checks held. It covers the 20 points of the acceptance list, including a stopped embedding,
search and import, a lost acknowledgement, an expired batch, escalation, contradiction, exclusion, refusal of scientific use and a successor release.
Interrupted, resumed and reordered processing gave the same release identity.

**Scale, synthetic, one process on the laptop:**

| | Small | Large |
|---|---|---|
| Records (families, protected) | 3,572 (2,000, 600) | 16,372 (9,000, 3,000) |
| Time | 15 s | 75 s |
| Peak memory | 314 MB | 403 MB |
| Run, evidence, release on disk | 34, 15, 11 MB | 153, 65, 50 MB |
| Relationships verified / canonical questions | 1,729 / 3,170 | 7,803 / 14,550 |

Largest steps of the large run: release 16.6 s, search 13.9 s, verification 11.2 s, grouping 10.1 s, lexical 10.0 s. Memory grew by 89 MB while the records grew by a factor of 4.6.
These numbers describe invented short questions with scripted vectors. They say nothing about production throughput. The search grows with the product of queries and references; at about 227,000 records it is meant for a GPU.

## 9. Internal review and planted defects

A separate reviewer read the finished implementation without write access and ran own experiments. All confirmed defects were fixed with regression tests; the same reviewer then checked the fixes.

| No. | Class | Finding | Result |
|---|---|---|---|
| 1 | T1 | a stale "not permitted" outcome survived a new permission, so unfinished work could look like a local exclusion | fixed; also when a permission ends |
| 2 | T1 | later stages accepted stages made under another configuration | fixed: `Run.settled` |
| 3 | T1 | two processes could submit one manifest | fixed: compare-and-set |
| 4 | T1 | a later verdict could resolve an answer that contradicts itself | fixed; the recheck found a second path with two answers, fixed as well |
| 5 | T2 | a manifest that may no longer be sent blocked its pairs | fixed: step `retire` |
| 6 | T2 | empty values switched comparisons of the validator off | fixed: row contracts, stricter comparisons |
| 7 | T2 | rows changed before the seal were not noticed in two stages | fixed: units compared with their rows |
| 8 | T2 | one odd provider line stopped an import | fixed |
| 9 | T2 | edited rows of `work.sqlite` could pass | fixed: all rows bound |
| 10 | T2 | the record store itself did not ask for the permission | fixed |
| 11 | T3 | other block sizes give another release identity with the same content | documented (D-360) |
| 12 | T3 | the order of imports mattered if several model names were allowed | fixed: one name |
| 13 | T3 | two points of interruption needed a repair by hand | fixed |
| 14, 15 | T3, T4 | a run could reuse its own vector files; unclear messages | fixed |
| 16 | T2 | a confirmation of absence could undo a receipt that arrived in between | fixed (recheck) |
| 17 | T3 | the end of a permission changed the release identity without another decision | fixed (recheck) |
| 18 | T2 | the validator believed the statements about earlier uses | fixed: derived again (recheck) |
| 19 | T4 | sizes of batches were part of the configuration identity | fixed (recheck) |
| 20, 21 | own | other campaigns changed a decision identity; one text could have two permissions | fixed |

The fixes of findings 16 to 19 and the second path of finding 4 were tested, but not read again by the reviewer.

**Planted defects:** 64 of 64 single defects in the final source were found by the tests. Earlier rounds missed eight; seven got new or stronger tests, one planted change had no effect and was replaced by a real one.

**Remaining observations:** none of class T1. T3-1: the cut in the older engine (section 5) can only be removed together with a new identity of the characterization.

## 10. Regression and preservation

One process at a time, with a lock, on a frozen tree of 696 files (digest `1798b207b6cd9db9...`). The tree was compared after every stage and stayed identical.

| Profile | Passed | Skipped tests | Skipped modules | Failed | Accepted before | New |
|---|---|---|---|---|---|---|
| Models, once | 5,114 | 2 | 1 | 0 | 4,865 collected at the baseline commit | 251 |
| Core, twice, equal | 2,086 | 1,964 | 58 | 0 | 1,866 passed in TV-1-P7 | 220 |
| Data, twice, equal | 2,452 | 1,726 | 53 | 0 | 2,232 passed in TV-1-P7 | 220 |

* Reconciled by test id: no earlier test is missing and none has another outcome. 21 network tests are deselected, the same as before.
* The 251 new tests are the six files of this increment. Core and data run 27 of them; the others need numpy or torch. The other 193 new ones there were added to `test_tv_p7_container.py` by the baseline commit itself.
* The two skipped tests need symbolic links; the one skipped module needs a library that cannot be installed here.
* **Interruptions:** the first data run was cut twice, once by a time limit of the shell and once by a pause that the researcher asked for. Both partial outputs are kept; the whole unit was repeated and is the run that counts.
* After the regression only this section and one line of section 1 were completed. The document, hygiene and inventory tests were repeated on the final text.
* No accepted test and no accepted assertion was changed.

**Preserved, checked by tests or digest:** TV-1 numerics and identities, resource policy and gates of the technical validation, TV-1-P7, GD-P2.1 (implementation identity `0bf8697077320e27...`), GD-P3 files, protected inventory, generation,
activation and role contracts, one generation per question, dataset registry (`9e541ff7005895fd...`).

**Identities that changed:** the descriptions of the embedder and of both older verifiers now name `overlength`. Vectors or verdicts cached under the older descriptions are not used again. No scientific evidence of that kind exists.

## 11. Operator guide

Commands run from the repository. `P` stands for a private directory outside it. **[offline]** is safe now. **[future]** needs a separate permission, is refused today with exit code 3, and is shown so that the order is known.
Exit codes: 0 done, 2 wrong input, 3 refused, 6 stopped on request.

### 11.1 Offline planning [offline]

```
selfcorr dedup v0 plan   --inventory P/inventory --out P/plan.json
selfcorr dedup v0 design --inventory P/inventory --out P/design.json
selfcorr dedup v0 demonstrate --out P/demonstration
```

`plan` lists permissions, open decisions and planning costs. It changes nothing.

### 11.2 Active inventory [offline]

```
selfcorr dedup v0 inventory --characterization P/characterization --screening P/gd-p3/manifests --data-root P/data --out P/inventory \
  --expect c1f3d98a24056044c1c3e93f539dc4f84256bfc5bd52b6af75b6438fdb76644e
```

`--expect` refuses every other result. An existing directory is never overwritten.

### 11.3 BGE-M3 [future: acquisition]

Pinned model, revision and files are in `configs/dedup/global.yaml`; the steps are in `docs/RUNPOD_DEDUP.md`. After the files were verified, measure the token lengths of all inputs first. Then record the limit as `verified`.
`embed` accepts only the scripted embedder today.

### 11.4 Bounded retrieval qualification [future: qualification, hardware]

Follow `P/design.json`: 1,000 queries; indexes of 10,000, 50,000 and 123,967; the complete protected index; three directions; 24 combinations. Show equal decisions of the accelerator and the CPU, then name that evidence in
`search.accelerator_equivalence_evidence`. Selecting `top_k` and `threshold` is a decision of the researcher.

### 11.5 Permission for external processing [future: decision]

For each source, a person reviews its terms and enters an approval in `configs/dedup/external_processing.yaml`: document, revision, providers, expiry. Public availability is no approval. `plan --permissions FILE` shows the effect offline.

### 11.6 OpenAI qualification [future: external processing, budget]

Check interface, limits, model names, structured outputs and prices with the provider. Replace the assumptions under a new `version`. Use 800 development pairs to choose, freeze the rule, then use the 1,200 acceptance pairs once.
A material change after that needs new pairs.

### 11.7 Full retrieval and verification [future: two permissions]

```
selfcorr dedup v0 records --run P/run --inventory P/inventory --config P/pipeline.yaml --characterization P/characterization --data-root P/data
selfcorr dedup v0 embed   --run P/run --inventory P/inventory --config P/pipeline.yaml
selfcorr dedup v0 search  --run P/run --inventory P/inventory --config P/pipeline.yaml
selfcorr dedup v0 recover --run P/run --inventory P/inventory --config P/pipeline.yaml
selfcorr dedup v0 lexical --run P/run --inventory P/inventory --config P/pipeline.yaml
selfcorr dedup v0 pairs   --run P/run --inventory P/inventory --config P/pipeline.yaml
```

The same command continues an interrupted step. After a changed setting, repeat the steps from the first affected one. `status` and `verify` only read. Synthetic inventories need `embed --fixture-embedder`.

### 11.8 Batches, reconciliation and recovery [future: external processing]

`EV` stands for `--evidence P/evidence --campaign NAME --permissions P/permissions.yaml`, and `RUN` for the three common options above.

```
selfcorr dedup v0 requests  RUN EV                                  what is open and what it could cost
selfcorr dedup v0 prepare   RUN EV --verifier luna                  writes files, sends nothing
selfcorr dedup v0 submit    RUN EV --manifest ID                    refused today
selfcorr dedup v0 reconcile RUN EV --manifest ID [--confirmed-absent]
selfcorr dedup v0 retire    RUN EV --manifest ID                    gives up a manifest that was never sent
selfcorr dedup v0 inspect   RUN EV
selfcorr dedup v0 import    RUN EV --batch ID
selfcorr dedup v0 resolve   RUN EV
```

* **Submission without an answer:** never submit again. Run `reconcile`. Use `--confirmed-absent` only after a person has looked at the provider's own list and no other process is submitting.
* **Submission refused because the run is busy or was changed** (GD-I2.2): nothing was sent and the manifest stays `prepared`. Let the other process end and submit again. The run has to be on a local disk and writable.
* **Expired or partial batch:** import what exists, then `prepare` again. Only open requests are prepared.
* **Next verifier:** `prepare --verifier terra` takes only pairs that `luna` left open.
* **Retention:** keep `P/evidence` as long as a release that depends on it. It holds question texts and raw answers, so it stays private. Delete provider-side files only after the import was verified; that is a separate manual decision,
  and no command does it.
* A new model name, rubric or campaign asks again. Old answers stay stored and are not used.

### 11.9 Exclusion, release, validation

```
selfcorr dedup v0 group    RUN
selfcorr dedup v0 blockers RUN
selfcorr dedup v0 release  RUN --to P/releases [--previous P/releases/OLD=P/exposure.json]
selfcorr dedup v0 validate P/releases/ID --inventory P/inventory
selfcorr dedup v0 compare  P/releases/OLD P/releases/NEW
```

Always validate with `--inventory`: only then are memberships and collections compared with the evidence. `blockers` must be empty. Every earlier release has to be named with a complete exposure record.

### 11.10 Scientific authorization [future] and pilot [future]

`validate --require-scientific` refuses every release of this version. A scientific release needs qualified retrieval, accepted verifiers, all D-185 gates and an approval of its own.
After that, `pilot P/releases/ID --inventory P/inventory` shows the design of 2,000 questions by collection and leakage group. It draws nothing for a scientific release.

## 12. Decisions needed

| Decision | Why now |
|---|---|
| External processing for each of the seven sources | without it, no pair can be sent to a provider |
| Acquisition of BGE-M3 and measurement of token lengths | every empirical step of the retrieval waits for it |
| Limit between local uncertainty and failure of the verifier (`systematic_failure`) | undecided, so it blocks every real release |
| Mechanism by which an owner approval is recognized | today none can be, by design |
| Block sizes before the full run | they are part of the release identity |

## 13. Remaining risks

* Real recall, verifier accuracy, provider behaviour, GPU equivalence, full-scale time and memory are unknown.
* Short or unusual questions may form larger lexical groups than the synthetic ones. Above 5,000 members, every member keeps a recorded gap.
* Each lexical channel is one transaction. Its temporary journal at full scale was not measured.
* Conservative exclusion may remove many questions if verifiers leave many pairs open. The share is unknown.
* Whoever can rewrite the state *and* its seal file can forge both. Against this stand the populations of the inventory and the private copy of the evidence.

## 14. Traceability of the 138 conditions

The brief states the conditions in blocks. They are numbered here in the order of their statements. "Outstanding" names what no offline test can show; "-" means nothing is outstanding. All named tests pass.
Superseding amendments: D-355 (scope, over GD-D2 for Version 0), D-356 (over D-172 for this contract only), D-357 (first route, over D-169).

| Condition | Requirement | Mechanism or reused behaviour | Evidence (`test_...`) | Outstanding |
|---|---|---|---|---|
| GA1 | Historical inventory, revisions and digests preserved | `scope.reconcile` reads the accepted files only and records every source with its rows and revision | `the_union_is_counted_by_record_and_overlaps_once` | - |
| GA2 | Historical and active inventory distinguished | `historical` and `active` are separate parts of `inventory.json`; states `active_source`, `deferred`, `retired_from_active_v0`, `protected` | `the_union_is_counted_by_record_and_overlaps_once` | - |
| GA3 | All historical records retained | no evidence file is written; hashes equal before and after | `repetition_gives_the_same_identity_and_nothing_is_overwritten` | - |
| GA4 | Deterministic overlap evidence retained | `archived_overlap.jsonl`: 70,471 links to archived records | `protected_memberships_are_kept_and_archived_overlaps_recorded` | - |
| GA5 | Missing, incomplete and unsearchable inputs accounted for | node flag `complete`, vector status, table `gap` with scope | `inputs_are_measured_completely_and_never_cut`; `equal_text_with_absent_context_is_never_decided_and_equal_tasks_share_one_node` | empirical: real tokenizer, model or accelerator |
| GA6 | Four retrieval channels reused | exact, normalized, template, DataTrove, native MinHash (`minhash.py`) and semantic search | `lexical_channels_equal_the_accepted_ones`; `the_search_equals_the_accepted_reference_in_every_cell` | empirical: real tokenizer, model or accelerator |
| GA7 | Stable pairs with every channel and direction | `candidates.consolidate`: one row per pair with its evidence by channel | `lexical_channels_equal_the_accepted_ones`; `one_entry_per_representative_pair_with_every_channel` | - |
| GA8 | Equivalence and leakage relevance separate | accepted `RelationshipVerdict`, reused | `not_equivalent_never_means_irrelevant`; `distinct_leakage_relevant_questions_share_a_group_without_merging` | empirical: provider and verifier |
| GA9 | A score establishes nothing | only a verdict or complete identity makes a relationship `verified` | `lossy_normalization_collisions_are_only_candidates`; `groups_and_statuses_equal_the_accepted_construction` | - |
| GA10 | Overflow, incomplete search and D-182 preserved | table `gap`; `required = 0` only between two protected nodes | `capped_groups_name_every_member_and_only_if_discovery_is_concerned`; `deferred_protected_pairs_are_not_asked_and_not_called_independent` | - |
| GA11 | Two levels, natural wording, protected precedence, whole groups | `grouping.store`, compared with `build_master_pool` | `groups_and_statuses_equal_the_accepted_construction` | - |
| GA12 | Earlier exclusions, quarantines and Q1-Q3 integrated | `scope.reconcile` | `the_union_is_counted_by_record_and_overlaps_once`; `a_quarantined_record_cannot_come_back` | - |
| GA13 | An excluded record is never generated from | excluded records are not in the active inventory; `records` refuses others | `a_quarantined_record_cannot_come_back`; `records_that_are_not_those_of_the_inventory_are_refused` | - |
| GA14 | Another eligible original wording may stand in | policy `approved-natural-wording-v1`, reused | `the_wording_is_an_eligible_original_and_never_repaired` | - |
| GA15 | Other diagnostic records preserved | only the three approved codes exclude | `the_union_is_counted_by_record_and_overlaps_once` | - |
| GA16 | No rewriting, repair or replacement | wording is a stored original or the question is closed | `the_wording_is_an_eligible_original_and_never_repaired` | - |
| GA17 | One natural generation, outcome-blind allocation | unchanged contracts; the pilot design knows no outcome | `the_pilot_design_is_group_aware_and_leaves_used_questions_out`; `outcome_blind_deterministic_group_level_allocation` | future scientific permission |
| GA18 | Deterministic, bounded, resumable, intact | `state.State`: units, seals, seal file | `interrupted_and_reordered_runs_give_the_same_content`; `the_identity_does_not_depend_on_time_order_or_interruption` | empirical: scale |
| GA19 | Production readiness and noncircular qualification | unchanged gates (D-185, D-326) | `dedup_gates_have_no_circular_or_unrelated_prerequisites` | future scientific permission |
| GA20 | Immutable validated release and separate authorization | `release.publish`, `release.require_scientific` | `status_is_four_separate_statements_and_scientific_use_is_refused`; `every_scientific_operation_is_refused_by_itself` | future scientific permission |
| IA1 | Universe fixed before any outcome | the scope file; no outcome is an input | `the_approved_scope_names_the_accepted_evidence` | - |
| IA2 | NuminaMath-1.5 is the only active source | `active_source` | `the_approved_scope_names_the_accepted_evidence`; `an_inconsistent_scope_is_no_scope` | - |
| IA3 | DeepMath deferred | `deferred` | `the_approved_scope_names_the_accepted_evidence` | - |
| IA4 | DeepScaleR retired; both preserved | `retired`; historical rows checked | `the_approved_scope_names_the_accepted_evidence`; `an_inconsistent_scope_is_no_scope` | - |
| IA5 | All eight collections | counts by collection from the acquired files | `the_collection_of_every_record_has_to_be_known`; `the_approved_scope_names_the_accepted_evidence` | - |
| IA6 | Evidence anchors verified | `EvidenceAnchors`, now also all rows of `work.sqlite` | `wrong_identities_of_source_frame_and_characterization`; `any_edited_row_of_the_characterization_is_refused` | - |
| IA7 | 2,568 exclusions with the seven quarantines | header, entries and remaining population compared | `missing_and_edited_screening_evidence_is_refused`; `a_quarantined_record_cannot_come_back` | - |
| IA8 | Union of three codes by identity after earlier exclusions | set union over record ids | `the_union_is_counted_by_record_and_overlaps_once`; `a_wrong_union_or_scope_is_refused` | - |
| IA9 | Exact population, range, collections, shards; protected complete | 123,967, section 4 | `edited_report_missing_database_and_lost_protected_source`; `an_incomplete_protected_inventory_is_refused` | - |
| IA10 | Search across active and complete protected inventory | three directions over all nodes | `every_scientific_operation_is_refused_by_itself`; `the_search_equals_the_accepted_reference_in_every_cell` | future scientific permission |
| IA11 | Full-inventory deterministic evidence preserved | links to archived records in the inventory | `protected_memberships_are_kept_and_archived_overlaps_recorded` | - |
| IA12 | Work shared only for identical complete context; memberships kept | node = byte-identical complete task | `equal_text_with_absent_context_is_never_decided_and_equal_tasks_share_one_node` | - |
| IA13 | Archived-only relationships may be unknown | `limits` of inventory and release | `protected_memberships_are_kept_and_archived_overlaps_recorded`; `the_approved_scope_names_the_accepted_evidence` | stated limit |
| IA14 | Reconciliation before an expansion | `lineage.expansion_plan`, `lineage.carry` | `the_plan_of_an_expansion_counts_and_decides_nothing` | future scientific permission |
| IA15 | Vectors, answers and restrictions preserved | content keys; uses follow the records | `vectors_are_reused_only_under_the_same_identity`; `earlier_uses_survive_a_new_grouping` | - |
| IA16 | Pilot size, one generation, annotation plan | constants and contracts unchanged; pilot design of 2,000 | `the_pilot_design_is_group_aware_and_leaves_used_questions_out` | future scientific permission |
| SR1 | Pinned BGE-M3 and artifact verification | configuration equals `global.yaml`; existing file checks | `the_shipped_settings_select_nothing_and_cannot_run`; `the_local_encoder_equals_the_first_token_state_and_cuts_nothing` | empirical: real tokenizer, model or accelerator |
| SR2 | No alternative model, sparse or ColBERT | `representation: dense` is the only value | `invalid_settings` | - |
| SR3 | Complete inputs measured with the real tokenizer | `vectors.store` counts tokens before encoding | `inputs_are_measured_completely_and_never_cut` | empirical: real tokenizer, model or accelerator |
| SR4 | 4,096-token limit separate | embedding limit is its own setting | `inputs_are_measured_completely_and_never_cut`; `the_budget_ends_at_exactly_the_last_token` | - |
| SR5 | Silent truncation corrected | `UncutInputs`, `_refuse_overlength`, both verifiers refuse | `a_text_that_may_have_been_cut_is_refused`; `verifiers_send_complete_questions_or_nothing`; `the_model_embedder_measures_tokens_and_never_cuts` | T3-1 below |
| SR6 | Unsearchable is recorded; protected blocks | `too_long` gives a `global` gap for a protected node | `global_blockers_are_never_treated_as_local`; `a_local_search_gap_closes_its_group` | empirical: real tokenizer, model or accelerator |
| SR7 | Blockwise exhaustive search with existing PyTorch | `search.search_block`: query and reference blocks | `the_search_equals_the_accepted_reference_in_every_cell` | empirical: real tokenizer, model or accelerator |
| SR8 | No quadratic matrix, no candidates in memory | rows go to SQLite by unit | `a_larger_population_passes_through_real_files_and_databases` | empirical: scale |
| SR9 | FP32 shards with identities; no reduced precision | shard entries bind content, rows, shape, type, configuration | `only_the_cpu_is_qualified_and_reduced_precision_is_off`; `damaged_and_substituted_shards_are_noticed` | empirical: real tokenizer, model or accelerator |
| SR10 | Unusable vectors and shards rejected | `vectors.normalized`, `open_shards` | `bad_vectors_are_refused`; `damaged_and_substituted_shards_are_noticed` | - |
| SR11 | Exact score, rounding, ties, self match | FP64 cosine of stored FP32, 9 decimals, lower identity first (D-359) | `small_capacities_ties_and_complete_recovery`; `scores_at_a_threshold_are_decided_exactly` | - |
| SR12 | Boundary treatment and differential tests | proven bound; recomputation inside it | `a_better_neighbor_in_a_later_block_survives_the_error_of_the_fast_value`; `the_fp32_bound_holds_and_a_wrong_device_is_noticed`; `interrupted_and_reordered_runs_give_the_same_content` | empirical: real tokenizer, model or accelerator |
| SR13 | Three directions with own capacity | `DIRECTIONS` | `the_search_equals_the_accepted_reference_in_every_cell`; `joint_search_loses_what_the_separate_search_finds` | - |
| SR14 | Lexical channels and GD-I1.1 protections | `minhash.py` split without a change of results; D-362 | `lexical_channels_equal_the_accepted_ones`; `native_pairs_beyond_the_cap_are_complete`; `a_text_too_short_for_datatrove_is_an_omission_too` | - |
| SR15 | Grid of 24 | configuration | `the_shipped_settings_select_nothing_and_cannot_run`; `the_shipped_design_has_the_approved_sizes` | - |
| SR16 | Nothing selected | `selected: null` stops a real run | `the_shipped_settings_select_nothing_and_cannot_run` | empirical: real tokenizer, model or accelerator |
| SR17 | Every neighbor above a threshold counted | `hit.above`, independent of the kept list | `small_capacities_ties_and_complete_recovery` | - |
| SR18 | Bounded complete recovery | `search.recover` | `small_capacities_ties_and_complete_recovery` | empirical: scale |
| SR19 | The policy with recovery is another policy | `search.candidate_policy` | `the_policy_with_recovery_has_its_own_identity_and_needs_a_decision` | empirical: real tokenizer, model or accelerator |
| SR20 | Incomplete recovery blocks; transactional storage | `crowded` becomes a gap, global for protected queries | `an_incomplete_recovery_stays_a_gap` | - |
| SR21 | Seed 20261225, 1,000 queries | `qualify.retrieval_design` | `the_shipped_design_has_the_approved_sizes` | future scientific permission |
| SR22 | Nested indexes; complete population as the last | 10,000, 50,000 and 123,967; shortfall 76,033 | `the_retrieval_design_is_nested_proportional_and_repeatable`; `the_shipped_design_has_the_approved_sizes` | future scientific permission |
| SR23 | Weights, strata and later measurements | list of measures; weighted means without binomial bounds | `the_workload_separates_measured_from_unknown`; `the_retrieval_design_is_nested_proportional_and_repeatable` | empirical: real tokenizer, model or accelerator |
| SR24 | L40S provisional; profiling is no production | device other than CPU needs equivalence evidence | `only_the_cpu_is_qualified_and_reduced_precision_is_off` | empirical: real tokenizer, model or accelerator |
| VE1 | Definitions unchanged | accepted contracts and rubric text | `a_request_holds_the_two_tasks_and_nothing_about_them` | empirical: provider and verifier |
| VE2 | Both dimensions for every relationship | verdict schema; identity by D-177 | `unusable_answers_decide_nothing_and_are_escalated_after_the_attempts` | - |
| VE3 | Equivalence implies relevance, with provenance | `derived_from_equivalence`, reused | `derived_leakage_relevance_keeps_its_logical_provenance` | - |
| VE4 | Non-equivalence is no irrelevance | state `uncertain` if one side is open | `not_equivalent_never_means_irrelevant` | - |
| VE5 | Uncertainty, contradictions and evidence preserved | `verdict.attempts`, `unresolved.jsonl` | `escalation_decides_only_what_is_open`; `a_self_contradiction_survives_a_second_answer` | - |
| VE6 | No decision by score | scores are evidence only and never sent | `a_request_holds_the_two_tasks_and_nothing_about_them` | - |
| VE7 | Primary and selective escalation | `Verification.walk` | `escalation_decides_only_what_is_open` | empirical: provider and verifier |
| VE10 | Short structured outputs | JSON schema in the request | `a_request_holds_the_two_tasks_and_nothing_about_them` | empirical: provider and verifier |
| VE11 | Reasoning settings only where supported | `Capabilities`; null is never sent | `a_request_holds_the_two_tasks_and_nothing_about_them` | empirical: provider and verifier |
| VE12 | Complete task content | `records.render_task`; missing context is `missing_context` | `equal_text_with_absent_context_is_never_decided_and_equal_tasks_share_one_node`; `a_pair_that_does_not_fit_is_named_and_never_cut` | - |
| VE13 | Answers, sources, status and scores left out; text is data | fixed fields of the request | `a_request_holds_the_two_tasks_and_nothing_about_them` | empirical: provider and verifier |
| VE14 | Escalation without erasing; D-182 | contradictions stop the chain (D-361) | `a_self_contradiction_is_never_resolved_by_choosing_a_side`; `deferred_protected_pairs_are_not_asked_and_not_called_independent` | - |
| VE15 | Duplicate work consolidated | one key per pair of complete texts | `answers_are_reused_only_under_an_identical_key` | - |
| VE16 | Cache keys bind everything | `verifier_identity`, `judgment_key` | `answers_are_reused_only_under_an_identical_key`; `a_changed_task_text_is_another_judgment` | - |
| VE17 | Documented order of the pair | digest order of the texts | `order_of_the_pair_and_repetition_do_not_change_the_request` | empirical: provider and verifier |
| VE18 | Reuse without a second cost | evidence store shared by runs | `answers_are_reused_only_under_an_identical_key` | - |
| VE19 | Transactional, resumable, asynchronous | manifests, receipts, imports in transactions | `partial_expired_out_of_order_and_interrupted` | empirical: provider and verifier |
| VE20 | Usage, rates and needs measurable | `spending`, `plan` | `a_duplicate_batch_is_imported_with_its_costs_and_changes_nothing`; `the_workload_separates_measured_from_unknown` | empirical: provider and verifier |
| VE21 | Bases of numbers distinguished; no new cutoff | `basis` of every quantity | `the_workload_separates_measured_from_unknown`; `projection_by_hand_and_unknown_inputs_stay_unknown` | empirical: provider and verifier |
| VE22 | Composition of the challenge set | `profile_v0.yaml`, unchanged | `the_draft_design_states_the_approved_numbers_and_admits_nothing` | challenge data |
| VE23 | 800 and 1,200 pairs, separated families | `challenge.py`, reused | `related_families_cannot_cross_the_partitions`; `the_draft_design_states_the_approved_numbers_and_admits_nothing` | challenge data |
| VE24 | Audit of 200 pairs; no automatic truth | `qualify.audit_design` | `the_audit_design_covers_retrieved_pairs_only`; `labels_must_fit_their_category` | future scientific permission |
| VE25 | Separate reports by role and subgroup | `profile.evaluate`, reused | `verification_metrics_by_hand`; `planted_verifier_faults_are_all_noticed` | challenge data |
| VE26 | Provisional targets; nothing silent | unchanged; unresolved pairs always listed | `acceptance_is_frozen`; `a_consistent_forgery_does_not_pass` | - |
| VE27 | Family-aware inference; no bound for weighted samples | `statistics.py`, reused | `variants_of_one_family_are_one_trial_and_unknown_families_support_nothing`; `lower_bound_solves_the_exact_binomial_equation` | - |
| VE28 | Frozen all-must-pass rule | `freeze_acceptance`, `judge_acceptance` | `the_frozen_rule_needs_every_metric_and_fresh_evidence` | challenge data |
| VE29 | Selection, development, acceptance separate; fresh evidence | one frozen identity; `looked_before` refuses | `the_frozen_rule_needs_every_metric_and_fresh_evidence`; `n_acceptance_is_separate_and_used_under_one_identity` | - |
| VE30 | D-326; no larger audit | unchanged | `dedup_gates_have_no_circular_or_unrelated_prerequisites` | - |
| BA1 | OpenAI Batch as first route | `external_batch`, `OpenAIBatchTransport` | `the_real_transport_speaks_the_assumed_interface` | empirical: provider and verifier |
| BA2 | Three candidate models | `v0_pipeline.yaml` | `the_shipped_settings_select_nothing_and_cannot_run` | empirical: provider and verifier |
| BA3 | None accepted | `accepted` can only be false | `invalid_settings`; `the_shipped_settings_select_nothing_and_cannot_run` | empirical: provider and verifier |
| BA4 | Self-hosted fallback interfaces kept | `fallback` chain; no new stack | `escalation_decides_only_what_is_open` | empirical: provider and verifier |
| BA5 | Retrieval independent of the provider | stages before `verdicts` know no verifier | `a_changed_setting_takes_back_exactly_what_depends_on_it` | - |
| BA6 | Selection only after qualification and approval | open decision, blocks | `the_shipped_settings_select_nothing_and_cannot_run` | future scientific permission |
| BA7 | Permission by source | `external_processing.yaml`: all unresolved | `the_shipped_permissions_allow_nothing`; `both_sides_need_an_approval_that_applies` | future scientific permission |
| BA8 | Both endpoints; missing, expired, other revision block | `ExternalProcessing.problem`, checked again before a submission | `both_sides_need_an_approval_that_applies`; `a_permission_that_ends_after_preparing_stops_the_submission`; `a_changed_permission_is_a_changed_decision` | - |
| BA9 | No omitted comparison; other routes possible | a forbidden pair stays required and closes both questions | `a_forbidden_comparison_excludes_both_questions` | future scientific permission |
| BA10 | Operations gated one by one | `requests, prepare, retire, submit, reconcile, inspect, import, resolve` | `the_workflow_through_the_command_line`; `a_real_submission_is_impossible`; `an_unsendable_manifest_is_retired_and_its_permitted_pairs_go_on` | future scientific permission |
| BA11 | Requests, limits and irregular results | `prepare`, `check_request_file`, `import_results` | `limits_are_applied_to_the_real_bytes`; `invalid_request_files`; `strange_lines_never_cost_the_other_answers`; `only_one_of_two_processes_submits_a_manifest`; `receipts_and_batches_cannot_be_swapped` | empirical: provider and verifier |
| BA12 | Contents of the evidence | `response`, `task`, `verifier`, `receipt` with row digests | `edited_evidence_is_noticed`; `a_duplicate_batch_is_imported_with_its_costs_and_changes_nothing` | - |
| BA13 | Replay is no rerun; mutable names bound to a campaign | `campaign` in the identity; first returned name frozen | `a_mutable_alias_is_frozen_at_its_first_answer` | empirical: provider and verifier |
| BA14 | No inherited acceptance; retention documented | keys; section 11.8 | `answers_are_reused_only_under_an_identical_key`; `other_campaigns_do_not_change_the_decisions` | - |
| BA15 | Volume, tokens, rates, cost measurable | `spending`, `qualify.workload` | `the_workload_separates_measured_from_unknown` | empirical: provider and verifier |
| BA16 | Planning prices are no quotation | `planning_assumption` | `the_shipped_settings_select_nothing_and_cannot_run` | empirical: provider and verifier |
| BA17 | Reasoning tokens are billed output | stored separately, contained in the output | `a_duplicate_batch_is_imported_with_its_costs_and_changes_nothing` | empirical: provider and verifier |
| BA18 | Separate permissions | nine operations in `scope.OPERATIONS` | `every_scientific_operation_is_refused_by_itself`; `the_shipped_permissions_allow_no_source_and_no_operation` | future scientific permission |
| GR1 | Historical and active inventory integrated | `scope.py`, `records.py` | `the_union_is_counted_by_record_and_overlaps_once` | - |
| GR2 | Transitive bindings | each seal binds the seals before it | `changed_rows_and_invented_completion_are_noticed`; `a_changed_seal_file_is_noticed` | - |
| GR3 | Edited evidence refused | file and row digests | `missing_and_edited_screening_evidence_is_refused`; `any_edited_row_of_the_characterization_is_refused` | - |
| GR4 | Stale and incomplete evidence refused | identities, populations | `wrong_identities_of_source_frame_and_characterization`; `stages_of_another_configuration_are_never_continued` | - |
| GR5 | Substituted evidence refused | places and digests compared with the acquired files | `records_that_are_not_those_of_the_inventory_are_refused`; `a_state_belongs_to_one_inventory_and_one_implementation` | - |
| GR6 | Private evidence outside the repository | `outside_repository` | `nothing_private_goes_into_the_repository` | - |
| GR7 | Grouping with bounded memory | union-find with 4 bytes per node, rest in SQLite | `a_larger_population_passes_through_real_files_and_databases` | empirical: scale |
| GR8 | Level 1: equivalence components | `grouping.store` | `groups_and_statuses_equal_the_accepted_construction` | - |
| GR9 | Level 2: leakage groups; direct and transitive evidence | `lifted`, justification ids | `groups_and_statuses_equal_the_accepted_construction`; `conflicting_leakage_between_the_same_questions_joins_and_is_reported` | - |
| GR10 | Memberships, locators, claims, provenance | accepted contracts; compared with the inventory | `other_inventory_other_name_and_changes_after_loading`; `a_consistent_forgery_does_not_pass` | - |
| GR11 | Original wording, seed, no synthesis; D-171 | policy unchanged | `the_wording_is_an_eligible_original_and_never_repaired`; `reference_claims_agreement_disagreement_and_resolution` | - |
| GR12 | Contradictions inside components block | `inconsistent_equivalence_evidence` | `contradictions_references_and_protection_close_groups` | - |
| GR13 | Diagnostics without splitting | `grouping.diagnose`, `structure`, `bridges` | `bridges_and_chains_against_removal` | empirical: scale |
| GR14 | Strict contract kept, second contract versioned | `contracts/scoped_release.py` (D-356) | `the_strict_contract_keeps_its_meaning` | - |
| GR15 | Endpoints, components, groups, closure | `grouping._close` | `uncertainty_closes_both_endpoints_and_their_complete_groups_and_nothing_more`; `a_local_search_gap_closes_its_group` | - |
| GR16 | Unresolved evidence with reasons and attempts kept | `unresolved.jsonl`, bound by count and digest | `a_dropped_unresolved_pair_needs_the_processing_evidence_to_be_seen` | - |
| GR17 | Independent validation; not a filtered manifest | `release._check` derives the closure from the files | `a_consistent_forgery_does_not_pass`; `empty_values_do_not_switch_a_comparison_off` | - |
| GR18 | Global blockers stay global | `release.global_blockers` | `global_blockers_are_never_treated_as_local`; `unfinished_verification_is_no_local_uncertainty` | future scientific permission |
| GR19 | SQLite and existing mechanisms | one file per run, one for the evidence | `changed_rows_and_invented_completion_are_noticed` | - |
| GR20 | Streaming, transactions, checkpoints by operation | units with digests | `a_changed_setting_takes_back_exactly_what_depends_on_it` | empirical: scale |
| GR21 | Completeness that can be checked independently | expected units from the populations; `work.sqlite` by all rows | `records_changed_before_the_seal_are_noticed`; `lexical_rows_changed_before_the_seal_are_noticed`; `any_edited_row_of_the_characterization_is_refused` | - |
| GR22 | Missing, extra, substituted rows and false completion | `State.require`, `State.verify` | `changed_rows_and_invented_completion_are_noticed` | - |
| GR23 | Storage assumptions; no unknown network drive | module text of `state.py`; `network_file_system` | `wrong_directories_and_foreign_inventories` | recognizable network drives only |
| GR24 | Interruption and safe continuation | `--stop-after`, exit code 6 | `an_interrupted_creation_can_be_repeated`; `groups_are_rebuilt_after_an_interruption_and_changes_are_noticed`; `partial_expired_out_of_order_and_interrupted` | - |
| GR25 | Release built and validated in a stream | sorted files; validation in a temporary database | `a_larger_population_passes_through_real_files_and_databases` | empirical: scale |
| GR26 | Established contracts reused | `CanonicalQuestion`, `LeakageGroup`, `QuestionRelationship` | `groups_and_statuses_equal_the_accepted_construction` | - |
| GR27 | Checks before, after and on every later read | `validate`, `load` | `truncated_missing_and_foreign_files`; `other_inventory_other_name_and_changes_after_loading` | - |
| GR28 | Transactional publication; conflicts; immutability | copy, validate, rename, read again | `interrupted_repeated_and_conflicting_publication` | - |
| GR29 | Statuses kept apart | `release.status` | `status_is_four_separate_statements_and_scientific_use_is_refused` | future scientific permission |
| GR30 | D-183 across versions | `lineage.carry`; derived again by the validator | `earlier_uses_survive_a_new_grouping`; `uses_of_records_outside_the_new_scope_are_kept`; `a_new_release_beside_unnamed_earlier_ones_is_refused` | - |
| GR31 | Pilot downstream, outcome-blind, by group | `qualify.pilot_design`; a draw only for synthetic releases | `the_pilot_design_is_group_aware_and_leaves_used_questions_out` | future scientific permission |
| GR32 | D-185, D-326; no new signing | no trusted owner identity exists; all nine operations refuse | `every_scientific_operation_is_refused_by_itself`; `no_state_is_created_for_a_genuine_inventory` | future scientific permission |
