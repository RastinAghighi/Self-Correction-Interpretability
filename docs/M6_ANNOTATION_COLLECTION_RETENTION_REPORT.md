# M6 Report: Annotation, Collection Control and Retention Safety

Date: 2026-12-20. Branch `activations`, baseline HEAD `6d4578c` (M5-P3 published). Status: **implemented
offline, pending owner and independent source review.** The work is uncommitted. The owner performs every Git
write.

## 1. Executive summary and offline/scientific readiness distinction

M6 turns the M3-M5 outputs into versioned research populations without altering or regenerating any accepted
trace. It covers the following, each as an immutable, content-identified record kept in a separate dimension:

* authoritative indexed collection history (D-206 mechanism);
* annotation of accepted revised `ReasoningTrace` records, with immutable history and frozen per-release
  selection;
* fixture-level human workflow planning and adjudication;
* a prefix-only causal step-boundary detector, with fixed-interval and every-token selectors alongside it;
* P1-P5 task eligibility intersected with verified original availability;
* group- and lifecycle-safe research populations, including nested balanced final evaluation;
* an outcome-blind natural SAE reservoir;
* adequacy accounting, collection rounds and stopping;
* bounded scheduling;
* unresolved-candidate review;
* coordinate-scoped retention obligations;
* fresh streaming copy verification;
* verified subset repacking;
* read-only storage inventory;
* dry-run release planning and simulation;
* missingness reports and six-level readiness.

**Offline engineering status: GO for owner review.**

* Every M6-D1..D12 requirement has an implementation and tests on synthetic and tiny-model fixtures.
* The full suite passes (section 20).
* No existing test was modified.

**Scientific status: NO-GO, unchanged.**

* No pretrained model, GPU, paid service, real human annotation, production judge, production collection or
  release was run.
* No real-model empirical gate is satisfied. Synthetic evidence cannot satisfy one (D-257).
* Release execution is unavailable in every entry point, even with a structurally valid authorization.
* All empirical thresholds, sizes, quotas and ratios remain unset.

## 2. Baseline verification

| Check | Result |
|---|---|
| Branch / HEAD | `activations` / `6d4578c` ("add activation storage and recovery"), M5-P3 published |
| Working tree at start | clean apart from the unrelated stray file `tatus --short`, which is untouched throughout M6 |
| Baseline suite (repository) | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default`: **1457 passed, 1 skipped, 21 deselected, exit 0, no warnings**, 555 s |
| Baseline suite (pristine export of `6d4578c`, `git archive`) | 1456 passed, 2 skipped, 21 deselected, exit 0, 420 s |

The two baseline counts reconcile. In a non-Git export, `test_repository_has_no_blocking_findings` skips by
design ("not a Git work tree"). This is the only difference, and the repository count equals the expected
1,457 / 1 / 21. No discrepancy was found.

## 3. Existing architecture audit (findings that shaped M6)

* **Collection history.** `NaturalCollectionStore.put_assignment` scans every assignment record per insertion.
  Run recovery and the final audit re-read the whole history (D-206).
* **Annotation.** The annotation pipeline, human tasks and `ProbeLabelSet` were built around legacy
  `GenerationTrace` and `trc_` identities. No association existed between an accepted `rtrace_` and an
  annotation version, and there was no release-level selection.
* **Annotation eligibility.** `annotation/eligibility.py` gates primary probes on replay-oriented roles
  (`technical_activation_replay`). Under D-249 it must not gate the revised original-activation experiment, so it
  is kept unchanged for its historical roles and bypassed by `research.eligibility`.
* **Anchor selection.** `labels.anchors_for` with `segment_end` is retrospective: it uses the segmentation of the
  whole trace. It is kept for description, and M6 adds a prospective detector instead.
* **Copy verification.** `copying.verify_existing_copy` materialized complete layers. This was the known M5-P3
  limitation. `check_release` relied on record metadata.
* **Latent concurrency bug.** `annotation.pipeline.RawResponseStore.put` used one fixed temporary file name, so
  two workers storing the same raw response raced on Windows (`PermissionError`). It was reproduced under threaded
  annotation and corrected (D-261).
* **Reusable without change.** Lifecycle contracts (D-161 partitions), `DerivedEvaluationPopulation` (D-162),
  `PositionSet`, the M5 writer and reader, the unified acceptance validator and operation readiness.

## 4. Mapping of M6-D1..D12 to decision-register entries

The register's last entry was D-245. M6 uses D-246..D-263, recorded individually: owner decisions are separate
from engineering choices.

| Owner decision | Register | Engineering choices |
|---|---|---|
| M6-D1 annotation pipeline integration | D-246 | D-259 (revised subject, history records), D-261 (raw-response correction) |
| M6-D2 human annotation and judge validation | D-247 | - |
| M6-D3 exact-token alignment, causal boundaries | D-248 | D-260 (detector v1 rules) |
| M6-D4 task-specific eligibility and missingness | D-249 | D-263 |
| M6-D5 research populations and leakage | D-250 | - |
| M6-D6 natural SAE reservoir | D-251 | D-261 (algorithms) |
| M6-D7 adequacy, rounds, stopping | D-252 | - |
| M6-D8 retry and unresolved completions | D-253 | - |
| M6-D9 bounded scheduling and backlogs | D-254 | D-261 (scheduler) |
| M6-D10 hybrid retention and release safety | D-255 | D-262 |
| M6-D11 indexed authoritative collection store | D-256 | D-258 |
| M6-D12 population accounting and readiness | D-257 | D-263 |

The following existing entries received dated refinements (2026-12-20); the original wording is preserved:

* D-145 and D-147: causal boundary selection.
* D-149, D-164 and D-227: conditional last-copy release, with execution unavailable.
* D-206: mechanism implemented; the production requirement is preserved.
* D-207: reuse mechanism.

## 5. Implemented contracts and architecture

New records (all `Record` subclasses, content-derived ids, timezone-aware timestamps):

| Record | Prefix | Module |
|---|---|---|
| `AnnotationRequestRecord`, `AnnotationVersionRecord`, `AnnotationSelectionRecord` | `annreq_`, `annver_`, `annsel_` | `contracts/annotation_history.py` |
| `HumanWorkflowPlanRecord` | `hwplan_` | `annotation/human_workflow.py` |
| `AnchorSetRecord` (with `SelectorRef`) | `anchset_` | `contracts/causal_positions.py` |
| `TaskEligibilityRecord`, `ResearchPopulationRecord`, `SaeReservoirRecord`, `CollectionRoundRecord`, `UnresolvedReviewRecord`, `MissingnessReport` | `telig_`, `rpop_`, `saeres_`, `cround_`, `urev_`, `mrep_` | `contracts/research.py` |
| `RetentionObligationEvent`, `CopyVerificationRecord`, `ActivationSubsetRecord`, `RetentionPlan`, `ReleaseSimulation` | `robl_`, `cverif_`, `asub_`, `rplan_` | `contracts/retention_obligations.py` |

Every policy-dependent record carries a `PolicyRef` (id, version, `provisional`, params). The provisional policies
are:

* `natural-termination-convention` v1;
* the population policies;
* `sae-natural-reservoir` v1;
* `unresolved-candidate-review` v1;
* the detector `prefix-step-boundary` `v1-provisional`.

Changes to existing modules are additive (`git diff 6d4578c --stat -- src`: 11 files, +147/-29):

* `natural.py`:
  * the plain store refuses to write an indexed history;
  * run-scope hooks `collection_scope` and `final_audit` preserve the M3-M5 behaviour for the plain store.
* `trace_annotation.py`, `probe_labels.py` and `human_validation.py` accept `rtrace_` subjects. Legacy records
  validate unchanged.
* `pipeline.py`:
  * the annotation record carries `revised_subject`;
  * the raw-response temporary-name correction.
* `copying.py`:
  * verification streams;
  * subsets are refused as backup or full-copy evidence.
* `activation_storage.py` and `backend.py`: representation kind `verified_subset` and store role
  `retention_subset`.
* `ids.py`: new prefixes.
* `generation_fixtures.store_for(indexed=)`.

The architecture diagram is in `docs/ARCHITECTURE.md` ("M6 annotation, collection and retention").

## 6. Authoritative indexing and recovery (M6-D11, D-256, D-258)

**Authority.** The filesystem records remain the one authoritative history. `IndexedCollectionStore` is the same
`NaturalCollectionStore` layout and adds two things:

* **Question claims.** `claims/<question>.json` is created by exclusive hard-link before the assignment record.
  A second assignment for a canonical question is refused by the filesystem, so a missing, stale or deleted index
  row cannot admit a duplicate generation (tested by deleting rows and by stale rebuilds).
* **A derived SQLite index.** `storage/evidence_index.py` indexes assignments, claims, attempt lifecycle records,
  completions and acceptance markers. Each row binds the payload SHA-256 of its evidence file.

**Publication protocol: intent, then evidence, then apply.**

1. A pending intent row is written in one transaction.
2. The evidence file is published exclusively.
3. The row is applied and the intent deleted in one transaction.

A session that did not close cleanly is reconciled before use:

* an intent without a file is dropped;
* an intent with a matching file is applied;
* a different digest is a conflict, and the store fails closed.

A lost acknowledgement is harmless, because publication is idempotent for identical bytes. `verify_index` is
two-way: every row against its file bytes, and every evidence file against a row. Neither row counts, timestamps
nor database validity is treated as proof. `rebuild_index` reconstructs the index from evidence and leaves the
history unchanged.

**Crash tests.**

* In-process exceptions at `after_intent`, `after_evidence` and `after_apply`.
* Real child-process termination at the same seams for assignments (`testing/m6_crash.py`, exit code 17), for
  annotation-version publication and for obligation events.

All reconcile to a consistent, verified history in which the duplicate stays refused.

**Scope.**

* A collection run recovers and audits only its scope: the given assignments plus those with open history, found
  by indexed lookup.
* `audit_indexed_store` streams the full history in bounded batches.
* Insertion performs no scan of prior assignments; a test counts record loads.
* An existing plain history migrates with `enable_index()`. After that, plain writers are refused.

**Guarantee scope.** Process crashes on one local filesystem. The guarantees do not cover OS crashes or power loss
(D-231, D-239), network filesystems or concurrent writers. There is no distributed coordination and no second
authority.

## 7. Annotation lifecycle integration (M6-D1, D-246, D-259)

**Subject binding.**

* `accepted_subject(store, assignment, pool)` admits only assignments whose acceptance passes the unified
  validator. It returns a `RevisedTraceSubject`, the duck-typed view that the existing pipeline annotates.
* `RevisedAnnotationSubject` binds the annotation to the exact trace: id, trace digest, original prompt and
  generated ids, problem and question, protocol, role and leakage group.
* The existing taxonomy, judge protocol, verification and escalation are reused. There is no parallel taxonomy.

**History.**

* `AnnotationHistoryStore` uses the same intent, evidence and apply index protocol.
* Requests are keyed by trace, trace digest, configuration digest and reference condition. A missing reference
  condition is never downgraded.
* Versions are idempotent; different content for the same basis is refused as `AnnotationConflict`.
* `supersede` writes a new version that names the version it supersedes and a reason. The old version stays
  readable.
* `select_authoritative` writes a frozen `AnnotationSelectionRecord` per release:
  * it prefers human adjudication over the automated judge;
  * it never picks among conflicting versions;
  * it records gaps (`pending`, `not_annotated`, `conflicting_versions`, `not_accepted_by_policy`).
* A corrected annotation creates a new version and a new selection. Frozen selections never change.

**Lifecycle independence.**

* Annotation runs without activation data: the end-to-end test asserts that the activation store tree is
  byte-identical before and after annotation.
* Failure, abstention and pending states never regenerate the trace.
* Resume is idempotent: existing versions are skipped.
* `annotate_accepted` publishes in scientific order in the calling thread, whatever the scheduler's completion
  order.

**Alignment.** A semantically valid annotation without verified token alignment is `semantic_only`. It never
becomes original-activation eligible.

## 8. Human annotation and judge acceptance workflow (M6-D2, D-247)

**Planning.**

* `plan_human_workflow` produces a `HumanWorkflowPlanRecord` with `planning_provisional=True` and
  `execution="refused_in_m6"`.
* It reuses the existing assignment machinery: purposes `calibration`, `reliability`, `development`, `acceptance`
  and `rare_event_audit`; shared versus paired modes.
* Purposes and sizes are explicit; there is no default.
* A fixture test plans 5 members x 300 assignments with deliberate overlap.
* Acceptance items may not share problem groups with development or calibration (`LeakageError`).
* Protected external evaluation and independent confirmation subjects are refused as human samples.

**Tasks and adjudication.**

* `blind_tasks` exports tasks that are blind to other judgements and to judge predictions (existing
  `assert_blind`).
* `revised_item` lets the existing submission and adjudication path accept revised traces.
* A test runs two independent synthetic human judgements that disagree (successful versus failed recovery). The
  disagreement is detected, evidence-based adjudication follows, and `record_adjudicated` turns the adjudication
  into a `human_adjudication` version. The selection then prefers it over the judge version, and both versions
  remain in history.

**Sampling.** Natural probability, stratified, rare-event candidate and audit samples use the existing
`annotation/sampling.py` selectors (`simple_random`, `stratified_random`, candidate and active selection). A random
audit of confident judge predictions is a `simple_random` or `stratified_random` sample over confident items. No
dedicated selector was added (limitation, section 21).

**Not in M6.** Metrics (event detection, localization, linking, derived labels, reproducibility, class-specific
acceptance) are unchanged from Stage 5 (D-127), and thresholds stay unselected. No real human annotation or
production judge was used.

**Post-M8 workflow** (`IMPLEMENTATION_ROADMAP.md`):

1. Technical validation of the model, tokenizer, capture and execution.
2. A pilot of about 2,000 questions.
3. Human calibration, independent annotation and adjudication.
4. Judge development.
5. Frozen independent judge acceptance.
6. Pilot annotation completion and adequacy review.
7. Separately authorized production.
8. Separate classifier evaluation.

A test asserts the readiness gate graph has no cycles and that `pilot_2k` does not transitively require
`independent_judge_acceptance`.

## 9. Exact-token alignment

* Positions are generated-only `p`, with `p` below the trace's processed-token count. Stored activation rows are
  full-sequence `prompt_len + p`.
* `available_generated_positions` converts between the two, per required layer. A storage record whose prompt
  length or processed count differs from the trace is refused as shifted coordinates.
* The detector decodes the original token ids with the byte-level adapter. It never re-tokenizes, and it verifies
  the decoded text against the authoritative generated text:
  * a mismatch gives `alignment_unverified` with no anchors;
  * a missing adapter gives `alignment_unverified`;
  * a missing processed count gives `processed_tokens_unknown`.
* Emitted-but-unprocessed terminal tokens (positions from the processed count to the generation length) are listed
  as excluded, never anchored; there is no EOS activation.
* Prompt positions, padding and inactive rows never enter the generated coordinate space.

## 10. Causal boundary detector and overhead measurements (M6-D3, D-248, D-260)

`PrefixBoundaryDetector` feeds one token at a time:

* incremental UTF-8 decoding (`errors="replace"`; a split multibyte character waits for its continuation bytes);
* constant-size state (newline run, terminal-punctuation context, digits-only line, a 7-character tail for
  `</think>`).

There is no re-processing of the growing prefix, so the work is O(tokens + characters).

**Rules (v1, provisional).**

* Paragraph break.
* Sentence end `.`/`!`/`?` followed by whitespace, with enumeration (`12.`) and abbreviation (`e.g.`)
  suppression.
* `think_close`.
* Inline and display math regions are excluded. Decimal points are never sentence ends.

**Anchor.** The anchor is the position of the token whose processing confirms the boundary (for example, the
whitespace after a period). It is never backdated to the period.

**Tests.**

* Prefix invariance on every prefix length.
* Chunked feeding (chunk sizes 1, 2, 3, 7) equals one pass.
* Multibyte UTF-8.
* Math, enumeration and abbreviation suppression.
* `</think>`.
* Duplicated quotations and ellipses.
* The unprocessed terminal token.
* Alignment mismatch.

`fixed_interval_anchor_set` and `every_token_anchor_set` remain available. They are event-independent and
recorded with the same `AnchorSetRecord` contract.

**Overhead.** Measured on bounded fixtures (section 19): about 3 µs per token, linear in length up to about 65k
tokens. Production
overhead measurement is deferred.

**Limitation.** On random-weight tiny-model text the detector finds few boundaries. The end-to-end test therefore
asserts the causal set's status and uses fixed-interval anchors for label content.

## 11. Task-specific eligibility (M6-D4, D-249)

`task_eligibility` calls the existing `derive_labels` (D-098, D-099) with explicit anchors from the anchor set,
then intersects every task and horizon cell with availability across **all** required layers. The seven cell
states are disjoint:

* positive;
* negative (with hard-negative subtypes);
* ineligible;
* uncertain;
* censored;
* unresolved;
* activation_unavailable.

**Scopes.**

| Scope | Meaning |
|---|---|
| `primary` | complete verified originals on every required layer |
| `auxiliary_partial` | valid partial originals, or no storage evidence; unavailable anchors are `activation_unavailable`, never negative |
| `semantic_only` | annotation valid, alignment unverified |
| `pending_annotation` | annotation pending |
| `not_annotated` | no annotation version |
| `not_eligible` | no eligible positions |

**Rules.**

* Eligibility is never inferred from shape, layer count, capture status or annotation status.
* Replay never substitutes for originals.
* Trace-balanced weights of 1/n per trace are provisional.

**Natural-termination convention** (provisional, owner and pilot review): `TERMINATION_CONVENTION_V1` keeps
`closed_by_natural_termination` windows as negatives where the task state is established, and keeps their window
status. The full-horizon-only alternative is `TERMINATION_FULL_HORIZON_ONLY`: those windows become censored, and
a test compares the two. Unknown conventions fail.

**False-positive tests.** Artificial truncation before the horizon is censored. Uncertain target timing is
uncertain, never negative. Tests also cover:

* incorrect links;
* targets beginning before the anchor;
* onset intervals crossing the horizon;
* missing layers and missing positions.

## 12. Research populations and leakage safeguards (M6-D5, D-250)

**Natural populations.** `natural_population(kind, eligibilities, ..., lifecycle_exposure)` builds natural
training, development, calibration and final-evaluation populations. It applies these checks:

* the role must match the population kind;
* leakage groups must be disjoint across roles;
* the scope is explicit;
* a trace-balanced training population is allowed, while oversampling is refused.

**Lifecycle (D-161, from authoritative partition evidence; group-level).**

* `lifecycle_exposure_from_partitions` derives each leakage group's exposure.
* `check_lifecycle` refuses:
  * development exposure in natural or balanced final evaluation;
  * independent-acceptance groups in classifier training or the SAE reservoir;
  * any unknown exposure (fail closed).
* Development exposure may enter training.

**Balanced final evaluation.**

* `freeze_balanced_policy` must be frozen before `balanced_final_evaluation`.
* The balanced set is a reproducible derived subset (`DerivedEvaluationPopulation`, `independent_of_parent=False`)
  of a frozen natural final evaluation.
* Members are chosen by seeded hash order within approved label classes and quotas, so the result is
  order-independent.
* No classifier output is an input to selection.
* Overlap with the parent is recorded, and nested results are never independent replications.

Reuse references existing accepted traces and captures (D-207). No numerical ratios are set.

## 13. SAE reservoir construction (M6-D6, D-251, D-261)

**Frame.** `build_reservoir(frame, ...)` takes `FrameItem`s from `frame_item(subject, storage_evidence, layers)`.
The frame is the training role only, and it reads no annotation, so it is outcome-blind by construction.
Positions are processed generated positions available on all candidate layers.

**Variants.**

* `token_uniform`: bottom-k by salted SHA-256 priority. Every available token in the frame has equal inclusion
  probability k/N, which is recorded.
* `trace_balanced`: Efraimidis-Spirakis with weight 1/n per trace. Inclusion depends on trace length, as part of
  the documented design.

**Properties.**

* The state is O(capacity).
* Membership is identical across order, batching and resume (tested on reversed and re-batched frames).

**Recorded fields.**

* sampling unit;
* algorithm version;
* frame digest and frame trace count;
* unavailable positions;
* traces without available positions;
* inclusion probability and note;
* lifecycle check.

Unavailable coordinates are reported, never substituted. The reservoir covers the token-level part; the bounded
complete-trace core is a natural training population over complete traces. Sizes stay open, and there is no SAE
training.

## 14. Collection rounds, adequacy and stopping (M6-D7, D-252)

**Adequacy.** `measure_adequacy` counts, per task and horizon cell, the following separately:

* traces;
* distinct events;
* positive and negative anchors;
* hard-negative subtypes;
* available vectors;
* pending work.

It counts primary scope only. Pending work is never negative. Without an approved threshold, `met` is `None`, so
adequacy cannot stop a round.

**Training roles only.** `measure_adequacy` and `check_round_assignments` refuse evaluation roles, so final
evaluation outcomes cannot influence collection.

**Population summary.** `population_summary` keeps questions, leakage groups, attempts, accepted traces, traces
with eligible positions and pending annotation distinct.

**Rounds.** `decide_round` writes an immutable chained `CollectionRoundRecord`. Stop and pause reasons are checked
in this priority order:

1. integrity;
2. owner pause;
3. adequacy;
4. assignments exhausted;
5. budget;
6. storage reservation;
7. backlog.

A resource pause records the unfinished admitted work and is never adequacy. The historical 140,000 figure appears
nowhere as a cap. A future performance-feedback interface is a documented seam only.

## 15. Scheduling and retry handling (M6-D8, M6-D9; D-253, D-254, D-261)

**Scheduler.** `BoundedScheduler`:

* sequential (one in flight) or threaded (bounded `max_in_flight`);
* reservations through `ResourceLedger` before admission; a refusal pauses with `unadmitted_next_key` recorded;
* in-order delivery;
* explicit peak in-flight count.

The threaded and sequential modes give identical scientific records, including with variable worker delays.
Physical GPU batches (M3/M4), scientific rounds and annotation batches are separate parameters.

**Retry.** Annotation retry is a new request record, never a rewrite. Generation retry rules are unchanged and
remain enforced by M3.1 code:

* same-assignment-seed retries are provisionally preferred, with the alternatives kept (D-196);
* no capture-failure auto-retry (D-211);
* no outcome-dependent regeneration;
* the unified acceptance validator stays authoritative.

**Unresolved reviews.** `open_review` and `resolve_review` write versioned `UnresolvedReviewRecord`s that bind:

* evidence references (at least one);
* the policy `PolicyRef`;
* the reviewer and disposition, both required to resolve.

Resolutions are `adjudicated_version`, `kept_unresolved`, `deferred` or `excluded`. A generation unresolved
completion can never be resolved into an annotation version, and no record writes completion evidence.
`ReviewLog` is append-only.

## 16. Hybrid retention, backup verification and subset repacking (M6-D10, D-255, D-262)

* **Obligations.** `ObligationLedger` stores open and close events. Each event names an artifact, a
  coordinate-exact `LayerScope`, a purpose, a reference and a closure reason, and is written crash-safe. Purposes:
  * pending annotation;
  * pending quality control;
  * unresolved candidate;
  * selected population;
  * classifier corpus;
  * temporal window;
  * SAE reservoir;
  * research core;
  * audit;
  * future development.

  Obligations are independent, and closing one never closes another. `state_digest` binds plans and
  authorizations to the ledger state.
* **Streaming verification.** `stream_verify_record` and `verify_surviving_copy` load each block freshly from the
  shard and check:
  * physical and logical checksums;
  * exact coordinate coverage;
  * per-layer digests;
  * logical identity against an expected record;
  * that the copy and the source are different physical files.

  Peak payload is one block. `CopyVerificationRecord` is point-in-time (`verified_at`), bound to the policy state
  digest, and never valid indefinitely. `verify_existing_copy` and `verify_copy` now use it, which closes the
  M5-P3 limitation. Damaged, missing, stale and conflicting copies are refused. Replay ids are never backup
  evidence.
* **Subsets.** `subset_copy` reads the requested coordinates from the source through the strict reader and writes
  them through the existing bounded writer: block, shard and admission bounds; transactional publication. It then
  verifies every row bit-exactly against the source and records `ActivationSubsetRecord(is_full_backup=False)`
  with parent provenance. A subset is refused as backup or full-copy evidence. The source is never modified.
* **Inventory.** `inventory_store` reads the store and classifies shards and indexes. It never classifies a
  referenced shard as disposable (tested), and it reports `modified: False`. The classes are:
  * published and referenced;
  * orphan candidate (published, unreferenced);
  * staging;
  * unreferenced index;
  * quarantined;
  * problems (unresolved, reported, never classified).
* **Planning.** `plan_retention` is a dry run (`execution="unavailable"`). It is shard-aware: a shard holding
  blocks of another retained trace is never proposed for release. It separates release classes
  `redundant_copy_candidate` and `last_recoverable_copy_review_candidate`, and reports required new copies,
  temporary storage and potentially reclaimable bytes.
* **Simulation.** `simulate_release` returns blocking denial reasons separately from notices. Notices are always
  present:
  * "not evidence of genuine owner consent";
  * "execution unavailable in M6".

  An authorization not bound to the plan id, policy state digest and scope is stale. A new obligation after
  authorization makes the plan state stale (D-164). Pending and unresolved data are denied at every scope.
* **Execution.** `execute_release` always raises `ReleaseUnavailable`.
* **Completeness.** Historical capture completeness is never changed. The missingness stage
  `retention_released_authorized` is reserved and is never produced in M6.

No paid provider is configured. GitHub, Hugging Face and the Ingenuity Lab cluster are not storage options.

## 17. Missingness and readiness (M6-D12, D-257, D-263)

**Missingness.** `MissingnessCounter` records the following separately per research role, with trace-id digests
and quota-class strata:

* assigned;
* generation accepted or failed;
* activation complete, partial or absent;
* annotation annotated, pending, abstained, failed or deferred;
* alignment unverified;
* selection conflict;
* eligibility primary, auxiliary or not eligible.

The report states that it gives observed counts only:

* no missing-completely-at-random claim;
* unannotated cases are not no-event cases;
* statistical correction is deferred to pilot evidence.

Finer strata (layer, position, event, termination, resource) are available in the eligibility, anchor-set and
storage records but are not yet aggregated (section 21).

**Readiness.**

* `m6_readiness` reports six levels per operation: implemented, offline validated, scientifically specified,
  empirically validated, human validated and owner authorized. Synthetic evidence sets only the first two.
* `require_m6_operation` refuses pretrained, paid-service and non-synthetic work. It also refuses these
  scientific operations:
  * production annotation;
  * human campaign;
  * supervised corpus release;
  * SAE and classifier training;
  * production rounds;
  * release execution.
* The existing operation-readiness gates are unchanged.
* No gate is circular (test).

## 18. Fault-injection and integrated tests

**Fault injection.**

* Real child-process crashes:
  * indexed assignment publication (3 seams);
  * annotation-version publication;
  * obligation events.
* In-process faults at every index seam.
* Corrupted payload bytes, a removed shard and a conflicting destination record for copies.
* Stale and deleted index rows.
* Tampered evidence.
* Plain writers on an indexed history.

**Integrated scenario (§20), file `tests/end_to_end/test_m6_annotation_collection_retention.py`.**

| §20 item | Where |
|---|---|
| 1 master release and role assignments | `gf.fixture_pool` (M2 fixture release, role manifest) |
| 2 admission into the indexed collection | `captured_collection` (indexed store), `verify_index` |
| 3 generated traces | random-weight tiny CPU model (`test_m6_offline_pipeline`); scripted generator (`test_m6_activation_free_...`) |
| 4 capture and storage through M4/M5 | `captured_collection` (real hooks, M5 writer) |
| 5 accepted trace with unavailable activations | scripted traces without capture: `auxiliary_partial`, all anchors `activation_unavailable` |
| 6 annotation through M6 | `annotate_accepted` (one trace left without a judge reply) |
| 7 independent human judgements, disagreement, adjudication | `test_m6_activation_free_...` (two participants, disagreement, adjudication) |
| 8 authoritative versions | `select_authoritative` (adjudication preferred; gaps recorded) |
| 9 prefix-only anchors and P1-P5 eligibility | `causal_boundary_anchor_set`, `fixed_interval_anchor_set`, `task_eligibility` |
| 10 group-safe populations | `natural_population` (lifecycle checked) |
| 11 outcome-blind reservoir | `build_reservoir` over `frame_item`s |
| 12 adequacy and missingness | `measure_adequacy`, `decide_round`, `MissingnessCounter.report` |
| 13 hybrid obligations | pending, selected-population and reservoir obligations |
| 14 verified subset without deleting the source | `subset_copy`; source tree byte-identical |
| 15 rejected release of protected or unresolved data | pending trace denied at both scopes; stale authorization |
| 16 interruptions reproduce membership and provenance | `test_m6_interruption_reproduces_...`: resource pause, reopened history, reversed frame: identical selection, eligibility, population and reservoir ids; collection crashes in `test_m6a` |
| 17 production and deletion blocked | `require_m6_operation` refusal; `execute_release` raises |

Lifecycle evidence is distinct per dimension. There is no combined completion flag.

## 19. Scalability and resource results

> **M6.1 correction:** two-way verification now runs at every session open (an O(N) per-session cost; §19 measured
> it only as a standalone audit); see §24 "Scalability corrections".

Planned before execution:

* temporary disk under 100 MB;
* RAM under 1 GB;
* elapsed time about 15 minutes;
* index sizes 1k, 10k and 40k entries;
* detector traces of 1k-64k tokens;
* reservoir of 2,000,000 offers at capacity 10,000;
* streaming verification of 8,192 rows x 256 hidden, in 64-row blocks.

No 140k corpus and no production-scale tensors were used. Command:
`.venv/Scripts/python.exe scripts/m6_scalability_benchmark.py <out.json>`. Results are measured on this laptop;
projections are labelled `derived`.

Measured (`bench_full.json`; Python 3.12.10, win32; no concurrent load):

| Component | N | Result | Metadata memory (Python peak) | Payload memory |
|---|---|---|---|---|
| Evidence index insert | 1,000 / 10,000 / 40,000 | 6.7 / 10.1 / 9.5 ms per entry (no growth with N) | 30 KB / 0.44 MB / 0.84 MB | - |
| Evidence index point lookup | same | 0.06 / 0.13 / 0.16 ms | - | - |
| Two-way streaming audit (bytes re-hashed) | same | 1.6 / 19.1 / 111.3 s (about 1.6-2.8 ms per item, linear) | 1.37 / 1.68 / 1.68 MB (flat: batches) | - |
| SQLite file size | same | 0.34 / 2.9 / 11.6 MB (about 290 B per entry) | - | - |
| Causal detector | 1,012 / 8,097 / 32,390 / 64,780 tokens | 2.8 / 2.7 / 3.2 / 3.4 µs per token (linear) | O(1) state | - |
| Reservoir, token-uniform bottom-k | 2,000,000 offers, capacity 10,000 | 10.7 µs per offer; 10,000 held | 3.7 MB | - |
| Reservoir, trace-balanced ES | same | 16.9 µs per offer; 10,000 held | 3.1 MB | - |
| Streaming copy verification | 4 layers x 8,192 positions x 256 hidden (4 MiB per layer, 512 blocks) | 0.91 s | 2.3 MB Python peak | **64 KiB peak payload** (1/64 of one layer) |

Derived (arithmetic, not measured): inserting 140,000 assignments is about 1,320 s at the 40k per-entry cost,
and the index is about 40.6 MB. The quick run made earlier, concurrently with the test suite, gave 12.4-12.6 ms
per insert and 10-12 µs per detector token. Timings on this laptop therefore vary about 2-4x with load, and no
throughput target is derived from them.

**Complexity, by design and by test.**

* Index insert is O(1) filesystem operations plus O(log N) B-tree work. The cost per entry is constant across N
  and dominated by two fsync'd SQLite transactions.
* Lookups are indexed.
* Audit streams in batches.
* The detector is O(tokens) with O(1) state.
* The reservoir is O(offers x log capacity) with O(capacity) state.
* Streaming verification holds one block.
* Subset repack uses the M5 writer bounds.
* Adequacy is a single pass over eligibility records per round; no corpus recomputation is per insertion.
* Eligibility walks the trace once per anchor set.

Throughput targets are not derived from these laptop measurements, and no hardware optimization was undertaken.
The M5 writer default is unchanged.

## 20. Regression accounting

Final command (unchanged from the baseline): `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default`.

| Run | Passed | Failed | Skipped | Deselected | Warnings | Exit | Elapsed |
|---|---|---|---|---|---|---|---|
| Baseline (`6d4578c`, repository) | 1,457 | 0 | 1 | 21 | 0 | 0 | 555 s |
| Focused M6 (6 files) | 77 | 0 | 0 | - | 0 | 0 | 66 s |
| **Final full suite** | **1,534** | **0** | **1** | **21** | **0** | **0** | **600 s** |

1,534 = 1,457 baseline tests + 77 new M6 tests. The one skip is the same environment-gated skip as in the baseline:
`tests/unit/test_reasoning_gym_library.py:15` ("reasoning-gym (pycosat) is not installable"), identified with
`-rs`. No test was lost, renamed or deselected
differently.

New tests by work package:

| Work package | File | Tests |
|---|---|---|
| M6-A | `tests/unit/test_m6a_indexed_store.py` | 15 |
| M6-B | `tests/unit/test_m6b_annotation_integration.py` | 17 |
| M6-C | `tests/unit/test_m6c_causal_eligibility.py` | 21 |
| M6-D | `tests/unit/test_m6d_rounds_review.py` | 10 |
| M6-E | `tests/unit/test_m6e_retention.py` | 11 |
| M6-F | `tests/end_to_end/test_m6_annotation_collection_retention.py` | 3 |

**Memory during final verification.** A first final-suite attempt was stopped by the development tooling's
background-process memory-pressure reaper at test 358 of 1,534, about 2 minutes in. That test was
`test_data_store_protection.py::test_unknown_split_and_missing_files_are_explicit`, a pre-M6 test; no M6 test had
started. It was not a test failure.

Before restarting I ran an investigation:

* **System state.** 16.0 GB physical memory with 2.37 GB available. Commit was 21.1 GB of a 30.4 GB limit (69%).
  Paging was negligible (page file 215 MB, 254 MB peak).
* **External consumers.** A web browser used 8.3 GB of private memory across 50 processes. Other desktop
  applications used about 3.8 GB (embedded web views 2.0 GB, an editor 1.2 GB, others 0.6 GB). The development
  assistant session used 0.35 GB.
* **Leftovers.** No Python process survived the stopped run.
* **Code review** of the M6 tests for resources that are never released:
  * Annotation-schedule worker threads are joined, because `ThreadPoolExecutor` is used as a context manager.
  * Crash-test child processes are always waited on (`subprocess.run` with timeouts).
  * Lock-free readers hold one SQLite connection per store object, so the count is bounded.
  * No module fixture holds the tiny model or tensors.
  * The `test_m6c` module fixture never closed one annotation-history SQLite connection. It now closes it at
    teardown. This is resource hygiene; it is not a memory defect.

The verified rerun was sequential: focused suite first, then the full suite, with no concurrent tests or
benchmarks. It was sampled every 2 s by a standard-library monitor (Win32 `GlobalMemoryStatusEx` plus
per-process memory counters for the whole pytest process tree; nothing was installed):

| Run | Peak private, pytest tree | Peak private, one process | Peak working set, one process | Max processes | Min system available |
|---|---|---|---|---|---|
| Focused M6 | 617 MB | 590 MB | 359 MB | 4 | 2,333 MB |
| Full suite | 1,346 MB | 725 MB | 412 MB | 5 | 1,598 MB |

* The main pytest process plateaus at 650-725 MB private, rising about 70 MB over 10 minutes. This is consistent
  with imported modules and caches, not accumulation.
* The tree peak comes from short-lived crash-test child interpreters between 420 and 545 s.
* No implementation-related memory issue was reproducible.

The earlier shortage is attributed primarily to external applications leaving about 2 GB available, combined
with pytest's normal footprint of about 0.7-1.3 GB. This attribution is inferred from the measurements above; the
reaper does not report its trigger. No unrelated process was terminated. The memory sample log is in the review
package.

* **Existing tests modified or replaced: none.** Every M0-M5 test passes unchanged.
* **Modified existing source behaviour:**
  * `verify_existing_copy` and `verify_copy` now stream. They are stricter: refusal conditions are the same or
    more, and the error types and messages the M5 tests match are preserved.
  * Subsets are refused as backups (a new representation, so no prior case changes).
  * The plain store refuses indexed histories (a new marker file, so no prior case changes).
  * `RawResponseStore.put` is race-free (identical result for a single writer).

## 21. Unapproved engineering choices and open limitations

**Engineering choices awaiting review.**

* SQLite as the index engine; the claim-file uniqueness design (D-258).
* Detector v1 rule set and anchor convention (D-260).
* Reservoir algorithms (D-261).
* Stop and pause priority order.
* Obligation purpose list.
* Release-class names.
* Six-level readiness representation (D-263).

**Provisional methodological choices (not production parameters).**

* Natural-termination convention v1.
* Trace-balanced weights.
* Nested balanced evaluation policy.
* Reservoir policy v1.
* Unresolved-review policy v1.
* Retry seed policy (D-196).

**OPEN.**

* All adequacy thresholds.
* Quotas, role ratios, core and reservoir sizes.
* Human sample sizes and acceptance thresholds.
* Retention sizes, release scope and schedule.
* Last-copy release policy.
* Storage provider.

**Limitations.**

1. Index durability covers process crashes only; not OS crashes or power loss, network filesystems or concurrent
   writers.
2. Detector rules are fixture-validated only. Real reasoning text needs pilot validation, and the tiny model
   yields few boundaries.
3. Missingness aggregates role x stage plus quota class only. Layer, position, event, termination and resource
   strata exist in the records but are not aggregated.
4. There is no dedicated confident-prediction audit selector; it is expressed through existing random and
   stratified samplers.
5. Human workflow is planning and fixtures only.
6. Adequacy is recomputed per round from eligibility records, not maintained incrementally. This is bounded per
   round, but a production round over a very large corpus would benefit from incremental counters (M7/M8 review).
7. The index insert cost (about 7-10 ms) is fsync-dominated on this laptop.
8. The complete-trace SAE core is a natural population, not a separate sampler.
9. Release execution does not exist by design.

## 22. M7/M8 handoff boundaries

M7 consumes these M6 records through narrow interfaces:

* `TaskEligibilityRecord` cells (generated coordinates; convert with `prompt_len + p`);
* `ResearchPopulationRecord` members and weights;
* `SaeReservoirRecord` entries;
* `AnnotationSelectionRecord` ids.

M7 implements the training readers, verified batches, shuffling, iterators, weight application, normalization,
temporal windows, contrastive and CAA compatibility, reservoir consumption and instrumentation. None of this is
started.

M8 implements integrated release validation, cross-component fault injection, trusted operation-specific
authorization (replacing structural authorization records) and the final gate audit. None of this is started.

## 23. Final offline GO/NO-GO recommendation

* **Offline M6 engineering: GO for owner and independent source review.** All twelve approved decisions are
  implemented with tests, and the integrated §20 scenario passes. Existing behaviour is preserved, with zero
  modified tests.
* **Scientific production: NO-GO.**
* **Pilot, human campaign, judge acceptance, production collection and annotation, SAE and classifier training,
  release execution: NO-GO.** Each needs separate authorization after M8, in the post-M8 order of section 8.
* M7 and M8 are not started. M6 stops here for review.

## 24. M6.1 independent-review corrections (C1-C8; D-264..D-271)

**Method.**

* The M6 sources were preserved outside the repository and hash-verified before any change.
* `test_repro_review_findings.py` holds 27 tests. Each asserts the DEFECTIVE behaviour and selects its source tree
  with `SELFCORR_TREE`.
* Against the preserved M6 tree, all 27 pass, so each finding is reproduced (`repro_original.txt`, 19.5 s).
* Against the corrected tree, 26 of 27 fail, so the defect no longer occurs (`repro_corrected.txt`). The
  remaining test exercises a primitive whose semantics are correct (C5 below).
* The corrected run uses one declared adapter (`SELFCORR_ADAPT=1`). Because M6.1 makes a selection's
  judge-acceptance basis mandatory, the adapter supplies the explicit unvalidated-fixture basis to the original
  calls, so the defect assertion itself is evaluated. Nothing else is adapted.
* Where a corrected API changed shape (for example `build_reservoir` now requires a frame definition and
  `record_adjudicated` an `AdjudicationRecord`), the reproduction fails at the new requirement. The new regression
  tests listed below then show the defect directly.

**Coverage.** 50 new unit tests (62 collected with parameters) are in `tests/unit/test_m6_1_corrections.py`, and
one integrated test is in `tests/end_to_end/test_m6_1_integrated_controller.py`. The findings were not all
demonstrated in the form reported; each section states which.

### C1 Index completeness (D-264)

* **Original reproduction.** Three behaviours were demonstrated:
  * an alias row (a second key for one evidence file) passed `verify`;
  * a lost obligation index hid an active obligation;
  * after a clean session, a missing row hid an obligation.
* **Lost annotation index.** Demonstrated in its consequence: the lost index concealed recorded versions.
* **Root cause.**
  * Verification was forward-only: evidence to row. A row with no evidence, or two rows for one file, was never
    detected.
  * A clean session skipped verification entirely.
  * A missing index was indistinguishable from an empty history.
* **Correction.**
  * A reverse pass (rows to evidence) over a disk-backed temporary table.
  * A UNIQUE `relpath`.
  * Canonical identity derived from record content.
  * `open_session` reconciles, rebuilds a missing index and otherwise verifies both ways. An inconsistent index
    fails closed (`IndexInconsistent`) until explicit repair.
* **Coverage.** Seven `test_c1_*` tests: alias insert/reopen, reverse matching of alias and phantom rows, lost and
  stale annotation index, misnamed record, obligation-index damage (parametrized), interrupted obligation
  publication.
* **Limitations.**
  * Verification at session open is O(N), streamed (see §19 correction).
  * A damaged index blocks work until the owner requests repair. This is intentional: it fails closed.

### C2 Authoritative eligibility (D-265)

* **Original reproduction.** Three demonstrated defects:
  * annotation content was not bound to the version id;
  * partial capture with complete storage became primary;
  * storage record and verification of different artifacts were accepted.
* **Root cause.** Eligibility trusted caller-supplied fragments: an annotation object, storage status and a
  verification. It did not require them to be the same authoritative records.
* **Correction.**
  * The annotation is bound through the selection and version (`selected_binding`) with its content digest.
  * Capture completeness comes from capture evidence.
  * Same-artifact checks link storage record and verification.
  * The availability basis is recorded.
  * Per-anchor position evidence and `unavailable_by_state` are kept.
  * The eligibility id covers `ELIGIBILITY_INPUTS`.
* **Coverage.** Seven `test_c2_*` tests.
* **Limitations.** On the scripted path, availability uses the synthetic `Availability` stand-in. Real capture
  evidence is exercised in the main e2e test.

### C3 Lifecycle and frozen balanced definition (D-266)

* **Original reproduction.** Demonstrated: undecided D-161 pairs were permitted (three parametrized pairs), and
  missing exposure was treated as no exposure.
* **Root cause.**
  * Lifecycle exposure was a bare mapping, where an absent key meant "no exposure".
  * Only `prohibited` pairs refused, not `undecided` ones.
  * The balanced definition was not part of the frozen identity.
* **Correction.**
  * `LifecycleExposure` is built from the manifest and partitions, or is an explicit unvalidated fixture.
  * `undecided` pairs refuse.
  * Membership is validated against the role manifest.
  * The definition digest is part of the frozen policy version, and stage 2 refuses any other definition.
* **Coverage.** Five `test_c3_*` tests, including parametrized undecided pairs.
* **Limitations.** Quotas stay caller-supplied; none is finalized.

### C4 Natural frame (D-267)

* **Original reproduction.** Demonstrated: a duplicate offer changed inclusion probability without changing frame
  identity, and conflicting items for one trace were accepted.
* **Root cause.** The frame was a stream of offers without a frame definition or per-trace identity.
* **Correction.**
  * `NaturalFrameDefinition`, with `complete_trace_core` as the default.
  * Item digests.
  * An on-disk registry: an identical repeat is counted once, and a conflicting item or a second trace for a
    question is refused.
* **Coverage.** Three `test_c4_*` tests.
* **Limitations.** Sizes and the inclusion policy stay OPEN. The registry adds one indexed SQLite lookup per
  trace, not per position; this was not benchmarked.

### C5 Adequacy, resources and rounds (D-268)

* **Original reproduction.** Demonstrated:
  * an empty threshold made adequacy met;
  * repeated eligibility versions inflated counts;
  * releasing a reservation returned capacity for bytes already persisted.
* **The C5 release test still passes on the corrected tree.** `release` correctly returns the capacity of work
  that persisted nothing. The defect was that the round flow released persisted traces. The supplement
  (`test_repro_corrected_supplement.py`) shows the corrected flow: committed bytes stay counted, and a further
  reservation is refused.
* **Root cause.**
  * No policy validation.
  * No dedupe by trace or eligibility.
  * No committed-bytes ledger.
  * The decision ignored outstanding work.
  * Rounds were not persistent and were not integrated with collection.
* **Correction.**
  * `validate_thresholds` and `_distinct`.
  * Committed storage.
  * The `round_incomplete` pause, plus a contract check that a round with outstanding work never reports
    `adequacy_met`.
  * `RoundController`: durable intent and round records, resume, no re-admission, and a readiness check.
* **Coverage.** Ten `test_c5_*` tests, including a parametrized test of meaningless policies, plus the integrated
  e2e test.
* **Limitations.** Thresholds, quotas and stopping values are not decided. Adequacy is recomputed each round over
  the cumulative eligibility (one pass, not per insertion).

### C6 Retention from positive evidence (D-269)

* **Original reproduction.** Demonstrated:
  * an unregistered artifact was a release candidate;
  * a stale verification still counted as redundant;
  * an authorization was not bound to its artifact;
  * unreadable indexes made live shards orphan candidates.
* **Narrower than reported.** A corrupt RECORD made the inventory raise (fail closed), so it did not orphan live
  data. Only a corrupt INDEX did. The M6.1 inventory reports unreadable records as problems and their shards as
  unattributable, so they stay protected without aborting.
* **Root cause.** Absence of evidence was read as absence of obligation, and verification freshness and identity
  were not checked.
* **Correction.** As in D-269.
* **Coverage.** Seven `test_c6_*` tests, including a parametrized test of verification defects.
* **Limitations.** Release execution remains unavailable. Planning re-verifies copies by default, at the
  streaming-verification cost of §19.

### C7 Annotation durability (D-270)

* **Original reproduction.** Two defects were demonstrated:
  * a worker failure left no durable request;
  * an unvalidated adjudication id string became the selected version.
* **Fictitious obligation.** A review accepted a nonexistent obligation, so an unresolved review did not establish
  any protection. Demonstrated.
* **Pending reply.** Not demonstrated as lost: the manual-exchange backend already wrote its own request file. The
  history, however, recorded nothing for a pending reply.
* **Root cause.**
  * The request was published only together with a successful version.
  * The request id did not bind problem wording, reference or final-answer material.
  * `record_adjudicated` took a bare id.
  * Selection had no acceptance basis.
  * Human purposes did not reuse D-161.
  * Review protection was a free-text reference.
* **Correction.**
  * Inputs-bound request id.
  * The request is published before work, and every outcome is a durable attempt.
  * Validated adjudication, published as history evidence; unverified human versions are never selected.
  * A mandatory `JudgeAcceptance` (frozen, or an explicit unvalidated fixture).
  * D-161 purpose separation.
  * Ledger-integrated pending-annotation and unresolved-candidate obligations that only a selection or a disposing
    resolution closes.
  * Generation reviews cite attempt evidence.
* **Coverage.** Seven `test_c7_*` tests, plus the integrated e2e test (pending reply over a controller round,
  completion in the next session).
* **Limitations.**
  * Frozen acceptance is tested with a directly constructed `JudgeAcceptance`. `from_frozen` reuses the Stage 5
    `verify_manifest`, but no real freeze exists, because no judge is accepted.
  * The paid-service check relies on the backend's declared `kind` and `paid_service`.

### C8 Missingness and readiness (D-271)

* **Original reproduction.** Demonstrated: planned, unresolved and failed were all counted as `generation_failed`,
  and a duplicate observation inflated counts.
* **Source-level only.** Readiness was not called by entry points. This was established by inspecting the source,
  not by a failing execution.
* **Root cause.**
  * A single failure stage.
  * No per-assignment identity.
  * No units, task, layer or evidence.
  * The gate was a free function that callers had to remember to call.
* **Correction.**
  * Distinct stages and units, with one observation per assignment.
  * Evidence digests.
  * Per-task position states and per-layer unavailability.
  * The gate is called inside annotation, eligibility, populations, the reservoir, retention planning and the
    controller.
* **Coverage.** Four `test_c8_*` tests. The readiness test goes through each entry point with scientific
  provenance, an inference judge and non-synthetic records. The integrated e2e test also checks a controller round
  under scientific provenance, refused before any intent.
* **Limitations.** Descriptive counts only, with no statistical model. The NO-GO is unchanged.

### Integrated e2e scenario

`test_m6_1_integrated_controller.py` runs the following sequence:

1. The persistent `RoundController` drives the real collection path over the scripted error, recognition,
   reconsideration and repair trajectory.
2. Round 0: one judge reply is outstanding. This counts as `pending_annotation`: the trace has no labels and is not
   a negative, and the round cannot establish adequacy.
3. A NEW controller session restores committed storage, completes the pending annotation and admits the rest,
   without re-admission.
4. Prefix-only causal boundaries, not the fixed-interval selector, give P1-P5 eligibility with positive and
   negative cells. The test asserts that the anchors are processed positions.
5. Adequacy is measured under a caller threshold that remains unmet.
6. Missingness keeps planned and accepted distinct.
7. An unresolved review establishes a protection.
8. A controller round under scientific provenance is refused before any intent.

The scripted generator captures no activations, so availability here is the synthetic stand-in. The real capture,
retention and subset path remains in `test_m6_annotation_collection_retention.py`.

### M6 tests that encoded incorrect behaviour (changed in M6.1)

The original M6 sources are preserved, and each change is commented `M6.1` in the test.

* `test_m6a_indexed_store.py`:
  * `test_stale_or_missing_index_rows_never_admit_a_duplicate` and `test_conflicting_index_or_evidence_is_detected`
    expected lazy detection. A stale or conflicting index now fails closed at `acquire`, and recovery requires
    `repair_index=True`.
* `test_m6b_annotation_integration.py`:
  * `test_selection_prefers_adjudication_and_never_picks_among_conflicts` recorded a fabricated `adj_000…` id. It
    is now refused, and a forged human version is a `basis_unverified` gap.
  * `_human_world` and `test_independent_human_judgements_adjudication_enter_history` planned "acceptance" work on
    a TRAINING trace, which D-161 prohibits. They now plan "development" and pass the authoritative adjudication.
  * `test_blind_tasks_from_revised_traces` took a natural_final_evaluation trace into calibration, which is
    prohibited. It now filters by role and asserts the refusal.
  * `test_conflict_refused_supersession_keeps_history_and_frozen_selection` now passes an explicit acceptance basis.
* `test_m6c_causal_eligibility.py`:
  * `world` and `_elig` changed for the authoritative binding and the environment.
  * `test_populations_fail_closed_on_roles` and `test_balanced_final_evaluation_is_nested_and_policy_frozen_first`
    now use authoritative exposure, with the definition frozen first.
  * `test_reservoir_frame_is_annotation_free_training_only_and_reports_missingness` appended a CONFLICTING
    duplicate item for one trace, which was accepted. It now replaces that item.
* `test_m6d_rounds_review.py`:
  * `_e` gained its identity fields.
  * `test_unresolved_review_lifecycle_append_only` named a fictitious obligation. It now asserts the refusal.
* `test_m6e_retention.py`:
  * `test_verified_subset_is_exact_and_never_a_backup`: a same-scope repeat is idempotent.
  * `test_plan_is_dry_run_with_shared_shard_and_last_copy_protection`: candidates need intake-obligation history,
    a state-bound verification and `release_binding`.
* `test_m6_annotation_collection_retention.py`: `test_m6_offline_pipeline`, `_downstream` and
  `test_m6_activation_free_trace_human_adjudication_and_no_negatives` changed for the same reasons: authoritative
  binding, exposure, frame definition, state-bound verification, subset evidence, acceptance basis, adjudication
  record and D-161 purpose.

No M0-M5 test was changed. The statement in §23 that M6 modified no tests describes M6 itself.

### Scalability corrections

These amend §19.

* **Open-time verification.** Every session open of an annotation history, obligation ledger or indexed
  generation store now runs the two-way streamed audit. The audit was measured in §19 at about 1.6-2.8 ms per item
  (111 s at 40k). Derived (not measured): about 390 s per session open at 140k items, with flat Python memory
  (batched). §19 measured the audit as a standalone operation and did not state that it was a per-session cost; it now is one.
  No insertion scans the history.
* **Insert path.** It adds one UNIQUE `relpath` B-tree insert. This was not re-measured, and the expected cost is
  small relative to the two fsync'd transactions.
* **Frame registry.** One indexed lookup per trace (C4); not benchmarked.
* **Planning.** It re-verifies candidate copies by default, at the §19 streaming-verification cost per copy.
* **No rerun.** The benchmark script was smoke-checked at tiny sizes but not rerun. The measured properties it
  reports (sampler, audit, detector, streaming verification) are unchanged.

### Status

* Offline M6.1 engineering: ready for independent review.
* Scientific production: NO-GO. No deletion was performed, `execute_release` remains unavailable, and M7 has not
  started.

## 25. M6.2 independent-review corrections (R1-R10; D-272..D-283)

### 25.1 Executive summary

M6.2 is the second corrective round: a correctness closure, not new scope. Each of the second review's findings
R1-R10 was reproduced against the preserved, hash-verified M6.1 sources before any change, then corrected as an
engineering entry (D-272..D-283):

* Only a current verification checkpoint now establishes activation availability.
* Annotation request state is an identity input.
* The round controller recovers, reconciles and re-evaluates before it admits work. It binds its history to a
  durable identity with per-assignment storage commitments.
* Review resolutions are durable before protection closes.
* Annotation protection is request-specific.
* Unresolved generation reports carry structured identity.
* Frozen judge acceptance is refused until an acceptance-result workflow exists.
* A bounded complete-trace core complements the unchanged token reservoir.
* Missingness binds question and group identity.

No owner decision, P1-P5 definition, horizon, quota, capacity, threshold or storage parameter changed. Scientific
production remains NO-GO.

### 25.2 Starting state and M6.1 baseline

* **Repository state.** HEAD `6d4578c` on `activations`. M6 and M6.1 are uncommitted in the working tree and were
  preserved.
* **M6.1 baseline:**
  * full suite: 1597 passed, 1 skipped, 21 deselected;
  * focused M6 suite: 140 passed.
* **Snapshot.** Before any change, the M6.1 source, tests, configuration, scripts and documentation were copied
  outside the repository and hashed (413 files).
* **Hash checks.** The 95 tracked M0-M5 test files were hashed. They were verified byte-identical after M6.2.

### 25.3 Independent review findings R1-R10

| Finding | Classification | Summary |
|---|---|---|
| R1 | runtime defect | A historical storage record alone (no verification) gave `scope=primary`, `availability_basis=historical_storage_record` and met adequacy. |
| R2 | runtime defect | Backlog limit 1: each invocation admitted and generated more work. An owner pause still admitted a batch. |
| R3 | runtime defect | An interrupted intent reopened under a smaller bound ignored the refused reservation, executed, then failed with "commit without an outstanding reservation". A different protocol reused the history and inherited committed bytes. Cumulative eligibility followed the latest candidate list. |
| R4 | runtime defect | `pending_annotation` and `not_annotated` records shared one eligibility id, and adequacy was order-dependent. |
| R5 | runtime defect | `resolve_review` accepted a nonexistent adjudicated version and closed the protection before the resolution was durable. |
| R6 | runtime defect | With request A recorded and request B pending, selection chose A and closed both requests' protections. |
| R7 | runtime defect (integration) | Real `CollectionReport.unresolved` entries are diagnostics (`unresolved: <attempt>: ...`), and `open_generation_reviews` treated them as bare attempt ids. |
| R8 | runtime defect | `JudgeAcceptance.from_frozen` accepted arbitrary digests, and a hand-built frozen basis selected versions. |
| R9 | missing capability (source level) | No bounded complete-trace core existed; only the token reservoir. |
| R10 | runtime defect | A repeat observation under another question or group was silently ignored. An accepted generation without a trace was counted as a failure. Question and group cells had no evidence digest. |

None was disproved or narrower than reported. R9 is a missing capability, evidenced at source level. R7 is an
integration defect: each component was internally consistent, but they disagreed on the element format.

### 25.4 Original reproduction methods

* **Suite.** `test_repro_m62_findings.py` (13 tests) selects its source tree with `SELFCORR_TREE`. Each test asserts
  the DEFECTIVE behaviour.
* **Inputs.** Offline fixtures only: the scripted generator, the tiny tokenizer, the scripted judge, the synthetic
  availability stand-in, and the genuine recovery path for R7. The marker, completion record and trace were
  manipulated as in the M3 tests.
* **Stubs.** The R2/R3 eligibility stubs use the real accepted trace ids. They are valid on both trees, so the
  corrected controller's validation is not what causes the failure.

### 25.5 Reproduction results and narrower interpretations

* **M6.1 snapshot.** All 13 pass, so every finding is reproduced (`repro_original.txt`).
* **Corrected tree.** All 13 fail, each at the defect assertion (`repro_corrected.txt`):
  * R1: the scope is `activation_unverified`, not `primary`.
  * R2: the repeated backlog call generated nothing (`1 == 2`), and the owner pause admitted 0.
  * R3a: no exception; the call is blocked safely.
  * R3b: a SafetyGateError for the recorded identity.
  * R3c: a SafetyGateError for the candidate frame.
  * R4: the ids differ.
  * R5: refused without the annotation history.
  * R6: the trace is a pending gap, with nothing selected.
  * R7: no exception; structured identity is used.
  * R8: frozen acceptance is refused.
  * R9: core functions exist.
  * R10: the conflicting identity is refused.
* **No adapter.** The corrected run needed no compatibility adapter.

### 25.6 Root causes

* R1: availability was computed from `verification if verification else storage_record`; provenance was treated as
  current evidence.
* R2: one decision after admission, no pre-admission evaluation.
* R3: the intent was resumed without checking reservations; committed bytes came from the last round; no identity;
  the cumulative set came from the call's candidate list.
* R4: the eligibility id omitted the annotation state.
* R5: closure inside resolve, no history check.
* R6: trace-level pending set, trace-wide closure.
* R7: string list without structure.
* R8: no acceptance-result evidence exists to verify against.
* R10: incomplete signature and stage mapping.

### 25.7 Corrected architecture and data flow

See ARCHITECTURE "M6.2 corrections". The flow is:

1. collection;
2. controller (identity, commitments, recover, reconcile, decide, admit);
3. annotation (requests, request state, selection, request-specific closure);
4. verification checkpoint;
5. eligibility (verified, unverified or none);
6. populations, the token reservoir and the core (verified only);
7. protection, published before membership;
8. reviews (durable resolution, then reconciliation).

### 25.8 Current versus historical activation verification (D-272, D-274)

* **What establishes availability.** Only a `CopyVerificationRecord` of the same artifact establishes availability:
  * fresh streaming verification of the original write, a verified copy or repack;
  * or a `verified_subset` whose `source_record_id` is the storage record and which was compared with its record.
* **Checks.** All of the following are checked against the storage record; anything else is refused:
  * trace, manifest, storage record (or source) and logical content (full copies);
  * prompt length, processed tokens and candidate layers;
  * method (streaming or the synthetic fixture method).
* **Historical-only evidence.** It gives `activation_unverified`:
  * labels are kept per anchor with `availability="unverified"`;
  * the trace is excluded from adequacy, populations, the token reservoir and the core.
* **Unknown and unavailable.** A trace without evidence stays `none` (auxiliary_partial with
  `activation_unavailable`), distinct from unverified.
* **Point in time.** `verified_at` is an identity input. Corruption after a checkpoint is detected only at the next
  one, and no production expiry period is set.
* **Integration evidence (A).**
  * A real capture with M5 storage, verified, gives `verified_current`.
  * A verified copy whose payload is then corrupted, then deleted, fails re-verification, and the trace is
    unverified.
  * A real retained subset gives `retained_subset` for its own layers only. An uncompared subset is refused.

### 25.9 Eligibility identity and state transitions (D-273)

* **Identity inputs.** The id also binds `verified_at`, `annotation_state`, `annotation_evidence_sha256` (request and
  attempt ids), `annotation_acceptance_basis` and `scope`.
* **State source.** `annotation_request_state` derives the state from durable history: not_requested, pending (any
  outstanding request), failed, deferred, abstained, unresolved (a conflict gap) or selected.
* **Transitions.** Moving from pending to selected changes the id. Records are recomputed per controller call, so no
  stale state persists.
* **Duplicates.** Identical records count once. The same id with different content, or two ids for one trace, fail
  closed in any order.
* **Schema.** The draft schema was extended in place: the record type is new in M6 and was never published outside
  the test namespace.

### 25.10 Admission, reconciliation and stopping semantics (D-275)

* **Call order.** Each call:
  1. recovers durably admitted work without a commitment (all reservations first; a refusal is a blocked pause with
     no execution and no residual reservation);
  2. reconciles the cumulative eligibility over the durable admissions;
  3. re-evaluates, in priority order: integrity failure, owner pause, unresolved prior generation, adequacy
     (`round_incomplete` while work is outstanding; `adequacy_met` stops with zero generation once complete),
     exhaustion, budget, storage and backlog;
  4. admits new work only if nothing above blocks it.
* **Records.** A recovery is always recorded (`reconciliation`, `recovered_assignments`) before any new admission.
  An unchanged decision returns the last record without writing a new one.
* **Executor counts (B).** The test asserts generation counts at each step:
  * owner pause first: 0;
  * resume: 2;
  * backlog at the limit, repeated: 2;
  * one annotation completes, resume: 4;
  * all complete with the threshold met: stop with 4;
  * a further call refused.

### 25.11 Durable controller identity and resource accounting (D-276)

* **Identity binding.** `identity.json` (`cctlid_`) binds the protocol, the candidate frame digest and order, tasks,
  thresholds, adequacy policy, estimate and backlog limit. A mismatch is refused at construction (configuration) or
  at the call (frame).
* **Operational bound.** The bound is recorded per intent and decision, and may be raised.
* **Committed bytes.** These come from `commit-<assignment>.json`. They persist across rounds, sessions and
  interruption, and bytes must be non-negative integers (no bool, float or str).
* **Chain validation on open.** Rejected states:
  * a non-contiguous chain or predecessor;
  * identity or protocol conflicts;
  * intent/round disagreement;
  * double admission;
  * foreign or inconsistent commitments.
* **Membership.** Cumulative membership comes from the durable admissions. Eligibility must belong to an accepted,
  admitted trace with the same question and role, so a foreign or other-protocol trace is refused. Missing
  eligibility is outstanding.
* **Estimate versus bound.** The estimate is an admission check. Actual bytes are committed as measured, and any
  excess is flagged.
* **Counts.** `accepted` is the batch count; `cumulative_accepted` is reported separately.

### 25.12 Annotation and request-specific protection (D-282)

* **Request state.** Each request is recorded, failed or outstanding, read from durable records.
* **Pending gap.** An outstanding request (or caller-named pending) makes the trace a `pending` gap even when an
  older version exists. Two versions of equal priority remain a conflict; no preference is invented.
* **Closure.** It happens only after the selection is durable, and only for `pending_annotation` obligations whose
  reference is a resolved request of a selected trace with none outstanding. It is idempotent.
* **Crash coverage.** Covered before selection (all protection kept), after selection (child termination and an
  ordinary exception; nothing closed, closure on resume) and after reopen.

### 25.13 Unresolved review publication and recovery (D-277)

* **Adjudicated resolution.** It must be an existing human-adjudication version of the same trace and trace
  version, with its adjudication record (resolving outcome), every submission present and matching, at least two
  participants, and the version content equal to the adjudicated annotation.
* **Exclusion.** It needs `resolution_evidence`.
* **Publication.** `ReviewLog.resolve` publishes the resolution, then `reconcile_review_protection` closes the
  obligation. Child termination after the resolution, or before the close, leaves a durable resolution with
  protection awaiting reconciliation, and reconciliation is idempotent.
* **Obligation binding.** A named obligation must exist, be active, have purpose `unresolved_candidate`, match the
  artifact and content, cover every coordinate, and be linked by reference.
* **Conflicts.** A second terminal record of one review is refused.

### 25.14 Real unresolved generation integration (D-278)

* **Report.** `CollectionReport.unresolved_attempts` resolves each entry through the attempt history (attempt,
  assignment, question, protocol, number), keeping the verbatim diagnostic.
* **Review creation.** `open_generation_reviews` validates the mapping against the attempt's trace file and any
  supplied mapping:
  * a disagreement opens an attempt-identified review, which records it;
  * an unreadable trace does the same;
  * with no mapping available, the review is ambiguous and recorded for owner review.
* **Integration evidence (D).** The genuine report from real recovery (trace present, completion evidence removed)
  regenerates nothing. Ingestion is idempotent, and a new session reproduces the same identity.

### 25.15 Frozen judge acceptance guarantees and limitations (D-281)

* **Why refused.** No authoritative acceptance-result workflow exists. A freeze manifest and a partition describe
  what would be evaluated, not that it passed.
* **What is refused.** `from_frozen` always refuses. A hand-built frozen basis is refused at construction, and a
  deserialized frozen selection is refused by the contract.
* **Fixture basis.** `unvalidated_fixture` is valid only with synthetic provenance, in both the selection and the
  eligibility record, so it is never scientific evidence.
* **Missing dependency.** An authoritative judge acceptance-result workflow is an owner decision outside M6.

### 25.16 Complete-trace core and token reservoir design (D-279)

* **Core selection.** Uniform bottom-k by `sha256(salt, "complete_trace_core", trace)` over distinct eligible traces:
  naturally terminated, verified, and every processed position present in every candidate layer. A bounded heap
  keeps memory at O(capacity).
* **Record.** It gives the members (with checkpoint ids), digests, the inclusion probability
  min(1, capacity / eligible), counts and exclusions by reason.
* **Token reservoir.** Unchanged: its frame is all natural traces. The two may overlap.
* **Publication.** `publish_sae_selection` opens `research_core` obligations over every stored coordinate, all
  candidate layers, before membership is published. A child termination after protection leaves protection
  without membership, and the resume completes the publication.
* **Unit test.** 20 traces, core capacity 3, token reservoir 17.
* **Capacities.** These stay OPEN.

### 25.17 Natural-frame provenance (D-280)

* **Binding.** `frame_item(..., admission=controller)` binds the controller admission frame. An assignment
  collected outside the controller is refused, and a definition naming an admission frame admits only its items.
* **Natural frame.** One predetermined frame over several batches is natural. Adaptive rounds are excluded.

### 25.18 Missingness and denominator integrity (D-283)

* **Duplicates.** The duplicate signature includes question and group.
* **Accepted without a trace.** Refused, never counted as a failure.
* **Evidence.** Question and group cells carry evidence, and each cell states `evidence_status` consistently with
  its digest.
* **Denominators.** Controller denominators are kept distinct: batch accepted, cumulative accepted, frame size.

### 25.19 Integrated end-to-end evidence

`tests/end_to_end/test_m6_2_integrated.py` (14 tests) covers:

* **A.** Real capture and storage, verified and unverified eligibility, and a corrupted then deleted copy.
* **A-subset.** A real retained subset.
* **B.** Controller lifecycle with executor counts.
* **C.** Two requests, a genuine adjudication, review and retention, plus ledger reopen.
* **D.** The real unresolved report.
* **E.** Core and token reservoir with real storage and obligations.
* **F.** Readiness and acceptance refusal.

### 25.20 Crash and recovery testing

* **Abrupt termination.** Real children (`os._exit` at a seam, then reopen) cover:
  * the controller after the intent, after collection and after the commit;
  * review after the resolution and before the close;
  * selection after publication;
  * core after protection.
* **Ordinary exceptions.** Controller after the intent, and selection after publication.
* **Verified after recovery.** No duplicate generation, admission or commitment. Committed bytes equal the
  accepted count times 100. Protection is kept, idempotent recovery holds, and nothing is fabricated or regenerated.
* **Not claimed.** No OS-crash or power-loss guarantee.

### 25.21 Existing test modifications and justification

Each change is commented `M6.2` in the test. The original guarantee is preserved or strengthened.

* **Synthetic checkpoint.** These helpers and sites now pass the stand-in's real synthetic checkpoint
  (`Availability.verification`), recorded as `synthetic_fixture` (R1):
  * `_el` and `_fi` in `test_m6_1_corrections.py`;
  * `_elig` and `fi` in `test_m6c_causal_eligibility.py`;
  * two sites in `test_m6_1_integrated_controller.py`.

  The duck-typed stand-in is no longer current evidence.
* **`test_c2_baseline_is_primary_and_binds_annotation_content`.** It asserted `verified_current` for the synthetic
  stand-in. It now asserts `synthetic_fixture`, plus the checkpoint id and time.
* **`test_c2_partial_capture_never_primary_even_when_storage_complete`.** A verification without its storage record
  was `auxiliary_partial`; it is now refused, which is stricter.
* **`test_c2_storage_and_verification_must_be_the_same_artifact`.** It now also asserts that the historical-only
  case is `activation_unverified` and that a subset without a source link is refused.
* **Rounds stubs (`rounds_world`, `_stub`).** They used fake trace ids. They now use the accepted traces, because
  R3 validates eligibility against admitted work.
* **`test_c5_controller_exhaustion_backlog_and_adequacy_on_complete_rounds_only`.** It reopened a stopped history
  under another backlog limit. That is now refused, and the same identity still reads the stop.
* **`test_c7_unresolved_review_establishes_and_only_a_disposition_closes_protection`:**
  * an exclusion needs evidence;
  * closure happens only through `ReviewLog.resolve` after the resolution is durable (asserted);
  * the structured report replaces the string list;
  * a missing mapping is recorded as ambiguous instead of raising.
* **`test_c7_selection_requires_an_explicit_acceptance_basis`.** It asserted that hand-built frozen bases select
  versions (the R8 defect). It now asserts their refusal.
* **`test_unresolved_review_lifecycle_append_only` (M6-D):**
  * the fabricated adjudicated resolution is now refused, so the test resolves by documented exclusion;
  * the message match was updated;
  * contract checks use `model_validate`;
  * a generation review names its attempt.
* **`test_m61_controller_drives_...`.** `hold_second` is lazy, because eligibility is now also reconciled before
  admission.

No M0-M5 test was modified, and no test was removed, skipped or weakened.

### 25.22 Full regression results and resource usage

* **Resource check.** Before each heavy run:
  * physical memory, commit headroom, Python processes and disk were recorded;
  * no Python process was running;
  * runs were strictly sequential under the bounded memory monitor (critical available-memory threshold 400 MB).
* **Reproductions.**
  * M6.1 snapshot: 13 passed.
  * Corrected tree: 13 failed at the defect assertions.
* **Focused M6/M6.1/M6.2 suite.** 203 passed in 111.8 s.
* **Selection-publication crash regression.** Run on its own: 1 passed.
* **First full-suite attempt.** It was stopped externally under host memory pressure at about 65%, with no failures
  up to that point. It is not counted.
* **Final full suite.** `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default`:
  * **1661 passed, 1 skipped, 21 deselected**, 0 failed, 0 warnings;
  * exit code 0, 380.9 s.
* **New tests.** The M6.1 baseline was 1597 passed. The 64 new tests are 50 unit tests in
  `test_m6_2_corrections.py` and 14 integrated tests in `test_m6_2_integrated.py`. The existing skip and
  deselections are unchanged.
* **Monitor peaks:**
  * process-tree private memory 1351 MB;
  * largest single process 730 MB;
  * at most 5 processes;
  * minimum available system memory 2781 MB;
  * the watchdog never triggered.

### 25.23 Decision-register changes

* **New entries.** D-272..D-283 are engineering entries; none is an owner decision. They refine D-252, D-253,
  D-261, D-265, D-267, D-268, D-270 and D-271.
* **Supersession.** D-281 partially supersedes the D-270 frozen-acceptance pathway.
* **Other files.** The summary index and change log were extended.

### 25.24 Remaining limitations and empirical decisions

* **Point in time.** Verification is point-in-time. Freshness and expiry policy is OPEN.
* **Judge acceptance.** Frozen acceptance awaits an acceptance-result workflow (owner).
* **Byte estimate.** The estimate is an admission check, not a hard bound.
* **Request states.** Failed is recognised only for invalid output, and a worker error stays outstanding. No
  request withdrawal or exclusion mechanism exists, so such requests keep their protection.
* **Ambiguous unresolved generations.** They need owner review.
* **Open values.** Capacities, thresholds, horizons and quotas remain OPEN. No production storage parameter was
  selected.
* **Open-time cost.** Controller chain validation and request-state lookups add open-time cost that was not
  benchmarked.

### 25.25 Scientific production NO-GO and M7 boundary

* **Scientific production.** NO-GO.
* **Not done:**
  * no release or deletion was performed, and `execute_release` remains unavailable;
  * no pretrained model, GPU, paid service or human campaign was used.
* **M7.** Not started. The eight-step post-M8 workflow is unchanged.
* **Offline M6.2 engineering.** Ready for independent review.

## 26. M6.3 independent-review corrections (C1-C3; D-284..D-286)

### 26.1 Starting state and M6.2 baseline

* **Scope.** M6.3 is a narrow corrective round with exactly three owner-approved packages (C1-C3) and one owner
  decision recorded on D-281. Nothing else was changed in scope.
* **Starting point.** HEAD `6d4578c` (M0-M5), with the uncommitted M6, M6.1 and M6.2 work unchanged in place.
* **Baseline.** The M6.2 full offline suite: 1661 passed, 1 skipped, 21 deselected, 0 warnings, exit 0.
* **Snapshot.** The complete M6.2 source tree was preserved outside the repository before any change, so that the
  original reproductions ran against the exact reviewed sources.
* **Preserved tests.** The M0-M5 tests were checksummed and are unchanged byte-for-byte.

### 26.2 Original reproductions

Ten targeted reproductions ran against the preserved M6.2 tree. All 10 confirmed the review findings.

| Finding | Observed on M6.2 |
|---|---|
| C1-A | two reviews of different annotation versions of one trace and origin shared one obligation; resolving the first left the second review open with no active protection |
| C1-B | an adjudicated resolution naming a nonexistent version was published through `resolve` and `put` without the history, and closed the protection |
| C2-A | recovery of a durable admission intent executed 2 model forwards each under owner pause, integrity failure and a zero budget; the insufficient-storage control executed 0 |
| C2-B | with two accepted generations and no eligibility, `accepted_traces` was 0 and `generation_attempts` was `None` |
| C3-A | an unverified frame item with positions contributed them: 1 unverified item, 2 positions selected |
| C3-B | a reservoir mapped to another trace's storage record was published and protected 0 coordinates of the sampled trace |

On the corrected tree, the same file gives 9 failures and 1 pass. Each failure is now a refusal or count that
contradicts the M6.2 behaviour, and the pass is the storage control, unchanged by design:

* **C1-A.** The obligations differ.
* **C1-B.** "only against the authoritative annotation history … refused".
* **C2-A.** 0 forwards instead of 2.
* **C2-B.** `accepted_traces` 2 and `generation_attempts` 2.
* **C3-A.** "unverified frame item offers 7 position(s)".
* **C3-B.** "original storage record and verification checkpoint are both required".

### 26.3 C1: independent unresolved-review protection (D-284)

* **Root cause of C1-A.** The obligation reference was built from the trace, the origin and the attempt. It did not
  include the review's identity, so distinct reviews of one trace and origin shared one obligation. Once either
  review closed that obligation, the other review was left unprotected.
* **Root cause of C1-B.** `ReviewLog.put` and `ReviewLog.resolve` verified an adjudication only when a history was
  supplied. A deserialized record could also be published without its identity being re-derived.
* **Correction.**
  * Each review lifecycle has its own protection, `review:<lifecycle_id>`, where the lifecycle id is the first open
    review's identity.
  * A reopening of a kept-unresolved review continues its lifecycle and still-active protection. One kept review is
    reopened at most once, and a closed protection is never accepted for an open review.
  * Publication (`put`, on every pathway) re-derives the record's identity and validates its predecessor, version,
    lifecycle, conflicting terminal records and protection link.
  * An adjudicated resolution requires the authoritative history and fails closed without it.
  * Reconciliation re-validates every awaiting resolution before any closure, and closes only that resolution's own
    lifecycle obligation.
* **Limitation.** The draft review schema gained two fields in place. The schema was never published outside the
  test namespace.

### 26.4 C2: execution restrictions and denominators (D-285)

* **Root cause of C2-A.** When recovering an intent without commitments, the controller checked only the storage
  reservations before re-executing. Owner pause, integrity failure and budget were checked only for NEW admissions.
* **Root cause of C2-B.** `population_summary` derived `accepted_traces` from the eligibility records and was never
  given the attempt history.
* **Correction.**
  * During recovery, reservations, then integrity, owner pause and budget (`<= 0` is exhausted), are checked before
    any previously unexecuted forward.
  * Under a restriction, the call records a resumable `pause` with `unexecuted_admission` outstanding. The intent,
    identities, order and committed bytes are preserved, and a later permitted call recovers the admission exactly
    once.
  * Already-generated work is reconciled without generation (zero new attempts) and committed. Under an integrity
    failure nothing is executed, recovered or committed.
  * Denominators come from the attempt history of admitted assignments only. Without that history,
    `accepted_traces` is `None`.
* **Limitation.** No automatic retry was introduced. A technical retry happens only under the protocol's existing
  retry policy, and is one more attempt, never one more accepted trace.

### 26.5 C3: verified reservoir membership (D-286)

* **Root cause of C3-A.** Reservoir construction offered every item's positions and did not check `verified`.
* **Root cause of C3-B.**
  * `obligations_for_reservoir` trusted the mapping from trace to storage record supplied at publication.
  * The reservoir did not record the evidence each sampled trace was sampled from.
* **Correction.**
  * An unverified item that offers positions is refused. A verified item must carry complete checkpoint evidence and
    offer only processed positions, and unverified items never enter the sample or its denominator.
  * The reservoir records a `ReservoirMember` for each sampled trace, kept in the on-disk frame registry.
  * Before any obligation is opened, publication validates the following for each sampled trace:
    * the trace;
    * the original record and capture;
    * the checkpoint;
    * the logical content, or for a subset, its source link;
    * the prompt offset;
    * the stored and verified coverage of every selected full-sequence coordinate in every layer.
  * Obligations bind the original artifact. Every obligation must be active before membership is written.
* **Limitation.** The draft reservoir schema gained `members` in place. Sampling algorithms, probabilities and
  capacities are unchanged.

### 26.6 Integrated coverage

`tests/end_to_end/test_m6_3_integrated.py` holds 7 scenarios, all passing.

* **Scenario A: reviews.** Real capture and M5 storage, the AnnotationHistoryStore, two annotation versions, the
  ReviewLog, the ObligationLedger and the retention planner. The scenarios cover:
  * an exclusion after abrupt termination;
  * a refused forged adjudication;
  * idempotent recovery that closes only the first protection, after which the planner still retains all the
    remaining review's stored coordinates;
  * a genuine adjudication terminated before closure, then re-validated with the history.
* **Scenario B: controller.** Abrupt termination after the intent, then resume under owner pause, integrity failure,
  a zero budget and insufficient storage, each executing 0 forwards.
  * The permitted resume executes the same admission exactly once.
  * The denominators are authoritative even when eligibility is unavailable.
  * Termination after collection is resumed under owner pause, committing the produced evidence once.
* **Scenario C: reservoir.** Real storage and checkpoints.
  * Unverified historical evidence is never sampled.
  * A wrong mapping between two genuine artifacts is refused, leaving no obligation and no membership file.
  * The exact coordinates are protected alongside an independent pending obligation, as the planner shows.
  * A source-linked retained subset binds the original artifact.
  * Termination after protection and before membership is followed by a validated, idempotent resume.

### 26.7 Crash evidence

* **Method.** Children run through `selfcorr.testing.m6_crash` and terminate with `os._exit(17)` at the named seam.
* **New modes.** The review mode accepts an optional history directory. The reservoir publication mode accepts a
  reservoir plus records.
* **Seams covered:**
  * controller `after_intent` and `after_collection`;
  * review `after_resolution` and `before_close`;
  * reservoir `after_protection`.
* **Scope of the claim.** Children model abrupt process termination followed by reopen. No OS-crash or power-loss
  guarantee is claimed.

### 26.8 Test modifications

Six existing M6-family tests were changed. Each change is directly required by C1-C3 and marked `M6.3 (D-28x)`.

| Test | Previous behaviour | Reason for the change | Guarantee preserved |
|---|---|---|---|
| `test_m6d_rounds_review.py::test_population_summary_keeps_denominators_distinct` | asserted `accepted_traces == len(eligibilities)` | the C2-B defect itself | distinct denominators, now asserted from supplied acceptance (and `None` without it) |
| `test_m6_2_corrections.py::test_r5_genuine_adjudication_resolves_durably_then_closes` | reconciled an adjudication without history | C1-B: reconciliation now requires the history | durable resolution, then closure |
| `test_m6_2_corrections.py::test_r5_named_obligation_binding_is_verified` | reference `review:<trace>:<origin>` | C1-A: reference is the lifecycle | the named obligation binding is verified |
| `test_m6e_retention.py::test_reservoir_obligations_cover_entries_only` | a stand-in reservoir without evidence | C3-B: evidence is required | obligations cover the sampled entries only, plus a new refusal assertion |
| `test_m6_annotation_collection_retention.py::test_m6_offline_pipeline` | reservoir publication without checkpoints | C3-B | the offline pipeline end to end |
| `test_m6_2_integrated.py::test_e_core_and_token_reservoir_with_storage_and_obligations` | reservoir publication without checkpoints | C3-B | core and reservoir obligations over real storage |

* **Fixture change.** `controller_world` gained an optional `retry_limit` pass-through to the existing collection
  fixture. Its default keeps the earlier behaviour.
* **Unchanged.** No test was removed, skipped, marked as expected to fail or weakened.

### 26.9 Full regression and resources

* **Command.** `python -m pytest -q -p no:cacheprovider -W default`, run sequentially under the existing memory
  watchdog with the 400 MB critical available-memory threshold.
* **Before the runs.** Available physical memory, commit headroom, free temporary disk and the absence of earlier
  test processes were checked before each substantial run.
* **Reproductions.** 10 on the preserved M6.2 tree, all confirming the findings.
* **Incremental tests.** `tests/unit/test_m6_3_corrections.py`: 15 passed.
* **Integrated and crash tests.** `tests/end_to_end/test_m6_3_integrated.py`: 7 passed.
* **Focused M6-family suite.** 12 modules: 226 passed, exit 0.
* **Full run 1: exit 1.** 1679 passed, 4 failed, 1 skipped, 21 deselected.
  * All four failures were decision-register consistency tests (`test_m1_register_and_configs.py` and
    `test_m1_1_corrections.py`).
  * The cause was the new D-284..D-286 rows, which contained line breaks and so split the Markdown table rows.
  * Each row was rewritten as one line, keeping its lists as inline enumerations, and the 49 register tests passed.
  * The logs of this run are preserved.
* **Full run 2 (final): exit 0.** 1683 passed, 1 skipped, 21 deselected, 0 warnings, in 374.1 s.
  * Against the M6.2 baseline (1661 passed), that is +22, the new M6.3 tests.
  * The watchdog never stopped the run.
  * Peak private memory of the test process tree: about 1.3 GB.
  * Minimum available physical memory: about 3.3 GB.

### 26.10 Register updates

* **Engineering entries.** D-284 (C1), D-285 (C2) and D-286 (C3), one consolidated entry per package, with the
  summary index and change log extended.
* **D-281.** A dated M6.3 owner-approval note (2026-12-21) accepts D-281 as the offline M6 judge-acceptance
  mechanism.
  * Genuine scientific judge acceptance is deferred to the post-M8 experimental preparation.
  * The refusal and the synthetic fixture basis are preserved, and no judge workflow or threshold was introduced.
  * This deferral is not an M6 acceptance blocker.
* **Other documents.** ARCHITECTURE, TESTING_STRATEGY and the ROADMAP dependency line were updated, and the
  REPOSITORY_INVENTORY was regenerated.

### 26.11 Limitations

* **Point in time.** Verification remains point-in-time. Freshness policy is OPEN.
* **Reopened reviews.** A reopened review continues one lifecycle. A second reopening of the same kept review is
  refused and needs owner action.
* **Unchanged design.** Retry policy, sampling design, capacities, thresholds, horizons, quotas and storage parameters
  are unchanged and remain OPEN where they were OPEN.
* **Scientific judge acceptance.** Deferred to post-M8, by the D-281 owner decision.

### 26.12 Scientific production NO-GO and M7 boundary

* **Scientific production.** NO-GO.
* **Not done:**
  * no release or deletion was executed;
  * no pretrained model, GPU, paid service or human campaign was used.
* **M7.** Not started.
* **Offline M6.3 engineering.** Ready for independent review.
