# TV-I2.1 Execution Contracts and Technical Isolation Report

Date: 2026-12-23. Branch `activations`, base commit `48e1213` plus the uncommitted TV-I1 work. **OFFLINE / SYNTHETIC.**
First of three increments. For independent review; this report does not declare acceptance. Paths are relative to
`src/selfcorr/` unless they start with `docs/`, `tests/` or `configs/`.

## A. Summary

- Every execution can now state what it is for and where its input comes from. The assignment id covers both, and
  attempt, trace, capture, stored blocks and storage record derive their ids from it. Technical and synthetic work can
  therefore not be turned into scientific work by relabelling, moving, copying, recovering or retrying it.
- Scientific eligibility is derived from the complete chain and an owner signature over the candidate frame. Nobody can
  state it. Every real answer today is a refusal.
- Foundations without operation: a plan for a pretrained execution that lists what is unresolved, primary and retry
  allocations with pure admission rules, durable incidents bound to their failed evidence, evidence of one sequence.
- F1 and F2 were reproduced on the unchanged code, corrected and covered by tests.
- Why it matters: a technical run samples naturally and looks exactly like a scientific trace. Without this binding,
  validation traces chosen for technical reasons could enter annotation, probes or SAE training unnoticed.

Not done, by scope: runner, model loading, GPU, reference execution, ledger integration, monitoring, qualification gate,
real incidents, signing, enrolment. Validation levels 2-5 remain unestablished; scientific execution remains NO-GO; the
hybrid reference remains an unqualified candidate.

## B. Baseline, F1 and F2

Before any change: 0 staged files, nine accepted identities reproduced, 32 prompts, 99,456 capped emissions.

| | Reproduced on the unchanged code | Root cause | Now |
|---|---|---|---|
| F1 | BOS 1, EOS 2: a controlled stream that starts with EOS had no problem | The first id was only checked for being *some* special id | `stream_problems` needs the exact `bos_id`, which must be a special id; original and changed-suffix stream are both checked, for each regime length |
| F2 | An explicitly empty boundary mapping `{}` gave the planning sentinels 32, 4,096, 8,160 | `boundaries or defaults` treats empty like missing | Defaults apply only to `None`. `realized_selection` takes observed boundaries, needs both event categories, and refuses missing categories, positions out of range, a shard start without a block start and gaps above the block size |

Tests: `tests/unit/test_tv_i2_corrections.py`. Evidence: `evidence/f1f2_before.json`, `f1f2_after.json`.

## C. Architecture and reuse

```
 CollectionProtocol.execution ──► CollectionAssignment.execution {purpose, input_origin}   (part of assignment_id)
                                        │ id of id of id ...
        GenerationAttempt ◄─────────────┘
          │        └──► ReasoningTrace.binding ──► CaptureManifest ──► blocks/journal ──► ActivationStorageRecord
          │                         │                                     store.json: one namespace per store
          ▼                         ▼
   lineage_problems(assignment, attempt, trace, manifest, storage)          one check, from content
          │                                       │
          ▼                                       ▼
   scientific_blockers(+ candidates,      require_population_scope: annotation, eligibility, populations,
     approval, trust): derived              reservoir, rounds, adequacy, observation sets; lineage audit
```

Reused unchanged: engine, `DynamicCache`, capture observer, storage format, journal and recovery, assignment and attempt
ids, plan and decision signatures, `verified_reconciliations` (D-328), readiness gates, `LIMIT_DIMENSIONS`, hybrid
coverage, numerics.

| New | Why it is needed |
|---|---|
| `contracts/purpose.py` | identity, chain check and population check in one place instead of one per consumer |
| `authorization/eligibility.py` | eligibility needs signature verification, which contracts must not import |
| namespace `technical` | real validation runs are neither synthetic (`test`) nor research material (`scientific`) |
| generation kind `controlled` | a fed token sequence was only expressible as natural, intervention or unknown |
| `validation/technical/execution.py` | separates a plan from an observation of an environment; no existing contract does |
| `validation/technical/budget.py` | signed limits and the ledger have no unresolved values, no reserve and no retry unit |
| `validation/technical/records.py` | an incident had no link to evidence; no record held direct A-B, A-C, B-C obligations |

Deliberately avoided: a purpose field copied onto every record (it could contradict the assignment); a second engine,
capture or store; a runner stub; a new gate; a builder for technical assignments (the fixture prompts are in no master
pool, so its inputs are decided with the runner in TV-I2.2).

## D. P1-P14

| | Disposition |
|---|---|
| P1 | `ExecutionIdentity` has two required fields. New non-test protocols and all technical records must carry it. Synthetic protocols may still omit it and then count as unstated |
| P2 | Frozen, in `assignment_id`, in the protocol digest, eligibility id and frame item digest |
| P3 | Table below |
| P4 | `scientific_blockers`: missing, unknown, contradictory, mixed, technical and synthetic input is refused |
| P5 | A purpose other than `scientific_collection` is a blocker by itself, whatever else is supplied |
| P6 | The same contracts, capture and store carry all purposes. Not yet exercised by a real run |
| P7 | Artifact roots `test/`, `scientific/`, `technical/`; an activation store declares one namespace and refuses others at publication |
| P8 | Seven origins, apart from the purpose; the observation method stays with the reference contracts |
| P9 | `ReferenceArtifact`: origin, method, exact input; `reference_computation` permits no generation trace |
| P10 | Boundary table below |
| P11 | Retry, republication, copy and subset compare namespaces with their source; the attempt chain keeps the purpose |
| P12 | Section E |
| P13 | Section I |
| P14 | Section K |

**Propagation.** Only the assignment and the eligibility record hold the purpose; the rest is bound.

| Record | Binding | Checked by |
|---|---|---|
| technical or execution plan | field `execution`; `ExecutionPlan.purpose = technical_validation` (no trust verifies it) | contract; `verify_approval` |
| protocol, assignment | field; protocol digest, `assignment_id` | contract, `run_collection`, `check_generation_acceptance` |
| attempt, retry | `attempt_id` from `assignment_id` and number; namespace | `check_attempt_history`, `lineage_problems` |
| trace | binding to assignment and attempt; `trace_id` from `attempt_id`; kind against origin | `lineage_problems`, lineage audit |
| capture manifest, blocks | ids from trace and attempt; namespace | `check_manifest_against_*`, `finalize_completed` |
| storage record, copy, subset | ids; namespace of record and store | `publish_record`, `require_same_scope` |
| annotation subject | carries its assignment; `execution` is read only through the verified binding | `RevisedTraceSubject.execution` |
| eligibility, frame item | field in id or digest, taken from the subject | contract, population check, lineage audit |
| technical evidence, incident | field; ids of plan, unit and attempt | contracts in `records.py` |

**Origins.** Scientific collection: `natural_sampled` only. Technical: everything except `synthetic_fixture`. Fed and
prefilled input makes a `controlled` trace, which can never be a scientific one. Negative controls and injected defects
are never population material.

**Eligibility.** Purpose, origin and eligibility are independent. An empty blocker list needs all of: five valid records
that form one chain; purpose `scientific_collection`; the existing trace requirements (`primary_corpus_blockers`,
unchanged); an accepted attempt; complete original capture; complete storage; an unrevoked plan signed under production
trust for a scientific collection with the same release, model and tokenizer, whose approved candidate frame contains
the assignment. Annotation, verification currency, roles and lifecycle stay with their existing checks.

| Consumer | Boundary |
|---|---|
| annotation, step extraction | `accepted_subject`, `annotate_accepted` |
| eligibility, selection | `task_eligibility` |
| evaluation and training populations | `natural_population`, `balanced_final_evaluation` |
| datasets, probe training and evaluation | `build_observation_set`; views, normalization, weights and directions accept only its result |
| SAE reservoir and view | `frame_item`, `_check_item`; `sae_view` |
| steering | `contrastive_*`, `coordinates`: inputs descend from observation sets; output gate unchanged |
| instrumentation | `generation_counters` refuses controlled feeds; a technical natural run may be measured |
| adaptive stopping | `RoundController.run_round`, `measure_adequacy` |
| retention | `plan_retention` already accepts synthetic records only; the obligations of technical originals are not reduced |
| release and publication | lineage audit: mixed purposes, foreign namespaces, wrong kinds |
| **absent**: opened scientific consumers | must call `require_scientific`; until then `population_problems` refuses every non-synthetic output |

`causal_boundary_anchor_set` and `activation_state` judge single records and admit nothing; they were left alone.

## E. Compatibility and identities

- New fields are optional and left out of the serialized form when unset. Old records keep bytes, digests and ids: the
  test compares with an id computed by the unchanged code. No schema version changed, nothing is migrated or rewritten.
  Code from before this increment refuses records with the new field instead of misreading them.
- A record without purpose stays readable. Synthetic ones stay usable offline, but never mixed with stated ones. None is ever
  scientifically eligible.
- An activation store without a declared namespace is a `test` store. Stage 6 has never written another one.
- Signed plans and decisions: text, ids and signatures unchanged. `technical_validation` is an additional plan purpose,
  limited to four bounded operations and refused by synthetic and production trust alike. An old approval gains nothing.
- `mode` of `RunManifest` still allows only `test` and `scientific`.

| Identity | Value | State |
|---|---|---|
| Fixture | `0744c30ce35dbed6f0a11ebf48d26c8a57effff2b75cd25a6c12ad8ddec25ea6` | unchanged |
| Numerical policy | `33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d` | unchanged |
| Isolated checkpoint policy | `4ddc5deb8365c97759cf48af3ce88222747e3b65736fa6e1d69b4e63333c562e` | unchanged |
| Isolated plan | `00ae0db271d87b895dcf75b514f24c30452727dceda57503e2485bdf1a11735e` | unchanged |
| Hybrid policy | `88182476684ab16040a0a08fe6313fedad5dab344ef79c5e0a5a65375e639be4` | unchanged |
| Hybrid plan | `504749bc097859b7d8554e76bd1eaa1a5336e4938deac08fff49c3d1cfe7619f` | unchanged |
| Supplement | `70126130602cbd66c8f7fca932699aa5296e60864ba127778fac1a913e5a242a` | unchanged |
| Isolated planning basis | `bed6eb7e1426db37063be2d56a78910c6f46c3e45ef9eb8280c19637f58a6eee` | unchanged |
| Hybrid planning basis | `51410752a302a3c86ad4f478f27f2f2d34dc903e1020e77b07a31298c92b180a` | unchanged |
| Hybrid basis with one retry | `25e0ffa86dcc7e75b7aed72c17d2b2bf965f15ca8c154f1ee90de3a3db756285` | new successor beside the original |
| Campaign allocation | `d10ef75327237dffe8d315b28bd8f75fe52c6b0600a6167164ad44e844bfa5dc` | new |

## F. Execution contracts

`PretrainedExecutionPlan` binds operation, cases, model and tokenizer revision, architecture, generation, capture,
numerical and reference configuration, BF16, `DynamicCache`, one device and the workload. Its `environment` holds file
inventories, special tokens, template, commit, software, device and attention backend; `unresolved` lists what is
missing. `ObservedEnvironment` is what a runner will report. `inventory_problems` hashes files that exist; it was run on
synthetic files only. `require_executable` always refuses, also for a complete plan with a matching observation: a
digest shows no verification, and no technical authorization can be verified.

Envelope: 4,096 natural prompt tokens, 32,768 generated positions, context 36,864, smaller values and the allocated
context representable. The engine's offline limits (64 rows, 4,096 new tokens, 4,096 prompt tokens) and
`authorize_offline_model` are unchanged. Readiness operations classify what runs; the purpose classifies what results.

Unresolved: file hashes, special tokens, template of the real tokenizer, environment, device, throughput, peak memory.

## G. Resources and retries

| | Primary | Shared reserve | Total |
|---|---|---|---|
| Money | USD 135 | USD 15 | USD 150 |
| H200 time | 18 h | 2 h | 20 h |
| Generated tokens | 900,000 | 100,000 | 1,000,000 |
| Storage | 450 GiB | 50 GiB | 500 GiB |
| External calls | 0 | 0 | 0 |
| Questions, attempts | unresolved | unresolved | unresolved |

- Integers in the seven existing dimensions. Zero permits nothing; `None` is unresolved: it fits no need, and it cannot
  become a signed limit. The 10 GiB metadata allowance stays a planning figure outside these limits.
- Kinds of work stay apart. Sampled and fed tokens are charged as generated tokens, written bytes cumulatively as storage.
  Prompt, starting context, reference work, dense capture, retained bytes and peaks stay visible and are charged to no
  dimension of their own; they cost GPU time. Peaks are maxima, never sums.
- `LogicalUnit.unit_id` follows from purpose, plan, case, run, sequence, method, seed, input and configuration. Attempts,
  processes and execution plans are not part of it. Other content at the same planned place is refused as changed work.
- First attempts use the primary allocation, retries the reserve. A failed attempt is charged; an unknown part of its
  consumption keeps the whole reservation. `PhaseLimit` narrows the campaign and counts retries.
- Transient (RT2): `hardware_fault`, `process_interrupted`, `infrastructure_timeout`. Memory exhaustion and unknown
  exceptions are not shown to be transient and go to the owner.
- The estimates without retries keep meaning and digest. Beside them, for the combined hybrid scenario:

| Calculated | Without retries | At most one retry each |
|---|---|---|
| Generated tokens | 212,165 | 312,165 (limited by the reserve) |
| Reference forwards, ceiling | 28,179 | 56,358 |
| Reference tokens, ceiling | 76,880,787 | 153,761,574 |

The reference ceiling follows from the units: each may be repeated once. It is no 10% allowance. What can really happen
is limited by GPU time in the reserve, and throughput is unknown. Open for TV-I2.2: durable ledger, reservation before
launch, metering, monitoring, shutdown.

## H. Incidents and evidence

`TechnicalIncident` is a durable record whose id covers its complete content. A failure names the exact failed
`GateEvidence`; investigation, undefined, incomplete, blocked and missing are other dispositions and also block. Severity
3 does not lift a blocking rule. An unresolved scope covers everything.

`incident_state` reads the state from the evidence and signed decisions through the unchanged `verified_reconciliations`
(D-328). It reports `resolved_by_verified_decision` only for a decision about that failure with a passing record of the
same operation, requirement and namespace. The failed evidence stays failed. References to the correction and the
decision are results, never fields of the incident, so nobody can write them into it. **R7 stays in force**: the offline
summary (`evidence.qualification`) does not use this function and still lifts nothing.

Retention: A mandatory, B diagnostic, C temporary. An unknown kind and everything about a failure is A. Nothing is deleted.

`SequenceEvidence` binds the basis, the hybrid coverage and the direct pairs A-B, A-C and B-C, and lists outstanding
obligations. `receive` judges it again against the receiver's own basis through `check_basis`. Its only qualification
value is `none`. Independent configurations can be named, not established. Open for TV-I2.3: G1 gate, real incidents,
investigation decisions, cumulative reconciliation.

## I. Adversarial verification

Chains with really stored activations of a random-weight CPU model; technical and scientific labels are fabricated.
Expected in every row: refusal or a reported problem. Observed: as expected.

| Attack | Test in `tests/unit/test_tv_i2_isolation.py` or `test_tv_i2_integration.py` |
|---|---|
| Relocation and copying | `test_copying_keeps_the_purpose_and_the_copy_is_no_more_eligible`, `test_a_store_holds_one_namespace` |
| Relabelled trace, attempt, manifest, storage record | `test_relabelling_any_record_of_a_technical_chain_is_found` |
| Mixed manifests, assignment substitution | `test_substituting_records_across_purposes_is_found`, `test_the_release_lineage_audit_reports_mixed_and_relabelled_corpora` |
| Removed purpose | `test_removing_the_purpose_breaks_the_assignment` |
| Contradictory lineage | `test_a_trace_bound_to_another_assignment_does_not_borrow_its_purpose` |
| Reference instead of an original | `test_a_reference_artifact_is_never_an_original` (contracts file) |
| Controlled feed, technical natural and synthetic import | `test_only_scientific_material_can_reach_the_authorization_question`, `test_a_controlled_feed_cannot_be_presented_as_natural` |
| Recovery, republication | `test_recovery_and_republication_cannot_change_the_purpose` |
| Retry | `test_a_retry_keeps_the_purpose` |
| After success, even with a valid signature | `test_eligibility_follows_from_the_signature_over_the_exact_candidates` |
| Direct construction, deserialization, `model_copy` | `test_identity_bearing_nested_data_cannot_be_changed`, `test_a_subject_without_its_own_assignment_is_no_research_material` |
| Legacy records | `test_records_from_before_keep_bytes_and_ids_and_never_become_eligible`, `test_an_old_scientific_looking_record_without_purpose_is_refused` |
| Forged eligibility in populations and stopping | `test_forged_or_mixed_eligibilities_enter_no_population_and_stop_nothing` |
| Retry reset, third attempt, borrowed reserve | `test_the_retry_unit_cannot_be_renewed`, `test_failed_work_is_charged_and_the_reserve_is_shared` (contracts file) |
| Unsigned, foreign, revoked or unrelated decision | `test_only_a_signed_decision_about_the_exact_failure_settles_an_incident` (contracts file) |

Limits:

- An id is no signature. A completely fabricated and consistent chain passes `lineage_problems`; the signed candidate
  frame stops it from becoming eligible. The signature covers assignments, not the results of the run.
- The positive derivation was shown once, with a disposable key and a stand-in for production trust. It qualifies nothing.
- A technical trace alone does not show its purpose, only its namespace and excluded role; the assignment is needed.
- Python objects are no security boundary, and file permissions were not part of this increment.
- Budget rules judge the history they receive. A withheld attempt is only excluded by a durable ledger (TV-I2.2).

## J. Regression

Command per group: `python -m pytest -q --tb=short <files>` (`tools/suite.py`), 20 groups in sequence, never overlapping,
all on the same code (`evidence/code_at_full_run.txt`, checked again before the run was resumed).

| | Before (TV-I1) | Now |
|---|---|---|
| Passed | 2,402 | 2,520 |
| Failed | 0 | 0 |
| Skipped | 1 module | 1 module |
| Deselected by default (`network`, `browser`) | 21 | 21 |

- **Node ids.** One process collected the whole suite: 2,520 ids. The groups collected and executed exactly these; nothing
  missing, additional or repeated, in both directions, and the 21 deselected ids are equal. All 2,402 earlier ids still
  exist; 118 are new, all in the four `test_tv_i2_*` files.
- **Memory.** Watchdog limit 400 MB of free memory. Lowest value 1,050 MB; it never intervened.
- **Interruptions.** A first run was stopped by the operator in group 2 to add `PhaseLimit`, and started again from the
  beginning. The complete run was stopped from outside in group 16, for low system memory, while no test had failed;
  groups 16-20 then ran in the foreground, group 16 in full. Total test time 24 minutes.
- **Skip.** The Reasoning Gym library tests skip as a module because that optional package is not installable here.
- **Warning.** Every log ends with an unclosed-file warning of the node-id recorder of this review (`tools/plug/tvnodes.py`),
  not of the repository; the recorder in the package is corrected.
- **Changed assertion.** One, in `test_tv_admission.py::test_the_token_stream_is_never_forced_past_an_end_of_sequence`: a
  second stream that is too short is now reported by its length; before, it was called an unchanged suffix. The calls name
  the BOS id. Nothing else changed in an existing test.
- **After the last documentation change** the repository, documentation and TV tests ran again: `evidence/runs/final`.
- **Limit.** Groups are separate processes, so effects between files of different groups are not covered.
  `test_tv_i2_integration.py` and the end-to-end files cover the chain within one process. CPU and Windows only.

## K. Changes

Differences to the initial snapshot; the TV-I1 files were uncommitted before and are marked. Lines: added / removed.

| Stage 6 file | Lines | Change and reason |
|---|---|---|
| `contracts/common.py` | 7/6 | namespace `technical`, as strict as `scientific` (clean commit, config digest, pins) |
| `contracts/collection.py` | 20/5 | `execution` on the assignment and in its id; technical work serves no role; retries stay in their namespace |
| `contracts/reasoning_trace.py` | 8/4 | kind `controlled`, never scientific; pins for technical traces |
| `contracts/capture.py` | 2/2 | original capture of a controlled trace is permitted; replay rule covers `technical` |
| `contracts/manifest.py` | 1/1 | keeps the earlier domain of pilot and full runs despite the new namespace |
| `contracts/research.py` | 9/1 | `execution` on the eligibility record and in its id |
| `contracts/execution_plan.py` | 7/1 | plan purpose `technical_validation` for four bounded operations |
| `authorization/verify.py` | 1/1 | synthetic trust settles no technical evidence either |
| `storage/paths.py`, `storage/ids.py` | 1/1, 2/0 | artifact root `technical`; id prefix `tinc` |
| `generation/assignments.py` | 11/3 | protocol states purpose and origin and passes them on; other inputs are refused |
| `generation/natural.py` | 3/2 | run and acceptance compare the purpose of assignment and protocol |
| `annotation/revised.py` | 15/1 | the subject carries its assignment; purpose checked before annotation |
| `activations/store/backend.py` | 19/2 | one namespace per store, checked before an index or record is published |
| `activations/store/recovery.py`, `sink.py`, `copying.py`, `subset.py` | 3/0, 2/0, 2/0, 2/0 | the new record keeps the namespace of its source |
| `research/eligibility.py`, `populations.py`, `reservoir.py`, `rounds.py` | 5/1, 3/0, 14/3, 5/0 | population check before use; frame item keeps the purpose |
| `downstream/observations.py`, `sae.py`, `instrumentation.py` | 3/0, 2/0, 2/0 | the same at the dataset, SAE and counter boundary |
| `validation/lineage.py` | 17/0 | audit reports mixed purposes, foreign namespaces, wrong kinds |

New: `contracts/purpose.py`, `authorization/eligibility.py`, `validation/technical/execution.py`, `budget.py`,
`records.py`, `testing/tv_isolation_fixtures.py`, `tests/unit/test_tv_i2_corrections.py`, `test_tv_i2_isolation.py`,
`test_tv_i2_contracts.py`, `test_tv_i2_integration.py`, `docs/TV_TRACEABILITY.md`, this report.
Changed TV-I1 files: `validation/technical/supplement.py` (F1, F2), `accounting.py` and `plan.py` (notes of open items;
every item stays open), `testing/tv_reference_fixtures.py`, `tests/unit/test_tv_admission.py`. Documentation:
`docs/ARCHITECTURE.md`, `docs/TESTING_STRATEGY.md`, `docs/REPOSITORY_INVENTORY.md`.

Generation, sampling, numerics, capture, storage format, gates and signatures behave as before. No line endings changed.
Earlier TV reports are unchanged; where they call purpose identity missing, they describe the state of their date.

## L. Traceability and next increments

`docs/TV_TRACEABILITY.md` lists the 148 original conditions, the refinements, P1-P14 and RT1-RT10. The wording of
E1-E20, RE1-RE22, RCX1-RCX24, Q1-Q24, IR1-IR22 and IV1-IV20 is not available locally; these 132 conditions are marked
"Source text unavailable" and none is claimed.

**TV-I2.2 needs:** builder for technical assignments from the frozen fixture; runner and technical authorization path
separate from both trust purposes; observed file inventories and special tokens; environment observation; ledger with
reserve, units, reservation and metering; reuse enforcement; layer-wise references; metadata bound.
**TV-I2.3 needs:** G1 multi-metric gate; investigation decisions; real incidents and reconciliations; receivers that call
`receive`; independent configuration coverage; then RP11 under its own authorization.
**Blocks real execution:** all of these, owner enrolment and signature, GPU time, price, peak memory.

Decisions for the owner:

1. Limits for questions and generation attempts. No figure is approved, and a signed plan needs all seven dimensions.
2. External calls: `CAMPAIGN` sets zero because no technical case makes any. No approved figure says so.
3. Confirm the three transient failure classes, and that memory exhaustion is not retried automatically.
4. Provide the wording of the 132 conditions so that each can be traced.
