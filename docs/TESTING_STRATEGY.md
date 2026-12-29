# Testing Strategy

## Tiers

| Tier | Location | Runs | Network | Models | Purpose |
|---|---|---|---|---|---|
| Unit | `tests/unit/` | every commit (CI), locally | blocked | none in Stage 1 | configuration, registries, contracts, ids, paths, gates, CLI, hygiene |
| Integration | `tests/integration/` | every commit | blocked | none in Stage 1 | every dataset x every mode through planner -> manifest -> disk |
| End to end | `tests/end_to_end/` | from roadmap stage 10 | blocked | tiny random Llama | full pipeline on small real samples + controlled fixtures |
| Network | marked `@pytest.mark.network` | on demand (`-m network`) | allowed | none | bounded real-sample checks of every registered source (stage 1) |
| GPU smoke | `experiments`/scripts on RunPod | manually, stage 11 | allowed | real research models | tokenizer conventions, determinism, alpha=0 identity, throughput |

The default suite (`python -m pytest`) deselects `network` tests (`pyproject.toml`), sets the Hugging Face offline
variables and patches socket connections so any attempted connection raises `NetworkBlockedError`
(`tests/conftest.py`, `selfcorr.testing.guards`).

## Two kinds of tests, kept apart

* **Transformer-operation tests** (roadmap stage 3 onward) use real `transformers` Llama implementations with random
  weights (`tiny_llama_4l`: 4 layers, hidden 64; `tiny_llama_32l`: 32 layers for all-layer traversal). They check
  mechanics: hook placement, layer indexing, exact-token replay, steering arithmetic, storage round trips.
* **Synthetic scientific-outcome tests** use controlled fixtures, never tiny-model generations, because a random
  model cannot solve or self-correct. Planned fixtures: correct reasoning, incorrect reasoning, successful
  self-correction, unsuccessful correction, correct-to-incorrect revision, multiple correction events, truncated
  responses, malformed annotation responses, and activations with a planted predictive direction.

Every synthetic record is marked `synthetic` and confined to the `test` namespace by the contracts themselves.

## Stage 1 coverage

| Requirement | Tests |
|---|---|
| Valid/invalid configuration loading, missing fields, typos, wrong types | `test_config_loading.py` |
| Registry completeness, unique ids/aliases, roles, active vs backup, protected evaluation, pinning, adding a dataset | `test_dataset_registry.py` |
| Seven experiment slots (historical since M2), owners, OPEN ownership, assignment rules | `test_experiments.py` |
| Quota arithmetic, split ratios, 224 classifiers, table/aggregate consistency | `test_quotas.py` |
| Profile validation, incompatible settings | `test_profiles.py` |
| No research weights in test mode, no accidental pilot/full, storage/budget/authorization gates | `test_safety_gates.py` |
| Stable ids (golden values computed independently with `sha256sum`) | `test_ids.py` |
| Schema serialization, versions, migrations, malformed records, research invariants | `test_contracts.py`, `test_jsonl_io.py` |
| Cross-platform paths | `test_paths.py` |
| Run manifests | `test_manifest.py`, `tests/integration/test_plan_every_dataset.py` |
| CLI help, listing, show, validate, dry-run, explicit failure for unimplemented stages, exit codes, `python -m selfcorr.run` | `test_cli.py` |
| Structured logging, network guard | `test_logging_and_guards.py` |
| Credential and large-artifact exclusion | `test_repo_hygiene.py` |
| Stage registry, adapters not implemented, provenance (git, environment without identity) | `test_stages_and_provenance.py` |

Tests mutate copies of the real configuration (`config_copy` fixture) rather than hand-written fake configs, so a
test failure means the real configuration's rules changed.

## Commands

```bash
python -m pip install -e ".[test]" -c constraints/cpu-test.txt
python -m pytest -q            # run twice to check repeatability
python -m pytest -q -m network # bounded network checks (none in Stage 1)
```

CI (`.github/workflows/cpu-tests.yml`): Ubuntu and Windows, Python 3.11 and 3.12; asserts torch/transformers/vLLM/
datasets are not installed in the CPU environment; runs `selfcorr validate`, a dry run, and the suite twice.

## Dataset tests (Stage 2)

| Suite | How to run | Network | Data |
|---|---|---|---|
| Offline dataset tests (`tests/unit/test_data_*.py`, `test_reasoning_gym_library.py`) | default `python -m pytest` | blocked | synthetic fixtures written at test time in each dataset's real schema |
| Real-data integration (`tests/realdata/`) | `python -m pytest -m network tests/realdata -rs` (HF offline vars unset) | allowed, bounded (200 MB budget per dataset) | actual upstream rows at the pinned revisions, into a temp dir outside the repo |

Optional dependencies skip with an explicit reason: core-only environments skip Parquet, Math-Verify and
huggingface_hub tests (CI `test` job); the CI `data-extras` job installs `.[test,data,verify]` (+ `procedural` on
Linux, where Reasoning Gym's `pycosat` builds). Inaccessible resources are reported as `BLOCKED` skips, never as
passes. Routine CI never needs Hugging Face availability or credentials.

### Tests and optional packages (TV-1-P1.1)

The CI jobs `test` and `data-extras` run the whole suite without PyTorch and Transformers, `test` also without numpy.

* A module that needs a package throughout skips itself with `pytest.importorskip` above its project imports.
* A module that also holds lighter tests imports the package under `if find_spec("...")`, and each test or fixture that
  uses it asks for `needs_numpy`, `needs_torch` or `needs_models` (`tests/conftest.py`). The other tests keep running.
* Only an absent package is a reason to skip. `test_an_installed_optional_package_is_importable` fails for a broken one.

## Execution status

Stage 1 wrote the suite without executing it. Stage 1B executed it on Python 3.12.10 (Windows 11): initially 305
collected cases (303 passed; 2 failures caused by a test-construction defect), then 321 cases after corrections and
new regression tests, passing in two consecutive runs. Details: `docs/STAGE_01_VERIFICATION_REPORT.md`.

## M1 contract tests (2026-12-05)

| Suite | Covers |
|---|---|
| `tests/unit/test_m1_pool_roles.py` | canonical questions and memberships, equivalence vs leakage relevance (Q4), candidate vs verified evidence, reference disagreement and quarantine, protected precedence, dedup release consistency, research-role compatibility, group isolation, frozen evaluation, release references |
| `tests/unit/test_m1_collection_trace.py` | collection assignments, adaptive rounds, technical retries, accepted-attempt uniqueness, `ReasoningTrace` identities/views/token accounting, historical v1/v2 readability, provenance-preserving migration, the legacy-writer scientific refusal |
| `tests/unit/test_m1_capture.py` | the 20 activation completeness cases (policy-relative completeness, terminal token, post-termination and padding exclusion, plan fixed before execution, independent integrity/publication/eligibility, origin, native dtype, empty expected set) plus position sets and intervention contexts |
| `tests/unit/test_m1_retention_readiness.py` | multi-role retention, review vs authorization vs deletion, backup evidence, append-only history, compute measurements, operation-specific readiness |
| `tests/unit/test_m1_register_and_configs.py` | decision-register integrity (unique ids, superseded references, traceability, Q4 verbatim) and the inactive target configuration schemas |
| `tests/unit/test_m1_1_corrections.py` | M1.1: group-level lifecycle compatibility from bound evidence, derived balanced evaluation, manifest identity binding, release-level integrity (cross-group leakage edges, extraneous members, conflicting sources, protection, content digests), historical claims, capture cross-record provenance and layer scope, retention temporal semantics, readiness threshold/binding/prerequisite/authorization checks and operation families |

These are contract-level tests on synthetic records. They do not establish runtime enforcement or any
scientific readiness.

## M2 shared-pool tests (2026-12-05)

| Suite | Covers |
|---|---|
| `tests/unit/test_dedup.py` (migrated) | engine stages on planted fixtures: byte-identity vs normalized candidates, multi-source membership (no ownership), protected precedence, fail-closed unverified pairs, two-dimensional and single-dimension verifiers over a loopback stub, resume, verifier invalidation and cache reuse, completeness from inventory admission, scientific-operation gate, historical cleaned-export publish/fetch, model-file integrity |
| `tests/unit/test_m2_master_pool.py` | equivalence vs leakage relevance on scripted evidence, transitive groups vs pairwise verification, uncertain/incomplete/malformed verdicts, inconsistent equivalence, references (agreement, conflict, unsupported, resolution), protected screening, release publication/tamper/partial/validator strengthenings, normalization collisions, verification-cache binding, blocked kNN vs full search |
| `tests/unit/test_m2_roles_readiness.py` | outcome-blind group-level allocation, infeasible sizes, reservoir overlap, pending/protected groups, frozen evaluation across versions, lifecycle restrictions per leakage group, omitted/missing lifecycle evidence, undecided pairs, independent and nested evaluation contracts, runtime boundary and CLI, dedup readiness operations and bindings, inventory/admission, legacy outputs |
| `tests/end_to_end/test_m2_integrated_pool.py` | integrated pipeline through the real adapters and Math-Verify on planted scenarios, role assignment with lifecycle evidence, contaminated/incomplete variants rejected at the boundary, interrupted verification, cache reuse, corrupted intermediates, changed configuration and inputs |
| `tests/unit/test_experiments.py`, `test_quotas.py` (migrated) | the retired slot architecture is absent from the active registry and readable, unchanged and internally validated, as history; pooled planning (160 = 32 x 5) |

All verdicts, admissions and allocation sizes are synthetic: these tests establish runtime behaviour, not judge
accuracy, retrieval recall or real-data scale.

M2.1 (2026-12-05): `tests/unit/test_m2_1_corrections.py` (task-context identity, derived leakage relevance,
historical-verdict acceptance, deferred protected-internal pairs, whole-group pool eligibility, forged manifests at
validation/publication, predecessor and frozen checks, release continuity, staged vs committed releases, index
inventory/paths/counts/conflicts, bounded exact-candidate insertion, the validated master-pool access boundary);
engine-level execution-boundary and prepared-input tests in `tests/unit/test_dedup.py`; the corrected integrated
pipeline in `tests/end_to_end/test_m2_integrated_pool.py`.

## GD-I1 profiling and evaluation tests

| Suite | Covers |
|---|---|
| `tests/unit/test_gd_i1_core.py` | exact bounds, weighted estimates, sampling and nesting, eligibility reasons, challenge partitions and metrics, projections, the draft design. Needs no numpy |
| `tests/unit/test_gd_i1_retrieval.py` | ranking, ties, threshold boundaries, self-matches, the grid against a direct calculation, reported MinHash caps |
| `tests/end_to_end/test_gd_i1_profile.py` | the acceptance scenarios A to W on files: a killed process, damaged and stale artifacts, reordered inputs, changed identities, relabelled inputs, agreement with the engine |
| `tests/end_to_end/test_gd_i11_corrections.py` | GD-I1.1: capped searches of both MinHash channels against a separate grouping, closed questions and leakage groups, changed comparators through a real resume against a clean computation, the approved decisions in the report |

| `tests/unit/test_gd_p1_acquisition.py` | GD-P1: the 23 files and their totals in a process without network or optional libraries; refusals before anybody is asked; one byte too little; wrong files of a simulated publisher; interruptions; markers beside changed files; the command and its exit codes |
| `tests/unit/test_gd_p1_characterization.py` | counts, exact matches, lengths, quantiles and worksheets against plain calculations over the raw rows; 4,095, 4,096 and 4,097 tokens; typed statements; resume against a run in one piece; every cause of staleness; missing protected data; synthetic against genuine |
| `tests/unit/test_gd_p21_multipart.py` | GD-P2.1: labelled parts in every notation against arguments, conditions and equation numbers; the forms missed without the correction; precedence; long questions; marks for right or wrong; stale blocks after a changed rule; the draw of candidates |
| `tests/unit/test_gd_i2_scope.py` | GD-I2: the active inventory against a plain calculation; missing, edited and foreign evidence; overlapping reasons; the unchanged identity of the characterization |
| `tests/unit/test_gd_i2_retrieval.py` | complete inputs, vector files, the blockwise search against the independent ranking for many block sizes, near-threshold scores, recovery, lexical channels against the accepted ones, damaged and invented rows |
| `tests/unit/test_gd_i2_verification.py` | permissions, request files, lost acknowledgements, results in any order, unusable answers, attempts, escalation, contradictions, reuse only under an identical key |
| `tests/unit/test_gd_i2_release.py` | grouping against `build_master_pool`, closure, global refusals, forged releases with repaired digests, publication, continuity between versions, designs and the frozen acceptance rule |
| `tests/unit/test_gd_i2_cli.py` | the public command, its exit codes and refusals; no input is cut |
| `tests/unit/test_gd_i21_corrections.py` | GD-I2.1: later and damaged evidence in one and in several processes, changes during resolution and publication, manifests against their entries and bytes, repeated fields and other envelopes, releases whose labels contradict their content |
| `tests/unit/test_gd_i22_memberships.py` | GD-I2.2: deleted, exchanged and contradicting memberships, records, nodes, texts and pairs after an earlier successful check; changes through another connection before, during and after the check; wordings shared by several sources; one reading per operation |
| `tests/unit/test_gd_i22_claim.py` | GD-I2.2 (R6): writes of another connection placed exactly before the reservation, the claim and its COMMIT; a busy run; failed claims and a failed COMMIT; nothing held during the transport |
| `tests/unit/test_gd_i22_scope_paths.py` | GD-I2.2: characterization evidence in directories with `#` and `%` in their name |
| `tests/end_to_end/test_gd_i2_demonstration.py` | the workflow in separate processes (several minutes) and a run with some thousand questions |

The population, vectors and verdicts are planted (`testing/profile_world.py`, `testing/acquisition_world.py`). `python -m selfcorr dedup demonstrate-acquisition --out NEW_DIR` runs the GD-P1 workflow in processes of its own. Passing tests say nothing about real datasets, BGE-M3 or a real verifier.

## M3 generation tests (2026-12-05)

`tests/unit/test_m3_generation.py` (offline; synthetic infrastructure-test pool, scripted fixtures and the 4-layer
random-weight tiny Llama on CPU):

| Area | Covers |
|---|---|
| Assignments | one per canonical question from `ValidatedMasterPool`; training+reservoir served by one assignment; protected/excluded never assigned; deterministic seeded order; cross-release refusal (D-183); unchanged M1/M2 identities |
| RNG | versioned SHA-256 seeds stable across processes (`PYTHONHASHSEED` changed); retry modes; warper order |
| Engine | token-for-token parity with `generate()` at batch size 1 (sampled, greedy); batch-composition and order independence; emitted vs processed; immediate EOS; padding columns; forward contexts (logical positions processed exactly once, no inactive rows); extension continuity and views; natural EOS never extended; live continuation; objective failures |
| Store | end-to-end scripted collection; compute accounting; idempotent resume; technical retries with reasons; recovery at every interruption point; quarantine; accepted traces never regenerated; single acceptance; identity mismatch refusal; batch-size invariance through the pipeline |
| Readiness / CLI | noncircular bounded validation; every scientific generation operation refused; `generate collect`/`readiness`; vLLM retired |

Migrated tests (documented in place): `test_generation.py::test_cli_safety_gates` (pilot through the legacy writer is
refused as retired), `test_m1_1_corrections.py` and `test_m1_retention_readiness.py` readiness tests (the bounded
pinned-model run requires verified pinned files, not its own capture-parity result). Tiny-model results establish
engineering behaviour only, never pinned-model behaviour.

## M3.1 corrective tests (2026-12-05)

`tests/unit/test_m3_1_corrections.py` and `tests/end_to_end/test_m3_1_integrated_generation.py` (offline; synthetic
pool, scripted fixtures, random-weight tiny Llama on CPU; local fault injection with a `BaseException` standing in for
process death):

| Area | Covers |
|---|---|
| C1 protocol history | two invocations / store objects share one history; retry history persists across runs; later round and reservoir-role duplicates refused; compatible roles share one generation; storage-root redirection and unbound protocols refused; single writer; independent protocols distinct |
| C2 execution boundary | authorized fixture and scripted paths work; unregistered model with cleared metadata, pretrained-labelled fixture, changed weights, non-CPU device, oversized fixture, workload bounds and scientific relabelling refused with zero forwards (forward pre-hook spies); continuation re-authorized and refused after weight change or close |
| C3 lifecycle | only the dispatched batch is rendered/recorded; crash after planning reuses the unstarted attempt; crash before the first forward is `process_interrupted` with uncertain start; a failed later batch keeps earlier accepted work; candidate order kept |
| C4 unified validation | 16 digest-consistent tampers (release, manifest, question, assignment, attempt, model/tokenizer revision, prompt ids, template, sampling, seed, termination, standard cap, processed count, generated ids, trace id) rejected by the validator, by recovery (unresolved, nothing rerun) and by the audit; extension views; first-compliant order; plausible forged marker |
| C5 completion | recovery after completion before acceptance; no completion, altered tokens with a fresh local checksum, partial completion, completion of another attempt or trace -> unresolved, never accepted, never regenerated |
| C6 publication | idempotent/conflicting exclusive creation; no hard links -> fails closed before any authority record; interruption before commit leaves nothing; partial, malformed, conflicting and re-pointed markers rejected; abandoned temporaries never count and are swept to quarantine |
| C7 observer | success sequence and unique forward ids; model / before / after failures aborted with origin and `model_completed`; failed observations never in completed contexts; secondary abort and cleanup errors keep the original; cleanup failure after success fails the observation only; collection keeps the generation as `completed`/`not_decided` and never retries `capture_failure` |
| C8 phase | the standard-boundary token is logically `standard` and processed in `continuation` (with and without an explicit boundary stop); per-row phases with different boundaries, natural termination and compaction |
| Timing | one measured prefill/decode per physical batch; per-attempt timings unknown; shared session ids; scripted unknown never zero |

Migrated M3 tests (each documented in place): `test_engine_failure_becomes_objective_error_outcomes` (failure
injected into an authorized fixture), `test_resume_recovers_every_interruption_point` (only the dispatched batch is
interrupted; crash simulated by a `BaseException`), `test_corruption_is_quarantined_and_accepted_traces_never_regenerated`
and the e2e partial-write variant (uncommitted digest mismatch is unresolved, not retried; accepted traces preserved
in place), `test_resume_refuses_a_different_identity` (store bound to one protocol; redirection refused),
`test_lower_level_paths_cannot_bypass_the_m3_refusal` (authority exists, no protocol history written), and every
store construction (`gf.store_for`, protocol bound to an authority).

## M3.1 closure tests (2026-12-05)

`tests/unit/test_m3_1_closure.py` (spies only; `AutoModelForCausalLM.from_pretrained` replaced by a spy, forward
pre-hooks count model calls): authorized tiny-model `generate smoke` and `HFTransformersBackend` still run; research-model
loading under the pilot/full profiles is refused for every pinned-model operation, without or with a wrong operation,
and with a locally constructed authorization record, before `from_pretrained`; the loader has no override argument;
the historical CLI `_backend` research branch and the `generate run/plan` commands refuse; the historical backend
refuses unregistered, relabelled and weight-changed models with zero forwards; the real vLLM engine is refused; the
revised `DecodingSession`/`TransformersExecutor` stay fixture-only even for a model in the (M3-empty) research registry.

## M4 original activation capture tests (2026-12-05)

All on random-weight tiny CPU fixtures (`selfcorr.testing.capture_fixtures`); injected faults are marked INJECTED.

* `tests/unit/test_m4_capture_runtime.py`: captured vectors equal an independent recorder's decoder-block outputs
  bitwise and a cache-free `output_hidden_states` recompute numerically (last layer is pre-norm); position convention
  and terminal exclusion; variable prompts, early termination and row compaction; 32-layer fixture; prompt capture and
  padding exclusion; no-op parity (identical tokens/RNG with and without capture); immediate EOS (`not_applicable`, no
  dtype); standard boundary; fixed interval (unselected vs missing); specialized layers; unexecutable policies; hook
  removal.
* `tests/unit/test_m4_capture_failures.py`: isolated failures (capacity, layer rejection, staged-data modification,
  missing/duplicate hook firing) continue with identical generation; unclassified failures (attach, hook exception,
  model forward, after-forward, cleanup, secondary abort errors) fail closed with origin and quarantine; tensor
  ownership; integrity fault injection against `validate_capture` (layer, position, row, stale/foreign forward,
  cross-attempt, dtype, shape, duplicate, missing, cross-trace, plan, padding, false completeness); post-norm
  substitution detected only by the independent reference; unauthorized models refused at attach.
* `tests/unit/test_m4_capture_contracts.py`: manifest/trace v1->v2 upgrades, dtype rules, failure records, trace
  states, completion record v1/v2 shapes.
* `tests/end_to_end/test_m4_capture_collection.py`: complete capture bound to trace/attempt/completion; isolated failure
  accepted and never regenerated; unclassified failure before completion (failed_technical, no trace, no retry,
  missingness evidence) and after completion (unresolved); recovery accepts with the same validator; evidence
  tampering; historical v1 unresolved records not reinterpreted; plan binding; capture-disabled M3 behaviour; safety.

No existing test was modified. Nothing here validates pretrained-model behaviour, GPU memory, throughput or storage.

## M4.1 review-correction tests (2026-12-05)

* `tests/unit/test_m4_1_corrections.py`: C1 duplicate and missing observer invocation, an actual decoder block skipped
  or executed twice while `model.forward` returns normally (all unclassified, generation interrupted, earlier
  captures preserved), the invocation check after capture was disabled, staged-copy mutation still isolated; C2
  mutation of the original layer list, of the policy after executor construction and of exposed objects, and a forced
  plan change refused before any forward; C3 corrupted generated index, assignment, cache column and phase, prompt
  length and processed accounting; C4 shared isolation rules, contradictory records, exact per-layer attribution (not a
  product of unions), dangling/duplicate/unreferenced attribution, disabled-component and earlier-forward checks,
  failures that affect no expected coordinate; C5 JSON-durable per-layer evidence; v2 completion binding.
* `tests/end_to_end/test_m4_1_collection_corrections.py`: C1 no accepted generation and no regeneration after a
  decoder-execution anomaly; C4.3 internally inconsistent but digest-valid evidence rejected at completion, recovery,
  resume and audit; C5 two interrupted attempts with equal counts but different per-layer coverage distinguishable from
  durable records; C6 sink limits in the identity and resume refused for either limit; capture-disabled identity
  unchanged; unbuildable manifest defers instead of crashing.

Existing M4 tests changed in M4.1 (each documented in place): the two tests asserting isolation of missing/duplicate
hook invocation were replaced (C1); `test_observation_failure_records_are_structured_and_scoped` uses the per-layer
scope and the shared rules (C4); `test_capture_plan_is_fixed_before_execution` now expects a changed `max_vectors` to
change the identity (C6); `test_m31_unresolved_records_are_never_reinterpreted` accepts the earlier malformed-record
refusal. No M1-M3 test was changed.

## M5 transactional activation storage tests (2026-12-05)

Synthetic bounded tensors (`selfcorr.testing.storage_fixtures.synthetic_rows`) and the random-weight tiny CPU model;
injected faults are explicit `FaultPoints` (production code constructs none). Two kinds of failure test are kept
apart: **exception simulation** (an exception raised at a named boundary inside the process) and **real process
termination** (`os._exit` in a child process at the boundary: no cleanup, no `finally`, no flush).

* `tests/unit/test_m5_storage_format.py` (A-B): bitwise round trips for BF16/FP16/FP32 x 5 codecs x 2 containers x
  5 distributions (random bits incl. NaN payloads, specials incl. -0.0, infinities and subnormals); BF16 never widened;
  lossy/converting/unavailable encodings refused; corrupted codec bytes; logical block identity independent of location;
  shard-manifest overlap/duplicate/bounds checks; sparse blocks, shard rotation, multi-trace shards; storage-failure
  provenance; record false-completeness and unattributed-loss refusal.
* `tests/unit/test_m5_transfer_writer.py` (C-D): buffer lifecycle (no read before verified transfer, no release while
  a write is pending, never reused); simulated async handle is not completion; a source modified during transfer is
  quarantined; failed transfer; no GPU engine; pool backpressure waits, times out and aborts on consumer failure;
  temporary-failure retry from the verified buffer; torn-write retry truncates only uncommitted bytes; permanent
  failure disables the writer and unblocks producers; unexpected exception unclassified (fail closed); bounded async
  queue and cancellation.
* `tests/unit/test_m5_capture_storage.py` (E-F): storage-backed capture bitwise equal to the in-memory reference for
  sync/async writers, simulated async transfer, bit containers and codecs; M4 manifests unchanged; bounded resident
  memory where the in-memory sink overflows; permanent storage failure leaves generation and capture unchanged and
  every unstored coordinate attributed; an asynchronous failure detected at a later forward names its earlier source
  forwards; unclassified storage failure interrupts generation without claiming finalized coordinates; a modified
  source is never stored; **M4.1 deferred case A** (batch failure without effect on a sequence, with and without
  storage) and **case B** (forward bounds, phase, later and earlier claims).
* `tests/unit/test_m5_publication_recovery.py` (G): exception simulation at index/record publication then idempotent
  re-publication; conflicting committed originals never overwritten; readers never see staged/unrecorded data; **real
  process termination** at nine boundaries (`mid_block_write`, `after_block_fsync`, `after_commit_record` with sync and
  async writers, `after_shard_link`, `after_shard_manifest`, `after_index_publish`, `after_record_publish`): recovery
  restores only verified committed blocks (compared bit for bit with the reference), quarantines torn files, is
  idempotent, and re-publication attributes lost memory-only vectors.
* `tests/unit/test_m5_integrity_readers.py` (H): corrupted, truncated, missing, misplaced, duplicate and overlapping
  data; tampered index; expected checksums never recomputed; partial reads touch one block; reader statuses, windows,
  multi-layer reads, metadata, views and cross-trace refusal.
* `tests/unit/test_m5_copy_backup.py` and `tests/unit/test_m5_benchmark.py` (I): verified copy and lossless repack keep
  the logical identity and never modify the source; backup evidence refused for the same store, a non-backup role or
  shared physical files; release refused without authorization or for the last copy; micro benchmark through the real
  storage path; derived projections labelled, unknown never zero.
* `tests/end_to_end/test_m5_storage_collection.py`: storage records bound to the published manifest digest with
  generation identical to the in-memory run; storage failure never blocks acceptance or rewrites records and triggers
  no regeneration; unclassified storage failure fails the attempt closed with interrupted-attempt storage evidence;
  changed storage configuration refuses silent resume.
* `tests/unit/test_m5_storage_edges.py`: unsafe references; wrong hidden size, dtype and shape; internally
  checksummed but inconsistent metadata (cross-trace substitution with re-derived digests); corrupted backup yields no
  evidence; availability assessment goes stale; released-vector evidence still validated; **real process
  termination during a verified copy** (source unchanged, destination recovers); conflicting copy destination;
  dynamic compaction, variable prompts, standard/extended views and a trace over several shards; immediate EOS; a
  partial capture stored completely relative to its captured coordinates.

(The lettered groups above are file-level labels; the mapping to the specification's groups A-I is given in the M5
report, section 22.)

Existing tests changed in M5: none. Nothing here validates GPU transfer, pretrained-model activations, production
storage throughput, OS/power-failure durability or network/object storage.

### M5-P1 (experimental synchronization; diagnosis only, no approved policy)

* `tests/unit/test_m5p1_sync_experiments.py`: the EXPERIMENTAL grouped modes B (grouped payload sync, per-block
  records) and C (grouped payload sync, one validated group-commit record) against the unchanged per-block reference A:
  identical logical corpus, coverage and exact BF16/FP16/FP32 bits (sync and async writers); the reference
  configuration digest is unchanged and grouped settings are bound to it; buffers stay owned until commitment; small
  pools close groups instead of deadlocking; sink backpressure never waits on a pending group (`pending()` contract and
  a tight-budget capture guard); bounded elapsed-time flushing; a group failure fails every pending block
  and keeps the committed ones; wrong digests, truncated or corrupted constituents, malformed inventories, sequence gaps,
  inconsistent byte ranges, name/range mismatches and duplicate sequences are refused or quarantined; the reference
  backend fails closed on group journals; storage-backed tiny-model capture is bitwise the reference; and **real process
  termination** at ten commitment boundaries for both modes (20 cases): exactly the committed prefix is recovered bit for
  bit, nothing else, idempotently, with uncommitted bytes quarantined and no record visible before recovery.

Existing tests changed in M5-P1: none. These tests establish process-crash behaviour only; they do not establish
OS-crash or power-loss durability for any mode.

M5-P2 note: `test_m5p1_sync_experiments.py` was ported to the supported writer (see below); its assertion that the
reference backend fails closed on group journals was replaced, because group records are now a supported format.

### M5-P2 (storage optimization and commitment integrity; D-234..D-241)

* `tests/unit/test_m5p2_commitment_integrity.py` (C1, group A): exceptions after individual and grouped commitment,
  during partial group accounting and in completion callbacks; cleanup, retry and recovery after them; ambiguous and
  uncertain publication outcomes (sealed shard, deferred record, recovery); exact preservation of committed bytes,
  valid later group members, no duplicate coordinates, no false completeness; process kills at group commitment.
* `tests/unit/test_m5p2_bounds_and_ownership.py` (C2, groups B and C): non-uniform blocks, logical vs physical bounds
  with lossless codecs, oversized blocks rejected, shard boundary, buffer-pressure and age flushes (sync and async),
  shutdown and cancellation with an open group, permanent failure, identity binding, configuration validation,
  rows-per-block derivation, exposure accounting.
* `tests/unit/test_m5p2_integrity_and_optimizations.py` (group D): O1 digests equal the reference for BF16/FP16/FP32,
  signed zeros, subnormals, infinities, distinct NaN payloads, non-contiguous, sliced, offset, expanded and 3-D tensors,
  varied row lengths; destination corruption, source mutation and premature reads detected; group-record inventory
  validation (12 malformations); O2 duplicate and mismatch refusal; O3 cursor never skips an unfinished job; O4 digest
  equals the published bytes, idempotent, conflict refused, one serialization.
* `tests/end_to_end/test_m5p2_grouped_collection.py` (groups E and F): tiny-model collection with the provisional mode C
  equals mode A and storage-free capture (tokens, acceptance, bits, logical content digests); isolated group failure
  keeps acceptance with no regeneration; unclassified failure after a group commit fails closed and committed originals
  recover; per-block and group artifacts coexist and read identically; changed commitment configuration refuses resume.

Existing tests changed in M5-P2: only `tests/unit/test_m5p1_sync_experiments.py` (experimental module removed; names and
imports updated; the fail-closed-on-group-journal assertions replaced by supported-format and unknown-format tests).
The full list with reasons is in the M5-P2 report, section 17.

### M5-P3 (final storage correctness closure; D-242..D-245)

* `tests/unit/test_m5p3_storage_closure.py`: R1 identical bidirectional journal-manifest inventory reports from
  recovery and the clean check (omitted committed block, entry without commitment, foreign commit id, changed range,
  unreadable manifest; nothing rewritten; idempotent), grouped journals consistent, and metadata consistency
  distinguished from `verify_payload=True`; R2 recovery holds one block of payload at a time (real process
  termination, 16 vs 48 blocks of 64 KiB, traced memory), recovered blocks bitwise equal to the committed originals,
  original file quarantined intact, a block that changes between verification and copy is never copied; R3 shared
  shard admission for copies (uncompressed and codec-expanded oversized blocks refused, exact bound admitted, rotation,
  source preserved); R4 an existing copy is accepted only after verification (corrupted, missing, truncated,
  conflicting or unlisted destination refused and preserved; valid copy idempotent).

Existing tests changed in M5-P3: none.

## M6 annotation, collection and retention tests (2026-12-20; D-246..D-263; M6.1 D-264..D-271; M6.2 D-272..D-283; M6.3 D-284..D-286)

All M6 tests are offline and use only scripted generators, the approved random-weight tiny CPU model and
synthetic tensors. No existing M0-M5 test was modified or replaced.

| File | Work package | Covers |
|---|---|---|
| `tests/unit/test_m6a_indexed_store.py` | M6-A | duplicate canonical assignment refused by exclusive claims; a deleted or stale index row cannot admit a duplicate; rebuild from evidence; two-way verification detects missing, extra and tampered rows; real child-process kills at each publication seam (after intent, evidence, apply) reconcile to the same history; first-compliant acceptance and failure isolation unchanged through the indexed store; scoped recovery and batched audit |
| `tests/unit/test_m6b_annotation_integration.py` | M6-B | accepted-trace binding; annotation without activations; failure, abstention and pending never regenerate; idempotent resume; conflicting versions refused; explicit supersession; frozen selection prefers human adjudication and never picks among conflicts; sequential and threaded scheduling yield identical scientific order; independent human judgements, disagreement and adjudication enter history; development/acceptance group separation; no circular readiness prerequisites |
| `tests/unit/test_m6c_causal_eligibility.py` | M6-C | prefix invariance across appended suffixes, chunking, multibyte UTF-8, math, special tokens; no backdating; emitted-unprocessed exclusion; P1-P5 cells with incorrect links, early targets, uncertain onset, termination and truncation; full-horizon-only alternative; missing layers and positions become activation_unavailable; shifted coordinates refused; missing originals never replaced; populations with leakage and D-161 lifecycle refusal (fail closed); nested balanced evaluation reproducible and outcome-blind; reservoir training-only, outcome-blind, order-independent, missingness reported |
| `tests/unit/test_m6d_rounds_review.py` | M6-D | adequacy keeps events, traces and anchors distinct; thresholds unset give no adequacy claim; stop/pause priority (resource pause is not adequacy); adaptive rounds read training roles only; scheduler bounds, reservations, backpressure and in-order delivery; unresolved review binds evidence, policy, reviewer and disposition; generation unresolved completions never become annotation versions |
| `tests/unit/test_m6e_retention.py` | M6-E | independent simultaneous obligations (child-process crash safe); streaming verification detects damaged, missing and conflicting copies, with peak payload held below one layer; verified subsets bit-exact and never a backup; shared-shard coordinates protected; inventory never marks live data disposable; stale authorizations rejected (new obligation, unbound plan or scope); last-copy review distinct from redundant-copy release; `execute_release` always raises; capture completeness unchanged |
| `tests/end_to_end/test_m6_annotation_collection_retention.py` | M6-F | the section-20 sequence on a tiny-model capture plus scripted collection; activation-free accepted traces with human adjudication; interruption (resource pause, reopened session) reproduces the same selection, eligibility, population and reservoir |
| `tests/unit/test_m6_1_corrections.py` | M6.1 C1-C8 | regression tests for the independent-review findings (D-264..D-271): alias, phantom, stale and lost index rows; authoritative eligibility binding and capture completeness; undecided lifecycle pairs and frozen balanced definition; frame identity; meaningful adequacy, committed storage and the persistent round controller; retention from positive evidence; durable requests and attempts, validated adjudication, acceptance basis, D-161 purpose separation, pending and unresolved protection; distinct missingness outcomes and readiness through the entry points |
| `tests/end_to_end/test_m6_1_integrated_controller.py` | M6.1 | `RoundController` over the real collection path with a pending judge reply resolved in a new session; prefix-only causal anchors give P1-P5 positives and negatives; adequacy, missingness, review protection and refusal of a scientific-provenance round |
| `tests/unit/test_m6_2_corrections.py` | M6.2 R1-R10 | regression tests for the second review (D-272..D-283): historical-only evidence never primary or adequate; wrong trace, artifact, content or manifest; missing layer or coordinate; compatible and incompatible subsets; partial capture with complete storage and vice versa; populations and frames refuse unverified evidence; eligibility identity over request states, identical, altered, reversed and other-version records; controller owner pause before and after a round, backlog at and above capacity, repeated resume, pending adequacy resolved above and below threshold, integrity failure, storage exhaustion, final-evaluation roles, completion-order invariance (explicit executor call counts); identity binding, frame binding, durable admissions, eligibility validation, invalid bytes, estimate vs bound, chain tampering; fabricated, automated or foreign adjudication refused, genuine adjudication resolved durably then reconciled, obligation binding, conflicting terminal resolutions; request-specific protection, crash after selection publication, durable ledger after reopen; frozen acceptance refused (also hand-built and deserialized), fixture never scientific; bounded deterministic outcome-blind core (20 traces, core 3, token reservoir 17); admission-frame provenance; missingness identity and evidence status |
| `tests/end_to_end/test_m6_2_integrated.py` | M6.2 A-F | (A) verified eligibility and adequacy on real capture and storage, a verified copy then corrupted and missing payload, a real retained subset; (B) controller pause, resume and stop with executor counts, plus child-process termination after intent, after collection and after commit resuming without duplicates; (C) two requests, genuine adjudication, review and retention, plus termination between durable resolution and closure; (D) the genuine unresolved report from real recovery, idempotent ingestion, ambiguous mappings, a new session; (E) core and token reservoir with real storage and obligations, plus termination after protection before membership; (F) readiness and judge acceptance |

| `tests/unit/test_m6_3_corrections.py` | M6.3 C1-C3 | regressions for the M6.2 review (D-284..D-286): two reviews of one trace and origin over different annotation versions protected independently through reopen, idempotent re-publication and reconciliation; reopened lifecycle protection and refusal of closed protection; adjudicated publication refused without history, with nonexistent, automated or another trace's evidence, or with an altered identity (resolve, put and planted files); genuine adjudication resolving only its review; interrupted admission under owner pause, integrity failure, zero budget and insufficient storage (zero forwards, intent preserved, exactly-once resume with executor counts); interruption after collection reconciled under owner pause; denominators from collection history (missing eligibility, pending annotation, a technical retry, fresh sessions, repeated reconciliation, unrelated assignments excluded); unverified frame items refused or excluded under both reservoir variants with the verified denominator; publication refused for another trace's, another capture's or shifted evidence, a missing layer or coordinate, another logical content, or a closed obligation; correct coordinates; independent overlapping core and reservoir obligations |
| `tests/end_to_end/test_m6_3_integrated.py` | M6.3 A-C | (A) two reviews of one real capture with the retention planner, abrupt termination after resolution publication, invalid publication refused, idempotent recovery closing only the first protection; a genuine adjudication terminated before closure, re-validated on recovery; (B) abrupt termination after intent then resume under owner pause, integrity failure, zero budget and insufficient storage with zero forwards, exactly-once permitted resume and authoritative denominators; termination after collection resumed under owner pause; (C) real M5 storage and checkpoints: unverified positions never sampled, wrong genuine-artifact mapping refused with ledger and membership inspected, exact coordinates protected alongside an independent obligation, source-linked retained subset bound to the original artifact, termination after protection before membership then validated resume |

Crash and recovery language: `os._exit` children model abrupt process termination at a seam followed by reopen,
and in-process exceptions model ordinary failures. No OS-crash or power-loss guarantee is claimed.

Benchmarks: `scripts/m6_scalability_benchmark.py` (bounded synthetic sizes; metadata and payload memory reported
separately; projections labelled `derived`).

## M7 downstream compatibility and instrumentation tests (2026-12-21; D-287..D-298; engineering D-299..D-303)

All M7 tests are offline. They use the approved random-weight tiny CPU model (real M4 capture, M5 storage and
streaming verification, M6 annotation with a scripted judge, selection, anchors, eligibility and populations), real
retained subsets and copies in temporary stores, hand-built synthetic observation sets and computed-on-demand
synthetic vectors. No existing test was modified or replaced.

| File | Decisions | Covers |
|---|---|---|
| `tests/unit/test_m7_alignment_retrieval.py` | D-287, D-288, D-290 | layer-independent observation identity; explicit `P`, `p`, `P + p`; values equal the test's own decoder-block hooks on a separately built model (cache-free forward) at exact offsets, differ at `±1` and at the adjacent layer, across both prompt lengths of a left-padded batch; logits of the stored state predict token `p + 1` and the last layer is pre-final-norm; off-by-one, shifted prompt, terminal emitted-unprocessed and prompt positions refused; wrong trace, artifact, checkpoint, manifest, capture point and synthetic checkpoint refused; a real retained subset reads bit-identically inside its scope and reports outside coordinates; an unlinked subset is refused; corruption and a missing shard in a copied store refuse strict results (diagnostic partial status), original untouched; another checkpoint refused in matched coverage |
| `tests/unit/test_m7_statistics.py` | D-289, D-291..D-294 | trace-balanced weights and global objective independent of batch partition; duplicate and incomplete passes; unapproved weightings and double weighting refused; evaluation aggregations, undefined traces listed, freezing before results, final-evaluation refusal; deterministic permutation, interruption and exact resume, checkpoint refused for a changed stream; failed streams and payload bounds; trace-balanced standardization (mean of trace means), constant and near-constant dimensions floored; large-offset float64 merge stability; normalization refused outside training (development, calibration, final, non-training roles); the sigma (2, 10) example: `w_z = (1, 1) -> w_x = (0.5, 0.1)`, `delta_z = (1, 1) -> delta_x = (2, 10)`; affine score conversion; random, opposite, ablation and SAE-object controls; combined-layer order; within-class trace-balanced contrastive means, diagnostics, retrospective matching refused, tampered direction refused |
| `tests/unit/test_m7_consumers.py` | D-295..D-298, readiness | prospective token and boundary windows equal single fetches, prompt crossing, cross-trace and event-relative refusal; union coverage accounting with scope, overlap and additional bytes, ledger unchanged; reservoir consumption in recorded order with raw values and no labels; core consumption (complete trajectories) and wrong records refused; mixtures refused; activation states, prior-operation lineage, execution order; causal-feasibility classes and oracle triggers; matched-prefix, free-running and replay comparisons; measured/estimated/unknown/not-applicable rules, aggregation refusals, overlapping timers, research vs deployment, overhead, cost per additional correct answer, compute matching, Pareto; counters from real traces, D-157 measurements and retrieval; every scientific operation refused, non-synthetic, pretrained, GPU and paid inputs refused at entry points |
| `tests/unit/test_m7_bounded.py` | D-289 | live payload of real retrieval bounded by batch + declared cache + one block for several cache and batch settings; a 20 000-observation virtual stream with constant batch payload and exact streaming statistics |
| `tests/unit/test_m7_cost_import.py` | D-298 | every import order of `annotation.costs`, `contracts.compute` and `contracts.cost_entry` (and the packages) in a fresh interpreter; the same class is re-exported; the leaf imports only the contract base |
| `tests/end_to_end/test_m7_integrated.py` | §17 A-F | (A) supervised consumption from real generation to frozen normalization and measurement accounting, values against an independent forward; (B) controlled per-layer availability through real retained subsets, matched coverage, deterministic concatenation, strict refusal, isolated corruption in a copied store; (C) different eligible counts, batch partitions, interleaving, resume, trace-balanced influence, independent two-pass reference, evaluation metadata, constant and near-constant dimensions; (D) contrastive weighted means and sign, `D d_z = d_x`, score conversion and intercept, score direction vs displacement, incorrect provenance; (E) windows, real core and reservoir published with their own protections, overlap, read-only coverage against the ledger, unavailable future coordinates; (F) intervention lineage and feasibility, prefix divergence, research vs deployment cost, fixed-workload vs free-running overhead, cost effectiveness, production refusal |

Reference independence: alignment references come from the tests' own forward hooks on a separately built model
and plain index arithmetic, never from a production coordinate helper. The fp32 tolerance `1e-5` is a tiny-CPU
fixture tolerance (cached batched decode vs cache-free recompute), not a production tolerance. Statistics are
checked against direct two-pass computations; coordinate conversions against hand-computed values.

## M7.1 review-correction tests (2026-12-21; D-304..D-314; refined D-302)

Offline as in M7. Every refusal is paired with the legitimate path it must not break. Defect reproductions were run
on the preserved M7 candidate (every C1-C10 defect present) and on the corrected tree (every one refused or
correct); the reproduction script is review evidence, not a repository test.

| File | Decisions | Covers |
|---|---|---|
| `tests/unit/test_m71_corrections.py` | D-304..D-308, D-312..D-314 | exact evaluation membership (foreign, subset, duplicate, substituted, non-finite, extra keys); purpose, kind and role tamper; weight-table policy, weight, count and denominator validation; fresh single-pass fits for identity, mean centring and standardization; contrastive stream binding (raw versus normalized, artifact substitution, loss weights, unrelated views); task, horizon and representation compatibility with held-out application; delivered-payload exact limit and one byte below, measured independently; readable multi-valued weighted diagnostics and forged diagnostics; displacement dimensions and control identity; interleaved execution orders; fixed-workload identity, categories, currency, additivity, outcome bounds and pairing |
| `tests/end_to_end/test_m71_integrated.py` | groups A-F | (A) real population identity and exact evaluation membership; (B) exact physical delivery with in-memory fault injection into the reader's cached index (missing and duplicate blocks; strict and diagnostic modes; counters) and the immutable index accessor; (C) fresh passes, weight validation and float64 payload limits on real storage, held-out application; (D) P1-P5 observation sets, readable diagnostics and contrastive construction on the M6 scripted chain; (E) SAE core and reservoir membership refusals, legitimate retained-subset consumption equal to direct fetches, coverage evidence compatibility; (F) controls, interleaved order, real D-157 records refused as deployment overhead and non-additive sums |

Modified M7 tests (corrected behaviour only, each marked `M7.1` in place): `test_m7_statistics.py` (the calibration
role is `natural_calibration`; a training-kind set with a non-training role is refused when built; `check_reviewable`
takes the observation set); `test_m7_consumers.py` (`sae_stream` takes its M6 source; fixed-workload conditions
declare a workload identity, zero denominators are shown on free-running data, paired outcomes carry pairing
evidence); `tests/end_to_end/test_m7_integrated.py` (the same signature, workload-identity and pairing changes). The
virtual retriever fixture now applies the declared computation dtype like the real retriever. No M0-M6.3 test was
modified.

## M7.2 review-correction tests (2026-12-21; D-315..D-319)

Offline as in M7. Defect reproductions were run on the preserved M7.1 candidate (every R1-R4 defect present) and on
the corrected tree (every one refused or correct); the new tests fail on the M7.1 source except the two preservation
tests (early termination and failure release, exact delivered-payload limit). Lifetime checks use real CPU PyTorch
tensors, weak references read at the start of the next fetch and no forced garbage collection.

| File | Decisions | Covers |
|---|---|---|
| `tests/unit/test_m72_corrections.py` | D-318, D-319 | permitted condition pairs; contradictory measurement-level hardware, configuration, device, synchronization and timing evidence; one-sided evidence reported as gaps; latency, generated-token and count role quantities and units; research and unresolved expenditure excluded; cost aggregation basis and expenditure quantity; peak quantities never summed; every cost-effectiveness outcome preserved; generator-owned references released before the next fetch (native, float64 computation, normalized float64; full and partial batches; early termination; retrieval failure); caller-retained batches unchanged; per-phase payload accounting; exact delivered-payload limit |
| `tests/end_to_end/test_m72_integrated.py` | groups A-D | (A) matched layer-comparison normalization on real M5 storage with retained subsets: independent weighted reference statistics, per-trace weights after intersection, observable exclusions, per-layer artifacts, held-out application, missing / different / foreign / superfluous comparison and stale-stream refusals; (B) core and reservoir requirements from the M6 membership, substituted, edited and subset records refused, substituted reservoir member evidence refused at construction and at planning, conflicting traces for one capture, verified status only from a carried streaming checkpoint (hand-filled, invented, mutated, unsupported-method, foreign and synthetic evidence), retained-subset sufficiency, union accounting, unchanged ledger and storage tree; (C) D-157 records through the M7 adapter with consistent and contradictory hardware and configuration, monetary cost effectiveness with currencies and bases; (D) real retriever lifetimes with cache disabled and enabled, conversion and normalization, caller retention checked against direct fetches |

Modified existing tests (fixtures only, each marked `M7.2 (R3)` in place): `test_m7_consumers.py` (the overhead
fixture's latency and generated-token measurements name the D-157 quantities `wall_clock_latency` and
`generated_tokens`; paired outcomes state `cost_basis="population_total"`); `test_m71_corrections.py` (the same two
fixture changes); `tests/end_to_end/test_m7_integrated.py` (the same two fixture changes). No assertion was changed
and no M0-M6.3 test was modified.

## M7.3 review-correction tests (2026-12-21; D-320, D-321)

Offline as in M7. F1, F2.1 and F2.2 were reproduced on the preserved M7.2 candidate before any change. F2 payload is
measured with real CPU PyTorch tensors from outside the implementation by `m7_fixtures.PayloadProbe`: every storage
allocated during a fetch is registered through a torch dispatch mode and held by a weak storage reference, so views and
aliases count once, clones count separately, and a block kept alive by one row view is visible. Expected byte counts
are written by hand in the tests, not taken from the production formulas; no garbage collection is forced.

| File | Decisions | Covers |
|---|---|---|
| `tests/unit/test_m73_corrections.py` | D-320, D-321 | the 4 s per question / 6 s total example through D-157 records and the public adapter; differing, missing and inapplicable latency and generated-token bases (equal values included); differing timing scopes under identical outer identities; equal bases of every applicable kind, fixed and free-running; unknown values; optional counters; earlier protections; cost-effectiveness rule. Decoded-block release (cache disabled, partial and full cache, row view of a wide block, corrupt block); fully cached fetch; strict and diagnostic conversion payload for five dtype pairs and native delivery; independent evidence rows; special values; incomplete diagnostic requests; phase accounting |
| `tests/end_to_end/test_m73_integrated.py` | D-321 | real M5 storage, streaming checkpoint, bound retriever, several blocks, strict and diagnostic retrieval, native and float64 computation, cache disabled and enabled: values and logical order against direct M5 reads, hand-computed peak; incomplete request; diagnostic streams with and without normalization |

Modified existing tests (fixtures only, each marked `M7.3 (F1)` in place): the shared overhead fixtures of
`test_m7_consumers.py`, `test_m71_corrections.py`, `test_m72_corrections.py`, `test_m7_integrated.py` and
`test_m72_integrated.py` state `aggregation_basis="population_total"`. No assertion was changed and no M0-M6.3 test was
modified.

## M8 integrated offline validation tests (2026-12-21; D-322..D-345)

Offline, CPU only: synthetic sources, hand-written reasoning texts, scripted judge, random-weight tiny model. Signing
keys are generated inside each test's temporary directory and never leave it. Expected scientific values come from the
hand-marked texts or from plain arithmetic in the test, not from production functions.

| File | Decisions | Covers |
|---|---|---|
| `tests/end_to_end/test_m8_workflow_a.py` | D-323, D-324, D-329 | source files to a weighted, normalized stream through the real deduplication engine, roles, generation, capture, storage and retrieval; lineage from the release |
| `tests/end_to_end/test_m8_integrated.py` | D-323..D-325, D-329 | 18 marked stories: every position label of P1-P5 against an independent oracle; bitwise payloads from real storage; adjudication; SAE core and reservoir; collection accounting; each lineage defect kind; isolation across all uses |
| `tests/end_to_end/test_m8_recovery.py` | D-330, D-342 | real child-process termination in collection, authorized rounds and streaming; pending annotation across a restart |
| `tests/unit/test_m8_invariants.py` | D-325 | weights, aggregations, normalization, score and displacement conversion, contrastive direction, compute arithmetic, the known compute-matching limitation |
| `tests/unit/test_m8_readiness.py` | D-326, D-334..D-336 | noncircular runs, conflicts in either order, transitive identities, component dependencies, refusal at every family's entry point |
| `tests/unit/test_m8_authorization.py` | D-327, D-338, D-339 | reviewed text, altered or mismatched approvals, trust replacement, revocation, expiry, cumulative accounting |
| `tests/unit/test_m8_freshness_and_release.py` | D-322, D-328, D-332 | stale evidence in words, missing and modified reports, reconciliation, acceptance outcome, release inventory |
| `tests/unit/test_m8_budget_and_preflight.py` | D-331, D-342, D-343 | rounds under one cumulative budget, preflight arithmetic, explicit unknowns |

Existing tests changed because D-326 and D-327 change what they asserted (each marked `M8` in place; the safeguard is kept
or strengthened): `test_m1_1_corrections.py` (`test_threshold_evidence_must_match_the_current_threshold`,
`test_authorization_must_match_scope_and_implementation`), `test_m1_retention_readiness.py`
(`test_pretrained_validation_needs_scientific_evidence_and_explicit_authorization`), `test_m2_roles_readiness.py`
(`test_bounded_validation_permission_is_separate_from_its_results`) and one assertion in `test_m3_generation.py`.

## M8.1 review correction tests (2026-12-21; D-346..D-353)

| File | Decisions | Covers |
|---|---|---|
| `tests/unit/test_m81_ledger_sessions.py` | D-346, D-347 | second directories, copies, aliases, missing accounting, changed plans, competing real processes, superseded and accounting-only sessions |
| `tests/end_to_end/test_m81_recovery.py` | D-347 | the actual controller after real process termination at six stages, with revocation, expiry, partial execution and takeover; results equal the uninterrupted run |
| `tests/unit/test_m81_evidence_integrity.py` | D-348, D-349 | missing, modified, foreign and unidentified reports; removed components; reconciliation; approvals; the tolerance matrix |
| `tests/unit/test_m81_storage_bounds.py` | D-350 | every supported codec on incompressible data against its bound, block splits, equality of preflight, plan limit and admission by hand calculation |
| `tests/end_to_end/test_m81_storage_rounds.py` | D-350, D-351 | authorized rounds that write real encoded payloads; understated bounds, exhaustion, termination, temporary space |
| `tests/unit/test_m81_collection_identity.py` | D-351 | changed frame, order, controller, bound and operation refused with nothing reserved or run |
| `tests/end_to_end/test_m81_lineage.py` | D-352 | consistently recomputed but wrong observation sets, against hand-marked spans |
| `tests/unit/test_m81_acceptance.py` | D-353 | every incomplete combination of the twelve areas |

Existing tests changed (marked `M8.1` in place, none removed or weakened): readiness and freshness tests now supply intact
reports (`testing.target_builders.with_intact_reports`), one names an approved tolerance record, and three M8 budget and
preflight tests state the storage configuration that a bound needs. The report lists each one.

## M8.2 review correction tests (2026-12-21; D-354)

`tests/end_to_end/test_m82_storage_recovery.py`: authorized rounds with a real M5 store, the M6 controller, the ledger and
killed child processes; only the free space is simulated. Covers interruption after the reservation, after the admission,
during the second question and before settlement; bounds exact and one byte short; missing staging space alone; repeated
pauses; restored space compared with an uninterrupted run (tokens and vectors); expiry, revocation, takeover and an
exhausted authorization; a second copy; stored bytes beyond the reservation; damaged completion evidence. No existing
test changed.

## TV-I1 offline technical validation tests (2026-12-22; owner decisions TV-D1..TV-D8)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_fixture_plan.py` | frozen 32-prompt fixture, partitions, exact counts, plan binding, coverage, resource reconciliation |
| `tests/unit/test_tv_numerics.py` | every provisional limit at and on both sides, degenerate inputs, divergence, summaries |
| `tests/unit/test_tv_reference.py` | hand-computed oracle, checkpoint rule, raw last block, nucleus |
| `tests/unit/test_tv_offline_run.py` | CPU run with storage read-back, injected errors, entry point, isolation, scientific gates refuse synthetic evidence, 148-condition table |
| `tests/unit/test_tv_corrections.py` | TV-I1.1 (2026-12-22): qualification membership, coordinate inventories, reference-work bound, sealed outcomes, generation cap, cache observations, cross-trace sources, prompt and prefix accounting, parameter domains, reference RMS floor |
| `tests/unit/test_tv_hybrid.py` | TV-I1.2 (2026-12-22): empty and repeated claims, unverified reconciliation references, hybrid reference candidate (selection, bounds, coverage, plan identity), three-path equivalence, suffix invariance |
| `tests/unit/test_tv_coverage.py` | TV-I1.3 (2026-12-22): hybrid coverage against authoritative obligations, invalid and repeated evidence, status precedence, contradictory records |
| `tests/unit/test_tv_admission.py` | TV-I1.3 (2026-12-22): work ceilings against brute force, reuse identity, multiplicity, stale figures, open items per stage, long-decode supplement and its miniature |

Reports: `docs/TV_I1_TECHNICAL_VALIDATION_REPORT.md`, corrected by `docs/TV_I1_1_CORRECTIVE_REVIEW_REPORT.md`
and extended by `docs/TV_I1_2_HYBRID_REFERENCE_REPORT.md` and `docs/TV_I1_3_COVERAGE_AND_RESOURCE_REPORT.md`. Offline and synthetic; no level above 1 is established.

## TV-I2.1 execution contracts and technical isolation (2026-12-23)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_i2_corrections.py` | F1 exact BOS on both streams, F2 empty against missing boundaries, realized selection |
| `tests/unit/test_tv_i2_isolation.py` | purpose and origin on complete stored chains, every link attacked, derived eligibility with a disposable key, stores, copies, recovery, retries, legacy ids, lineage audit |
| `tests/unit/test_tv_i2_contracts.py` | pretrained execution plan, envelope and offline limits, allocations, retry units, phase limits, retry-aware estimate, incidents and signed decisions, sequence evidence |
| `tests/unit/test_tv_i2_integration.py` | one process from protocol to populations with a stated purpose; forged records at each consumer |

One existing test changed: `test_tv_admission.py::test_the_token_stream_is_never_forced_past_an_end_of_sequence` names the
BOS id, and a short second stream is now reported by its length instead of as an unchanged suffix.

Correction TV-I2.1.1 (2026-12-23), also in `test_tv_i2_contracts.py`: failure fields and history order, slots of the frozen
plan (prefix coordinates, regimes, repetitions, plan revisions, replays), blockers of extra failed evidence, derived attempt
and question counts. Changed assertions: `docs/TV_I2_1_1_CONTRACT_CORRECTIONS_REPORT.md`, section H.

## TV-I2.2 bounded execution and references (2026-12-23)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_i22_bounded.py` | bounded forwards against the full-retention oracle in FP32 and BF16; tensor lifetimes, retained views, cleanup |
| `tests/unit/test_tv_i22_loading.py` | files, tokenizer, device stand-in, authority, expiry, revocation, monitoring and guard |
| `tests/unit/test_tv_i22_campaign_ledger.py` | admission, limits, phases, manipulated histories, recovery, retry, two processes |
| `tests/unit/test_tv_i22_runner.py` | the complete smoke in planned order, controlled feeds, twins, long decode, RP11, eager attention, real child-process crash, failures, damaged evidence, accounting, incidents |
| `tests/unit/test_tv_i22_adversarial.py` | attempts to obtain work, retries, reuse or evidence that nobody approved |
| `tests/unit/test_tv_i22_inspection.py` | TV-1 as a view, the command line |

The runner under test is the production class. Simulated are the weights, the tokenizer, the provider (clock, bill, free
memory, notices, shutdown), the signing key and the owner directory (`testing/tv_execution_world.py`). A green run therefore
says nothing about a real provider, device memory, throughput or the numerics of the subject model. BF16 comparisons on
the tiny model reach the investigation zone; those tests assert that the finding blocks.

Corrections TV-I2.2.1 (2026-12-23):

| Module | Covers |
|---|---|
| `tests/unit/test_tv_i221_safeguards.py` | safeguards lost while work runs, time limits before, at and after the last forward |
| `tests/unit/test_tv_i221_ledger.py` | commitments, realized facts, reference completions, attribution of notices, repeated recovery |
| `tests/unit/test_tv_i221_recovery.py` | fabricated, altered and missing results with real operations, a crash between any two steps, bytes counted on disk, combined scenarios |

The final regression runs in sequential groups on a frozen tree without any other test process. Focused runs during
development may be parallel; they are no evidence for the final state.

## TV-I2.3 qualification and reconciliation (2026-12-23)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_i23_guard.py` | R7: the time a poll takes, at the deadline, before a forward and after the last one, through the real forward hook |
| `tests/unit/test_tv_i23_qualification.py` | full, restricted and none; claims; missing, changed and foreign evidence; criteria and their time; hybrid reference |
| `tests/unit/test_tv_i23_reconciliation.py` | identity and scope of incidents, decisions with and without effect, D-328, predecessors, retention |
| `tests/unit/test_tv_i23_gate.py` | the Stage 6 gate: both versions, freshness, scope of dependents, provenance |
| `tests/unit/test_tv_i23_integration.py` | interruption, crash points, resource and storage failures, amendment, chains of campaigns, repetition instead of correction |
| `tests/unit/test_tv_i23_adversarial.py` | zones and worst values recomputed with plain NumPy from the stored states; identities changed one at a time; checks removed, repeated, reordered |
| `tests/unit/test_tv_i23_proposal.py` | the TV-1 proposal: scope, order of open items, no circular condition, no permission |

The campaigns are real executions of a labelled miniature plan with 17 cases (`testing/tv_qualification_world.py`). Three of them
are shared by the session (`tests/conftest.py`): complete, with investigations, with failures. A test that adds decisions restores them.

The gate rejects synthetic evidence. Readiness tests that need a satisfied validation therefore use the fixture
`derivable_qualification`, which replaces `gate_problems` in the test alone. No switch for that exists in the source.

## TV-1-P2 metadata bounds and operation limits (2026-12-24)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_p2_sizing.py` | runs in the core profile: reference work of the smoke, approved figures, scope, time, tariffs, loading, bounds, the meter, links and copies |
| `tests/unit/test_tv_p2_ledger.py` | phases and sessions, paid time across sessions and machines, late and unreadable bills, exact fits, both pools, replay, what the owner signed |
| `tests/unit/test_tv_p2_runner.py` | the fourteen scenarios; one row per block with every writer; refused records; interrupted repairs; loading; a changed profile |

Bytes on disk are counted by a walk of the test itself, not by the production counter. The scenarios live in
`selfcorr/testing/tv_resource_scenarios.py` and are also run by `scripts/tv_bounded_execution.py demonstrate --only limits`.

### TV-1-P2.1 provider accounting and runtime enforcement (2026-12-24)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_p21_reproductions.py` | the findings R1 and R2 of the review; all ten tests fail on the source of TV-1-P2 |
| `tests/unit/test_tv_p21_enforcement.py` | changing and unknown readings, nested limits and exact boundaries, overruns at each end of an operation, sixteen conditions before loading, ended processes |
| `tests/unit/test_tv_p21_oracle.py` | 24 random histories against an account that shares no code with the ledger |

No existing test was changed. All three need the models profile.

### TV-1-P2.2 failure of one monitoring source (2026-12-24)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_p22_reproductions.py` | the finding R3 with the figures of the review and two neighbouring paths; each has a control that passes on TV-1-P2.1 |
| `tests/unit/test_tv_p22_isolation.py` | 13 kinds of figures with 5 kinds of notices, 9 kinds of identity, seven moments of failure, ended processes, ended approvals, 8 histories of the account of TV-1-P2.1 |

Expected charges are written as numbers. No existing test was changed. Both need the models profile.

### TV-1-P2.3 consumption that is known only in part (2026-12-24)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_p23_reproductions.py` | the finding R4 with the figures of the review (744 cents) and seven neighbouring losses; all but three controls fail on TV-1-P2.2 |
| `tests/unit/test_tv_p23_histories.py` | 15 partial observations with 3 kinds of notices, several machines, figures that come and go, ended processes, uncertain machines, 20 random histories of three machines on the paper of TV-1-P2.1, which also predicts every admission |

Three accepted tests demanded that a known figure is forgotten and were corrected: `test_an_unknown_figure_admits_nothing_and_is_never_recorded_as_zero`,
`test_a_refused_session_records_an_overrun_and_a_complete_account` and the refused session in the histories of `test_tv_p21_oracle.py`. Names and
ids are unchanged. The reasons are in the report. Both new modules need the models profile.

### TV-1-P3 researcher-controlled execution (2026-12-25)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_p3_governance.py` | which record authorizes what; launches, withdrawal, one accounting history, decisions, classification of the open items. All profiles |
| `tests/unit/test_tv_p3_resources.py` | the accepted reproductions of R1 to R4, the same functions, under a researcher's launch; the boundary of 700 cents; restart, repeated settlement, lost history |
| `tests/unit/test_tv_p3_workflow.py` | prepare, run and analyze: 19 missing or changed inputs that load nothing, a complete run, changed evidence in six places, a numerical defect, an interruption, the command |

The last two need the models profile. No existing test was changed.

### TV-1-P3.1 workflow integrity (2026-12-25)

`tests/unit/test_tv_p31_workflow.py` (models profile) drives `main` of `scripts/tv.py` from the saved manifest on, partly in separate processes
(`selfcorr.testing.tv_researcher_command`). It covers the order of execution, refused machines and their replacement, exact boundaries, damaged or copied
workspaces and the absence of side effects. The expected amounts are written by hand. One expectation of
`test_tv_p22_isolation.py` was corrected, because it required the loss of a known bill.

### TV-1-P4 provider, environment and storage (2026-12-25)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_p4_workflow.py` | the commands on a simulated Pod: three processes, incomplete quotations, unsafe machines, replacement, restart, volume, changed manifests, storage, secrets |
| `tests/unit/test_tv_p4_accounting.py` | 24 random histories against an oracle that counts seconds and shares no code with the accounting; retries; the guard while work runs |
| `tests/unit/test_tv_p4_reconciliation.py` | completing an account, late bills, contradictions, processes that end around a record, finished work on a changed machine |
| `tests/unit/test_tv_p4_provider.py` | binding, transport, answers, quotation, storage check, environment. Needs no model |
| `tests/unit/test_tv_p41_safety.py` | TV-1-P4.1: each defect in each answer of a look, on the way to the loading and while work runs; the exposure at its limits; the whole approved smoke in its conservative time |
| `tests/unit/test_tv_p41_reconciliation.py` | TV-1-P4.1: refused statements keep valid bills (10 and 1,001 cents), higher, lower and late bills, interruptions, separate processes |

### TV-1-P5 supervised execution and preparation (2026-12-26)

| Module | Covers |
|---|---|
| `tests/unit/test_tv_p5_supervised.py` | prepare, run, analyze and reconcile in processes of their own; the stop at 2,400 and 2,401 s, earlier use, moves before and during work; a stop that passed; who pays for a volume; every unsafe field; evidence of a person; limits on requests; the inspection; older manifests |
| `tests/unit/test_tv_p51_corrections.py` | TV-1-P5.1: histories of observed prices against plain numbers (600 becomes 720 cents), bills, replaced machines, restarts; a new look after the check of the files with every condition; identity of an inspection; linked directories; throughput with a controlled clock |
| `tests/unit/test_tv_p5_artifacts.py` | seven files with expected, observed and verified digests; twelve kinds of damage; the real manifest and its open entries; identities and work |

| `tests/unit/test_tv_p6_deployment.py` | TV-1-P6: seven synthetic files and nine kinds of damage, small files checked before the index is trusted; readiness by kind; the stated absence of a boundary; accounts of a volume and a CPU Pod before any launch, a replaced H200 against plain numbers; constraints, container recipe and deployment guide against the configuration |

The tests of P4 and P4.1 keep the guaranteed arrangement. Its simulated shutdown is 1,680 s after the start of the Pod by default, the supervised one 2,400 s. The field names of the simulated answers (`testing/tv_runpod_world.py`) are invented. Passing tests say nothing about the real API.

### CI-1: tests that do not depend on the machine

| Test | What it covers |
|---|---|
| `tests/unit/test_ci1_workflow.py` | all profiles: matrix, commands, offline variables and time limits of `cpu-tests.yml` (models job: 120 minutes on Windows, 60 on Ubuntu; data job: 60 and 30). It reads the file; only GitHub shows that it runs |
| `tests/end_to_end/test_ci1_immediate_eos.py` | a question whose first token ends the generation: emitted, not processed, nothing captured, stored or eligible; missing storage and a completely failed capture do not pass as this case |
| `tests/unit/test_tv_i22_bounded.py`, `tests/unit/test_tv_i22_runner.py` | selected logits and BF16 comparisons: the expected rows, zones and verdicts are computed in the test; planted values cover every class |
| `tests/unit/test_tv_p5_supervised.py` | where a volume is mounted, also without `Path.is_mount` (Python 3.11 on Windows) |

The same code gives other last bits on other processors: selected and full FP32 logits differ where MKL has no AVX-512, and the three BF16 values in the middle zone exist only where ATen uses AVX-512.
A test may not expect one of the two outcomes. `MKL_CBWR=COMPATIBLE` and `ATEN_CPU_CAPABILITY=avx2` in the environment of a new process show the other one on an AVX-512 machine.

### TV-1-P7: the image of TV-1

`tests/unit/test_tv_p7_container.py` runs in all profiles. It executes `build_image.py`, `start_ssh.py` and `verify_image.py` against a simulated Docker, registry and SSH server, the fetch script of `tv1-image.yml` in a real bash with a stand-in for git,
and reads recipe, SSH configuration and workflow. It shows no real build, login, dispatch or push. The SSH login and the software are checked for real inside each build on the runner.
Since TV-1-P7.1 it also takes every required statement out of the evidence, or changes its type, and expects a refusal before tag, login and push; and it runs the text for the login shell in a real bash in which one step fails.

### TV-1-P7.2: network volumes

`tests/unit/test_tv_p72_network_mounts.py` gives the adapter invented Pods in the documented form of the API v2. Parser, binding, monitor and inspection run in every profile; the supervised way needs the models profile, because it goes through the real command
to the loading of a random-weight model. Container paths are judged as text, so Windows and Linux expect the same.
A persistent volume disk beside network volumes is tested with every kind of value, because only an absent field says that there is none.

## Network policy: what is actually enforced

* Default pytest suite: `tests/conftest.py` blocks `socket.connect`, `connect_ex`, `create_connection` and
  `getaddrinfo` for every test not marked `network`, and sets the Hugging Face offline variables.
* Test-profile execution: `orchestration.planner.execute` wraps every stage in the same socket/DNS block plus
  `offline_environment()` whenever the profile has `allow_network: false` (regression-tested; before Stage 1B the
  flag was only reported by a gate).
* Scope limit: the socket patch covers in-process Python networking only. Child processes and native libraries with
  their own sockets are not covered; the inherited `HF_HUB_OFFLINE` / `HF_DATASETS_OFFLINE` / `TRANSFORMERS_OFFLINE`
  variables are the defence there. Future stages that spawn workers must preserve that inheritance.
* Research weights: no model loader exists yet. `gates.guard_model_load` must be called by every future loader; the
  registry forbids the test profile from referencing research models; no torch/transformers is installed in the CPU
  environment.

## Invariants that need enforcement in later stages

Schema validation constrains individual records; it does not prove the pipeline will obey the invariants. Later
stages must call, and test that they call:

| Invariant | Enforcement point still to be built |
|---|---|
| Protected precedence / no protected data in training | stage 2 dedup; every ingest/split calls `check_problem_against_registry`; probe training calls `check_probe_training_data` |
| Group-disjoint splits incl. repeated generations | stage 4 selection calls `check_group_disjoint_splits` and `check_traces_follow_problem_splits` |
| No future-token leakage | stage 6 feature builders must derive `extraction_offset_tokens` from real event offsets, not caller input |
| No test-set tuning | stage 8 objectives must be unable to load test partitions |
| Exact token replay | stage 5 replays stored ids; checksum activations |
| Context limits | stage 4 engines must set `max_model_len` from the profile and refuse longer inputs; never truncate |
| Truncation not mapped to negatives | stage 4 labelling must pass a `label_policy_id` or leave traces `uncertain` |
