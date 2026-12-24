# M2 â€” Master Discovery Pool, Global Deduplication and Research-Role Assignment

| Item | Value |
|---|---|
| Checkpoint | M2 (offline infrastructure only; authorized by the project owner) |
| Date | 2026-12-05 |
| Branch / starting commit | `activations` / `41dc4b01ad2b0f2a8ea55dda9759ad200051f305` ("update research decisions and shared data contracts") |
| Baseline (before any change) [T] | 800 passed, 1 skipped, 21 deselected, 0 failed, exit 0 (98.9 s) |
| Final offline suite [T] | **860 passed, 1 skipped, 21 deselected, 0 failed**, exit 0 (two consecutive runs, Â§19) |
| Outcome | **CONDITIONAL GO** (Â§25) â€” offline shared-pool infrastructure ready for owner review; no production deduplication, no scientific readiness |
| Git | nothing staged, committed or pushed; all changes are working-tree changes for the owner |

Evidence labels: **[V]** verified by reading code/files; **[T]** established by executing tests or scripts in this
checkpoint; **[M]** measured on bounded synthetic workloads in this checkpoint; **[E]** estimate/extrapolation (not a
measurement); **[H]** historical repository claim not re-verified; **[R]** future runtime/scientific work.

---

## 1. Executive summary

**Outcome.** The active Stage 3 runtime now implements the shared master discovery pool. The seven-slot architecture
(ownership, per-experiment quotas, allocation priority, keep-one, 80/10/10 split, slot-derived completeness, slot
gates) was retired atomically and kept readable as history. Deduplication produces a content-bound, completely
validated `DedupReleaseManifest` release (canonical questions with every source membership, two-dimensional
relationship evidence, separate leakage groups, reference claims, protected screening); research-role assignment is
a separate, versioned, outcome-blind, group-level operation with lifecycle enforcement and frozen-evaluation
preservation. The applicable M1/M1.1 validators run at the real publication, load and allocation boundaries, and the
deduplication operations have their own readiness gates.

**Main architectural changes.**

1. Registry: slots/targets/quotas removed; locked protected list moved unchanged to `configs/pool/protected_evaluation.yaml`; historical files under `configs/historical/slot_architecture/` (`selfcorr.config.historical`).
2. Engine (`dedup/engine.py`): retrieval stages kept (collect, exact, MinHash/DataTrove, embed/BGE-M3 interface, kNN); `judge/resolve/export` replaced by `verify` (two-dimensional verdicts, one pair identity per candidate, cross-run cache) and `release` (master-pool construction + validated transactional publication).
3. New modules: `dedup/inventory.py`, `dedup/relationships.py`, `dedup/master_pool.py`, `dedup/references.py`, `dedup/release.py`, `dedup/readiness.py`, `roles/assignment.py`.
4. Readiness: six deduplication operations; a release never authorizes the verification that establishes it; production execution, scientific publication and scientific role assignment are refused in M2.

**Tests.** Baseline 800 passed reproduced [T]. Final: **860 passed, 1 skipped, 21 deselected, 0 failed** in two
consecutive runs [T]. 56 new test cases in three new files; 14 existing files migrated with every scientifically
valid assertion preserved (Â§17); net +60 cases (56 new + 4 net in migrated files).

**Outstanding blockers (production deduplication, not M3).** Unapproved inventory/admissions, unset D-008 thresholds
and relationship/grouping policy, draft verifier rubric and no accepted production verifier, in-memory release
construction that will not reach millions of records, O(NÂ²) exact semantic search on CPU, unknown verification volume
and judge cost, unresolved protected-uncertainty and reference-resolution policies, and missing trusted authorization
(Â§20, Â§21).

**Scientific readiness.** None. Every release produced in M2 is an `infrastructure_test` fixture release; no M2
release can be scientifically approved (trusted authorization is M8).

**M3.** The revised interfaces M3 needs (validated release, versioned role manifests, operation gates) exist and are
tested offline. M3 appears ready for owner authorization, with the scope in Â§22.

## 2. Repository and environment

| Item | Value |
|---|---|
| Repository root | `C:\Dev\Self-Correction-Interpretability` (expected project) [V] |
| Branch | `activations` (required) [V] |
| HEAD | `41dc4b01ad2b0f2a8ea55dda9759ad200051f305` = expected starting commit [V] |
| Working tree at start | clean; nothing staged; `git diff --stat` empty [V] |
| OS / Python | Windows 11 Home 10.0.26200; CPython 3.12.10 in the project `.venv` [V] |
| Relevant packages | torch 2.14.0+cpu, transformers 5.20.2, pyarrow 26.0.1, numpy 2.5.5, datatrove 0.10.1, math-verify 0.9.0, pydantic 2.14.x [V] |
| Not installed (unchanged) | reasoning-gym/pycosat, psutil, sentence-transformers, vLLM, FAISS [V] |
| Baseline command | `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` (conftest sets the HF offline variables and blocks sockets for non-network tests) |
| Baseline result [T] | **800 passed, 1 skipped, 21 deselected**, 0 failed, exit 0, 98.86 s. Skip: Reasoning Gym (pycosat not installable on Windows). Deselected: 20 `network` + 1 `browser`. |

The baseline matches the accepted M1.1 result exactly; runtime is not compared (not an acceptance criterion).

## 3. Dataset inventory

`selfcorr dedup inventory` (`dedup/inventory.py`) reports every registered dataset, every recorded external
annotation resource and the recorded verifier resources with their admission states. **All facts below are local
repository records [H]; no upstream revision, licence, row count, schema or availability was re-verified in M2 (no
network).** Inventory digest at the end of M2: `26d77769f20câ€¦` (bound to dedup runs and readiness).

### 3.1 Candidate discovery sources (registered datasets)

| Dataset | Configured identity @ revision [H] | Historical rows [H] | Adapter (local) [V] | Licence record [H] | Admission | Notes / outstanding checks |
|---|---|---|---|---|---|---|
| `numinamath_1_5` | HF `AI-MO/NuminaMath-1.5` (pinned 40-hex revision in config) | 896,215 | implemented (`ProblemRecord` v2) | recorded verified | candidate | many proof-only rows (D-058 OPEN), MCQ (D-057); re-verify revision/licence/rows |
| `deepmath_103k` | HF DeepMath-103K | 103,022 | implemented | recorded verified | candidate | re-verify |
| `s1_full59k` | HF s1 Full59K | 58,986 | implemented | recorded verified | candidate | Omni-MATH-sourced rows excluded (D-044); re-verify |
| `deepscaler_difficulty` | HF DeepScaleR difficulty CSV | 40,308 | implemented | recorded verified | candidate | re-verify |
| `big_math_rl_verified` | HF Big-Math-RL-Verified (gated) | 251,122 | implemented | recorded verified | candidate | gated access (token + terms); re-verify |
| `mathscaleqa_2m` | HF MathScaleQA-2M | 1,999,906 | implemented | recorded verified, **non-commercial** | candidate | GPT-3.5 generated references (D-060 OPEN); synthetic near-duplicates (judge-volume risk) |
| `reasoning_gym` | procedural, `reasoning-gym==0.1.25` @ pinned code revision | none (procedural) | implemented, not runnable here (pycosat) | recorded verified | candidate | **no research generators selected (D-045 OPEN)**; only a validation-only generator set (D-061); a configuration is not a collected or deduplicated question set |
| `openmathreasoning` | HF OpenMathReasoning | 5,678,317 solution rows; ~306,000 unique problems (card) | implemented | recorded verified | candidate (formerly backup only) | rows â‰  questions; re-verify |

None is admitted: `configs/pool/master_pool.yaml` stays a **draft**. Registration or an implemented adapter never
admits a source (D-175).

### 3.2 Protected evaluation resources

| Dataset | Role | Historical rows [H] | Licence record [H] | Inventory state |
|---|---|---|---|---|
| `omni_math` | classifier_eval | 4,428 | recorded verified | protected_evaluation |
| `gsm8k` | steering_eval | 8,792 (all splits protected) | recorded verified | protected_evaluation |
| `math500` | steering_eval | 500 | **unverified** (no licence on the card) | protected_evaluation |
| `matharena_final_answer` | steering_eval | 139 | recorded verified | protected_evaluation |
| `lemma` | steering_eval | 88,904 | recorded verified | protected_evaluation |
| `humanevalplus` | steering_eval | 164 | recorded verified | protected_evaluation |

Protection is unchanged (all registered splits protected, D-008 conservative default). Every protected dataset is a
mandatory dedup input (`select_inputs` refuses otherwise) and can never be listed or admitted as a pool source.

### 3.3 Annotation-related and verifier resources (inventoried, never admitted)

| Resource | Kind | Data revision record [H] | Declared protected overlap [H] | Lifecycle restriction | Missing |
|---|---|---|---|---|---|
| `prm800k` | annotation development | pinned GitHub revision (LFS files) | phase1/phase2 test â†’ MATH-500 | protected-derived splits never development (D-112) | distinct question count; question-level adapter; overlap screening |
| `processbench` | annotation evaluation | pinned HF revision | gsm8k, math, omnimath splits â†’ protected sets | reserved for independent judge evaluation | as above |
| `reasoningflow` | annotation development | pinned HF revision | none declared | development | as above |
| `spare` | reference-guided baseline | **no released corpus** | none | â€” | corpus |
| `genprm`, `thinkprm` | process verifiers (judge catalogue, D-124) | none registered | â€” | â€” | any question corpus; licence of training data |

Annotation step-label counts are never reported as unique questions (`count_verification_status:
not_counted_annotation_records`). Admitting any of these needs a recorded decision and a question-level adapter.

### 3.4 Outstanding upstream checks (exact)

For each candidate: re-resolve the pinned revision on the Hub, re-read the licence field and card, count rows and
distinct question texts at that revision, confirm the field mapping on a bounded sample, and (Big-Math) confirm gated
access. Reasoning Gym: install `reasoning-gym==0.1.25` on a supported platform, select research generators (D-045),
generate, record template/derivation groups and deduplicate. MATH-500: resolve the licence. Annotation resources:
question extraction, distinct counts, protected-overlap screening against the master pool, lifecycle decision.

## 4. Legacy dependency retirement

| Retired (active requirement) | Where it was | What replaced it | Still readable/testable |
|---|---|---|---|
| Seven mandatory slots, `num_discovery_experiments`, distinct owners, one slot per dataset | `config/schema.py` `ExperimentSlot`, registry cross-validation, `configs/experiments/` | nothing (D-133); registry refuses a restored `configs/experiments/` | `configs/historical/slot_architecture/`, `config/historical.py` (same validation, labelled `historical_superseded`, `scientifically_authoritative=False`) |
| Per-experiment quotas, 50,000 pool, 224 aggregate, reduced variant | `CollectionTargets`, `data/quotas.py`, `SELFCORR_COLLECTION_TARGETS` | pooled planning (`configs/collection/targets.yaml`, `selfcorr quotas`); registry refuses the selector | `selfcorr quotas --historical`; quota arithmetic unchanged |
| Dataset ownership | `owner_experiment` check | records claiming an owner are rejected | field readable on historical records |
| Allocation priority, keep-one, 80/10/10 split, `generation_clearance=cleared` export | `engine._stage_resolve/_stage_export`, config schema 2 | master-pool release; roles are a separate step | historical cleaned runs: `iter_cleaned`, `dedup publish/fetch` |
| Slot-derived completeness (D-069) | `required_discovery_datasets`, `release_status` | `completeness_blockers` (inventory admission), release states | â€” |
| `experiment_assignment` gate, slot-named `--authorize-full`, 50k `candidate_pool` gate | `orchestration/gates.py` | `shared_pool_prerequisites` (always fails for pilot/full), `--authorize-full <scope>`, procedural-only availability gate | â€” |
| `dataset_ownership` readiness check (D-001) | `annotation/readiness.py` | `research_role_allocation` decision check (D-138/D-160) | â€” |
| `dedup fetch --slot`, slot map in cleaned index | `dedup_cli.py`, `distribute.py` | `--dataset` only; index labelled `historical_slot_era` | â€” |
| `AnnotationQuotaStop.from_registry` (10k/10k) | `generation/collection.py` | refuses (no registry-derived stopping target; M6) | constructor/interface unchanged |
| `list experiments`, `show experiment`, validate "ownership OPEN for 7" | `cli.py` | admission states, shared-pool summary | â€” |

**Atomicity.** Registry, schema, loader (`REQUIRED_SUBDIRS` now `datasets, models, profiles, pool`), gates, planner,
CLI, generation CLI, readiness, checks, engine, distribution and their tests were changed together; there is no
intermediate state where the registry still demands slots. **Compatibility adapters:** `config/historical.py`
(historical parser) and the historical cleaned-export readers â€” both read-only. **Remaining M3/M6 integration:**
the legacy generation writer (GenerationTrace v2), `items_from_cleaned` and per-dataset generation keys
(`unassigned_<dataset>`) stay for test-mode generation until M3 binds generation to release + role manifest; vLLM
profiles (M3); replay-dependent eligibility and the Stage 5C report (M6). The legacy writer's scientific refusal is
unchanged and every pilot/full per-dataset plan is refused by `shared_pool_prerequisites` [T].

## 5. Revised architecture

```
inventory (draft/test/approved admission)  â”€â”€â–º  prepare-all (real adapters, Math-Verify answer checks)
   â”€â”€â–º collect (SourceMembership metadata, registry-derived protection)
   â”€â”€â–º exact: byte-identical text = verified identity (rule); normalized text and template groups = candidates
   â”€â”€â–º MinHash (DataTrove, streamed input) â”€â”€â–º embed (float16 parts, checksummed) â”€â”€â–º kNN (blocked, memory-mapped)
   â”€â”€â–º verify: unique pair per representative pair, all channels' evidence; two verdicts; cache
   â”€â”€â–º build_master_pool: equivalence clusters â†’ CanonicalQuestion (all memberships, representative wording)
                          verified leakage edges between distinct questions â†’ lifted relationships â†’ LeakageGroup
                          reference claims/agreement/quarantine; protected exclusion and protected groups
   â”€â”€â–º assemble_release (content-bound drel id, completeness/blockers, check_dedup_release)
   â”€â”€â–º publish_release (transactional, checksummed, read-back validation) â”€â”€â–º load_release (always validates)
   â”€â”€â–º allocate_roles (outcome-blind, per leakage group, lifecycle evidence, frozen carry-over)
   â”€â”€â–º validate_role_assignment (all role validators) â”€â”€â–º publish_role_manifest / load_role_manifest
```

## 6. Retrieval and verification

* **Reused unchanged [V]:** stage machinery and checkpointing, collection from the latest complete full preparation,
  registry-derived protection, DataTrove MinHash with math-safe settings and the native backend, the embedding
  backends (BGE-M3 pinned files, weights-only loading, OpenAI-compatible client, hashing test embedder), exact kNN
  (`knn_pairs`, GPU path), OpenAI-compatible HTTP helpers, judge fingerprinting/invalidation pattern, retrieval
  evaluation.
* **Exact matching (D-168).** Audit result: the approved normalization (NFKC, lowercase, whitespace) merges `xÂ²`/`x2`
  (NFKC compatibility mapping) and `x`/`X` (case) [T]. It is kept, versioned, as candidate retrieval; only
  byte-identical text (`question_sha256`) is verified identity. Planted case collision: retrieved, verified distinct,
  never merged [T].
* **MinHash / semantic.** Candidates only; scores are stored as `RetrievalEvidence`. Historical thresholds
  (DataTrove 14Ã—8, BGE-M3 top-10 â‰¥ 0.85) remain provisional (D-008). No real embedding model ran.
* **One pair identity.** Candidates from all channels are mapped to identical-text representatives and merged into
  one pair (`rep_pairs`), with every channel's evidence; the verifier is asked once per pair [T] (fixture: 18 item
  pairs â†’ 12 representative pairs, 4 multi-channel pairs).
* **Two-dimensional verdicts (D-169).** `RelationshipVerdict(equivalence, leakage_relevance, basis)`; states
  verified/uncertain/incomplete; malformed output â†’ uncertain in both dimensions (never a decision). Backends:
  scripted (test-only), `EquivalenceOnlyAdapter` (historical YES/NO judge: YES â†’ equivalent; NO â†’ not equivalent,
  leakage **not assessed**), `OpenAIRelationshipVerifier` (backend-independent, draft rubric quoting Q4 verbatim,
  `rubric_approved: false`). No production judge selected; no judge contacted (loopback stub only).
* **Verification cache.** `VerificationCache` key = (both question contents, task, definition version, complete
  verifier fingerprint incl. model, revision, prompt, decoding, parser); tampered rows are ignored; single-dimension
  verdicts are never read as two-dimensional [T].
* **Uncertainty.** Required pairs without a complete verified verdict make both questions `pending_review`; the
  release is incomplete. Auto-accept and the unverified-pair policy were removed (unknown keys are rejected by the
  strict config schema 3).

## 7. Canonical identity and leakage grouping

* **Identity.** `cq_` = hash of the sorted member source-record ids (M1); `lgrp_` = hash of member question ids. No
  dataset, owner or priority influences identity or membership; every membership (dataset, revision, config, split,
  row, exact text and hash, reference, solution availability, difficulty with scale, domain, licence, answer-check
  status, protection) is preserved.
* **Representative.** Provisional fixture policy `lowest-source-record-id-v1`: a member's exact original text, policy
  recorded in `CanonicalWording`; never synthesized wording. Not a production choice (D-170, D-160).
* **Equivalence clusters.** Union-find over verified-equivalent source edges only.
* **Inconsistency.** A verified not-equivalent edge inside an equivalence cluster is reported
  (`diagnostics.inconsistent_equivalence`), the question is `pending_review` with the relationship named, the release
  is incomplete; no automatic adjudication [T]. The validator rejects a release that hides it [T].
* **Leakage groups.** A second, separate union-find over canonical questions using lifted verified leakage edges.
  Lifted relationships use `VerificationEvidence(method="rule", verifier_id="lift-source-relationship-to-canonical-v1",
  raw_verdict_ref=<source qrel>)`; the validator checks that reference [T]. Transitive membership is distinguished
  from direct verification (justification edges kept individually) [T].
* **Diagnostics.** Cluster/group size histograms, largest sizes, groups spanning many sources, groups with conflicting
  references, groups touching unresolved evidence, protected groups, high-degree records; thresholds provisional and
  report-only; nothing is truncated or split [T].
* **Provisional choices requiring scientific validation:** connected components as the grouping method (chaining
  risk), representative policy, protected-internal pairs not required, exclusion of distinct members of protected
  groups.

## 8. Reference conflicts

* Claims: every member's raw answer with reliability (`source_reported`, `model_generated`, `majority_vote` from
  preparation flags) and solution availability.
* Agreement: identical raw text, or symmetric Math-Verify equivalence when both answers were parsed by Math-Verify at
  preparation (`dedup/references.py`, reusing the persistent `AnswerVerifier` worker) [T: `3/5` vs `\frac{3}{5}`].
* Disagreement (`8` vs `7`): `unresolved_disagreement`, quarantined, all claims kept [T].
* Unsupported (choice letters, proofs, disjunctive/multiple candidates, task scorers, unparseable, timeouts):
  `not_assessed` â†’ `pending_review` until an independent `ReferenceResolution` is recorded; never treated as wrong [T].
* No first-answer selection anywhere; agreement among possibly derived sources is explicitly not correctness evidence.
* Remaining: the resolution workflow/policy (who adjudicates, with what evidence) and role-specific reference
  requirements are unset; D-057..D-060 stay OPEN.

## 9. Protected evaluation screening

* Inventory: six protected datasets, all mandatory inputs, all splits protected.
* Propagation: member â†’ question (`protected_overlap`, `excluded`) â†’ group (`protected`, `protected_sources`) â†’
  allocation (only `protected_external_evaluation`) â†’ screening count in the manifest [T].
* Equivalence (exact, normalized variant after verification, paraphrase) and leakage (derivative) screening [T];
  general similarity alone never excludes [T].
* Uncertain/unverified protected relationships keep the discovery side `pending_review` and the screening
  `incomplete` (fail closed) [T]; the final uncertainty policy is OPEN.
* Runtime enforcement (M0 finding corrected): `assemble_release`, `publish_release`, `load_release`,
  `allocate_roles`, `validate_role_assignment`, the CLI and the integrated test exercise the boundaries; a protected
  group forged as unprotected training data is rejected by `validate_role_assignment` [T].

## 10. Scalability and resumability

### 10.1 Bottlenecks identified (pre-M2 code) [V]

DataTrove input materialized with `fetchall()`; kNN concatenated all parts and cast to float32 (plus a torch copy);
all candidate pairs held in a Python dict; verification per item pair (identical texts verified repeatedly); release
validators rescanning every relationship per question/group (quadratic, found by benchmark in M2).

### 10.2 Changes

| Area | M2 behaviour |
|---|---|
| MinHash input | streamed from a separate SQLite cursor |
| kNN (CPU) | `knn_pairs_blocked`: memory-mapped float16 parts, float32 per block, exact top-k merge; no precision change |
| kNN (GPU) | unchanged full-matrix path, now fed float16 (no host float32 copy) |
| Candidate dedup | `rep_pairs` table in SQLite (one pair per representative pair, all channels) |
| Verification | keyset-paginated batches, committed per batch; already-verified pairs skipped on resume; cross-run cache |
| Intermediates | embedding parts checksummed; corrupted parts detected on resume and recomputed from `embed` on |
| Construction/validation | single-pass indexes (linear) |
| Publication | `.partial` directory, checksums, read-back validation, atomic rename; partial dirs never load |
| Run identity | engine id, config digest, inventory digest, every prepared-manifest digest (revision), missing sources, backends |

### 10.3 Bounded synthetic measurements [M] (Windows laptop CPU, 8 logical cores, scratch scripts outside the repo)

| Workload | Result |
|---|---|
| kNN 30,000 Ã— 256 random unit vectors, top-10, cos â‰¥ 0.85 | blocked (2,048 rows): 11.9 s, peak working set 205 MB; pre-M2 full-matrix path: 4.9 s, 496 MB |
| Pool construction + release, 2,800 records / 800 pairs | build 2.0 s, assemble+validate 3.9 s, publish+read-back 4.7 s, load+validate 2.3 s; 6.3 MB release; tracemalloc peak 86 MB |
| Same, 14,000 records / 4,000 pairs | build 10.4 s, assemble+validate 21.1 s, publish 23.9 s, load 12.3 s; 31.6 MB; tracemalloc peak 431 MB |
| Same workload before the linear-indexing fix | 14,000 records: build 21.2 s, assemble+validate 80.4 s, publish 90.0 s, load 48.7 s (quadratic) |
| Role allocation + validation | 2,000 groups 0.66 s; 10,000 groups 3.76 s |
| Integrated fixture (51 records) | every stage < 1 s; 18 item pairs â†’ 12 verifier requests |

**Limits.** Synthetic and small; random vectors yield no kNN pairs (search cost only); tracemalloc overstates
resident memory; no real data, model, judge or GPU. **Extrapolation [E]:** linear scaling of the release path to
~4M records would mean hours per step and >100 GB of Python objects â€” **the in-memory release construction is not
production-scalable** (sharded/streamed records and validation are required, R-M2-01). Exact semantic search is
O(NÂ²): ~1.6Ã—10Â¹Â³ dot products Ã— 1,024 dimensions at 4M rows â€” GPU-only, and ANN would need recall validation (R-M2-02).

### 10.4 Resume semantics [T]

Interrupted after any stage â†’ `--resume` continues; a run without `--resume` refuses to overwrite; a changed dedup
configuration or a re-prepared source gives a new run id (never mistaken for the old run); a changed verifier
invalidates only verify/release (release moved to `superseded/`), cached verdicts stay keyed by fingerprint; a failed
verifier publishes nothing and resumes without re-asking completed pairs; corrupted embedding parts are recomputed.

### 10.5 Proposed bounded real-data profiling (requires separate authorization; not executed)

1. Admit (test-only, scientific namespace) a stratified sample: e.g. 20K records per candidate source (â‰ˆ160K) plus
   all protected sets (â‰ˆ105K); prepared from pinned revisions.
2. Run collectâ†’knn on one GPU (BGE-M3 pinned, verified files) recording `metrics` (candidate pairs per channel,
   representative pairs, multi-channel overlap, largest normalized variant sets, stage seconds, peak memory).
3. Verify a stratified subsample of pairs (e.g. 2K) with the candidate judge to measure verdict-state rates, tokens per
   pair and cost; estimate total verification volume = representative pairs Ã— (1 âˆ’ cache reuse).
4. Extrapolate per source (MathScaleQA separately), report group-size distributions and giant-component risk.
5. Decide sharded release format and ANN/GPU search based on measured memory and time.

## 11. Release publication

* **States** (`release_state`): synthetic_fixture, infrastructure_test, incomplete, awaiting_verification,
  validated_structural, scientifically_approved; `failed_validation` raises `ReleaseValidationError` and publishes
  nothing. `scientifically_approved` requires a ready and authorized `global_dedup_release` report **and** trusted
  authorization (`TRUSTED_AUTHORIZATION_AVAILABLE = False` in M2).
* **Digests.** M1.1 construction preserved: identifier digests + content digests excluding the circular release
  back-reference; the release id binds engine, config, inventory and the three populations [T]. Edited record content
  with a recomputed file checksum is still rejected by the content digest [T].
* **Completeness** from inventory admission (D-172) plus protected screening, all channels enabled, no unresolved
  record, no unverified pair; scientific-only conditions are recorded as `details.scientific_blockers` (and are
  blockers in a scientific namespace).
* **Validator strengthenings** (contract-level, regression-tested): unresolved (candidate/uncertain) evidence touching
  an eligible question; verified not-equivalent members inside one question without a recorded inconsistency;
  lifted canonical relationships whose source reference does not resolve/match; linear indexing.
* **Historical releases.** Slot-era cleaned manifests (even `final`) are not `DedupReleaseManifest` records;
  `load_release` refuses them; legacy-track evidence never satisfies a dedup gate [T].

## 12. Research-role assignment

* `allocate_roles`: validated release in; groups ordered by `sha256(seed|policy|group)` (outcome-blind by
  construction, `selection_basis: outcome_blind`); explicit fill order; groups never split; protected â†’ protected
  external evaluation; groups with pending evidence â†’ excluded; lifecycle exposure from indexed authoritative
  partitions; prohibited and undecided pairs never offered; frozen assignments carried over unchanged (new compatible
  exposure recorded); a later version never creates frozen groups; training/reservoir overlap optional; report with
  requested, achieved, shortfalls, unassigned, protected, pending and lifecycle-limited groups.
* Boundary `validate_role_assignment`: release validity, `check_manifest_against_release`, `check_role_isolation`,
  `check_frozen_assignments_preserved`, previously bound partitions not dropped, `check_lifecycle_compatibility`.
  Missing/omitted/changed lifecycle evidence â†’ `established: False` and a draft manifest; prohibited combinations â†’
  rejection.
* Independent balanced + natural evaluation: allocated in disjoint groups [T]. Nested: `DerivedEvaluationPopulation`
  policy-stage record validated against an allocated manifest [T]; subset selection not implemented (Stage 7).
* Unset (D-160): sizes, method, stratification, seed policy, evaluation design. Only `test` configurations in the
  test namespace can drive the CLI; scientific releases are refused.

## 13. Readiness integration

| Operation | Family | Scientific | Bindings | Notes |
|---|---|---|---|---|
| `dataset_inventory_inspection` | engineering | no | â€” | local inspection |
| `synthetic_fixture_dedup` | engineering | no | â€” | test-namespace runs proceed without scientific evidence |
| `bounded_dedup_validation` | deduplication | yes | config, inventory, verifier | permission only (implementation + offline prerequisite + matching authorization); never requires its own results |
| `global_dedup_execution` | deduplication | yes | config, inventory, verifier | thresholds, admission, relationship policy, verifier acceptance, reviewed bounded results; **refused in M2** |
| `global_dedup_release` | deduplication | yes | config, release | prerequisite: execution; binds the release it produced; **refused in M2** |
| `research_role_assignment` | deduplication | yes | config, release | prerequisite: release; **refused in M2** for science |

Subject-model bindings are never required; no capture/steering/SAE operation is in any dedup prerequisite closure
[T]. Mismatched inventory, verifier, configuration or implementation evidence/authorization is rejected; missing
bindings block [T]. Authorization records are structural only; trusted provenance is M8.

## 14. Contract integration matrix

| Validator | Runtime call site | Operation | Test | M2 status |
|---|---|---|---|---|
| `check_dedup_release` | `release.assemble_release`, `publish_release` (pre + read-back), `load_release`, `ReleaseBundle.validate` (in `allocate_roles`, `validate_role_assignment`) | release, role assignment | `test_m2_master_pool`, e2e | complete |
| `check_canonical_question_evidence`, `check_leakage_group` | via `check_dedup_release` | release | same | complete |
| `population_digest`, `population_content_digest`, `dedup_release_id` | `assemble_release`; validator | release | tamper tests | complete |
| `check_manifest_against_release`, `check_role_isolation`, `check_frozen_assignments_preserved`, `check_lifecycle_compatibility` | `roles.assignment.validate_role_assignment` (called by `allocate_roles`, `load_role_manifest`, CLI) | role assignment | `test_m2_roles_readiness`, e2e | complete at M2 level; lifecycle data production is M6 |
| `evaluate_operation` | `dedup.readiness.require_dedup_operation` (engine, scientific inputs), `readiness_overview` (CLI) | dedup gates | readiness tests | complete for dedup; trusted authorization M8 |
| `require_executable` | `roles.assignment.request_from_config` (CLI) | role assignment | CLI test | complete; the engine reads draft pool configs only for candidate inventory (admission decides completeness) |
| `check_problem_against_registry` | engine collect (unchanged) + owner rule strengthened | collect | `test_contracts` | complete |
| `check_derived_population`, `check_derived_membership_unchanged` | **not called by production code** | Stage 7 sampling | contract test | deferred (Stage 7) |
| `check_group_disjoint_splits`, `check_traces_follow_problem_splits` | **not called** (split-based legacy invariants; role isolation replaces them for the master pool) | â€” | existing tests | legacy; M3/M6 bind traces to roles |
| `check_probe_training_data` | **not called** | classifier training | existing | deferred (Stage 7/M7) |
| collection/attempt/trace validators | **not called** | generation | M1 tests | M3/M6 |
| capture/index/eligibility/retention validators | **not called** | capture, storage, retention | M1 tests | M4-M6 |

## 15. Configuration changes

* New: `configs/pool/protected_evaluation.yaml` (active, locked, unchanged list), `configs/historical/slot_architecture/*` (moved, banner-annotated).
* Revised: `configs/dedup/global.yaml` schema 3 (retrieval unchanged; `relationship_verification`, `grouping`, `diagnostics`, `knn` added; allocation/split/auto-accept/unverified-policy removed); `configs/pool/master_pool.yaml` (still draft; header; GenPRM/ThinkPRM listed as pending review); `configs/pool/research_roles.yaml`, `configs/collection/targets.yaml` (headers only; still drafts).
* Schemas: `config/schema.py` (`ProtectedEvaluationList`; slot models moved), `config/historical.py` (new), `config/target_schema.py` (admission states; test configurations may be active and admit synthetically; drafts never), loader required subdirectories.
* Test-only parameters: `testing/pool_fixtures.py` (`pool_config_for_test`, `roles_config_for_test`, scripted verdicts, topic embedder).
* Provisional production parameters stay unset: thresholds, relationship policy, grouping method, admissions, verifier, acceptance, role sizes, method, evaluation design, lifecycle undecided pairs.

## 16. Decision register changes

Added D-167..D-176 (all origin **E**, implementation of approved decisions): slot retirement, exact identity,
runtime two-dimensional verification, grouping candidates, reference claims, release discipline, allocation
mechanism, dedup readiness operations, inventory/admission, scalability engineering. M2 notes on D-001, D-008, D-009,
D-013, D-068, D-069; traceability row; change-log entry. No approved scientific decision changed; D-160 untouched;
D-161/D-162 enforced as written; every provisional choice is labelled provisional.

## 17. Test migration

| File / test | Historical assertion | Requirement kept | Change | Replacement | Decision |
|---|---|---|---|---|---|
| `test_dedup.py::test_cli_run_resolves_planted_duplicates` | exclusions `cross_experiment_duplicate`, `within_dataset_duplicate`, DeepMath priority winner, splits | protected exclusion, no protected question survives, normalized duplicate not kept | ownership/priority/split retired | `test_cli_run_builds_a_validated_master_pool_release` (multi-source membership, normalized variant pending, near-duplicate pending, validated release) | D-133, D-138, D-168 |
| `::test_interrupted_run_resumes_to_the_same_result` | identical shard hashes | identical result after resume | cleaned shards gone | population digests compared | D-137 |
| `::test_semantic_stage_needs_an_embedder_â€¦` | test embedder refused for science | same | extended | + test-only verifier refused | D-169 |
| `::test_http_embedding_and_verifier_backends` | YES/NO judge; duplicate/distinct outcomes | verifier provenance, no re-asking | two-dimensional verdicts | `â€¦relationship_verifier_backends` + `test_single_dimension_judge_never_establishes_leakage_irrelevance` | D-135, D-169 |
| `::test_without_a_verifier_borderline_protected_pairs_are_conservatively_duplicates` | unverified protected pair = duplicate (policy) | conservative protection | policy retired | `â€¦fail_closed` (pending, screening incomplete) | D-169 |
| `::test_publish_to_shared_storage_and_fetch` | publish engine output, `--slot` OPEN refusal | infrastructure-test separation, tamper detection | engine no longer exports | `test_historical_cleaned_exports_stay_publishable_and_fetchable` (historical fixture; `--slot` removed) + `test_master_pool_runs_are_not_slot_era_cleaned_exports` | D-158, D-167 |
| `::test_both_minhash_backends_feed_the_judge` | judge counts by method; conservative exclusion | candidate â‰  proof | metrics/release log | `â€¦feed_the_verifier` (pending, verification log) | D-068 |
| `::test_release_requires_complete_verified_scientific_run`, `::test_completeness_follows_the_experiment_registry` | slot-derived completeness, pinned judge/embedder, no auto-accept, backup never substitutes | all except slots | inventory admission | `test_release_completeness_follows_the_master_pool_inventory` (auto-accept impossible by schema) | D-069â†’D-172 |
| `::test_verifier_none_run_is_never_final` | `final` False | never complete without verifier | wording | `â€¦never_complete` | D-172 |
| `::test_failed_verification_produces_no_outputs_and_resumes` | no cleaned output | no release; resume | stage names | `â€¦no_release_and_resumes` | D-172 |
| `::test_changing_the_judge_invalidates_â€¦` | invalidation, superseded outputs, cache, decoding change | same | release dir | `â€¦verifier_invalidatesâ€¦` | D-069 |
| `::test_sequential_gpu_phases` | judge stage | same | verify stage | same name | â€” |
| `test_experiments.py` (8) | registry slots | historical consistency | moved to history | 9 tests on `load_historical_slot_architecture` + `test_active_registry_has_no_experiment_slots` | D-133, D-167 |
| `test_quotas.py` (11) | registry quota report | exact arithmetic guard | moved to history | 12 tests (historical arithmetic + pooled 160 = 32Ã—5) | D-139, D-150 |
| `test_safety_gates.py` (5 tests) | `experiment_assignment`, slot-named full authorization, 50k pool warning | no accidental pilot/full; authorization, storage, budget | slot gates retired | `shared_pool_prerequisites`, scope authorization, storage tests minus the pool gate, `test_per_experiment_pool_size_is_no_longer_a_gate` | D-133, D-049 |
| `test_cli.py` (4 tests) | experiment column, `list experiments`, "ownership OPEN for 7", D-001 refusal | refusal of GPU modes | text/semantics | admission column, `test_experiment_slots_are_no_longer_listable`, pooled + historical quotas, shared-pool refusal | D-167 |
| `test_config_loading.py` (2) | `experiments/collection_targets.yaml` digested; unexpected experiment file | strict loading | moved | protected list digested; retired directory and selector refused | D-167 |
| `test_dataset_registry.py` (5) | 7 = `num_discovery_experiments`; 40,308 < 50,000; slot role rule; protected list path | 7 sources + backup; protected list both ways | decoupled | inventory facts; protected never admitted; historical slot rule; new list path | D-009, D-013 |
| `test_contracts.py::test_protection_is_derived_â€¦` | owner must match OPEN slot | registry-derived checks | stricter | any owner claim rejected | D-133 |
| `test_costs_interventions_readiness.py` (2) | D-001 blocker | production blocked by decisions | gate renamed | D-138/D-160 blocker | D-138 |
| `test_generation.py::test_seeds_and_annotation_stopping_interface` | stop target 10k/10k from registry | interface raises | quotas retired | `from_registry` refuses | D-139 |
| `test_manifest.py` | class targets in manifest | config provenance | retired | pooled architecture recorded | D-139 |
| `test_plan_every_dataset.py` | `experiment_assignment` fails | pilot/full refused | gate renamed | `shared_pool_prerequisites` fails | D-158 |
| `test_m1_register_and_configs.py` (2) | legacy registry has 7 slots; active-only-approved message | drafts never active | test configs may be active | registry independence; new message | D-167, D-175 |
| `test_m1_retention_readiness.py` (2) | status vocabulary; only offline op is engineering | nothing validated; scientific ops need authorization | new statuses/ops | extended vocabularies | D-174 |

New groups: `test_m2_master_pool.py` (27), `test_m2_roles_readiness.py` (25), `tests/end_to_end/test_m2_integrated_pool.py` (4). Removed without replacement: none.

## 18. Integrated fixture validation [T]

Fixture: base fixtures of all 13 preparable datasets plus the Stage 3 planted duplicates and the M2 scenarios
(`testing/pool_fixtures.M2_PLANTED`): cross-source identical text with equivalent answer forms; a paraphrase across
NuminaMath/DeepScaleR; distinct leakage-relevant triangle questions; procedure-only similarity; conflicting prime-count
answers; an uncertain BANANA pair; a protected derivative of the MATH-500 garden problem; a case-sensitive
normalization collision; GSM8K exact/normalized/paraphrase overlaps. Test configuration admits the 7 prepared
discovery sources and excludes Reasoning Gym; deterministic topic embedder; scripted verifier (unscripted retrieved
pairs: explicitly scripted distinct); real Math-Verify comparator.

| Result (complete variant) | Value |
|---|---|
| Source records / identical-text representatives | 51 / 46 |
| Candidate pairs by channel | exact_normalized 2, minhash_datatrove 10, semantic 18 |
| Unique item pairs â†’ verifier requests | 18 â†’ 12 (4 multi-channel) |
| Canonical questions / multi-member | 42 / 8 |
| Leakage groups / multi-question | 39 / 3 |
| Pool status | eligible 26, excluded 15 (14 protected-overlap, 1 protected-group derivative), quarantined 1 |
| References | single_claim 31, verified_agreement 7, no_reference 3, unresolved_disagreement 1 |
| Release | complete, validated, `infrastructure_test`, state `synthetic_fixture`; 9 scientific blockers listed |
| Role assignment (seed 5, test sizes) | validated, lifecycle established; achieved = requested except training 10/12 (shortfall reported, no split); 14 protected groups; dev-exposed triangle group âŠ† {training, excluded}; acceptance-exposed group excluded |

Uncertain variant: 2 pending questions, release incomplete ("await verification"), pending group excluded from roles.
Fault injection: contaminated release (pending rewritten as eligible, checksums recomputed) rejected on load; missing
admitted source â†’ incomplete release; interrupted verification resumed without repeating completed batches; fresh run
reused cached verdicts (0 verifier calls); changed verifier version re-verified; corrupted embedding part recomputed;
changed configuration and re-prepared source â†’ new run ids.

## 19. Final offline regression results

| Item | Value |
|---|---|
| Command | `.venv\Scripts\python.exe -m pytest -q -ra -p no:cacheprovider` |
| Environment | as Â§2 |
| Baseline | 800 passed, 1 skipped, 21 deselected |
| Final run 1 [T] | **860 passed**, 0 failed, 1 skipped, 21 deselected, 0 xfail, 0 xpass, exit 0, 130.06 s |
| Final run 2 [T] | **860 passed**, 0 failed, 1 skipped, 21 deselected, 0 xfail, 0 xpass, exit 0, 115.92 s |
| Count reconciliation | 800 + 56 (new files) + 4 (net in migrated files: `test_dedup` +2, `test_experiments` +1, `test_quotas` +1; `test_cli` and `test_dataset_registry` replaced parametrized cases one-for-one) = 860 |
| Added tests | 56 in new files + 4 net in migrated files (Â§17) |
| Modified tests | 14 files (Â§17) |
| Removed/replaced | replaced as listed in Â§17; none removed without replacement |
| Expected failures / unexpected passes | 0 / 0 |
| Skipped | 1 (Reasoning Gym, pycosat) |
| Deselected | 21 (20 network, 1 browser); collected fine, not executed |
| Warnings | none reported |

Runtime is reported for information only (not an acceptance criterion; no attribution claimed). The repository
inventory and hygiene tests pass with the new files present. The 21 deselected tests still collect (checked with
`-m "network or browser" --collect-only`) and do not reference removed APIs.

## 20. Risk register

| ID | Risk | Evidence | Consequence | Severity | Mitigation | Checkpoint | Blocks M3? |
|---|---|---|---|---|---|---|---|
| R-M2-01 | Release construction/validation hold every record in memory | Â§10.3 (431 MB traced at 14K; linear) | cannot run at millions of records | High | sharded release files and streamed validation | before production dedup | No |
| R-M2-02 | Exact semantic kNN is O(NÂ²); CPU blocked path 2.4Ã— slower | Â§10.3 | days on CPU at 4M rows; ANN recall unknown | High | GPU path; measured profiling; ANN only with recall validation | profiling | No |
| R-M2-03 | Verification volume and judge cost unknown (MathScaleQA near-duplicates) | no real data | budget, pressure to auto-accept | High | bounded profiling (Â§10.5); no auto-accept (schema) | profiling | No |
| R-M2-04 | Relationship rubric is a draft; equivalence-only judges leave leakage unassessed | D-169 | all pairs pending in production | High | rubric approval, verifier acceptance protocol | before production | No |
| R-M2-05 | Connected-component leakage groups may chain into giant components | D-170 diagnostics only | lost evaluation separation capacity | Medium | scientific grouping policy, diagnostics review | before production | No |
| R-M2-06 | Conservative exclusion of distinct protected-group members | D-008 OPEN | discovery yield loss | Medium | owner decision | before production | No |
| R-M2-07 | Representative policy provisional | D-170 | prompt wording choice affects generation | Medium | approved policy before M3 production use | M3 design | No (M3 must not assume it is final) |
| R-M2-08 | Unsupported reference comparisons stay pending | D-171 | multi-member questions with MCQ/proof/disjunctive answers blocked | Medium | resolution workflow | before production | No |
| R-M2-09 | Bounded validation accepts a structural authorization record | D-174 | misuse of a hand-written record | Medium | trusted authorization (M8); owner discipline | M8 | No |
| R-M2-10 | Protected-protected pairs are not verified | D-169 | overlaps among protected benchmarks not consolidated | Low | enable `verify_protected_internal_pairs` if needed | evaluation design | No |
| R-M2-11 | Legacy test-mode generation still reads slot-era cleaned exports | Â§4 | divergence until M3 | Low | M3 binds generation to release + role manifest | M3 | No (it is M3 scope) |
| R-M2-12 | Upstream facts are historical records | Â§3 | stale revisions/licences | Medium | Â§3.4 checks | before admission | No |

## 21. Production deduplication prerequisites

1. Approved `master_pool.yaml`: admitted inventory after the Â§3.4 checks (current revisions, licences incl. MATH-500, availability, gated access, Reasoning Gym generator selection or explicit exclusion).
2. D-008 thresholds and retrieval parameters, with a retrieval-recall assessment on labelled pairs at scale.
3. Relationship-verification methodology: approved rubric, two-dimensional verifier, acceptance protocol and thresholds (D-011/D-105-style), pinned revision.
4. Operational grouping policy (connected components or alternative; giant-component handling), representative-selection policy, protected-group member policy.
5. Protected-uncertainty and reference-resolution policies; role-specific reference requirements.
6. Sharded/streamed release construction and validation; GPU (or validated ANN) semantic search.
7. Bounded real-data profiling (Â§10.5) reviewed: volumes, memory, storage, runtime, judge cost.
8. Compute/resource authorization and trusted owner authorization of `global_dedup_execution` and `global_dedup_release` (M8 provenance).

None of these was completed in M2.

## 22. Precise M3 starting scope

* **Preserve:** `HFTransformersBackend` semantics, tokenizer loader and integrity checks, prompt rendering, collection store, resume/quarantine, the legacy writer's scientific refusal.
* **Available now:** validated releases (`load_release`), canonical wording (exact member text + selection policy), role manifests (`load_role_manifest`, roles per leakage group, frozen evaluation), `CollectionAssignment`/`GenerationAttempt`/`ReasoningTrace` contracts, operation gates (`dedup.readiness` pattern).
* **Remaining legacy generation dependencies:** `items_from_cleaned` (slot-era cleaned exports), `experiment_key = unassigned_<dataset>` and seed derivation from it, `samples_per_question`, `GenerationTrace` v2 writer, vLLM profiles and `generate_cli` defaults, per-dataset plans.
* **Writer migration:** generation items from (release, role manifest, collection assignment); attempt identities and failure taxonomy; one accepted generation per canonical question; seeds per collection assignment; `ReasoningTrace` writer; `check_assignment_against_manifest`, `check_attempt_history`, `check_single_accepted_generation` at the writer boundary.
* **Readiness:** wire `bounded_pretrained_validation`/`execution_configuration_validation` like `dedup.readiness`; keep pilot/full refused.
* **Tests to migrate:** generation tests using cleaned dirs and seeds keyed by experiment keys; profile backend tests (vLLM â†’ HF); per-dataset plan tests.
* **Blockers:** none for offline M3; representative policy and role sizes stay provisional (M3 must accept test configurations only).

## 23. Changed-file inventory

| Path | Change | Reason | Requirement | Tests |
|---|---|---|---|---|
| `configs/experiments/*` (9 files) | removed (moved) | slot retirement | M2.7 | test_experiments, test_quotas |
| `configs/historical/slot_architecture/*` (9 files) | added (moved + banner) | historical readability | Â§16.4 | same |
| `configs/pool/protected_evaluation.yaml` | added | locked list moved unchanged | Â§12 | test_dataset_registry, test_config_loading |
| `configs/dedup/global.yaml` | modified (schema 3) | retire allocation; verification/grouping/diagnostics/knn | M2.2, M2.5 | test_dedup |
| `configs/pool/master_pool.yaml`, `research_roles.yaml`, `configs/collection/targets.yaml` | modified (headers, two resources) | M2 status | M2.1 | inventory tests |
| `src/selfcorr/config/{registry,schema,loader,__init__}.py` | modified | atomic registry migration | M2.7 | config/registry tests |
| `src/selfcorr/config/historical.py` | added | historical parser | M2.7 | test_experiments, test_quotas |
| `src/selfcorr/config/target_schema.py` | modified | admission states, test configs | M2.1 | m1 config tests |
| `src/selfcorr/contracts/pool.py` | modified | validator strengthenings, linear indexing | Â§14.3 | test_m2_master_pool |
| `src/selfcorr/contracts/operation_readiness.py` | modified | dedup operations, bindings, statuses | M2.8 | readiness tests |
| `src/selfcorr/contracts/checks.py` | modified | owner claims rejected | M2.7 | test_contracts |
| `src/selfcorr/dedup/engine.py` | rewritten (reuses retrieval stages) | master-pool engine | M2.2-M2.5 | test_dedup, e2e |
| `src/selfcorr/dedup/{inventory,relationships,master_pool,references,release,readiness}.py` | added | M2.1-M2.5, M2.8 | brief Â§Â§7-17 | new suites |
| `src/selfcorr/dedup/backends.py` | modified | blocked kNN | M2.5 | knn test |
| `src/selfcorr/dedup/distribute.py`, `dedup_cli.py` | modified | historical distribution; new CLI actions | M2.7, Â§16.5 | test_dedup, CLI tests |
| `src/selfcorr/roles/{__init__,assignment}.py` | added | role assignment | M2.6 | test_m2_roles_readiness, e2e |
| `src/selfcorr/orchestration/{gates,planner,stages}.py` | modified | slot gates retired | M2.7 | safety gates, plans |
| `src/selfcorr/cli.py`, `generate_cli.py`, `data_cli.py` | modified | slot surface removed; scope from inventory | M2.7 | CLI tests |
| `src/selfcorr/annotation/{readiness,eligibility}.py` | modified | ownership check replaced; wording | M2.7 | readiness tests |
| `src/selfcorr/data/quotas.py`, `generation/collection.py`, `deduplication/__init__.py` | modified | historical labels; stop target refused | M2.7 | quotas, generation |
| `src/selfcorr/testing/pool_fixtures.py` | added | synthetic M2 fixtures | Â§21-22 | new suites |
| 14 existing test files | modified | migration (Â§17) | Â§20 | â€” |
| `tests/unit/test_m2_master_pool.py`, `tests/unit/test_m2_roles_readiness.py`, `tests/end_to_end/test_m2_integrated_pool.py` | added | Â§21-22 | â€” | â€” |
| `docs/RESEARCH_DECISIONS.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_ROADMAP.md`, `TESTING_STRATEGY.md`, `RUNPOD_DEDUP.md`, `DATASET_ADAPTER_GUIDE.md` | modified | Â§18 | â€” | register tests |
| `docs/REPOSITORY_INVENTORY.md` | regenerated | convention | â€” | inventory test |
| `docs/M2_MASTER_DISCOVERY_POOL_AND_DEDUP_REPORT.md` | added | this report | Â§24 | â€” |

## 24. Command and resource declaration

* Read-only Git: `git rev-parse --show-toplevel`, `git branch --show-current`, `git rev-parse HEAD`, `git log -1 --oneline`, `git status --short`, `git diff --stat`, `git diff --cached --stat`, `git diff --check`, `git show HEAD:<file>` (test counts).
* Environment queries (Python/package versions, module availability).
* Tests: baseline run, targeted runs, full runs (Â§19), collect-only of deselected tests.
* Scratch scripts in the session scratch directory (outside the repository): smoke runs, integrated fixture summaries, synthetic benchmarks, file-editing helpers; temporary data under the scratch directory and pytest `tmp_path`.
* Generated file: `python scripts/repository_inventory.py --write-markdown docs/REPOSITORY_INVENTORY.md`.
* Downloads, installations, new environments: **none**. GPU: **none**. External inference/judges: **none** (loopback stub only). Real datasets or embeddings: **none** (fixtures only). Storage provisioning: **none**. Git mutations (stage, commit, push, merge, rebase, reset, stash, checkout): **none**. File moves inside the working tree (`configs/experiments/` â†’ `configs/historical/slot_architecture/`) are plain filesystem moves for the owner to stage.
* Deviations: the implementation order followed M2.0â†’M2.7 (registry first, because every module depends on it) â†’ M2.1â†’M2.2â€“2.5â†’M2.6â†’M2.8â†’M2.9; dependency-driven, no intermediate broken commit state exists (nothing was committed).

## 25. Final recommendation

**CONDITIONAL GO** for owner review of the offline shared-pool infrastructure.

* GO-level: every applicable offline acceptance criterion is met (Â§1, Â§4â€“Â§14, Â§17â€“Â§19): shared pool replaces ownership;
  slots retired atomically with history readable; retrieval reused and separated from verification; equivalence and
  leakage relevance separate at runtime; memberships preserved; inconsistencies, unresolved verification, reference
  conflicts and protected overlaps fail closed; releases integrity-bound and validated at every boundary; roles
  outcome-blind, group-isolated, lifecycle-checked and frozen across versions; dedup operations gated; suite green.
* Conditions for owner attention: (1) R-M2-01/R-M2-02 â€” the release path and CPU semantic search are not
  production-scalable; this blocks production deduplication, not M3; (2) the provisional M2 engineering choices
  (D-168..D-170, D-173 defaults: representative policy, connected components, protected-group member exclusion,
  protected-internal pairs not required) need owner review; (3) the validator strengthenings in `contracts/pool.py`
  (Â§11) change M1 contract behaviour (stricter) and should be reviewed.

This does not authorize M3 or any scientific production. M3 has not been started.

---

# M2.1 â€” Corrective implementation and final validation (2026-12-05)

Everything above is the original 25-section M2 report, kept unchanged as historical evidence. Where M2.1 changes or
qualifies a statement above, this addendum says so. Evidence labels as above ([V] read, [T] tested, [M] measured,
[E] estimate, [H] historical repository claim, [R] future work).

## A. Starting state

| Item | Value |
|---|---|
| Repository / branch / HEAD | `C:\Dev\Self-Correction-Interpretability`, `activations`, `41dc4b01ad2b0f2a8ea55dda9759ad200051f305` (unchanged) [V] |
| Working tree | the complete initial M2 change set, uncommitted (57 modified/deleted tracked paths, 15 untracked paths); nothing staged; no unexpected files [V] |
| Environment | unchanged (Windows 11, CPython 3.12.10 `.venv`, torch 2.14.0+cpu, transformers 5.20.2, numpy 2.5.5, datatrove 0.10.1, math-verify 0.9.0) |
| Starting suite [T] | `.venv\Scripts\python.exe -m pytest -q -ra -p no:cacheprovider` â†’ **860 passed, 1 skipped, 21 deselected, 0 failed**, exit 0, 114.0 s (test collection completed before the first M2.1 source edit) |

## B. Approved decisions D1â€“D8

| Owner decision | Register | Implementation / documentation | Tests | Remaining provisional |
|---|---|---|---|---|
| D1 task-defining context for identity | D-177 | `dedup/task_context.py` (`assess`, `CONTEXT_FIELDS`); engine `collect` records `task_sha`/`context_complete`; `exact` grants identity only to identical complete task representations, otherwise `identical_text` candidates; identity rule `identical-complete-task-context-v1` | `test_task_identity_requires_complete_task_defining_context`, `test_conflicting_references_do_not_split_an_identical_complete_task`, `test_exact_candidates_are_complete_deterministic_and_bounded`, e2e (FIGURE rows not merged) | the pattern classifier is conservative and provisional; adapters must be audited before their records can merge automatically |
| D2 equivalence â‡’ leakage relevance | D-178 | `VerificationEvidence.leakage_assessment`; contract rule (derivation only from verified equivalence); `RelationshipVerdict.leakage_source`/`accepted`; `EquivalenceAcceptance`; `EquivalenceOnlyAdapter` v2; contradiction labelling in `sanitize` | `test_derived_leakage_relevance_keeps_its_logical_provenance`, `test_non_equivalence_leaves_leakage_independently_assessable`, `test_historical_yes_judgments_need_an_acceptance_record`, `test_single_dimension_judge_never_establishes_leakage_irrelevance` (migrated), `test_malformed_and_partial_verifier_output_is_never_a_decision` (migrated) | no production verifier or acceptance record exists |
| D3 representative wording provisional | D-179 | documented; policy identity exposed by the access boundary (`wording_selection_rule_id`) | `test_validated_master_pool_access` | final policy OPEN |
| D4 connected components candidate | D-180 | diagnostics `group_structure` (direct edges vs transitive-only pairs, sources, protection) in addition to the M2 diagnostics | `test_protected_group_exclusion_names_sources_and_splits`, M2 diagnostics test | production grouping and chaining behaviour need empirical validation |
| D5 protected-group members excluded | D-181 | `GroupingCfg.exclude_protected_group_members: Literal[True]`; exclusion reason names group, protected sources and splits | `test_protected_group_exclusion_names_sources_and_splits`, M2 protected tests | verification methodology provisional |
| D6 protected-internal verification purpose-specific | D-182 | outcome `deferred` for non-required unverified pairs (candidate records, never verified distinct); diagnostics and release `details.protected_internal_verification` | `test_protected_internal_pairs_are_retained_deferred_and_never_independent` | enabling it needs an approved evaluation design |
| D7 production readiness checkpoint | D-185 | register; roadmap; architecture; `global_dedup_execution` requirement `production_readiness_checkpoint`; Â§H below | `test_production_dedup_publication_and_role_assignment_are_refused_in_m2` (covers the new requirement) | every checkpoint item is open |
| D8 profiling methodology | D-186 | register; Â§H below (revises Â§10.5) | â€” (documentation only; nothing executed) | sample sizes, composition, search methods, thresholds |

## C. Source-review finding resolution

| # | Confirmed? | Source evidence (initial M2) | Failure scenario | Correction / enforcement location | Tests | Remaining limitation |
|---|---|---|---|---|---|---|
| C1 pool eligibility | **Yes** | `allocate_roles` excluded only groups with `pending_review`; no validator checked `pool_status` | a quarantined (reference-conflict) question or its eligible sibling allocated to training | allocator excludes every unprotected group with any non-eligible member; new contract validator `check_pool_eligibility` called by `validate_role_assignment` (hence allocation, publication, loading and `ValidatedMasterPool`) | `test_ineligible_members_exclude_their_whole_group_from_research_roles`, `test_forged_training_of_ineligible_groups_is_rejected_at_every_boundary` (4 cases), `test_protected_group_cannot_be_forged_into_training`, `test_pool_eligibility_validator_covers_excluded_status`, e2e | conservative whole-group policy until a more specific treatment is approved |
| C2 role publication | **Yes** | `publish_role_manifest(result, root)` wrote whatever `AllocationResult` it received | a hand-built manifest claiming `validated` published without any check | `publish_role_manifest(result_or_manifest, root, *, release, lifecycle, previous)` re-runs the complete boundary; a `validated` claim without established lifecycle compatibility is rejected; staged write + rename; identical re-publication idempotent, different content a conflict; the boundary report is recomputed; `load_role_manifest` also checks the file name; CLI updated | `test_publication_independently_validates_the_manifest`, `test_later_versions_need_their_predecessor_and_cannot_reassign_frozen_groups`, `test_runtime_boundary_rejects_invalid_manifests` (updated call) | â€” |
| C3 scientific execution | **Yes** | `M2_REFUSED_SCIENTIFIC` lacked `bounded_dedup_validation`; the gate ran only in `open_run`; `run()` accepted any `DedupRun` | a structurally valid authorization record enabling real-data validation; a resumed/relabelled scientific run executing stages and calling backends | bounded validation added to the refused set; new `DedupEngine._check_execution_boundary` at the start of `run()` before any stage or backend: scientific runs refused (always evaluated as a scientific operation), identity checks (configuration, inventory, backends, run directory) | `test_existing_scientific_runs_cannot_resume_or_be_entered_below_open_run` (spy embedder/verifier: 0 calls), `test_resume_under_a_different_engine_identity_is_refused`, `test_scientific_inputs_need_an_explicit_evaluated_operation`, `test_bounded_validation_permission_is_separate_from_its_results` (updated), e2e | trusted authorization is M8; the gate's noncircular structure is kept and still evaluated |
| C4 staging dirs | **Yes** | `load_release` rejected `.partial` only when `files.json` was missing | an interrupted publication after the index write loaded as a release | public `load_release` refuses every staging directory; internal `_read_validated` is used for read-back; `_fail_before_commit` test hook simulates interruption | `test_complete_staging_directory_is_never_a_published_release`, `test_corrupted_staged_contents_prevent_publication`, e2e | â€” |
| C5 index integrity | **Yes** | the loader checked only the entries the index listed; `publish_release` returned any existing valid directory | dropping an entry exempted a file from checksums; a different artifact under the same id was silently accepted | index schema v2 with fixed required inventory (unknown entries rejected), sha256 format, record counts vs file lines and vs manifest digests, namespace, safe plain names; existing destination: identical â†’ idempotent, different/corrupted â†’ `ReleaseConflictError`, never overwritten | `test_release_index_must_cover_the_schema_inventory` (8 cases), `test_count_mismatch_between_index_and_manifest_is_rejected`, `test_existing_publication_is_idempotent_or_a_conflict`, M2 tamper tests | â€” |
| C6 prepared inputs | **Partly** | run identity bound manifest digests at `open_run` [V], but `run()` re-read manifests/shards by path without re-checking; shard checksums were not verified at collection | a re-prepared or edited source consumed under the old run identity; a corrupted shard collected | `verify_prepared_inputs`: every `run()` checks manifest presence and digest, completeness, dataset, revision, namespace, record totals and shard existence; before a source is collected, full shard checksums and counts via the existing `data.store.verify_shards`; collected records must match dataset and namespace; existing per-record `check_problem_against_registry` kept | `test_changed_prepared_inputs_cannot_run_under_the_old_identity` (4 cases), `test_corrupted_shards_are_rejected_before_collection`, e2e | after collection, shard contents are not re-hashed on every resume (manifest digest + existence only); collected data lives in `work.sqlite` |
| C7 exact pairs | **Yes** | `flush` built `n(n-1)/2` tuples in a list | memory spike for a large normalization/template group | generator + batched `executemany` (`exact.insert_batch_size`, default 10,000); metrics `exact_candidate_insertion`; no cap or truncation | `test_exact_candidates_are_complete_deterministic_and_bounded` (batch 1/4/10,000), `test_exact_stage_is_idempotent_on_resume` | the number of pairs (and verification volume) in a group is still quadratic; largest normalized/template group sizes are reported |
| C8 release identity | **Partly** | M1 `check_frozen_assignments_preserved` already rejected a version with a different release [V]; `CollectionAssignment` binds release + manifest [V]; nothing bound a protocol to one release | a later collection round silently switching releases | explicit cross-release refusal message in `validate_role_assignment`; new `check_protocol_release_binding` (contract; M3 must call it); D-183 records the restriction and future migration requirements | `test_role_history_and_collection_protocols_cannot_switch_releases` | cross-release migration methodology OPEN; protocol binding enforcement at generation time is M3 |

## D. Additional findings

| Finding | Evidence | Consequence | Correction | Test |
|---|---|---|---|---|
| Lower-level `run()` executed under a different configuration, inventory or backend set than the run identity | `run()` used `self.cfg`/`self.embedder` without comparing them to `run.json` | results recorded under an identity that does not describe them | identity checks in `_check_execution_boundary` | `test_resume_under_a_different_engine_identity_is_refused` |
| Scientific run state labelled with the engineering operation `synthetic_fixture_dedup` passed the gate | found by the new integrated test: `require_dedup_operation` returns normally for engineering operations | a tampered state could execute scientific stages | scientific runs are always evaluated as `bounded_dedup_validation`/`global_dedup_execution` | `test_scientific_run_with_an_engineering_operation_label_is_still_refused` |
| A role manifest claiming `validated` could be loaded with unestablished lifecycle evidence | `validate_role_assignment` only reported `established` | a manifest used as validated without authoritative lifecycle evidence | rejected at the boundary | `test_publication_independently_validates_the_manifest` |
| Backend comparison on resume must survive JSON round trips | tuples vs lists in embedder specs | false identity mismatch | canonical JSON comparison | integrated tests |

Engine version bumped to `selfcorr-master-pool-engine-v2` (new `items` columns): initial-M2 run directories are not
resumed by M2.1 code (they are fixtures only; none exist outside test temp dirs).

## E. Task-defining context audit

Local implementation facts [V]; upstream dataset content was **not** re-verified [H].

| Adapter (datasets) | Context outside the question string | Preservation | Identity representation | Unsupported / incomplete cases |
|---|---|---|---|---|
| `hf_qa` (NuminaMath, DeepMath, Big-Math, MATH-500, Omni-MATH, MathArena) | none mapped; MCQ options assumed inline (no options column is mapped) [H] | question column verbatim | text | references to absent figures/diagrams/passages/previous items; choice answers without â‰¥2 inline option markers; MathArena/Omni-MATH image content cannot be detected beyond textual references [H] |
| `hf_gsm8k`, `hf_s1_metadata`, `hf_deepscaler_csv` | none | verbatim | text | same pattern checks |
| `hf_openmathreasoning` | none; rows already grouped by exact text upstream of dedup | verbatim | text | same |
| `hf_alpaca_prompt_completion` (MathScaleQA) | none: the whole `### Instruction` section, including any `### Input`, is kept | extracted section | text | same |
| `hf_lemma_instruction` (LEMMA, protected) | `input` (retained metadata) | metadata | text + `input` | absent `input` key â†’ incomplete |
| `evalplus_humaneval` (HumanEval+, protected) | `entry_point`, hidden `test` (only its sha256 kept) | metadata | prompt + entry point + test digest | absent fields â†’ incomplete |
| `reasoning_gym` | task family (scorer selection) | metadata `task_family` | text + family | not runnable here |
| any unregistered adapter | unknown | â€” | â€” | status `unknown`: never automatic identity |

No adapter was changed: the required context was already preserved in record metadata; identity now uses it.
Diagrams, images and missing options are never reconstructed.

## F. Runtime enforcement boundaries

| Path | Boundary checks (call sites) |
|---|---|
| Source selection | `select_inputs` (latest complete full preparation, mandatory protected sets, single namespace) â†’ `open_run` (test-only backends refused on scientific inputs; scientific operation gate; run identity) |
| Execution / resume | `DedupEngine.run` â†’ `_check_execution_boundary` (scientific refusal, identity, `verify_prepared_inputs`) â†’ `_check_intermediates` â†’ stages |
| Collection | `verify_prepared_inputs(shards=True)` per source, `check_problem_against_registry` + dataset/namespace per record, `task_context.assess` |
| Release assembly | `assemble_release` â†’ `check_dedup_release` (draft, then validated) |
| Staged validation | `publish_release` â†’ `_write_artifacts` â†’ `_read_validated(partial)` (index schema, inventory, paths, checksums, counts, complete validator) |
| Public loading | `load_release` (staging refused) â†’ `_read_validated` |
| Release publication | `publish_release` (idempotent/conflict against an existing committed release via `load_release`) |
| Role allocation | `allocate_roles` â†’ `bundle.validate()` â†’ `validate_role_assignment` |
| Role validation | `validate_role_assignment`: `check_dedup_release`, `check_manifest_against_release`, `check_role_isolation`, `check_pool_eligibility`, cross-release refusal + `check_frozen_assignments_preserved` + bound partitions kept, `check_lifecycle_compatibility`, `validated`-claim check |
| Role publication | `publish_role_manifest(â€¦, release, lifecycle, previous)` â†’ `validate_role_assignment`; CLI `dedup assign-roles` |
| Role loading | `load_role_manifest` â†’ file-name check â†’ `load_release` â†’ `validate_role_assignment` |
| Consumer access | `ValidatedMasterPool.open/from_validated` â†’ `load_release` + `validate_role_assignment` + validated/established requirement; defensive re-check per ordinary-role iteration |

Validators still not called by production code: `check_derived_population`/`check_derived_membership_unchanged`
(Stage 7), `check_protocol_release_binding`, `check_assignment_against_manifest`, `check_attempt_history`,
`check_single_accepted_generation` (M3/M6), legacy split checks, capture/index/retention validators (M4â€“M6).

## G. Stable M3 consumer interface

`selfcorr.roles.access.ValidatedMasterPool`:

* construction only through `open(release_dir, manifest_path, lifecycle, previous=None)` or `from_validated(bundle,
  manifest, lifecycle, previous=None)`; the direct constructor is refused;
* identity: `release_id`, `manifest_id`, `release_kind`;
* `iter_questions(role)` â€” deterministic canonical-id order; ordinary roles yield only eligible members of
  unprotected groups; `protected_external_evaluation` yields protected groups; `excluded` is not consumable;
* `question(cq_id)`, `roles_of(cq_id)`, `count(role)`;
* `PoolQuestion`: canonical and group ids, roles, exact selected wording text and sha256, selected source record and
  selection rule, all source datasets/records, protection, pool status, reference agreement, bound release/manifest.

**Backend and memory:** `backend = "in_memory_materialized"` â€” the whole release is loaded and validated in memory;
iteration does not reduce memory. The interface only decouples consumers from the representation so a sharded or
indexed backend can replace it later; no storage format, database, index or shard layout was chosen.

Example (offline): `pool = ValidatedMasterPool.open(rel_dir, manifest_path, lifecycle)`;
`for q in pool.iter_questions("training"): q.wording_text, q.canonical_question_id, q.leakage_group_id`.

## H. Scalability and production checkpoint

* **Bounded candidate buffering (C7):** temporary memory per collision group is bounded by the batch size [T]; the
  pair count inside a group of n is still n(nâˆ’1)/2, and every such pair still needs verification â€” bounded insertion
  does not make verification volume scalable. Largest normalized and template group sizes are reported.
* **Unchanged limits (M2 Â§10.3, measured, synthetic):** 431 MB traced allocation and 31.6 MB release output at 14,000
  source records; linear construction/validation after the M2 fix; blocked CPU kNN 205 MB vs 496 MB peak working set at
  30,000Ã—256 random vectors with 11.9 s vs 4.9 s; exact semantic search remains O(NÂ²). Linear extrapolation is not a
  measured production requirement; random-vector benchmarks say nothing about mathematical recall or candidate
  density.
* **Mandatory production deduplication readiness checkpoint (D-185)** â€” required before full-scale scientific
  deduplication, not before offline M3: approved inventory; current revisions/licences; protected sources; empirical
  retrieval recall; approved thresholds; accepted verification methodology; accepted production verifier;
  operational grouping policy; uncertainty and reference-resolution policies; sharded or streamed release
  construction; bounded-memory validation; production-scale access and indexing; evaluation of exact GPU,
  approximate or other candidate strategies with recall validated against reference methods; real-data
  candidate-density profiling; verification volume and cost; pathological-group analysis; trusted authorization.
  Encoded as `global_dedup_execution` requirement `production_readiness_checkpoint`.
* **Profiling methodology (D-186, revises Â§10.5):** combine (1) stratified record sampling for source
  characterization and processing measurements, (2) sampled queries against a larger reference index for candidate
  density (a small induced subgraph undercounts: independent retention with probability p keeps a pair with
  probability pÂ²), (3) known-relationship challenge sets for retrieval recall and verifier validation. Report recall,
  candidate volume, verification volume and quality, group-size distributions, cost and statistical uncertainty
  separately. Sizes, composition, search methods and thresholds are open; nothing was executed. No FAISS/ANN or
  database was installed.

## I. Release and protocol lineage

Canonical-question and leakage-group ids are membership-derived, so a new release with an added equivalent or
leakage-relevant record changes them. M2.1 enforces: role-manifest version chains never change release
(`validate_role_assignment`, M1 frozen check); collection protocols must stay on one release
(`check_protocol_release_binding`, contract-level; **mandatory M3 integration** when creating collection assignments
and accepting generations); unsupported cross-release continuation fails closed. A future migration must establish
canonical-question, membership and leakage-group lineage, accepted-generation and frozen-evaluation continuity,
protection, lifecycle history, merged/split identities and conflicting historical roles (D-183, OPEN).

## J. Test changes and results

* New: `tests/unit/test_m2_1_corrections.py` (35 cases); 8 engine-level cases appended to `tests/unit/test_dedup.py`
  (scientific resume/lower-level entry, identity mismatch, 4 changed-input cases, corrupted shard, operation-label
  bypass); 1 integrated case in `tests/end_to_end/test_m2_integrated_pool.py`.
* Modified (initial-M2 tests that asserted behaviour M2.1 corrects):

| Test | Original assertion | Why | Replacement | Decision |
|---|---|---|---|---|
| `test_dedup.py::test_single_dimension_judge_never_establishes_leakage_irrelevance` | the historical judge's YES merged the Lee paraphrase with GSM8K | an unaccepted YES is historical evidence only | without acceptance nothing merges (pending, YES kept in the log); with `EquivalenceAcceptance` it merges and leakage is `derived_from_equivalence`; NO still leaves leakage unassessed | D-178 |
| `test_dedup.py::test_cli_run_builds_a_validated_master_pool_release` | engine id `â€¦-v1` | engine v2 | asserts the `ENGINE_ID` constant | D-177 |
| `test_m2_master_pool.py::test_malformed_and_partial_verifier_output_is_never_a_decision` | equivalent+irrelevant labelled "malformed" | contradictions are labelled explicitly with both values | "contradictory" + original values | D-178 |
| `test_m2_roles_readiness.py::test_bounded_validation_permission_is_separate_from_its_results` | `require_dedup_operation` passed with a matching authorization | bounded execution refused in M2.1 | gate still ready+authorized under `evaluate_dedup_operation`; execution refused | C3 |
| `test_m2_roles_readiness.py::test_runtime_boundary_rejects_invalid_manifests` | `publish_role_manifest(res, root)` | publication needs its validation context | passes `release=` and `lifecycle=` | C2 |

  Preserved coverage: every original scientific assertion remains (protected precedence, fail-closed verification,
  noncircular gate structure, frozen evaluation). No test was removed.
* Results: Â§J.1 below.

Integrated fixture (corrected, complete variant) [T]: 53 source records (two FIGURE rows added), 48 identity
representatives, 2 records with incomplete task context; candidates exact_normalized 2, identical_text 1,
minhash_datatrove 11, semantic 19; 19 item pairs â†’ 13 verifier requests (5 multi-channel); 44 canonical questions,
41 leakage groups (3 multi-question); eligible 28, excluded 15, quarantined 1; references single 33, verified
agreement 7, none 3, unresolved 1; release complete and validated (`synthetic_fixture`). Roles (seed 5): validated,
lifecycle established; achieved = requested except training 11/12 (shortfall reported); 14 protected groups; the
quarantined prime-count group excluded. Uncertain variant: 2 pending, incomplete. M2.1 negative scenarios all fail at
the public boundary (forged quarantined training, staged copy, changed prepared input, unauthorized scientific
execution with zero verifier calls).

## K. Updated production prerequisites

* Missing empirical validation: retrieval recall, candidate density, verification volume/quality/cost, group-size and
  chaining behaviour, bounded real-data profiling (D-186).
* Missing scientific decisions: thresholds (D-008), verification methodology and rubric, production verifier and its
  acceptance, grouping policy (D-180), representative policy (D-179), uncertainty and reference-resolution policies,
  dataset admission, role sizes/evaluation design (for allocation), cross-release migration (D-183).
* Missing dataset verification: Â§3.4 (revisions, licences incl. MATH-500, availability, gated access, Reasoning Gym
  generators).
* Missing production scalability: sharded/streamed release construction and validation, production access/indexing,
  validated semantic-retrieval strategy (D-185 items 10â€“12).
* Missing trusted authorization: owner-authorization provenance (M8).
* Remaining implementation work: streamed release backend behind `ValidatedMasterPool`; protocol release binding at
  generation time (M3).

## L. Precise M3 starting scope (updated)

* Consume `ValidatedMasterPool` (never `ReleaseBundle` internals) for release identity, role filtering, exact wording
  and provenance; accept only test-namespace configurations until the D-185 checkpoint and scientific authorization.
* Create `CollectionAssignment`s bound to the pool's release and manifest; call `check_assignment_against_manifest`
  and `check_protocol_release_binding` when creating assignments and accepting generations;
  `check_attempt_history`/`check_single_accepted_generation` at the writer boundary.
* Preserve `HFTransformersBackend`, tokenizer loader, prompt rendering, collection store, resume/quarantine and the
  legacy writer's scientific refusal; remaining legacy dependencies are unchanged from Â§22 (`items_from_cleaned`,
  `unassigned_<dataset>` keys, `samples_per_question`, `GenerationTrace` v2, vLLM defaults).
* Readiness: follow the `dedup.readiness` pattern (re-check at execution entry, not only at open).

## M. Changed-file inventory (M2.1 additions to the initial M2 change set)

| Path | Change | Reason | Requirement | Tests |
|---|---|---|---|---|
| `src/selfcorr/dedup/task_context.py` | added | task-defining context | D1 | test_m2_1_corrections, e2e |
| `src/selfcorr/roles/access.py` | added | M3 consumer boundary | Â§21 | test_m2_1_corrections, e2e |
| `src/selfcorr/dedup/engine.py` | modified | execution boundary, prepared inputs, task identity, bounded insertion, D5 lock, release details | C3, C6, C7, D1, D5, D6 | test_dedup, test_m2_1_corrections, e2e |
| `src/selfcorr/dedup/release.py` | modified | staged vs committed, index v2, conflicts | C4, C5 | test_m2_1_corrections |
| `src/selfcorr/dedup/relationships.py` | modified | derived leakage, acceptance, contradictions | D2 | test_m2_1_corrections, test_dedup |
| `src/selfcorr/dedup/master_pool.py` | modified | identity rule, derived provenance, deferred protected-internal, exclusion detail, group structure | D2, D4â€“D6 | test_m2_1_corrections |
| `src/selfcorr/dedup/readiness.py` | modified | bounded validation refused | C3 | readiness tests |
| `src/selfcorr/roles/assignment.py` | modified | eligibility, publication/load boundary, release continuity | C1, C2, C8 | test_m2_1_corrections |
| `src/selfcorr/contracts/pool.py` | modified | `leakage_assessment` + rule | D2 | test_m2_1_corrections |
| `src/selfcorr/contracts/roles.py` | modified | `check_pool_eligibility` | C1 | same |
| `src/selfcorr/contracts/collection.py` | modified (M1 file) | `check_protocol_release_binding` | C8 | same |
| `src/selfcorr/contracts/operation_readiness.py` | modified | D-185 requirement | D7 | readiness tests |
| `src/selfcorr/dedup_cli.py` | modified | strengthened publication call | C2 | CLI test |
| `src/selfcorr/testing/pool_fixtures.py` | modified | FIGURE scenario | D1 | e2e |
| `configs/dedup/global.yaml`, `configs/pool/master_pool.yaml` | modified | batch size, D5 comment, D-185 note | C7, D5, D7 | â€” |
| `tests/unit/test_m2_1_corrections.py` | added | Â§27 | â€” | â€” |
| `tests/unit/test_dedup.py`, `test_m2_master_pool.py`, `test_m2_roles_readiness.py`, `tests/end_to_end/test_m2_integrated_pool.py` | modified | Â§J | â€” | â€” |
| `docs/RESEARCH_DECISIONS.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_ROADMAP.md`, `TESTING_STRATEGY.md`, `DATASET_ADAPTER_GUIDE.md`, `RUNPOD_DEDUP.md`, `REPOSITORY_INVENTORY.md` (regenerated), this report | modified | Â§24â€“25 | â€” | register tests |

## N. Command and resource declaration

Read-only Git (`rev-parse`, `branch --show-current`, `log -1`, `status --short`, `diff --stat`, `diff --cached
--stat`, `diff --check`); pytest runs (baseline, targeted, full); scratch scripts in the session scratch directory
(integrated fixture summary); `scripts/repository_inventory.py --write-markdown`. Downloads, installations, new
environments, GPU, external inference/judges, real data, real-data profiling, storage provisioning: **none**. Git
mutations: **none**. Temporary artifacts: pytest `tmp_path` and scratch directories outside the repository.
Deviations: none.

## O. Final recommendation

**GO** (M2.1, offline infrastructure level). All eight approved decisions are recorded and implemented or
documented; all eight review findings are corrected at the actual runtime boundaries (C6 and C8 were partly covered
by existing checks, now completed); three additional defects were found and fixed; the complete safe offline suite
passes. This establishes corrected offline master-pool infrastructure ready for owner review and possible M2
acceptance. It does not establish production deduplication readiness (D-185 checkpoint open, Â§K), does not authorize
M3, and M3 has not been started. This supersedes the CONDITIONAL GO of Â§25: its conditions (1) and (2) are now
recorded owner decisions (D-179â€“D-182, D-185) and (3) remains for owner review together with the M2.1 contract
additions (`leakage_assessment`, `check_pool_eligibility`, `check_protocol_release_binding`).

### J.1 Final offline regression results

| Item | Value |
|---|---|
| Command | `.venv\Scripts\python.exe -m pytest -q -ra -p no:cacheprovider` (network/browser deselected by `addopts`; sockets blocked by `tests/conftest.py`) |
| Starting baseline | 860 passed, 1 skipped, 21 deselected, 0 failed, exit 0 (114.0 s) |
| Final run 1 [T] | **904 passed**, 0 failed, 1 skipped, 21 deselected, 0 xfail, 0 xpass, exit 0, 121.35 s |
| Final run 2 [T] | **904 passed**, 0 failed, 1 skipped, 21 deselected, 0 xfail, 0 xpass, exit 0, 125.22 s |
| Reconciliation | 860 + 35 (`test_m2_1_corrections.py`) + 8 (`test_dedup.py`) + 1 (integrated) = 904 |
| Modified existing tests | 5 (§J table); removed: none |
| Skipped | 1 (Reasoning Gym, pycosat not installable on Windows) |
| Warnings | none reported |

## P. Final review: immutable validated consumer (2026-12-05)

**Mutability finding [T].** Contract records derive from `ContractModel` with `ConfigDict(frozen=True)`: attribute
assignment is refused, but list-valued fields (`RoleAssignment.roles`, `canonical_question_ids`,
`CanonicalQuestion.members`, `SourceMembership.domain`, `status_reasons`) are ordinary lists that can be mutated in
place, and `ReleaseBundle` is a plain dataclass. The M2.1 `ValidatedMasterPool` kept the caller's bundle and manifest
and built `PoolQuestion` views lazily from them, so mutating the supplied objects after validation changed what the
consumer served (e.g. a natural-final-evaluation question appearing under training). Confirmed by running the new
tests against the previous `access.py`: 3 of them failed.

**Minimal correction.** `from_validated` now (1) re-parses an isolated snapshot of the bundle and manifest
(`model_validate_json(model_dump_json())`, deep copies of diagnostics/log), (2) validates *that snapshot* through the
unchanged boundary, (3) builds every frozen, tuple-valued `PoolQuestion` view and the role→ids index once, with the
ordinary-role eligibility/protection check applied at build time, and (4) retains only those views, identity strings
and a copy of the report — no contract record. Public methods, identities, deterministic order, exact wording,
provenance, eligibility, protected restrictions, compatible training/reservoir overlap and the documented in-memory
backend are unchanged; a future sharded backend can produce the same views.

**New tests** (`tests/unit/test_m2_1_corrections.py`): `test_contract_records_are_frozen_but_their_lists_are_mutable`,
`test_mutating_the_supplied_manifest_cannot_change_consumer_access` (final-evaluation questions cannot reach training),
`test_mutating_the_supplied_release_records_cannot_change_the_established_view`,
`test_consumer_retains_no_mutable_contract_records`; existing access, lookup and integrated tests pass unchanged.

**Remaining production limitations (tracked under the D-185 checkpoint).**
* Task-defining context: the adapter-aware, pattern-based classifier is acceptable offline; before dataset admission
  the upstream schema and adapter must be verified to preserve all task-defining information. The absence of a
  recognized missing-context phrase is not proof of completeness. The classifier was not expanded.
* Intermediate integrity: prepared-source identity, shard contents before collection and embedding parts on resume
  are verified; production resumability must additionally establish the completeness and integrity of the
  authoritative collected and intermediate database state (`work.sqlite`). Not implemented here.

**Changed files:** `src/selfcorr/roles/access.py`, `tests/unit/test_m2_1_corrections.py`,
`docs/M2_MASTER_DISCOVERY_POOL_AND_DEDUP_REPORT.md`, `docs/RESEARCH_DECISIONS.md` (notes on D-177, D-185),
`docs/IMPLEMENTATION_ROADMAP.md`, `docs/REPOSITORY_INVENTORY.md` (regenerated).

**Final offline results:** see P.1.

### P.1 Results

`.venv\Scripts\python.exe -m pytest -q -ra -p no:cacheprovider` [T]: targeted `test_m2_1_corrections.py` 39 passed; full suite **908 passed, 0 failed, 1 skipped, 21 deselected**, exit 0, 113.05 s, no warnings (904 + 4 new). Branch `activations`, HEAD `41dc4b0`, nothing staged or committed. M3 not started.
