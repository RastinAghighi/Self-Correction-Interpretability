# M1 — Research Decision Register and Shared Data Contracts

| Item | Value |
|---|---|
| Checkpoint | M1 (decision register, shared contracts, inactive configuration schemas, contract-level validation) |
| Date | 2026-12-05 |
| Branch / starting commit | `activations` / `5a27751207c234913533acb22b1a3d4945c08503` ("audit infrastructure before stage 6") |
| Baseline (before any change) | 685 passed, 1 skipped, 21 deselected, 0 failed, exit 0 |
| Final offline suite | **760 passed, 1 skipped, 21 deselected, 0 failed**, exit 0 (685 baseline + 75 new; two full runs) |
| Outcome | **GO** (§21) — contracts and register ready for owner review; no runtime migration, no scientific readiness |
| Git | nothing staged, committed or pushed; all changes are working-tree changes for the owner to review |

Evidence labels: **[V]** verified in code or by reading files; **[T]** established by executing tests in this
checkpoint; **[C]** contract-level guarantee (a validator rejects the violation); **[R]** requires future runtime
integration; **[U]** assumption not verified here.

---

## 1. Executive summary

M1 records the approved methodology and builds the shared, versioned contracts of the target architecture without
touching its runtime.

* **Decision register** (`docs/RESEARCH_DECISIONS.md`): new statuses `SUPERSEDED` and `PARTIALLY_SUPERSEDED`;
  8 decisions superseded and 6 partially superseded with historical wording, identity and status preserved and
  explicit replacement references; 25 consequential entries annotated; 29 new entries D-132..D-160 covering
  Batches A-H, Q1-Q5 (Q4 verbatim), the M0-M8 order, the M1 safeguards, provisional parameters and deferred
  directions; a traceability table maps every batch and clarification to active entries. D-042 stays unassigned.
* **Contracts** (10 new modules, 16 new registered record types, all additive): canonical questions, source
  memberships, reference sets, relationship evidence, leakage groups, dedup release manifests, research-role
  manifests, collection assignments, generation attempts, the revised `ReasoningTrace` with a provenance-preserving
  adapter for historical `GenerationTrace` records, capture policies/manifests with policy-relative completeness,
  activation index and blocks, eligibility assessments, intervention capture contexts, multi-role retention,
  computational measurements, and an operation-specific readiness registry with evidence and authorization records.
  Cross-record validators implement every invariant that one record cannot establish.
* **Configuration**: inactive draft target configurations (`configs/pool/`, `configs/collection/targets.yaml`) with
  schemas that keep every provisional value unset and reject drafts or incomplete approved configurations. The
  seven-slot legacy configuration is untouched and still loads with an unchanged config digest.
* **One runtime safeguard** (documented, tested): the legacy generation writer refuses scientific-namespace runs,
  because it would produce traces without attempt provenance and without simultaneous original-activation capture,
  which can never be recovered (D-158). Test-namespace behaviour is unchanged.
* **Tests**: 75 new contract tests in 5 files; no existing test was modified or removed.

Important limitations: contracts and validators are not called by any runtime path yet ([R], M2-M8); the
`GenerationTrace` v2 writer is unchanged by design; nothing establishes scientific readiness.

M2 appears ready for owner authorization (§18).

## 2. Starting repository state

| Item | Value |
|---|---|
| Repository root | `C:\Dev\Self-Correction-Interpretability` (remote `origin` = `RastinAghighi/Self-Correction-Interpretability`) |
| Branch | `activations` (matches the requirement) |
| HEAD | `5a27751` = `origin/activations`; parent `b531ae4` |
| Working tree | clean; nothing staged |
| Environment | Windows 11, CPython 3.12.10 in the project `.venv`; torch 2.14.0+cpu, transformers 5.20.2, pydantic 2.14.3; Git `core.autocrlf=true` |
| Baseline command | `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 .venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider` |
| Baseline result [T] | **685 passed, 1 skipped, 21 deselected, 0 failed**, exit 0, 118 s; skip = Reasoning Gym (pycosat not installable); identical to M0 |

## 3. Decision register changes

### 3.1 Statuses

`SUPERSEDED` (replaced; wording kept, no longer governs) and `PARTIALLY_SUPERSEDED` (named clauses replaced;
"Remains in force" lists what still governs) were added to the existing status table. Superseded rows keep their
decision text and record `(historical status: …)`, so a past status is never confused with current approval.

### 3.2 Superseded decisions

| ID | Historical status | New status | Replacement | Remains in force |
|---|---|---|---|---|
| D-001 | **OPEN** (never LOCKED) | SUPERSEDED | D-133 | — |
| D-004 | LOCKED | SUPERSEDED | D-139 | — |
| D-005 | LOCKED | SUPERSEDED | D-139, D-150 | — |
| D-006 | LOCKED | PARTIALLY_SUPERSEDED | D-138 | group-disjoint isolation; no label fabrication |
| D-043 | SELECTED_PENDING_VALIDATION | PARTIALLY_SUPERSEDED | D-143 | one pinned torch/transformers stack; torch-free CPU test env |
| D-047 | LOCKED | SUPERSEDED | D-142 | — |
| D-050 | SELECTED (scope) | PARTIALLY_SUPERSEDED | D-152 | custom SAE research in scope; layer choice after residual analysis |
| D-066 | LOCKED (alternative) | SUPERSEDED | D-139 | — |
| D-067 | PROVISIONAL | SUPERSEDED | D-139, D-159 | — |
| D-068 | PROVISIONAL | PARTIALLY_SUPERSEDED | D-133, D-138 | exact normalization, MinHash/BGE-M3 retrieval, verifier-decided candidates, no auto-accept, protected precedence |
| D-074 | SELECTED (scope) | PARTIALLY_SUPERSEDED | D-150 | the five tasks P1-P5 over all 32 layers |
| D-083 | LOCKED (requirement) | SUPERSEDED | D-150 | — |
| D-091 | **OPEN** | SUPERSEDED | D-141 | — |
| D-093 | LOCKED (architecture) | PARTIALLY_SUPERSEDED | D-143, D-144 | interventions in-process on the HF model with forward hooks |

Difference from the M0 matrix: M0 placed D-043 in Category II; its vLLM clause is substantively replaced by Q1, so it
is recorded as partially superseded (the CPU-environment clause remains). Every replacement is an active (non-
superseded) entry; there are no chains or cycles (tested).

### 3.3 Consequential updates (M1 notes appended, wording preserved)

D-008, D-009, D-020, D-021, D-022, D-028, D-032, D-033, D-039, D-040, D-041, D-048, D-049, D-056, D-069, D-079,
D-090, D-092, D-096 (its "seven experiments and D-005 quotas unchanged" clause is superseded by D-139), D-099,
D-108, D-119, D-129, D-130, D-131.

### 3.4 New entries

| ID | Content | Status | Origin |
|---|---|---|---|
| D-132 | governance: A-H/Q1-Q5 precedence | LOCKED | S |
| D-133 | master discovery pool | LOCKED | S |
| D-134 | identity layers | LOCKED | S/E |
| D-135 | leakage relevance (Q4 verbatim), separate from equivalence | LOCKED | S |
| D-136 | reference provenance, disagreement, quarantine | LOCKED (principle) | S |
| D-137 | Q5: separate dedup release and role assignment manifests | LOCKED | S |
| D-138 | research roles, compatibility, frozen evaluation, no 80/10/10 | LOCKED; sizes OPEN | S/E |
| D-139 | ~140K planning target, ~50/50 | LOCKED (principles) | S |
| D-140 | predetermined order; adaptive stopping without test performance | LOCKED (principle) | S |
| D-141 | one accepted generation; technical retries | LOCKED | S |
| D-142 | ~2K pilot | LOCKED (scope) | S |
| D-143 | Q1: HF/PyTorch exclusive for subject model; judges backend-independent | LOCKED | S |
| D-144 | original-generation capture; replay optional | LOCKED | S |
| D-145 | extraction coordinates; three candidate position policies | LOCKED (principles) | S |
| D-146 | Q2: post-termination and padding exclusion | LOCKED | S |
| D-147 | Q3: prefix-only causal boundaries | LOCKED (principle) | S |
| D-148 | storage principles; candidates only | LOCKED (principles) | S |
| D-149 | multi-role retention; explicit deletion authorization | LOCKED | S/E |
| D-150 | 160 base pooled classifiers | LOCKED | S |
| D-151 | downstream compatibility | LOCKED | S |
| D-152 | SAEs by the project owner | LOCKED (ownership) | S |
| D-153 | five validation levels; operation-specific gates | LOCKED | S |
| D-154 | M0-M8 order | LOCKED | S (process) |
| D-155 | the eight M1 contractual safeguards | LOCKED | E (owner-specified) |
| D-156 | Batches A-D affirmed unchanged | LOCKED | S |
| D-157 | computational measurement | LOCKED (mechanism) | S/E |
| D-158 | legacy/transitional/target states; legacy writer scientific refusal | LOCKED | E |
| D-159 | deferred research directions | DEFERRED | S |
| D-160 | provisional parameters (all unset) | OPEN | S |

### 3.5 Mapping of A-H and Q1-Q5

| Item | Entries |
|---|---|
| A taxonomy | D-095, D-156 |
| B populations and P1-P5 | D-096..D-098, D-150, D-156 |
| C evidence and alignment | D-100, D-101, D-108, D-156 |
| D human validation and judges | D-104, D-105, D-115, D-116, D-120, D-123, D-127, D-128, D-156 |
| E extraction | D-145, D-147 |
| F original capture | D-144, D-141 |
| G storage | D-148, D-149, D-157 |
| H downstream | D-151, D-152, D-153 |
| Q1 / Q2 / Q3 / Q4 / Q5 | D-143 / D-146 / D-147 / D-135 / D-137 |

### 3.6 Provisional parameters

D-160 lists every value that stays unset; the same list is encoded as `null` fields in
`configs/collection/targets.yaml` (`provisional`), `configs/pool/research_roles.yaml` (`allocation`) and
`configs/pool/master_pool.yaml` (`dedup`). One new open question is recorded: whether annotation lifecycle roles may
coexist with research roles (§17).

## 4. Architecture documentation changes

`docs/ARCHITECTURE.md` gained an "Architecture states (M1)" section placed before the historical content:

* **Legacy** — a table of every slot-based component (slots, quotas, dedup allocation, slot completeness,
  vLLM-default profiles, legacy writer, replay-dependent eligibility, Stage 5C gates, slot-keyed run gates) with the
  checkpoint that replaces it; operational for development and regression only.
* **Target** — an identity/flow diagram from source records to activation index, with the module list.
* **Transitional** — operational, preserved, historical-compatibility, contract-only, not implemented and
  scientifically blocked components, plus the remaining atomic changes.

`docs/IMPLEMENTATION_ROADMAP.md` now starts with the M0-M8 table (historical stage table kept below);
`docs/TESTING_STRATEGY.md` lists the M1 suites. The M0 report is unchanged (historical evidence).

## 5. New and revised contracts

All records use the existing machinery: `Record`/`ContractModel` (immutable, unknown fields rejected),
`register_record`, `load_record` (version dispatch and migrations), `RecordProvenance` (namespace rules: synthetic
records only in `test`; scientific records need a clean commit and config digest), `storage.ids.artifact_id`
(deterministic SHA-256 identifiers; 18 new kinds added to `ID_PREFIXES`). No new dependency.

| File | Record (schema, v) | Purpose | Key validation rules |
|---|---|---|---|
| `contracts/positions.py` | `PositionSet` (nested) | canonical half-open position ranges | sorted, disjoint, non-adjacent; set algebra; one canonical form |
| `contracts/pool.py` | `CanonicalQuestion` (`canonical_question` 1) with `SourceMembership`, `CanonicalWording`, `ReferenceAnswerSet` | equivalence identity with all memberships | id derived from sorted member source records; wording from a member, versioned; multi-member needs equivalence evidence; `protected_overlap` derived; protected never eligible; quarantined references never eligible |
| | `QuestionRelationship` (`question_relationship` 1) | pairwise evidence | equivalence and leakage relevance separate; candidates carry no verdict and no verification; verified/uncertain need verification; equivalent ⇒ leakage-relevant; basis only from the Q4 definition (no similarity basis) |
| | `LeakageGroup` (`leakage_group` 1) | allocation constraint | id derived from members; multi-member needs justification; protected flag ⇔ protected sources |
| | `DedupReleaseManifest` (`dedup_release_manifest` 1) | release population | content-derived id; test namespace ⇒ infrastructure_test; complete ⇒ no blockers, complete protected screening, protected sources included, no unresolved records |
| | validators | `check_canonical_question_evidence`, `check_leakage_group`, `check_dedup_release` | verified-edge connectivity; digests; one group per question |
| `contracts/roles.py` | `RoleAssignmentManifest` (`role_assignment_manifest` 1) with `RoleAssignment`, `AllocationPolicyRef` | versioned role assignment referencing one release | per-group roles; only training + natural reservoir compatible; protected only in protected evaluation; outcome-blind; content-derived id; frozen digest; version chaining |
| | validators | `check_manifest_against_release`, `check_frozen_assignments_preserved`, `check_role_isolation` | release reference, coverage, no split groups, scientific manifest needs complete scientific release, frozen preservation |
| `contracts/collection.py` | `CollectionAssignment` (`collection_assignment` 1); `GenerationAttempt` (`generation_attempt` 1) | collection decision; individual executions | derived ids; adaptive rounds only for training roles; no vLLM subject backend; retries only with objective technical reasons (outcome-dependent reasons rejected by name); failed attempts carry failure; acceptance separate and only for completed attempts; capture plan declared with its digest |
| | validators | `check_attempt_history`, `check_single_accepted_generation`, `check_assignment_against_manifest` | contiguous history, retries only after technical failure, ≤1 accepted per question and protocol |
| `contracts/reasoning_trace.py` | `ReasoningTrace` (`reasoning_trace` 1) | revised trace (additive) | revised traces bound to question/assignment/attempt, id derived from the attempt, HF only, natural scientific traces must have captured activations; migrated traces keep their historical id, carry legacy context, cannot claim binding or capture; emitted vs processed accounting with terminal-token state; exactly one standard view, extended views continue it |
| | adapter / helpers | `from_legacy_generation_trace`, `primary_corpus_blockers`, `require_scientific_binding` | deterministic; unknown stays unknown; explicit failure for new operations |
| `contracts/capture.py` | `CaptureManifest` (`capture_manifest` 1) with `PositionPolicy`, `LayerCoverage`, `ExecutionExclusion`; `ActivationIndex` (`activation_index` 1) with `ActivationBlock`, `ShardRef`, `StoredEncoding`; `ScientificEligibilityAssessment` (`scientific_eligibility_assessment` 1); `ActivationCoordinate` | capture facts, storage facts, eligibility facts, coordinate identity | §8; origin/capture-point consistency; observed dtype for originals; plan digest; recomputed expected set for deterministic policies; every expected position captured or failed; exclusions disjoint from expected; native-bit storage for originals; non-overlapping blocks |
| | validators | `check_manifest_against_attempt/_trace/_model/_context`, `check_index_against_manifest`, `check_no_duplicate_coordinates`, `resolve_training_positions`, `completeness`, `activation_status` | |
| `contracts/intervention.py` | `InterventionCaptureContext` (`intervention_capture_context` 1) | ordered operations and capture points | natural ⇔ no operations; contiguous application order; capture points reference operations; `prior_operations` |
| `contracts/retention.py` | `RetentionRecord` (`retention_record` 1) | multi-role retention | §9 |
| `contracts/compute.py` | `ComputeMeasurement` (`compute_measurement` 1) | one metric | unknown ⇔ no value (never zero); units per metric; measured durations need a timing method; estimates need a basis; money via the existing `CostEntry` |
| `contracts/operation_readiness.py` | `GateEvidence` (`gate_evidence` 1), `ExecutionAuthorization` (`execution_authorization` 1); `OPERATION_GATES`, `INFRASTRUCTURE_STATUS`, `evaluate_operation` | operation-specific readiness | §10 |
| `contracts/trace.py` (revised) | `GenerationTrace` v2 unchanged | legacy writer contract | generic consistency checks moved into `check_generation_consistency` (same rules, same order, shared with `ReasoningTrace`); docstring notes the M1 status |

Consolidations relative to the requested names: `ActivationBlock` is nested in `ActivationIndex` (blocks are only
meaningful inside an index); the capture-policy specification is `PositionPolicy`, whose `purpose` distinguishes
physical capture from training selection; "verified relationship evidence" is `QuestionRelationship` plus
`VerificationEvidence`; "accepted scientific attempt identity" is `GenerationAttempt.acceptance`; "collection-round
identity" is `CollectionRound` inside `CollectionAssignment`; "retention review / release authorization / archive
evidence / decision provenance" are `RetentionDecision` and `BackupEvidence` inside `RetentionRecord`. Every
requirement remains represented (§14).

## 6. Identity and provenance model

```
prob_ (source record) ──verified equivalence (qrel_)──► cq_ (canonical question) ──member of──► lgrp_ (leakage group)
                                                         │                                          │
                                                         └─────────────── population of ─────────► drel_ (release)
rolemf_ (role manifest, versioned) ── references exactly one drel_; assigns roles per lgrp_
coll_ (collection assignment) = f(protocol, cq_, rolemf_, round)       one accepted attempt per (protocol, cq_)
att_ (attempt) = f(coll_, attempt number)                               failed attempts kept; retries declared
rtrace_ (trace) = f(att_)                                               historical traces keep trace_ ids
cap_ (capture manifest) = f(trace, attempt, origin, capture point, context, operation, plan digest)
aidx_ (activation index) = f(cap_, block ids); acoord_ coordinate = f(cap_, layer, logical position, …)
ret_ (retention) = f(artifact, record version)
```

Identifiers depend on content and logical identity only, never on storage locations. Source records, canonical
questions and leakage groups use different identifier kinds, so they cannot be confused; a canonical question is
never derived from a single dataset row or from ownership. Storage references (`ShardRef.provider_ref`) are
locators, not provenance.

## 7. Historical migration strategy

* **Supported versions**: `GenerationTrace` v1 (migrated to v2 by the existing loader) and v2. Both stay readable
  unchanged; the active writer still writes v2 (verified by the unchanged generation tests).
* **Why additive**: bumping `GenerationTrace` to v3 would change what the active writer persists and the trace-id
  semantics (retries currently share a trace id). M0 §17.9 classifies the writer switch as an atomic M3 change,
  so M1 adds `ReasoningTrace` and an explicit adapter instead.
* **Adapter** `from_legacy_generation_trace`: deterministic (tested byte-identical JSON); preserves trace id,
  token ids, text, model/tokenizer/prompt/sampling/execution provenance and record provenance; puts
  experiment id, dataset, split and duplicate group into `legacy_context` (history, not a role assignment);
  marks binding, generation kind, processed-token accounting, terminal-token state and activation capture as
  unknown. The single standard view is the stored generation, which the record itself establishes.
* **Safeguards** [C][T]: a migrated trace cannot be given a binding or a capture claim (validator); its
  `primary_corpus_blockers` are non-empty; `require_scientific_binding` fails explicitly; capture manifests with
  `original_generation` origin are rejected against migrated traces (`check_manifest_against_trace`).
* `ActivationRecord` v1 (never produced) stays registered as a historical placeholder; it is not migrated.

## 8. Activation completeness model

For a trace with prompt length `P`, `G` emitted generated tokens and `Gp` processed generated tokens (logical
full-sequence coordinates):

| Set | Definition | Contract |
|---|---|---|
| processed | `[0, P + Gp)` | `CaptureManifest.prompt_token_count/processed_generated_tokens` |
| emitted but unprocessed | `[P + Gp, P + G)` | mandatory `ExecutionExclusion(emitted_not_processed)` with exactly these positions |
| capture-policy scope | generated or prompt+generated processed positions | `PositionPolicy.scope` |
| expected (selected) | policy selection inside the scope; recomputed for deterministic policies, declared with a selection record for detector/list policies | `expected_positions`, `expected_layers` |
| captured | per layer | `LayerCoverage.captured` ⊆ expected |
| unexpectedly missing | expected − captured; each with a declared failure reason | `LayerCoverage.failures`; captured ∪ failures = expected |
| intentionally excluded | post-termination inactive-row forwards, padding (no logical position), other documented | `ExecutionExclusion` with physical computation counts; disjoint from expected |
| not selected | processed − expected | implicit; never "missing" |
| scientifically eligible | decided after annotation | `ScientificEligibilityAssessment` (absent = unknown) |
| training selection | a separate `PositionPolicy(purpose="training_selection")` resolved against the capture | `resolve_training_positions` → available / not selected by capture policy / unexpectedly missing / not processed |

The expected set cannot be reduced after a failure: deterministic policies are recomputed by the validator, and the
policy, layers and model dimensions are fixed by `capture_plan_sha256`, which the attempt records before execution
(`check_manifest_against_attempt`). For detector-declared policies the manifest must reference the selection record;
a cross-check against that record is runtime work (M4/M6) [R].

Capture completeness, storage integrity (`ActivationIndex.integrity`), publication (`ActivationIndex.publication`),
origin and eligibility are separate fields in separate records; `activation_status` reports them side by side and
there is no combined validity flag.

Examples (all tested [T]):

* **Every token**: 99 processed generated tokens, 4 layers → 396 expected coordinates, all captured → complete;
  the 100th emitted token is the recorded `emitted_not_processed` exclusion.
* **Fixed interval** (interval 20, offset 19, 100 processed tokens): expected generated positions 19, 39, 59, 79, 99
  → complete at 5/5 per layer; the other 95 positions are *not selected*. If 59 fails at layer 2: layer 2 = 4/5,
  other layers 5/5, aggregate 19/20, status `incomplete`.
* **Terminal token**: 2,000 emitted, 1,999 processed → expected 1,999 positions per layer; complete when all are
  captured; omitting the terminal exclusion is rejected; adding the terminal position to the expected set is
  rejected.
* **Empty expected set**: status `not_applicable`, aggregate `None` (never 100 %).

## 9. Retention and authorization model

`RetentionRecord` lists `RetentionRequirement`s (purpose vocabulary is extensible, e.g. `probe_training:P1`,
`temporal_context`, `sae_training`, `future:<label>`), each `active`, `satisfied` or `withdrawn` with closing
evidence. Derived states: `active_requirements`, `eligible_for_review` (no active requirement — permits a review
only), `current_decision`, `release_authorized`, `deleted`. Decisions (`retain`, `archive`, `release_authorized`)
carry identity, time, policy id and version, rationale and backup evidence. Rules [C]: release cannot be authorized
while any requirement is active at decision time; original activations always require verified backup or archive
evidence whose checksum matches the artifact; replay capability and stored token ids are rejected as backups;
archive decisions need verified archive evidence; a `DeletionOutcome` requires the latest decision to be the
release authorization it cites; history is append-only across versions (`check_retention_history`). The worked
example (P1, P3, temporal, SAE) is a test.

## 10. Readiness safeguards

* `OPERATION_GATES` defines 16 operations (the 15 requested plus execution-configuration validation, level 3) with
  their own prerequisites and typed requirements. Later research never blocks earlier operations (tested:
  no operation before SAE training depends on steering or SAE training).
* `evaluate_operation` counts evidence only if it matches operation, requirement, infrastructure track and the
  context binding (config digest, model, tokenizer, release); scientific requirements reject test-namespace or
  synthetic evidence; requirements with thresholds fail while any threshold is unset; `GateEvidence` cannot pass
  against an unset threshold; scientific readiness and execution authorization are separate outputs; the offline
  operation is `engineering_validated` only and cannot be authorized.
* Legacy track: never scientifically ready; legacy evidence never satisfies the target track.
  `INFRASTRUCTURE_STATUS` lists every component as legacy-operational, contract-only or not implemented.
* Runtime enforcement deferred [R]: wiring into dedup release and role assignment (M2), pretrained validation and
  generation/capture (M3/M4), corpus release and annotation (M6), audit (M8). The Stage 5C annotation readiness
  report is unchanged.
* Runtime safeguard implemented in M1: `generation.collection.collect` raises `SafetyGateError` for the scientific
  namespace (after the existing backend, synthetic and context checks, before any file is written). Necessity:
  existing pilot/full gates block only while experiment slots are unassigned; assigning a slot would re-open a path
  that produces scientific traces without attempt provenance and without capture, losing irreplaceable original
  activations. Test: `test_existing_generation_writer_still_writes_v2_and_refuses_scientific_runs`.
* Considered and not added: a blocker in the legacy dedup `release_status` (its outputs are recomputable and an
  existing test asserts that a fully verified legacy run is final; the new `DedupReleaseManifest` is a distinct
  record type that a legacy cleaned manifest cannot satisfy).

## 11. Configuration changes

| File | Kind | Content |
|---|---|---|
| `src/selfcorr/config/target_schema.py` | new schema module | `MasterPoolConfig`, `ResearchRolesConfig`, `CollectionTargetsConfig`; `load_target_configs`, `missing_required`, `require_executable`, `check_planning_against_model` |
| `configs/pool/master_pool.yaml` | draft, inactive | 8 candidate sources, 4 resources pending inventory review, relationship definition version, locked protected precedence, dedup parameters null |
| `configs/pool/research_roles.yaml` | draft, inactive | role vocabulary, the one compatible pair, frozen roles, lifecycle relationship, `historical_split_ratios_approved: false`, allocation and sizes null |
| `configs/collection/targets.yaml` | draft, inactive | planning (140,000 estimate, 0.5 positive fraction, P1-P5, 160 base classifiers, ~2,000 pilot, one accepted generation, three candidate position policies), 37 provisional values null, experimental candidates (intervals, context lengths, storage benchmarks) |

Validation: statuses draft/test/approved; active only if approved; schemas pin approved semantics (compatible pairs,
frozen roles, five tasks, three candidate policies, one accepted generation, no admitted sources in drafts);
`require_executable` rejects drafts, test configurations outside the test namespace, approved configurations with
missing required values, and inactive configurations. `Registry.load` ignores the new directories; the legacy
registry digest is unchanged (tested). No test-only values were needed in these files.

## 12. Test additions and changes

| File | Tests | Requirements covered | Negative cases (examples) | Future runtime validation |
|---|---|---|---|---|
| `tests/unit/test_m1_pool_roles.py` | 21 | §23.3, §23.4 | single-member wording mismatch, multi-member without evidence, candidate/leakage-only evidence as equivalence, similarity basis, candidate with verdict, unresolved references not quarantined, declared protection, test release as scientific, digest mismatch, incompatible roles, protected training, outcome-dependent selection, split groups, wrong release, tampered ids, frozen reassignment, scientific manifest on a test release | M2 engine and allocator call these validators |
| `tests/unit/test_m1_collection_trace.py` | 12 | §23.5, safeguard 1 and 5 | adaptive final-evaluation round, vLLM policy, missing retry declaration, outcome-dependent reasons, dropped failed attempt, resampling after completion, mismatched retry reason, duplicate acceptance, fabricated binding/capture on migrated traces, uncaptured scientific natural trace | M3 writer migration and retry execution |
| `tests/unit/test_m1_capture.py` | 22 | §23.6 cases 1-20, position sets, intervention contexts | as listed in §23.6 | M4 hooks and fault injection; M5 storage round trips |
| `tests/unit/test_m1_retention_readiness.py` | 11 | §23.7, §23.8, compute | release while active, release without/with replay evidence, checksum mismatch, archive without evidence, deletion without authorization, history rewrite, zero for unknown, missing timing method, synthetic evidence, mismatched model/config, legacy track, unset thresholds | M6 retention controller; gate wiring M2-M8 |
| `tests/unit/test_m1_register_and_configs.py` | 9 | §8.3, §21 | malformed superseded statuses, dangling/chained replacements, missing traceability, gates citing superseded decisions, admitted sources in drafts, wrong compatible pairs, approved-but-incomplete, active drafts | — |

Existing tests: **none modified, none removed.** `contracts/trace.py` was refactored (shared consistency function);
the 59 contract tests and 28 generation tests pass unchanged. Support module: `src/selfcorr/testing/target_builders.py`
(synthetic builders; no `model_construct`, consistent with the hygiene rule).

## 13. Final regression results

| Item | Value |
|---|---|
| Command | `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 .venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider` |
| Environment | as §2 |
| Result [T] (final run) | **760 passed**, 0 failed, **1 skipped** (Reasoning Gym: pycosat not installable on Windows), **21 deselected**, 0 xfail, 0 xpass, exit code 0, 311.6 s, no warnings summary |
| Earlier full run [T] | identical counts, exit 0, 275.5 s |
| Runtime note | slower than the 118 s baseline of this morning. The new contract modules add about 0.3 s to `import selfcorr.contracts` per process (measured with `-X importtime`), which only matters for the subprocess CLI tests. The rest is machine load during the runs: unchanged legacy tests slowed 4-10x (e.g. the dedup preparation fixture 12.7 s in M0, 54.7 s now), the processor reported 41 % load from other applications, and a 10M-iteration pure-Python loop took 3.4 s. Timings are therefore not comparable across these runs; counts are. |
| Excluded | 21 deselected (20 `network`, 1 `browser`) by `pyproject.toml` addopts; not executed (downloads, local browser) |
| Repository scans | `tests/unit/test_repository_inventory.py` and `test_repo_hygiene.py` pass with the new untracked files present |

## 14. Invariant coverage matrix

"Contract" = enforced by a validator now [C]; "Runtime" = later integration point [R].

| Invariant | Contract / validator | Test | Runtime enforcement |
|---|---|---|---|
| Source record ≠ canonical question identity | id kinds `prob_`/`cq_`; derived `canonical_question_id` | pool_roles: equivalent records | M2 export |
| Canonical ≠ leakage-group identity | `cq_`/`lgrp_`, separate derivations | pool_roles: distinct questions share group | M2 grouping |
| Assignment ≠ attempt ≠ trace identity | `coll_`/`att_`/`rtrace_` derivations | collection_trace: distinct ids | M3 writer |
| Activation identity has logical coordinates and capture provenance | `ActivationCoordinate.coordinate_id` | capture case 10 | M4/M7 |
| Deterministic ids, no storage dependence | `artifact_id` payloads | all id tests | — |
| No fabricated original provenance | `ReasoningTrace` legacy rules; `check_manifest_against_trace` | collection_trace migration; capture case 18 | M3/M4 |
| Unknown stays unknown | adapter | collection_trace | — |
| Reconstructed ≠ original | origin/capture-point rules | capture case 18 | M4/M5 |
| Model/tokenizer/config provenance | pins in scientific namespace; `check_manifest_against_model` | capture case 9 | M3/M4 |
| Evidence ≠ retrieval score | `QuestionRelationship` candidate rules | pool_roles | M2 |
| Protected never in training | `RoleAssignment` | pool_roles | M2 allocator |
| Incompatible roles group-disjoint | `RoleAssignment`, `check_role_isolation`, `check_manifest_against_release` | pool_roles | M2 |
| Frozen evaluation not reassigned | `check_frozen_assignments_preserved`; adaptive rule in `CollectionAssignment` | pool_roles; collection_trace | M2/M6 |
| Compatible training roles share artifacts | `COMPATIBLE_ROLE_PAIRS` | pool_roles | M6 |
| Natural selection outcome-blind | `RoleAssignment.selection_basis` | pool_roles | M2 |
| Test namespace never scientific | `RecordProvenance`; release/manifest/readiness rules | pool_roles; readiness | M2-M8 |
| Completeness relative to policy | `CaptureManifest` coverage rules, `completeness` | capture 1-3, 20 | M4 |
| Exclusions ≠ missing | `ExecutionExclusion`, failures | capture 6-8 | M4 |
| Emitted-but-unprocessed explicit | mandatory exclusion; trace terminal state | capture 6; collection_trace | M4/M6 |
| Post-termination and padding excluded | exclusion rules; captured ⊆ expected | capture 7-8 | M4 |
| Valid layers and positions | plan and coverage rules; `activation_coordinate` | capture 9-10 | M4 |
| No duplicate coordinates | index block overlap; `check_no_duplicate_coordinates` | capture 11 | M5 |
| Native dtype preserved | observed dtype; `StoredEncoding`; index rule | capture 19 | M5 bitwise round trip |
| Completeness / integrity / publication / eligibility independent | separate records, `activation_status` | capture 14-17 | M5/M6 |
| Multiple retention requirements | `RetentionRecord` | retention | M6 |
| No automatic deletion; authorization ≠ execution | decision and outcome rules | retention | M6 |
| Replay ≠ backup | backup evidence rules | retention | M6 |
| Offline ≠ production readiness | `evaluate_operation` | readiness | M2-M8 |
| Legacy and incomplete infrastructure not authorized | legacy track rule; `INFRASTRUCTURE_STATUS`; legacy writer guard | readiness; collection_trace | M2/M3 |
| Evidence matches operation and configuration | binding checks | readiness | M2-M8 |
| Unset values are not approval | thresholds; `require_executable` | readiness; register_configs | all |

## 15. Eight-safeguard compliance matrix

| # | Safeguard | Implementation evidence | Test evidence | Remaining integration |
|---|---|---|---|---|
| 1 | No fabricated historical provenance | `ReasoningTrace` legacy rules; `from_legacy_generation_trace`; `primary_corpus_blockers`; `require_scientific_binding` | `test_migration_preserves_identity…`, `test_migrated_traces_gain_no_scientific_eligibility`, capture case 18 | M3 writer; M6 eligibility consumers |
| 2 | Independent canonical and leakage-group identities | separate id kinds and derivations; `QuestionRelationship` dimensions; `check_leakage_group` | `test_distinct_leakage_relevant_questions_share_a_group_without_merging`, `test_general_similarity…` | M2 engine |
| 3 | Completeness independent of eligibility | `CaptureManifest` vs `ScientificEligibilityAssessment`; `activation_status` | capture cases 16-17, 5 | M6 |
| 4 | Multiple simultaneous retention requirements | `RetentionRecord.requirements` | `test_multiple_simultaneous_requirements…` | M6 controller |
| 5 | No premature activation of the new pipeline | inactive drafts; `Registry.load` unchanged; `require_executable`; target components `contract_only`/`not_implemented`; writer unchanged | `test_target_configs_are_inactive…`, `test_target_configs_do_not_change_the_legacy_registry`, generation suite unchanged | M2/M3 activation |
| 6 | Completeness relative to the selected policy | recomputed expected set; plan digest; coverage rules; `resolve_training_positions` | capture cases 1-5, 13, 20 | M4 detector cross-check |
| 7 | Explicit deletion authorization after review | decision/outcome rules; backup evidence | `test_all_requirements_complete_only_permits_review…`, `test_release_authorization…` | M6 |
| 8 | No legacy or incomplete-architecture scientific authorization | `evaluate_operation` legacy rule and namespace rules; legacy writer scientific refusal | readiness tests; writer refusal test | gate wiring M2-M8 |

## 16. Migration compatibility and atomic changes

* Preserved behaviour: all 685 baseline tests pass unchanged; the writer still writes `GenerationTrace` v2; the
  registry, dedup, annotation, readiness and CLI behave as before. The only behavioural change is the scientific
  refusal of the legacy writer (no existing test or operation relied on it: pilot/full were already refused by the
  ownership gate).
* Additive: every new contract has a new schema name; no existing schema version changed.
* Compatibility adapters: `from_legacy_generation_trace`; `check_generation_consistency` shared by both trace
  contracts.
* Deferred to M2 (atomic): removal of `ExperimentSlot`, slot configs, `num_discovery_experiments`, per-experiment
  quota arithmetic, slot completeness and `--slot`, the experiment-assignment gate, the D-001 readiness check, and the
  tests that assert them; the master-pool engine, relationship verification, grouping, reference resolution and role
  allocation producing the M1 records; wiring the M1 validators into exports.
* Deferred to M3+: profile backend switch, `VLLMBackend` retirement, writer switch to `ReasoningTrace` with attempts
  and RNG policy (M3); capture (M4); storage (M5); eligibility, retention controller, causal detector, readiness gate
  replacement (M6); read paths and instrumentation (M7); integrated validation (M8).

## 17. Risks and unresolved questions

* **Genuine scientific contradictions**: none found.
* **Open question recorded (D-160)**: whether annotation lifecycle roles (judge development, acceptance, …) may
  coexist with research roles for the same groups. The role contract records lifecycle roles for traceability but
  restricts nothing beyond protection; an owner decision is needed before M6 uses judge-development items in
  classifier corpora.
* **Conservative default (owner review)**: only training + natural training reservoir are compatible; e.g.
  balanced and natural final evaluation are currently disjoint. Extending `COMPATIBLE_ROLE_PAIRS` needs a recorded
  decision.
* **Contract-level limitations**: detector-declared expected sets can only be cross-checked against their selection
  record at runtime; a contract cannot prove a retry's true motivation; `RoleAssignmentManifest` holds assignments
  inline (scalability for very large pools to be reassessed in M2, possibly with sharded assignment files).
* **Runtime integration** (§16): no runtime path calls the new validators yet.
* **Empirical parameters**: all of D-160.
* **Engineering notes**: Git `core.autocrlf=true` converts line endings on commit; files rewritten by scripts in
  this checkpoint have CRLF in the working tree like the existing files; `git diff --check` is clean.

## 18. Recommended M2 starting scope

1. Atomic slot/quota removal: `config/schema.py` (`ExperimentSlot`, `CollectionTargets`), `config/registry.py`
   (slot and quota cross-validation), `data/quotas.py`, `configs/experiments/`, `orchestration/gates.py`
   (`experiment_assignment`, `candidate_pool`, slot-named authorization), `dedup/engine.py`
   (`required_discovery_datasets`, `write_cleaned_index`), `dedup_cli.py` (`--slot`), `annotation/readiness.py`
   (`dataset_ownership`), `contracts/checks.py` owner clause, with the affected tests (M0 §14.1) migrated in the same
   change and their scientific assertions preserved.
2. Master-pool engine producing `CanonicalQuestion`, `QuestionRelationship`, `LeakageGroup` and
   `DedupReleaseManifest` from the existing collect/exact/MinHash/embed/kNN/judge stages; a two-dimensional verdict
   (equivalence, leakage relevance) per candidate pair; protected precedence unchanged; reference sets; the latent
   per-member split defect (M0 §8.3) removed with split assignment itself.
3. Research-role assignment producing `RoleAssignmentManifest` (policy, seed, sizes from an approved
   `research_roles.yaml`), calling `check_manifest_against_release`, `check_role_isolation` and
   `check_frozen_assignments_preserved`.
4. Inventory audit of candidate and pending resources; activation of `master_pool.yaml` only after approval.
5. Prerequisites before a scientific M2 release: D-008 thresholds, the related-problem verification policy and
   grouping method (D-160), judge provenance per Q1, and authorization of judge compute.

## 19. Changed-file inventory

| Path | Change | Reason | Requirement | Tests |
|---|---|---|---|---|
| `docs/RESEARCH_DECISIONS.md` | modified | statuses, supersessions, notes, D-132..D-160, traceability, change log | Task 1 | register_and_configs |
| `docs/ARCHITECTURE.md` | modified | legacy/target/transitional states | Task 2 | — |
| `docs/IMPLEMENTATION_ROADMAP.md` | modified | M0-M8 table; historical heading | Task 2 | — |
| `docs/TESTING_STRATEGY.md` | modified | M1 suites | Task 2 | — |
| `docs/REPOSITORY_INVENTORY.md` | modified (regenerated) | generated counts include the new files | M1.6 | repository_inventory |
| `docs/M1_DECISION_REGISTER_AND_CONTRACTS_REPORT.md` | added | this report | §28 | — |
| `src/selfcorr/storage/ids.py` | modified | 18 identifier kinds | Tasks 3-12 | all M1 |
| `src/selfcorr/contracts/__init__.py` | modified | exports and registration | Task 3 | all M1 |
| `src/selfcorr/contracts/trace.py` | modified | shared consistency function (no behaviour change); docstring | Task 7 | contracts, generation, collection_trace |
| `src/selfcorr/generation/collection.py` | modified | legacy-writer scientific refusal | §20.3 | collection_trace |
| `src/selfcorr/contracts/positions.py` | added | position sets | Task 8 | capture |
| `src/selfcorr/contracts/pool.py` | added | Task 4 and §12.1 contracts | Tasks 4-5 | pool_roles |
| `src/selfcorr/contracts/roles.py` | added | research roles | Task 5 | pool_roles |
| `src/selfcorr/contracts/collection.py` | added | assignments, attempts | Task 6 | collection_trace |
| `src/selfcorr/contracts/reasoning_trace.py` | added | revised trace and adapter | Task 7 | collection_trace, capture |
| `src/selfcorr/contracts/capture.py` | added | capture, index, completeness | Task 8, §16 | capture |
| `src/selfcorr/contracts/intervention.py` | added | intervention capture context | Task 10 | capture |
| `src/selfcorr/contracts/retention.py` | added | retention | Task 9 | retention_readiness |
| `src/selfcorr/contracts/compute.py` | added | measurements | Task 11 | retention_readiness |
| `src/selfcorr/contracts/operation_readiness.py` | added | readiness registry | Task 12 | retention_readiness, register_configs |
| `src/selfcorr/config/target_schema.py` | added | target configuration schemas | Task 13 | register_configs |
| `configs/pool/master_pool.yaml` | added | inactive draft | Task 13 | register_configs |
| `configs/pool/research_roles.yaml` | added | inactive draft | Task 13 | register_configs |
| `configs/collection/targets.yaml` | added | inactive draft | Task 13 | register_configs |
| `src/selfcorr/testing/target_builders.py` | added | synthetic builders for tests | §23 | all M1 |
| `tests/unit/test_m1_pool_roles.py` | added | §23.3-23.4 | | |
| `tests/unit/test_m1_collection_trace.py` | added | §23.5 | | |
| `tests/unit/test_m1_capture.py` | added | §23.6 | | |
| `tests/unit/test_m1_retention_readiness.py` | added | §23.7-23.8 | | |
| `tests/unit/test_m1_register_and_configs.py` | added | §8.3, §21 | | |

## 20. Command log and resource declaration

* Read-only Git: `git rev-parse --show-toplevel`, `git branch --show-current`, `git rev-parse HEAD`,
  `git rev-parse origin/activations`, `git log -3 --oneline`, `git show --stat HEAD`, `git status --short`,
  `git diff --stat`, `git diff --cached --stat`, `git diff --check`, `git config --get core.autocrlf`.
* Environment: version queries for Python, torch, transformers, pydantic.
* Tests: the baseline run, targeted runs of each new file, two full runs (final in §13), and the inventory/hygiene
  tests.
* Edits: file writes and in-place edits of the files in §19; two small local Python scripts (session scratch
  directory, outside the repository) applied the register migration and minor text substitutions.
* Generated file: `python scripts/repository_inventory.py --write-markdown docs/REPOSITORY_INVENTORY.md`.
* Downloads, installations, new environments: none. GPU jobs: none. External inference or judges: none. Storage
  provisioning: none. Git mutations (stage, commit, push, merge, rebase, reset, stash, checkout, fetch): none.
* Temporary artifacts: pytest `tmp_path` directories (system temp, managed by pytest); test logs and the two scripts
  in the session scratch directory outside the repository; `-p no:cacheprovider` prevented `.pytest_cache`.
* Deviations: none from the restrictions. One runtime change beyond contracts (the legacy-writer scientific
  refusal) was made under §20.3 and is documented and tested above.

## 21. Final recommendation

**GO.** The register records every approved decision with traceable, non-dangling supersession; the shared
contracts represent the target identities, completeness, retention and readiness models with cross-record
validators; the eight safeguards are implemented at the contract level and tested; the new architecture stays
inactive; the legacy architecture keeps working for development and regression; the offline suite passes.

This status means the M1 foundations are complete enough for owner review and a possible M2 authorization. It does
not authorize M2, does not wire any contract into runtime enforcement, and establishes no scientific production
readiness. M2 has not been started.

---

# M1.1 — Review corrections (2026-12-05)

Everything above this line is the historical initial M1 report and is left unchanged. Where M1.1 changes or
qualifies a statement made above, it says so here.

## A. Starting state

| Item | Value |
|---|---|
| Branch / HEAD | `activations` / `5a27751207c234913533acb22b1a3d4945c08503` (unchanged) |
| Working tree | the complete initial M1 change set, uncommitted: 9 modified tracked files and 21 untracked files/directories (as listed in §19 above); nothing staged |
| Environment | unchanged (Windows 11, CPython 3.12.10 `.venv`, torch 2.14.0+cpu, transformers 5.20.2, pydantic 2.14.3) |
| Starting baseline [T] | `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 .venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider` → **760 passed, 1 skipped, 21 deselected, 0 failed**, exit 0, **115.7 s** |

Runtime erratum for the initial report (§13 above): it attributed the 275-312 s runtimes mainly to machine load.
That attribution was not controlled. The same code (the unchanged initial M1 tree) ran in 115.7 s at the start of
M1.1, which is consistent with environmental variation but is still not a controlled comparison; the statement above
should be read as unconfirmed.

## B. Owner-approved clarifications (recorded as D-161, D-162, D-163, D-165)

* **Annotation lifecycle (D-161)**: development data (calibration, prompt development, judge development, judge
  selection, threshold tuning) may be reused for classifier training when eligible and of sufficient annotation
  quality; its history is preserved; it never enters independent final classifier evaluation. Independent judge
  acceptance stays out of classifier and SAE training by default. Enforcement is per leakage group, from
  authoritative lifecycle records. Rare-event challenge is not reinterpreted as development: as a frozen
  judge-evaluation role without a recorded decision, its pairs with classifier roles stay undecided, as do
  development data in development validation, natural calibration or the SAE reservoir, and independent acceptance
  in evaluation or calibration roles (listed in D-161 and D-160).
* **Research-role compatibility (D-162)**: training + SAE reservoir overlap; an optional nested balanced
  evaluation as a derived, predefined subset of a frozen natural final evaluation (annotation-derived labels allowed,
  classifier/intervention results forbidden; recorded overlap, never an independent replication); independent
  evaluations remain supported; design and sizes stay unset.
* **Historical provenance enrichment (D-163)**: separate verified claims; history immutable; no execution or
  activation facts.
* **Readiness refinements (D-165)**: operation-specific gates, including a separate gate for the token-level
  intervention experiment without capture prerequisites (no authorization to run it).

## C. Independent review findings

| # | Finding | Confirmed? | Evidence in the initial M1 code | Correction | Tests |
|---|---|---|---|---|---|
| 6 | Role manifest identity and frozen digest omit consequential metadata | **Yes** | `roles.role_manifest_id` hashed only `[group, questions, roles]` + release, version, policy; `frozen_assignment_digest` the same three fields; `check_frozen_assignments_preserved` compared only roles and members | Identity now binds the complete normalized assignment payload (incl. lifecycle exposure, protection, selection basis, assigned version), predecessor, validation state and bound lifecycle evidence; frozen digest binds every immutable field; later versions cannot drop groups, change protection, alter frozen fields or remove recorded exposure; new `lifecycle_evidence` references with partition content digests; `check_lifecycle_compatibility` (group-level, evidence-based) | `test_consequential_assignment_metadata_is_bound_to_the_manifest_identity`, `test_frozen_assignment_fields_cannot_change_in_later_versions`, the five lifecycle tests |
| 7 | Release validation lacks global consistency | **Yes** | `pool.check_dedup_release` checked digests of id lists, release references and group membership only; never called the evidence helpers; did not detect cross-group leakage edges, extraneous members, conflicting source memberships, protection or inventory inconsistencies; the release id bound identifier digests only | Release-level validator composing `check_canonical_question_evidence` and `check_leakage_group` with every global property listed in the prompt; `PopulationDigest.content_sha256` over complete record contents (excluding the records' back-reference to the release, which would otherwise be circular) bound into the release id and required for complete scientific releases; leakage-group `protected_sources` checked against member sources | `test_verified_leakage_relevance_across_groups_is_rejected` (the A/B example), `test_release_rejects_extraneous_members_conflicting_sources_and_missing_evidence`, `test_verified_equivalence_must_be_consistent_with_canonical_identities`, `test_protection_propagation_and_screening_counts`, `test_release_content_digests_bind_record_contents` |
| 8 | Historical enrichment | Refinement (no defect: the binding prohibition was correct and is kept) | `ReasoningTrace` legacy rules reject bindings and capture claims | `HistoricalProvenanceClaim` + `check_historical_claim` + `historical_view` | `test_verified_historical_association_is_supplemental_and_changes_nothing_else`, `test_historical_claims_cannot_fabricate_execution_or_activation_history` |
| 9 | Capture cross-record checks pass on absent fields; no tokenizer identity; layer scope | **Yes** | `check_manifest_against_attempt` skipped emitted/processed comparisons when the attempt value was `None` and never compared revisions, namespace or the attempt's trace; `check_manifest_against_trace` skipped processed when `None` and compared only `model_revision`; `CaptureManifest` had no tokenizer revision; no notion of the primary all-layer sweep | Absent required values are errors for original activations; model id/revision, tokenizer revision, namespace and attempt-trace checks; `CaptureManifest.tokenizer_revision` (scientific pin); `PositionPolicy.scientific_scope` + `primary_sweep_status`; `selection_record_status` + `capture_validation_pending` (detector verification remains M4/M6) | `test_capture_identity_model_and_accounting_must_agree_across_records`, `test_absent_scientific_accounting_is_never_a_wildcard`, `test_capture_plan_and_layer_scope`, `test_detector_selection_stays_pending_until_verified` |
| 10 | Retention temporal inconsistency | **Yes** | `RetentionRecord._check` treated any currently active requirement as active at every past release decision (`r.status == "active" or closed_at > decided_at`), so a requirement opened *after* a valid release made the record invalid; `release_authorized` ignored later obligations; deletion was not checked for staleness; backup `verified_at` was not compared with the decision; history did not protect origin or requirement meaning | Applicability at decision time (`opened_at <= t < closed_at`); `authorization_state` (none/superseded/stale/current), `release_authorized` = current; deletion requires a current authorization at its time; backup verified no later than the authorization and stored elsewhere; `release_scope` with last-recoverable-copy release rejected for original activations; history protects origin, location and requirement meaning | `test_new_obligation_after_a_valid_release_makes_the_authorization_stale`, `test_completion_alone_and_inconsistent_backups_never_authorize_deletion`, `test_retention_history_rejects_altered_requirements_and_origin` |
| 11.1 | Threshold binding | **Yes** | `evaluate_operation` only checked that context thresholds were set | Evidence must carry `thresholds_applied` equal to the current values; comparison rules (`ThresholdComparison`) checked against recorded measurements in `GateEvidence` | `test_threshold_evidence_must_match_the_current_threshold` |
| 11.2 | Prerequisite readiness from bare dicts | **Yes** | `prerequisite_reports.get(p, {}).get("ready")` | Prerequisites re-evaluated from evidence under typed `OperationContext`s; dicts/reports rejected (`TypeError`); shared identity bindings must agree; typed `OperationReadinessReport` output | `test_prerequisites_are_typed_contexts_re_evaluated_from_evidence` |
| 11.3 | Omitted bindings act as wildcards | **Yes** | `_binding_mismatch` compared a field only when the context value was not `None` | `OperationGateSpec.required_bindings` per operation; missing context binding blocks; evidence/authorization must match required fields; implementation version required | `test_required_bindings_and_implementation_version_cannot_be_omitted`, `test_authorization_must_match_scope_and_implementation` |
| 11.4 | Evidence/authorization provenance | **Yes** | ids derived from a subset of fields (status, measurements, thresholds not bound); authorization not bound to scope or implementation | Content-derived ids for both; authorization bound to operation, track, scope, bindings, implementation; legacy release metadata rejected as evidence | `test_prerequisites_…` (tamper), `test_authorization_…`, `test_legacy_final_release_metadata_cannot_satisfy_revised_requirements` |
| 11.5 | Token-level experiment | Refinement | no gate existed | `token_level_intervention_experiment` gate (family `token_level_experiment`, prerequisites offline only); operation families | `test_operation_families_stay_separate` |
| 12 | Legacy writer and legacy releases | Reviewed | call sites: only `generate_cli._run` and `_fixtures` call `generation.collection.collect`; token-level intervention traces are imported records (`ReasoningSource`, `InterventionProvenance`) | No runtime change (no generic bypass); legacy `final` cleaned-dataset manifests are not `DedupReleaseManifest` records and cannot be readiness evidence | existing writer-refusal test; `test_legacy_final_release_metadata_…` |

## D. Additional findings (§17)

| Defect | Impact | Evidence | Correction | Test |
|---|---|---|---|---|
| `QuestionRelationship` id did not bind the verdict | a relationship could flip from not-equivalent to equivalent (or lose leakage relevance) under an unchanged id | `relationship_id` hashed pair + verifier fields only | id binds status, both verdicts, basis, definition version, verification and candidate evidence | `test_verified_equivalence_must_be_consistent_with_canonical_identities` |
| `CollectionAssignment` id did not bind role or generation policy | sampling, model revision or capture policy could change under the same assignment id | `collection_assignment_id(protocol, question, manifest, round)` | id binds research role and the complete generation policy | `test_collection_assignment_identity_binds_role_and_generation_policy` |
| `ActivationIndex` id bound only block ids | block positions, locators or checksums could change under the same index id | `artifact_id(..., {"manifest", "blocks": block_ids})` | id binds encoding, shards and block contents (not the mutable integrity state) | `test_index_and_eligibility_identities_bind_their_contents` |
| `ScientificEligibilityAssessment` id did not bind the verdict | a re-assessment could silently replace a verdict | id from manifest + policy | id binds status and per-task verdicts | same |
| Leakage-group protected sources unchecked | a group could list unrelated protected sources | `check_leakage_group` compared only the boolean | sources must equal the protected member datasets | `test_protection_propagation_and_screening_counts` |
| M1 fixture inconsistencies exposed by the stricter validators | the synthetic release omitted `numinamath_1_5` from its inventory and reported 0 protected-overlap questions while containing one | `target_builders.release` | fixture data corrected (inventory entry added; overlap count left unset by default and tested explicitly) | M1 release tests now pass the full validator |

Design note: the first M1.1 content-digest draft included each record's `dedup_release_id`, which made release
identity circular; this was caught by the new test before completion and corrected (§C row 7).

## E. Contract and schema changes

All M1 record types remain at schema version 1 (none was ever persisted outside tests; M1 is uncommitted). New
record types: `DerivedEvaluationPopulation` (`derived_evaluation_population` 1, `dpop_`), `HistoricalProvenanceClaim`
(`historical_provenance_claim` 1, `hclaim_`). Changed fields and derivations:

| Contract | Change |
|---|---|
| `RoleAssignment` | lifecycle roles unique, no `excluded`, prohibited lifecycle/research pairs rejected |
| `RoleAssignmentManifest` | `lifecycle_evidence: list[LifecycleEvidenceRef]`; id = complete content; helpers `assignment_of`, `group` |
| `roles` module | `lifecycle_compatibility`, `check_lifecycle_compatibility`, `partition_digest`, `FINAL_EVALUATION_ROLES`; `DerivedSelectionPolicy`, `DerivedMember`, `DerivedEvaluationPopulation`, `check_derived_population`, `check_derived_membership_unchanged` |
| `QuestionRelationship` | id binds verdicts and evidence (`relationship_id` keyword arguments) |
| `PopulationDigest` / `DedupReleaseManifest` | `content_sha256`; release id binds it; complete scientific releases require it; `population_content_digest` |
| `check_dedup_release`, `check_leakage_group` | global validation boundary; protected sources |
| `HistoricalProvenanceClaim` | new (`check_historical_claim`, `historical_view`) |
| `CollectionAssignment` | id binds role and generation policy |
| `PositionPolicy` | `scientific_scope` |
| `CaptureManifest` | `tokenizer_revision`, `selection_record_status`; `capture_validation_pending`, `primary_sweep_status` |
| `ActivationIndex`, `ScientificEligibilityAssessment` | content-bound ids (`activation_index_id`, `eligibility_assessment_id`) |
| `check_manifest_against_attempt/_trace/_model`, `check_index_against_manifest` | no wildcards; identity, tokenizer, namespace |
| `RetentionDecision` | `release_scope` |
| `RetentionRecord` | `artifact_location_ref`; temporal rules; `authorization_state`; `release_authorized` = current |
| `check_retention_history` | origin, location, requirement meaning protected |
| `operation_readiness` | `token_level_intervention_experiment`; `OperationGateSpec.family`, `required_bindings`; `RequirementSpec.comparisons`; `GateEvidence`/`ExecutionAuthorization` content ids (`content_identifier`); authorization `implementation_version`; `OperationContext.implementation_version`, `execution_scope`; `evaluate_operation(context, evidence, authorizations, prerequisite_contexts)` returns `OperationReadinessReport` |
| `storage/ids.py` | kinds `derived_population`, `historical_claim` |

Compatibility: `evaluate_operation`'s fourth parameter changed from supplied readiness reports to typed prerequisite
contexts (by design: reports can no longer satisfy gates). No production code called it. `GenerationTrace` v2, the
legacy writer and every pre-M1 contract are unchanged.

## F. Decision-register and configuration changes

* New entries D-161..D-166 (origins stated), M1.1 notes on D-137, D-138, D-149, D-153, D-158, D-160; traceability rows
  for the M1.1 items; change-log entry. Q4 verbatim, A-H and Q1-Q5 traceability and supersession history unchanged.
* D-160 stays OPEN; its lifecycle clause is resolved except the undecided pairs; the evaluation design is OPEN.
* `configs/pool/research_roles.yaml` (still inactive draft): lifecycle compatibility section, derived-population
  capability, `independent_balanced_and_natural_evaluation_supported: true`, `evaluation_design: null`; the schema
  checks the lifecycle and derived-population statements against the contract implementation and requires
  `evaluation_design` for an approved configuration. All sizes and selection parameters stay null.

## G. Final tests

| Item | Value |
|---|---|
| Command | as in §A |
| Starting result | 760 passed, 1 skipped, 21 deselected, 0 failed (115.7 s) |
| Final result [T] | **800 passed** (760 + 40 new), 0 failed, **1 skipped**, **21 deselected**, 0 xfail, 0 xpass, exit code 0, 81.0 s (no attribution of the timing difference is claimed) |
| New tests | 40 in `tests/unit/test_m1_1_corrections.py` |
| Modified M1 tests (assertions preserved) | `test_m1_capture.py`: case 13 manifests now name the completed attempt's own trace (the new attempt-trace check found the fixture inconsistent); case 17 computes the eligibility id with `eligibility_assessment_id` (verdict now bound); case 18 accepts the earlier rejection message for the migrated trace (unknown accounting) as well as the original one. `test_m1_retention_readiness.py`: `_decision` states `release_scope` for release decisions; `_ev`/`_auth`/`_ctx` delegate to the new readiness builders (content ids, mandatory bindings, implementation version, scope); `_pretrained` and the threshold test pass typed prerequisite contexts plus offline evidence instead of readiness reports. No pre-M1 test was modified. |
| Support module | `src/selfcorr/testing/target_builders.py`: fixture inventory/screening corrections, new id derivations, readiness builders |
| Skips / deselections | 1 skip (Reasoning Gym, pycosat not installable on Windows); 21 deselected network/browser tests, not executed |
| Warnings | none reported |

## H. Scope compliance and runtime integration

No M2-M8 algorithm was implemented: no canonicalization, verification, grouping, allocation, sampling, generation,
hooks, storage, retention controller or deletion. No runtime behaviour changed in M1.1. None of the following is
called by a production path yet:

| Validator / contract | Integration checkpoint |
|---|---|
| `check_dedup_release`, `check_leakage_group`, `check_canonical_question_evidence` | M2 (release export) |
| `check_manifest_against_release`, `check_role_isolation`, `check_frozen_assignments_preserved`, `check_lifecycle_compatibility` | M2 (role assignment); lifecycle integration M2/M6 |
| `check_derived_population`, `check_derived_membership_unchanged` | Stage 7 evaluation sampling (after M6) |
| `check_assignment_against_manifest`, `check_attempt_history`, `check_single_accepted_generation` | M3 (writer, retries), M6 (collection) |
| `check_historical_claim` | when historical traces are reused (M6) |
| capture checks, `primary_sweep_status`, `capture_validation_pending` | M4 (capture), M5 (index), M6 (eligibility; detector selection verification) |
| retention rules | M6 (retention controller) |
| `evaluate_operation` | M2-M8 gate wiring; trusted authorization provenance M8 |

## I. Final recommendation

**GO** (all 23 M1.1 acceptance criteria are met at contract level; runtime enforcement remains as listed in §H). The corrected M1 contracts are ready for owner review. This does not authorize M2, does not
integrate any validator into runtime paths, and establishes no scientific production readiness. M2 has not been
started.
