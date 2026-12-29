# Architecture

> **M1 (2026-12-05):** the methodology was revised (Batches A-H, Q1-Q5; `docs/RESEARCH_DECISIONS.md` D-132..D-160).
> The sections after "Architecture states" describe the **legacy** slot-based architecture, which stays operational
> for development and regression tests during the migration but is not approved for revised scientific production
> (D-158). Read "Architecture states" first.
>
> **M2 (2026-12-05):** the slot architecture is retired from the runtime (D-167); the deduplication sections below
> that mention slots, allocation priority, keep-one or the 80/10/10 split are historical. Read "Shared master
> discovery pool (M2)" first.

## M5-P2 storage optimization and commitment integrity (2026-12-06)

Owner decisions P1-D1..P1-D6 (D-234..D-239) and engineering corrections C1, C2 (D-240, D-241); report in
`docs/M5_P2_STORAGE_OPTIMIZATION_REPORT.md`. Offline only. The M5-P1 module `activations.store.experimental_sync`
was removed: its grouped modes are folded into the single supported `BlockWriter`, its group record into
`contracts.activation_storage` (versioned `activation_group_commit/1`) and its journal reading into
`LocalActivationStore`.

```
BlockWriter(sync_mode = per_block (A, default, reference) | group_payload (B, diagnostic) | group_commit (C))
  submit -> _check_block_bounds (oversized block: BlockExceedsBound, never written)
         -> _admit: flush the open group BEFORE append if the block would cross the shard boundary or the group's
            block / logical / physical bound (exact bounds, C2)
         -> append -> [A: fsync] -> read back -> A: commit_block | B/C: pending in the open group (admitted_at)
  flush triggers: full group, buffer-pool pressure, age (from admission; early flush only), shard publication,
                  drain, session close, writer close
  _flush_group: fsync payload -> protected_end := group end -> commit_group (C) or commit_block x n (B)
                -> _account each member (idempotent)
  exception after any publication attempt -> _reconcile against journal_lookup (C1):
      published -> accounted (never failed, never truncated) | absent -> failed, truncate to committed end
      unreadable / conflicting -> shard SEALED, jobs "uncertain", record deferred (StorageRecordDeferred) to recovery
StagingShard: committed_end <= protected_end; truncate below protected_end refused; sealed = no append/truncate/publish
journal: <seq>.json (activation_block_commit/1) and group-<a>-<b>.json (activation_group_commit/1); anything else
         fails closed; readers never depend on the synchronization mode
recovery: additionally reports a published shard manifest that omits or contradicts committed journal records
```

* Identity (D-234, D-236): mode, group bounds, age, block target and the group record format enter the storage
  configuration digest only when not default (the per-block digest equals M5's); resuming with another configuration
  is refused.
* Exposure accounting: `BlockWriter.exposure()` / `StorageBackedCaptureSink.exposure()` report open-group, queued,
  outstanding-transfer, verification-workspace and unfinished-assembly bytes separately; peaks in `sync_stats`.
* Optimizations (D-237): `capture.rows_sha256` (O1), `artifact.manifest_lookup` (O2), sink reap cursor and job index
  (O3), `backend.serialized` single serialization (O4).
* Durability scope unchanged (D-231, D-239): process crash and ordinary exceptions only.

## M5 transactional activation storage (2026-12-05)

Owner decisions D1-D10 (D-220..D-229) and engineering entries D-230..D-233; report in
`docs/M5_TRANSACTIONAL_ACTIVATION_STORAGE_REPORT.md`. Offline: local filesystem, synthetic tensors and random-weight
tiny CPU models only. The physical format is a provisional reference implementation (production format OPEN, D-220).

```
selfcorr.activations.store            one concern per module
  encoding   native little-endian bits; lossless codecs only (zlib, lzma, shuffle+zlib); no dtype conversion (D-222)
  transfer   BufferPool (bounded bytes/count, waits = backpressure) and TransferBuffer ownership lifecycle;
             SynchronousTransfer (reference), SimulatedAsyncTransfer (tests); no CUDA engine (D-223)
  backend    LocalActivationStore: staging/ shards/ journal/ indexes/ records/ quarantine/;
             exclusive publication (fsync + hard link), store-relative references (D-220, D-231)
  writer     BlockWriter: encode -> append -> fsync -> read back -> BlockCommitRecord; retries from the verified
             buffer; permanent failure disables storage; unexpected exception = unclassified (D-223, D-232)
  artifact   reconcile blocks -> ActivationIndex -> ActivationStorageRecord (published last) (D-224, D-230)
  sink       StorageBackedCaptureSink(BoundedCaptureSink): blocks per (attempt, layer) at commit, verified
             transfer, sink copies released, backpressure after each forward, shards published at session close
  reader     ActivationReader: verified partial reads with explicit per-coordinate statuses (D-226, D-233)
  recovery   recover_store / republish_trace: only verifiable originals; quarantine, never delete (D-225)
  copying    verified_copy / repack / backup_evidence / check_release (no delete function) (D-221, D-227)
  benchmark  bounded synthetic benchmarks; measured vs derived vs unknown (D-228)

capture (M4)                       storage (M5)
OriginalActivationCapture.after_forward
  sink.commit(forward) ----------> blocks of block_rows rows -> BufferPool.reserve (wait) -> transfer + verify
                                    -> sink copies released -> BlockWriter (sync | async queue)
  _storage_backpressure --------> wait until the next forward fits (never drop); unclassified failure -> raise
close -> sink.close_session -----> flush, drain, publish the session's shards
natural.run_collection: trace -> manifest -> completion -> acceptance/deferral -> completed record
  -> finalize_activation_storage: ActivationStorageRecord bound to the manifest digest (never rewrites the above)
  failed attempt with capture evidence -> record bound to the interrupted-attempt evidence digest
```

* Four independent facts (D-224): capture completeness (manifest), storage completeness relative to captured
  coordinates (storage record), current availability (verified reads), scientific eligibility (not decided).
* Storage failures (D-232): classified ones never interrupt generation; a disabling failure makes later vectors
  captured-but-unstored (released, recorded); every unstored coordinate is attributed exactly; an unclassified
  storage failure interrupts the generation at the next safe boundary.
* M4.1 deferred cases (D-229): A - a batch failure that removed no coordinate of a sequence is context only; B -
  forward-local failures cannot claim other forwards; storage failures name source forwards separately from detection.
* Durability scope (D-231): process-crash recovery on one local filesystem; OS/power-failure durability, network or
  object storage and multi-host operation are not established.

## M4 original activation capture (2026-12-05)

Owner decisions D1-D7 (D-208, D-209, D-215, D-211, D-216, D-217, D-214) and engineering entries D-210, D-212, D-213,
D-218; report in `docs/M4_ORIGINAL_ACTIVATION_CAPTURE_REPORT.md`. Offline, random-weight tiny CPU fixtures only.

```
TransformersExecutor(capture=CaptureConfig)          plan digest + policy id -> protocol-bound store identity (D-213)
  └─ DecodingSession(observer=OriginalActivationCapture)   one observer per session, shared BoundedCaptureSink
       attach   -> forward hooks on the actual decoder blocks (expected layers only); refused before any forward
       before_forward(ForwardContext) -> forward map, prefix selection, sink.begin(transaction)
       hook(layer L, output)          -> resid_post = decoder block output (pre final norm), owned CPU copies staged
       after_forward                  -> every hooked layer fired exactly once -> commit (checksums re-verified);
                                         otherwise unclassified decoder_invocation_anomaly -> interrupt (M4.1 C1)
       abort_forward                  -> quarantine staged vectors, record failure (stage, scope, forward identity)
       close                          -> remove hooks, close the session in the sink
  SequenceOutcome.capture (SequenceCapture) -> build_capture_manifest -> validate_capture (forward map, coverage)
natural.run_collection: manifest (v2) published before completion (v2: plan, manifest id+digest, capture status);
  acceptance via check_generation_acceptance (D-202) + _check_capture_evidence (D-208): isolated capture-only failure
  -> accepted with incomplete/failed capture; unclassified -> unresolved (after completion) or failed_technical
  (before completion), never retried automatically (D-211); activations.missingness: per-attempt evidence (D-214)
```

* Tensors stay in process memory (bounded sink); durable records are evidence only. Transactional storage is M5
  (see the M5 section above; the in-memory sink remains the reference backend).
* M4.1 (D-219): `CaptureConfig` is an immutable snapshot re-validated before every session (C2); coordinates are
  cross-checked for assignment, generated index, phase and cache column (C3); one shared isolation rule table
  (`contracts.capture.ISOLATED_FAILURE_RULES`) and exact per-layer failure attribution govern runtime, contracts and
  acceptance (C4); interrupted attempts keep per-layer evidence (C5); sink limits are in the execution identity (C6).
* Detector, causal-step-boundary and explicit-position policies fail closed; pretrained models, GPU execution and
  `original_activation_capture` readiness remain refused.

## M3.1 corrections to the generation boundary (2026-12-05)

Owner decisions D1-D5 (D-194..D-198) and corrective entries D-199..D-205; report addendum in
`docs/M3_TRANSFORMERS_GENERATION_AND_EXECUTION_REPORT.md` (section "M3.1").

```
CollectionAuthority(root)  authority.json (random id)            <- protocol.storage_authority_id must equal it
  protocols/<proto_..>/    ONE authoritative history per collection protocol (single-writer protocol.lock)
     protocol.json         protocol digest + execution identity (resume refused on any change)
     runs/<run_id>/        subordinate execution invocations (never independent histories)
     assignments/ attempts/ traces/ completions/ accepted/ compute/ quarantine/

run_collection: checks (environment, authority binding, readiness, fixture authorization, assignments) -> lock ->
  recover every assignment with check_generation_acceptance -> queue in candidate order ->
  per physical batch (executor.batch_size): render+validate ONLY this batch -> planned -> running (dispatched) ->
  execute -> trace (exclusive publish, read back) -> completion record (authoritative digest) ->
  check_generation_acceptance -> acceptance marker -> completed(accepted) -> measurements (per attempt: tokens;
  per batch: shared timings) -> final verify_store (same validator)
```

* **Authoritative storage domain** (D-199): one local filesystem; a protocol bound to authority A is refused under any
  other root; a second assignment for an assigned question (other round/role/run) is refused. Cross-authority,
  distributed and multi-host execution are unsupported (fail closed); no authority transfer is implemented.
* **Controlled execution** (D-200): `models.authorize_offline_model` - only unchanged `build_tiny_model` fixtures
  (registered + weight fingerprint), CPU, within the offline bounds; checked by the executor, by `DecodingSession`
  construction and every `run`/continuation, and by `run_collection` before any record. Not an adversarial sandbox.
* **Lifecycle** (D-201): planned = prepared, not dispatched (reused, no retry consumed); running = dispatched, start
  not established (recovered as `process_interrupted`, `execution_start: uncertain`).
* **Acceptance** (D-195, D-202): first compliant, integrity-validated attempt; one validator for acceptance, recovery,
  resume and audit; completion evidence binds the trace digest; unresolved evidence is preserved, never accepted,
  never retried. Publication: hard-link exclusive creation only (fails closed without hard links); atomic visibility
  and process-crash recovery on a local filesystem; no power-loss or distributed-filesystem guarantee.
* **Observer lifecycle** (D-203): forward identity `session_id#forward_index`; `before_forward` -> forward ->
  `after_forward`; optional `abort_forward(ctx, failure)` with origin and `model_completed`; optional
  `close(summary)` always; secondary errors never hide the original. Observation outcome is separate from generation
  (D-198): `completed` + acceptance `not_decided` when only the observation failed; `capture_failure` never retried
  automatically.
* **Forward-time phase** (D-204): `RowForward.segment` (logical view) and `RowForward.execution_phase`
  (`prompt_prefill` | `standard` | `continuation`, prefix-local).
* **Timing** (D-205): measured times are per physical batch (`subject_kind="run"`); per-attempt timings `unknown`.
* **Historical model loading (M3.1 closure, D-200):** `models.load_research_model` requires a named pinned-model
  operation and its readiness gate (refused in M3) before Transformers is imported; `HFTransformersBackend` (the
  `generate()` reference path) runs only `authorize_execution_model` models (an authorized fixture, or a model from
  the gated loader); `VLLMBackend` accepts contract stubs only. One authority per protocol (F1); store scalability is
  an M6 prerequisite (D-206); accepted traces are reused downstream, never regenerated for another use (D-207).

## Transformers-only natural generation (M3, 2026-12-05)

Offline implementation (D-187..D-193; `docs/M3_TRANSFORMERS_GENERATION_AND_EXECUTION_REPORT.md`):

```
ValidatedMasterPool --> CollectionProtocol (one release + manifest, generation policy, seed policy)
        |                       |
        v                       v
 build_assignments  --> CollectionAssignment (one per canonical question; covered_roles for training+reservoir)
        |
        v
 run_collection --> GenerationAttempt planned/running --> executor (TransformersExecutor | ScriptedExecutor)
                                                            |  DecodingSession: per-row torch.Generator, HF warpers,
                                                            |  DynamicCache, finished-row compaction, views,
                                                            |  ForwardContext observers (M4 seam, metadata only)
                                                            v
                      ReasoningTrace (atomic) --> acceptance marker (exclusive) --> attempt completed/accepted
                                                            + ComputeMeasurement records
```

* `generation/assignments.py` - protocol, assignments, seeded candidate order, pool re-checks, release binding (D-183).
* `generation/sampling.py` - `SeedPolicy` (versioned SHA-256 seeds; retry mode explicit) and `RowSampler`.
* `generation/engine.py` - the decoding loop, `SequenceRequest`/`SequenceOutcome`, `ForwardContext`/`RowForward`,
  `TransformersExecutor`, `ScriptedExecutor`.
* `generation/natural.py` - `NaturalCollectionStore` (transactional layout, recovery, quarantine, verification) and
  `run_collection`.
* `generation/readiness.py` - operation-specific generation readiness; every scientific generation operation is
  refused in M3.
* CLI: `selfcorr generate collect` (synthetic fixture pool only) and `selfcorr generate readiness`. The per-dataset
  `generate plan/run/fixtures` path and `generation/collection.py` are historical (test namespace only); vLLM is
  retired as the subject-model backend (profiles, schema, CLI).

## Shared master discovery pool (M2, 2026-12-05)

M2 replaced the slot-based Stage 3 runtime with the shared master pool (D-133..D-138, D-167..D-176). The data flow:

```
configs/pool/master_pool.yaml (admission states)  configs/pool/protected_evaluation.yaml (locked)
        │ selfcorr dedup inventory: candidates, protected and annotation resources (no network)
        ▼
selfcorr dataset prepare-all  ──►  standardized ProblemRecord v2 shards (real adapters, Math-Verify answer checks)
        ▼
selfcorr dedup run   collect ─► exact (byte-identical = identity; normalized text = candidate; template candidates)
                      ─► minhash (DataTrove, streamed) ─► embed (checksummed float16 parts) ─► knn (blocked, mmap)
                      ─► verify (one pair identity per candidate across channels; two verdicts: equivalence AND
                         leakage relevance; cross-run cache bound to content, definition and verifier identity)
                      ─► release (canonical questions with every membership; lifted leakage relationships;
                         leakage groups; reference claims and conflicts; protected screening; DedupReleaseManifest;
                         complete validator; transactional publication under release/<drel id>/)
        ▼
selfcorr dedup release <dir>     checksums + check_dedup_release on every load; structural state vs approval
        ▼
selfcorr dedup assign-roles      outcome-blind group-level allocation from a test/approved roles config, authoritative
                                 lifecycle partitions + index, frozen-evaluation preservation, versioned manifests
        ▼
selfcorr dedup readiness         operation-specific gates (inventory, fixture dedup, bounded validation, execution,
                                 publication, role assignment); production/scientific operations refused in M2
```

Fail-closed rules: an unresolved required pair (unverified, uncertain, malformed or one-dimension-only) holds both
questions in `pending_review`; inconsistent equivalence is held for review; reference disagreement is quarantined;
protected membership and protected leakage groups exclude discovery use; incomplete or unvalidated releases cannot be
role-assigned scientifically; no release is scientifically approved (no owner identity is enrolled; D-327).

Retired (historical, readable only): `configs/historical/slot_architecture/` via `selfcorr.config.historical`;
per-dataset cleaned exports (`iter_cleaned`, `dedup publish/fetch`) for slot-era runs. Still legacy and untouched by M2:
the generation writer and vLLM profiles (M3), replay-dependent eligibility and the Stage 5C readiness report (M6).
Details: `docs/M2_MASTER_DISCOVERY_POOL_AND_DEDUP_REPORT.md`.

### M2.1 corrections (D-177..D-186)

* **Identity** = identical complete task-defining representation (`dedup/task_context.py`): question text plus the
  adapter-preserved context fields; records referring to absent figures/passages/options are incomplete and only
  produce `identical_text` candidates. Normalization stays candidate retrieval.
* **Relationships**: verified equivalence implies leakage relevance, recorded as `derived_from_equivalence`;
  non-equivalence never implies irrelevance; equivalence-only (historical YES/NO) judges resolve pairs only with an
  `EquivalenceAcceptance`; contradictory verdicts are quarantined with both values kept.
* **Protected**: distinct members of protected groups are excluded (not configurable); protected-internal pairs are
  retained as deferred candidates, never as verified distinct.
* **Execution boundary**: `DedupEngine.run()` re-checks every entry (resume or lower-level): scientific runs are
  refused (including bounded validation), and the run's configuration, inventory, backends and prepared inputs
  (manifest digest, revision, namespace, counts, shards; full shard checksums before collection) must match.
* **Releases**: `load_release` loads committed releases only (staging `.partial` directories are refused even when
  complete); the artifact inventory is fixed by the index schema (v2), paths must be plain names, counts must match;
  re-publication is idempotent for identical artifacts and a conflict otherwise.
* **Roles**: whole-group pool eligibility (D-184); `publish_role_manifest(…, release=, lifecycle=, previous=)`
  re-validates independently; version chains cannot change release (D-183); `check_protocol_release_binding` is the
  M3 hook for protocol-level release freezing.
* **Consumer boundary for M3**: `roles.access.ValidatedMasterPool` (release + validated manifest + lifecycle evidence;
  deterministic role-filtered iteration, lookup, exact wording and provenance). Its current backend materializes the
  whole release in memory; it decouples consumers from the representation, it does not bound memory.
* **Production**: the mandatory production deduplication readiness checkpoint (D-185) gates full-scale dedup
  (`global_dedup_execution` requirement `production_readiness_checkpoint`); it does not reorder M3-M8.

### Bounded profiling and evaluation (GD-I1)

Measures a small population with the same identity, relationship and grouping code as the engine. Synthetic fixtures only.

```
prepared fixtures ─► inputs ─► population (every reason, D-177 context) ─► design (nested samples) ─► embeddings
   ─► retrieval (grid of 24, three directions) ─► candidates (one obligation per pair) ─► verification (cache, escalation)
   ─► grouping (master_pool.build_master_pool) ─► report ─► state.json: complete
```

* **Stages** (`dedup/profile.py`): each writes files with checksums under a key made of its parameters and all earlier keys. A missing, changed
  or damaged file, or a changed key, computes that stage and all later ones again. Verdicts are committed in batches and reused after a kill.
* **Omissions block.** A search cut off by top-k or by the group cap of either MinHash search, or a question too long to embed, blocks the affected questions and
  their leakage groups; an unsearched protected question blocks all discovery questions. `pool.json` names channel, reason and records (`incomplete_search`).
* **Identities.** The key of a stage has what decides its result: for the comparison of references the outcomes of the script, or the version, limits and extraction of
  Math-Verify. A component that cannot say it is never answered from a stored result (GD-I1.1).
* **Prompt budget.** 4,096 tokens for the complete rendered input of the pinned tokenizer (D3). It excludes from generation only; without that tokenizer compliance is unverified.
* **Evaluation** (`dedup/challenge.py`): development and acceptance families are separate, and the first acceptance run fixes the evaluated identity.
* **Boundary**: `ProfileRun._guard` accepts only fixtures in the test namespace with test-only backends. Real records reach
  `require_dedup_operation("bounded_dedup_validation")`, which refuses. The draft `configs/dedup/profile_v0.yaml` can only be printed.

### Local acquisition and characterization (GD-P1)

```
configs/dedup/acquisition_v1.yaml (paths, sizes) + registry (revision, split, digests) ─► plan (offline)
   ─► budget ─► staging/<id>/<revision> ─► digests ─► snapshots/<id>/<revision> with marker ─► characterize (offline) ─► report, worksheets
```

* **One source of truth.** The inventory names files and sizes and is itself fixed by a digest in `data/acquisition.py`; repository, revision, split, protection and expected rows come from the registry.
* **Nobody is asked before permission and budget.** `HubSource` is constructed after both. From a model repository it opens the two tokenizer files only.
* **A marker proves nothing.** Every use computes the digests of the local files again (`local_state`, `snapshot_problems`); this holds for `dataset prepare` too.
* **Characterization counts and decides nothing** (`dedup/characterize.py`). It streams; one compact row per record without text is kept in blocks with a key over everything that decides them. The rules are
  those of `question_eligibility.py`, whose bytes are part of every block's key: a changed rule makes all blocks stale. A typed statement of a publisher counts only with its type: the text "False" is no `false`. Exact matches are candidates. Its result is never a deduplication release, and the
  profile command above keeps its boundary.
* **Origin travels with the files.** Fixture files carry it in their marker; the approved inventory refuses them, and only that inventory can yield `genuine_upstream_files`.

Details: `docs/GD_P1_LOCAL_ACQUISITION_AND_CHARACTERIZATION_REPORT.md`; use: `docs/DATASET_PROVISIONING_GUIDE.md`, section 0.

### Deduplication of Version 0 at scale (GD-I2)

```
characterization + screening manifests (read only) ─► inventory ─► records ─► vectors ─► search ─► recovery ─► lexical ─► pairs
   ─► verdicts (evidence store: prepare, submit, reconcile, import) ─► groups ─► draft release ─► validation ─► published release
```

* **One package, one command**: `src/selfcorr/dedup/v0/`, `selfcorr dedup v0 STEP`. Relationship, reference, question and group rules come from `master_pool.py`, `relationships.py`, `references.py`, `minhash.py` and `task_context.py`.
* **A run is a directory** with `state.sqlite`, vector files and `seals.json`. `State.require` compares the rows of a stage with its seal before the next stage reads them (D-360). Block sizes belong to the units of a run, not to its settings: a run continues only with the same ones.
* **The evidence of verification is another database**, shared by several runs. Its key binds both complete tasks, rubric, model, provider, settings, implementation and campaign. Finished verdicts name the digest of what the evidence says; `Run.current` derives it again before groups, blockers, `verify` and a release, and holds the evidence at the moment of the publication (D-364).
* **Two status columns per question**: its own status and the status after the closure of its group. The release validator derives the closure, the scope of every gap and the reason of every open pair again from the published files (D-356, D-366).
* **Permission to send follows from rows that were read for it.** `requests`, `prepare` and `submit` compare records, memberships, texts, nodes and pairs with their seals once per operation and look up every source on that same snapshot (`State.snapshot`, a new connection). A change during that check stops the submission. For the claim itself `submit` reserves the run (`State.watched`): `BEGIN IMMEDIATE` on the connection that watches, then the last comparison of `data_version`, then the claim in the evidence database, whose COMMIT ends before the reservation does; both are free again before the provider is called. So `submit` needs a run that can be written, and refuses with `StateBusy` while somebody else writes it (D-367).
* **Nothing real can run.** `scope.require_operation` refuses each of nine separate permissions for every inventory that is not synthetic. No transport to a provider exists in the package, only its interface.

Details and operation: `docs/GD_I2_PRODUCTION_DEDUPLICATION_AND_RELEASE_REPORT.md`, corrected by `docs/GD_I2_1_EVIDENCE_INTEGRITY_AND_VALIDATION_CORRECTIONS_REPORT.md` and `docs/GD_I2_2_SOURCE_MEMBERSHIP_INTEGRITY_REPORT.md`.

Details of GD-I1: `docs/GD_I1_BOUNDED_PROFILING_AND_EVALUATION_REPORT.md`, corrected by `docs/GD_I1_1_RETRIEVAL_AND_CHECKPOINT_CORRECTIONS_REPORT.md`.

## Architecture states (M1)

### Legacy architecture (operational for development and regression only)

| Component | Where | Replaced by |
|---|---|---|
| Seven experiment slots, dataset ownership (D-001, superseded) | now `configs/historical/slot_architecture/`, `config/historical.py` | **retired in M2** (historical, read-only) |
| Per-experiment quotas and the 224-classifier aggregate (D-004/D-005, superseded) | historical targets, `data/quotas.py` (historical arithmetic) | **retired in M2** |
| Dedup allocation priority, keep-one, 80/10/10 split inside dedup (D-068 clauses, superseded) | removed from `dedup/engine.py`; config schema 3 | **retired in M2** |
| Slot-derived dedup completeness, `dedup fetch --slot` | replaced by `completeness_blockers` (inventory admission) | **retired in M2** |
| vLLM as pilot/full generation backend; `VLLMBackend` | `configs/profiles/{pilot,full}.yaml`, `generation/backends.py`, `generate_cli.py` | **retired in M3** (profiles/schema/CLI; class kept as historical code) |
| Legacy generation writer (`GenerationTrace` v2, no attempt provenance, no capture) | `generation/collection.py` | **replaced in M3** by `generation/natural.py` (legacy kept for test-namespace regression; pilot/full refused) |
| Replay-dependent eligibility (`technical_activation_replay`) | `annotation/eligibility.py` | M6 |
| Stage 5C readiness report (vLLM detokenization, replay parity, D-001 blockers) | `annotation/readiness.py`, `configs/annotation/validation_status.yaml` | M2/M3/M6 gates |
| Pilot/full gates keyed on experiment slots | `orchestration/gates.py` (now `shared_pool_prerequisites`, always refusing) | **retired in M2**; revised gates M3-M6 |

M1 runtime safeguard: `generation.collection.collect` refuses scientific-namespace runs. The legacy writer records no
collection assignment or attempt provenance and captures no original activations, which can never be recovered
afterwards (D-144, D-158). Test-namespace behaviour is unchanged.

### Target architecture (contracts implemented in M1; runtime not implemented)

```
source records (ProblemRecord, prob_)
   │ verified equivalence (QuestionRelationship, qrel_)            verified leakage relevance (qrel_)
   ▼                                                                         │
canonical questions (CanonicalQuestion, cq_) ──── members of ───► leakage groups (LeakageGroup, lgrp_)
   │                                                                         │
   └──────────── population of ──► deduplication release (DedupReleaseManifest, drel_)
                                             │ referenced by exactly one
                                             ▼
                          research-role assignment (RoleAssignmentManifest, rolemf_; versioned, frozen evaluation)
                                             │
                                             ▼
                          collection assignment (CollectionAssignment, coll_; protocol, round, candidate order)
                                             │ 1..n technical attempts
                                             ▼
                          generation attempt (GenerationAttempt, att_; retry provenance, acceptance)
                                             │ completed attempt
                                             ▼
                          reasoning trace (ReasoningTrace, rtrace_) ──► capture manifests (CaptureManifest, cap_)
                                                                              │ policy-relative completeness
                                                                              ▼
                          activation index (ActivationIndex, aidx_; native-dtype blocks, integrity, publication)
                                             │
                          eligibility (ScientificEligibilityAssessment)   retention (RetentionRecord, ret_)
                          intervention provenance (InterventionCaptureContext, ictx_)
                          measurements (ComputeMeasurement)   readiness (GateEvidence, ExecutionAuthorization)
```

Modules: `contracts/{positions,pool,roles,collection,reasoning_trace,capture,intervention,retention,compute,
operation_readiness}.py`; inactive drafts `configs/pool/{master_pool,research_roles}.yaml` and
`configs/collection/targets.yaml` (schemas in `config/target_schema.py`, not read by `Registry.load`).

M1.1 additions (D-161..D-166):

* **Lifecycle evidence**: a role manifest binds versioned `EvaluationPartition` references (`lifecycle_evidence`);
  `check_lifecycle_compatibility` derives each leakage group's exposure from them and applies the approved policy to
  every member of the group (development data may enter training, never final evaluation; independent acceptance
  stays out of classifier and SAE training; undecided pairs stay unestablished).
* **Derived evaluation populations**: `DerivedEvaluationPopulation` (`dpop_`) records an optional balanced subset of
  a frozen natural final evaluation (parent manifest and version, release, predefined policy, frozen membership
  digest, never an independent replication). Independent group-disjoint evaluations remain supported.
* **Historical claims**: `HistoricalProvenanceClaim` (`hclaim_`) adds verified associations to immutable historical
  traces without execution or activation history.
* **Integrity**: content-derived identities for role manifests, relationships, collection assignments, activation
  indexes and eligibility assessments; release content digests; the release-level validator; capture cross-record
  checks without wildcards; declared capture scope (primary all-layer sweep vs diagnostic subsets); retention
  authorization states (`none`, `superseded`, `stale`, `current`); readiness bindings, threshold binding, typed
  prerequisite re-evaluation and operation families (including the separate token-level experiment).

### M6 annotation, collection and retention (2026-12-20; D-246..D-263; M6.1 D-264..D-271; M6.2 D-272..D-283; M6.3 D-284..D-286)

M6 connects the M3-M5 outputs to versioned research populations without changing accepted traces. Each dimension
remains a separate record, and every record is immutable and content-identified. A later version or a new record
supersedes an earlier one; nothing is overwritten:

```
CollectionAuthority ── IndexedCollectionStore (claims/, indexed.json, index/collection_index.sqlite; D-256, D-258)
      │ accepted ReasoningTrace (unified acceptance validator)        storage.evidence_index: intent -> evidence -> apply
      ▼
RevisedTraceSubject ──► AnnotationHistoryStore: AnnotationRequest (annreq_) -> AnnotationVersion (annver_, judge or
      │                 human adjudication; explicit supersession) -> AnnotationSelection (annsel_, frozen per release)
      │                 human_workflow: HumanWorkflowPlan (hwplan_, planning only), blind tasks, adjudication
      ├──► AnchorSet (anchset_): causal_boundary (prefix-step-boundary v1) / fixed_interval / every_token
      ▼
TaskEligibility (telig_) = derive_labels(explicit anchors) ∩ verified original availability (all required layers)
      │   scope: primary | auxiliary_partial | semantic_only | pending_annotation | not_annotated | not_eligible
      ├──► ResearchPopulation (rpop_): natural roles, nested balanced final evaluation (DerivedEvaluationPopulation)
      ├──► SaeReservoir (saeres_): training-only natural frame; bottom-k / Efraimidis-Spirakis; O(capacity)
      ├──► CollectionRound (cround_): adequacy cells, population summary, stop/pause reason (training roles only)
      ├──► MissingnessReport (mrep_), UnresolvedReview (urev_), readiness levels (research.readiness)
      ▼
Retention: ObligationLedger (robl_ open/close) -> RetentionPlan (rplan_, dry run) -> ReleaseSimulation (executed=False)
           CopyVerification (fresh streaming reads), ActivationSubset (verified_subset; never a backup), inventory
           execute_release: always raises (no deletion in M6)
```

Modules: `generation/indexed_store.py`, `storage/evidence_index.py`; `annotation/{revised,human_workflow,
causal_boundaries}.py`; `contracts/{annotation_history,causal_positions,research,retention_obligations}.py`;
`research/{eligibility,populations,reservoir,rounds,scheduler,unresolved,missingness,readiness}.py`;
`activations/store/{streaming_verify,subset,inventory,retention_plan}.py`; fixtures `testing/{m6_fixtures,
m6_crash}.py`. Changes to existing modules are additive. The plain store refuses to write an indexed history.
`TraceAnnotation`, `ProbeLabelSet` and human adjudication accept revised trace ids. Copy verification now streams.
`RawResponseStore` uses one temporary name per writer.

Coordinates: anchor sets, eligibility cells and reservoir entries use generated-only positions `p` (`p` below the
processed-token count). Stored activation positions are full-sequence `prompt_len + p`.
`research.eligibility.available_generated_positions` converts between them, and a storage record whose prompt length
or processed count differs from the trace is refused as shifted.

**M6.1 corrections (2026-12-20; D-264..D-271).** These change the dataflow above as follows:

* **Index sessions.** Every `EvidenceIndex` session opens with a reconcile step, then a rebuild if the index is
  missing, otherwise a two-way verification (evidence to row and row to evidence, with a UNIQUE `relpath`). An
  inconsistent index fails closed until an explicit repair.
* **Annotation requests and attempts.** An `AnnotationRequest` binds the exact judge inputs and is published before
  the judge runs. Every outcome is an `AnnotationAttempt` (`annatt_`).
* **Adjudications.** These and their submissions are history evidence, so a human version without them is never
  selected.
* **Selections.** Each states its `JudgeAcceptance` (frozen or explicit unvalidated fixture).
* **Eligibility.** It binds the selected version and content, the capture evidence and the same verified artifact.
* **Populations and the reservoir.** These require a manifest-bound `LifecycleExposure` and a fixed
  `NaturalFrameDefinition`.
* **Collection rounds.** `research.rounds.RoundController` drives `run_collection` through durable intent and round
  records, with committed storage.
* **Pending protection.** With a ledger, annotation opens `pending_annotation` obligations and a selection closes
  them for chosen traces. Unresolved reviews establish `unresolved_candidate` obligations, which only a disposing
  resolution closes.
* **Retention planning.** It counts only positive, current evidence.
* **Readiness.** `require_m6_operation` runs inside every consequential entry point.

**M6.2 corrections (2026-12-21; D-272..D-283).** These change the dataflow further:

* **Availability.** Only a current `CopyVerificationRecord` of the same artifact (original write, verified copy or
  repack, or a source-linked compared subset) establishes activation availability. A historical storage record alone
  gives `activation_unverified`: labels are kept, but there are no positives or negatives and nothing reaches
  populations, the token reservoir or the core. The checkpoint is point-in-time.
* **Eligibility identity.** The id binds annotation request state and evidence, acceptance basis, checkpoint and
  scope.
* **Controller.** One call runs recover, reconcile, re-evaluate, then admit. Durable state:
  * `identity.json` binds the protocol, candidate frame and policies;
  * per-assignment `commit-*.json` records hold committed bytes;
  * the intent, round and reconciliation chain is validated on open;
  * a blocked recovery executes nothing, and identical decisions are not re-recorded.
* **Reviews.** A resolution is published durably first. Then `reconcile_review_protection` closes the protection.
  Adjudication is verified against the history.
* **Unresolved generations.** `CollectionReport.unresolved_attempts` carries the structured identity, and an
  ambiguous attempt-to-trace mapping is recorded for owner review.
* **Selections.** Only the explicit synthetic `unvalidated_fixture` basis exists. Frozen acceptance is refused
  pending an acceptance-result workflow. Outstanding requests make the trace a `pending` gap. Only resolved requests'
  protection is closed, after the selection is durable.
* **SAE.** `build_complete_trace_core` adds a bounded, trace-unit core of verified complete traces, independent of
  the token reservoir. `publish_sae_selection` opens protection before publishing membership. A frame item may bind
  the controller admission frame.
* **Missingness.** Cells bind question and group identity, refuse an accepted generation without a trace, and state
  `evidence_status`.

**M6.3 corrections (2026-12-21; D-284..D-286).**

* **Review protection.**
  * Each review lifecycle has its own `unresolved_candidate` obligation, with reference `review:<lifecycle_id>`. A
    reopening continues its lifecycle.
  * `ReviewLog.put` re-derives identity and validates lineage on every pathway, and requires the annotation history
    for an adjudicated resolution.
  * Reconciliation re-validates, then closes only the resolution's own lifecycle protection.
* **Controller recovery.** An interrupted admission checks reservations, then integrity, owner pause and budget,
  before any unexecuted forward.
  * Under a restriction, it records a pause with the admission outstanding.
  * Already-generated work is reconciled with a zero-attempt recovery and committed, except under an integrity
    failure.
  * Population denominators come from the attempt history of admitted assignments.
* **SAE reservoir.**
  * Unverified items offering positions are refused.
  * The reservoir carries per-sampled-trace evidence (`members`).
  * Publication validates each trace's original record and checkpoint (trace, capture, content, source link, offset,
    coverage) before opening obligations on the original artifact.
  * Publication requires every obligation to be active before writing membership.
* **Judge acceptance.** D-281 is owner-approved as the offline mechanism. Scientific acceptance is deferred to post-M8.

### M7 downstream compatibility and instrumentation (2026-12-21; D-287..D-298; engineering D-299..D-303)

M7 adds a read-and-compute layer (`selfcorr.downstream`) over the M4-M6 evidence. It consumes the frozen M6
populations, eligibility cells and anchor sets and the M5 verified originals; it never relabels, regenerates,
replays, stores, releases or trains. Every entry point calls `require_m7_operation` (synthetic test-namespace
records only; no pretrained model, GPU or paid service), and every M7 record carries
`authorization = offline_engineering_only`:

```
ResearchPopulation (rpop_) + TaskEligibility (telig_) + AnchorSet (anchset_) + accepted RevisedTraceSubject
      │  build_observation_set: definite positive/negative evidence only; other states counted as exclusions
      ▼
ObservationSet (dobs_) ── ScientificObservation (obsv_, layer-free id; P, p, P + p, processed count, evidence ids)
      │                   AuditMetadata: covariates with availability prefix | retrospective | unavailable (never X)
      ├──► ComparisonView (dcmp_): common coverage in EVERY comparison layer under each observation's own checkpoint
      ▼
DatasetView (dview_) = observation set [+ comparison] + RepresentationSpec (drep_) + weighting + ordering [+ dnorm_]
      │
      │  bind_source: fresh CopyVerificationRecord ── store ── manifest digest ── storage record (D-272, D-288)
      ▼
ActivationRetriever (strict | diagnostic; byte-bounded LRU block cache; logical vs physical vs decoded counters)
      ▼
ActivationStream (logical order; identity digest; checkpoint/resume; failed != partial != complete)
      ├──► WeightTable (1 / n_t over the complete view) ── ObjectiveAccumulator (global denominator T)
      ├──► NormalizationArtifact (dnorm_; training views only; float64 mergeable moments; scale floor)
      ├──► ContrastivePopulation (dcpop_) ── ContrastiveDirection (dcdir_) ── BalanceDiagnostics (dbal_)
      ├──► LinearScore (dscore_; w_x = D^-1 w_z) ── InterventionDisplacement (ddisp_; delta_x = D delta_z)
      ├──► EvaluationSpec (devspec_; frozen before results) ── MetricReport (final-evaluation kinds refused)
      └──► Measured counters (measured | estimated | unknown | not_applicable)
Temporal windows (prospective only) ── CoverageReport (dcov_; read-only; ledger digest unchanged)
SaeDatasetView (dsae_): core OR reservoir, raw values, recorded order; mixtures refused
Intervention provenance: activation_state, check_execution_order, causal_feasibility, check_comparison
```

Modules: `downstream/{readiness,representation,ordering,observations,weighting,retrieval,streaming,
normalization,coordinates,contrastive,temporal,sae,intervention,instrumentation,_ids}.py`;
`contracts/cost_entry.py` (leaf holding `CostEntry` and `Quantity`, re-exported by `annotation.costs` and
`contracts.compute`: the circular import is gone); fixtures `testing/m7_fixtures.py`. Changes to existing modules
are additive: `ActivationReader.index` (public read-only accessor of the resolved index) and new id prefixes in
`storage/ids.py`.

Coordinates: observations use generated-only `p` and record `P` and `P + p` explicitly; retrieval reads stored
full-sequence position `P + p` and refuses `p` at or beyond the processed count. The activation at `P + p`
processed generated token `p` and predicts token `p + 1`. The last captured layer is the decoder-block output
before the final norm.

Combined layers: an ordered stack declares its order and feature offsets; `split_concatenated` returns the
layer slices. Coordinate conversions refuse combined-layer artifacts as single-layer intervention vectors.

### M7.1 review corrections (2026-12-21; D-304..D-314; refined D-302 owner-approved)

The M7 layer keeps its shape; the corrections tighten what each boundary accepts:

| Boundary | M7.1 rule (decision) |
|---|---|
| Identity | observation-set and dataset-view ids cover population kind, purpose, task, horizon, research roles and complete observation content; purpose must equal the kind's purpose; consumers re-validate received records (D-304) |
| Evaluation | `evaluate` requires exactly the frozen view membership and content and finite scores; final scientific evaluation stays refused (D-304) |
| Statistics | weight tables are recomputed from the view's policy and membership; one pass per stream object; normalization and contrastive fits need a fresh stream, consume it themselves and check counts and weight sums (D-305) |
| Compatibility | normalization applies only to its representation, task and horizon; a contrastive direction accepts only a fresh stream of its own view and transformation artifact, without loss weights (D-306) |
| Diagnostics | readable `subtype:<field>` covariates, multi-valued categories, raw and weighted frequencies; diagnostics are recomputed and compared by `check_reviewable(pop, diagnostics, obs_set)` (D-307) |
| Payload | native, computation, delivered and workspace tensor bytes are distinct; `max_batch_payload_bytes` bounds the delivered tensor before any read (D-308) |
| Delivery | every planned (row, layer) slot is delivered exactly once by a verified block or the batch is refused; `ActivationReader.index` returns a deep copy (D-309) |
| SAE | references are recomputed from the authoritative M6 core or reservoir at view and stream time; keys name their coordinate; retained subsets are read through their source-linked original record identity (D-310) |
| Coverage | a checkpoint counts only when it is evidence about exactly the record (trace, capture, storage record, content, representation, subset linkage, mapping key) (D-311) |
| Steering math | displacements have exactly the layer's hidden size; controls keep the reference's representation, model and layer (D-312) |
| Intervention order | every (position, layer) point is checked; interleaved schedules are refused (D-313) |
| Instrumentation | purpose-based categories with `unresolved`; `overhead` enforces categories and workload identity; currency, price source and other evidence preserved; no cross-currency or non-additive sums; outcome bounds and pairing evidence (D-302, D-314) |

The only change outside `selfcorr.downstream` and the M7 fixtures is `ActivationReader.index` returning a deep copy
(read-only; the published index is unchanged). `testing.m7_fixtures.scripted_task_world` adds the M6 scripted P1-P5
chain for observation-set and diagnostic coverage (synthetic availability; never retrieval).

### M7.2 review corrections (2026-12-21; D-315..D-319)

Four narrow corrections to boundaries M7.1 already defined; no new component:

| Boundary | M7.2 rule (decision) |
|---|---|
| Matched normalization | `fit_normalization(..., comparison=)` validates a matched layer-comparison view through `view_observations`; each layer fits its own statistics over the common membership with recomputed trace-balanced weights; a missing, different or foreign comparison is refused (D-315) |
| SAE requirements | `requirement_from_core` / `requirement_from_reservoir` are built from the re-validated M6 membership; `sae.member_record` binds every supplied record to its member (trace, capture, original record id, prompt offset); a foreign or shorter record is refused (D-316) |
| Coverage authority | a `CoverageSource` carries its storage record and checkpoint and is re-derived at `plan_coverage`; only a streaming checkpoint gives `verified`; synthetic checkpoints stay unverified and are counted separately; items must agree with their source's trace and prompt offset (D-317) |
| Payload lifetimes | the stream and the internal statistical consumers drop their batch references before the next fetch; the pipeline bound is the maximum over the sequential phases of one batch plus the declared cache (D-318) |
| Computational comparisons | `overhead` checks role quantities, measurement-level configuration, hardware and timing evidence; cost effectiveness needs the same expenditure quantity and an explicit `population_total` cost basis (D-319) |

### M7.3 review corrections (2026-12-21; D-320, D-321)

| Boundary | M7.3 rule (decision) |
|---|---|
| Overhead comparisons | latency and generated-token values need the same explicit `aggregation_basis`; missing or different bases are refused, free text is never parsed and nothing is converted (D-320) |
| Payload inside one fetch | a decoded block is released before the next is read; a diagnostic result is assembled directly in the computation dtype next to its native row copies; the retriever peak includes the uncached block and the cache, the pipeline bound states that it excludes that block (D-321) |

### M8 integrated offline validation and trusted authorization (2026-12-21; D-322..D-345)

M8 adds two small packages and connects existing components. It changes no methodology and stores no scientific data.

```
owner-signed ExecutionPlan ──verify──► production trust (fixed system directory; not enrolled)
      │ one execution, cumulative limits
      ▼
ExecutionLedger ◄─reserve / settle─ run_authorized_round ──► RoundController ──► collection store (M3-M6)
evaluate_operation: requirements (may it run?) ≠ results (did it pass?) ──► dependents need both
assess_freshness ── why evidence is stale, in words      offline_acceptance ── twelve areas; authorizes nothing
audit_lineage, audit_isolation, storage/memory/compute preflight ── read-only over existing records
```

* `selfcorr.authorization` (`trust`, `verify`, `ledger`) and `contracts.execution_plan`: signed plans, signed evidence
  decisions, cumulative accounting. It only verifies; signing exists in test support alone.
* `selfcorr.validation` (`freshness`, `lineage`, `leakage`, `preflight`, `acceptance`): read-only audits and estimates.
* `research.authorized_rounds`: rounds inside one authorization.
* `contracts.operation_readiness`: results separated from requirements, conflicts independent of order, transitive
  identities, component dependencies, and `authorized_for_execution` only from a verified production approval.
* `scripts/release_inventory.py`: compares a published commit with the reviewed tree.

Scientific entry points of M2-M7 still refuse every scientific operation. Enrolling an owner identity is therefore
necessary but not sufficient: enabling a scientific operation is a separate, reviewed change after M8.

M8.1 corrections (D-346..D-353):

| Concern | Rule |
|---|---|
| Accounting | `TrustConfiguration.accounting_root` registers one ledger directory per execution; it is no argument of any caller |
| Sessions | an OS lock around each change, the newest session only; a work lock while a round runs; `accounting_only` sessions settle finished work after expiry or revocation |
| Evidence | `contracts.evidence_support` is the only definition of an intact report; readiness and freshness share it and need the artifact location |
| Storage | `validation.preflight.question_storage` is the only definition of durable bytes per question (encoded blocks, metadata, copies) |
| Collection approval | `collection_policies` puts frame, order, tasks, adequacy, stopping and bounds into the signed plan |
| Membership | `audit_lineage` derives expected observations and lists what remains unestablished |

M8.2 correction (D-354): `run_authorized_round` measures free space before a new reservation and again before a resumed
one admits or generates anything. `remaining_storage` is what the resumed work may still write; with the staging space it
must fit, otherwise the call returns `insufficient_storage` with the reservation and admission unchanged. Settling
finished work has no space requirement.

### Technical validation preparation (TV-I1)

`selfcorr.validation.technical` holds the frozen technical prompts (`fixture`), the case plan with coverage and resource
reconciliation (`plan`), comparison metrics and provisional zones (`numerics`), an oracle that shares no code with
production capture, alignment or storage (`reference`), and offline summaries (`evidence`). It is no runner and no gate:
it calls the existing engine, capture and storage interfaces, and the M8 gates still decide readiness. Since TV-I1.1
`reference.CheckpointPolicy` both selects checkpoints and bounds their cost in the plan, and `evidence.qualification`
takes the expected checks from the verified plan, never from the report. Since TV-I1.2 a plan may instead use
`reference.HybridReferencePolicy`, an unqualified candidate for long natural cases that qualifies nothing. Since TV-I1.3
`reference.HybridCoverage` is judged from the obligations of the realized sequence whenever it is built or loaded,
`supplement` holds the separate proposal of a controlled long-decode calibration, and `accounting` keeps regular work,
ceilings, scenarios and open admission items apart. Its ceilings admit nothing; the runner of TV-I2.2 enforces their reuse rules.

### Execution purpose and technical isolation (TV-I2.1)

`contracts.purpose.ExecutionIdentity` states purpose and input origin on the collection assignment and is part of its id;
attempt, trace, capture and storage derive their ids from it. `lineage_problems` checks such a chain from content, and
`require_population_scope` guards every population consumer. Scientific eligibility is derived by
`authorization.eligibility.scientific_blockers` and stated nowhere. Real validation runs use the namespace `technical`;
an activation store holds one namespace. `validation.technical` gained plans for pretrained executions (`execution`),
allocations and retry units (`budget`) and incidents bound to evidence (`records`): contracts and pure rules, no runner,
no ledger, no gate. Details: `docs/TV_I2_1_EXECUTION_CONTRACTS_AND_ISOLATION_REPORT.md`; conditions: `docs/TV_TRACEABILITY.md`.

Corrected by `docs/TV_I2_1_1_CONTRACT_CORRECTIONS_REPORT.md`: `work` finds every logical unit as a slot of the frozen plan, so
retries survive restarts, renaming and plan revisions; generation attempts and questions are derived from it. Evidence of a
sequence is consumed as success only through `SequenceEvidence.require_successful`. A signed candidate frame verifies inputs;
no scientific consumer opens before the link from execution to output is verified too.

### Bounded technical execution (TV-I2.2, corrected in TV-I2.2.1)

One runner executes a real pretrained model or an offline fixture; what differs is the authority. It drives the Stage 6
engine, capture and store and adds only what they do not have.

| Module of `validation.technical` | Responsibility |
|---|---|
| `preflight`, `generation.authority` | local files, tokenizer, device and commit as observed; a model that was loaded under a current technical approval, and nothing else, may run |
| `campaign`, `campaign_ledger`, `monitor` | approved limits as a versioned successor; durable reservation, settlement, recovery and one retry over all signed executions of a campaign; the guard before every forward |
| `calibration` | RP11 as identified work beside the frozen plan |
| `assignments` | planned slots become technical collection assignments with their inputs: natural, controlled, long decode, reference |
| `bounded`, `compare` | reference forwards and the validator of the original run, layer by layer, without retained tensors; metrics by the frozen limits |
| `results`, `runner` | durable results, reference reuse by complete identity, the operations of the plan |
| `outputs` | consumption by kind, separate timings, incidents for the evidence layer |
| `inspection` | the TV-1 smoke as a view with its derived blockers |

Order of an operation: permission and dependencies, complete bound, durable reservation, guarded work, verification from
the store, the guard once more, exact result bytes staged, commitment to them in the owner's ledger, publication, settlement.
A process may end anywhere in between; what was committed is completed, otherwise the whole reservation stays charged. The
directory of results is not trusted: a result, a reference or a realized sequence counts only through its record in the ledger.
A retry needs a notice of the provider that names the allocation and the session and falls into the approved time of the
operation, never a category that a caller names.

Under the production identity the runner refuses today: no owner identity is enrolled, no source of a bill, an external
shutdown or interruption notices exists, and no pretrained file was observed. `scripts/tv_bounded_execution.py` shows the
first stage and runs the synthetic demonstrations. Details: `docs/TV_I2_2_BOUNDED_EXECUTION_AND_REFERENCE_REPORT.md`,
`docs/TV_I2_2_1_EXECUTION_INTEGRITY_CORRECTIONS_REPORT.md`.

### Qualification and reconciliation of technical evidence (TV-I2.3)

A verdict is a function of committed evidence and of verified decisions. Nothing stores one as authority.

| Module | Responsibility |
|---|---|
| `validation.technical.reader` | what a campaign holds: settled and committed results, established sequences, references, twin comparisons. The runner is a reader that also executes; an evaluation is one that never does |
| `validation.technical.qualification` | criteria, configuration identity, observations, checks, the verdict, its readiness gate |
| `validation.technical.reconciliation` | incidents of a campaign and its predecessors, affected scope, routes of resolution, incident report, decision history, retention plan, storage account |
| `validation.technical.proposal` | the TV-1 proposal; NOT ADMITTED is a constant |
| `contracts.operation_readiness`, `validation.freshness` | the numerical component in two versions. `scalar/1` is historical; `multi-metric/2` depends on policy identities and on live evidence |
| `contracts.execution_plan`, `authorization.verify` | technical decisions with an exact subject, in the existing record, signature, trust and revocation |

```text
ledger + committed results + store + signed documents -> observations -> checks ┐
the same records -> incidents -> scope from plan dependencies ─────────────────┼-> judge -> full | restricted | none
signed decisions -> verified -> compared with what the evidence supports now ──┘
```

- *One rule each.* Thresholds: `numerics.LIMITS`. Verdict: `evidence.judge`. Signatures: `authorization.verify`. Failures: D-328.
- *Order.* The signed plan of every execution names the approval of the criteria; an execution with independent cases also names the owner's
  review of the calibration. The runner refuses without it, and the evaluation checks it again.
- *Scope.* A finding concerns everything unless its category is confined to its own execution and the plan shows that only batch
  cells contain it, depend on it or are compared with it.
- *Decisions add no evidence.* A signature selects a route. Whether the route is supported is derived at every evaluation, so a changed
  policy, a missing file or a revocation reopens the incident. The incident itself is never removed.
- *Limits.* Synthetic evidence never satisfies the gate. `scientific_execution` is the constant NO-GO. A campaign in another accounting directory
  cannot be discovered; it has to be declared as a predecessor. The runner executes no TV-5 case, so a real verdict stays `none` until that exists.

Details: `docs/TV_I2_3_QUALIFICATION_RECONCILIATION_AND_READINESS_REPORT.md`, `docs/TV_1_OFFLINE_READINESS_PROPOSAL.md`.

### Metadata bounds and operation limits (TV-1-P2)

| Module of `validation.technical` | Responsibility |
|---|---|
| `metadata` | the twelve families of metadata, a bound for each operation from real canonical records, the meter in front of a write |
| `resources` | the approved policy beside the unchanged campaign configuration: metadata pools, the allocation of one phase, the operation profile, the scope, the price quotation |
| `sizing` | the TV-1 figures and the metadata report; it admits nothing |

- *One ledger.* Metadata, phase and allocation of a machine stand in the `detail` of the existing records. The signed plan names the policy, the phase
  and the quotation. Without a policy a synthetic execution means what it meant; a real one is refused.
- *Bound, limit, measurement.* The bound assumes a storage block for every row. The limit is the owner's. Only a clean success returns what it did not write.
- *The end is paid first.* An operation keeps room for its result, its failure and a repair; the phase keeps time for the shutdown. Finishing needs no
  new capacity and permits no new work.
- *Paid time.* Clock and bill of an allocation are compared with everything charged on it, so time outside operations is charged once.
- *One look (TV-1-P2.1).* `monitor.observe` returns the figures together with the machine they are about. Admission, accounting and every poll decide
  on one such observation. An unknown figure is never zero, and the highest known one is kept.
- *Enforced while work runs (TV-1-P2.1).* The guard gives its observation to `CampaignLedger.consumption_problem`, which compares the higher of charges
  and reports with the limits of phase, campaign and signed execution. An overrun is recorded at once and fails the operation. The same comparison,
  the approval, the machine and the shutdown window are checked directly before a model is loaded.
- *Permission and account (TV-1-P2.2).* `monitor.observe` asks each source by itself. One that fails is missing and blocks every execution; the
  figures of the others are still charged, if the machine they are about is certain.
- *A refusal forgets nothing (TV-1-P2.3).* Every look that a decision was based on goes through one rule (`CampaignLedger._remember`): what a machine
  is known to have cost beyond its charges is recorded at once, also if only its time or only its bill is known and also below every limit. The record
  belongs to the campaign, so it binds every other machine, process and document.

Details: `docs/TV_1_P2_METADATA_AND_OPERATION_LIMITS_REPORT.md`,
`docs/TV_1_P2_1_PROVIDER_ACCOUNTING_AND_RUNTIME_ENFORCEMENT_REPORT.md`, `docs/TV_1_P2_2_PROVIDER_OBSERVATION_FAILURE_ISOLATION_REPORT.md`,
`docs/TV_1_P2_3_PARTIAL_CONSUMPTION_PRESERVATION_REPORT.md`.

### Governance of technical validation (TV-1-P3)

Researcher-controlled execution is the intended way for personally supervised technical validation. Managed execution is kept completely. This
amends the earlier requirement of an enrolled owner and a signature for every real execution; the reports that state it are history and unchanged.

| | researcher-controlled | managed | synthetic testing |
|---|---|---|---|
| trust | `ResearcherWorkspace` (`authorization/researcher.py`) | `TrustConfiguration`, machine-wide | a disposable one of either kind, purpose `synthetic_test` |
| record | `ResearcherLaunch`, `ResearcherDecision` | `SignedApproval`, `SignedReconciliation` | the same records |
| mode in plan, document, decision and campaign | `execution_mode: researcher_controlled` | field absent, so old digests hold | as its kind |
| accounting | `accounting/` of the one workspace that the committed file `configs/validation/tv_campaign_accounting.yaml` names | the fixed directory of the machine | inside the disposable directory |

- *Kind of trust and kind of record decide.* A pair of different kinds is refused in `authorization/verify.py`. No argument, variable or option
  selects or skips a check.
- *One path.* `validation/technical/workflow.py` calls the existing inspection, ledger, runner and derivation of evidence. `scripts/tv.py` reads arguments.
- *Four steps.* `prepare` observes without authority and grants none; `run` builds the manifest again, compares, admits, records the launch and lets
  the runner observe once more; `analyze` reads the stored activations again and derives every verdict; none starts the next.
- *One history.* A new, copied, moved or lost workspace and the other governance give no capacity. Without a named history every real launch is refused.
- *One order (TV-1-P3.1).* `workflow.schedule` derives the sessions from the approved plan and its dependencies. The order of a manifest or its file means
  nothing, and a need that cannot be met refuses the request before a session is paid for.
- *Cost before decision (TV-1-P3.1).* A request with `--execute` first writes what the provider reports into `consumption/` of the workspace; the campaign
  ledger counts it like every other report, the higher of report and charges for each machine. A commitment carries the figure that its settlement could uncover.
- *One provider, read only (TV-1-P4).* `provider.RunpodMonitor` turns answers about one manually rented Pod into the existing `Readings`. It has no method
  that changes anything. Where the facts stand in a real answer is the reviewed file `configs/validation/tv_provider_binding.yaml`; it is `null`, so no
  real Pod is asked. Replacing the provider means another monitor with the same methods, admitted in `monitor.missing_safeguards`.
- *Calculated beside observed (TV-1-P4).* With the complete quotation of one allocation (`AllocationQuote`) a researcher's launch may run without a live
  bill and without a notice feed; then nothing is retried automatically (`ProviderAccounting`). `authorization/liabilities.py` derives from the records
  what unseen machines, stopped disks and the volume cost. What is billed together is compared together, and the higher figure counts.
- *One look, one answer (TV-1-P4.1, TV-1-P5).* `RunpodMonitor.look` asks for the Pod once. Identity, figures and everything against work come from that one answer, and
  nothing of it is dropped. A status 429 or a used-up limit on requests blocks, and nothing is asked again before the stated pause has passed. Every look before the loading applies all conditions, so a later sound look cannot replace an unsafe one.
- *Exposure (TV-1-P4.1).* If the process died now, the machine would run until its scheduled shutdown plus the guaranteed delay. That has to fit into every remaining
  limit on time and money at admission, before the loading and at every poll. It is a condition (`campaign_ledger._exposure_problems`) and never a charge.
- *Supervised shutdown (TV-1-P5).* For TV-1 a quotation of the third form (`SupervisedQuote`) puts a planning allowance of 300 s in the place of the guaranteed delay. It
  counts in the exposure and bounds nothing: `machine_terms` gives such a machine no end, so only evidence of its end stops its cost. A guaranteed delay keeps its form
  and its 120 s. `SupervisedPolicy` succeeds the first resource policy, which stays readable; a campaign never changes from one to the other.
- *Shared infrastructure (TV-1-P5).* A volume says who uses it. A shared one is charged to an allowance inside the primary money of the campaign, once for its whole life;
  the volume of one phase and the disk of a stopped Pod stay with the phase (`campaign_ledger.infrastructure`).
- *Documented, reviewed, observed (TV-1-P5).* The mapping from the documentation is a description that only `inspect-provider` uses. The reviewed binding decides executions
  and is `null`. What a machine or an allocation shows (`ProvisioningEvidence`, software, filesystems) stands in the manifest and never in the sources.
- *Machines without a GPU (TV-1-P6).* `open-account` starts the account of a volume or of a preparing CPU Pod without a launch. A Pod that was stated to have no accelerator
  contributes no GPU seconds, is charged at its own price and is refused for every execution; one that ran as a GPU machine cannot become one.
- *Readiness by kind (TV-1-P6).* `workflow.readiness` groups the same open conditions by what closes them. It adds no condition and permits nothing.
- *Published files (TV-1-P5, completed in TV-1-P6).* `artifacts.py` compares seven local files with what the publisher states. A file without a published digest is unresolved; a first
  observation never becomes the expectation.
- *A price that was seen stays (TV-1-P5.1).* A valid hourly price that the provider states for an allocation is written with its use before anything is refused, and that
  allocation is charged at the highest price seen for it, for its whole life. `expenditure` shows ceiling, observed price and counted price apart. A bill is compared with
  the calculated cost, never added. A price without a known beginning is kept for the Pod and charges nothing by itself.
- *Look again before the weights (TV-1-P5.1).* The check of the files takes minutes. `load_verified_model` therefore asks the runner for a new look, with every condition of the
  admission, directly before the weights are read (`TechnicalRunner.before_weights`). A real execution without that supervisor is refused. The loading itself is not interrupted.
- *Record, then judge (TV-1-P4.1).* `workflow.reconcile` writes valid consumption before it judges any statement. A higher bill or a sight of the running
  machine opens a final account again.
- *Storage and environment (TV-1-P4).* `storage_check.py` runs the production primitives on a filesystem, before every launch too. `environment.py`
  compares the machine with `tv_environment_v2.yaml`; an observation that is not available refuses.
- *No limits by launch.* A signature could cover other figures. A launch is refused unless configuration and resource policy are the approved ones.
- *No way to science.* Researcher records are refused for scientific plans, and the gates `multi_metric_*` stay closed to them.

Use: `docs/TV_RESEARCHER_QUICK_START.md`. Details: `docs/TV_1_P3_RESEARCHER_CONTROLLED_EXECUTION_REPORT.md`,
`docs/TV_1_P5_SUPERVISED_EXECUTION_AND_READINESS_REPORT.md`.

### Transitional architecture (M1-M8)

| State | Components |
|---|---|
| Operational (legacy) | everything in the legacy table above; Stage 2 adapters; Stage 5 annotation workflow (unchanged methodology) |
| Operational and preserved into the target | tokenizer loader and parity checks, prompt rendering, `HFTransformersBackend` semantics, alignment, labels, human workflow, judge protocol, lifecycle, contracts v1/v2 |
| Historical compatibility paths | `GenerationTrace` v1/v2 (readable unchanged) and `reasoning_trace.from_legacy_generation_trace` (unknown provenance stays unknown); `ActivationRecord` v1 (placeholder, never produced) |
| Contract-only (incomplete) | all target contracts above, including the M1.1 lifecycle, derived-population, historical-claim and readiness corrections; cross-record validators exist but no runtime path calls them yet |
| Offline fixture implementation (M4) | original activation capture hooks, bounded in-process sink, capture manifests v2 (tiny CPU fixtures only) |
| Offline fixture implementation (M5) | transactional activation storage, local reference backend (synthetic and tiny-model data only) |
| Offline fixture implementation (M6) | indexed authoritative collection store, revised-trace annotation history and selection, human workflow planning, prefix-only causal boundary detector, task eligibility, research populations, natural SAE reservoir, rounds and adequacy, bounded scheduler, unresolved review, retention obligations, streaming copy verification, verified subsets, storage inventory, dry-run release planning, missingness and readiness (see "M6 annotation, collection and retention" below) |
| Offline fixture implementation (M7) | downstream observation, representation and dataset-view identities; verified retrieval; deterministic streaming with resume; matched layer coverage; trace-balanced weights and evaluation aggregation; training-only normalization; contrastive populations and balance diagnostics; score and displacement coordinate mathematics; temporal windows and read-only coverage planning; SAE membership consumption; intervention provenance and causal feasibility; computational instrumentation semantics (see "M7 downstream compatibility and instrumentation" above) |
| Offline fixture implementation (M8) | integrated workflows, lineage and isolation audits, evidence freshness, signed owner plans with cumulative accounting (disposable test identities only), authorized rounds, resource preflight, release inventory (see "M8 integrated offline validation and trusted authorization" above) |
| Not implemented | classifier and SAE training, steering and final scientific evaluation (post-M8, separately authorized); enrolment of the owner identity; release execution (never in M6-M8) |
| Scientifically blocked | every scientific operation (`contracts/operation_readiness.py`): no operation-specific evidence or authorization exists |

The atomic changes planned in M0 §17.9 (slot and quota removal, `ReasoningTrace` writer, profile backend switch, readiness
gate replacement) were completed in M2, M3 and M6.

## Principles

1. **One implementation, configured per experiment.** All seven discovery experiments run the same code; they differ
   only in configuration (dataset, owner, quotas). No per-dataset forks.
2. **Configuration is validated, cross-checked and hashed.** Every YAML file is parsed into a strict model (unknown
   keys rejected), cross-validated with the others, and its SHA-256 recorded in each run manifest.
3. **Contracts before code.** Every persisted artifact has a versioned, immutable record type whose validators encode
   the research invariants that can be checked locally.
4. **No silent fallbacks.** Pilot/full runs cannot use synthetic data or mock backends; test runs cannot load research
   weights; unimplemented stages raise `StageNotImplementedError`.
5. **Portable artifacts.** Records store relative POSIX paths and content-derived ids; machine-specific roots come
   from the environment.

## Layout

```
configs/
  datasets/      one file per registered source (14)
  models/        subject, annotator, embedding and tiny test models
  profiles/      test, pilot, full
  experiments/   slot_01..slot_07 (owners; dataset ownership OPEN) + collection_targets.yaml (LOCKED quotas)
constraints/     exact pins of the tested CPU environments; tv1-h200.txt for the machine of TV-1 (never installed)
containers/      the fallback image of TV-1 with its build, verification and SSH start (never built)
src/selfcorr/
  errors.py      exception hierarchy with CLI exit codes
  logs.py        JSON-lines structured logging
  cli.py         `selfcorr` command;  run.py: `python -m selfcorr.run` (= `selfcorr run`)
  config/        schema.py (pydantic config models), loader.py (YAML, duplicate keys, config discovery),
                 registry.py (load + cross-validate + digest)
  contracts/     versioned records: problem, trace, annotation, activation, probe, evaluation, manifest;
                 base.py (registry, migrations), io.py (JSONL/JSON), checks.py (cross-record invariants)
  data/          adapters.py (adapter registry; not implemented), quotas.py (exact quota arithmetic)
  storage/       ids.py (stable ids, canonical JSON), paths.py (artifact layout, path safety)
  orchestration/ gates.py (safety gates), stages.py (pipeline stage registry), planner.py (plans, manifests),
                 provenance.py (git, environment, package versions)
  testing/       guards.py (network block, offline env), builders.py (synthetic records)
  deduplication/ generation/ annotation/ activations/ probing/ steering/ optimization/ evaluation/ visualization/
                 docstring-only packages marking future stages (no placeholder code)
tests/           unit/ integration/ end_to_end/ fixtures/
scripts/         verify_upstream_pins.py (network; re-verifies Hub pins)
third_party/     vendoring policy (nothing vendored yet)
.github/workflows/cpu-tests.yml; tv1-image.yml (by hand only, never dispatched)
```

### Deviations from the suggested structure

| Deviation | Justification |
|---|---|
| Added `config/` package | Configuration models, loading and cross-validation are one concern used by every stage. |
| Added `contracts/` package for all schemas | Data contracts are shared by every stage; one place makes versioning and migrations uniform. The suggested per-stage folders will consume them. |
| Run manifest lives in `contracts/manifest.py` | It is a versioned record like the others; `orchestration/planner.py` builds it. |
| `storage/` holds ids and path conventions (not storage backends yet) | Activation storage backends are OPEN (D-041). |
| `errors.py`, `logs.py`, `cli.py`, `run.py` at package top level | Cross-cutting; `logs` avoids shadowing the stdlib `logging` name. |
| `constraints/` directory | Holds exact pins separately from the version ranges in `pyproject.toml`. |
| `configs/experiments/collection_targets.yaml` | The LOCKED quotas are shared by all slots; keeping them in one file prevents per-slot drift. |

## Configuration flow

```
YAML files --(loader: UTF-8, duplicate-key check)--> dicts --(pydantic, extra=forbid)--> config models
   --(registry: ids == file names, alias uniqueness, adapters exist, profile/model compatibility,
      experiment slots, quota recomputation)--> Registry (+ per-file SHA-256 and a combined config digest)
```

Config discovery: explicit `--config-dir`, then `$SELFCORR_CONFIG_DIR`, then the checkout containing the package,
then a `configs/` next to a `pyproject.toml` in the current directory or a parent.

## Registries

* **Datasets:** id, aliases (case/punctuation-insensitive lookup: `DeepMath-103K` -> `deepmath_103k`), role
  (`discovery`, `discovery_backup`, `classifier_eval`, `steering_eval`), protection flags, pinned source (Hub repo +
  40-hex revision, or procedural package + tag commit), field mapping, license, sizes, exclusion rules, known issues.
  Protected roles must forbid training and hyperparameter selection and list protected splits.
* **Models:** role (`subject`, `annotator`, `embedding`, `test`), pinned revisions for research models,
  architecture (verified for the subject), sampling defaults, chat-template suffix. Test models are random-init only.
* **Profiles:** `test`, `pilot`, `full` with mode-specific rules (see safety gates).
* **Experiments:** seven slots with distinct owners; `dataset` stays `null` until D-001 is decided;
  `candidate_datasets` encode only the stated E01/E02 constraint.
* **Adapters:** `selfcorr.data.adapters.ADAPTERS`; every dataset must name a registered adapter of the right kind.

## Data contracts

| Record | Key fields | Invariants enforced locally |
|---|---|---|
| `ProblemRecord` | stable id, source dataset/revision/config/split/row, question, reference answer/solution, topic, difficulty (+ scale), duplicate/template group, owner, split, protected flag, source metadata | protected problems never in train/validation/test and never owned; discovery split members have a duplicate group; exclusions carry reasons |
| `GenerationTrace` | exact prompt/generated token ids, text, model/tokenizer revisions, sampling, seed, sample index, template id, backend, precision, length, termination, truncation, runtime, error | length = token count; truncation iff max-tokens/context-limit termination; scripted backend only for synthetic; scientific traces pinned |
| `AnnotationRecord` | linked `CorrectionEvent`s (error / recognition / attempt / success spans with char and token offsets, outcome, confidence), final-answer check, trace class, truncation, policy reference, uncertainty, review status, judge provenance, guideline version | class definitions; final correctness independent of success; mixed/uncertain/truncated-negative cases need `label_policy_id`; causal span order; mock judge only for synthetic |
| `ActivationRecord` | trace, model revision, layer, hook site, positions, event-relative positions, missing mask, extraction config, precision, shape, storage ref, checksum | layer < num_layers; shape = [positions, hidden]; present positions inside the sequence and the forward context |
| `ProbeRecord` | training datasets, model revision, layer, hook site, position label, probe kind and offset, split manifest + hash, normalization, regularization, coefficients, bias, direction method/id, metrics | predictive probes read strictly before the event; normalization on train; selection never on test; training and external-eval datasets disjoint |
| `EvaluationRecord` | condition, steering spec (direction, layer, coefficient, scaling, timing, scope), benchmark problem, partition, seed, generation config, output trace, outcomes, runtime, compute | baseline has no steering; steered/control conditions need a spec |
| `RunManifest` | run id, status, mode, profile, dataset, experiment, config digest + per-file hashes, models, stages, gates, namespace, run path, git, environment | namespace matches mode; dry runs are `planned`; running/completed runs have no failed gates; scientific runs need clean committed code |

All records share `RecordProvenance` (run id, commit, dirty flag, config digest, timestamp, namespace, synthetic
flag): synthetic records are confined to the `test` namespace; scientific records need a clean commit and config
digest. Cross-record checks (`contracts/checks.py`): group-disjoint splits, traces follow their problem's split,
annotation offsets lie inside the trace and quoted text matches, protected datasets never in probe training data.

**Versioning:** each record declares `schema_name` and `schema_version`. `load_record` refuses newer versions,
upgrades older ones through registered single-step migrations, then validates.

## Identifiers

`<prefix>_<24 hex>` = first 96 bits of SHA-256 over canonical JSON of `{"kind", "payload"}` (sorted keys, no
whitespace, no NaN, string keys only). Problem ids hash (dataset, source revision, config, split, row id); trace ids
hash (problem, model revision, template, sampling, seed, sample index). Run ids are
`run_<UTC timestamp>_<config digest[:8]>_<random 24 bits>`.

## Artifact layout and namespaces

```
$SELFCORR_ARTIFACT_ROOT/
  test/<experiment key>/runs/<run id>/{manifests,problems,traces,annotations,activations,probes,...}
  scientific/<experiment key>/runs/<run id>/...
  technical/<experiment key>/runs/<run id>/...      (TV-I2.1; never a source of research material)
```

The experiment key is the slot id, or `unassigned_<dataset>` for test runs before ownership is decided. Paths in
records are validated relative POSIX paths (no absolute paths, drive letters, backslashes, `..`, Windows device
names). Writers refuse to overwrite existing files.

## Safety gates (`orchestration/gates.py`)

| Gate | test | pilot | full |
|---|---|---|---|
| dataset role | discovery or backup (warn) | discovery; backup only with `--use-backup`; protected always refused | same as pilot |
| experiment assignment | warn if unassigned | **must be assigned** | **must be assigned** |
| model weights | test models only (`guard_model_load`) | research models only | research models only |
| authorization | none | `--authorize-pilot` | `--authorize-full <assigned experiment id>` |
| resume | refused (not supported) | allowed | allowed |
| persistent storage | default `./artifacts` allowed | explicit root outside the checkout | explicit root outside the checkout |
| resource budget | n/a | wall-clock, GPU and storage budgets set | same |
| candidate pool | warn if empty | procedural generators required | warn below 50,000 |
| network | **enforced**: `execute()` blocks Python sockets/DNS and sets HF offline mode | allowed | allowed |
| generation context | n/a | `max_prompt_tokens + max_new_tokens` <= subject positions | same |
| annotation context | n/a | trace + prompt + overhead fits the judge (fails today, D-055) | same |

`execute(plan)` enforces the gates and then calls each stage; in Stage 1 every stage after configuration validation
raises `StageNotImplementedError` naming its roadmap stage.

## Data layer (Stage 2)

```
src/selfcorr/data/
  budget.py          DataBudget, ByteMeter (pre-authorizes every network range request), disk checks
  access.py          HubSource (metered huggingface_hub reads, revision verification, bounded retries, error
                     mapping, token scrubbing), SnapshotSource, FixtureSource
  readers.py         Parquet footer layout + row-group reads (pyarrow), sequential-chunk JSONL/CSV readers
  adapters.py        TableAdapter (config-driven) + 8 dataset-specific adapters; Draft objects
  answers.py         Math-Verify worker process (per-item timeout, restart), answer classification
  eligibility.py     accepted / rejected / quarantined / unsupported with reasons
  standardize.py     Draft -> ProblemRecord v2 (protection, role, clearance from the registry)
  store.py           data-root layout, atomic checksummed shards, checkpoints, SQLite work DB, status
  pipeline.py        sample/full preparation with resume and reports
  provision.py       full-download plan, authorization, snapshot_download, verification
  dedup_interface.py candidates for Stage 3 (registry-derived protection)
src/selfcorr/data_cli.py   `selfcorr dataset list|inspect|sample|validate|prepare|provision|status|report|parity`
src/selfcorr/testing/dataset_fixtures.py   synthetic rows in every dataset's real schema
```

Access paths are explicit and never substituted: `--online` (bounded live reads), `--fixture DIR` (offline tests,
records marked synthetic), a provisioned snapshot (`prepare`), or local generation (Reasoning Gym). New contracts:
`ProblemRecord` v2 (migration from v1 registered) and `DatasetManifest` v1. Exit code 5 = upstream blocked or
unavailable.

## Integrity rules added in Stage 1B

* Record ids are bound to content: `ProblemRecord.problem_id` and `GenerationTrace.trace_id` must equal the ids
  recomputed from their fields.
* Protection is derived, not declared: `contracts.checks.check_problem_against_registry` compares each problem's
  `protected_evaluation`, owner and source revision with the registry. Every ingesting or splitting stage must call it.
* `collection_targets.yaml` holds a locked `protected_evaluation_datasets` list that must match the dataset flags.
* Manifests verify `config_digest` against `config_files`, and the digest prefix embedded in the run id.
* `pydantic.BaseModel.model_construct` (which skips validation) is banned in `src/` by a hygiene test.
* The CLI forces UTF-8 output (configs contain non-ASCII special tokens).

## Hook semantics (D-022, pending validation)

`resid_post` at layer L is the output hidden state of decoder layer L (zero-based) for every layer, i.e.
`model.model.layers[L]` output; for the last layer this is before the final RMSNorm. In HF `output_hidden_states`
this equals `hidden_states[L + 1]` for L < n-1, but HF hidden states do not reflect forward-hook edits, so steered
activations must be read with hooks. Positions index `prompt_token_ids + generated_token_ids`.

## CLI

```
selfcorr list {datasets,models,profiles,experiments,stages,adapters} [--role R] [--json]
selfcorr show {dataset,model,profile,experiment} ID [--json]
selfcorr validate | quotas
selfcorr plan --dataset D --mode {test,pilot,full} [--resume] [--authorize-pilot] [--authorize-full EXP]
              [--use-backup] [--artifact-root DIR] [--manifest-out FILE] [--json]
selfcorr run  (same options) [--dry-run]
python -m selfcorr.run --dataset D --mode M ...        # same as `selfcorr run`
```

Exit codes: 0 success, 2 configuration/data error, 3 refused by a safety gate, 4 stage not implemented, 5 upstream unavailable, 6 incomplete result (`dedup acquire`, `dedup characterize`).

## Extension points

* New dataset: add a YAML file (and an adapter only for a new layout).
* New record version: bump the `schema_version` literal and register a migration from the previous version.
* New stage: implement it, flip `implemented` in `orchestration/stages.py`, add tests.
