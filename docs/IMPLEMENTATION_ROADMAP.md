# Implementation Roadmap

> **M1 (2026-12-05):** the approved implementation order is now M0-M8 (D-154). The numbered stage table below is
> the historical stage roadmap (Stages 1-13; Stages 1-5D are complete). Rows describing seven experiments, per-experiment quotas, 1,120/224
> classifiers, vLLM generation, replay-based extraction and per-DTM SAEs are superseded (D-133..D-152).

| Checkpoint | Objective | Status |
|---|---|---|
| M0 | Baseline audit and migration specification | done (`docs/M0_BASELINE_AUDIT_AND_MIGRATION_REPORT.md`) |
| M1 | Decision register and shared data contracts (incl. M1.1 corrections) | done, accepted by the owner (`docs/M1_DECISION_REGISTER_AND_CONTRACTS_REPORT.md`, M1.1 section) |
| M2 | Stage 3 revision: master discovery pool, global deduplication, research-role assignment | implemented offline incl. M2.1 corrections, accepted (`docs/M2_MASTER_DISCOVERY_POOL_AND_DEDUP_REPORT.md`); no production dedup |
| M3 | Stage 4 revision: Transformers-only generation, attempts, RNG policy, continuation | implemented offline incl. M3.1 corrections (owner decisions D1-D5 = D-194..D-198; C1-C8 = D-199..D-205) and the M3.1 final closure (F1-F4 recorded; legacy research-model loading fail-closed; D-206, D-207), accepted (`docs/M3_TRANSFORMERS_GENERATION_AND_EXECUTION_REPORT.md`, M3.1 section); no pinned-model, pilot or production generation |
| M4 | Stage 6A: original activation capture | **accepted and published** (owner decisions D1-D7 = D-208, D-209, D-215, D-211, D-216, D-217, D-214; engineering D-210, D-212, D-213, D-218; M4.1 corrections D-219; commit 2fc7ddf; `docs/M4_ORIGINAL_ACTIVATION_CAPTURE_REPORT.md`); offline tiny CPU fixtures only; no pretrained-model, GPU or production capture |
| M5 | Stage 6B: transactional activation storage | implemented offline (owner decisions D1-D10 = D-220..D-229, incl. the M4.1 deferred cases A and B; engineering D-230..D-233), accepted (`docs/M5_TRANSACTIONAL_ACTIVATION_STORAGE_REPORT.md`); local reference backend, synthetic and tiny-model data only; production format, provider, sizes and codec OPEN; no GPU, pretrained model or production collection; M5-P1 storage diagnosis (`docs/M5_STORAGE_PERFORMANCE_INVESTIGATION.md`); M5-P2 storage optimization and commitment integrity (P1-D1..P1-D6 = D-234..D-239, corrections C1, C2 = D-240, D-241; `docs/M5_P2_STORAGE_OPTIMIZATION_REPORT.md`): grouped commitment supported with provisional offline bounds, production policy OPEN, accepted |
| M6 | Stage 5/6 integration: annotation, collection and retention | implemented offline, accepted (owner decisions M6-D1..M6-D12 = D-246..D-257; engineering D-258..D-263; M6.1 corrections D-264..D-271; M6.2 corrections D-272..D-283; M6.3 corrections D-284..D-286; `docs/M6_ANNOTATION_COLLECTION_RETENTION_REPORT.md`). D-281 owner-approved (M6.3) as the offline M6 judge-acceptance mechanism: genuine scientific judge acceptance (acceptance-result workflow, frozen evaluation configuration, independent results, thresholds) is deferred to the post-M8 experimental preparation and is not an M6 acceptance blocker. D-206 mechanism implemented (indexed store); production requirement preserved. D-207 reuse implemented. Synthetic and tiny-model data only; no production annotation, collection, human campaign or release; release execution unavailable |
| M7 | Stage 6C: downstream compatibility and instrumentation | implemented offline; M7.1 review corrections C1-C10 implemented (D-304..D-314; refined D-302 owner-approved); M7.2 review corrections R1-R4 implemented (D-315..D-319); M7.3 review corrections F1 and F2 implemented (D-320, D-321); accepted (owner decisions M7-D1..M7-D12 = D-287..D-298; engineering D-299..D-303; `docs/M7_DOWNSTREAM_COMPATIBILITY_AND_INSTRUMENTATION_REPORT.md`). Offline engineering only: verified downstream consumption, streaming, weighting, normalization, contrastive and coordinate mathematics, temporal and retention coverage, SAE membership consumption, intervention provenance and computational instrumentation on synthetic and tiny-model data. No classifier or SAE training, steering, final scientific evaluation, pretrained model, GPU or release; the `annotation.costs` circular import is fixed (D-298) |
| M8 | Integrated offline validation and release audit | implementation and offline verification complete; independent acceptance and owner publication pending; scientific production NO-GO (owner decisions D-322..D-333; engineering D-334..D-345; M8.1 review corrections C1-C7 implemented, D-346..D-353; M8.2 review correction R1 implemented, D-354; `docs/M8_INTEGRATED_OFFLINE_VALIDATION_AND_RELEASE_AUDIT_REPORT.md`). Last offline milestone of Stage 6 |

**Mandatory production deduplication readiness checkpoint (D-185):** before full-scale scientific deduplication
(not before offline M3): approved inventory, current revisions/licences, protected sources, retrieval recall and
thresholds, accepted verification methodology and verifier, grouping, uncertainty and reference policies,
production-scalable release construction and bounded-memory validation, validated semantic retrieval, bounded
real-data profiling (D-186), verification volume/cost and trusted authorization; also (final M2.1 review) the
integrity and completeness of the authoritative collected/intermediate database state on resume, and upstream-schema
verification that adapters preserve all task-defining context (the offline classifier is not proof of completeness).
It does not reorder M3-M8.

**Production collection-readiness prerequisites (M3.1 final review):** before bulk scientific natural collection
(not before offline M4-M6): indexed authoritative assignment, attempt and acceptance lookup with bounded processing
that preserves protocol-level uniqueness, retry history, integrity and resume guarantees, with a review of the other
repeated history scans (D-206; the current filesystem store scans every assignment record per insertion and is
accepted for bounded offline development only); a validated authority-transfer or shared-authority mechanism before
any distributed collection (D-199, F1); a versioned procedure for unresolved completion evidence and an investigation
of technical-failure and unresolved-completion selection bias (D-202, F2); the retry RNG policy and limit (D-196); the
capture-failure policy (D-198, refined by D-208/D-209/D-211 in M4; auxiliary eligibility of partial captures D-215 and
selection-bias analysis D-214 remain OPEN); durable activation storage (implemented offline in M5; production format and provider OPEN, D-220); trusted owner authorization (mechanism implemented in M8, D-327; the owner identity is not enrolled; the production trust and accounting directories, D-338 and D-346, are not prepared).

**Post-M8 scientific workflow (M6-D2, D-247).** Each step needs its own authorization. No step requires a later
step's result:

1. Technical validation of the pretrained model, tokenizer, capture and execution configuration (validation levels 2-3, D-153).
2. A pilot of about 2,000 questions, under the approved pilot design (D-142). It does not need an accepted judge.
3. Human calibration, independent annotation and adjudication on pilot traces.
4. Judge development, on development groups only.
5. Frozen independent judge acceptance, on protected acceptance groups that never develop the judge.
6. Pilot annotation completion and adequacy review. Task targets are set from pilot measurements (D-252).
7. Separately authorized production collection and annotation, in predetermined order and completed rounds.
8. Separate downstream classifier evaluation (natural and nested balanced final evaluation; D-250).

**Current plan of the first pilot (recorded in TV-1-P6/GD-P1; plans, no quotas and no selection).** The first pilot starts with about 2,000 eligible, globally deduplicated questions. *Version 0 of the
human annotation plan:* seven annotators, among them Rastin and Kevin, with 100 assignments each at first: 700 assignments, which are not necessarily 700 different trajectories. The first calibration uses
genuine trajectories of the pilot, with independent annotation and the existing adjudication. Development and independent acceptance use separate groups. The positive, negative and relevant conditional populations of
P1-P5 are evaluated separately; P3 and P5 need populations with an active error. More is annotated only where measurements show too little coverage or reliability.

**Decisions of the researcher after the first characterization (GD-P2.1; recorded, not implemented unless said).**

| Decision | Content |
|---|---|
| GD-D1 | The pilot of about 2,000 questions is stratified in proportion to the NuminaMath collections (`source` field), with proportions from the *globally deduplicated eligible* population, not from the preliminary candidates. Leakage groups stay whole, the selection is blind to outcomes, the random draw is deterministic, inclusion probabilities are recorded, results are reported per collection, and each canonical question gives one accepted generation. A collection is not a measure of difficulty, and no collection gets an artificial minimum. No sampler and no selection exist yet. |
| GD-D2 | DeepMath and DeepScaleR stay pending and inside deduplication. The recovery of their provenance is deferred; a matching NuminaMath record never transfers its provenance to them. |
| GD-D3 | Yes/no and true/false answers are outside V0 generation and stay in characterization and contamination screening; later research with them stays possible. The words were refused already; the marks (√, ×) are refused since GD-P2.1. |
| GD-D4 | Text identity is not task identity: see section 0 of `DATASET_PROVISIONING_GUIDE.md`. |
| GD-D5 | 30 preliminary candidates of the corrected characterization are drawn for reading (`scripts/gd_candidate_audit.py`), beside the 90 worksheet rows that exist and stay as they are. |
| GD-D6 | Memory optimization of the answer process and more reporting about interrupted runs are deferred. |
| GD-D7 | Later, one embedding may serve several records only where the *complete embedding input* is identical (text, instruction, model, revision and settings). Each record keeps its identity, task context and protected relationships. Equality after normalization alone establishes neither equivalence nor safe reuse. Not implemented. |
| GD-D8 | Unchanged: at most 4,096 rendered prompt tokens without truncation or rewriting, one accepted natural generation per canonical question, precedence of protected matches, blocking of whole groups, the technical-validation policies, and the annotation plan above with independent human annotation and P1-P5 coverage. |

**Version 0 deduplication (GD-I2, corrected by GD-I2.1 and GD-I2.2; D-355 to D-367).** V0 discovers in NuminaMath-1.5 only; DeepMath is the preferred later expansion and DeepScaleR is retired from active V0 (this replaces the plan of GD-D2 for V0,
its rule about provenance stays). The infrastructure is built and shown offline on synthetic data. Still to be decided and permitted one by one: BGE-M3 files, retrieval qualification, processing by an external provider for each source,
verifier qualification, full retrieval, full verification, the scientific release, and then the pilot. Order and commands: section 11 of `GD_I2_PRODUCTION_DEDUPLICATION_AND_RELEASE_REPORT.md`.

Work that can proceed in parallel: the D-185 deduplication checkpoint, step 1, target-storage validation and the design
of step 3. Blocked work: step 2 needs step 1, target-storage validation and a deduplication release with assigned roles;
step 4 needs step 3; step 5 needs step 4; step 7 needs steps 2, 5 and 6. Before the first scientific run the owner
installs a trusted identity and signs a bounded plan for that run (D-327).

Each checkpoint needs explicit owner authorization. Pretrained-model validation, GPU execution and the ~2K pilot need
separate authorization (validation levels 2-4, D-153).

## Historical roadmap (Stages 1-13)

Stage 1 (this foundation) is complete when its CPU suite has passed twice; see `docs/STAGE_01_REPORT.md`. Each later
stage ends with a gate; do not start a stage whose predecessor's gate has not passed. Stage numbers match
`selfcorr.orchestration.stages.ROADMAP`.

Project stage numbering vs roadmap numbering: project "Stage 2" = roadmap stage 1 below (dataset adapters); its
status is in `docs/STAGE_02_REPORT.md` (implemented; 12/14 sources validated on real samples; Big-Math gated and
Reasoning Gym platform-blocked).

| # | Stage | Deliverables | Gate |
|---|---|---|---|
| 1 | Real dataset adapters and bounded sample validation | Implement the 9 registered adapters; `network`-marked tests that fetch at most a few hundred rows per source at the pinned revision (single-file downloads where possible); apply exclusion rules; fill `unique_questions` where measurable; authenticated access to Big-Math; Reasoning Gym generator selection (D-045) | every source (incl. backup and evaluation) yields valid `ProblemRecord`s; field mappings confirmed against real rows; dataset audit updated |
| 2 | Global deduplication and protected evaluation registry | Exact dedup + candidate retrieval (DataTrove MinHash by default, native for comparison; BGE-M3 pinned and hash-verified, exact torch/numpy top-k), all candidates decided by an OpenAI-compatible judge; sequential GPU phases; final release only from a complete, fully verified run (D-069, D-073); protected precedence; duplicate/template group ids; D-008 decided | planted-duplicate tests pass; overlap report reviewed; protected sets frozen with hashes |
| 3 | Lightweight transformer models and controlled fixtures | Tiny random Llama (4L/64, 32L), offline tokenizer, ported CPU hook/extraction tests from the previous repo on the new stack; all controlled fixtures listed in `TESTING_STRATEGY.md` | transformer-operation tests pass on CPU; fixtures validate against contracts |
| 4 | Generation and annotation | vLLM natural generation with exact ids, seeds and truncation status; Qwen3-32B judge with structured output parsing (malformed-response handling); Math-Verify final answers; human-annotation tooling; annotation guideline v1 (D-014, D-015) | judge reliability vs human labels meets D-019 thresholds on a pilot sample |
| 5 | Activation extraction, replay and storage | Exact-token HF replay, all-layer `resid_post`, BF16 storage (D-041), checksums, missing masks | replay matches capture within tolerance; storage round trip bit-exact |
| 6 | Residual-stream linear probing and CAA | Five probe tasks P1-P5 (D-074) over all 32 layers and seven experiments: 1,120 classifiers per extraction position (224 for P1) before additional configurations; label definitions, horizons, populations and matching rules OPEN; per-layer probes, grouped CV, raw-space directions, difference-of-means/CAA directions, controls (shuffled labels, correctness direction) | planted-direction recovery on fixtures; leakage checks; positions/horizon decided (D-021, D-023, D-027) |
| 6b | Custom SAEs and feature analysis (in scope before DTM release, D-050, D-075) | Shared, configurable SAE training infrastructure; SAEs on layers selected from the stage-6 probe analysis, one per DTM; probes on SAE latents; individual feature activation analysis; temporal feature ordering; feature-level causal interactions; feature ablation, activation patching and restoration; analyses separated for error recognition, correction timing and execution (D-071) | starts only after stage 6 is complete; architecture, sparsity mechanism, training corpus and hyperparameters decided then (DEFERRED); separate SAE-training / discovery / selection / evaluation data (D-079); reconstruction and sparsity checks on fixtures |
| 7 | Steering and causal controls | Steering hooks (fixed previous-repo defects), conditional feature steering triggered by a detected error state (D-070), matched baselines, norm-matched random directions, negative steering, ablation | alpha=0 identity; exact delta; controls matched (D-024) |
| 8 | Optuna optimization | Development-only search, resumable studies | test partitions unreachable from objectives (D-025, D-029) |
| 9 | Evaluation, statistics and visualization | Required design principles D-076..D-089 (no future-token leakage, untouched protected test sets, group isolation, human-validated judge labels, lexical/length/position/difficulty and random-label/direction controls, cross-dataset generalization, unnecessary/harmful correction rates, paired outcome matrices, CIs and multiple-comparison corrections, causal claims only from interventions, behaviour vs mechanism); prompting-based self-correction and computation-matched baselines (D-072), benchmark scoring (sandboxed HumanEval+), paired statistics, multiple-comparison handling, figures, reports | statistics policy decided (D-026) |
| 10 | End-to-end testing across every registered dataset | CPU end-to-end tests over all 14 sources with tiny models and fixtures | green on CI |
| 11 | Full dataset provisioning and real GPU smoke tests | RunPod image, lock file, network volume layout, job queue, smoke sequence in `RUNPOD_DEPLOYMENT_PLAN.md` | smoke checks pass on H100; budgets set |
| 12 | Research pilots | ~200 questions per discovery dataset; correction yield, truncation, operational cap (D-020), annotation reliability | pilot report reviewed; dataset ownership recorded (D-001) |
| 13 | DTM release (after stage 6b SAEs) | Documentation, per-experiment configs, per-DTM SAE training workflow, submission/resume workflow, artifact retrieval | each DTM completes test -> pilot submission unaided |

Decisions that must be made before specific stages: D-001 before any pilot; D-008 before stage 2 completes;
D-014/D-015/D-019 before stage 4 full use; D-021/D-023/D-027/D-028 before stage 6 results; D-024/D-025 before stage 7
evaluation; D-026/D-029 before stages 8-9; D-030 before vendoring code.
