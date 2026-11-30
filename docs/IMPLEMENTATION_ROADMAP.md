# Implementation Roadmap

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
