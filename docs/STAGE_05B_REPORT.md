# Stage 5B Report — External Annotation Resources and Human Validation Infrastructure

Date: 2026-11-30. Scope: Stage 5B only. Stage 5C (judge evaluation, metrics, acceptance) was not started. Nothing was
committed or pushed.

## 1. Initial state

- `main` = `origin/main` at `ca6c119`. This is the Part 0 rewrite of Stage 4/5A without co-author trailers, pushed by
  the repository owner. The working tree was clean.
- Environment: Windows 11, Python 3.12.10 `.venv`, pydantic 2.14.3, numpy 2.5.5, torch 2.14.0+cpu,
  transformers 5.20.2. No new dependencies.
- Baseline: 527 passed, 1 skipped (Stage 5A report §10).
- Hygiene fix requested with Part 1: `STAGE_01_VERIFICATION_REPORT.md` no longer names the machine-specific
  interpreter path. It now states the verified version (Python 3.12.10, CPython 64-bit, per-user python.org
  install, Windows 11). Generic `%LOCALAPPDATA%` references in the Stage 1/2 reports are not personal and were kept.

## 2. Implemented

| Area | Files |
|---|---|
| External record contract | `contracts/external_annotation.py` (`external_annotation` v1) |
| Reasoning sources, intervention provenance | `contracts/reasoning_source.py`; `annotation/sources.py` (natural-quota guard) |
| Human-validation contracts | `contracts/human_validation.py`: `candidate_screening`, `sample_set`, `assignment_plan`, `human_annotation_submission`, `annotation_adjudication` (all v1) |
| External adapters | `annotation/external/{common,prm800k,processbench,reasoningflow,spare,roles}.py` |
| Screening, sampling | `annotation/screening.py`, `annotation/sampling.py` |
| Human workflow | `annotation/human/{assignment,tasks,store,adjudication,label_studio}.py`; `annotation/validation_config.py` |
| Additive changes to existing files | `JudgeRef` accepts `backend_kind: human` with `annotator_id`; model-judge requirements are unchanged and existing records still validate. New id kinds in `storage/ids.py`; `LeakageError`, `IndependenceError`, `ExternalResourceUnavailable` in `errors.py`; contract exports |
| Config | `configs/annotation/external_resources.yaml` (schema 2: separate data revision and licence, file pins, protected overlap, adapter status); `configs/annotation/human_validation.yaml` |
| Docs | `ANNOTATION_RUBRIC_DEV.md` (moved to `docs/rubrics/rubric-dev-v1.md` in Stage 5C); this report; Stage 5B data audit in `ANNOTATION_UPSTREAM_AUDIT.md`; D-110 … D-118 in `RESEARCH_DECISIONS.md`; `ANNOTATION_METHODOLOGY.md` §7/§9; README status |
| Tests | `tests/unit/test_{external_adapters,external_roles,screening_sampling,human_assignment,human_tasks_adjudication}.py`; `tests/end_to_end/test_stage5b_smoke.py`; `tests/realdata/test_external_annotation_samples.py` (network); fixtures `testing/external_fixtures.py` |

Portability for the planned repository migration:
- configs are found via `find_config_dir` and `SELFCORR_CONFIG_DIR`;
- no absolute or machine paths in code, configs or docs;
- external data is read only from caller-supplied local paths;
- every record is self-describing (schema name and version, pins, provenance).

## 3. External resources, licences and mapping limitations

| Resource | Code (revision, licence) | Data (revision, licence) | Status | Key limitations (recorded per record) |
|---|---|---|---|---|
| PRM800K | openai/prm800k `7ecc7947`, MIT | same repo, Git LFS; MIT | adapter `prm800k-map-v1` | −1 does not separate original from propagated errors and carries no recovery information. Phase 2 steps after the first error stay `unannotated`. Neutral 0 is unmapped. Non-chosen completions are kept as alternatives. Labeller-written steps are marked `author: human`. Labellers saw the reference. `give_up` rows without a path are reported in `ctx.skipped`. |
| ProcessBench | QwenLM/ProcessBench `e8024636`, none declared | Hub `Qwen/ProcessBench` `3bdcd537`, Apache-2.0 | adapter `processbench-map-v1`; reserved for independent evaluation | Earliest error only. Later paragraphs are unannotated (`prefix_validity`). No recovery may be inferred. No-error cases (−1) and `final_answer_correct` are preserved separately. |
| ReasoningFlow | jinulee-v/reasoningflow `4087f15e`, none declared | Hub `0b98f82b`, Apache-2.0 | adapter `reasoningflow-map-v1` | No validity labels; discourse labels are behaviour *cues* only. Reflection ≠ recognition; backtracking ≠ recovery; `validate:attack` does not say which node is wrong. 31 traces are human-annotated and 1,260 Gemini-annotated (recorded per record). The served field names differ from the dataset card; the adapter refuses the card names. |
| SPARE | UKPLab `d1076e02`, Apache-2.0 | **no annotation corpus released** (only two trained PRMs) | no adapter; reference-guided baseline | No replacement corpus generated, and availability never assumed. |

Redistribution status is recorded per record (`permitted_with_notice` for the three adapted datasets). The project
still redistributes nothing and vendors nothing (D-107, D-111).

**Protected overlap.** PRM800K test splits are the MATH-500 source. ProcessBench `gsm8k`/`math`/`omnimath` derive from
protected GSM8K / MATH-500 / Omni-MATH. Records from these splits, and records matching caller-supplied protected
problem keys, never reach calibration or judge development. Under the provisional `exclude` policy they are dropped
entirely (D-112: whether they may serve *independent judge evaluation* is OPEN).

Matching is exact-normalized; near-duplicates need the global dedup run, which was not executed in Stage 5B.

## 4. Upstream reuse

- No code, prompts or data were vendored or copied.
- Formats were implemented from the audited documentation and bounded real reads.
- Test fixtures are hand-written rows in those formats.
- Reused in-house infrastructure: Stage 5A evidence resolution, token alignment and the `TraceAnnotation`
  contract (human responses use the judge response schema); Stage 4 scripted generation in the smoke test; the dedup
  `HashingEmbedder`/`SentenceTransformerEmbedder` interface for diversity sampling.

## 5. Human annotation interface assessment (Label Studio, Apache-2.0; checked against the official docs; not installed)

| Requirement | Label Studio Community | Our handling |
|---|---|---|
| Exact text spans | Yes: `<Paragraphs>` + `<ParagraphLabels>` export paragraph index + offsets | Converted to segment + quote + occurrence, then resolved by Stage 5A code |
| Multiple linked events, three dimensions | Labels for all 20 kinds; labelled `<Relations>` between regions | Generated config |
| Noncontiguous evidence | No (one region = one contiguous span) | Regions sharing a per-region `event_id` form one event |
| Error dependencies, recognition/attempt/recovery links | Relations between regions only | Region-less outcome events and their relations go in task-level text boxes |
| Uncertainty, abstention | Per-region choices, task-level choice | `annotator_uncertain` flag; abstention with a reason |
| Independent annotations, overlap, hiding others, reviewers, agreement | **Not in Community** (Starter Cloud / Enterprise) | Our backend: assignment plans, blind export, reveal-after-all-submitted, adjudication. One LS project per participant |
| Long traces | No documented limit; not measured | Pilot item |
| Export/import | JSON export with `lead_time`, `completed_by`, timestamps | `from_label_studio` → `HumanResponse` → same validation path |

**Requirements before any install.** Label Studio 1.23.2 (Python ≥ 3.10, 72 MB wheel) has 60 direct dependencies,
including Django 5.2, uwsgi, redis/rq, boto3, Azure and Google cloud SDKs, `openai`, pyarrow < 25 and `pytz<2023`.
It needs a separate virtualenv or Docker, not the project environment.

**Recommendation:** the native JSON task/response format is primary. Label Studio is optional, as a span editor
(D-117). The generated config and the importer follow the documented export format but **were not validated against
a running instance**; a one-task pilot export is needed. No custom frontend was built.

## 6. Candidate screening, sampling and assignment

**Screening** (`candidate-screening-v1`) flags ten categories:
- successful direct repair, successful alternative recovery, failed attempt, harmful revision;
- implicit recognition, propagated error, rejected exploratory hypothesis, multiple independent errors;
- truncation, long-distance correction.

The signals come from:
- metadata;
- correction and exploration cues;
- explicit arithmetic claims with exact rational re-evaluation;
- contradictory values for the same expression;
- optional preliminary judge annotations and their disagreement;
- correction distance.

Output is never ground truth (`is_ground_truth: false`). Precision and recall are unknown until human review.

**Sampling:**
- seeded SHA-256 order;
- simple/stratified random sampling with `n/N` and `n_h/N_h` relative to a recorded frame;
- enrichment and active development with selection reasons and *no* inclusion probabilities;
- optional diversity selection with an embedder;
- `check_sample_isolation` refuses any unit or group overlap between development and acceptance;
- sources are never mixed.

**Assignment:**
- deterministic and flexible in participant count, with exact workload balance;
- pairings spread across all participant pairs (7-person plan: all 21 pairs, 16–18 items each);
- purposes are disjoint, and acceptance is group-disjoint from calibration, reliability and development;
- the per-participant budget is recorded as a planning number, and deviations give a warning only.

Illustrative 7-participant configuration: 200 assignments per participant.

| Purpose | Assignments | Unique traces |
|---|---|---|
| Calibration (shared) | 140 | 20 |
| Reliability (shared) | 140 | 20 |
| Development (paired) | 280 | 140 |
| Acceptance (paired) | 700 | 350 |
| Rare-event audit (paired) | 140 | 70 |
| **Total** | **1,400** | **600** |

**Tasks, independence and adjudication:**
- Blind tasks contain the problem, the complete numbered trace and permitted reference only. `assert_blind` refuses
  judge, screening, sampling, other-annotator, adjudication, trace-id and intervention keys.
- Reveal and adjudication wait for all assigned submissions; originals are append-only and hash-checked.
- Adjudication requires a mathematical justification per decision and produces a *new* annotation. Unresolved →
  none; partial → `disputed`; uncertain stays uncertain.

**Intervention traces** carry `InterventionProvenance`. The condition is hidden from annotators (inserted text
remains visible), and `count_natural_quota` refuses them and external records.

## 7. Tests

- Targeted (new Stage 5B files plus the Stage 5A annotation, ids, contracts and hygiene tests): **195 passed**.
- Complete offline suite: **593 passed, 1 skipped, 20 deselected** (97.8 s).
  - The skip is the existing pycosat/Reasoning Gym block.
  - The deselected tests are network-marked; 3 are new.
- 66 new offline tests:

| File | Tests |
|---|---|
| External adapters | 14 |
| Roles and leakage | 7 |
| Screening and sampling | 19 |
| Assignment | 11 |
| Tasks, Label Studio, independence and adjudication | 14 |
| End-to-end smoke | 1 |

- The end-to-end smoke test runs: Stage 4 scripted generation → screening → active/probability/enrichment sampling →
  assignment → blind export → independent native and Label Studio responses → evidence and token validation against
  the generation record → adjudication → validated, adjudicated `TraceAnnotation` → population.
- Network run (bounded real samples, pytest temp dir only): **3 passed**.
  - ReasoningFlow test prefix ~0.4 MB;
  - ProcessBench `gsm8k` complete, 0.57 MB;
  - PRM800K `phase1_test` prefix 0.3 MB.
- The real data exposed a PRM800K `give_up` row with no reasoning path. It is now recorded as skipped instead of
  failing the file.
- An ad-hoc run on a 0.8 MB PRM800K `phase2_test` prefix converted 132 records and kept 1,379 post-error steps
  `unannotated`.

## 8. Remaining scientific decisions and production blockers

- **OPEN:**
  - D-019 acceptance thresholds and metrics (Stage 5C);
  - D-112 use of protected-overlap external records for independent judge evaluation (provisional `exclude`);
  - production judge (D-011/D-105), reference condition (D-101), long-context strategy (D-055), horizons and anchors
    (D-021/D-023).
- **Provisional:** screening heuristics and the long-distance threshold; the 200-assignment planning budget and the
  allocation; role fractions; rubric `rubric-dev-v1`, which is **not human-validated**.
- **Before production use:**
  - global deduplication (near-duplicate external/protected/discovery overlap; exact-normalized only today);
  - D-001 dataset ownership;
  - real Stage 4 generations on GPU;
  - a Label Studio pilot export, if Label Studio is used at all;
  - the calibration round itself;
  - human-reviewed few-shot examples drawn from the calibration role.
- Human annotation of *external* items (e.g. PRM800K as calibration items) is not supported by `TraceAnnotation`,
  which needs subject-model token coordinates. External items serve as rubric examples and judge evaluation data;
  extending human tasks to them needs a char-only annotation variant (not built).
- Intervention traces: compatibility is through `GenerationTrace` plus `InterventionProvenance`. The other team's
  record format has not been seen; an adapter may be needed once it exists.

## 9. Verdict

**CONDITIONAL GO** for Stage 5C development. The infrastructure is complete offline and checked on bounded real
samples. Scientific use still requires:
- the OPEN items above;
- global deduplication;
- a human calibration round on `rubric-dev-v1`;
- validation of the chosen interface on a pilot export.
