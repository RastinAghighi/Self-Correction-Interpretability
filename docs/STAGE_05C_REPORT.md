# Stage 5C Report — Annotation Judge Evaluation, Calibration and Production Readiness Infrastructure

Date: 2026-11-30. Scope: Stage 5C only. Stage 6 was not started. Stage 5C is uncommitted. Nothing was pushed.

## 1. Stage 5B commit and starting state

- Stage 5B local commit (authorized): **`706ca56611f4d451b51c372f9f5f034924409915`**.
  - Message: `feat: implement Stage 5B external annotation and human validation infrastructure`.
  - Author and committer: the repository owner's human identity.
  - No trailer or footer (checked).
  - Parent `ca6c119` (= `origin/main`). Not pushed.
  - Before committing:
    - the full suite was re-run: 593 passed, 1 skipped, 20 deselected;
    - the staged diff was scanned for secrets, large or binary files, caches and local paths;
    - automatic AI co-author attribution was confirmed disabled in the local tool settings (outside the repository).
- Environment: Windows 11, Python 3.12.10 `.venv`, pydantic 2.14.3, numpy 2.5.5, torch 2.14.0+cpu,
  transformers 5.20.2; Node.js available (used only by tests). No new Python dependencies.

## 2. Implemented

| Area | Files | Decision |
|---|---|---|
| Semantic vs token annotation | `contracts/semantic_annotation.py`; shared validators extracted from `trace_annotation.py` (behaviour unchanged); `annotation/eligibility.py`; `derive_labels` guard; external human tasks and judge annotation | D-119 |
| Lifecycle, protected diagnostic, freeze | `contracts/annotation_lifecycle.py`, `annotation/lifecycle.py` | D-120, D-123 |
| Annotation interface | `annotation/human/webtool.py`, `webtool_assets/{core.js,tool.html}`, `operator.py`, `scripts/annotation_tool.py`, `docs/HUMAN_ANNOTATION_GUIDE.md` | D-121 |
| Rubric and calibration | `docs/rubrics/rubric-dev-v{1,2}.md` (v1 moved unchanged), `configs/annotation/rubrics.yaml`, `annotation/rubrics.py`, `annotation/rubric_examples.py`, `contracts/calibration.py`, `annotation/human/calibration.py` | D-122 |
| Judge interoperability | `annotation/judging/{capabilities,verifiers,semantic,architectures}.py` | D-124 |
| Long-context strategies | `annotation/judging/strategies.py`; window and global dev templates in `judges.py` | D-125 |
| Interventions | `InterventionProvenance` token fields (additive), `annotation/interventions.py`, `docs/INTERVENTION_RECORD_FORMAT.md` | D-126 |
| Evaluation and statistics | `annotation/evaluation/{matching,metrics,agreement,stats,benchmark}.py` | D-127, D-123 |
| Escalation | `annotation/escalation.py`, `configs/annotation/escalation.yaml` | D-128 |
| Costs | `annotation/costs.py`, `configs/annotation/judge_benchmark.yaml` (dry run, null prices) | D-129 |
| Readiness | `annotation/readiness.py`, `scripts/annotation_readiness.py`, `configs/annotation/{production,validation_status}.yaml` | D-130 |
| Docs | `JUDGE_EVALUATION.md`, `REPOSITORY_MIGRATION_CHECKLIST.md`, this report; D-119 … D-130; methodology §7; upstream audit (Stage 5C section); README | |

Backward compatibility of changed contracts:
- `TraceAnnotation` validation is identical; it is now shared through module functions.
- Submissions and adjudications accept either annotation type (discriminated by `schema_name`).
- Adjudications name `trace_id` or `external_record_id`.
- Intervention provenance only gained optional fields.
- Stage 5B records parse unchanged (tested).

## 3. Reused components

**In-house reuse:**
- Stage 5A evidence resolution, alignment, prompt and response handling and pipeline;
- Stage 5B sampling, assignment, store, adjudication and adapters;
- the Stage 4 scripted generation path (smoke test).

**Upstream:** no code was vendored. GenPRM (`a08da3f6`, MIT) and ThinkPRM (`045b1aed`, MIT) output formats were
read from their source and implemented as parsers. The ThinkPRM padding of post-error steps as incorrect and the
GenPRM in-process `exec` of model code were deliberately **not** reproduced.

**`ppi_py`** (MIT) was assessed and not added (it needs numba, pandas, statsmodels, scikit-learn and gdown). A minimal
PPI mean estimator was implemented instead.

## 4. Human annotation interface

- The canonical JSON format remains primary.
- New: a self-contained offline HTML page (no dependencies or network). It provides:
  - exact quote selection inside numbered segments;
  - multiple noncontiguous quotes per event, onset and confirming quotes;
  - event and relation editing, uncertainty flags and abstention;
  - live contract-rule validation (rules generated from the Python contracts);
  - drafts in local storage or downloadable files;
  - export of `HumanResponse` files.
- Responses are re-validated by the full contracts on import (`scripts/annotation_tool.py import`).
- The adjudication page is released only after every assigned submission exists.
- External records can be annotated semantically (char-only).
- **Tested automatically:** rendering, blindness, script-safe embedding, `node --check` of the page scripts, the
  validation and selection logic under Node, and import/store/adjudication round trips.
- **Not tested:** interactive use in a real browser, and human usability. The manual procedure is in
  `docs/HUMAN_ANNOTATION_GUIDE.md` §3.
- Label Studio is still optional and not installed.

## 5. Judge architectures and capabilities

- The catalogue distinguishes binary validity, step scores, generative critique and structured events. PRMs are
  validity verifiers only.
- Three experimental architectures (unified; structured judge plus verifier; multi-stage) run on scripted fixtures.
- Every response is kept in an `AnnotationDecision`. Disagreement escalates; there is no majority vote.
- External records can be judge-annotated as `SemanticAnnotation`.
- Model identifiers, revisions, prompt, quantization, precision, context, decoding and backend are carried by
  `CandidateJudgeSpec`, `JudgeRef` and the freeze manifest.
- No weights were downloaded, no GPU jobs launched and no API calls made. Production selections are unset.

## 6. Evaluation and statistics

- **Metrics:** per-dimension metrics with deterministic one-to-one matching; multilabel behaviour; per-class
  outcomes and confusion matrices; noncontiguous and token localization; onset and confirmation errors;
  conditional and end-to-end relation metrics; population and P1–P5 agreement (trace annotations with an explicit
  label configuration only).
- **Coverage:** answered-only versus all-items results, so abstention cannot inflate the all-items numbers; repeat
  consistency.
- **Agreement:** κ, α, specific agreement, structured agreement on original annotations.
- **Statistics:** problem-group cluster bootstrap; Wilson intervals; Hájek weighting for probability samples only
  (prevalence refuses enriched samples); paired judge comparisons; sample-size planning; PPI.
- **Separate report kinds:** natural probability, rare-event challenge, development, independent acceptance,
  external diagnostic.
- **Benchmark runner:** factorial grids, repeats, and exploratory and acceptance phases. Acceptance needs a matching,
  intact freeze manifest.

**No results were produced on real data.**

## 7. Long-context strategies

The segmented and hybrid strategies are implemented as experimental options:
- global segment and event ids;
- a ledger for cross-window relations (tested with an error in window 1 repaired in window 4);
- overlap reconciliation;
- final resolution against the full trace;
- per-request context logs;
- deferral on overflow, never truncation.

Hybrid proposals are flagged, never adopted.

Limitations:
- cross-window links depend on the later window's judge using the ledger;
- reconciliation is kind plus overlapping evidence only;
- the outline omits text by design;
- the strategies have not been compared with human annotations.

The production strategy is unset (D-055 open).

## 8. Token-level intervention compatibility

- The provenance records inserted token positions and ids (checked against the stored ids), character spans,
  budget, frequency and model/tokenizer pins.
- Inserted cues are separated from model-generated recognition and reconsideration evidence.
- Conditions are evaluated separately, and intervention traces are excluded from natural quotas and activation
  eligibility.
- Complete blinding is not claimed when the insertion is visible in the text.
- The minimum record format the other team must supply is in `docs/INTERVENTION_RECORD_FORMAT.md`.
- Their repository was not touched.

## 9. Tests (actual results)

- Targeted (new Stage 5C tests plus all Stage 5A/5B annotation, contract, id and hygiene tests): **273 passed**.
- Complete offline suite: **671 passed, 1 skipped, 20 deselected** (131 s).
  - The skip is the existing pycosat/Reasoning Gym block.
  - The 20 deselected tests are network-marked.
- 78 new offline tests, including:
  - the 17 worked-example contract checks;
  - Node-executed browser-logic tests (Node present, so these ran);
  - the Stage 5C end-to-end smoke test: generation → screening → sampling → independent human annotations
    (browser-file and native) → adjudication → candidate judges (two architectures) → lifecycle partition →
    exploratory benchmark → freeze → independent acceptance (matching, metrics, group bootstrap) → readiness
    (production blocked).
- Network: the 3 bounded external-sample tests were re-run and passed.
- Not executed: the other 17 network tests (Hub/tokenizer/dataset checks from earlier stages), all GPU work, and
  any browser or human usability test.

## 10. Remaining scientific decisions (OPEN)

- Production judge and architecture (D-011, D-105, D-124).
- Long-context strategy (D-055, D-125).
- Reference condition (D-101).
- Class-specific acceptance thresholds (D-019).
- Escalation thresholds and random audit rate (D-128).
- Protected-overlap use for the diagnostic (D-112; disabled by default, D-120).
- Anchors and horizons (D-021, D-023), incomplete-trace inclusion (D-102).
- Dataset ownership (D-001).
- Project licence (D-030).
- `rubric-dev-v2` is not human-validated.

## 11. Remaining human, network and GPU validation

- **Human:** a calibration round on `rubric-dev-v2`, real adjudication, browser and usability smoke test, and
  measured agreement before any acceptance thresholds are chosen.
- **Network:** the earlier network-marked suites (not re-run in 5C) and the optional Label Studio pilot export.
- **GPU:**
  - real DeepSeek generation;
  - vLLM detokenization parity and pretrained replay parity;
  - judge deployment validation (quantization, precision, context);
  - measured cost and throughput (Kaggle pilot vs RunPod).
- **Data:** the global dedup final release (near-duplicate protection).

`configs/annotation/validation_status.yaml` records which of these have run.

## 12. Migration readiness

`docs/REPOSITORY_MIGRATION_CHECKLIST.md` lists the checks:
- content to carry over and to exclude;
- reproducibility (constraints, optional Node, config discovery, pins);
- verification (hygiene scan, attribution grep, full suite, CI, readiness report, rubric hash check);
- D-030 must be decided before publication.

All paths are relative or config-discovered, and the rubric hashes are line-ending independent.

## 13. Verdicts

- **Infrastructure: GO** (offline). Every requested component is implemented and tested offline, and the suite
  passes.
- **Scientific production: NO-GO.** `scripts/annotation_readiness.py` reports only `offline_infrastructure` as ready.
  Production annotation is blocked by D-001, D-069, D-019, D-011/D-105, D-055/D-125, D-101, D-104, D-108, D-112,
  D-021/D-023/D-102 and the GPU validations. Synthetic tests cannot clear any of these gates.

## 14. Verification addendum (2026-11-30, before the Stage 5C commit)

**Browser interface.**
- `scripts/make_annotation_demo.py` writes a synthetic demonstration assignment to the git-ignored
  `artifacts/demo/annotation_tool/`: seven items (directly correct; original and propagated error; successful
  correction with noncontiguous evidence; failed correction; harmful revision; several linked events; an external
  record without token coordinates), with pre-made P02 responses.
- `scripts/annotation_tool_headless_check.py` (and `pytest -m browser`) drives the real page in headless Chrome and
  Edge.
  - Annotation page, 21 steps: rendering and blind header, event creation and kind edit, two noncontiguous quotes
    with highlighting, refusal of a cross-segment selection, missing-outcome and impossible-relation detection,
    relation add/remove, abstention reason, draft save, **draft resumption after a browser relaunch**, export.
  - Adjudication page, 6 steps.
  - All 27 steps passed in Chrome (three runs: the script once, `pytest -m browser` twice) and Edge (one run).
    Three earlier consecutive Chrome runs, before the resume steps were added, also passed. The exported files
    passed `import` and `import-adjudication`.
  - This is scripted browser execution, **not** human usability testing; the manual checklist is in
    `docs/HUMAN_ANNOTATION_GUIDE.md` §3.
- Operator CLI additions: `status`, `import-adjudication`, and optional `--tokenizer-dir` for original-token
  alignment on import.

**Statistical audit.**

| Area | Finding | Action |
|---|---|---|
| PPI estimator | Equals the classic PPI (lambda = 1) of Angelopoulos et al. 2023; matches the `ppi_py` `lam=1` formula exactly with `ddof=0` (ours defaults to `ddof=1`, slightly wider). `ppi_py` defaults to PPI++ power tuning (not implemented here). Assumptions (simple random labelling, fixed predictor, independence, complete labels) were documented but not enforced. | Assumptions now asserted by the caller. Weights unsupported; clustered labeled data refused; missing labels refused; small-sample and clustered-unlabeled warnings. Seeded simulation (300 reps): mean estimate 0.3018 for truth 0.3 (biased predictor alone 0.4105), 95% CI coverage 0.943. |
| Cluster bootstrap | **Defect:** percentile index `reps[int(q·B)]` was one rank high at both ends. | Type-7 quantiles. Warnings for fewer than 10 groups and more than 5% undefined replicates. Simulation with problem-group dependence (ICC about 0.8): cluster bootstrap coverage 0.975 vs 0.688 for item-level resampling. |
| Hájek / prevalence | Correct ratio estimator. The bootstrap ignores strata and the finite-population correction; missing values would have raised an unclear error. | Limitation recorded in the result; missing values refused explicitly; excluded unresolved items counted and flagged as possible selection bias. |
| Evaluation with unresolved references | Unresolved adjudications could not be represented, so callers would drop them silently. | `reference=None` items are excluded, counted, listed and flagged; probability-sample reports are marked "design compromised". |
| Wilson, kappa, alpha, specific agreement, planning | Verified against analytic values (Stage 5C tests). Wilson assumes independent trials (now documented). | none |

**Activation eligibility (D-131).** Roles are now separate:
- natural discovery population;
- primary probe training;
- original token ids;
- annotation token alignment;
- technical replay;
- supplementary intervention analysis.

Intervention traces stay excluded from the quotas and primary probe training. With complete, provenance-matched
records they become `pending_validation` (not prohibited) for supplementary analysis until replay parity exists.
External traces are ineligible for every original-generation role. `activation_eligibility` keeps its earlier
meaning (primary probe training).

**Readiness audit.**
- **Defect:** an empirical gate could be satisfied by writing `status: passed` in `validation_status.yaml` with no
  evidence. Now every check has an evidence type, empirical claims need a date and an existing report file
  (otherwise `unsupported_claim`), and each level reports implemented / decided / empirically validated separately.
- Synthetic calibration rounds, adjudications, freeze manifests and acceptance runs cannot satisfy any gate (tested).
- Current state: only `offline_infrastructure` is ready.

**Migration.**
- `scripts/repository_inventory.py` produced `docs/REPOSITORY_INVENTORY.md`.
- No credentials, personal absolute paths, agent configuration, AI attribution, temporary artifacts, model/dataset
  files or large files were found.
- One agent-product mention in this report was rephrased.
- Findings for the owner (team names, old remote URLs) and the licence table are in
  `docs/REPOSITORY_MIGRATION_CHECKLIST.md` §5–6. D-030 (project licence) remains OPEN.

**Tests.**
- Focused regression: 79 passed.
- Browser-marked test: 1 passed.
- Complete offline suite: **685 passed, 1 skipped, 21 deselected** (20 network, 1 browser).
