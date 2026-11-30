# Judge Evaluation, Calibration and Production Readiness (Stage 5C)

Status: **infrastructure only.** No judge has been run, no human annotation exists, and no threshold, strategy,
reference condition or production judge is selected. Decisions: D-119 … D-130.

## 1. Lifecycle roles (D-120)

Every evaluation item has one role, keyed by problem group (global dedup group when known; otherwise exact
normalized problem hash, recorded as such):

| Role | Uses |
|---|---|
| `calibration` | human calibration, few-shot selection, prompt development |
| `prompt_development` | prompt development, few-shot selection |
| `judge_development` | exploratory judge comparisons |
| `judge_selection` | choosing among candidates |
| `threshold_tuning` | choosing acceptance / escalation thresholds |
| `independent_acceptance` | one frozen configuration, once |
| `rare_event_challenge` | frozen configuration, challenge-set report |
| `protected_diagnostic` | protected-overlap items, frozen configuration, explicit authorization, separate report |
| `excluded` | everything else, including all protected-overlap items by default |

Rules:
- Problem groups never span roles.
- Protected-benchmark items can never enter development, selection, few-shot selection or threshold tuning.
- Protected-overlap items can enter the diagnostic only through `authorize_protected_diagnostic`, which needs:
  - a valid freeze manifest;
  - a named authorizer;
  - a note.
- Diagnostic results are never merged into acceptance reports: report kinds refuse mixed roles.
- Near-duplicate protection stays `pending_global_dedup` until a final dedup release is supplied, and remains a
  production blocker.

## 2. Semantic annotation vs token alignment (D-119)

- `SemanticAnnotation`: char-only and validated by the same event rules. It is used for external records (human or
  judge) and as token-free views of trace annotations.
- `TraceAnnotation`: strict original-token coordinates, unchanged.
- Only natural DeepSeek trace annotations with verified alignment are activation-eligible (`annotation/eligibility.py`).
  `derive_labels` refuses semantic annotations.

## 3. Judge architectures and capabilities (D-124)

| Output kind | Examples (audited) | Can produce our taxonomy? |
|---|---|---|
| `structured_events` | general reasoning models (e.g. Qwen3-32B, D-011 candidate), frontier via manual exchange | yes (to be measured) |
| `binary_validity` | GenPRM `\boxed{Yes/No}` per step; ThinkPRM `Step N … \boxed{correct/incorrect}`; ProcessBench critic `\boxed{k}` | validity only |
| `step_scores` | GenPRM P(Yes), ThinkPRM prefix score, SPARE-PRM step scores | validity only, no labels without a reviewed threshold |
| `generative_critique` | GenPRM `<analyze>`, ThinkPRM CoT, SPARE-style reference-guided critique | validity only |

The three experimental architectures:
1. unified judge;
2. structured judge plus validity verifier: the cross-check flags escalate, and the verifier never edits events;
3. multi-stage with targeted escalation.

Every response is kept in an `AnnotationDecision`. Disagreement triggers escalation; there is no majority vote.

GenPRM's reference code executes model-written Python, which needs an isolated sandbox (D-017). ThinkPRM's code
marks steps after an incorrect one as incorrect; our parser leaves them unlabelled.

## 4. Long-context strategies (D-125)

- `full_trace`: the Stage 5A pipeline.
- `contextual_segmented`: windows of global segments; a ledger of earlier events with stable ids enables
  cross-window links; overlap duplicates are reconciled; every request's context is logged.
- `hybrid`: a global outline pass (explicit omissions, never quoted) whose proposals must be confirmed by windows.
  Unconfirmed proposals are flagged, never adopted.

Nothing is truncated: overflow defers the trace. All three remain unvalidated until compared with independent
human annotations.

## 5. Metrics (`annotation-eval-v1`, D-127)

Each dimension is reported separately, for answered items only and for all items (unanswered = missed):

- **Validity:** committed-error P/R/F1; per kind; confusion over kind/commitment (valid = `none`, exploratory and
  uncertain distinct); false-alarm rate on error-free traces.
- **Behaviour:** per kind, multilabel (event level and trace-level presence).
- **Outcomes:** per class plus confusion.
- **Localization:** exact span-set match, char IoU over noncontiguous span sets, token IoU where both sides have
  original tokens, onset and confirmation-boundary errors.
- **Relations:** conditional on matched endpoints, plus end-to-end P/R/F1, per family (dependency, recognition,
  repair, outcome).
- **Populations and P1–P5 labels:** only for trace annotations; P1–P5 only with an explicit label configuration,
  which needs the OPEN anchors and horizons.
- **Coverage:** completion, abstention, failure, deferral, context overflow, malformed attempts, retries, evidence
  resolution, repeat-run consistency.

Matching is deterministic and one-to-one (`event-matching-v1`). Its parameters (`MatchingConfig`) are recorded by
digest and must be fixed on development data.

## 6. Agreement and statistics (D-127)

- **Agreement:** raw agreement, Cohen's κ, Krippendorff's α (nominal, missing allowed), per-class specific
  agreement, event/evidence/relation agreement through the same matching. Always computed on the original
  independent annotations.
- **Confidence intervals:** class-specific intervals via the **problem-group cluster bootstrap**; Wilson intervals
  for simple proportions; paired judge differences on the same items.
- **Prevalence:** Hájek-weighted estimates only for natural probability samples. Enriched and development samples
  are refused for prevalence.
- **Planning:** proportion half-width with design effect, and the sample needed to observe k rare events. The ~200
  assignments per researcher remain a workload assumption.
- **PPI:** the classic prediction-powered mean estimator (lambda = 1). Population level only; individual labels
  are untouched. Its assumptions are enforced: the caller asserts simple random labelling, a fixed predictor,
  independence and complete labels; weights and clustered labeled data are refused. It matches the `ppi_py`
  `lam=1` formula (which uses `ddof=0`; ours defaults to `ddof=1`). PPI++ power tuning is not implemented.
- **Missing references:** items without a definitive reference (e.g. unresolved adjudication) are excluded,
  counted and flagged. Probability-sample results become conditional on resolution.
  `ppi_py` (MIT) was assessed but not added: it requires numba, pandas, statsmodels, scikit-learn and gdown.

Report kinds:
- natural probability;
- rare-event challenge;
- development;
- independent acceptance;
- external diagnostic.

## 7. Selection protocol (D-123)

1. Run exploratory benchmarks (`run_benchmark(phase="exploratory")`) on development roles. The grid spans judge,
   architecture, reference condition, strategy, prompt, rubric, inference variant and repeats; all cells use the
   same items, with pairwise group-bootstrap comparisons.
2. Freeze the chosen configuration in a `FreezeManifest`: judge components and revisions, prompt hash, rubric
   version and text hash, strategy, reference condition, inference settings, evaluation-config digest, class-specific
   thresholds and escalation-policy digest. It must have been selected on development roles only.
3. Run independent acceptance (`phase="acceptance"`) with exactly one cell. Any difference between the live
   configuration and the manifest is refused. Annotations under another rubric version are refused
   (`check_acceptance_rubric`).

## 8. Escalation, costs, readiness

- **Escalation (D-128):** explicit states (accepted, escalated, abstained, unresolved, failed). Threshold triggers
  refuse to run with unset thresholds. Random audits are seeded, and the rate is unset. Effectiveness must be
  measured.
- **Costs (D-129):** measured, estimated and unknown costs are never mixed. No prices are stored. Per-unit costs
  appear only when every cost is known, of one kind and in one currency.
- **Readiness (D-130):** `scripts/annotation_readiness.py` prints seven levels of machine-readable checks.
  Production stays blocked until every gate passes, and synthetic or test records never count.
