# M7 Downstream Compatibility and Computational Instrumentation Report

Stage 6, checkpoint M7. Date: 2026-12-21. Owner decisions M7-D1..M7-D12 = D-287..D-298; engineering choices
D-299..D-303 (`docs/RESEARCH_DECISIONS.md`). Status: implemented offline, pending independent acceptance review.
Scientific production remains NO-GO. M8 has not started.

## 1. Executive summary

M7 adds `selfcorr.downstream`, a read-and-compute layer over the accepted M4-M6 evidence. It turns frozen M6
research populations into scientific observations and dataset views. Activations are retrieved only through
verified original-activation checkpoints and streamed in a deterministic order with resume. The layer computes the
following:

- trace-balanced weights and evaluation aggregations;
- training-only normalization statistics with explicit variance floors;
- contrastive class means and balance diagnostics;
- score and displacement coordinate conversions;
- temporal windows and read-only retention coverage;
- independent consumption of the SAE core and reservoir;
- intervention provenance and causal feasibility;
- computational accounting semantics.

The `annotation.costs` / `contracts.compute` circular import is fixed.

Everything is offline engineering on synthetic data and a random-weight tiny CPU model:

- No classifier or SAE was trained.
- No steering or final scientific evaluation was performed.
- No pretrained model, GPU or paid service was used.
- Nothing was stored beyond temporary test stores, released or deleted.

Every entry point refuses non-synthetic inputs, and every scientific operation is refused.

Tests: 52 new M7 tests (46 unit, 6 integrated); no existing test modified. Full suite: 1735 passed, 1 skipped, 21 deselected, 0 failed, exit 0 (baseline 1683 + 52 new).

M7.1 (review corrections C1-C10, D-304..D-314, refined D-302 owner-approved) is documented in the section "M7.1 review corrections C1-C10" at the end of this report; it corrects the resource statements of section 24.

M7.2 (review corrections R1-R4, D-315..D-319) is documented in the section "M7.2 review corrections R1-R4" after the M7.1 section; it narrows the M7.1 pipeline payload bound (M7.1-8) to the per-phase definition of M7.2-12.

M7.3 (review corrections F1 and F2, D-320, D-321) is documented in the section "M7.3 review corrections F1 and F2" at the end of this report; it corrects the diagnostic and decoded-block payload statements of M7.2-12 and extends the comparison rules of M7.2-9.

## 2. Starting repository state and baseline

- Branch `activations`, HEAD `8d00f0ccd5553d5fda7da05ee94fbb0005c1211f` (M0-M6.3 committed, D-286 last).
- The working tree was clean except the unrelated untracked file `tatus --short`, which was left untouched and
  excluded from every operation.
- The accepted baseline was 1683 passed, 1 skipped, 21 deselected, 0 failures (1704 collected; re-collected
  before M7).
- Identifiers D-287..D-298 were verified unused before assignment.
- SHA-256 hashes of the 425 tracked files were recorded externally before any change.

## 3. M7-D1–D12 implementation matrix

| Decision | Implemented (Version 0, Category A) | Future compatibility (B) | Deferred (C) | Evidence |
|---|---|---|---|---|
| D-287 M7-D1 identities | `ScientificObservation` (layer-free id, explicit `P`, `p`, `P + p`), `ObservationSet`, `RepresentationSpec`, `DatasetView`, audit covariates with availability | difficulty and dataset-origin covariates supplied by callers | additional covariate sources | alignment unit tests; Integration A |
| D-288 M7-D2 retrieval | `bind_source`, `ActivationRetriever` strict and diagnostic, natural-original check, subset scope | other storage backends behind the same reader | none | alignment unit tests; Integration A, B |
| D-289 M7-D3 streaming | sequential and keyed-hash permutation; identity digest; checkpoint and resume; failure status; payload bound | block, buffer and replacement shuffles named and refused | shuffles needing a policy | statistics and bounded tests; Integration C |
| D-290 M7-D4 layers | single-layer and ordered stack; deterministic concatenation and split; `ComparisonView` | pooled multi-layer classifiers consume the same views | layer selection | alignment tests; Integration B |
| D-291 M7-D5 weighting | trace-balanced and position-uniform weights; global objective; evaluation spec and aggregations | additional metrics through `METRICS` | question, event and class balancing; final evaluation | statistics tests; Integration A, C |
| D-292 M7-D6 normalization | identity, mean centring, standardization; float64 mergeable moments; scale floor; frozen application | other transformation kinds named and refused | PCA, whitening, learned preprocessing; production floor values | statistics tests; Integration A, C |
| D-293 M7-D7 contrastive | frozen class memberships; within-class trace-balanced means; descriptive diagnostics; prefix-only matching | matched populations once a matching policy is approved | interpretation and review | statistics tests; Integration D |
| D-294 M7-D8 coordinates | score conversion, displacement conversion, controls, ablation, SAE decoder vectors | real classifier coefficients use the same conversion | scales, timings, layers, steering | statistics tests; Integration D |
| D-295 M7-D9 temporal | prospective windows; descriptive event windows; read-only coverage planning | window consumers | event-relative prediction (never) | consumer tests; Integration E |
| D-296 M7-D10 SAE | core and reservoir references, views and raw streams; overlap report | SAE trainers consume the streams | mixtures; SAE training | consumer tests; Integration E |
| D-297 M7-D11 intervention | activation states, execution order, causal feasibility, comparison semantics | capture of real intervention runs | intervention execution and selection | consumer tests; Integration F |
| D-298 M7-D12 instrumentation | `Measured` statuses; aggregation; timing unions; categories; overhead; cost per additional correct answer; compute matching; Pareto observations; circular-import fix | GPU timing with synchronization metadata | prices, budgets, frontiers | consumer and cost-import tests; Integration A, F |

## 4. Existing M0–M6 infrastructure reused

M7 reuses the following existing infrastructure rather than building parallel authorities:

- **Contracts:** contract base classes and records (`contracts.base`) and id derivation (`storage.ids`).
- **Generation (M3):** natural generation and the collection store, including `traces()` and `measurements()`.
- **Capture (M4):** capture manifests, coordinates and the natural capture point.
- **Storage (M5):**
  - the strict `ActivationReader` with manifest-digest checks;
  - digest-verified `read_block`;
  - copies and retained subsets;
  - streaming copy verification (`CopyVerificationRecord`).
- **Annotation (M6):** revised-trace annotation, scripted judges, authoritative selection and anchor sets.
- **Research (M6):**
  - `TaskEligibilityRecord` cells and evidence;
  - `ResearchPopulationRecord`;
  - the complete-trace core and token reservoir with their publication and obligations;
  - `ObligationLedger`.
- **Provenance and gates:**
  - `InterventionCaptureContext` (D-151);
  - `ComputeMeasurement` (D-157);
  - `OPERATION_GATES`, for blocker reporting.

Nothing in M7 creates a second sampling, labelling, eligibility, availability or retention authority.

## 5. Architecture and downstream data flow

See `docs/ARCHITECTURE.md`, "M7 downstream compatibility and instrumentation". The flow is:

1. Frozen population, eligibility, anchor sets and subjects give an `ObservationSet`.
2. An optional `ComparisonView` restricts it to common layer coverage.
3. A `DatasetView` freezes the representation, weighting, ordering and optional normalization.
4. `bind_source` and `ActivationRetriever` read the verified activations.
5. An `ActivationStream` delivers them.
6. Consumers compute weights, normalization, contrastive directions, scores, displacements, evaluation and
   measurements.

The temporal, SAE and intervention modules attach at the observation and retrieval level. The modules are
`downstream/{readiness, representation, ordering, observations, weighting, retrieval, streaming, normalization,
coordinates, contrastive, temporal, sae, intervention, instrumentation, _ids}.py`.

## 6. Observation and representation identities

- **Observation id.** An observation id digests the following:
  - the trace digest;
  - population, eligibility and task;
  - horizon and anchor set;
  - generated position and label.

  It excludes the layer, so one observation is shared by every representation. Verified on real data: the same
  ids across layers 0..3, with distinct representation ids.
- **Representation id.** A representation id digests the following:
  - model, revision, layer count and hidden size;
  - the ordered layers and the combination;
  - origin, capture point and hook site;
  - source dtype, computation dtype and transformation.

  Duplicate, out-of-range and empty layer lists are refused.
- **View id.** A view id digests the following:
  - the observation set and the optional comparison;
  - membership, count and purpose;
  - representation, weighting, ordering and normalization.

`view_observations` re-checks the frozen membership digest on every use.

## 7. Leakage prevention and matched populations

M7 consumes, never redefines, the M6 P1-P5 cells:

- Only definite positive or negative evidence entries become observations.
- Censored, ineligible, uncertain, unresolved and activation-unavailable states are counted as exclusions
  (Integration A checks the counts equal the eligibility cells).
- A member without definite labels, a mismatched anchor set, subject or selection, a scope outside the population's
  scopes and a missing verification are refused.

Audit covariates have explicit availability:

- prefix position (prefix);
- trajectory length and termination (retrospective);
- difficulty (unavailable when not supplied).

Covariates are never part of X; batches carry only keys, trace ids, activations, labels and weights.

Normalization and contrastive construction refuse non-training views and non-training roles. Contrastive matching
accepts only prefix-available covariates; retrospective matching is refused. Matched comparison views keep the
frozen population and observation-set digests unchanged (Integration B).

## 8. Token alignment and verified retrieval

**Alignment.** Independent check on real storage: for every training and development observation, across both
prompt lengths of a left-padded batch, the retrieved vector at layer L equals the test's own forward hook on
decoder block L. The hook is on a separately built tiny model, in a cache-free forward over
`prompt + generated[:processed]`, read at index `P + p` (fp32 tolerance `1e-5`, a fixture tolerance). The vector
differs at `P + p - 1`, at `P + p + 1` and at the adjacent layer (by more than `1e-3`). Compact example, layer 0:

| Reference index | Max absolute difference |
|---|---|
| `P + p` | 4.4e-9 |
| `P + p - 1` | 0.073 |
| `P + p + 1` | 0.079 |

Projecting the stored last-layer state through `model.model.norm` and `lm_head` reproduces the reference logits at
`P + p` (the prediction of token `p + 1`). The last layer is pre-final-norm.

**Refusals.** The following are refused:

- a shifted prompt length (example message: "prompt length 93 differs from the stored capture's 94 (shifted
  coordinates)");
- `full_sequence_position != P + p`;
- `p` at or beyond the processed count (the terminal emitted token);
- negative positions;
- another trace, artifact or checkpoint;
- a manifest of another trace;
- a post-intervention manifest;
- a synthetic availability checkpoint.

**Subsets and copies.** A real retained subset returns bit-identical values inside its scope and reports outside
coordinates as unavailable; an unlinked subset is refused. A copied store with a flipped byte refuses strict
results at read time; diagnostic mode returns per-coordinate `corrupt` status with no completed tensor. A deleted
shard is refused. The original store is untouched.

## 9. Streaming, ordering and resume

- **Logical order.** Sequential, or `sha256-key-sort/1`: each observation is sorted by `sha256(seed, population,
  algorithm, id)`.
- **Physical reads.** Sorted by capture, layer and trace, then by block. Logical delivery is unchanged (Integration C
  checks identical keys for batch sizes 1, 3, 7 and N).
- **Stream identity.** Covers membership, representation, ordering, batch size, transform, labels and weighting.
- **Checkpoints.** A checkpoint holds the identity, the offset and a digest of the delivered prefix. Resume
  reproduces the uninterrupted order exactly. Example: 8 delivered, then 16 resumed, equal to the uninterrupted
  order, 0 duplicates. A changed batch size or ordering refuses the checkpoint.
- **Failure.** A failure sets `failed` with the error. `require_complete` refuses `partial`, `failed` and
  `not_started`.

## 10. Single-layer and combined-layer compatibility

- **Single-layer views.** Single-layer views of the same observation set share the observation ids.
- **Ordered stacks.** An ordered stack such as `(3, 1)` concatenates in the declared order. Integration B checks the
  concatenation equals single-layer fetches concatenated in that order; `split_concatenated` returns the layer
  slices.
- **Matched coverage.** Integration B uses real retained subsets:
  - one trace without layer 2;
  - one trace with layer 3 at positions 0..4 only;
  - the others full.

  The comparison over layers 0..3 excludes exactly the expected observations: 17 of 32, with layer 2 missing for 11
  and layer 3 for 6. Two traces, two questions and two leakage groups are affected, with 3 positives and 14
  negatives excluded.
- **Shared membership.** Every representation inside the comparison layers shares one membership. A representation
  outside them is refused, and another checkpoint is refused.

## 11. Statistical weighting and evaluation semantics

**Weights.** Trace-balanced weights are `w_i = 1 / n_t` over the complete frozen view. The objective is
`sum_i w_i loss_i / T`, which is invariant to batch partition and order (Integration C, exact against a direct
computation). Each trace contributes total weight 1. The following are refused:

- duplicate and unknown observations;
- incomplete passes;
- unapproved balancing schemes;
- trace-uniform sampling combined with trace-balanced loss weights.

**Evaluation.** An `EvaluationSpec` is frozen before results are examined (later freezing is refused). Supported
aggregations:

- position-balanced;
- trace-balanced global;
- mean of per-trace metrics, where undefined traces are listed and excluded, never zeroed.

Weighted AUROC returns undefined when a class is absent. Final-evaluation population kinds are refused.

## 12. Normalization equations and numerical safeguards

Fitted over one complete raw pass of a training view, with float64 weighted moments merged with the Chan update:

- `mu = sum w x / sum w`
- `var = sum w (x - mu)^2 / sum w`
- standardization: `z = (x - mu) / s`, where `s = max(sd, max(absolute_floor, relative_floor * abs(mu)))`

Exact per-dimension minima and maxima make a constant dimension's variance exactly 0 and its mean exact.

Example: absolute floor `1e-6`, relative floor `1e-6` (fixture values only):

| Dimension | Values | Mean | Variance | Effective scale | Classification |
|---|---|---|---|---|---|
| Constant | 0 | 0 | 0 | 1e-6 | constant, floored |
| Near-constant | `1e6`, one value `+0.125` | 1000000.0208 | 0.00217 | 1.0000000208 | floored, not constant |
| Ordinary | trace means 0 and 3 | 1.5 (not the pooled 2.25) | 2.25 | 1.5 | not floored |

- Results are equal across batch sizes.
- Large-offset (`1e6`) float64 merges agree with a two-pass reference to `rtol 1e-9`.
- Development, calibration and final-evaluation fits are refused, as are non-training roles, non-finite values and
  non-positive weights.
- Applying the artifact to another representation is refused.
- There is no default floor.

Development consumption applies frozen training statistics and equals `(x - mu) / s` exactly (Integration A).

## 13. Contrastive construction and balance diagnostics

Populations are built from training views only, with frozen memberships and the sign convention positive minus
negative. Class means use within-class trace-balanced weights.

Example:

- Trace A has positives 10, 10, 10 and negative 0; trace B has positive 2 and negative 4.
- Positive mean 6, not the unweighted 8; negative mean 2; direction 4.

Diagnostics are descriptive:

- per-class positions, traces, questions, leakage groups, events and effective weight sums;
- covariate summaries with availability and unknown counts;
- explicit notes that no threshold is applied, unknown is not balance, retrospective covariates are audit-only and
  no causal identification is made.

A construction is reviewable only with its own diagnostics. Empty classes and zero directions are refused; tampered
directions fail content-id validation.

## 14. Probe and intervention coordinate mathematics

The worked example has `mu = (1, 3)` and `sigma = (2, 10)`:

- **Score conversion.** `w_z = (1, 1)` and `b_z = 0.5` convert to `w_x = (0.5, 0.1)` and `b_x = 0.5 - (0.5 + 0.3)
  = -0.3`. Scores on standardized features equal scores on original features.
- **Displacement conversion.** `delta_z = (1, 1)` converts to `delta_x = (2, 10)`; the score direction is not the
  displacement.
- **Converted contrastive direction.** A normalized-space contrastive direction converted with `D` equals the
  original-space direction exactly (Integration D: `D d_z = d_x`).
- **Affine conversion.** `(A^T w_z, b_z + w_z . c)` was checked on a random point.
- **Refusals.** Normalized coefficients used as residual directions, an incorrect normalization artifact, zero norms,
  combined-layer artifacts and SAE objects other than decoder vectors are refused.
- **Controls.** Random controls are seeded and L2-matched; opposite controls have sign -1; directional ablation
  leaves a zero projection and differs from subtraction.

All coefficients are artificial. No scale, timing or layer is selected.

## 15. Temporal windows and pre-retention coverage

**Windows.** Windows are prospective and end at the anchor. Example:

| Window | At `p = 0` | At `p = 10` |
|---|---|---|
| 3-token | unavailable (would cross into the prompt) | `[8, 9, 10]` |
| 2-boundary | unavailable (one boundary) | `[9, 10]` |
| Event-relative | unavailable (descriptive only) | unavailable (descriptive only) |

Sparse boundary windows keep their gaps. Cross-trace and cross-policy windows are refused. Window values equal
single-anchor fetches.

**Coverage.** Coverage planning is read-only:

- Example: anchor requirements at layer 1 and layers 1 and 3 give 72 summed coordinates, a union of 48 and an
  overlap of 24.
- 24 union coordinates are outside a layer-1-only scope, and 6144 additional logical bytes would be needed.
- Physical bytes are reported as layout-dependent.

Integration E plans the core, the reservoir, anchors, windows and an unprocessed future coordinate against the
protections actually in the ledger:

- the core and reservoir are fully inside their protected scope;
- the future coordinate is `never_captured`;
- the ledger digest is identical before and after;
- no file other than the two published memberships exists.

## 16. SAE dataset compatibility

The token reservoir is consumed in recorded priority order, with its inclusion probability. The complete-trace core
is consumed as complete ordered trajectories `0..processed-1`. Each has its own `SaeDatasetView`:

- trace or position sampling unit;
- layers, exclusions and members;
- no normalization.

Streams deliver raw float32 values with no labels or weights, identical to direct retrieval. Shared coordinates
return identical values from both memberships. Overlap is reported, and combining memberships is refused.

The random-weight model never terminates naturally within the budget, so a real core over these traces is empty,
with every trace excluded as an incomplete trace. CONSUMPTION tests therefore mark frame items complete (fixture
only, D-303).

## 17. Intervention lineage and causal feasibility

**Activation states and order.**

- A natural capture is natural.
- A pre-intervention capture before operation 2 lists prior operations `a` and `b`.
- A post-intervention capture includes its own operation.
- Interpretation without the capture's own context is refused.
- An application order that runs a lower layer later within the same token is refused.

**Trigger feasibility.** Feasibility relative to operation `a` (layer 1, token 4):

| Trigger | Status |
|---|---|
| layer 0, same token | `same_forward_earlier_layer` |
| layer 1, pre-operation | `same_location_pre_operation` |
| layer 3, same token | `requires_recomputation` |
| token 3 | `later_token` |
| token 5 | `causally_impossible` |

Oracle and retrospective triggers are never deployable.

**Comparisons.** A matched-prefix comparison is established only for identical processed prefixes (divergence at a
later index is detected). Free-running comparisons are never matched counterfactuals.

## 18. Computational instrumentation

- **Statuses.** Measured, estimated (method and assumptions), unknown or not applicable. An unknown is never zero.
- **Aggregation.** Measured plus estimated is estimated (3.0); measured plus unknown is unknown (no value).
  Duplicate keys, mixed units or categories, and not-applicable mixed with values are refused.
- **Timers.** Overlapping timers are measured as a union (110 ns for an outer, a nested and a later span); a naive
  sum of overlapping spans is refused.
- **Trace counters.** From the real traces: prompt tokens, emitted tokens, processed positions, model forwards and
  batch size. Per-sequence latency stays unknown (D-205).
- **D-157 records.** Existing records are adapted unchanged. 68 stored measurements fell into these categories:
  - 48 natural generation;
  - 8 activation capture;
  - 12 storage and verification.

  All of them are labelled `inference_time` in D-157, which the adapter keeps as provenance (D-302).
- **Deployment overhead.** Research capture is refused as deployment overhead.
- **Retrieval counters.** Requested logical bytes, physical and decoded bytes, blocks, cache hits, peak live payload
  and read amplification.

## 19. Future cost-effectiveness and compute-matching compatibility

**Overhead.** Overhead requires the same configuration, population and workload kind:

- Fixed workload gives direct overhead with no token change.
- Free running includes behavioural length changes (for example +30% tokens).
- Zero baselines give `undefined`; unknown components give `unknown`.

**Cost per additional correct answer.** The baseline is 10 correct at cost 100:

| Case | Result |
|---|---|
| 12 correct at cost 130 | 15 per additional correct answer |
| 10 correct | no improvement (no ratio) |
| 9 correct | regression |
| 12 correct at cost 90 | cost-saving improvement |
| unknown cost | unknown |

**Compute matching.** Matching is on one declared, measured criterion. Equal tokens with different forwards or
attempts are reported as not establishing equal compute.

**Pareto observations.** These keep metrics separate; there is no scalarization or frontier.

## 20. Circular-import reproduction and correction

**Reproduction.** On an exported copy of HEAD, a fresh interpreter running `import selfcorr.annotation.costs` fails:
`ImportError: cannot import name 'CostEntry' from partially initialized module 'selfcorr.annotation.costs'`. The
pre-M7 `pytest tests/unit/test_costs_interventions_readiness.py` alone therefore fails at collection. The other
import orders work.

**Correction (D-298).**

- `CostEntry` and `Quantity` moved verbatim to the dependency-free leaf `contracts/cost_entry.py`, which imports only
  the contract base.
- `contracts.compute` imports from the leaf.
- `annotation.costs` re-exports both (public names unchanged; the same class object).

**Regression.** Every permutation of the three modules, and each package alone, imports in a fresh interpreter
(`tests/unit/test_m7_cost_import.py`). The existing cost tests pass alone and in the suite.

## 21. Readiness enforcement

`downstream.readiness.require_m7_operation` is called by the entry points themselves:

- dataset views and streams;
- statistics, normalization and evaluation;
- coordinate mathematics;
- coverage planning;
- SAE views and streams;
- intervention ordering.

It accepts only the seven offline engineering operations, on synthetic test-namespace provenance, without
pretrained, GPU or paid flags. These are always refused:

- classifier training;
- SAE training;
- activation steering;
- final scientific evaluation;
- pretrained execution;
- scientific dataset export;
- scientific judge acceptance;
- human annotation campaigns;
- activation release execution.

`m7_readiness` reports the six M6 readiness levels (only implemented and offline validated for engineering
operations) and the existing gate requirements as blockers. `refuse_scientific_export` always refuses. M7 records
carry `authorization = offline_engineering_only`. Trusted authorization remains M8.

## 22. Integrated regression scenarios

`tests/end_to_end/test_m7_integrated.py` (6 tests, scenarios A-F of §17) runs the real chain:

1. tiny-model generation with original capture;
2. M5 storage;
3. streaming verification;
4. scripted-judge annotation and authoritative fixture selection;
5. anchors (every-token and fixed-interval);
6. P2 eligibility (auxiliary partial, because the traces are budget-truncated);
7. frozen trace-balanced training and development populations.

Coverage by scenario:

- **A:** consumption to frozen normalization and measurement accounting.
- **B:** matched layers through real retained subsets, plus corruption in a copied store.
- **C:** batch partitions, interleaving, resume, an independent reference, evaluation metadata, and constant and
  near-constant dimensions.
- **D:** contrastive and coordinate mathematics.
- **E:** windows, real core and reservoir publication with protections, and read-only coverage.
- **F:** intervention and compute provenance with production refusal.

The scripted judge marks one committed (censored) error per trace so P2 has both classes. Random-weight outputs say
nothing about pretrained-model behaviour.

## 23. Independent numerical reference checks

- Alignment: own decoder hooks and hidden states of a separately built model, cache-free.
- Logits: final norm and `lm_head` applied to the stored state.
- Statistics: direct two-pass weighted mean and variance and a direct objective (Integration C).
- Moments: a float64 reference over 1000 rows at offset `1e6`, split three ways.
- Contrastive means: direct weighted sums.
- Conversions: hand-computed values and a random affine check.
- Coverage: hand-counted unions.

## 24. Resource and boundedness evidence

**Live payload.** On real retrieval, live payload is at most batch + declared cache + one decoded block, for caches
of 0, 2 blocks and 64 blocks and batches of 1 and 4. Example, 24 requests at 2 layers:

| Cache | Blocks read | Cache hits | Peak live payload | Read amplification |
|---|---|---|---|---|
| 0 bytes | 40 | 0 | 3072 B | 3.08 |
| 6144 bytes | 38 | 2 | 9216 B | 2.92 |
| 262144 bytes | 18 | 22 | 18944 B | 1.38 |

**Virtual streams.** 5000, 20000 and 80000 observations, hidden 64, batch 256:

- peak batch payload 65536 B, equal to the declared bound for every size;
- exact means;
- 0.6-2.8 s on CPU.

Python-traced peak during fitting grows with N (1.0 MB, 4.4 MB and 18.0 MB): per-observation metadata (references,
order and weights) is held in memory. This is a documented limitation (D-289), separate from the activation
payload.

**Monitoring.** Memory was monitored with a 400 MB critical available-memory threshold; the threshold was never
reached. Lowest available physical memory per run: M7 unit 3034 MB, earlier milestones 2918 MB, focused M7 3946 MB, focused after correction 3089 MB, final full suite 2561 MB (commit headroom at least 9272 MB). No run was terminated.

## 25. Existing test modifications and justification

None. No existing test was modified, skipped, deselected or marked xfail; no collection setting changed.

## 26. Full regression results

Command: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default`, run sequentially under the memory watchdog.

| Run | Result | Exit | Duration |
|---|---|---|---|
| Baseline (pre-M7) | 1683 passed, 1 skipped, 21 deselected | 0 | — |
| First full run with M7 | 1734 passed, **1 failed**, 1 skipped, 21 deselected | 1 | 488.9 s |
| Final full run | **1735 passed**, 0 failed, 1 skipped, 21 deselected, 0 warnings reported | **0** | 548.2 s |

The first full run failed one existing repository-hygiene test, `tests/unit/test_repo_hygiene.py::test_source_never_bypasses_record_validation`. The new `downstream/_ids.py` used pydantic `model_construct`, which source code must never use because it skips validators. The test was right and was not modified. The fix (D-300) builds content-identified records in two fully validated passes: a validation context defers only the id check in the first pass, the id is derived from the validated content, and the second pass validates the real id. The focused M7 suite plus the cost and hygiene modules then passed (65 tests), and the complete suite was re-run from the start. That re-run is the final result above.

The skipped and deselected tests are the same as in the baseline: there are no new skips or xfails, and no collection change. Documentation and hygiene tests were re-run after the final documentation edits (`runs/7_docs.*`).

## 27. Engineering choices requiring independent review

1. **D-302.** Expenditure category by metric for existing D-157 records that label capture and storage
   `inference_time`.
2. **D-299.** The additive public accessor `ActivationReader.index`, and the physical read schedule with its
   byte-bounded cache.
3. **D-300.** Content-derived ids over the full serialized record, built in two fully validated passes (id check deferred by validation context in pass one), and the `sha256-key-sort/1` permutation.
4. **D-301.** Exact constant detection by range; float64 outputs.
5. **D-303.** The fixture-only marking of complete traces for core consumption; the scripted censored error used to
   give P2 both classes.
6. **Diagnostic retrieval** never returns a tensor when any coordinate is unavailable; it returns per-coordinate
   status and the verified partial rows separately.
7. **Causal-feasibility taxonomy.** Same-layer pre-operation scores count as feasible; after-forward evidence for
   the same token needs recomputation.
8. **Weighted AUROC.** Ties count 1/2; the metric is undefined when a class is absent.

## 28. Remaining limitations and deferred decisions

- Per-observation metadata is O(N) in memory.
- Block, buffer and replacement shuffles are refused.
- There is no PCA, whitening or learned preprocessing.
- Floor values, weighting and matching policies are provisional or unset.
- Question, event and class balancing are refused.
- Core/reservoir mixtures are refused.
- No GPU timing was exercised (the metadata contract only).
- Prices and budgets are unset.
- Real natural-termination cores were not exercised with the random-weight model.
- P2 is the only task exercised end to end with real storage (the other tasks go through the same M6 cells).

Deferred: classifier training, SAE training, steering and final scientific evaluation (post-M8, separately
authorized); M8 trusted authorization and audit.

## 29. M8 boundary and scientific production NO-GO

M7 establishes offline engineering functionality only. It authorizes no pretrained execution, production data use,
scientific training or evaluation, human campaign, scientific judge acceptance (D-281), SAE training, steering or
activation deletion. The approved eight-step post-M8 scientific workflow (D-247) is unchanged. M8 has not started.
Scientific production remains NO-GO.

## M7.1 review corrections C1-C10 (2026-12-21)

M7.1 implements the independent-review correction round C1-C10 and the owner-approved refinement of D-302. It changes
no approved M7 decision (D-287..D-301, D-303), no M0-M6.3 test and no stored data. Scientific production remains
NO-GO and M8 has not started.

### M7.1-1. Starting state

Branch `activations`, HEAD `8d00f0ccd5553d5fda7da05ee94fbb0005c1211f`, nothing staged. The M7 candidate (tracked
modifications and untracked M7 files) was copied unchanged to a scratch snapshot with SHA-256 inventories before any
change; the M7 review package was kept. The unrelated untracked file `tatus --short` was left untouched and excluded
everywhere. M7 baseline: 1735 passed, 1 skipped, 21 deselected.

### M7.1-2. Correction matrix

| Finding | Severity | Decision | Modules | Tests |
|---|---|---|---|---|
| C1 population, purpose, role, task, horizon identity; exact evaluation membership | critical | D-304 | observations, weighting, normalization, contrastive | unit C1; integrated A |
| C2.1 weight-table validation | critical | D-305 | weighting, streaming | unit C2; integrated C |
| C2.2 fresh single-pass statistics | critical | D-305 | streaming, normalization, contrastive | unit C2; integrated C |
| C2.3 normalization and contrastive compatibility | critical | D-306 | observations, streaming, contrastive | unit C2.3; integrated C |
| C3 exact physical delivery; immutable index accessor | high | D-309 | retrieval, `activations.store.reader` | integrated B |
| C4 payload accounting | high | D-308 | streaming, retrieval | unit C4; integrated C |
| C5 SAE membership evidence; source-linked subsets | critical | D-310 | sae, retrieval | integrated E |
| C6 coverage evidence compatibility | critical | D-311 | temporal | integrated E |
| C7 interpretable, integrity-checked diagnostics; P1-P5 coverage | high | D-307 | observations, contrastive, `testing.m7_fixtures` | unit C7; integrated D |
| C8 displacement dimensions; control identity | high | D-312 | coordinates | unit C8; integrated F |
| C9 execution order over all points | moderate | D-313 | intervention | unit C9; integrated F |
| C10 refined D-302; comparison, currency, outcomes | high | D-302, D-314 | instrumentation | unit C10; integrated F |

### M7.1-3. Defect reproductions: original and corrected

One script exercises every finding through the public API, on the preserved M7 candidate and on the corrected tree
(synthetic observation sets, virtual retrievers, and the real tiny-model chain with a retained subset). Where a
defect needs an otherwise unreachable inconsistent index, the reader's cached index object is mutated in memory and
the injection is stated; the published index on disk is never changed. Exceptions are recorded with type and
message, so an API mismatch is never mistaken for a correction (the script adapts to the two signatures of
`check_reviewable` and `sae_stream`).

| Check | Original candidate (defect present) | Corrected (outcome) |
|---|---|---|
| C1A | 9 foreign final-evaluation observations evaluated | refused: not the view's frozen membership |
| C1A2 | a 4/9 subset evaluated | refused: 4 observations for a view of 9 |
| C1A3 | 10 included for 9 members (duplicate) | refused: duplicate observations |
| C1B | relabelled `purpose=training` kept its view id and built a contrastive population | refused at validation: purpose is not the kind's purpose |
| C2.1a | position-uniform table on a trace-balanced view (weight sum 9 instead of 3) | refused: policy differs |
| C2.1b | edited weights under the same policy (weight sum 7.67) | refused: table differs from the policy over the membership |
| C2.2a | partial stream fitted (count 7 of 9) | refused: stream not fresh |
| C2.2b | exhausted stream accepted by identity normalization | refused: stream not fresh |
| C2.2c | contrastive direction from a stream suffix | refused: stream not fresh |
| C2.3a | normalized stream for an original-space population | refused: not the population's own view |
| C2.3b | artifact B stream for an artifact-A population | refused: not the population's own view |
| C2.3c | P2 artifact applied to a P4 view | refused: fitted for P2, not P4 |
| C4 | declared bound 48 B accepted, 96 B delivered | refused before any read: 96 B (float64) > 48 B |
| C7a | categories are 16-hex digests | readable canonical text of the error categories |
| C7b | emptied diagnostics under the original id accepted | refused: diagnostics fail their integrity check |
| C8a | 2-d decoder vector for hidden 3 | refused: dimension mismatch |
| C8b | opposite control of a layer-0 reference labelled layer 1 | refused: control keeps the reference's identity |
| C9 | op0 {5, 7} and op1 {6} at layer 0 accepted | refused: interleaved schedule |
| C10.1 | 10 vs 20 tokens labelled fixed workload read as direct overhead | refused: needs workload identity |
| C10.2 | research capture timings accepted by `overhead` | refused: research-development expenditure |
| C10.3 | CAD and USD summed in one generic unit | refused: different currencies, no conversion |
| C10.3b | ratio quantities summed | refused |
| C10.4a | 12 correct of 10 accepted | refused at validation |
| C10.4b | unpaired comparison returned a defined ratio 2.0 | status `unpaired`, no ratio |
| C3a | missing block: unwritten memory returned as a complete tensor | refused: no successful physical delivery |
| C3b | duplicate block delivery accepted | refused: delivered by more than one block |
| C3c | clearing the object returned by `index()` emptied the cached index (12 to 0 blocks) | unchanged (12 blocks): a copy is returned |
| C5a | 1 core reference accepted for 22 required | refused: added or omitted positions |
| C5b | key `@0` with position 1 delivered | refused: the key does not name its coordinate |
| C5c | legitimate retained subset refused (original vs physical record) | consumed; 11 subset entries equal to direct fetches |
| C6 | capture A's record with capture B's checkpoint: 11 coordinates reported verified | refused: not evidence about this record |

All 31 defects were present on the original candidate; all 31 are refused or correct on the corrected tree.

### M7.1-4. Identity and leakage (C1, D-304)

Observation-set ids now cover population identity and kind, role manifest, selection, task, horizon, termination
convention, membership, complete observation content and metadata; research roles must be roles of the kind. View
ids cover purpose, population, kind, task, horizon, research roles, membership, content and count, and the
validator requires `purpose == purpose_of(kind)`: a serialized final-evaluation view cannot be relabelled for
training, either alone or together with its kind. Consumers re-validate received records because `model_copy`
skips validation. `check_view_members` establishes exact membership (any order; missing, duplicate, extra, foreign
and substituted records refused). `evaluate` uses it, checks that the spec's kind equals the view's and that every
score is finite and numeric; final scientific evaluation stays refused. `require_training` re-checks eligibility at
normalization and contrastive entry points.

### M7.1-5. Statistical completeness (C2.1, C2.2, D-305)

`check_weights` recomputes `weights_for` from the view's declared policy and complete frozen membership and compares
the whole table (weights, `n_by_trace`, traces, observations, denominator, membership digest). Stream objects are
single-pass: a second `batches()` call is refused, and a resume is a new stream with a checkpoint.
Normalization of every kind (identity included) and contrastive construction call `require_fresh`, iterate the
stream themselves, refuse a member delivered twice and require every member exactly once, with the count and weight
sum (or within-class sums) equal to the frozen values, before any artifact exists. Artifacts record the digest of the
weights used. No accumulator state is resumed.

### M7.1-6. Normalization compatibility (C2.3, D-306)

`check_normalization_compatible` binds an artifact to its representation, task and horizon (and to a training
population). Held-out views apply frozen training statistics without the training membership, which the integrated
test confirms on real storage. A contrastive direction requires a fresh stream of the population's own view (view id
and membership), its transformation artifact (none for the original space), and no loss weights. Raw/normalized
substitution, a different artifact, a dimensionally identical but unrelated view and partial streams are refused.

### M7.1-7. Exact delivery (C3, D-309)

The retriever records the deliveries of every planned (row, layer) slot. A slot no verified block delivered is
`not_delivered`: strict mode refuses the batch (all-or-nothing), and diagnostic mode reports the status, keeps the
verified partial rows and returns no completed tensor. A second delivery is an inconsistent index and is refused in
both modes. Nothing allocated with `torch.empty` can reach a caller unfilled. `failed_coordinates` (corrupt block,
missing or duplicate delivery) is counted separately from `unavailable_coordinates` (evidence says unavailable). `ActivationReader.index`
returns `model_copy(deep=True)`: pydantic frozen models do not freeze their lists, so the previous accessor exposed
the cached authoritative index to mutation.

### M7.1-8. Payload definitions (C4, D-308)

All quantities are tensor payload (element count times element size), never process RSS, allocator overhead or
total host memory.

| Quantity | Definition |
|---|---|
| logical bytes | requested coordinates times hidden size times source-dtype width |
| decoded bytes | whole decoded blocks |
| cache bytes | the declared byte-bounded block cache |
| native batch | rows x layers x hidden x source width |
| computation batch | the same in the declared computation dtype |
| delivered batch | the tensor `Batch.x` given to the caller (float64 after normalization) |
| transform workspace | two delivered-size float64 temporaries of `apply_normalization` |
| metadata | per-observation references, order and weights (O(N); not activation payload) |

`max_batch_payload_bytes` bounds the delivered batch and refuses an impossible configuration before any read; every
delivered batch is re-measured. Tests check acceptance at the exact limit and refusal one byte below for native,
float64-computation and normalized streams, against an independent `numel * element_size` measurement. The
retriever's peak now includes the computation-dtype copy during conversion.

**Correction to section 24.** The M7 statement that live payload is at most batch + declared cache + one decoded block
holds for native-dtype delivery only: with a wider computation dtype, the conversion copy coexists with the native
batch, and a normalized stream delivers float64 tensors (twice the float32 batch) plus its workspace. The M7
`max_batch_payload_bytes` used the source width and could accept a configuration whose delivered batch exceeded it
(C4 reproduction: 48 B bound, 96 B delivered). The virtual-stream figures in section 24 (65536 B per batch) are
correct because those streams are raw float32; the monitored available-memory figures are process-level observations,
not payload measurements.

### M7.1-9. SAE and subsets (C5, D-310)

`check_membership` recomputes the expected references from the re-validated M6 record: core members in priority
order with every processed position `0..processed-1`, or reservoir entries in recorded priority order with their
member evidence. Any added, omitted, duplicated, reordered, shifted or evidence-substituted reference is refused at
view and at stream time; `sae_stream` takes the M6 `source` and checks the view's source id and member/entry
digest. `SaeReference` refuses a key that does not name its own coordinate. The view digest covers the complete
reference content. References keep the M6 member's original storage record. Retrieval accepts that original record
only for a retained subset whose verification is source-linked to it and compared with it; both identities stay
explicit. The legitimate subset entries are now consumed, equal to direct fetches, within the subset's verified
scope. Delivery stays raw and memberships are never combined.

### M7.1-10. Coverage (C6, D-311)

`coverage_source` counts a checkpoint as verification only when it is a `CopyVerificationRecord` of the same trace,
capture, storage record, logical content and representation; a retained subset needs source-linked evidence compared
with its original record, and verified coordinates must lie inside the stored ones. Otherwise it raises
`CoverageEvidenceRefused`, and the foreign checkpoint is never counted. `CoverageSource` records trace,
storage-record, original-record and verification identities. `plan_coverage` refuses evidence mapped under another
capture key or naming another trace than the requirement. Status distinctions (verified, stored_unverified,
captured_unavailable, never_captured, unknown), union accounting and the unchanged ledger digest are preserved.

### M7.1-11. Diagnostics (C7, D-307)

Each label-subtype field is its own audit covariate `subtype:<field>`, for example `subtype:active_error_types`,
`subtype:partially_repaired_ids` and `subtype:historical_error_ids` for P2, and `subtype:prefix_state`,
`subtype:prior_target_ids` and `subtype:trace_quota_class` for P1/P3/P4/P5. The original whole-dictionary covariate
is kept. Lists are multi-valued: each element is counted once per observation, so frequencies can exceed n (stated in
the notes), and `<none>` (an empty list) is distinct from unknown. Raw and within-class weighted frequencies and
weighted unknowns are reported, and prefix versus retrospective availability is kept. Dictionaries are summarized by
canonical JSON text, never only a digest. The diagnostics id covers the contrastive id, the observation-set id and
the complete content. `check_reviewable(pop, diagnostics, obs_set)` re-validates and recomputes them and refuses
empty, forged, incomplete or unrelated diagnostics. The M6 scripted chain gives P1-P5 observation sets: P1, P2 and
P4 have both classes and reviewable diagnostics; the conditional P3 and P5 have only positives in this fixture, so
contrastive construction is refused for them.

### M7.1-12. Steering safeguards (C8, D-312)

Every displacement constructor (`_displacement`, reached by all public constructors) requires exactly the single
layer's hidden size. Random and opposite controls require the reference's representation, model, layer and
dimension. `directional_ablation` refuses mismatched widths. Nothing is applied to a model.

### M7.1-13. Intervention ordering (C9, D-313)

`check_execution_order` compares each operation's first (position, layer) point with the latest point of all earlier
operations, not just adjacent first points. Interleaved schedules (e.g. op0 {5, 7} and op1 {6} at layer 0, or op0 {5,
6} at layer 0 and op1 {5} at layer 1) are refused conservatively, and no per-point decomposition is inferred.
`activation_state` applies the same check before deriving prior-operation state, so prior operations are those with a
smaller application index of a forward-ordered schedule. The feasibility taxonomy is unchanged.

### M7.1-14. D-302 (refined, owner-approved)

D-157 records and their `cost_scope` are preserved; the adapter keeps the original scope and unit in its
environment. Natural research generation, capture, transfer, storage and verification are research-development.
Detection, SAE, temporal-context and intervention metrics are classified by the purpose their record declares:
inference-time gives the inference category, research-development gives the development category (classifier, SAE
or intervention development). A measurement whose purpose cannot be determined (no metric or subject category,
declared inference-time) is `unresolved`. `deployment_overhead` and `overhead` refuse unresolved measurements,
never silently assigning them to research or inference.

### M7.1-15. Computational comparison and currency (C10, D-314)

- **Overhead.** `overhead` refuses research and unresolved latency or token measurements and differing timing
  boundaries or methods. A fixed-workload comparison needs the same declared `workload_id` and measured, identical
  generated-token counts.
- **Monetary adaptation.** Adapted records keep the currency (as the unit), price source, estimation basis,
  hardware, scope and subject.
- **Aggregation.** `aggregate` refuses cross-currency sums (no exchange-rate conversion exists), different
  quantities and non-additive units (`ratio`, `bytes_per_second`, `*_per_*`). It keeps duplicate protection, and
  the overlap protections of `naive_sum` and `elapsed_union` are unchanged. Aggregates record their price sources,
  estimation bases, subjects, scopes and hardware.
- **Outcomes.** `EvaluationOutcome` requires `0 <= correct <= evaluated`, and a paired outcome names its
  `pairing_sha256`. Without shared pairing evidence (with the same question membership and counts) the status is
  `unpaired`; the other explicit statuses are unchanged.

### M7.1-16. Integrated coverage (groups A-F)

`tests/end_to_end/test_m71_integrated.py` covers the following through public interfaces, on the real tiny-model
chain with a retained subset (layers 0-2 of one trace) and on the M6 scripted P1-P5 chain:

- **(A)** real population identity and exact evaluation membership, with final evaluation refused;
- **(B)** exact delivery with cached-index fault injection, in strict and diagnostic modes, and the immutable
  accessor;
- **(C)** fresh passes, weight validation and float64 payload limits on real storage, with held-out application;
- **(D)** P1-P5 observation sets, readable diagnostics and contrastive construction or refusal;
- **(E)** SAE membership refusals, legitimate subset consumption equal to direct fetches, and coverage evidence;
- **(F)** controls, interleaved order, and real D-157 `ComputeMeasurement` records: research categories refused
  as deployment overhead, capture timings refused by `overhead`, and real throughput records refused as
  non-additive.

`tests/unit/test_m71_corrections.py` adds targeted regressions with real `ComputeMeasurement` and `CostEntry`
records.

### M7.1-17. Test changes

New: `tests/unit/test_m71_corrections.py` (17 tests) and `tests/end_to_end/test_m71_integrated.py` (6 tests). Each
modification of an existing M7 test encodes corrected behaviour and is marked `M7.1` in place:

| File | Change | Reason |
|---|---|---|
| `test_m7_statistics.py` | calibration role `calibration` becomes `natural_calibration` | the old synthetic role is not a role of `natural_calibration` (C1 role validation) |
| `test_m7_statistics.py` | training-kind set with a development role: refusal now at set construction | C1 refuses it when the observation set is built, not later at fitting |
| `test_m7_statistics.py`, `test_m7_integrated.py` | `check_reviewable(pop, bal, obs)` | C7 recomputes diagnostics against the observation set |
| `test_m7_consumers.py`, `test_m7_integrated.py` | `sae_stream(..., source=...)` | C5 re-validates membership against the M6 record at consumption |
| `test_m7_consumers.py`, `test_m7_integrated.py` | fixed-workload conditions declare `workload_id`; the zero-denominator case uses free-running data | C10.1: differing token counts are not a fixed workload |
| `test_m7_consumers.py` | the unknown latency names the same timing method as its counterpart | C10: timing boundaries and methods must match |
| `test_m7_consumers.py`, `test_m7_integrated.py` | paired outcomes carry `pairing_sha256` | C10.4: pairing needs evidence |

Fixture changes:

- `testing.m7_fixtures.synthetic_observation_set` builds the new identity fields.
- `VirtualRetriever` applies the declared computation dtype, like the real retriever.
- `scripted_task_world` is new.

No M0-M6.3 test was modified (verified byte-for-byte against HEAD). No test was weakened, removed, skipped or marked
xfail.

### M7.1-18. Final results

Command: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default`, run sequentially under the memory
watchdog.

| Run | Result | Exit |
|---|---|---|
| Focused M7 + M7.1 (8 files) | 75 passed | 0 |
| Full suite after corrections | **1758 passed**, 1 skipped, 21 deselected, 0 failed (435.6 s) | 0 |
| Documentation and hygiene tests after documentation | recorded in the review package (verification outputs) | recorded |
| Final full suite after documentation | recorded in the review package (verification outputs) | recorded |

Reconciliation: 1735 (M7) + 23 new M7.1 tests = 1758. The 52 M7 tests remain 52 (8 modified in place, none removed);
the skip (1) and deselections (21: `network` and `browser` markers, deselected by the default `addopts`) are
unchanged from M7.

### M7.1-19. Memory monitoring

Every run used a 400 MB critical available-memory threshold; none reached it and none was terminated. Lowest
available physical memory: reproductions 2600-6193 MB, focused 6042 MB, full suite 5524 MB (commit headroom at least
11774 MB), final runs as recorded in the review package. One reproduction run completed while a power loss
zero-filled its log and memory record; the files are preserved and the run was repeated with identical results.
These are process-level observations of the machine, not tensor-payload measurements (M7.1-8).

### M7.1-20. Limitations and authorization

- **Diagnostics.** Covariate values come from the existing label-derivation subtype evidence. Nothing is inferred
  where a field is absent, and no imbalance threshold exists.
- **P3 and P5.** The conditional tasks have one class in the scripted fixture, so their contrastive diagnostics are
  exercised through refusal only.
- **Execution order.** The check is conservative: legitimate interleaved schedules, if ever needed, require an
  explicit per-point decomposition decision.
- **Purpose.** The classification relies on the purpose the D-157 record declares. Records without a determinable
  purpose stay `unresolved`.
- **Memory.** Per-observation metadata remains O(N) in memory (D-289).

M7.1 is offline engineering only. It authorizes no pretrained execution, weights download, GPU or paid service,
scientific data collection, classifier or SAE training, steering, final scientific evaluation, retention release or
deletion, M8, or Stage 6 handoff. Nothing was staged, committed or pushed; the owner handles Git publication. M7 is
not declared accepted, and scientific production remains NO-GO.

## M7.2 review corrections R1-R4 (2026-12-21)

M7.2 is a narrowly scoped correction round. After independent review of M7.1 the owner approved exactly four remaining
corrections, R1-R4; every other M7.1 correction is accepted subject to regression integrity. The corrections are
engineering entries D-315..D-319 implementing previously approved requirements; no scientific decision, threshold,
configuration or production policy is introduced.

### M7.2-1. Starting state and baseline

Branch `activations`, HEAD `8d00f0ccd5553d5fda7da05ee94fbb0005c1211f` (M0-M6.3 committed; M7 and M7.1 uncommitted),
nothing staged, the unrelated untracked file left untouched and excluded. Before any change the complete M7.1
candidate (452 tracked and untracked files) was copied outside the repository with a SHA-256 inventory. Baseline:
1758 passed, 1 skipped, 21 deselected, exit 0.

### M7.2-2. Correction matrix

| Finding | Priority | Decision | Correction |
|---|---|---|---|
| R1 matched-comparison normalization | high | D-315 | `fit_normalization(..., comparison=)` through the authoritative `view_observations` path |
| R2.1 core and reservoir requirements | critical | D-316 | requirements built from the re-validated M6 membership; `sae.member_record` binds every record to its member |
| R2.2 verified coverage authority | critical | D-317 | `CoverageSource` carries its record and checkpoint and is re-derived at `plan_coverage`; streaming method only; synthetic stays synthetic |
| R3 measurement compatibility | high | D-319 | role quantities and units, measurement-level execution evidence, permitted pairs, explicit cost aggregation basis |
| R4 pipeline-owned payload lifetimes | moderate | D-318 | references released before the next fetch; per-phase pipeline bound |

### M7.2-3. Original candidate reproduction results

Reproductions use public interfaces on the preserved M7.1 source: the real offline chain (random-weight tiny CPU
model, M4 capture, M5 storage and streaming verification, real source-linked retained subsets, M6 annotation,
eligibility, populations, core and reservoir) for R1 and R2, synthetic measurements for R3, and real CPU PyTorch
tensors with weak references for R4. No fault injection is used; R2.1 supplies a mapping with one substituted value,
R2.2 constructs a public `CoverageSource` by hand.

| Check | Outcome on the M7.1 candidate | Classification |
|---|---|---|
| R1 | matched training view, correct weights and stream; fitting refused: "the view's comparison view was not supplied (or another was)" | reproduced functional defect (regression of approved V0 functionality) |
| R2.1 | core member A mapped to the record of trace B: the requirement item names trace B with B's positions and counts as complete | reproduced invariant violation |
| R2.2 | hand-filled `verified` mapping without any checkpoint: 1 coordinate reported `verified` | reproduced invariant violation |
| R3.1 | contradictory measurement hardware under one outer configuration hash: accepted as direct overhead on an identical workload | reproduced invariant violation |
| R3.2 | generated-token field holding a model-forward count in forwards: accepted as an identical workload | reproduced invariant violation |
| R3.3 | per-question cost against a population-total cost: `defined`, 1.0 seconds per additional correct | reproduced invariant violation |
| R4 | at the start of every next fetch, the previous fetched and delivered tensors were still alive (native, float64 computation and normalized float64) after the caller released its batch | reproduced accounting defect (real tensors) |

None of the findings is narrower than reported. Two details: in R2.1 the original builder never consulted the core
member's own evidence, so the substituted record also changed the coordinates (same length here, a shorter record
shortens the requirement); in R4 the retention was in the stream generator's locals (`res`, `x`, `batch`), not in the
retriever.

### M7.2-4. Corrected reproduction results

| Check | Outcome on the corrected tree |
|---|---|
| R1 | fitted: count 15 of the 15 matched observations (of 32) |
| R2.1 | refused: "the supplied record is not the member's original storage record (another trace; another capture; another storage record)" |
| R2.2 | refused: a `CoverageSource` without its storage record cannot be constructed; a hand-filled one with its record is refused at planning |
| R3.1 | refused: "the latency measurements state different hardware" |
| R3.2 | refused: "generated-token count is 'model_forwards' in 'forwards', not generated tokens" |
| R3.3 | `incompatible` (different aggregation bases) |
| R4 | no previous fetched or delivered tensor alive at any next fetch in the three configurations |

The new tests were also run against the M7.1 source: 28 of 30 fail there; the two that pass are preservation tests
(early termination and failure release; exact delivered-payload limit).

### M7.2-5. Matched-comparison normalization (R1, D-315)

`fit_normalization` takes `comparison=` and passes it to `view_observations`, the same membership check used by
streaming and weighting. A view built with a comparison fits exactly its common verified membership; a missing,
different or foreign comparison is refused, and so is a comparison supplied for a view that has none (a comparison
is never ignored). Each single-layer view fits its own artifact; numerical statistics are never shared between
layers. Training-only roles, exact view, representation, task and horizon identity, `check_weights`, fresh
single-pass streams and the variance safeguard are unchanged.

### M7.2-6. Independent matched statistical reference checks

On the matched-layer world (eligibility on layer 0; trace 3 retains a subset without layer 2; trace 1 retains
layer 3 only at generated positions 0..4), the comparison over layers 2 and 3 excludes trace 3 and trace 1's later
positions. For each layer the test recomputes the trace-balanced weights over the matched observations (`1 / n` per
trace after the intersection), fetches those observations directly with a strict retriever and computes the weighted
mean and variance independently: both agree with the fitted artifact to 1e-9, as do the count and the weight sum. On
layer 2, trace 1's excluded positions are readable; including them changes the weighted mean, so the exclusion is
observable. A comparison over layers 0 and 1 excludes nothing and fits the same statistics as the ordinary view. The
frozen layer-2 artifact applied to the development-validation view equals `apply_normalization` on a direct fetch.

### M7.2-7. Authoritative SAE coverage construction (R2.1, D-316)

`requirement_from_core` re-validates the core and builds its items from `core_references`, whose per-member check is
now the shared `sae.member_record`: the supplied record must validate (content-addressed), name the member's trace,
capture and original storage-record id, and (for reservoir members) the member's prompt offset; the mapping key is
never trusted and a retained subset does not replace the member's original record. Processed positions must equal
the member's. `requirement_from_reservoir` re-validates the reservoir; with `records_by_trace` it binds every member
and refuses entries beyond the record's processed positions. Without records, a substituted member prompt offset is
still refused at planning (below). M6 selection and reservoir sampling are untouched.

### M7.2-8. Verification and retained-subset evidence (R2.2, D-317)

A `CoverageSource` now carries its `ActivationStorageRecord` and optional `CopyVerificationRecord`, plus the derived
`verification_basis`. `plan_coverage` re-derives each source from that evidence (`check_source`) and refuses any
difference: a hand-filled verified mapping, an invented verification id, or a mapping mutated after construction.
The record and checkpoint are re-validated (both content-addressed). Only the streaming method in
`STREAMING_METHODS` gives `verified` (`verified_current`, or `retained_subset` for a source-linked subset compared
with its original); other methods are refused. A synthetic fixture checkpoint stays `stored_unverified` and is counted
in `details.synthetic_fixture_coordinates`; outside synthetic records it is refused. Every item must name the
source's trace and prompt offset, and one capture cannot carry items of two traces (the M7.1 check looked at the first
trace only). Statuses `verified`, `stored_unverified`, `captured_unavailable`, `never_captured` and `unknown` are
unchanged; an item position beyond the processed positions remains `never_captured`. A sufficient retained subset
completes a requirement, an insufficient one leaves it incomplete, an unrelated one is refused. Planning stays
read-only: the tests check the obligation ledger digest and a digest of every file under the fixture tree before and
after planning.

Limit: the checkpoint contract cannot prove that a well-formed `CopyVerificationRecord` was produced by a real
verification run; planning establishes that it is evidence about this record, as eligibility does. No age threshold,
new verification policy or store re-read is introduced.

### M7.2-9. Computational measurement compatibility (R3.1, R3.2, D-319)

`overhead` now requires a permitted condition pair (treated differs from baseline and is not `baseline`) and checks:

- role quantities: latency is a D-157 time quantity in seconds or GPU seconds, the same quantity in both conditions;
  generated tokens are `generated_tokens` in tokens; optional count roles match in quantity and unit and are not
  times, rates or peaks;
- measurement-level evidence: a measurement configuration hash that contradicts its condition's, different hardware
  within a condition or between the latency measurements, and different device kind, synchronization or warm-up are
  refused; the existing timing boundary, method, workload identity and category checks stay;
- missing information is distinguished from contradictions: one-sided hardware or execution fields are reported in
  `execution_evidence` (`status: incomplete`, with gaps) and never invented.

Integrated: D-157 `ComputeMeasurement` records with `HardwareConfig` through `from_compute_measurement` are accepted with
consistent hardware and configuration and refused with contradictory hardware or a contradicting configuration hash;
the real fixture records keep generated tokens as research-development expenditure.

### M7.2-10. Cost aggregation and interpretation safeguards (R3.3, D-319)

`EvaluationOutcome` gains `cost_basis` (`population_total`, `per_question`, `per_token`, `per_batch` or `rate`). An
incremental cost per additional correct answer requires the same expenditure quantity in both conditions (two
quantities sharing a unit are `incompatible`), no peak quantity, and both costs `population_total` over the paired
population; differing or unstated bases are `incompatible` and no conversion factor is inferred. Question membership,
evaluation counts, pairing evidence, currency, category and additivity checks are unchanged, and every existing outcome
(defined, cost-saving improvement, no improvement, regression, unknown, unpaired, incompatible) is still produced.
`aggregate` additionally refuses summing peak quantities. No scalar inference cost function is selected.

### M7.2-11. Pipeline ownership and tensor lifetime (R4, D-318)

After the caller resumes iteration the stream deletes its own references to the delivered batch (`batch`, `x`,
labels, weights, references) before the next fetch, and releases the fetch result as soon as its tensor is taken;
`fit_normalization` and `contrastive_direction` drop their batch reference before requesting the next one. The caller's
batches are never reused, modified or invalidated. No forced garbage collection is added. Order, checkpoint semantics
and completion accounting are unchanged.

Weak-reference checks with real CPU tensors read, at the start of every next fetch, which previously fetched or
delivered tensors are alive: none in native, float64-computation and normalized float64 streams, with consecutive
full batches and a final partial batch, with the cache disabled and enabled (real retriever), after early termination
and after a retrieval failure. Tensors retained by the caller stay alive only through the caller and are unchanged
after later deliveries (compared with snapshots and with direct fetches). An alias of a caller-retained tensor (native
delivery returns the fetched tensor itself) is the caller's.

### M7.2-12. Corrected payload-accounting guarantees

Unchanged: `max_batch_payload_bytes` bounds the delivered tensor (computation dtype or normalized float64), is refused
before any read when impossible, and each delivered batch is re-measured; the exact-limit and one-byte-below tests
pass. Changed: `pipeline_peak_bound_bytes` is the maximum over the sequential phases of one batch plus the declared
cache, because no previous pipeline-owned batch overlaps the next one:

| Phase | Live pipeline-owned payload |
|---|---|
| fetch | native batch (twice for a diagnostic retriever: verified rows and the assembled tensor) |
| conversion | native batch + computation-dtype copy (only when the dtype changes) |
| transformation | input + float64 copy (unless already float64) + centred temporary + output (identity: input + copy) |

Aliases are counted once (an untransformed delivery is the fetched tensor; a float64 input is not copied). Excluded
and stated separately: one decoded block during the fetch (measured by the retriever's `peak_live_payload_bytes`),
the declared cache, caller-retained batches, per-observation metadata (O(N)) and process RSS or allocator behaviour.
Releasing a Python reference does not imply memory is returned to the operating system. The M7.1 figure summed the
phases, which double-counted payloads that never coexist and did not account for the previous batch.

### M7.2-13. Integrated regression coverage

| Group | Path |
|---|---|
| A | M6 research population, verified M5 coverage with retained subsets, matched layer comparison, independent single-layer views, global weights, complete fits, independent numerical reference, held-out application |
| B | M6 core and reservoir, original and retained activation evidence, requirements, verified sources, read-only planning with union accounting and an unchanged ledger and storage tree |
| C | D-157 `ComputeMeasurement` and `CostEntry` records, M7 adaptation, condition and measurement compatibility, overhead and cost-effectiveness outcomes |
| D | bounded real retrieval, stream, conversion and normalization, caller release or retention, next fetch, weak-reference lifetime and payload checks |

### M7.2-14. Existing test modifications

Three existing test files changed, fixtures only; no assertion was changed, weakened or removed, and no skip or xfail
was added. Each change is marked `M7.2 (R3)` in place.

| Test | Why the fixture was insufficient | Change | Negative regression |
|---|---|---|---|
| `test_m7_consumers.py::test_overhead_cost_effectiveness_compute_matching_and_pareto` | latency and generated-token measurements used the placeholder quantity `q`; paired outcomes stated no cost basis | `_m` takes `quantity` (default unchanged); `_cond` uses `wall_clock_latency` and `generated_tokens`; outcomes state `population_total` | `test_r3_incompatible_quantities_and_units_are_refused`, `test_r3_cost_aggregation_basis_and_quantity` |
| `test_m71_corrections.py::test_overhead_enforces_workload_identity_and_categories` | the same placeholder quantity | `_cond` uses the two D-157 quantities | as above |
| `test_m71_corrections.py::test_outcomes_bounds_and_pairing_evidence` | no cost basis | outcomes state `population_total` | as above |
| `test_m7_integrated.py::test_f_intervention_and_computational_provenance` | the same placeholder quantity and missing basis | the measurement lambda takes a quantity; conditions and outcomes as above | as above |

### M7.2-15. Final test-count reconciliation

| Run | Scope | Result | Exit |
|---|---|---|---|
| focused, before fixture changes | M7 and M7.1 files | 71 passed, 4 failed (the four R3 fixtures of M7.2-14) | 1 |
| new tests on the M7.1 source | M7.2 files in a copy of the candidate tree | 28 failed, 2 passed (preservation tests) | 1 |
| focused | M7, M7.1 and M7.2 files | 105 passed | 0 |
| full suite after the code changes | all | 1788 passed, 1 skipped, 21 deselected | 0 |
| documentation and hygiene after final edits | register, inventory and hygiene tests | recorded in the review package | - |
| final full suite after documentation | all | recorded in the review package | - |

Reconciliation: 1758 (M7.1) + 30 new = 1788 passed. New: 18 in `tests/unit/test_m72_corrections.py` (11 functions,
two of them parameterized over 3 and 6 cases) and 12 in `tests/end_to_end/test_m72_integrated.py` (8 functions, one
parameterized over 5 cases). The four modified tests keep their counts; nothing was removed, skipped or deselected.
The skip is the existing `reasoning-gym` module skip and the 21 deselected tests are the `network` / `browser`
markers excluded by the default options. Every M0-M6.3 test file is byte-identical to HEAD.

### M7.2-16. Resource monitoring

Every run used the memory watchdog (available physical and commit memory sampled every 2 s, 400 MB critical
threshold), sequentially. No run reached the threshold or was terminated; the lowest available physical memory was
1944 MB (full suite). No production memory benchmark was run: payload figures are tensor element counts times element
sizes, and the watchdog figures are process-level observations, not payload measurements.

### M7.2-17. Remaining limitations

- A well-formed `CopyVerificationRecord` cannot be proven to come from a real verification run; planning checks that it
  is evidence about the record (as eligibility does) without re-reading storage.
- `requirement_from_reservoir` binds members to records only when records are supplied; without them a substituted
  prompt offset is refused at planning, while the storage-record id of a member is not used by coverage.
- The execution-evidence check compares the fields the existing contracts carry (configuration hash, hardware, device
  kind, synchronization, warm-up, timing boundary and method); it does not establish hardware facts that were never
  recorded.
- `cost_basis` is a declared field; correctness of the declaration rests with the producer of the outcome.
- The pipeline bound covers tensor payload in the stream and internal consumers; allocator caching, Python object
  overhead and caller-retained batches are outside it.

### M7.2-18. Authorization status

M7.2 is offline engineering only. It authorizes no pretrained execution, weights download, GPU or paid service,
scientific data collection, classifier or SAE training, steering, final scientific evaluation, retention release or
deletion, M8, or Stage 6 handoff. Nothing was staged, committed or pushed; the owner handles Git publication. M7 is
not declared accepted, and scientific production remains NO-GO.

## M7.3 review corrections F1 and F2 (2026-12-21)

M7.3 is a closure patch for the two findings that remained after independent review of M7.2: F1 (aggregation-scope
compatibility of overhead) and F2 (payload inside one fetch). Both correct previously approved requirements
(engineering D-320, D-321); no scientific decision, threshold, configuration or production policy is introduced.

### M7.3-1. Starting state and baseline

Branch `activations`, HEAD `8d00f0ccd5553d5fda7da05ee94fbb0005c1211f`, nothing staged, M7 to M7.2 uncommitted, the
unrelated untracked file untouched and excluded. Before any change the complete M7.2 candidate (454 files) was copied
outside the repository with a SHA-256 inventory; it is identical to the inventory of the M7.2 review package.
Baseline: 1788 passed, 1 skipped, 21 deselected, exit 0.

### M7.3-2. Original reproductions

One script ran unchanged on both source trees, with real D-157 records, real CPU PyTorch tensors (2.14, CPU build) and
real M5 storage. Bytes are simultaneously live tensor storage, measured outside the implementation (M7.3-7).

| Check | M7.2 candidate | Classification |
|---|---|---|
| F1: 4 s "mean per question" against 6 s "total over 10 questions" | absolute change 2.0 s, relative overhead 0.5, evidence `consistent`, "direct overhead on an identical workload" | functional defect, as reported |
| F2.1: 24-byte batch, two 12-byte blocks, no cache | previous block alive at the next read; 48 live, 36 reported | object lifetime and accounting inaccuracy, as reported |
| F2.2: diagnostic float32 to float64, 24-byte native batch, one 24-byte block | 120 live, 72 reported | accounting inaccuracy, as reported (96 for the batch payload) and wider |

Narrower than reported: with a declared cache large enough to hold the previous block, that block is legitimately
cache-owned and was already counted, so F2.1 misreports only when the previous block is not in the cache. No retrieved
value was ever wrong in F2.

Wider than reported, all inside F2: the last decoded block also stayed alive during conversion and diagnostic
assembly (24 of the 120 bytes above, and strict conversion measured 96 against 72 reported); the retriever counter
omitted the assembled native tensor of a native diagnostic request (72 live, 48 reported); and a fetch served entirely
from the cache did not count the cache content.

### M7.3-3. Corrected behavior

| Check | Corrected tree |
|---|---|
| F1 without stated bases | refused: aggregation basis not stated, measurement scopes differ |
| F1 with the bases stated | refused: "different aggregation bases (per_question / population_total); no conversion is inferred" |
| F2.1 | previous block released; 36 live, 36 reported |
| F2.2 | 72 live, 72 reported by the retriever and by the pipeline bound |
| native diagnostic; strict float64 | 48 and 48; 72 and 72 |
| real M5 storage, 8 combinations of mode, dtype and cache | measured equals reported in all 8 (6 differed before) |

### M7.3-4. Aggregation-scope compatibility (F1, D-320)

`Measured` gains `aggregation_basis`, using the existing cost-basis vocabulary plus `per_attempt`. A mean basis is the
arithmetic mean per unit; `population_total` is the total over the condition's evaluation population. The field is
explicit evidence: absent means not established. D-157 records are unchanged and have no such field, so the adapter
takes it from the caller and keeps the free-text scope without parsing it.

`overhead` refuses latency or generated-token values whose bases differ, are not stated, or do not apply (`rate`;
tokens `per_token`). Equal numbers, units, hashes, workload ids or scope texts do not replace a basis. The adapter does
not carry a timing boundary, so two records covering "decode steps only" and "prefill and decode" used to be accepted;
latencies with different scope texts now need the same explicitly stated timing boundary. Optional counters are not
used in any derived value: contradictory bases are refused and a one-sided basis is an evidence gap.

Equal bases remain comparable: the tests cover totals and means per question, attempt, batch and token, for fixed and
free-running workloads. An unknown value needs no basis and stays unknown. The 40 s total against 6 s total comparison
returns -0.85. Cost effectiveness keeps its `population_total` rule; a cost whose own stated basis contradicts the
outcome's `cost_basis` is `incompatible`, and costs without a stated basis behave as before.

### M7.3-5. Within-fetch tensor lifetimes (F2.1, D-321)

After a block's rows are copied out, the retrieval loop drops both the block and the last row view, which would keep
the whole block's storage alive on its own. Cache-owned blocks, returned tensors, block verification, corruption
handling, exact-delivery checks, physical schedule, logical order and M5 storage are unchanged. No garbage collection
is forced.

### M7.3-6. Diagnostic conversion payload (F2.2, D-321)

With B the native and C the computation-dtype batch payload:

| Mode | Fetch phase | Conversion phase | M7.2 actual batch payload |
|---|---|---|---|
| strict, native | B | - | B |
| strict, converted | B | B + C | B + C |
| diagnostic, native | 2B (rows + result) | - | 2B |
| diagnostic, converted | B (rows) | B + C (rows + result) | 2B + C |

The third copy was avoidable: the result is now assembled from the row copies directly in the computation dtype. The
rows remain separately allocated, native, returned for complete and incomplete requests, and independent of the result.
The pipeline bound for a converted diagnostic batch therefore keeps its M7.2 value max(2B, B + C) = B + C whenever C is
at least B; what changed is that the actual payload now respects it.

How the figures relate: `pipeline_peak_bound_bytes` covers one batch's phases plus the declared cache and excludes the one
decoded block that is outside the cache while it is copied. That block overlaps the batch rows and the cache, and is
included in the retriever's `peak_live_payload_bytes`, which never exceeds the pipeline bound plus the largest decoded
block. Also excluded: byte buffers inside the M5 reader while it reads and decodes a block, tensors retained by the
caller, per-observation metadata, and process RSS and allocator behaviour. `max_batch_payload_bytes` still bounds the
delivered tensor.

### M7.3-7. Independent PyTorch evidence

`testing.m7_fixtures.PayloadProbe` observes a retriever from outside. A torch dispatch mode registers the storage of
every operation's output, the wrapped real `read_block` registers each decoded block, and all are held by weak storage
references. Views and aliases share a storage and count once; clones count separately. At each block read it lists which
earlier blocks are alive and whether the cache owns them. Its own test checks that a 12-byte view keeps a 48-byte
storage alive and visible. Expected byte counts are written by hand in the tests.

### M7.3-8. Integrated regression

`tests/end_to_end/test_m73_integrated.py` runs real M5 storage, its streaming verification checkpoint, the bound retriever
and at least four physical blocks, in strict and diagnostic mode, native and float64, with and without cache. Values
and logical order equal direct M5 reader reads, evidence rows are native and exact, and the measured peak equals both
the hand-computed payload and the counter. Diagnostic streams, raw and normalized, deliver the same values as strict
streams and stay within their bound plus one block. An incomplete request returns explicit statuses and exact evidence.

### M7.3-9. Existing test changes

Six existing tests in five files built valid comparisons without stating what their values aggregate. Their shared
fixtures now state `population_total`; each edit is marked `M7.3 (F1)`. No assertion was changed, removed or skipped.

| Test | Fixture changed |
|---|---|
| `test_m7_consumers.py::test_overhead_cost_effectiveness_compute_matching_and_pareto` | `_cond` |
| `test_m71_corrections.py::test_overhead_enforces_workload_identity_and_categories` | `_cond` |
| `test_m72_corrections.py::test_r3_legitimate_fixed_and_free_running_comparisons`, `::test_r3_incompatible_quantities_and_units_are_refused` | `_cond` |
| `test_m7_integrated.py::test_f_intervention_and_computational_provenance` | `meas` |
| `test_m72_integrated.py::test_c_d157_measurements_through_m7_adaptation` | `cond` (adapter argument and counter) |

Negative regressions: `test_f1_missing_or_inapplicable_latency_basis_is_never_read_as_a_total` and
`test_f1_generated_token_bases`. No payload assertion needed a change. Every M0-M6.3 test is byte-identical to HEAD.

### M7.3-10. Regression reconciliation

| Run | Result | Exit |
|---|---|---|
| unmodified M7 to M7.2 tests on the corrected source | 99 passed, 6 failed (the fixtures above) | 1 |
| M7.3 tests on the M7.2 source | 8 passed, 44 failed | 1 |
| M7.3 tests | 52 passed | 0 |
| focused M7 to M7.3, unit and end-to-end parts | 122 + 35 = 157 passed | 0 |
| full suite | 1840 passed, 1 skipped, 21 deselected | 0 |
| register, inventory and hygiene tests after the final documentation edits | recorded in the review package | - |

1788 + 52 new = 1840: 41 in `tests/unit/test_m73_corrections.py` and 11 in `tests/end_to_end/test_m73_integrated.py`.
The skip is the existing `reasoning-gym` module skip; the 21 deselected tests are the `network` / `browser` markers. On the M7.2 source the F1 tests fail because the `aggregation_basis` field does not exist there, so the
behavioral evidence for F1 on that source is the reproduction of M7.3-2, not those failures.

### M7.3-11. Resource monitoring

Every run used the memory watchdog with its 400 MB threshold; none reached it or was terminated. The full suite ran
alone and sequentially. Small targeted runs (each about a minute) ran two or three at a time, each under its own
watchdog; the lowest available physical memory in those was 2179 MB. No benchmark was run.

### M7.3-12. Remaining limitations and authorization status

- A stated `aggregation_basis` is a declaration. A caller who labels a per-question record `population_total` is not
  caught, because the free text is deliberately not parsed.
- `aggregate` does not derive a basis for its result: a sum has none until the caller states it, so `overhead` refuses it.
- Outside this scope and unchanged: `check_compute_matched` compares its criterion by unit and value only and does not
  check aggregation bases. It has no production caller; it should be reviewed before it is used for a real comparison.
- Payload figures are tensor storage bytes, not process memory; the M5 reader's decode buffers are not measured.

M7.3 authorizes no pretrained execution, weights download, GPU or paid service, scientific collection, classifier or SAE
training, steering, retention release or deletion, M8 or Stage 6 handoff. Nothing was staged, committed or pushed. M7
is not declared accepted, and scientific production remains NO-GO.
