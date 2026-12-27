# Annotation Methodology — `annotation-methodology-v1`

Status: **approved methodology, implementation Stage 5A** (2026-11-29; corrective patch 2026-11-29: populations v2, active/historical errors, activation-position causality, Rust-faithful token alignment). Pilot-dependent parameters are listed as
OPEN in §8 and are *not* finalized or scientifically validated. Decision IDs refer to
[`RESEARCH_DECISIONS.md`](RESEARCH_DECISIONS.md) (D-094 … D-109).

Code: `src/selfcorr/contracts/trace_annotation.py`, `src/selfcorr/contracts/probe_labels.py`,
`src/selfcorr/annotation/` (segmentation, alignment, judges, pipeline, labels).
Configuration: `configs/annotation/annotation.yaml`, `configs/annotation/external_resources.yaml`.

## 1. Annotation dimensions (Batch A, D-095)

Three independent dimensions. Every annotated event has exactly one `kind`, and its dimension follows from that kind.

| Dimension | Kinds | Notes |
|---|---|---|
| Mathematical validity | `original_error`, `propagated_error`, `uncertain_validity` (+ `commitment`: `committed` / `exploratory` / `uncertain`) | Segments without a validity event are valid reasoning. A step can introduce a new error **and** depend on earlier ones (`original_error` + `depends_on`). A `propagated_error` only inherits and needs ≥1 `depends_on`. Exploratory (rejected) hypotheses are never automatically committed errors. |
| Reasoning behaviour | `exploration`, `explicit_recognition`, `implicit_recognition`, `error_suspicion`, `false_recognition`, `reconsideration`, `correction_attempt`, `verification` | Behaviours may overlap and share evidence. Implicit recognition needs an `evidenced_by` link to a revision (correction attempt). False recognition cannot link to a real error. Labels describe observable text only. They never claim internal awareness. |
| Outcome | `successful_direct_repair`, `successful_alternative_recovery`, `partial_recovery`, `failed_recovery`, `harmful_revision`, `unresolved_error`, `censored`, `uncertain`, `not_applicable` | Linked to the error(s) it concerns (`outcome_of`) and to the attempt(s) that realised it (`realized_by`). Several attempts on one error each get an outcome. Harmful revisions `introduce` an error. |

Final-answer correctness (`final_answer`) is a separate field, filled by an independent verifier. It is never derived from local recovery.

### Relations (many-to-many)

`depends_on` (error → earlier error, acyclic), `recognizes`, `suspects`, `evidenced_by`, `attempts_repair`, `outcome_of`, `realized_by`, `introduces`, `reconsiders`, `verifies`. Allowed source/target kinds and causal order (a source cannot begin strictly before its target) are enforced by `RELATION_RULES`.

### Invalid states (rejected, never repaired)

- unknown event ids, self-relations and duplicate relations;
- impossible kind pairs and violations of causal order;
- `depends_on` cycles;
- a committed error without an outcome;
- an error that is both unresolved/censored and successfully repaired;
- two terminal outcomes for one error;
- `censored` in a complete trace;
- unresolved evidence without a review flag;
- evidence outside its segment, and inconsistent coordinates.

## 2. Evidence and measurement (Batch C, D-100, D-108, D-109)

- Judges return **segment number + exact quotation + occurrence index**. They never return offsets: a response containing offset fields is malformed.
- Code computes the offsets. An exact match within the segment is preferred. A match after whitespace/NFKC normalization is accepted only as a flagged `normalized` resolution. Ambiguous (repeated without an occurrence index), unmatched and invalid-segment quotes are kept, flagged `unresolved_evidence` and set to `needs_review`. That event then has no timing.
- An event may hold several noncontiguous evidence spans.
- All coordinates are zero-based and half-open:
  - generated-text characters and **original stored generated token ids**;
  - full-sequence tokens (`prompt_len + t`);
  - full-sequence characters, only when the decoded prompt equals the stored `prompt_text`.
- Boundaries are kept separate:
  - evidence spans;
  - onset interval `[onset_start, onset_end)` (width > 1 = uncertain onset, from `onset_from`);
  - confirmed observation boundary (end of the confirming evidence, `confirmed_by`);
  - step-completion boundary (end of the containing segment).
- Segmentation `paragraph-sentence-v1` is deterministic and an annotation view only. It splits on paragraphs, sentence ends and thinking tags, never inside LaTeX math, and tiles the text exactly. It never modifies the text or ids.
- Annotation inputs are never truncated. Over-budget requests become `deferred` / `context_overflow`.

## 3. Reference information (D-101)

Conditions: `reference_free`, `answer_guided`, `solution_guided` (experimental configurations).
- Provided material carries its source and reliability (`verified` / `unverified` / `model_generated` / `unknown`); anything but `verified` raises an `unreliable_reference` flag.
- A condition whose material is missing gives a `deferred` record and is never silently downgraded.
- The prompt states that alternative valid methods must not be marked as errors.

## 4. Strategies and judges (D-103, D-105)

- `full_trace` is implemented. `contextual_segmented` and `hybrid` are accepted configuration values, but no validated algorithm exists for them, so they raise `UnsupportedAnnotationConfig` (D-055 OPEN).
- Backends:
  - scripted (tests, synthetic only);
  - manual exchange (operator-run frontier comparisons through request/response files; no web automation, no API spend);
  - `ModelInferenceBackend` extension point (no implementation).
- Responses are parsed strictly (one JSON object, unknown fields rejected, rubric version checked).
- Malformed or contract-violating responses are retried up to `max_attempts`, then recorded as `failed`. Abstention is recorded as `abstained`.
- Every record stores:
  - the judge configuration (model, revision or snapshot, quantization, precision, serving backend, context window, decoding, token-counting method);
  - template and prompt SHA-256, rubric version and config digest;
  - every attempt, with a content-addressed raw response reference.
- Runs are resumable through an append-only store. A configuration change is refused, and a torn final line is detected.

## 5. Populations and probe tasks (Batch B, D-096 … D-099; corrected 2026-11-29)

### 5.1 Trace-level quota assignment (`trace-population-v2-provisional`)

Quotas are unchanged (D-005: 10,000 / 5,000 / 3,000 / 2,000 per experiment, seven experiments).

All events are preserved. Each committed error first gets a **trace-final resolution**, decided from its *own* outcome events only. Earlier rules take precedence:

1. `repaired_direct` / `repaired_alternative`: a *confirmed* success. Confirmed means its evidence is resolved.
2. `uncertain`: an unconfirmed success, partial or failure, or an `uncertain` outcome.
3. `censored`
4. `partially_repaired`
5. `failed_repair`
6. `unresolved`

Uncertain and censored therefore always outrank partial and failed outcomes, so those never become a definite negative.

| Class | Rule (in order) |
|---|---|
| `not_derivable` | annotation not `annotated` |
| `excluded` | incomplete trace while completed-only collection is in force |
| `successful_correction` | ≥1 **confirmed** direct repair or alternative recovery (subtypes recorded), even with other unresolved or partially repaired errors or a wrong final answer |
| `uncertain` | uncertain validity/commitment/outcome, unresolved evidence, or an error with `uncertain` resolution |
| `censored` | incomplete trace, or an error with `censored` resolution |
| `harmful_revision_auxiliary` | the only committed errors are those introduced by harmful revisions: an **auxiliary** population, outside the four quotas |
| `directly_correct` | no committed error and a verified-correct final answer (otherwise `uncertain`) |
| `unsuccessful_correction` | a confirmed `partially_repaired` or `failed_repair` error, excluding harmful-revision-introduced errors |
| `error_without_correction` | committed errors with no repair-attempt outcome |

A partial recovery of one error is separate from a successful recovery of another, independent error. The per-error map `error_resolution` is stored with the population. A trace with a harmful revision *and* independent errors keeps its normal class plus the `harmful_revision` auxiliary flag. External traces never count (D-106).

### 5.2 Mathematical state at a prefix

- An error is **active** at activation position `p` once it is fully observed. It stays active until one of *its own* successful outcomes is fully observed; it then becomes **historical**.
- A repair of one error does not resolve the errors that depend on it unless the annotation links the recovery to them (`outcome_of`).
- An error still being written, or a repair in progress, makes the state uncertain.
- Partially repaired errors stay active (recorded as `partially_repaired_ids`).
- P2's primary target is active invalidity. Historical errors are kept in `historical_error_ids` for supplementary analysis.

### 5.3 Causal label eligibility (`probe-label-derivation-v2`)

**Activation positions.** Anchors are activation positions `p`; the activation at `p` has processed tokens `0..p`, including `p`. They come only from event-independent policies:
- the last token wholly inside each segment;
- a token stride (`s-1, 2s-1, …`);
- explicit positions.

Future-event-relative positions are produced only by `event_aligned_positions`, which is descriptive and never the predictive sampling policy.

**Target states.** For a target with onset interval `[a, b)` (earliest plausible onset `a`) and observation boundary `o`:

| Condition | State |
|---|---|
| `b-1 ≤ p` and `o ≤ p+1` | history (not a label) |
| `b-1 ≤ p` and `o > p+1` | **ineligible**: the activation has processed target evidence. This includes extraction exactly at the onset token. |
| `a ≤ p < b-1` | **uncertain**: the activation lies inside an uncertain onset interval (abstain) |
| `p < a` and `b-1 ≤ p+h` | **positive** |
| `a ≤ p+h < b-1` | **uncertain**: the onset straddles the horizon |

Ineligible and uncertain outrank positive. The contract enforces `p < target_onset ≤ p+h` for every prospective positive.

**Window status.** `window_status` separates:
- `fully_observed`: `p+h` lies inside the generation;
- `closed_by_natural_termination`: EOS or stop sequence before `p+h`; negatives allowed and flagged;
- `truncated_before_horizon`: token cap, context limit or error; **censored**, never negative (the contract refuses a negative here).

`trace_balanced_weights(…, window_statuses={"fully_observed"})` restricts the data to comparable negatives.

| Task | Eligible anchors | Target |
|---|---|---|
| P1 | all (directly correct traces are controls; `prefix_state` recorded for matching) | successful recovery onset |
| P2 (concurrent) | all | active error; subtypes original / propagated / original-with-dependencies; historical ids kept |
| P3 | active error | explicit/implicit recognition linked to an active error (suspicion only if configured; false recognition never) |
| P4 | all; prefix state valid/erroneous recorded | reconsideration (verification alone never counts) |
| P5 | active error | successful recovery of an active error; `attempt_in_window` / `attempt_before_activation` subsets |

Trace-level labels are never broadcast to tokens. `trace_balanced_weights` gives each trace total weight 1 per task. `check_group_isolation` refuses groups that span splits, and group identity is required.

## 6. Token-alignment method and limitations (D-108)

- Supported: Hugging Face *fast* tokenizers with a plain `ByteLevel` decoder and no normalizer (GPT-2 byte alphabet: Llama-3 / DeepSeek-R1-Distill-Llama, the tiny test tokenizer). SentencePiece/WordPiece raise `UnsupportedTokenizer`.
- The reconstruction mirrors the Rust `ByteLevel.decode_chain`. This was corrected on 2026-11-29 after an empirical check against tokenizers 0.23.3:
  - every token string, **including added tokens**, is mapped through the byte table if all of its characters belong to it, and otherwise contributes its raw UTF-8 bytes;
  - all bytes are then decoded in one lossy pass.

  The earlier rule, which kept added tokens literal, abstained wrongly (`text_mismatch`) on added tokens made of byte-table characters (e.g. `é` → byte 0xE9, `Ġx` → ` x`) and on partial UTF-8 before an added token. It never misaligned.
- The rebuilt text must equal `generated_text` exactly (Stage 4 decoding: `skip_special_tokens=False`, `clean_up_tokenization_spaces=False`). Otherwise the status is `text_mismatch` and no token coordinates are produced.
- A token straddling a quotation boundary is `partial_boundary`. A multibyte character split over tokens maps to every token that holds one of its bytes.
- **Tokenizer-only validation**: `scripts/validate_tokenizer_alignment.py` (`--plan` prints the files and sizes from Hub metadata; `--download-dir` fetches only `tokenizer.json` and `tokenizer_config.json` at the pinned revision; `--local-dir` uses files already on disk), or `pytest -m network tests/realdata/test_deepseek_tokenizer_alignment.py` (`SELFCORR_TOKENIZER_DIR` avoids the download). The tokenizer is loaded with the Stage 4 production loader `load_research_tokenizer` (never `AutoTokenizer`), and every case must also equal the decoding of `tokenizers.Tokenizer.from_file` on the same file (`reference=`), so a replaced but self-consistent pipeline cannot pass. It checks:
  - canonical and noncanonical (byte-split) original sequences;
  - Unicode, LaTeX and whitespace;
  - `<think>`, `</think>` and EOS;
  - a truncated multibyte tail;
  - a full vocabulary audit.

  **Run 2026-11-29: FAILED.** transformers 5.20.2 `AutoTokenizer` loads the pinned tokenizer with a SentencePiece-style `Metaspace` pre-tokenizer and decoder instead of the `ByteLevel` pipeline in its `tokenizer.json`, so the alignment refused it (`STAGE_05A_REPORT.md` §9; upstream huggingface/transformers#45488, #49252, #50448).

  **Re-run 2026-11-30 with the corrected Stage 4 loader: PASSED.** 12/12 cases verified (ASCII math, Unicode, LaTeX, whitespace and leading newlines, each canonical and noncanonical, plus special tokens and a truncated multibyte tail), each also equal to the reference decoding. Vocabulary 128,256, no ordinary token outside the byte table, 256 added tokens, `<think>`=128013, `</think>`=128014. Files: `tokenizer.json` SHA-256 `b9c9eb63…`, `tokenizer_config.json` `8ac8c85f…` at `6a6f4aa4`; transformers 5.20.2, tokenizers 0.23.3. The network-marked test passed on the same files. An offline regression (`test_annotation_alignment.py`) shows that the `AutoTokenizer` pipeline is refused and the production loader passes on a Llama-3-style tokenizer directory.
- Passing establishes alignment against the tokenizer files only. Separate, still unresolved GPU items: vLLM incremental detokenization parity (the stored `generated_text` comes from vLLM's detokenizer, and alignment abstains if it differs) and pretrained replay parity (D-090/D-043).

## 7. Judge and human validation plan (Batch D, D-104, D-105)

**Stage 5C status (2026-11-30):** evaluation, calibration and readiness infrastructure implemented (D-119 … D-130; `docs/JUDGE_EVALUATION.md`, `docs/HUMAN_ANNOTATION_GUIDE.md`). Rubric `rubric-dev-v2` (`docs/rubrics/`). No judge has been run and no human annotation exists; all selections and thresholds remain OPEN.

**Stage 5B status (2026-11-30): infrastructure implemented, validation not yet run.** External annotation
adapters and role separation (D-110 … D-112), candidate screening (D-113), the three sampling purposes (D-114),
assignment planning, blind tasks and independence (D-115), adjudication (D-116), the interface assessment
(D-117) and intervention-trace provenance (D-118). The human-facing rubric is `docs/rubrics/rubric-dev-v1.md`
(`rubric-dev-v1`, not human-validated). Configuration: `configs/annotation/human_validation.yaml`. Code:
`annotation/external/`, `annotation/screening.py`, `annotation/sampling.py`, `annotation/sources.py`,
`annotation/human/`. Metrics, acceptance criteria and judge selection remain Stage 5C.

- **Human annotation:**
  - flexible budgets. Version 0 of the plan: seven annotators with 100 assignments each at first (700 assignments, not necessarily 700 trajectories), expanded only where measured coverage or reliability is insufficient (`docs/IMPLEMENTATION_ROADMAP.md`; it replaces the earlier provisional figure of around 200 per researcher);
  - independent double annotation, calibration rounds and evidence-based adjudication;
  - random probability samples, rare-event enrichment and active development sampling.
- **Metrics** are reported separately for event detection, evidence localization, event linking, derived probe labels and reproducibility. They use class-specific statistical acceptance criteria with confidence intervals (thresholds OPEN, D-019).
- **Judge selection and decision rules:**
  - empirical comparison of specialized mathematical verifiers, open-weight reasoning models and frontier judges;
  - validated escalation and abstention instead of unverified majority voting;
  - human-verified few-shot examples and frontier-assisted prompt development; fine-tuning is optional.
- **Deployment:**
  - validate the deployed quantization, precision, backend and context configuration;
  - Kaggle for bounded pilots, RunPod for production, optimizing cost per reliable annotation.
- **Debiasing:** later population-level statistical debiasing is supported, but it is never treated as correction of individual training labels.

## 8. OPEN / pilot-dependent parameters

- Activation-position policy (D-021) and prediction horizons (D-023).
- `include_incomplete_traces` (D-102).
- Production reference condition (D-101), long-context strategy (D-055, D-103), production judge (D-011, D-105) and human acceptance thresholds (D-019).
- Population mapping details (D-096: partial → unsuccessful; harmful-only → auxiliary).
- Whether `closed_by_natural_termination` negatives enter training (D-099).
- Rubric and prompt (`rubric-dev-v1` and `selfcorr-annotation-dev-v1` are development versions).
- Segmentation granularity (D-109).

`configs/annotation/annotation.yaml` keeps these values `null`, so derivation and judging refuse to run instead of using invented defaults. The P2 target is no longer a free parameter: it is active invalidity (§5.2).

## 8a. What the test fixtures do and do not show

The scripted judge responses and the reasoning texts in the tests are hand-written. The tests check that *supplied* annotations are validated, aligned and interpreted correctly downstream (contracts, offsets, populations, labels). They do **not** measure any real judge's ability to find or classify mathematical errors. That measurement is Stage 5B/5C work (D-104, D-105).

## 9. Upstream resources

See [`ANNOTATION_UPSTREAM_AUDIT.md`](ANNOTATION_UPSTREAM_AUDIT.md). No upstream code was reused. PRM800K, ReasoningFlow, ProcessBench and SPARE are external development/evaluation resources only (D-106).
Stage 5B adapters keep their labels in `external_annotation` records with explicit, versioned mappings (D-110);
SPARE has no released corpus and is a reference-guided baseline only. The data audit is in the same document.
