# Stage 5A Report — Core Annotation Infrastructure

Date: 2026-11-29 (tokenizer re-validation 2026-11-30, §10). Scope: Stage 5A only. Nothing was pushed.

## 1. Initial state

- Branch `main` at `a966350`. **Stage 4 is uncommitted**: 14 modified and 10 untracked files (generation backends, collection, prompts, models, fixtures, CLI, trace v2, configs, Stage 4 report).
- Those files were not edited. The exceptions are `docs/RESEARCH_DECISIONS.md` (already modified by Stage 4; Stage 5A only added rows and notes) and `src/selfcorr/storage/ids.py` / `src/selfcorr/contracts/__init__.py` (committed files; additive edits).
- Environment: Windows 11, Python 3.12.10 `.venv`; pydantic 2.14.3, tokenizers 0.23.3, torch 2.14.0+cpu, transformers 5.20.2. No CUDA, Ollama, model weights or tokenizer downloads.
- Baseline suite before changes: **468 passed, 1 skipped, 15 deselected**.

## 2. Implemented

| Area | Files |
|---|---|
| Contracts | `src/selfcorr/contracts/trace_annotation.py` (`trace_annotation` v1), `src/selfcorr/contracts/probe_labels.py` (`probe_label_set` v1); exports in `contracts/__init__.py`; id kind `label_set` → `plset` in `storage/ids.py` |
| Segmentation | `src/selfcorr/annotation/segmentation.py` |
| Evidence + token alignment | `src/selfcorr/annotation/alignment.py` |
| Judge interfaces | `src/selfcorr/annotation/judges.py` (scripted, manual exchange, inference extension point) |
| Pipeline / resumable store | `src/selfcorr/annotation/pipeline.py` |
| Label derivation | `src/selfcorr/annotation/labels.py` |
| Test helpers | `src/selfcorr/testing/annotation_fixtures.py` |
| Config | `configs/annotation/annotation.yaml`, `configs/annotation/external_resources.yaml` |
| Docs | `docs/ANNOTATION_METHODOLOGY.md`, `docs/ANNOTATION_UPSTREAM_AUDIT.md`, this report; `docs/RESEARCH_DECISIONS.md` (D-094…D-109, notes on 9 rows) |
| Tests | `tests/unit/test_annotation_{contracts,alignment,judges,labels,e2e}.py` |

The legacy Stage 1 `annotation` v1 record and the Stage 4 reasoning fixtures are unchanged.

## 3. Upstream reuse

No code was vendored or copied (D-107). The audit pinned revisions and licences:
- ProcessBench `e8024636`, no licence;
- Tagged_Span_Annotation `5cf53da3`, no licence;
- ReasoningFlow `4087f15e`, no licence;
- PRM800K `7ecc7947`, MIT;
- SPARE `d1076e02`, Apache-2.0.

Designs were used as references only (numbered segment view; quote-based rather than index-based evidence). All four papers were reachable, but the *Beyond the First Error* PDF text could not be extracted, so only its abstract was used. Details are in `docs/ANNOTATION_UPSTREAM_AUDIT.md`.

## 4. Tests

- Targeted run (the new Stage 5A files plus `test_ids`, `test_contracts`, `test_repo_hygiene`): **123 passed**.
- Complete offline suite: **513 passed, 1 skipped, 15 deselected** (76.8 s). The skip is the existing `test_reasoning_gym_library` (pycosat is not installable on Windows). The deselections are network-marked tests.
- 45 tests were added. No failures remain. During development, the relation table wrongly forbade verifying an outcome; this was fixed and is covered by the tests.

## 5. Decisions recorded vs unresolved

Recorded:
- D-094 … D-109 (Batches A–D, external resources, no vendoring, alignment, segmentation).
- Approved principles are LOCKED (methodology).
- Operational definitions are SELECTED_PENDING_VALIDATION: P1–P5 (D-098), population mapping (D-096), token alignment (D-108), segmentation (D-109).

Unresolved (OPEN, kept `null` in config):
- anchors (D-021) and horizons (D-023);
- incomplete-trace inclusion (D-102) and use of `closed_by_natural_termination` negatives (D-099);
- production reference condition (D-101);
- long-context strategy (D-055 / D-103);
- production judge (D-011 / D-105);
- human acceptance thresholds (D-019);
- the development rubric/prompt.

## 6. Limitations and GPU validation still required

- Token alignment is verified only for byte-level BPE (toy vocabulary, tiny HF tokenizer, an in-memory BPE with merges). Parity with the pinned DeepSeek-R1-Distill tokenizer and vLLM detokenization must be checked on the GPU image.
- Only the `full_trace` strategy runs. 45k-token annotation inputs exceed Qwen3-32B's native window, so they are deferred, not truncated (D-055).
- No real judge has been run. The prompt and rubric are development versions without human validation.
- Normalized (whitespace/NFKC) evidence matching is per-character and is flagged for review.
- The population mapping for partial and harmful-only traces is provisional.
- Not implemented (deferred to Stage 5B/5C): human UI, external adapters, statistical acceptance and escalation.

## 7. Verdict

**CONDITIONAL GO** for Stage 5B development. The contracts, alignment, judge interfaces and label derivation work offline. Before scientific use: OPEN parameters, judge selection and human validation, and GPU tokenizer/replay parity. The Stage 4 blockers (D-001, final dedup release) still apply.

## 8. Corrective patch (2026-11-29)

| Issue (confirmed) | Fix |
|---|---|
| Harmful-revision-only traces fell into the `error_without_correction` quota | New auxiliary class `harmful_revision_auxiliary`, outside the four quotas. Traces that also have independent errors keep their normal class plus the auxiliary flag. |
| Population used trace-wide outcome kinds, so a partial repair of one error and a success on another were not distinguished, and unconfirmed successes counted | Per-error `error_resolution`. Positives need a *confirmed* success (resolved evidence). Uncertain and censored outcomes outrank partial and failed ones, so they never become definite negatives (`trace-population-v2-provisional`). |
| P2 used "existing error" with an optional repaired-error policy, and a repair could look as if it resolved dependents | P2 is active invalidity. Each error stays active until *its own* success is observed, so dependents stay active. Historical ids are kept. The `repaired_errors_remain_existing` parameter is removed. |
| Anchor `t` meant prefix length. An extractor reading the activation at index `t` would see the onset token (leakage) | Candidates name the **activation position** `p`, which has processed token `p`. Positives require `p < onset ≤ p+h`, enforced by the contract. Extraction at the onset is `ineligible`; inside an uncertain onset interval it is `uncertain` (abstain). |
| Natural termination, an observed horizon and truncation were not distinguished | `window_status`: `fully_observed`, `closed_by_natural_termination` or `truncated_before_horizon` (censored; a negative is refused). `trace_balanced_weights(window_statuses=…)` selects comparable negatives. |
| Token reconstruction treated added tokens literally, whereas Rust `ByteLevel` maps them through the byte table (shown on tokenizers 0.23.3). This caused false abstentions, never misalignment | The reconstruction mirrors `decode_chain`; regression test added. A tokenizer-only validator was added: `annotation/tokenizer_validation.py`, `scripts/validate_tokenizer_alignment.py` and a network-marked test. **Not run against the pinned tokenizer** (no new download). |
| Fixture scope unclear | Methodology §8a and the test docstrings state that the fixtures test downstream interpretation of supplied annotations, not judge ability. |

Tests after the patch:
- focused regression: 156 passed;
- complete offline suite: **518 passed, 1 skipped, 16 deselected**;
- dry-run split with a temporary index: the Stage-4-only tree gives 468 passed, 1 skipped (= Stage 4 baseline), and Stage 4 + 5A gives 518 passed, 1 skipped.

Verdict unchanged: **CONDITIONAL GO**. The pinned-tokenizer validation remains pending.

## 9. Pinned-tokenizer validation result (2026-11-29): FAILED

- **Download:** `--plan` listed `tokenizer.json` (9,084,480 bytes) and `tokenizer_config.json` (3,071 bytes) at `deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4197940add57724a7707d069478df56b1`. Only those two files were downloaded, to a scratch directory outside the repository. No weights.
- **Validator result:** `ok: false`, `unsupported: decoder ['Sequence', 'Replace', 'ByteFallback', 'Fuse', 'Strip'] is not a plain ByteLevel decoder`. The alignment correctly refused; no case was run. The network-marked test was not run after the failure, because it loads the tokenizer the same way.
- **Cause (read-only diagnosis):**
  - `tokenizer.json` itself is correct for Llama-3 byte-level BPE: `ByteLevel` decoder, `Split` + `ByteLevel` pre-tokenizer, no normalizer.
  - With transformers 5.20.2, `AutoTokenizer.from_pretrained` reads `tokenizer_class: LlamaTokenizerFast` and builds `LlamaTokenizer` with a **SentencePiece-style pipeline**: `Metaspace` pre-tokenizer and a `Replace/ByteFallback/Fuse/Strip` decoder, instead of the file's own pipeline.
  - On four probe texts, the raw `tokenizers.Tokenizer.from_file` round-trips exactly. The transformers object encodes to different ids and decodes them wrongly: `"We compute 3 + 4 = 8."` → `"Wecompute3+4=8."`, and emoji and CJK characters are lost.
  - Special-token ids are unaffected: `<think>`=128013, `</think>`=128014, BOS 128000, EOS 128001, length 128,256. A check limited to the chat-template suffix and special tokens would pass.
- **Impact beyond Stage 5A:**
  - `generation.models.load_research_tokenizer` (`AutoTokenizer`) feeds the Stage 4 HF research path. Prompts would be mis-tokenized and generated text mis-decoded.
  - The D-090 tokenizer verification covered the suffix and special tokens only, so it did not detect this.
  - vLLM's own tokenizer loading must be checked for the same behaviour.
- **Status (2026-11-29):** D-108 parity not established; the fix needed a Stage 4 change. Resolved on 2026-11-30 (§10).

## 10. Tokenizer re-validation with the corrected loader (2026-11-30): PASSED

- **Fix (Stage 4, D-090):** `load_research_tokenizer` loads the pinned files with the generic
  `PreTrainedTokenizerFast` (`TokenizersBackend`), not `AutoTokenizer`. It checks the file hashes and refuses any
  pipeline component that differs from `tokenizers.Tokenizer.from_file`. Upstream defect:
  huggingface/transformers#45488, #49252, #50448. Details and the 76-case parity result are in the Stage 4 report
  (*Tokenizer-loading correction*).
- **Stage 5A changes:**
  - `validate_alignment` takes an optional independent `reference`, and each case must also match its decoding.
    Validation is not weakened: the pinned tokenizer still has to pass the plain `ByteLevel` requirement.
  - The script (`--local-dir`) and the network-marked test (`SELFCORR_TOKENIZER_DIR`) load through the
    production loader.
  - An offline regression test was added (`test_annotation_alignment.py`: production loader passes, the
    `AutoTokenizer` pipeline is refused).
- **Results on the pinned files** (`6a6f4aa4…`, `tokenizer.json` SHA-256 `b9c9eb63…`, `tokenizer_config.json`
  `8ac8c85f…`, both equal to the Hub etags as git blobs; transformers 5.20.2, tokenizers 0.23.3; no new download):
  - `scripts/validate_tokenizer_alignment.py --local-dir …`: `ok: true` and `reference_checked: true`;
  - 12/12 cases `verified`: `ascii_math` (26 tokens; noncanonical 45), `unicode` (19; 47), `latex` (29; 56),
    `whitespace` (10; 18), `leading_space_newlines` (10; 19), `special_tokens` (21), `truncated_multibyte_tail` (6);
  - vocabulary 128,256; ordinary tokens outside the byte table: none; added tokens 256;
  - `pytest -m network tests/realdata/test_deepseek_tokenizer_alignment.py tests/realdata/test_deepseek_tokenizer_loading.py`
    with `SELFCORR_TOKENIZER_DIR`: 2 passed.
- **Tests:** complete offline suite **527 passed, 1 skipped, 17 deselected**.
- **Still open:** vLLM incremental detokenization parity and pretrained activation-replay parity (GPU). Tokenizer
  parity does not establish either. The verdict stays **CONDITIONAL GO**, with D-108 tokenizer parity now
  established for the pinned files.
