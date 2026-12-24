# M3 — Transformers-Only Generation, Execution Accounting and ReasoningTrace Migration

Date: 2026-12-05. Branch `activations`. Scope: M3 only. Offline implementation for owner review. Nothing in this
report validates the pinned subject model `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`. Every model run here uses
scripted fixtures or **random-weight** tiny Llama models on CPU.

---

## 1. Executive summary

* **Result:** M3 is implemented offline. The recommendation is **CONDITIONAL GO** for owner review of the offline
  infrastructure (§29). It does not authorize M4, pinned-model execution or production generation.
* **Selected architecture:** a thin custom decoding loop (`generation/engine.py`) over the ordinary Hugging Face
  forward pass. It reuses `DynamicCache` and the installed Transformers logits warpers, and adds:
  * one `torch.Generator` per question;
  * removal of finished rows from the batch and the KV cache;
  * exact emitted/processed accounting;
  * standard and extended views of one live execution;
  * a metadata-only `ForwardContext` observer seam for M4.
* **Determinism checks (tiny model, measured):** at batch size 1 the loop matches `model.generate()` token for token
  (greedy and sampled, 4/4 prompts each). `HFTransformersBackend` stays as the reference path.
* **Main changes:**
  * Assignments are built from `ValidatedMasterPool` and bound to one release (D-183).
  * Attempts and technical retries are recorded.
  * Seeds follow a versioned SHA-256 seed policy.
  * A transactional `ReasoningTrace` writer supports resume.
  * Generation readiness is operation-specific. The circular `bounded_pretrained_validation` gate is corrected.
  * `ComputeMeasurement` records are written.
  * vLLM is retired as the subject-model backend in profiles, schema and CLI.
  * The CLI gains `generate collect`, `generate readiness` and `generate collection-inspect`.
  * The decision register gains D-187 to D-193.
* **Tests:**
  * Starting baseline: 908 passed, 1 skipped, 21 deselected.
  * Final result: 942 passed, 1 skipped, 21 deselected (§23).
  * 34 new tests. Three existing test files were migrated, with the reason documented in each (§21).
* **Important limitations:**
  * Tiny-model results are engineering evidence only.
  * Logits can differ numerically across batch compositions. We observed differences of about 1e-7 on the tiny model,
    and sampled tokens can therefore diverge on real models.
  * The KV cache persists only in memory, so a crash means a technical retry, not a continuation.
  * The CLI collects from the synthetic fixture pool only.
  * Production parameters stay unset: batch size, caps, extension policy, retry RNG policy and tolerances.
* **Scientific readiness:** none. M3 refuses every scientific generation operation, whatever records are supplied.
* **M4 recommendation:** the observation seam, row mapping and decoder-layer semantics are in place (§14, §25). M4 may
  begin offline once the owner authorizes it.

## 2. Repository and environment

| Item | Value |
|---|---|
| Branch | `activations` (unchanged) |
| Starting HEAD | `241d44f4cc12d9695f3e6f0297e6a57aecc87e85` ("build the shared discovery pool"), equal to `origin/activations` |
| Starting working tree | clean, nothing staged |
| Python / torch / transformers | 3.12.10 / 2.14.0+cpu / 5.20.2 (existing `.venv`; nothing installed) |
| Baseline command | `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` |
| Baseline result | 908 passed, 1 skipped, 21 deselected in 112.51 s, exit 0 |

## 3. Existing generation audit

* **Reused unchanged:**
  * the tokenizer loader (`load_research_tokenizer`, built on `PreTrainedTokenizerFast` with hash and pipeline checks);
  * prompt rendering (`render_prompt`, `template_sha256`);
  * model configs and their special tokens (128000/128001/128013/128014);
  * `build_tiny_model` and `decoder_layers`;
  * the `HFTransformersBackend` semantics (explicit `GenerationConfig`, drift refusal, left padding);
  * contracts v1/v2 and the M1/M2 contracts.
* **Legacy assumptions found:**
  * per-dataset `CollectionSpec`/`experiment_key` (`unassigned_<dataset>`);
  * `samples_per_question`;
  * cleaned-dataset item lists;
  * `vllm` in the pilot/full profiles, the profile schema and CLI choices, plus `vllm_batch_size`;
  * one global seed per request batch (`seed_scope: batch` when the batch size is greater than 1).
* **HF behaviour, read from the installed source (transformers 5.20.2):**
  * `_sample` draws with `torch.multinomial(probs)` on the **global** RNG, with no per-row generator.
  * Finished rows keep being forwarded with `pad_token_id`.
  * Position ids are `attention_mask.cumsum(-1)-1` with masked positions set to 0.
  * Warper order: temperature, top-k (if non-zero), top-p (if below 1), min-p, typical. The repetition penalty
    applies only if it is not 1.
  * `DynamicCache` offers `get_seq_length`, `crop` and `batch_select_indices`.
  * `LlamaDecoderLayer.forward` returns one tensor.
  * `LlamaModel` applies `norm` after the last layer.
* **Interfaces:** the legacy writer `generation/collection.py` produces `GenerationTrace` v2, with no attempts and no
  capture. M1 already refused scientific-namespace runs.
* **Migration dependencies:**
  * profiles and the `ProfileConfig.generation_backend` literal;
  * the CLI;
  * readiness gates (M1 circular bounded validation);
  * `GenerationPolicyRef` / `TraceView` fields;
  * `SeedScope`.

## 4. HF generate versus custom-loop investigation

**Inspection.** See §3. The decisive facts:

* `generate()` uses one global RNG stream. Every row's draw comes from it, so a row's tokens depend on its batch
  neighbours and on batch order.
* `generate()` forwards finished rows. This creates the inactive-row computations that Q2/D-146 exclude.
* `generate()` hides the step loop. Live continuation and a per-forward observer would need monkey-patching of
  private internals.

**Candidates:**

* **A: `model.generate()`.** Options considered:
  * per-row RNG via a custom `LogitsProcessor`. Not possible: sampling happens after the processors, inside `_sample`,
    using the global RNG.
  * continuation via `past_key_values` plus re-calling `generate()`. Possible, but the RNG state is shared and finished
    rows are still forwarded.
* **B: a custom loop over `model.forward`, `DynamicCache` and the HF warpers.**

**Requirement comparison:**

| Requirement | A: `generate()` | B: custom loop |
|---|---|---|
| Per-question sampling state | no (global RNG) | yes (per-row `torch.Generator`) |
| No post-termination computation | no (rows forwarded with pad) | yes (`batch_select_indices`) |
| Exact emitted/processed accounting | derivable | native |
| Live extension (cache and RNG) | partial; shared RNG | native, in memory |
| Per-forward observation with row mapping | hooks only; mapping reconstructed | native `ForwardContext` |
| Sampling semantics fidelity | reference | same warpers, same order; measured identical at batch size 1 |
| Maintenance risk | low | moderate: depends on `DynamicCache` API and `logits_to_keep` |

**Measured results:** §19, E1–E4. All on the random-weight tiny model.

**Selection: B.** It is the only candidate that meets per-question RNG and Q2 without patching private Transformers
internals, and it reproduces `generate()` exactly where the RNG semantics can be aligned (batch size 1). A stays as
the reference implementation (`HFTransformersBackend`).

**Rejected alternatives:**

* `generate()` with a patched `_sample` (fragile against private API changes).
* vLLM (not an approved subject backend, D-143).
* Static caches or `torch.compile` (no requirement; adds risk).

**Limitations:**

* B depends on `DynamicCache.batch_select_indices` and on `logits_to_keep` in the model forward. Both exist in 5.20.2.
* Not validated on the 8B model, bf16, CUDA kernels or long contexts.

**Remaining empirical validation:** see §26.

## 5. Master-pool consumption

* **Interface:** `ValidatedMasterPool`, through `release_id`, `manifest_id`, `release_kind`, `iter_questions(role)`,
  `question(cq)` and `count(role)`. M3 never reads a release's physical layout.
* **Protocol** (`generation/assignments.py:CollectionProtocol`): `protocol_id`/version and status (test, draft or
  approved); the bound `dedup_release_id` and `role_manifest_id`; `release_kind`; `generation_policy`; `seed_policy`;
  the collected roles; the ordering policy and seed; and `technical_retry_limit` (optional; unset means no automatic
  retry).
  * Approved protocols require a scientific release, an approved seed policy and the Transformers backend.
* **Construction** (`build_assignments`) produces one `CollectionAssignment` per eligible canonical question holding a
  protocol role. Each assignment binds the protocol, question, leakage group, role(s), release, manifest, round,
  candidate order (seed and SHA-256 of the full order) and the complete generation policy. Its ID is content-derived.
* **Eligibility:** protected, excluded and ineligible questions are never assigned. Every assignment is re-checked
  against the frozen pool views (`check_assignment_against_pool`: release, manifest, roles, leakage group,
  eligibility).
* **Compatible overlap:** a question that is both `training` and `natural_training_reservoir` gets ONE assignment with
  `covered_roles = ["natural_training_reservoir", "training"]`. Incompatible combinations are rejected by the contract
  (D-138).
* **Ordering:** a seeded permutation of the sorted candidate IDs (`random.Random` seeded from SHA-256 of the ordering
  policy and protocol). It is outcome-blind and independent of call order and pool iteration order. The scientific
  ordering and stratification policy is M6.
* **Cross-release:**
  * `check_protocol_release_binding` runs at creation, on every load or resume, and in `verify_store`.
  * A protocol bound to another release is refused.
  * Cross-release continuation stays unsupported (D-183).

## 6. Transformers and tokenizer migration

* **Subject backend:**
  * `ProfileConfig.generation_backend` is now `Literal["scripted_fixture","hf_transformers"]`.
  * The pilot/full profiles use `hf_transformers`.
  * The CLI refuses `--backend vllm` in every mode ("vLLM is retired as the subject-model backend (D-143)").
  * `vllm_batch_size` was removed from `GenerationDefaults` and `configs/generation/default.yaml`.
  * `VLLMBackend` stays as historical code; nothing constructs it.
* **Judge backends:** independent and unchanged. `annotation_backend: vllm` in pilot/full is annotation-judge serving
  (D-143 Q1), not the subject model.
* **Tokenizer:** the loader is unchanged; no switch back to `AutoTokenizer`. The pinned tokenizer files were not
  loaded in M3.
* **Identity:**
  * The run identity records the model ID and revision, the tokenizer revision, the prompt template ID and SHA-256
    (including the chat template), the engine, backend, precision, device, batch size and attention implementation.
  * Any mismatch with the generation policy is refused before execution (tested: template digest, tokenizer revision,
    model ID).
* **Prompt:**
  * The approved `deepseek_r1_math_v1` template is unchanged. No correction prompts were added.
  * Traces store the exact rendered prompt IDs and generated IDs. Text is derived.
  * A test uses non-round-tripping token IDs to show that IDs are never reconstructed from text.
* **Historical compatibility:**
  * `GenerationTrace` v1/v2 and `from_legacy_generation_trace` are unchanged.
  * The legacy `generate plan/run/fixtures` path stays for test-namespace regression.
  * Pilot/full through it is refused as retired.

## 7. Attempt lifecycle

* **Identities:**
  * assignment `coll_…` (one per protocol and question);
  * attempt `att_…` = f(assignment, attempt number);
  * trace `rtrace_…` = f(attempt).
* **Transitions:** one immutable record per state, stored as `attempts/<att>/<n>-<state>.json`:
  * `planned` → `running` → `completed` (with acceptance), or
  * `planned` → `running` → `failed_technical`.
* **Failure taxonomy:**
  * Only the objective reasons in `OBJECTIVE_FAILURE_REASONS` are allowed.
  * Outcome-dependent reasons fail contract validation, so they cannot be expressed.
  * Engine exceptions map to `out_of_memory`, `process_interrupted` or `runtime_exception`.
  * The writer adds `storage_write_failure` and `checksum_failure`.
* **Technical retries:**
  * Each retry carries a `RetryDeclaration` naming the previous attempt and its exact failure.
  * Retries are bounded by the protocol's `technical_retry_limit`.
  * With no limit set, there is no automatic retry. The assignment is reported in `failed_awaiting_policy`, never
    dropped.
  * The retry seed follows the explicit seed-policy mode.
* **One accepted generation:**
  * An exclusive-create acceptance marker per (protocol, canonical question) guards acceptance.
  * The acceptance policy is `first-technically-complete-attempt/1`: technical and outcome-blind.
  * A completed attempt is never followed by another attempt (`check_attempt_history`).
* **Runtime validators:** `check_protocol_release_binding`, `check_single_accepted_generation` and
  `check_attempt_history` are called by the writer and by `verify_store` (§20).
* **Concurrency:**
  * One writer per run directory, enforced by an exclusive `run.lock`.
  * Acceptance uniqueness also holds across processes on one filesystem, through the exclusive hard-link create.
  * No distributed or multi-host guarantee.

## 8. Sampling and independent RNG

* **Seed identity:**
  * `SeedPolicy(policy_id, policy_version, retry_mode, status)`.
  * The seed is SHA-256 over "selfcorr-sampling-seed-v1", the policy, retry mode, protocol, assignment (and the
    attempt number for `attempt_derived`), masked to 63 bits.
  * Python's `hash()` is never used. A subprocess test with a different `PYTHONHASHSEED` gives the same seed.
  * `retry_mode` has no default (D-160 OPEN).
* **Per-question state:**
  * `RowSampler` holds one `torch.Generator` seeded with the attempt's seed.
  * The warpers are Transformers' own `TemperatureLogitsWarper`, `TopKLogitsWarper` (only if top-k ≠ 0) and
    `TopPLogitsWarper` (only if top-p < 1), in `generate()` order, followed by softmax and
    `torch.multinomial(generator=)`.
  * Approved settings are unchanged: temperature 0.6, top-p 0.95, top-k 0, min-p off, repetition penalty 1.
* **Controlled tests:**
  * At batch size 1, the loop is token-identical to `generate()` after `torch.manual_seed(seed)`.
  * Batched, reversed and partial batches each give the same tokens as solo runs.
  * Live continuation gives the same generator state digest and draw count as an uninterrupted run.
* **Batch order and early termination:** a row's draws consume only its own generator, so neighbours finishing early
  (and being compacted away) do not shift its stream.
* **Numerical limits (measured vs hypothesis):**
  * Measured: batched left-padded logits differ from solo logits by at most 2.7e-7 (tiny model, fp32 CPU, sdpa).
  * Measured: 64/64 sampled sequences were identical across batch compositions on the tiny model.
  * Hypothesis: on the 8B model in bf16 on GPU, larger logit differences are expected and can flip a sampled token
    near a top-p cut or tie. Per-question RNG removes RNG coupling, not numerical coupling.
  * Batch-composition invariance of tokens is therefore **not claimed** for production.

## 9. Batched execution

* **Prefill:**
  * Left padding with `pad_token_id`, an attention mask and position IDs from `mask.cumsum-1` (padding at 0), the same
    as `generate()`.
  * One forward with `use_cache=True` and `logits_to_keep=1`.
* **Decode:**
  * Each live row feeds back its last emitted token.
  * The mask grows by one column and position IDs are `next_pos`.
  * The same `DynamicCache` is used throughout.
* **Finished rows:** after sampling, rows that hit EOS or the cap are removed from the batch, the mask, the position
  tensor and the KV cache (`cache.batch_select_indices`). The next forward contains only live rows. There are no
  inactive-row forwards; the `excluded_computation` measurement is 0.
* **Logical identity:**
  * Every `RowForward` maps physical row i to `sequence_id` (the attempt ID) and `assignment_id`.
  * Batch row and cache row are always equal, because compaction applies to both.
* **Scheduling limits:**
  * Static batching (`TransformersExecutor` chunks requests by a technical batch size); no continuous batching.
  * Compaction shrinks the batch, but finished rows are not refilled.
  * The production batch size is unset (D-160).

## 10. Token accounting

* **Positions:**
  * Logical position = index into `prompt_token_ids + generated_token_ids`.
  * The prefill processes `[0, P)`.
  * Generated token k sits at P+k and is processed by decode forward k+1.
  * Physical tensor columns are provenance only (`tensor_start/end`, `padding_columns`, `masked_cache_columns`).
* **Emitted / processed:**
  * After G emitted tokens and a stop, G−1 generated tokens have been processed.
  * Terminal state is `emitted_not_processed`.
  * Immediate EOS: G=1, processed 0.
* **Padding:** counted per row (`padding_columns`, recorded in `execution.extra`). Excluded from processed tokens.
* **Inactive computations:** none by construction.
* **Example (measured, §19 E3):** prompt widths 141 (max); standard boundary 16, cap 40.
  * At the boundary every row has emitted 16 and processed 15. Cache length 156 = 141 + 15.
  * Row s1 then ends with EOS at 23 tokens: views standard (16, processed 15 at the boundary, 1 after) and extended
    (23, processed 22, eos).
* **Tests:**
  * `test_emitted_processed_accounting_and_forward_contexts`: every logical position processed exactly once; prefill
    width and padding.
  * `test_immediate_eos_is_emitted_not_processed`.
  * `test_logical_versus_padded_prompt_boundaries`.
  * `ComputeMeasurement` processed tokens equal P + G − 1.

## 11. Standard and extended views

* **Boundary semantics:**
  * `standard_boundary_tokens` (the standard view length) and `extended_boundary_tokens` are part of the generation
    policy and fixed before generation, so the extension is outcome-blind.
  * With an extension assigned, `sampling.max_new_tokens == extended_boundary_tokens` (contract-enforced).
* **Continuation:**
  * At the standard boundary the engine records the standard view (emitted N, processed N−1, `max_new_tokens`,
    right-censored).
  * The engine keeps the row's live KV cache and generator and continues. There is no re-prefill and no reseed.
  * When the continuation processes the boundary token, the standard view's `processed_after_boundary` becomes 1.
* **Prefix preservation (measured):** the extended run's first 12 tokens equal the standard-only run's 12 tokens with
  the same seed.
* **Natural termination:** EOS before the boundary means a single standard view, never extended (tested).
* **Censoring:** `right_censored` is true exactly for `max_new_tokens`/`context_limit` endings (contract-enforced).
* **Crash recovery:**
  * The cache is in-memory only. An interrupted execution is recorded `failed_technical(process_interrupted)` and
    retried as a new attempt.
  * It is never "continued" from a different state.
  * Cross-process cache persistence is not implemented.
* **Open (D-020/D-190):** the production standard cap (32,768 is not locked), the extension cap, and the extension
  fraction or selection policy.

## 12. ReasoningTrace migration

* **Contract fields added (optional; existing records valid):**
  * `TraceView.termination`, `right_censored`, `processed_after_boundary` (with consistency checks);
  * `SeedScope` gains `per_question_stream`;
  * `GenerationPolicyRef.extended_boundary_tokens`, `execution_engine`;
  * `CollectionAssignment.covered_roles`.
  * Identities include the new fields only when set, so M1/M2 identities are unchanged (tested against the M1 payload).
* **Writer (`build_trace`):**
  * revised-pipeline origin and full binding (question, leakage group, assignment, attempt, role, manifest, release);
  * exact prompt and generated IDs, with derived text;
  * prompt text and template digest;
  * sampling and effective sampling;
  * seed and `seed_scope=per_question_stream`;
  * backend, precision, device and batch size;
  * termination, processed count, terminal state and views;
  * `activation_capture="not_captured"`;
  * synthetic test provenance.
* **Historical readers:** unchanged.
* **Validation:** every trace is validated by the contract on write and on read-back before acceptance. `verify_store`
  re-checks trace–attempt agreement (length, processed count, termination) and binding.
* **Capture status:** M3 traces say `not_captured`. Original activations are not fabricated. A scientific natural
  trace would fail validation without capture (D-144), and scientific runs are refused anyway.
* **Remaining (M6):** the corpus consumers (`primary_corpus_blockers`, eligibility, annotation) are not wired to the
  revised traces.

## 13. Transactional persistence and resume

* **Layout:** `run.json` (identity), `assignments/`, `attempts/<att>/`, `traces/`, `accepted/`, `compute/`,
  `quarantine/`, `run.lock`.
* **Writes:**
  * Immutable records use exclusive create: temp file, fsync, `os.link` to the final name. Identical content is
    idempotent; different content raises.
  * Traces use atomic replace: temp file, fsync, `os.replace`, then read-back and equality.
* **Commit order:** planned → running → execute → trace → acceptance marker → completed.
* **Interruption handling (all tested):**
  * `running` with no trace: `failed_technical(process_interrupted)`, then retry.
  * A trace with no marker: re-validated, then accepted.
  * A corrupt or partial trace: quarantined, `failed_technical(checksum_failure)`, then retry.
  * A marker with no completed record: the record is completed from the verified trace.
  * An accepted trace that no longer matches its marker digest: the run refuses to continue with
    `StoreIntegrityError` and a quarantined copy. It never regenerates.
* **Acceptance uniqueness:** exclusive marker plus `check_single_accepted_generation`.
* **Resume:**
  * The identity must match exactly: protocol digest, release, manifest, model and tokenizer, template digest,
    engine, backend, precision, device, batch size, attention implementation, configuration digest and namespace.
  * Finished runs execute nothing, and the files are byte-identical afterwards (tested).
* **Unsupported:** persistent KV-cache or RNG-state restoration across processes.

## 14. M4 observation interface

* **Interface:** `ExecutionObserver` with `before_forward(ctx)` and `after_forward(ctx)`. `NullObserver` is the
  default; `RecordingObserver` is test instrumentation only.
* **`ForwardContext`:** `forward_index`, `phase` (prefill/decode), `batch_size`, `input_length`,
  `cache_length_before`, and `rows`.
* **`RowForward`:**
  * `sequence_id` (attempt) and `assignment_id`;
  * `batch_row` and `cache_row`;
  * `active` (always true);
  * `phase`;
  * logical `[start, end)`;
  * tensor `[start, end)`;
  * `padding_columns`;
  * `masked_cache_columns` (attention-mask eligibility);
  * `prompt_tokens`;
  * `generated_start`;
  * `segment` (prompt, standard or extended);
  * `execution_kind="natural"`;
  * `logical_position(col)`, which returns `None` for padding.
* **Prefix-local:** contexts contain only information available at that forward. There is no future length, text or
  outcome.
* **Decoder-layer semantics** (measured with temporary hooks, §19 E4; 4- and 32-layer tiny models):
  * Each layer hook fires in order 0..L−1 and returns one tensor (`resid_post`): `[B,P,H]` in prefill and `[B,1,H]`
    in decode.
  * `hidden_states` has L+1 entries:
    * [0] is the embedding output;
    * [i+1] equals layer i's output for i < L−1;
    * [L] is `norm(layer L−1 output)`, which is **not** the raw last-layer `resid_post`. The max absolute difference
      was 3.11 (4-layer) and 2.58 (32-layer).
  * Layer 31's pre-RMSNorm `resid_post` therefore needs a decoder-layer hook. It cannot come from `hidden_states`.
* **Tensor lifetime:** observers receive metadata only. The engine never requests `output_hidden_states` (tested with a
  forward spy), keeps only last-position logits (`logits_to_keep=1`) and runs under `torch.inference_mode()`.
* **Left for M4/M5:** layer hooks keyed by `ForwardContext` rows, capture-plan binding, buffering, device-to-host
  transfer and storage.

## 15. Operation readiness

* **Runtime call sites:**
  * `run_collection` calls `require_generation_operation` before any record is written or any executor runs.
  * The CLI `generate collect` calls it before building anything.
  * `TransformersExecutor.__init__` refuses pretrained models (non-empty `_name_or_path`) and declared pinned
    revisions.
  * `_check_environment` refuses identity mismatches and non-synthetic or non-test provenance.
  * Spies show no executor call before a refusal.
* **Offline operations** (engineering): `offline_scripted_generation` and `offline_tiny_model_generation`. They require
  the test namespace, synthetic records, an infrastructure-test release, the matching backend and no pretrained
  weights. No release binding is required for these tiny fixtures.
* **Future bounded pinned-model run:** `bounded_pretrained_generation_validation` (new) and
  `bounded_pretrained_validation`. Both require implementation evidence, `pinned_model_files_verified`, the offline
  prerequisite and authorization.
* **Noncircular:** `pretrained_capture_parity` (the run's result) is removed from the bounded run's own gate. It is now
  required by `execution_configuration_validation` and `original_activation_capture`. A test shows that the bounded
  run is ready without any of its own results, given its preconditions.
* **Refusals:** every scientific generation operation (`M3_REFUSED_SCIENTIFIC`) is refused in M3 even with complete,
  structurally valid authorization records. `TRUSTED_AUTHORIZATION_AVAILABLE=False` (M8).
* **Bindings:** subject-model operations require the model ID, model revision, tokenizer revision and config digest.
  Omitted bindings are blockers, never wildcards (existing M1.1 behaviour, unchanged).
* **D-185:** unchanged. `global_dedup_execution` still requires `production_readiness_checkpoint`, and the M2 consumer
  interface does not imply production release readiness.

## 16. Execution and compute accounting

* **Per completed attempt**, as `ComputeMeasurement` records (inference-time scope):
  * `generated_tokens` (emitted);
  * `processed_tokens` (prompt plus fed-back generated tokens, excluding padding);
  * `excluded_computation` (inactive-row forwards: 0);
  * `prefill_duration` and `decode_duration` (perf_counter, explicitly labelled **whole-batch, shared** timings).
* **Recorded in `execution.extra`:** prefill and decode forward counts, padding columns, RNG draws and RNG state
  digest.
* **Recorded in the trace:** boundaries and termination.
* **Unknown values:** scripted runs record timings as `unknown` with value `None`, never zero. GPU time, FLOPs and memory
  are not measured and not recorded.
* **Kept apart:** capture, transfer, monitoring, temporal-window, steering and SAE overheads (M4–M7). No cost-aware
  objective was implemented.

## 17. Configuration and legacy migration

* **Removed active assumptions:**
  * vLLM subject backend (profiles, schema, CLI);
  * `vllm_batch_size`;
  * pilot/full through the legacy per-dataset writer (experiment keys, cleaned-dataset inputs, samples-per-question);
    refused as retired.
* **Profiles:** `configs/profiles/{pilot,full}.yaml` now use `generation_backend: hf_transformers`.
* **Historical:** the legacy writer, `GenerationTrace` readers and `VLLMBackend` remain, scoped to the test namespace or
  historical use.
* **CLI:**
  * `generate collect` (synthetic fixture pool; `--engine scripted|tiny`, `--batch-size`, `--standard-boundary`,
    `--extended-boundary`, `--resume`, `--break-lock`);
  * `generate readiness`;
  * `generate collection-inspect`.
  * Collection from a real release is refused in M3; there is no generic override.
* **Test-only configuration:** `testing/generation_fixtures.py` provides the protocol, seed policy (`status: test`),
  boundaries (24, or 8/14) and retry limit (2).
* **Unset production parameters:** `configs/collection/targets.yaml` keeps the boundaries, GPU batch size and RNG
  execution policy as `null`, now annotated with the M3 decision IDs.

## 18. Decision-register updates

* **Implemented engineering decisions:**
  * D-187: pool-driven collection.
  * D-188: decoding engine and vLLM retirement.
  * D-189: per-question RNG.
  * D-190: views.
  * D-191: accounting and observation seam.
  * D-192: noncircular readiness.
  * D-193: transactional writer.
* **Preserved:** D-003/D-092 sampling, D-090 prompt, D-138/D-139/D-141/D-143/D-144/D-146/D-153/D-157/D-158, D-183, the
  D-165 token-level path (`token_level_intervention_experiment` gate unchanged; Stuart's path intact), and D-185.
* **Deferred (D-160 OPEN):** production batch size, caps, extension policy, retry RNG policy, tolerances and
  context-limit policy.
* **Contradiction resolved:** the M1 circular bounded-validation gate (D-192).
* **New risks:** §24.

## 19. Technical experimental results

All results come from `scripts/m3_technical_experiments.py`, which is reproducible.

* Models: random-weight `tiny_llama_4l` (4 layers, hidden 64) and `tiny_llama_32l` (32 layers, hidden 32).
  **Not pretrained.**
* Environment: CPU, fp32, sdpa, torch 2.14.0+cpu, transformers 5.20.2, one torch thread.
* Inputs: 4 tiny-template prompts of different lengths.

| Exp. | Purpose / method | Result (measured) | Conclusion / limitation |
|---|---|---|---|
| E1 HF reference | Engine vs `HFTransformersBackend.generate` at batch size 1, same seed, 32 tokens, greedy and sampled (T=0.6, p=0.95). Cached stepwise logits vs uncached full recomputation on the greedy path (24 steps). | Greedy 4/4 and sampled 4/4 token-identical. Prefill cached vs uncached max abs 0.0. Stepwise max abs 2.1e-7. | Sampling semantics aligned; cache path numerically consistent. Tiny CPU model only. |
| E2 Batch numerics | Last-position logits, left-padded batch of 4 vs solo. Sampled 48-token generations, 8 trials × (forward and reversed order) vs solo. | Per-row logit max abs [1.2e-7, 0, 2.7e-7, 1.8e-7]. 64/64 sequences identical. Lengths 4–48 (early termination plus compaction exercised). | RNG decoupled; small numerical differences exist even on CPU. Larger differences are plausible on bf16/GPU (hypothesis). |
| E3 Continuation | Run to standard boundary 16, stop, continue to 40, vs uninterrupted. | Tokens identical; RNG state digest and draw count identical; cache progression +141 then +1 per step; views as in §10. | Live continuation exact in memory. No cross-process persistence. |
| E4 Layer semantics | Temporary forward hooks (removed after use) plus `output_hidden_states` on prefill and one decode step. | Hook order 0..L−1; outputs are tensors [1,91,H] / [1,1,H]; `hidden_states` L+1 entries; [0] = embeddings; [i+1] = layer i (i<L−1); last entry = final-norm output, ≠ raw last layer (max abs 3.11 / 2.58). | M4 must hook decoder layers for layer-31 pre-norm `resid_post`. |
| E5 Timing | 4 rows × 32 new tokens, greedy, 5 repetitions (median). | Engine total 0.0718 s (prefill 0.0096, decode 0.0602). With `RecordingObserver` 0.0718 s. Uncached full recompute 0.411 s. | Observer metadata overhead not measurable at this scale. Not extrapolable to 8B GPU throughput. Memory not measured. |

## 20. Contract integration matrix

| Validator | Runtime call site (M3) | Operation | Test | Complete at M3 level | Remaining |
|---|---|---|---|---|---|
| `check_protocol_release_binding` | `validate_assignments` (build, every run/resume load, `verify_store`) | offline generation | `test_assignments_refuse_other_releases…`, e2e | yes | scientific protocol registry (M6/M8) |
| `check_single_accepted_generation` | `validate_assignments`, `verify_store`, `_commit_success` marker | offline generation | store tests, e2e | yes (single filesystem) | multi-host collection (M6) |
| `check_attempt_history` | `verify_store` (end of every `run_collection`) | offline generation | retry/recovery tests, e2e | yes | — |
| `check_assignment_against_manifest` | **not called**; equivalent rules on pool views via `check_assignment_against_pool` (the pool keeps no mutable manifest) | offline generation | e2e protected variant | equivalent | call directly if a manifest-holding consumer appears |
| `ensure_scientific_model_pins` | inside assignment/attempt/trace contracts | all | existing M1 tests | yes | — |
| `check_generation_consistency` | `ReasoningTrace` validation on write and read-back | writer | accounting tests | yes | — |
| `TraceView` consistency (new) | trace validation | writer | `test_new_contract_fields…` | yes | — |
| `evaluate_operation` | `require_generation_operation` (scientific ops), `readiness_overview` | readiness | readiness tests | yes (refuses all scientific) | trusted authorization (M8) |
| `validate_role_assignment` | `ValidatedMasterPool.open` | pool access | M2.1 tests, M3 fixtures | yes | — |
| `ReasoningTrace.primary_corpus_blockers` | **not called** | corpus | — | no | M6 |
| `check_manifest_against_attempt` / `_trace` (capture) | **not called** | capture | — | no | M4 |
| Retention / lifecycle eligibility | **not called** by generation | — | — | no | M6 |

## 21. Test migration

| Test | Original assertion | Reason | Replacement | Preserved requirement | Decision |
|---|---|---|---|---|---|
| `test_generation.py::test_cli_safety_gates` | pilot with fixtures → "needs a cleaned dataset" | the legacy per-dataset pilot path is retired before reading any source | "legacy per-dataset pilot/full generation is retired" | pilot never falls back to fixtures; refused with exit 3 | D-187 |
| `test_m1_1_corrections.py` (`_pretrained_evidence`, threshold test, bindings test) | bounded run needs `pretrained_capture_parity` | circular gate | bounded run needs `pinned_model_files_verified`; parity evidence supplied to `execution_configuration_validation` | evidence binding, thresholds, implementation and authorization checks unchanged | D-192 |
| `test_m1_retention_readiness.py` (pretrained, model/config, legacy tests; engineering set) | as above; engineering set of three | circular gate; two new engineering operations | `pinned_model_files_verified`; engineering set of five | scientific evidence still required; synthetic evidence refused; legacy track never ready | D-192 |

The `--backend vllm` assertion ("without vLLM") is unchanged: the new refusal message keeps that wording.

**New test groups:**

* `tests/unit/test_m3_generation.py` (31 tests): assignments, contracts, RNG, engine parity and accounting, views,
  continuation, failures, store and resume, corruption, readiness, CLI, layer semantics, bypass refusal, tokenizer and
  prompts.
* `tests/end_to_end/test_m3_integrated_generation.py` (3 tests).

## 22. Integrated fixture validation (synthetic)

* **Composition:**
  * The synthetic infrastructure-test release has 10 eligible singletons plus 1 protected question.
  * Roles: training 4 (2 also reservoir), development_validation 2, natural_final_evaluation 2, protected 1.
  * A second pool (M2.1 mixed bundle) adds quarantined and pending groups.
* **Assignments:** 8 (2 serving training + reservoir together). Protected and quarantined questions are never
  assigned.
* **Attempts and acceptance:** scripted run with 8 attempts and 8 accepted. One script without EOS is right-censored at
  the cap of 24.
* **Retry example:** an injected `out_of_memory` on attempt 1 leads to attempt 2 with `RetryDeclaration` and a new
  attempt-derived seed; then accepted.
* **Standard/extended:** tiny model with standard 8 and extended 14. Rows longer than 8 have both views
  (`processed_after_boundary=1`). Shorter rows have one EOS view.
* **Accounting:** processed = emitted − 1 for every trace. Traces are identical for batch sizes 1 and 3.
* **Resume:** a finished run executes nothing and leaves files byte-identical. Interrupted runs recover (3/3).
* **Fault injection:**
  * protected-as-training, quarantined, foreign release, gapped history, outcome reason, duplicate acceptance,
    model/tokenizer/template mismatch, and processed > emitted are all rejected;
  * a partial trace is quarantined and retried;
  * a tampered accepted trace makes the run refuse to continue.
* **Readiness:** pilot, bulk and bounded pinned-model validation are refused despite authorization records.

## 23. Final offline regression results

* **Command:** `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`. Same environment as §2.
* **Starting result:** 908 passed, 1 skipped, 21 deselected (112.51 s).
* **Final result:** **942 passed, 1 skipped, 21 deselected in 124.13 s**, exit 0.
* **Changes:** 34 new tests; 3 existing files modified (§21); no tests removed.
* **Failed / unexpected:** 0 failed, 0 xfail, 0 xpass.
* **Skip / deselect:** the skip and deselection set is unchanged (network/browser markers).
* **Warnings:** Transformers prints "generation flags are not valid and may be ignored: ['top_k']" from the
  pre-existing `HFTransformersBackend` reference path (top_k=0 is the approved disabled value).
* **Targeted runs:** `tests/unit/test_m3_generation.py` 31 passed; `tests/end_to_end/test_m3_integrated_generation.py`
  3 passed.

## 24. Risk register

| ID | Description | Evidence | Consequence | Severity | Mitigation | Checkpoint | Blocks |
|---|---|---|---|---|---|---|---|
| R1 | Real pretrained behaviour unvalidated (bf16, CUDA, 8B, long context) | only tiny CPU fp32 runs | unknown parity or accounting issues | high | bounded pinned-model validation once authorized | Level 2 (D-153) | empirical/scientific only |
| R2 | Numerical batch differences change sampled tokens | E2: ~1e-7 logit differences on CPU | batch-composition dependence of traces | medium | fix the batch configuration per protocol, record it in the identity (done); measure on GPU | Level 3 | scientific |
| R3 | RNG portability (`torch.Generator` streams across versions and devices) | generators are device/version specific | seeds not reproducible across environments | medium | record library versions and device (done); validate on target hardware | Level 2/3 | scientific |
| R4 | Cache API compatibility (`batch_select_indices`, `logits_to_keep`) | transformers 5.20.2 | engine breaks on upgrade | medium | pinned environment; parity test vs `generate()` | any upgrade | offline M4 if upgraded |
| R5 | Extension memory (live cache kept to the extended cap) | in-memory continuation | GPU memory pressure for long extensions | medium | size extension population and caps empirically | Level 3 / M6 | scientific |
| R6 | Production batch configuration unset | D-160 | — | low | decide after validation | Level 3 | scientific |
| R7 | Long-context execution (32K cap, context-limit policy) | not exercised | truncation or OOM handling unknown | medium | bounded long-context tests on pinned model | Level 2/3 | scientific |
| R8 | Physical capture integration (hooks plus observer timing, compaction) | design only | capture–row misalignment if mishandled | high | M4 offline tests on tiny models using `ForwardContext` | M4 | offline M4 scope |
| R9 | Production master-pool scalability (in-memory pool views) | M2.1 note | memory at production size | medium | D-185 checkpoint | D-185 | scientific |
| R10 | Trusted authorization absent | `TRUSTED_AUTHORIZATION_AVAILABLE=False` | no scientific run possible | by design | M8 | M8 | scientific |
| R11 | Single-host acceptance guarantee only | exclusive file create | duplicates across hosts possible | medium | central acceptance registry | M6 | scientific |
| R12 | Automatic technical acceptance policy is an engineering choice | `first-technically-complete-attempt/1` | owner may prefer another outcome-blind rule | low | owner review | M3 review | none |

## 25. Precise M4 starting scope

* **Execution path:** `DecodingSession` / `TransformersExecutor` → `run_collection`. Keep the per-row RNG, compaction,
  views and commit order unchanged.
* **Observer:** implement an M4 capture observer on `ExecutionObserver`. In `before_forward` it binds the
  `ForwardContext`; layer hooks (registered once per session) read `context.rows` to map batch row i and tensor
  columns to (attempt, logical positions). Skip padding columns (`logical_position` returns `None`). There are no
  inactive rows.
* **Hook locations:** `decoder_layers(model)[i]` forward hooks, whose output tensor is `resid_post`, for i = 0..31.
  Layer 31 must come from the hook, never from `hidden_states[-1]` (post-norm, E4).
* **Positions:**
  * prefill rows cover logical `[0, P)` at tensor columns `[pad, W)`;
  * decode rows cover the single position P+k−1 … as given in `RowForward`;
  * the boundary segment is in `segment`.
* **Context:** `execution_kind="natural"`. Intervention contexts (M1 contracts) need a new kind, not an engine
  redesign.
* **Finished rows:** removed before the next forward, so there is no post-termination capture. The terminal token is
  never processed unless the execution continues.
* **Standard/extended:** capture continues across the boundary in the same execution. Positions after the boundary
  belong to the extended segment.
* **Capture plan:** `GenerationAttempt.capture_policy_id` / `capture_plan_sha256` are declared before execution (the
  existing contract). Bind them to the observer.
* **Preserve:** engine, writer, store layout, readiness refusals, and the tests in §21–23.
* **Remaining technical validation (offline M4):**
  * a hook-captured tensor equals an independent hooked forward on the tiny model, per row and position, under padding
    and compaction;
  * no capture for padding;
  * layer-31 pre-norm semantics;
  * observer error handling (capture failure leads to `failed_technical(capture_failure)`);
  * the memory bound of buffers.
* **Proposed M4 tests:** the parity cases above for batch sizes 1 and 3 with compaction; extension across the boundary;
  capture failure injection; a manifest-vs-attempt check through `check_manifest_against_attempt`.
* **Actual blockers:** none for offline M4 beyond owner authorization. Pinned-model capture parity stays blocked
  (Levels 2–3).

## 26. Remaining empirical validation

Before scientific generation can be approved:

1. **Pinned files:** verify the model and tokenizer files against the pinned revisions and hashes
   (`pinned_model_files_verified`).
2. **Pretrained execution:** a bounded pinned-model generation (engine vs `generate()` parity at batch size 1, bf16 on
   the target GPU).
3. **Numerical parity:** production numerical parity and tolerances (unset).
4. **Batch configuration:** batch configuration validation (batch size, padding, attention implementation).
5. **Long context:** long-context behaviour up to the cap and the context-limit policy.
6. **Capture:** original activation capture parity (M4, `pretrained_capture_parity`).
7. **Storage:** physical storage (M5).
8. **Annotation:** annotation and eligibility integration (M6).
9. **Collection readiness:** collection readiness (pilot ~2K, D-153 Level 4).
10. **D-185:** the production deduplication checkpoint and a scientific release.
11. **Authorization:** trusted owner authorization (M8).

## 27. Changed-file inventory

| Path | Change | Reason | Requirement | Tests |
|---|---|---|---|---|
| `src/selfcorr/generation/engine.py` | added | decoding engine, observer seam, executors | §9–14, §17 | `test_m3_generation.py` |
| `src/selfcorr/generation/sampling.py` | added | seed policy, per-row sampler | §11 | RNG tests |
| `src/selfcorr/generation/assignments.py` | added | protocol and assignments from pool | §6 | assignment tests, e2e |
| `src/selfcorr/generation/natural.py` | added | transactional writer, recovery, verification | §10, §15–16 | store tests, e2e |
| `src/selfcorr/generation/readiness.py` | added | generation readiness and refusals | §18 | readiness tests |
| `src/selfcorr/testing/generation_fixtures.py` | added | synthetic pool, test protocol, environments | §26 | all M3 tests |
| `scripts/m3_technical_experiments.py` | added | reproducible experiments | §20 | — (report §19) |
| `tests/unit/test_m3_generation.py` | added | M3 unit tests | §25 | — |
| `tests/end_to_end/test_m3_integrated_generation.py` | added | integrated fixture | §26 | — |
| `docs/M3_TRANSFORMERS_GENERATION_AND_EXECUTION_REPORT.md` | added | this report | §28 | — |
| `src/selfcorr/contracts/collection.py` | modified | `covered_roles`, policy boundary/engine fields, identity stability, manifest covered-role check | §6, §14 | contract tests |
| `src/selfcorr/contracts/reasoning_trace.py` | modified | `TraceView` termination, censoring, after-boundary processing | §14 | contract tests |
| `src/selfcorr/contracts/trace.py` | modified | `SeedScope` `per_question_stream` | §11 | store tests |
| `src/selfcorr/contracts/operation_readiness.py` | modified | generation operations; noncircular gate; status entries | §18 | readiness tests, migrated M1 tests |
| `src/selfcorr/generate_cli.py` | modified | vLLM refusal, legacy pilot/full retired, `collect` / `readiness` / `collection-inspect` | §7, §21.3 | CLI tests |
| `src/selfcorr/config/schema.py` | modified | `generation_backend` literal without vLLM | §7.3 | `test_vllm_is_retired…` |
| `src/selfcorr/generation/prompts.py`, `configs/generation/default.yaml` | modified | `vllm_batch_size` removed | §7.3 | full suite |
| `configs/profiles/pilot.yaml`, `configs/profiles/full.yaml` | modified | `generation_backend: hf_transformers` | §7.3 | `test_vllm_is_retired…`, `test_profiles.py` |
| `configs/collection/targets.yaml` | modified | comments only (decision references; values stay null) | §21.1 | full suite |
| `tests/unit/test_generation.py`, `test_m1_1_corrections.py`, `test_m1_retention_readiness.py` | modified | migrations (§21) | §18.2 | themselves |
| `docs/RESEARCH_DECISIONS.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_ROADMAP.md`, `TESTING_STRATEGY.md`, `REPOSITORY_INVENTORY.md` | modified | D-187..D-193 and documentation; regenerated inventory | §22 | — |

## 28. Command and resource declaration

* **Commands:**
  * read-only `git` inspection;
  * `pytest` (full suite, targeted files);
  * `scripts/m3_technical_experiments.py`;
  * `python -m selfcorr.cli generate collect|readiness|run` (writing to the session scratch directory only);
  * `scripts/repository_inventory.py --write-markdown docs/REPOSITORY_INVENTORY.md`.
* **Dependencies:** the existing `.venv` only. Nothing was installed, upgraded or created.
* **Models:** random-weight `tiny_llama_4l` and `tiny_llama_32l` (the latter in E4 only), built in memory. No pinned
  or pretrained weights were loaded or downloaded, and the 8B model was not loaded.
* **Experiment sizes:** at most 4 prompts and at most 48 new tokens, on CPU.
* **Not used:** downloads, GPU, external judges or inference, real datasets, storage or compute provisioning.
* **Git:** no mutations (no stage, commit, push, stash, reset or branch switch).
* **Temporary artifacts:** outside the repository (the session scratch directory and pytest temp directories).
* **Deviations:**
  * the CLI collects only from the synthetic fixture pool (no real release, manifest or lifecycle input path in M3);
  * `check_assignment_against_manifest` is replaced by an equivalent pool-view check;
  * memory was not measured.

## 29. Final recommendation

**CONDITIONAL GO** (offline infrastructure level).

* **Established offline:**
  * pool-driven, release-bound assignments with compatible-role sharing;
  * Transformers-only subject backend;
  * a custom loop that reproduces `generate()` at batch size 1 with per-question RNG;
  * no post-termination computation;
  * exact emitted/processed accounting;
  * standard and extended views of one live execution;
  * a transactional writer with recovery, quarantine and single acceptance;
  * a noncircular, fail-closed readiness boundary;
  * a metadata-only observation seam;
  * documented decoder-layer and final-norm semantics;
  * 942 passing tests.
* **Conditions for owner review:**
  1. the outcome-blind acceptance rule `first-technically-complete-attempt/1`;
  2. the fixture-only CLI scope;
  3. the use of a pool-view equivalent of `check_assignment_against_manifest`;
  4. acceptance that batch-composition token invariance is not claimed for production numerics.
* **Still blocked:** pinned-model execution, pilot, production generation, capture, storage and every scientific
  operation.
* This GO does not authorize M4 or production generation. M4 has not begun.

---

# M3.1 — Generation integrity, protocol-level acceptance and observation-boundary corrections (addendum, 2026-12-05)

This addendum records the M3.1 corrective implementation authorized by the owner after the independent review of
initial M3. Sections 1–29 above are the historical initial-M3 report and are unchanged. Where M3.1 changes a
statement made there, this addendum governs: notably §7 and §11 (attempt lifecycle and acceptance), §13
(persistence), §14 (observer interface) and §16 (timing). Everything below is offline engineering evidence on
synthetic data, scripted fixtures and random-weight tiny models. None of it is evidence about the pinned subject
model.

## M3.1-A. Starting state

* **Repository:** `C:\Dev\Self-Correction-Interpretability` (origin `RastinAghighi/Self-Correction-Interpretability`).
* **Branch and commit:** `activations` at HEAD `241d44f4cc12d9695f3e6f0297e6a57aecc87e85` ("build the shared
  discovery pool"), equal to `origin/activations`.
* **Working tree:** the initial M3 changes were verified intact: 19 modified tracked files, 10 untracked files,
  nothing staged, no unexpected files.
* **Environment:** the existing `.venv` with Python 3.12.10, torch 2.14.0+cpu and transformers 5.20.2, on Windows 11,
  CPU only.
* **Starting offline regression** (`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider`): **942 passed,
  1 skipped, 21 deselected in 167.24 s, exit 0**. This matches the accepted initial-M3 baseline.

## M3.1-B. Approved decisions D1–D5

| Owner decision | Register | Implementation / documentation | Tests | Remains provisional |
|---|---|---|---|---|
| D1 thin custom Transformers loop | D-194 (confirms D-188) | The loop is unchanged in substance (forward pass, `DynamicCache`, warpers). `generate()` remains only as a reference in the experiments script. | Existing parity tests; experiments re-run (M3.1-M) | Validation on the pinned model; production tolerances |
| D2 first compliant, integrity-validated acceptance | D-195 (refines D-141, D-193) | `ACCEPTANCE_POLICY = "first-compliant-integrity-validated-attempt/1"`. `check_generation_acceptance` requires every earlier attempt to be `failed_technical`, no later attempt, completion evidence and full integrity. It reads nothing outcome-dependent. Capped traces are accepted as right-censored. | `test_first_compliant_attempt_cannot_be_replaced_or_skipped`; C4/C5 tests | None (capture-failure policy belongs to D5) |
| D3 retry RNG provisional | D-196 (refines D-160, D-189) | No default was added; `SeedPolicy.retry_mode` must still be explicit. An unset retry limit means the question waits for a policy and is never dropped. Retry history persists across runs. | `test_retry_history_persists_across_invocations`; existing seed tests | Seed reuse vs attempt-derived seeds; retry count |
| D4 dynamic row removal | D-197 (confirms D-188, D-146) | Mechanism unchanged; phase metadata verified after compaction. | `test_per_row_phases_with_different_boundaries_and_compaction`; existing engine tests | Production scheduling; compaction cost |
| D5 generation vs capture outcomes separate | D-198 (refines D-144) | New fields: `SequenceOutcome.observation` and `failure_origin`, and the completion record's `observation`. An observation failure after completion gives `completed` with acceptance `not_decided` (deferred, never regenerated). One before completion gives `failed_technical(capture_failure)`, listed in `NO_AUTOMATIC_RETRY`. | `test_collection_preserves_generation_when_observation_fails` | Every capture-failure policy question (M4) |

## M3.1-C. Source-review resolution matrix

All eight findings were confirmed. Each subsection gives the initial-M3 evidence, what went wrong, the correction,
where it is enforced, the tests and what still remains.

### C1 Protocol-wide acceptance

* **Evidence:** `NaturalCollectionStore(root)` placed markers at `root/"accepted"/key`, relative to each run
  directory.
* **Failure:** the same protocol and question in two run directories gave two accepted generations (reproduced: 2).
* **Correction:** a `CollectionAuthority` with one protocol directory per protocol. The protocol is bound through
  `storage_authority_id`. Execution runs are subordinate. A second assignment for an assigned question is refused.
* **Enforced in:** `_check_environment`, `NaturalCollectionStore.put_assignment`, `protocol.lock`.
* **Tests:** 7 C1 tests plus the integrated fixture.
* **Remaining:** single local filesystem only; no distributed authority and no authority transfer.

### C2 Lower-level execution

* **Evidence:** `DecodingSession.__init__` accepted any model. The executor checked only `_name_or_path` and the
  revisions.
* **Failure:** an unregistered or relabelled model could run through `DecodingSession` directly.
* **Correction:** a fixture registry with a weight fingerprint (`authorize_offline_model`), device and size bounds,
  and workload bounds.
* **Enforced in:** executor construction, session construction, every `run`, and `run_collection` (`ex.authorize()`).
* **Tests:** 5 C2 tests plus the integrated fixture.
* **Remaining:** this is not an adversarial sandbox. The legacy `backends.HFBackend` path (`generate()`, test
  namespace only) is outside this boundary.

### C3 Attempt lifecycle

* **Evidence:** `run_collection` wrote `planned` and `running` records for every pending assignment before calling
  `executor.execute(requests)`.
* **Failure:** a crash in the first batch made every assignment look interrupted and consumed their retries
  (reproduced: 8 of 8 had `running` records before the first batch).
* **Correction:** only the current physical batch is prepared and recorded. `planned` means not started and is
  reused; `running` means dispatched, with an uncertain start. A batch-level exception is recorded per batch.
* **Enforced in:** the batch loop in `run_collection`, and `recover`.
* **Tests:** 4 C3 tests plus the migrated resume test.
* **Remaining:** start uncertainty cannot be removed without a durable record per forward pass.

### C4 Unified validation

* **Evidence:** normal acceptance trusted the in-process trace; recovery re-read and accepted any parseable trace;
  `verify_store` checked only the digest, counts and binding.
* **Failure:** a digest-consistent trace with the wrong prompt, seed, sampling or views was accepted.
* **Correction:** one validator, `check_generation_acceptance` (21 check groups), used for acceptance, recovery,
  resume and audit.
* **Enforced in:** `_accept`, `recover`, `verify_store`.
* **Tests:** a 16-case tamper matrix run at 3 boundaries, plus the valid paths.
* **Remaining:** structural provenance only, with no re-execution. Manifest checks use the pool-view equivalent of
  `check_assignment_against_manifest`.

### C5 Completion integrity

* **Evidence:** recovery computed the `sha256` of whatever trace file existed.
* **Failure:** an altered but valid trace was accepted after a crash (reproduced: accepted).
* **Correction:** before any acceptance, an immutable completion record stores the digest of the in-memory trace
  bytes, plus prompt and generated-id digests. A trace without one is unresolved.
* **Enforced in:** `publish_completion`, the validator, `recover`.
* **Tests:** 6 C5 tests.
* **Remaining:** a local actor who rewrites both the trace and its completion record before acceptance cannot be
  detected; there is no external anchor.

### C6 Publication

* **Evidence:** when hard links failed, `create_exclusive` fell back to `O_CREAT|O_EXCL` and then wrote the file
  directly.
* **Failure:** a partial marker could be visible after an interruption.
* **Correction:** the fallback is removed. Records are published by hard-link exclusive creation, or publication
  fails closed with `PublicationUnsupported`. Authority creation probes this first. Markers are validated by shape and
  identity. Leftover temporary files are swept.
* **Enforced in:** `create_exclusive`, `CollectionAuthority`, `read_marker`.
* **Tests:** 3 C6 tests.
* **Remaining:** no durability across power loss or an OS crash (directories are not fsynced); no claim for network
  filesystems.

### C7 Observer lifecycle

* **Evidence:** the sequence was `before_forward`, then `model(...)`, then `after_forward`, with no failure path.
* **Failure:** a partial observation could not be told apart from a complete one, and nothing was cleaned up.
* **Correction:** each forward gets its identity before any callback. `abort_forward(ctx, failure)` reports the origin
  and `model_completed`. `close(summary)` is always called. Secondary errors are attached to the original one.
* **Enforced in:** `DecodingSession._forward`, `fail` and `close`, and the `finally` block in
  `TransformersExecutor.execute`.
* **Tests:** 5 C7 tests plus the integrated fixture.
* **Remaining:** no tensor ownership yet (M4/M5).

### C8 Forward-time phase

* **Evidence:** `RowForward.segment` was derived from the logical generated index only.
* **Failure:** the standard-boundary token T4, processed during continuation, could not be told apart from a
  standard-phase computation.
* **Correction:** `RowForward.execution_phase`, set per row from information available at that forward. `segment` is
  kept.
* **Enforced in:** `_decode_step`, `_prefill`.
* **Tests:** 2 C8 tests plus the integrated fixture.
* **Remaining:** nothing.

## M3.1-D. Additional findings

**D-a. An executor-level exception aborted the whole run.**
* *Evidence:* `run_collection` called `executor.execute` without a handler.
* *Consequence:* one failing physical batch discarded the run's bookkeeping, and all its attempts stayed `running`.
* *Correction:* a whole-batch exception is recorded per attempt with `execution_start: uncertain`, and later batches
  continue.
* *Test:* `test_a_failed_later_batch_keeps_earlier_completed_work`. *Scope:* C3 failure isolation.

**D-b. The attention mask advanced before the forward.**
* *Evidence:* `_decode_step` assigned `self._mask` before calling `self._forward`.
* *Consequence:* after a failed decode forward, the mask was one column ahead of the cache.
* *Correction:* the mask is committed only after a successful forward, and a failed session refuses to continue.
* *Tests:* the C7 tests. *Scope:* C7.

**D-c. Corruption of an accepted trace moved the evidence.**
* *Evidence:* recovery quarantined (moved) the accepted trace.
* *Consequence:* the corrupted accepted artifact left its authoritative location.
* *Correction:* the artifact is preserved in place and the run refuses to continue (owner decision).
* *Test:* the migrated corruption test. *Scope:* C5.

**D-d. Batch-shared time was stored as per-trace runtime.**
* *Evidence:* `build_trace` set `runtime_seconds=prefill+decode`.
* *Consequence:* summing over traces over-counted batch time.
* *Correction:* `runtime_seconds=None`, with timing recorded per batch (D-205).
* *Test:* the timing test. *Scope:* §18.

**D-e. The scripted executor ignored batch size.**
* *Evidence:* `ScriptedExecutor.batch_size` was fixed at 1.
* *Consequence:* bounded batching could not be exercised without a model.
* *Correction:* a `batch_size` parameter (scripted executor only).
* *Tests:* the C3 tests. *Scope:* test interface.

None of these findings required a new scientific decision.

## M3.1-E. Protocol-level acceptance architecture

* **Authoritative storage domain:** a `CollectionAuthority` directory. Its `authority.json` holds an id of the form
  `cauth_<32 hex>` and is created once, after probing exclusive publication. The guarantee covers one local filesystem
  and cooperating processes that use `run_collection`.
* **Protocol identity:** `protocol_id` plus `CollectionProtocol.digest`, which now includes `storage_authority_id`.
  `protocol.json` binds both, together with the execution identity. Any change is refused on resume.
* **Execution-run identity:** a unique `run_id` with its record at `runs/<run_id>/run.json`. It records the invocation
  only.
* **Acceptance key:** `sha256(protocol_id \x1f canonical_question_id)[:32]`, stored under the protocol directory.
* **Attempt history:** `attempts/<att_...>/<n>-<status>.json` under the protocol directory. Attempt ids derive from the
  assignment and the attempt number. `put_assignment` enforces one assignment per (protocol, question).
* **Behaviour across runs:** every run reads the same history. Accepted questions are skipped, and retry allowances
  and failed attempts persist.
* **Collection rounds:** an assignment from a later round (or another role) for an already assigned question is
  refused, so a new round cannot reopen a question.
* **First-compliant enforcement:** the validator decides, not the order in which markers are created. It runs under
  the protocol-wide single-writer lock.
* **Concurrency:** one writer per protocol history (`protocol.lock`, created exclusively; `break_lock` exists for
  crash recovery). Not supported (fail closed or not implemented): several hosts, network filesystems, several
  authorities for one protocol, and authority transfer.

**Example** (from `test_storage_root_redirection_and_unbound_protocols_are_refused`). Protocol `m31` is bound to
authority A (`cauth_…a`). A run pointed at `B/` opens authority B (`cauth_…b`). `run_collection` refuses it before
writing any record: "protocol m31 is bound to authority cauth_…a; this store is cauth_…b - redirecting a protocol's
history to another storage root is unsupported (D-199)". Using a new run id inside A instead resumes A's history and
executes only the questions not yet accepted (`test_execution_runs_share_one_authoritative_protocol_history`).

## M3.1-F. Offline execution authorization

* **Construction:** `build_tiny_model` registers each model through a weak reference, with its config id, seed,
  parameter count, layer count and a SHA-256 fingerprint of the state dict.
* **What the boundary refuses:** `authorize_offline_model(model)` refuses:
  * an unregistered model (cleared metadata proves nothing);
  * a model with a pretrained name or path;
  * a non-CPU device;
  * more than 5M parameters or 64 layers;
  * an architecture change since registration;
  * changed weights (fingerprint mismatch).

  On the 4-layer fixture the check takes about 1.7 ms (CPU).
* **Where it is checked:** in `TransformersExecutor.__init__` and `.authorize()`; in `DecodingSession.__init__`, before
  anything touches the model; on every `DecodingSession.run`, so live continuation is re-authorized and must still be
  the same registered fixture; and in `run_collection`, before any record is written. The workload bounds in
  `OFFLINE_WORKLOAD_LIMITS` (64 rows, 4,096 new tokens, 4,096 prompt tokens) are checked when the session is built.
* **Spies:** forward pre-hooks count model calls. Every refusal test asserts zero forwards.
* **Limitations:**
  * The check runs in-process; it is not a sandbox. Code with unrestricted access can edit the registry.
  * The legacy `generation/backends.py` `generate()` path (test-namespace smoke runs) is not routed through this
    boundary.
  * The future `bounded_pretrained_generation_validation` operation is kept. It is refused in M3 and stays
    noncircular (D-192).

## M3.1-G. Attempt lifecycle and bounded scheduling

| State | Meaning | Recovery |
|---|---|---|
| No record | Assigned, not yet planned | Executed in candidate order |
| `planned` | Prepared for a physical batch, with the prompt, wording and template digests and the boundaries fixed; not dispatched | **Known not started.** Reused with the same attempt number; no retry consumed |
| `running` | Dispatched, with run id and batch id; physical start not established | Recorded as `failed_technical(process_interrupted)` with `execution_start: uncertain` and `failure_origin: execution`; retried within the declared limit |
| `failed_technical` | Objective failure, recorded with `failure_origin` and `execution_start` | Retried within the limit; a `capture_failure` is never retried automatically |
| `completed` | Trace and completion evidence exist | Accepted, or left `not_decided` when only the observation failed (D-198) |

* Only the batch about to execute is rendered and recorded. In the test, the number of render calls before the first
  `execute` equals the batch size, and after a crash 3 of 8 assignments have records.
* A whole-batch exception fails only that batch's attempts.
* Earlier accepted attempts keep their run and batch provenance.
* Retries rejoin the queue in candidate order.

## M3.1-H. Unified acceptance validation

The validator is `natural.check_generation_acceptance(store, assignment, attempt_id, *, pool, render=None,
marker=None)`. It checks against the protocol binding stored in the authority, never against identity supplied by the
caller:

* **Protocol and release:** protocol, release and manifest binding, and `check_protocol_release_binding`.
* **Pool views:** `check_assignment_against_pool`, the pool-view equivalent of `check_assignment_against_manifest`.
* **Attempt history:** `check_attempt_history`, and first-compliant order.
* **Execution records:** per record, the seed, RNG stream, backend, engine and seed policy; and the retry policy id.
* **Completion evidence:** the completion record's identity, and the trace bytes against the authoritative digest.
* **Trace identity:** trace id, origin, kind and binding (7 fields).
* **Model and runtime:** model and tokenizer identity and revisions (policy, execution identity, attempt); backend,
  precision, device and namespace.
* **Prompt:** template id and digest; prompt ids against the digest fixed at planning and against the completion
  record; the canonical wording digest; and the re-rendered expected prompt when `render` is given.
* **Sampling:** sampling and effective sampling; seed and effective seed.
* **Tokens and termination:** termination against the EOS ids and the cap; emitted and processed counts; extension
  eligibility; the generated-id digest; views against `expected_views`.
* **Records:** agreement with the completed record; the observation outcome; the marker references.

The audit also runs `check_single_accepted_generation` over the whole history.

**Call sites:**
* Normal acceptance: `_accept`, called from the batch loop.
* Recovery: `recover`, which re-validates an existing accepted marker and accepts a completion that has no marker
  yet.
* Resume: every `run_collection` first recovers every stored assignment.
* Final audit: `verify_store`, for every marker.

**Not invoked by any runtime path:** `check_assignment_against_manifest` itself. The pool keeps no manifest, so the
pool-view equivalent is used. This owner-review item is carried over from M3.

## M3.1-I. Completed-execution integrity and publication

Publication order:

1. Trace: published exclusively, then read back.
2. Completion record: the digest of the in-memory trace bytes, the prompt and generated-id digests, the observation
   outcome, and the run, batch and session ids.
3. Unified validation.
4. Acceptance marker, which references the completion record's own digest.
5. `completed` attempt record.
6. Measurements.

| Interruption point | State on disk | Recovery |
|---|---|---|
| During generation | `running`, no trace | `process_interrupted` with an uncertain start; retried within the limit |
| After generation, before durable output | Same; the in-memory execution is lost and cannot be reconstructed | Same |
| During trace writing | Temporary file only, never at the final path | Temporary file swept to quarantine; attempt handled as above |
| Trace write or read-back fails in process | Partial artifact quarantined | `storage_write_failure`; retried within the limit |
| After the trace, before completion evidence | Trace without a completion record | **Unresolved:** preserved, never accepted, never regenerated; needs an owner decision |
| After completion, before acceptance | Trace and completion record | Validated, then accepted without re-execution |
| During marker publication | Temporary file only | As in the previous row |
| After the marker, before the `completed` record | Marker and completion record | Marker and artifact re-validated, then `completed` written |
| After `completed`, before measurements | Accepted | Stays accepted; that attempt's measurement records are missing and are not regenerated |
| Accepted artifact altered later | Marker with mismatching bytes | Run refuses to continue; artifact preserved in place |

* **Unsupported filesystem:** without `os.link`, `create_exclusive` raises `PublicationUnsupported` and leaves neither
  a destination nor a temporary file. `CollectionAuthority(create=True)` probes first and refuses before writing
  `authority.json`.
* **Atomicity:** complete content becomes visible at once, through a hard link to a file that has already been
  fsynced.
* **Durability limits:** the file is fsynced, but its directory entry is not. There is no guarantee after an OS
  failure or power loss, and no claim for network or distributed filesystems (M5).

## M3.1-J. Corrected observer interface

```python
class MetadataObserver:                       # technical metadata only - no tensors, no capture
    def __init__(self):
        self.done, self.failed = [], []
    def before_forward(self, ctx):            # ctx.forward_id == f"{ctx.session_id}#{ctx.forward_index}"
        self.pending = [(r.sequence_id, r.logical_start, r.logical_end, r.segment, r.execution_phase)
                        for r in ctx.rows]
    def after_forward(self, ctx):
        self.done.append((ctx.forward_id, self.pending))     # complete observation of this forward
    def abort_forward(self, ctx, failure):    # optional: origin, model_completed, error
        self.failed.append((ctx.forward_id, failure.origin, failure.model_completed))
        self.pending = None                   # discard partial observation
    def close(self, summary):                 # optional: always called (completed | failed | aborted)
        self.summary = summary
```

* **Failure origins:**
  * `observer_before_forward`: the model did not run.
  * `model_forward`.
  * `observer_after_forward`: the model forward completed.
  * `observer_close`.
  * `execution`.
* **Observer failures** mark the affected sequences as `capture_failure` with `observation="failed"`.
* **Model failures** keep their objective reason (`runtime_exception`, `out_of_memory`, ...).
* **Secondary errors** from abort or close are attached to the original exception (`__notes__`) and listed in
  `SessionSummary.secondary_errors`.
* **A failed session** refuses `run`.
* **Remaining for M4:** tensor buffers, hook registration on decoder layers, capture completeness and the
  capture-failure policy.

## M3.1-K. Standard and extended execution metadata

Example with standard boundary 4 and cap 7 (test
`test_standard_boundary_token_is_logically_standard_but_processed_in_continuation`):

| Forward | Processes | `segment` (logical view) | `execution_phase` (forward time) |
|---|---|---|---|
| prefill | prompt | `prompt` | `prompt_prefill` |
| decode 1–3 | T1–T3 | `standard` | `standard` |
| decode 4 | **T4** | **`standard`** | **`continuation`** |
| decode 5–6 | T5–T6 | `extended` | `continuation` |

* At the standard boundary, 4 tokens have been emitted and 3 processed.
* The standard view records `processed_at_boundary=3` and `processed_after_boundary=1`.
* T7 is emitted but not processed.
* The phase is decided from the row's own emitted count at the time of the forward, so it uses only information
  available then.
* It is set per row: rows with different boundaries in the same batch carry different phases.
* Compaction does not change it.
* The metadata is identical with and without an explicit stop at the boundary.

## M3.1-L. Compute and deferred performance considerations

* **Measured:**
  * Per physical batch: prefill and decode wall time, one record each (`ComputeMeasurement` with
    `subject_kind="run"` and `subject_id=xbatch_…`).
  * Per attempt: emitted and processed tokens and excluded computation, all exact.
* **Not measured per attempt:** time. It is recorded as `unknown` with a reference to the batch, and traces carry no
  runtime. Batch time is never divided per question, and per-question values are never summed.
* **Deferred and unmeasured** (no overhead figure is claimed):
  * device synchronization from per-row sampling (`int()` of sampled tokens) on GPU;
  * cache-compaction overhead (`batch_select_indices`);
  * long-context memory, KV-cache growth, numerical stability and throughput;
  * all profiling on the pinned model and GPU.

## M3.1-M. Test results

**Commands:**
* `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider`: the full offline suite. The project configuration
  deselects network and browser markers.
* Targeted runs of the M3 and M3.1 test files.
* `.venv/Scripts/python.exe scripts/m3_technical_experiments.py`: re-run.

**Results:**
* Starting baseline: 942 passed, 1 skipped, 21 deselected (167.24 s), exit 0.
* Final: **998 passed, 1 skipped, 21 deselected, 0 failed in 146.06 s, exit 0, no warnings reported** (942 + 56 new tests).
* First full run during M3.1: 4 failures, all in the decision-register format tests. My first D-193 status cell
  combined the superseded status with explanatory text. I moved that text to the notes column to follow the
  register's existing convention, and the register tests then passed (49/49).
* **New tests:**
  * `tests/unit/test_m3_1_corrections.py`: 54 tests collected, including 16 parametrized tamper cases and 5
    completion damages.
  * `tests/end_to_end/test_m3_1_integrated_generation.py`: 2 tests.
* **Removed tests:** none.

**Modified tests.** All are in initial-M3 files, and each reason is documented in place (see also M3.1-B/C and
"Migrated M3 tests" in `docs/TESTING_STRATEGY.md`). Original assertion, then replacement:
1. An unregistered `Boom` module failed → the failure is now injected into an authorized fixture (C2).
2. All three assignments were interrupted → only the dispatched batch is interrupted; the others complete at
   attempt 1 (C3).
3. An uncommitted corrupted trace was quarantined and retried → it is now unresolved and nothing is regenerated. An
   accepted corrupted trace was moved → it is now preserved in place (C5).
4. Another protocol in the same run directory → now refused by the store's protocol binding, and redirection is
   refused (C1).
5. No directory written on refusal → no protocol history written (the test helper creates the authority).
6. Resume left files byte-identical → still byte-identical, except for the new run record.
7. Every `NaturalCollectionStore(dir)` → `gf.store_for(dir, env)`.

Every original scientific assertion is still checked: accounting, views, RNG, single acceptance, identity refusal and
readiness.

**Defect detection against initial M3.** I ran the scenarios against a scratchpad copy of the initial `natural.py`,
without changing the repository:
* C1: two run directories produced **2** accepted generations for one question.
* C3: **8 of 8** assignments carried `running` records before the first physical batch.
* C5: recovery **accepted** a tampered trace that had no marker.

The corrected code refuses or correctly records all three scenarios (tests above).

**Technical experiments re-run** (tiny CPU fixtures; engineering evidence only). The historical findings were
reproduced:
* `generate()` parity: 4/4 greedy and 4/4 sampled.
* Cached vs uncached: max |Δlogit| 2.09e-7.
* Batched vs solo: ≤ 2.68e-7.
* Batch composition: 64/64 sampled sequences identical.
* Continuation: identical tokens, RNG state and draws.
* Layer semantics: unchanged (the last `hidden_states` entry is post-norm).
* Timing (4 rows × 32 tokens, median of 5): engine 0.094 s, compared with 0.072 s reported for initial M3. This run
  includes the per-session authorization check (about 1.7 ms each) and machine noise. With the recording observer:
  0.096 s. Uncached recompute: 0.835 s.

## M3.1-N. Remaining empirical and production requirements

**Blockers for offline M4:**
* owner acceptance of M3/M3.1;
* owner decisions on the capture-failure questions listed in D-198, before M4 implements a policy. M4 can implement
  fail-closed capture without them.

**Blockers for scientific execution** (unchanged):
* validation of execution on the pinned subject model (D-194), including tokenizer verification on the pinned files;
* numerical differences across batches and hardware, and production tolerances;
* long-context execution;
* production sampling and compaction performance;
* production storage guarantees (M5);
* trusted owner authorization (M8);
* the D-185 production deduplication readiness checkpoint;
* M4 capture integration, M5 storage integration, and the M6 collection controller with annotation integration;
* retry RNG policy and retry limit (D-196, D-160);
* caps and extension policy (D-020, D-190);
* batch size.

## M3.1-O. Precise M4 starting scope

* **Execution path:** `run_collection` → `TransformersExecutor` → `DecodingSession`, structure unchanged.
* **Observer:** implement capture as an `ExecutionObserver` with `before_forward`, `after_forward`, `abort_forward`
  and `close`. Allocate per-forward buffers in `before_forward`, commit only in `after_forward`, discard in
  `abort_forward`, and release in `close`.
* **Identity and coordinates:** `ForwardContext.forward_id`, and per row: `sequence_id` (the attempt),
  `assignment_id`, `batch_row`/`cache_row`, `logical_start`/`logical_end`, `tensor_start`/`tensor_end`,
  `padding_columns` and `masked_cache_columns`.
* **Views:** `segment` is the logical view and `execution_phase` the forward-time phase. The standard-boundary token is
  captured in the continuation forward but belongs to the standard view. Terminal tokens that are emitted but not
  processed have no activation.
* **Hook locations:** decoder layers 0..L-1 (`resid_post`, D-022), through `models.decoder_layers`. Never use
  `hidden_states[-1]`, which comes after the final norm (M3 §19).
* **Contracts:**
  * `contracts/capture.py`: capture plan digest and capture manifests;
  * `GenerationAttempt.capture_policy_id` and `capture_plan_sha256`;
  * the completion record's `observation`, to be extended with capture completeness.
* **Required offline tests:**
  * batch sizes 1 and 3;
  * rows finishing early, and compaction;
  * extension across the boundary;
  * injected failures at before, model, after and close;
  * padding never captured;
  * captures identical to solo execution on tiny fixtures.
* **Owner decisions needed:** the D-198 list. It covers retrying capture failures, whether such questions count as
  generated, replay, use by other populations, primary eligibility, capture-only failures, and evaluating selection
  bias.

## M3.1-P. Changed-file inventory (M3.1 only)

Initial-M3 changes are listed in §27. The M3.1 changes below are applied on top of them.

| Path | Kind | Reason | Requirement | Tests |
|---|---|---|---|---|
| `src/selfcorr/generation/natural.py` | Modified (initial-M3 untracked file) | Authority and protocol store, lifecycle, completion evidence, unified validator, fail-closed publication, batch timing | C1, C3–C6, D2, D5, §18 | C1, C3–C6, timing tests |
| `src/selfcorr/generation/engine.py` | Modified (initial-M3 untracked file) | Session authorization and workload bounds, observer lifecycle, execution phase, `expected_views`, session ids, scripted batch size | C2, C7, C8, §18 | C2, C7, C8 tests |
| `src/selfcorr/generation/models.py` | Modified (tracked; first change in M3.1) | Fixture registry, fingerprint, `authorize_offline_model`, offline bounds | C2 | C2 tests |
| `src/selfcorr/generation/assignments.py` | Modified (initial-M3 untracked file) | `CollectionProtocol.storage_authority_id` | C1 | C1 tests |
| `src/selfcorr/testing/generation_fixtures.py` | Modified (initial-M3 untracked file) | `authority_id` parameter, `store_for` helper | C1 | All store tests |
| `src/selfcorr/generate_cli.py` | Modified (already modified in M3) | `collect` binds the fixture protocol to the authority; `collection-inspect` opens an authority | C1 | `test_cli_collect_and_readiness` |
| `tests/unit/test_m3_1_corrections.py` | Added | M3.1 regression groups | §26 | — |
| `tests/end_to_end/test_m3_1_integrated_generation.py` | Added | Integrated corrected fixture and invalid variants | §27 | — |
| `tests/unit/test_m3_generation.py` | Modified (initial-M3 untracked file) | Documented migrations | §25 | — |
| `tests/end_to_end/test_m3_integrated_generation.py` | Modified (initial-M3 untracked file) | Documented migrations | §25 | — |
| `docs/RESEARCH_DECISIONS.md` | Modified | D-194..D-205 added; D-193 partially superseded; D-191 extended | §23 | Register tests |
| `docs/ARCHITECTURE.md`, `docs/IMPLEMENTATION_ROADMAP.md`, `docs/TESTING_STRATEGY.md` | Modified | M3.1 sections | §24 | — |
| `docs/REPOSITORY_INVENTORY.md` | Regenerated | New files | §24 | Inventory test |
| `docs/M3_TRANSFORMERS_GENERATION_AND_EXECUTION_REPORT.md` | Modified (initial-M3 untracked file) | This addendum; sections 1–29 unchanged | §29 | — |

## M3.1-Q. Command and resource declaration

* **Commands:**
  * read-only git (`rev-parse`, `branch --show-current`, `log -1`, `status --short`, `diff --stat`, `diff --check`,
    `diff --cached --stat`);
  * pytest, targeted and full;
  * `scripts/m3_technical_experiments.py`;
  * a defect demonstration in the scratchpad, importing a copy of the initial `natural.py` from outside the
    repository;
  * regeneration of the repository inventory.
* **Environment:** the existing `.venv`. Nothing was installed or upgraded, and no new environment was created.
* **Models:** random-weight `tiny_llama_4l` (181,824 parameters) and `tiny_llama_32l` (313,888 parameters,
  experiments only), on CPU in float32.
* **Experiment sizes:** at most 4 rows × 48 tokens. Collection fixtures use at most 10 questions.
* **Not used:** downloads, GPU, external inference or judges, real datasets, storage provisioning.
* **Git mutations:** none (no stage, commit, push, stash, reset or branch switch).
* **Temporary artifacts:** pytest temporary directories, and scratchpad files outside the repository
  (`natural_m3_initial.py`, `m31_defect_demo.py`, test logs, experiment JSON).
* **Deviations from the brief's restrictions:** none. The pinned model was not loaded, and no activation was
  captured.

## M3.1-R. Final recommendation

**GO** for owner review of the corrected offline generation infrastructure (M3 + M3.1). Four items need the owner's
explicit review:
1. the model that binds each protocol to one authority, and its single-filesystem scope;
2. unresolved completion evidence blocks a question until the owner decides; no procedure for that is implemented;
3. the fixture authorization runs in-process and is not a sandbox, and the legacy `generate()` smoke path lies
   outside it;
4. the pool-view equivalent of `check_assignment_against_manifest`.

**What this GO establishes:** on synthetic data, the offline generation infrastructure enforces:
* one accepted generation per question across the whole protocol;
* controlled execution;
* an accurate attempt lifecycle;
* unified integrity validation;
* fail-closed publication;
* a failure-aware observation boundary for M4.

**What it does not establish:** scientific generation readiness, parity with the pinned model, production numerics,
durability beyond process crashes, or any capture capability.

**Still blocked:** pinned-model execution, the pilot, production generation, capture, storage and every scientific
operation. This status does not authorize M4, and M4 has not begun.

---

# M3.1 final closure — owner decisions F1–F4 and legacy execution safeguard (2026-12-05)

The independent final review of M3.1 accepted the eight original findings as addressed and approved D1–D5 and F1–F4.
This section records the targeted closure work. Sections 1–29 and the M3.1 addendum (A–R) above are unchanged.
Baseline for this work: 998 passed, 1 skipped, 21 deselected, 0 failed.

## Closure-1. F1–F4 decision recording

These are recorded as dated clarifications on existing entries, plus two new entries.

| Owner decision | Register | Content |
|---|---|---|
| F1 collection authority | D-199 (clarification) | One authoritative local storage domain per protocol is approved. Distributed collection needs a validated authority-transfer or shared-authority mechanism first. Running copied authority directories concurrently is unsupported. No universal distributed exactly-once claim. |
| F2 unresolved completion | D-202 (clarification) | Unresolved outputs are preserved. There is no automatic acceptance or regeneration. Unrelated work may continue where the wider history is valid. A formal versioned resolution procedure is deferred. Selection bias from technical failures and unresolved completions must be investigated before scientific collection. |
| F3 execution authorization | D-200 (clarification and closure) | Controlled tiny-model construction and in-process authorization are approved for offline development. No adversarial sandbox is required. Supported historical and revised paths must not start unauthorized pretrained execution (see Closure-2). |
| F4 immutable pool validation | D-202 (clarification) | `check_assignment_against_pool` on immutable `ValidatedMasterPool` views is approved. Every scientifically consequential assignment-versus-manifest check is preserved: release, manifest, role(s), leakage group, eligibility and protection. No mutable contract records are exposed. |
| Store scalability | D-206 (new, **OPEN**) | An M6 and production collection-readiness prerequisite (Closure-4). |
| Downstream trace reuse | D-207 (new) | Principle LOCKED; mechanism deferred to M6 (Closure-5). |

The traceability table, the change log and the "Last reviewed" line are updated.
`docs/IMPLEMENTATION_ROADMAP.md` lists the production collection-readiness prerequisites. `docs/ARCHITECTURE.md` and
`docs/TESTING_STRATEGY.md` are also updated.

## Closure-2. Historical model-loading boundary

I inspected four paths.

* **CLI.** `generate_cli._prepare` → `guard_model_load`:
  * The test profile refuses research weights.
  * Pilot and full are refused before `_backend` ("legacy per-dataset pilot/full generation is retired").
  * The normal `generate smoke` / `run` path therefore reaches only `build_tiny_model`, which refuses non-random-init
    configurations. That behaviour was already acceptable and is unchanged.
* **`models.load_research_model` (gap confirmed).** Its only gate was the profile-based `guard_model_load`. With the
  pilot or full profile (`allow_research_weights: true`), a direct call reached
  `AutoModelForCausalLM.from_pretrained`. I demonstrated this with a spy against the HEAD version of the function: the
  spy was called with `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`. No weights were loaded, because the spy raises.
  The historical `_backend` research branch calls this loader.
* **`backends.HFTransformersBackend`** (the `generate()` reference path) accepted any model object.
* **`backends.VLLMBackend`.** vLLM is retired (D-143), but with no stub module the backend imported `vllm` and built an
  engine, which loads pretrained weights.

No unchanged dependency covered these paths completely, so I made the following minimal changes. Each one fails
closed and none has an override argument.

* **`load_research_model(model_cfg, profile, *, device, operation, ...)`** checks, in order:
  1. `guard_model_load`;
  2. that `operation` is one of `PRETRAINED_OPERATIONS`;
  3. that the model and tokenizer revisions are pinned;
  4. `readiness.require_generation_operation(operation, ...)`.

  Only then does it import Transformers. In M3 step 4 refuses every pinned-model operation, whatever evidence or
  authorization records are supplied. A later checkpoint authorizes loading by changing that readiness gate, not this
  function. On success (unreachable in M3) the loaded model is registered as research-loaded for that operation. The
  loader and the HF `generate()` reference capability are preserved.
* **`models.authorize_execution_model(model)`** accepts a model registered by the gated loader (none in M3); otherwise
  it applies `authorize_offline_model`. `HFTransformersBackend` calls it at construction, before anything touches the
  model, and again on every `generate`.
* **`VLLMBackend`** refuses when no module is given, or when the module is the real `vllm`. Contract stubs still work.
* **`generate_cli._backend`** passes `operation="bounded_pretrained_generation_validation"` to the loader, so its
  research branch fails closed even if called directly.
* **The revised engine is unchanged.** `DecodingSession` and `TransformersExecutor` still require
  `authorize_offline_model`. The historical research registry cannot widen them.

## Closure-3. New regression tests

`tests/unit/test_m3_1_closure.py` adds 18 tests. They use spies only: `from_pretrained` is replaced by a spy, and
forward pre-hooks count model calls.

* **Authorized tiny-model smoke** still runs: the CLI `generate smoke`, and `HFTransformersBackend.generate` on a
  fixture.
* **Research-model loading is refused before `from_pretrained`:**
  * every pinned-model operation (6 parametrized cases) under the pilot profile;
  * no operation, an engineering operation, or an unknown one;
  * the test profile;
  * a locally constructed `ExecutionAuthorization` under the full profile ("not executed in M3").

  The loader signature has no force, override, unsafe, skip or bypass parameter.
* **Historical entry points:**
  * the CLI `_backend` research branch called directly with the pilot profile is refused, with no `from_pretrained`
    call;
  * `generate run` / `plan` with research models or pilot/full modes, and `--backend vllm`, are refused (4
    parametrized cases);
  * `HFTransformersBackend` refuses an unregistered same-architecture model, a fixture relabelled with a pretrained
    name, and weights changed after construction, with zero forwards;
  * the real vLLM engine is refused.
* **Revised restrictions intact.** Even with a model placed in the research registry (by monkeypatch, simulating a
  future authorization), `DecodingSession` and `TransformersExecutor` refuse it with zero forwards. The research
  registry is empty in M3.

## Closure-4. Deferred collection-store scalability (D-206, OPEN)

* `NaturalCollectionStore.put_assignment` scans every existing assignment record before each insertion. That makes
  the cumulative record visits quadratic for large sequential insertion.
* Recovery, history and audit also re-read the per-assignment records.
* The filesystem store is accepted for bounded offline development only; it is not shown to scale to production.
* Requirement, recorded under M6 and the production collection-readiness prerequisites: before bulk scientific
  collection, implement or validate indexed authoritative assignment, attempt and acceptance lookup with bounded
  processing. It must preserve protocol-level uniqueness, retry history, integrity and resume guarantees. The other
  repeated history scans are to be reviewed in that work.
* No database or production store is implemented now.

## Closure-5. Downstream trace reuse (D-207)

Preventing a duplicate natural generation does not stop compatible research populations from later using an
existing accepted trace legitimately. Future classifier and SAE training eligibility references the existing trace and
its original activation provenance. A new natural trace is never generated just to change a trace's downstream use.
Role-specific eligibility and retention integration remain M6 work and are not implemented.

## Closure-6. Results, limitations and changed files

* **Final offline suite:** **1016 passed, 1 skipped, 21 deselected, 0 failed in 151.44 s, exit 0, no warnings reported** (998 + 18 new closure tests).
* **Remaining production limitations** (unchanged from M3.1-N unless noted):
  * no pinned-model execution or validation;
  * no GPU, long-context or production-numerics evidence;
  * single-local-filesystem authority (F1);
  * unresolved-completion procedure and selection-bias investigation pending (F2);
  * authorization is in-process, not a sandbox (F3, accepted for offline development);
  * store scalability (D-206);
  * retry RNG policy and limit (D-196);
  * capture-failure policy (D-198);
  * trusted owner authorization (M8);
  * the D-185 deduplication checkpoint.
* **Changed files in this closure:**
  * `src/selfcorr/generation/models.py`: gated loader, `PRETRAINED_OPERATIONS`, research registry,
    `authorize_execution_model`.
  * `src/selfcorr/generation/backends.py`: backend authorization; vLLM refuses the real engine.
  * `src/selfcorr/generate_cli.py`: `_backend` passes the operation.
  * `tests/unit/test_m3_1_closure.py` (new).
  * `docs/RESEARCH_DECISIONS.md`, `docs/IMPLEMENTATION_ROADMAP.md`, `docs/ARCHITECTURE.md`,
    `docs/TESTING_STRATEGY.md`, `docs/REPOSITORY_INVENTORY.md` (regenerated), and this report.
* **Resources:** existing `.venv`, CPU only, random-weight tiny fixtures and spies. No downloads, no pretrained
  weights, no Hugging Face contact, no GPU, no git mutation.

M4 has not begun. Waiting for owner acceptance.
