# Upstream Code Audit

Audit date: 2026-11-26. Method: GitHub API (license, default branch, last push), `git ls-remote` (HEAD and tags),
shallow read-only clones into a scratch directory outside this repository (no upstream code was executed), PyPI
JSON metadata (latest versions, upload dates, `requires_python`, `requires_dist`). Nothing was installed.

"Verified" = read from the source at the stated commit/version. Compatibility claims are marked **untested**
unless something was actually run, and in Stage 1 nothing could be run (no Python interpreter on the machine).

## Summary

| Component | Responsibility here | License | Candidate pin | Mode | Status |
|---|---|---|---|---|---|
| Math-Verify | Final-answer equivalence | Apache-2.0 | `math-verify==0.9.0` (= GitHub HEAD `ba3d3aa`) | Dependency | Selected, pending validation (D-031) |
| datatrove | Exact/MinHash dedup, n-gram decontamination | Apache-2.0 | `datatrove>=0.10.1,<0.11` | Dependency | Candidate (D-008) |
| llm-decontaminator | Embedding retrieval + LLM judge for rephrased duplicates | Apache-2.0 | commit `931834aa0990d9558a06c5d34daf4ad3852a72ae` | Adapt (re-implement judge backend) | Candidate |
| BGE-M3 + FAISS | Semantic near-duplicate retrieval | MIT (model card), MIT (faiss-cpu) | `BAAI/bge-m3` @ `5617a9f61b02`, `faiss-cpu` 1.16.x | Dependency | Candidate |
| test-time-reasoning | Residual capture, steering/ablation hooks, extraction | MIT © 2026 aiejvn | commit `269cdeb34d5c0d5b0dd606fad80c5edf71737466` | Vendor small functions (via previous repo) | Reuse planned (stage 5) |
| scikit-learn | Logistic probes, scaling, grouped CV, metrics | BSD-3-Clause | `scikit-learn>=1.8,<2` | Dependency | Planned (stage 6) |
| CAA (nrimsky) | Reference for mean-difference steering vectors | MIT © 2024 Nina Rimsky | commit `5dabbbd9a0bca5f25e174501e959de378806aa48` | Re-implement with citation | Reference only |
| Optuna | Steering search on development data | MIT | `optuna>=5.0,<6` | Dependency | Planned (stage 8) |
| EvalPlus | HumanEval+ grading | Apache-2.0 | `evalplus==0.3.1` (tag `e5d0ed0bab96`) | Sandbox-only dependency | Planned (stage 9) |
| reasoning-gym | Procedural discovery items | Apache-2.0 | `reasoning-gym==0.1.25` (tag `21e6d2a9a581`) | Dependency | Planned (stage 1) |
| PyTorch | Tensors, hooks | BSD-3-Clause | `torch==2.14.0` (forced by vLLM) | Dependency | Untested |
| vLLM | High-throughput generation; annotation serving | Apache-2.0 | `vllm==0.33.0` | Dependency (GPU host) | Untested |
| Transformers | Model/tokenizer, exact-token replay | Apache-2.0 | `>=5.16.1,<5.21` (vLLM bound) | Dependency | Untested |
| Datasets / Hub | Pinned dataset access, archives | Apache-2.0 | `datasets>=5.0,<6`, `huggingface_hub>=2.2,<3` | Dependency | Untested |
| NumPy / SciPy / Matplotlib / SymPy | Arrays, statistics, figures, symbolic math (via Math-Verify) | BSD / BSD / PSF-style / BSD | ranges in `pyproject.toml` | Dependency | Untested |
| Zarr or memmap | Activation storage | MIT (zarr) | `zarr>=3.1,<4` | Dependency | Open (D-041) |

## Cross-cutting compatibility findings

1. **vLLM pins PyTorch exactly.** `vllm` 0.33.0 and 0.34.0 both require `torch==2.14.0` (and transformers `<5.21` /
   `<5.23`). The latest torch is 2.15.0 and the previous repository's CPU tests used torch 2.15.0 with transformers
   4.57.6. A single GPU environment therefore needs torch 2.14.0 and a transformers 5.x release; all hook code must be
   re-validated on that stack (transformers 5 is a major version change from what the previous tests ran on).
   **Stage 1B re-verification:** 0.33.0 pins `torch==2.14.0` in PyPI `requires_dist`, in `requirements/cuda.txt` and in
   the build `pyproject.toml` at tag `v0.33.0` (commit `4ba787ec9959e566d3b587a796dff07673324da5`). vLLM publishes only
   manylinux wheels, so it is a RunPod-only dependency; the Windows CPU development environment stays torch-free.
   Future cross-backend tests: vLLM-generated ids replayed through HF reproduce the same sequence; HF replay
   logits/activations agree across batch size 1 runs; steering hooks give alpha=0 identity and an exact delta on
   torch 2.14 + transformers 5.x; tokenizer ids identical between vLLM and HF for the pinned revision.
2. **Python version.** numpy 2.5.x, scipy 1.18.x and zarr 3.4.x require Python >= 3.12; torch 2.14/2.15,
   scikit-learn 1.9 and transformers 5.x require >= 3.11. Core `selfcorr` supports 3.11+, but the GPU image should
   use **Python 3.12**.
3. **Version recency.** Several latest releases are under two weeks old on the audit date (optuna 5.1.0, accelerate
   1.16.0, vllm 0.34.0, transformers 5.24.x, huggingface_hub 2.5.0). The candidate pins avoid them.
4. **Math-Verify release ambiguity.** PyPI's latest is 0.9.0 (2026-01-10) and matches GitHub HEAD's `pyproject.toml`,
   but a git tag `1.0.0` exists at `5dd58dbce0d3` with no PyPI release. Pin the PyPI version.

## Stage 2 dependency findings (installed and tested)

| Package | Version | License | Finding |
|---|---|---|---|
| huggingface_hub | 2.4.0 | Apache-2.0 | `HfFileSystem.open(..., cache_type="none")` issues exact range requests; metering wraps `file.cache.fetcher` (patching `_fetch_range` afterwards has no effect). `block_size=0` yields an unseekable stream (unusable for Parquet). Errors: `GatedRepoError` needs a real `httpx2.Response`. Pulls httpx2, hf-xet; no ML frameworks. |
| pyarrow | 26.0.1 | Apache-2.0 | Footer read = 64 KiB; column-projected row-group reads fetch only the selected column chunks (DeepMath: 184 KB for question+answer of 1,000 rows vs 20.9 MB for all columns). |
| math-verify | 0.9.0 | Apache-2.0 | Default `fallback_mode="first_match"` returns the raw string for malformed input; use `no_fallback`. Parses integers, fractions, decimals, sets, tuples, matrices, ceilings, units and thousands separators; `(b^3/4, b)` parses as an open *interval*; `\left(\frac{b^3}{4}, b\right)`, `\mathbb{C}(t)` and `\text{ML}\perp\text{NK}` do not parse. Built-in timeout unusable on Windows at scale; a persistent worker process is used instead. |
| reasoning-gym | 0.1.25 | Apache-2.0 | Imports every task family eagerly; `logic` imports `pycosat`, and `pycosat==0.6.6` is published only as source (no wheels), so installation fails on Windows without a C compiler. Package `__version__` reads `0.1.19`. API used: `create_dataset(name, size=, seed=, **config)`, entries `{question, answer, metadata}`, `dataset.score_answer(answer, entry)`. |
| evalplus | 0.3.1 | Apache-2.0 | **Not installed**: hard-requires transformers, openai, anthropic, google-generativeai. Its loader URL (`evalplus/data/utils.py:22`) is used for a bounded parity check instead. |
| datasets | (not installed) | Apache-2.0 | Not needed; streaming row limits do not bound bytes, and Parquet access through pyarrow gives exact byte planning. |

## Per-component details

### Math-Verify (huggingface/Math-Verify)

1. **Responsibility:** decide whether an extracted final answer is mathematically equivalent to the reference.
   It contributes only the final-answer field of an annotation; it never decides self-correction.
2. **Relevant API:** `math_verify.parse(text, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])`
   (`src/math_verify/parser.py`), `math_verify.verify(gold, target, float_rounding=6, numeric_precision=15,
   strict=True, allow_set_relation_comp=False, timeout_seconds=5, raise_on_error=False)`
   (`src/math_verify/grader.py:755`). `verify` is **asymmetric**: gold first.
3. **License:** Apache-2.0. Dependency only; no copying.
4. **Pin:** `math-verify==0.9.0`, which pins `latex2sympy2_extended==1.11.0` (which brings SymPy).
5. **Mode:** dependency.
6. **Modifications/wrapping:** the timeout uses `signal.alarm` on POSIX (main thread only; raises in threaded code)
   and a multiprocessing fallback on Windows that its docstring calls a "huge performance penalty"
   (`src/math_verify/utils.py`). Run it in worker processes with `timeout_seconds=None` and enforce timeouts in the
   pool; record `verifier_version`.
7. **Limitations:** proofs and free-form answers are out of scope; some Omni-MATH answers (sets, expressions with
   conditions) may be judged wrong or unparsable; MCQ letters need normalization.
8. **Validation tests:** a per-dataset answer-format corpus (equivalent pairs, non-equivalent pairs, malformed
   boxes) including the previous repository's false-positive cases (`\boxed{1/2}` vs 2, `\boxed{.2}`,
   `\boxed{2\times10^2}`); agreement vs a hand-labelled sample per discovery dataset; timeout behaviour.

### datatrove (huggingface/datatrove)

1. **Responsibility:** exact and near-duplicate detection within and across all registered sources; n-gram
   decontamination against protected sets.
2. **Relevant files:** `src/datatrove/pipeline/dedup/minhash.py` (`MinhashConfig` defaults: 5-grams, 14 buckets x 8
   hashes, seed 1; `MinhashDedupSignature`, `MinhashDedupBuckets`, `MinhashDedupCluster`, `MinhashDedupFilter`),
   `exact_dedup.py`, `sentence_dedup.py`, `src/datatrove/pipeline/decont/n_grams.py` (`NGramsDecontIndexer` indexes
   reference sets, `NGramsDecontFilter` removes matches: the natural fit for protected precedence).
3. **License:** Apache-2.0. HEAD `13700b8a016cc8b03b2f8326c8409b435660c2a8`; latest release v0.10.1 (PyPI 2026-09-30).
4. **Pin:** `datatrove>=0.10.1,<0.11`.
5. **Mode:** dependency. Its pipeline is document-oriented: problem records must be wrapped as `Document`s with ids.
6. **Modifications:** an adapter from `ProblemRecord` to datatrove documents and back; cluster output mapped to
   `duplicate_group_id`; math-aware text normalization (LaTeX whitespace, `\dfrac` vs `\frac`) decided in D-008.
7. **Limitations:** MinHash on short problems is noisy; thresholds are OPEN; it cannot find paraphrases.
8. **Validation tests:** planted exact/near duplicates across two toy sources; protected-precedence (the discovery
   side is always the one removed); deterministic cluster ids across runs.
9. **Stage 3 status (2026-11-28): USED as the default MinHash backend** (dependency, not vendored; Apache-2.0
   license retained in the installed distribution; no NOTICE file upstream).
   - **Pins:** `datatrove==0.10.1`, plus `regex` and `tokenizers`. The `datatrove.pipeline.dedup` package
     imports both; they come from its heavy `processing` extra, which is otherwise not installed.
   - **Steps:** `selfcorr.dedup.minhash.datatrove_candidates` runs the unmodified `MinhashDedupSignature` and
     `MinhashDedupBuckets` steps directly, in order, without the executor. Signatures and buckets are written to
     `*.partial` directories and renamed on completion, so an interrupted stage is redone and a finished one reused.
   - **Settings changed for mathematics:**
     - `TextNormConfig(norm_numbers=False, remove_punctuation=False, norm_unicode_diacritics=False)`: the defaults
       map every number to `0` and delete `+ - = ^`.
     - A `WordTokenizer` subclass for words, numbers and symbols replaces the spaCy English tokenizer.
     - 3-grams instead of 5: short problems would otherwise have no shingles.
     - `sha1` hashing instead of `xxhash`, to avoid another dependency.
   - **Output handling:** `.dups` files list only consecutive equal signatures per bucket, so each colliding group
     is expanded to all pairs (capped at 200 members).
   - **Not used:** `MinhashDedupCluster` and `MinhashDedupFilter`. Candidates go to the equivalence judge instead of
     being removed directly.
   - **Native backend** (char-5, 128 permutations, 32 × 4, estimated-Jaccard check): kept for comparison.
   - **Comparison:** `docs/DEDUP_RETRIEVAL_EVALUATION.md`.

### llm-decontaminator (lm-sys/llm-decontaminator)

1. **Responsibility:** find *rephrased* overlaps (e.g. a discovery problem that restates a MathArena problem).
2. **Relevant files:** `vector_db.py` (sentence-transformers embeddings, top-k nearest neighbours), `llm_detect.py`
   (`detect_contamination`: an OpenAI chat model, default `gpt-4`, judges each candidate pair), `main.py`.
3. **License:** Apache-2.0. HEAD `931834aa0990d9558a06c5d34daf4ad3852a72ae`; last push 2023-12-20 (unmaintained).
4. **Pin:** commit above, for reference.
5. **Mode:** adapt / re-implement. The design (embedding retrieval, then an LLM judge on top-k pairs) is reusable; the
   OpenAI dependency is not (external API, cost, data leaving the pod).
6. **Modifications:** replace the judge with the locally served Qwen3-32B (or a smaller judge), BGE-M3 embeddings
   with FAISS for retrieval; record judge provenance like annotations.
7. **Limitations:** old OpenAI client API; prompt tuned for GPT-4; no math-specific instructions.
8. **Validation tests:** recall on a planted paraphrase set; precision on near-miss pairs; human spot-check.

### BGE-M3 and FAISS

* **Responsibility:** dense embeddings for semantic near-duplicate retrieval (D-008).
* **Pins:** `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181` (MIT card); `faiss-cpu` 1.16.x (MIT). The
  `FlagEmbedding` package (1.4.2) has no license field on PyPI: verify before use, or load BGE-M3 through
  `transformers`/`sentence-transformers` instead.
* **Validation:** embedding determinism on CPU vs GPU; recall of planted paraphrases; threshold calibration on a
  hand-labelled pair set.

### aiejvn/test-time-reasoning (TTR)

1. **Responsibility:** source of the residual-stream capture and edit hooks, steering/ablation edits and pooled
   extraction, already adapted and tested in the previous repository.
2. **Relevant files at the pinned commit:** `src/sae_env.py` (`load_gemma`, `decoder_layers`, `capture_resid_post`,
   `stack`, `_prompt_ids`, `_pad_left`, `generate`), `src/reasoning_env.py` (`extract_activations`, `intervene`,
   `_unit`, `steer`, `ablate`, `random_direction`, GSM8K prompt/grading helpers), `linear_probe/probe.py`
   (`make_probe`, `cross_validated_auroc`, `probe_direction`), `linear_probe/intervene.py` (`median_token_norm`,
   `flips`), `linear_probe/self_correction_events.py`.
3. **License:** MIT, Copyright (c) 2026 aiejvn, verified in `LICENSE` at `269cdeb`. Attribution: keep the copyright
   and permission notice in every vendored file and in `THIRD_PARTY_NOTICES.md`.
4. **Pin verification:** `269cdeb34d5c0d5b0dd606fad80c5edf71737466` exists (2026-11-21 08:30 UTC, "more updates") and
   is reachable **only from branch `demo/11-20`**, whose HEAD is now `c4da34ed66f1332be9fbaec3aab82adc7bc10bf9`. The
   default branch `main` (HEAD `86341acc5f83`, 2026-09-01) does not contain it. Risk: a force-push or branch deletion
   could make the commit unreachable. Mitigation: vendor the few functions with provenance headers (do not depend on
   the repository at install time) and keep an archived copy of the pinned tree.
5. **Mode:** vendor small functions, preferably from the previous repository's adapted versions (which already fixed
   several defects, see `docs/PREVIOUS_REPOSITORY_AUDIT.md`).
6. **Modifications already identified:** layer-index validation; tuple/tensor output handling; per-row masks aligned
   to original sample order; position-aware "generated only" editing; explicit attention backend.
7. **Limitations:** TTR's probes target final-answer correctness; its event labeller found 0 genuine corrections in
   1,651 marker events. **None of its probes or directions is a self-correction result.** Its `coding_eval/` was
   merged from an unlicensed repository and must not be vendored.
8. **Validation tests:** the previous repository's CPU tests (layer indexing, alpha=0 identity, exact alpha*u shift,
   ablation, hook cleanup, left-padding extraction) re-run on tiny random Llama models on the new torch/transformers
   stack, plus 32-layer traversal.

### scikit-learn

* **Responsibility:** per-layer logistic-regression probes, standardization, grouped splitting/CV, metrics.
* **APIs:** `LogisticRegression`, `StandardScaler` (fit on train only), `StratifiedGroupKFold` /
  `GroupShuffleSplit` (groups = duplicate groups), `roc_auc_score`, `average_precision_score`.
* **License:** BSD-3-Clause. Latest 1.9.1 (2026-09-10, Python >= 3.11). Pin `>=1.8,<2`.
* **Validation:** probe recovers a planted direction in synthetic activations; grouped CV never splits a group;
  raw-space direction conversion (`w / scale`) matches the standardized decision function.

### CAA (nrimsky/CAA)

1. **Responsibility:** reference implementation of Contrastive Activation Addition.
2. **Relevant files:** `generate_vectors.py` (`generate_save_vectors_for_behavior`: per layer, mean over pairs of
   `pos - neg` activations at token position -2, the A/B answer letter), `llama_wrapper.py` (`BlockOutputWrapper`
   adds the vector to `output[0]` from a position onward via `utils/helpers.add_vector_from_position`),
   `normalize_vectors.py` (rescales vectors of all behaviours to their mean norm per layer).
3. **License:** MIT, Copyright (c) 2024 Nina Rimsky. HEAD `5dabbbd9a0bca5f25e174501e959de378806aa48` (2024-05-23).
4. **Mode:** re-implement (difference of means is a few lines) and cite. Do not vendor.
5. **Incompatibilities:** pinned to `transformers==4.33.2` / `torch==2.0.1`; `BlockOutputWrapper` assumes tuple layer
   outputs (newer transformers return tensors, which would make `output[0]` silently select batch item 0); built for
   Llama-2 A/B prompts, not long reasoning traces. On Windows the repository does not even check out fully (result
   file names exceed the path limit); only code files are needed.
6. **Validation:** our mean-difference equals a brute-force computation on synthetic data; steering adds exactly
   `alpha * v` from the intended position.

### Optuna

* **Responsibility:** search steering settings (layer, coefficient, timing) on **development** data only (D-018).
* **APIs:** `optuna.create_study(direction=..., sampler=TPESampler(seed=...), storage=...)`, journal or RDB storage
  for resumable studies on the network volume.
* **License:** MIT. Latest 5.1.0 (2026-11-16, too recent); pin `>=5.0,<6`.
* **Validation:** a study on a synthetic objective is reproducible under a fixed seed; resuming continues trials;
  the objective cannot access test partitions (guard in code, tested).

### EvalPlus

* **Responsibility:** HumanEval+ grading of generated code.
* **APIs:** `evalplus.evaluate` (base + plus tests), `evalplus.sanitize.sanitize`; data version v0.1.10.
* **License:** Apache-2.0. Release v0.3.1 = tag commit `e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2` (2024-10-20); HEAD
  `26d6d00bb1fd` (2025-10-02).
* **Mode:** install only inside an isolated, network-less sandbox image; never in the research environment (D-017).
  Its resource limits are Unix-only.
* **Validation:** known pass/fail fixture solutions; prompt parity between the HF port and EvalPlus data.

### Reasoning Gym

* **Responsibility:** procedural discovery questions with reproducible (generator, config, seed).
* **License:** Apache-2.0. `reasoning-gym==0.1.25` (tag `21e6d2a9a581b3e11aafe711abfd37402f8482d5`); `main` has moved
  since (`5aea50d292a6`).
* **Validation:** same seed and config reproduce identical items; each task's scorer accepts its own reference
  answer and rejects perturbed ones.

### PyTorch, Transformers, vLLM, Datasets, Hub

* **PyTorch** (BSD-3-Clause): hooks on decoder layers; `torch==2.14.0` forced by vLLM. CUDA wheel from the PyTorch
  index on the pod. Validate bf16 SDPA determinism at batch size 1.
* **Transformers** (Apache-2.0): `AutoModelForCausalLM`/`AutoTokenizer` with explicit `revision`, explicit
  `attn_implementation`, explicit `max_length` (never default truncation, see tokenizer `model_max_length` 16,384).
  Known pitfall (previous repo): `output_hidden_states` does not reflect forward-hook edits.
* **vLLM** (Apache-2.0): fast sampling with per-request seeds; returns token ids, which are stored verbatim (D-033).
  Generation-time numerics differ from HF replay; activations are always extracted by HF replay of the stored ids.
* **Datasets / huggingface_hub** (Apache-2.0): `load_dataset(repo, config, split=..., revision=<sha>)`,
  `hf_hub_download(..., revision=<sha>)` for single files (DeepScaleR CSV), private archive repos. huggingface_hub
  2.5.0 was released on the audit date; stay below it until validated.

### NumPy, SciPy, Matplotlib, SymPy, Zarr

* NumPy/SciPy (BSD): arrays, paired tests and bootstrap statistics (policy OPEN, D-026). Python >= 3.12 for current
  releases.
* Matplotlib: figures (stage 9).
* SymPy: indirect, through Math-Verify.
* Zarr (MIT, 3.x requires Python >= 3.12) or NumPy memmap for BF16 activations; choice OPEN (D-041). Validation:
  BF16 round trip is bit-exact; chunk checksums match `ActivationRecord.checksum_sha256`.

## Repositories not to copy from

No license, so default copyright applies (from the previous repository's audit, not re-verified here except where
noted): `kortukov/future_probes`, `Trustworthy-ML-Lab/ReflCtrl`, `Joe-Occhipinti/unfaithfulness_steering`,
`jacobpowerr/qmind-coding-eval`. Newly found in this audit: the Omni-MATH and LEMMA GitHub repositories have no
license file (their HF datasets carry licenses).
