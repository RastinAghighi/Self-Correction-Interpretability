# Previous Repository Audit: RastinAghighi/Self-Correction-Steering

Audit date: 2026-11-26. Read-only clone into a scratch directory outside this repository. The previous repository
was not modified. **None of its code or tests was executed** in this audit (no Python interpreter on the machine);
statements about its behaviour come from reading its source and tests.

## Repository state

* One commit: `4e7238cbe357998afc072b0e1553ecaae476aa89` on `main` ("Build and validate core self-correction
  experiment infrastructure").
* Package `scsteer` (src layout, MIT), 13 modules (~1,900 lines), 10 test modules (112 tests according to its
  reports), configs (`revisions.json`, `smoke.json`, `splits/gsm8k.json`, `splits/humanevalplus.json`), one GPU
  smoke-test driver, five reports.
* Pins in its `pyproject.toml`: `torch==2.15.0`, `transformers==4.57.6`, `accelerate==1.15.0`, `datasets==4.8.5`,
  `requires-python >=3.10` (its own independent audit noted torch 2.15.0 needs Python >= 3.11; the floor was never
  raised, confirmed in code).

## What the reports claim versus what the code shows

| Report claim | Code inspection | Verdict for reuse |
|---|---|---|
| Residual-stream (resid_post) capture = decoder-layer output, zero-based; capture equals HF `hidden_states[L+1]`; HF `hidden_states` does not show hook edits (Step 1, test failure 1). | `hooks.capture_resid_post` registers forward hooks on `model.model.layers[L]`, handles tuple or tensor outputs (`_hidden`). The `hidden_states` pitfall is documented in the module docstring and pinned by a test. | **Reuse** (adapt to the new torch/transformers stack, re-test). |
| GSM8K grading: last `\boxed{}` after the last `</think>`; unfinished reasoning is wrong; TTR's parser false positives (`\boxed{1/2}` read as 2) fixed with a strict scalar grammar (Release fix, defect 4). | `benchmarks/gsm8k.py` contains `parse_scalar`, `_fallback_answer` and exact `Fraction` comparison; TTR's `_to_num` kept only for reference. | **Reuse as a cross-check** for GSM8K. Final-answer equivalence in this project is Math-Verify (D-031); the strict grader's false-positive tests become Math-Verify validation cases. |
| Tiny CPU Llama tests (4 layers, d=32, offline word-level tokenizer, DeepSeek-like chat template). | `tests/tiny.py` builds `LlamaForCausalLM` from `LlamaConfig` and a `tokenizers` WordLevel tokenizer in memory. | **Reuse** in roadmap stage 3 (resize to hidden 64; add the 32-layer variant). |
| Exact chat-template suffix validation (`<think>\n`) is part of the smoke gate. | `envcheck.check_think_tokens` checks text-level and token-level suffix equality; `validate_smoke_config` requires the field. | **Reuse** in the stage 11 GPU smoke test. This audit independently confirmed the pinned template ends with `<｜Assistant｜><think>\n`. |
| Model/tokenizer revision provenance; requested vs resolved revision recorded. | `meta.py`: `model_metadata`, `tokenizer_resolved_revision` (from the Hub-cache snapshot path), `validate_retained_metadata`. | **Reuse the checks**; this repo's `RunManifest`/`RecordProvenance` already require pinned revisions and clean Git for scientific records. Port the resolved-revision check in stage 11. |
| Per-row steering mask alignment fixed (`row_order`). | `generation.generate` wraps each batch in `with row_order(idx, len(pids))`; `PositionMask` values are looked up by original sample index. | **Reuse** with its regression tests. |
| Clean Git state enforced for retained results (exit 2 otherwise). | `meta.retention_preflight`. | **Concept reused** (manifest validator: scientific runs need a clean committed checkout). |
| Coding evaluation export and validation (EvalPlus manifest + samples). | `evalplus_export.py` builds and validates manifests; the grader block is written but **not required** by `validate_export` (its audit finding F7, still open). The Docker runner it targets (`coding_eval/`) is not in the repo and has unclear licensing. | **Adapt** (require grader/data-version fields) in stage 9; write an independently licensed sandbox runner. |
| Step-boundary tokenizer compatibility checks (`\n\n` tokens; delimiters split across tokens reported). | `steps.py`: `step_boundary_token_ids`, `verify_step_boundaries`, `boundary_positions`. | **Reuse** in stage 7 if step-boundary steering is chosen (D-024), after the real-tokenizer check. |

## Defects still open in the previous code (confirmed by reading the source)

| ID (its audit) | Defect | Where | Required before reuse |
|---|---|---|---|
| F3 | Legacy `positions="generated"` edits any forward with sequence length 1, including a single-token prefill. | `hooks.py:106` (`positions == "generated" and h.shape[1] != 1`) | Drop the legacy mode; use position-aware masks only. |
| F4 | `continue_from` converts token ids with `int()` before validation, so `[5.9]` silently becomes `[5]`. | `generation.py` (`[int(t) for t in prompt_ids]`) | Validate integral, non-bool ids first (this repo's `TokenId` is strict). |
| F7 | `validate_export` does not require grader provenance. | `evalplus_export.py` | Require it. |
| F8 | `requires-python >=3.10` while torch 2.15 needs 3.11. | `pyproject.toml:11` | n/a here (this repo: 3.11+, GPU image 3.12). |
| F9 | A forward that raises inside an open masked intervention leaves a stale token context until the next forward. | `hooks.py` `_TokenContext.post_hook` runs only on success | Use always-called cleanup and test recovery. |
| — | `direction_sha256` calls `.numpy()` on the direction; fails for CUDA tensors. | `hooks.py:380` | Move to CPU before hashing. |
| — | 31-bit rollout seeds (`rollout_seed`) permit collisions across many rollouts. | `generation.py:77-80` | Use 63-bit seeds or check uniqueness per run. |

## Components: reuse, modify or discard

| Component | Decision | Reason |
|---|---|---|
| `hooks.py` (capture, intervene, steer, ablate, `PositionMask`, `row_order`) | **Reuse with modifications** (stage 5/7) | Core functionality tested on CPU; fix F3, F9, CUDA hashing; re-validate on transformers 5.x. |
| `activations.extract_at_positions` | **Reuse** (stage 5) | Truncates each sequence to its last requested position, explicit `position_ids`, left-pad offsets; returns fp32 CPU. Store BF16 per D-041 instead. |
| `generation.generate` / `continue_from` | **Reuse with modifications** (stage 3 tests and HF replay) | Discovery generation uses vLLM; HF generation stays for tiny-model tests and controlled continuations. Fix F4 and seed width. |
| `model.load_model` | **Reuse with modifications** | Revision pinning, explicit attention backend, refuses silent CPU fallback. Remove the module constant `LAYERS = [4, 19, 29, 30]` (chosen for correctness probes). |
| `controls.py` (norm-matched multi-seed random directions, `median_token_norm`, `assert_matched`) | **Reuse** (stage 7) | Matches the causal-control design. |
| `envcheck.py`, `experiments/00_env_check.py` | **Reuse** (stage 11) | GPU smoke checks: think tokens, suffix, greedy determinism, alpha=0 identity, extraction tolerance. |
| `benchmarks/gsm8k.py` | **Reuse as cross-check** | See above. |
| `benchmarks/humanevalplus.py`, `evalplus_export.py` | **Adapt** (stage 9) | Exporter useful; grading must be sandboxed (D-017). |
| `steps.py` | **Reuse later** (stage 7, conditional) | Only if step-boundary steering is adopted. |
| `meta.py` | **Port selectively** | Resolved tokenizer revision, library versions. |
| `splits.py`, `configs/splits/*.json` | **Discard** | Splits by GSM8K row index (`gsm8k/<split>/<row>`), not by content-level duplicate groups; GSM8K is a steering benchmark here, and its partition is OPEN (D-025). |
| `configs/revisions.json` | **Values reused, re-verified** | Model `6a6f4aa4...`, GSM8K `740312ad...`, HumanEval+ `d32357cf...` all re-resolved on 2026-11-26. |
| `tests/tiny.py` and the CPU test patterns | **Reuse** (stage 3) | Real transformer implementation, no downloads. |
| Any probe or direction from the previous project or from TTR | **Discard as self-correction evidence** (D-046) | They predict **final-answer correctness**, not self-correction. TTR's own event labeller found 0 genuine corrections in 1,651 marker events. They may be rebuilt only as *controls* in the new activation space. |
| Historical test counts and results | **Not imported** | "112 tests pass" and other numbers describe that repository at that commit. They are not evidence that this repository works. |

## Exact provenance of reusable files (Stage 1B, re-verified 2026-11-26)

Two different revisions are involved and must not be confused:

* **Upstream:** `aiejvn/test-time-reasoning` commit `269cdeb34d5c0d5b0dd606fad80c5edf71737466` (2026-11-21, MIT,
  Copyright (c) 2026 aiejvn, verified in `LICENSE` at that commit). Reachable only from branch `demo/11-20` (head now
  `c4da34ed66f1332be9fbaec3aab82adc7bc10bf9`); **not** an ancestor of `main` (`86341acc5f83`).
* **Integration repository:** `RastinAghighi/Self-Correction-Steering` commit `4e7238cbe357998afc072b0e1553ecaae476aa89`
  (only commit; only branch `main`). Its files are *adaptations* of the upstream functions plus new code, each with
  a provenance header naming `269cdeb`.

| Reusable file (integration repo @ `4e7238c`) | Git blob | Derived from (upstream @ `269cdeb`, blob) |
|---|---|---|
| `src/scsteer/hooks.py` | `54591c0da525` | `src/sae_env.py` (`c74fe6b8985b`), `src/reasoning_env.py` (`bd5d3d3c30a7`) + new masked-steering code |
| `src/scsteer/activations.py` | `1143c7a5d2de` | `src/reasoning_env.py` `extract_activations` |
| `src/scsteer/generation.py` | `47b20536ef4e` | `src/sae_env.py` `_prompt_ids`, `_pad_left`, `generate` + new `continue_from` |
| `src/scsteer/model.py` | `0e36ce076901` | `src/sae_env.py` `load_gemma`, `decoder_layers` |
| `src/scsteer/controls.py` | `f4c3ce2f10d1` | `linear_probe/intervene.py` (`ad03c3779461`) `median_token_norm` + new code |
| `src/scsteer/benchmarks/gsm8k.py` | `e4072c706882` | `src/reasoning_env.py` grading helpers (numeric parser replaced) |
| `src/scsteer/benchmarks/humanevalplus.py` | `e2ed306caa55` | `src/reasoning_env.py` `PROMPTS["humanevalplus"]`, `extract_code` |
| `src/scsteer/envcheck.py`, `meta.py`, `steps.py`, `evalplus_export.py` | `2563c936daeb`, `b01c79dd063e`, `282fe3d60a33`, `6e5eb3f7d8ff` | new code (no upstream) |
| `tests/tiny.py`, `experiments/00_env_check.py` | `97582144e0d1`, `dd673e85943c` | new code |

When vendoring (roadmap stage 5), cite both revisions in each file header, reproduce the aiejvn MIT notice, and
choose this repository's license first (D-030). Nothing has been copied into this repository yet.

## Scientific design carried forward (as inputs, not decisions)

The previous audit proposed controlled error injection with K resampled continuations to obtain labels. This
project instead targets **spontaneous** (natural, unforced) self-correction labelled by an LLM judge (D-011, D-036).
Error injection may still be useful later as a validation or control set; that is not decided here.
