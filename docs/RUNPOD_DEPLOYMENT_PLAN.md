# RunPod Deployment Plan

For technical validation (TV-1) use one H200, `docs/TV_1_DEPLOYMENT_GUIDE.md` and `docs/TV_RESEARCHER_QUICK_START.md`; the H100 figures below are for later stages. Its scheduled shutdown
lies at most 2,400 s after the start of an unused allocation (TV-1-P5): 2,700 s less the 300 s planned for a supervised shutdown, which nobody guarantees. The model is brought onto a persistent
volume before the H200 is rented. That volume, if several phases use it, is paid from an allowance of 10 USD inside the 150 USD.

Status: plan only. No GPU resources were rented or started in Stage 1.

## Storage architecture (D-040)

| Location | Holds | Notes |
|---|---|---|
| GitHub (`RastinAghighi/Self-Correction-Interpretability`) | code, configs, docs, tests | never data, weights, activations or secrets (`.gitignore`, hygiene tests) |
| RunPod network volume (mount path set by the user) | Hugging Face cache (`HF_HOME`), downloaded datasets, active activations, run outputs, checkpoints | `SELFCORR_ARTIFACT_ROOT` points here; the full profile refuses the default root |
| Private Hugging Face repos (or equivalent, set by the user) | archived traces, labels, selected activations, classifiers, directions, results | push only after checksum verification; nothing is deleted locally before a verified backup (D-039) |

No path is hard-coded. Configure per pod:

```bash
export SELFCORR_ARTIFACT_ROOT=/<volume>/selfcorr-artifacts
export HF_HOME=/<volume>/hf-cache
export HF_TOKEN=...           # via RunPod secrets, never in files
```

## Hardware budget (H100 80GB)

| Item | Estimate | Source |
|---|---|---|
| Subject model weights, BF16 | ~16 GB (8.03B parameters x 2 bytes) | Hub safetensors parameter count |
| Judge weights, BF16 | ~65.5 GB (32.76B x 2 bytes) | Hub safetensors parameter count |
| Co-residence of both in BF16 | **does not fit** with KV cache on one 80 GB GPU | arithmetic |
| One BF16 activation vector | 8 KB (4096 x 2 bytes) | architecture |
| All 32 layers, one position | 256 KB | arithmetic |
| 20,000 selected traces x 32 layers x 1 position | ~5.2 GB per experiment; ~37 GB for seven | arithmetic; positions per trace are OPEN (D-021), so multiply by positions |

Consequences: generation (subject) and annotation (judge) run as separate jobs or on separate GPUs; the judge may need
quantization or a second GPU, which changes nothing in the contracts but must be recorded in judge provenance.

## Image and environment

* Python 3.12 (numpy 2.5 / scipy 1.18 / zarr 3.4 require it).
* CUDA build of `torch==2.14.0` (vLLM 0.33.0 pins it), `vllm==0.33.0`, `transformers>=5.16.1,<5.21`.
* `pip install -e ".[data,gpu,generation,annotation,probing,storage]"`; then freeze the resolved environment into a
  lock file committed to the repository before any scientific run.
* EvalPlus only in a separate network-less sandbox image (D-017).

## Job model

* Shared GPU queue (stage 11): one job = (experiment slot, stage, shard). Jobs write checkpoints under
  `scientific/<slot>/runs/<run id>/checkpoints/` and are resumable (`--resume`).
* Every job writes a `RunManifest` before work starts and updates its status; scientific runs require a clean,
  committed checkout (enforced by the manifest contract).
* DTMs submit through the CLI only: `python -m selfcorr.run --dataset <id> --mode pilot --authorize-pilot` or
  `--mode full --authorize-full <slot id>`.

## Context limits (verified in Stage 1B)

* Subject: 131,072 positions (llama3 RoPE, factor 8). Serve with `max_model_len >= max_prompt_tokens +
  max_new_tokens` (36,864 with the current budgets). The DeepSeek card's example `--max-model-len 32768` is too small
  for a 32,768-token generation cap because the limit counts the prompt too. The tokenizer's `model_max_length: 16384`
  is only a tokenizer default; never truncate with it.
* Judge: Qwen3-32B has 40,960 positions natively (Qwen reserves 32,768 for output and 8,192 for the prompt); 131,072
  only with static YaRN (factor 4). The `annotation_context` gate refuses pilot/full until D-055 is decided.

## Smoke test sequence (roadmap stage 11)

1. Clean checkout at a tagged commit; `selfcorr validate`; `scripts/verify_upstream_pins.py`.
2. Tokenizer: `<think>`/`</think>` token ids and decode survival; exact chat suffix at text and token level.
3. Greedy determinism at batch size 1; alpha=0 identity in BF16/SDPA; known non-zero steering delta.
4. Exact-token replay: vLLM-generated ids replayed through HF; per-layer extraction tolerance.
5. Throughput and truncation rate on a handful of problems per discovery dataset, to size the pilot budget.

## Open items for the user

* Network volume mount path and size; archive repository names and access.
* Budgets for the pilot and full profiles (`max_wall_clock_hours`, `max_gpu_hours`, `max_storage_gb`).
* HF token with Big-Math-RL-Verified terms accepted.
