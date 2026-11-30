# Stage 4 report: lightweight models and reasoning generation

Date: 2026-11-28. Offline suite: **468 passed, 1 skipped, 15 deselected** (Windows 11, Python 3.12.10, CPU, extras
`test,data,verify,dedup,models`). Nothing is committed. No research weights were downloaded, and no GPU or vLLM
execution took place.

**Verdict: CONDITIONAL GO.** Tiny-model infrastructure, the HF backend, trace preservation and collection with
resume and recovery work and are tested with real PyTorch and Transformers. The vLLM backend is tested only
against an API contract stub. Real research generation is blocked by the conditions listed under Remaining
blockers.

## Upstream components used

| Component | Use |
|---|---|
| `transformers.LlamaConfig` / `LlamaForCausalLM` (5.20.2) | Tiny 4- and 32-layer models. The real HF Llama implementation, randomly initialized under a fixed seed with `torch.random.fork_rng`. |
| `transformers` `generate`, `GenerationConfig`, `apply_chat_template`, `PreTrainedTokenizerFast` (= `TokenizersBackend` in 5.x) | HF generation backend and prompt rendering; the research tokenizer is loaded with the generic `PreTrainedTokenizerFast.from_pretrained` on its `tokenizer.json`, not `AutoTokenizer` (see *Tokenizer-loading correction*). |
| `tokenizers.Tokenizer.from_file` | Independent reference for research-tokenizer parity. |
| `huggingface_hub.snapshot_download` (`allow_patterns`) | Tokenizer files only (`tokenizer.json`, `tokenizer_config.json`). |
| `tokenizers` (`BPE`, `ByteLevel`, `AddedToken`) | In-memory tiny tokenizer: byte-level, exact round trip, DeepSeek special-token strings. |
| `torch` 2.14.0 | Forward passes, sampling RNG (63-bit `torch.manual_seed`), hooks. |
| vLLM v0.33.0 `LLM`, `SamplingParams`, `inputs.TokensPrompt`, `RequestOutput`/`CompletionOutput` | vLLM backend. Field names and semantics were read from the tag's sources (`sampling_params.py`, `outputs.py`, `entrypoints/llm.py`, `inputs/__init__.py`): `top_k=0` disables top-k; `seed` is per request; `stop_reason=None` with `finish_reason="stop"` means EOS. |
| Previous repository `RastinAghighi/Self-Correction-Steering @ 4e7238c` (re-cloned read-only) | **Reimplemented, not copied**, because D-030 (this repository's license) is OPEN and the register forbids vendoring until it is decided. The fixes carried over are below. |

Fixes carried over from the previous repository:

- **Fully explicit `GenerationConfig`.** The previous code relied on `use_model_defaults=False`, which
  transformers 5.x removed. In 5.x only `None` fields are filled from the Hub config, so the backend computes the
  merged config, records it, and refuses to run if a requested value would change.
- **Template check.** The `check_think_tokens` checks: suffix exact at text and token level, suffix once,
  `<think>`/`</think>` single tokens that survive `skip_special_tokens`, BOS exactly once.
- **Batching.** Left padding, with the `row_order` idea turned into `BatchLayout` (rows map to request ids and
  padding offsets).
- **Prompt integrity.** Prompt-prefix preservation is asserted, and token-id validation is strict (finding F4).
- **Seeds.** 63-bit seeds instead of 31-bit.
- **Not carried over: cutting before EOS.** Traces keep the generated EOS token, because it is part of the
  replayable sequence.

## Dependency changes

- **New `models` extra** (tested CPU set): `torch==2.14.0`, `transformers==5.20.2`. Both are ≥ 2 weeks old and
  satisfy vLLM 0.33.0's `torch==2.14.0`, `transformers>=5.16.1,<5.21`. Pulled in: `safetensors 0.8.0`, `jinja2`,
  `networkx`, `typer`, `rich` and others.
  - Exact pins are in `constraints/cpu-test.txt`; the full lock is in `constraints/models-test.lock.txt`.
- **`gpu` extra:** transformers is pinned to `5.20.2` and `safetensors>=0.8`. `generation` stays at `vllm==0.33.0`.
- **The minimal CPU environment is unchanged.** The `cpu-tests` job still fails if torch, transformers, vllm or
  datasets are installed; all Stage 4 tests skip there.
- **New CI job `models`** (Ubuntu and Windows). It installs CPU torch from the PyTorch CPU index on Linux, runs
  `selfcorr generate smoke` and the full suite, and checks that vLLM is absent.
- **Local machine:** torch on Windows needs the Microsoft VC++ 2015-2022 runtime. The user installed it.
- **Only bounded download:** the pinned DeepSeek tokenizer files (`tokenizer.json`, `tokenizer_config.json` at
  `6a6f4aa4`), to a scratch HF cache.

## Generation functionality

- **Interfaces:** `GenerationRequest` (trace id, exact prompt ids, `SamplingParams`, seed) and `GenerationResult`
  (ids, text, termination, EOS flag, raw stop reason, effective seed/scope/sampling, runtime, error), behind three
  backends:
  - `HFTransformersBackend`: real `generate`, batched with left padding, explicit configuration, prefix check, an
    intervention seam, and error capture.
  - `VLLMBackend`: `LLM` with `revision`, `tokenizer_revision`, `max_model_len`, `seed` and `dtype`; one
    `SamplingParams` per request with its own seed; `TokensPrompt` (no re-tokenization); EOS, length or stop
    mapping; prompt-id cross-check; refuses interventions.
  - `ScriptedBackend`: synthetic fixtures only; a missing script becomes an error trace, never improvised text.
- **Research configuration** (from the model and profile configs): DeepSeek-R1-Distill-Llama-8B at the pinned
  revision.
  - Sampling: temperature 0.6, top-p 0.95, top-k off.
  - Budgets: pilot output cap 32,768 (operational cap still OPEN, D-020); prompt budget 4,096; serving context
    defaults to prompt plus output (36,864) and is checked against the model limit.
- **Prompt template** `deepseek_r1_math_v1` (D-090, provisional): the DeepSeek-R1 usage recommendation, with no
  reconsideration or correction text (D-036). Validated against the pinned tokenizer with the corrected loader
  (2026-11-30, see *Tokenizer-loading correction*); the 2026-11-28 `ok: true` used `AutoTokenizer` and covered only
  the suffix and special tokens.
- **Collection:**
  - Problems come from a cleaned dataset (`iter_cleaned`: checksums, release label, registry re-check, and every
    record `generation_clearance=cleared` in a research split) or from synthetic fixtures (test mode only).
  - Pool and seeding: the expandable 50,000-question pool is the default; repeated samples per question; seeds
    derived per (experiment, problem, sample), so the seven experiments are independent.
  - Execution: batched, with budgets (traces, cumulative tokens, wall clock), prompt-over-budget problems skipped
    and recorded, errors retried up to 3 times with every attempt kept, and one writer per run (lock).
  - Future stopping: `AnnotationQuotaStop` (10,000 positives / 10,000 negatives from the registry) exists as an
    interface and raises `StageNotImplementedError` until annotation exists.
- **CLI gates:**
  - Test mode refuses research weights and vLLM, and runs with sockets blocked and HF offline.
  - Pilot/full reuse the planner's full gate set (authorization, assigned experiment, persistent storage,
    budgets, context), require an explicit invocation budget and `--samples-per-question`, need a cleaned final
    release, refuse scripted fixtures, and require a clean commit.

## Trace preservation (`GenerationTrace` v2, v1 migrates)

- **Fields stored per trace:**
  - problem id, experiment, dataset id, revision, research split and duplicate group;
  - model and tokenizer revisions;
  - template id, template hash and rendered prompt text;
  - exact prompt ids and exact generated ids, with the original decoded text (`skip_special_tokens=False`);
  - requested sampling, the full effective (merged) sampling, requested and effective seed, seed scope;
  - backend, precision, device, batch size, serving context;
  - generation length, termination, EOS flag, raw stop reason, truncation;
  - runtime, error, library versions, synthetic fixture id, and provenance.
- **Scientific traces** must additionally have pinned revisions, dataset fields, a research split, the effective
  seed, the template hash and the device. Scripted or synthetic traces can never be scientific.
- **Never reconstructed:** ids are always the backend's ids. Decoded text from a random model can contain U+FFFD,
  but the ids remain exact.
- **Truncated and failed traces are stored as such.** Truncation is never turned into a label; the truncated
  fixture's expected class is `uncertain`.

## Tests executed (real PyTorch and Transformers unless marked stub)

`tests/unit/test_generation.py` has 28 tests.

- **Tiny models:**
  - deterministic initialization (same seed gives identical weights, a different seed gives different weights,
    and the caller's RNG is untouched);
  - configurable depth (4, 6 and 32 layers; all `LlamaForCausalLM`);
  - the 32-layer forward pass gives 33 hidden-state tensors;
  - a research model cannot be built as a tiny model.
- **Tokenizer and template:** DeepSeek-structure template passes the integrity check, and a wrong suffix fails;
  exact Unicode round trip; prompt ids equal `apply_chat_template`.
- **HF backend:**
  - same seed reproduces exactly and a different seed differs; the backend matches a direct `model.generate`;
  - a Hub `generation_config` (temperature 1.7, top_k 50) cannot override the request;
  - left-padded batch equals unbatched under greedy decoding;
  - EOS stops with the EOS token kept, and the `max_new_tokens` cap truncates;
  - context limit and strict ids are enforced;
  - an exception becomes an error result;
  - the intervention seam receives the row layout, and a forward hook on layer 2 runs and is removed;
  - **replay:** teacher-forced replay of the stored prompt and generated ids reproduces greedy generation token by
    token on the 32-layer model.
- **vLLM (stub of the v0.33.0 API):** engine arguments, exact `TokensPrompt` ids, per-request seeds,
  `top_k=0`/`max_tokens`/`skip_special_tokens=False`, mapping of eos, length and stop-sequence finishes, a prompt
  mismatch becomes an error, interventions are refused.
- **Fixtures:** all 11 categories. Every event validates as `CorrectionEvent`, and character and token spans match
  the text. Definite expected classes pass `AnnotationRecord`'s own rules. The truncated fixture exceeds the
  128-token cap and every other fixture fits.
- **Collection:**
  - all fields preserved; stable trace ids and identical tokens across two independent runs;
  - a crash after 3 batches (buffered traces lost) leaves no lock, and a stale lock blocks a second writer;
  - resume reproduces the clean run exactly with no duplicates, and a rerun adds nothing;
  - the trace budget stops a run, and raising the pool extends the same run;
  - recovery: a corrupt registered shard is quarantined and regenerated, an orphan shard is adopted, a stale temp
    file is quarantined, and the end result is identical to a clean run;
  - error traces are preserved and retried at most 3 times;
  - the truncated fixture is stored as truncated and every other fixture ends at EOS;
  - context and prompt budgets: serving context violation refused, over-budget prompts skipped and recorded;
  - scripted or synthetic data in a scientific spec is refused;
  - cleared-record source: an infrastructure-test release is refused unless allowed, and a final release is
    accepted;
  - 63-bit seeds are distinct across 7 experiments × 4 samples;
  - the annotation-stop interface raises.
- **CLI:**
  - `smoke` (32 layers), `fixtures` (11 traces plus metadata), `run`, `plan` (shows the existing run), `status`,
    `inspect`;
  - gates refuse: research weights in test mode; pilot without a cleaned source; a test model in pilot; vLLM in
    test mode; scripted fixtures in pilot.
- **Bounded real-tokenizer check:** `selfcorr generate validate-tokenizer` against the pinned DeepSeek tokenizer
  returned `ok` on 2026-11-28, but that check missed a pipeline replacement; superseded by the 2026-11-30 parity
  validation below.

## Tokenizer-loading correction (2026-11-30)

- **Defect:** with transformers 5.20.2, `AutoTokenizer.from_pretrained` reads `tokenizer_class: LlamaTokenizerFast`
  from the pinned `tokenizer_config.json` and builds the model-specific `LlamaTokenizer`. That class rebuilds the
  pipeline with a `Metaspace` pre-tokenizer, a SentencePiece-style decoder (`Replace`/`ByteFallback`/`Fuse`/`Strip`)
  and a different model serialization, instead of the byte-level BPE pipeline serialized in `tokenizer.json`.
  Token ids and decoded text change (`"We compute 3 + 4 = 8."` decodes as `"Wecompute3+4=8."`; emoji and CJK are
  lost) while special-token ids, the chat-template suffix and BOS count stay correct. The 2026-11-28 check covered
  only those, so it passed. Upstream reports: huggingface/transformers#45488, #49252, #50448. It was found by the
  Stage 5A alignment validator, during the Stage 5A tokenizer-only validation.
- **Fix (`generation.models.load_research_tokenizer`):**
  - downloads only `tokenizer.json` + `tokenizer_config.json` at `tokenizer_revision` (`snapshot_download` with
    `allow_patterns`), or uses `local_dir`;
  - checks the files' SHA-256 against the new `tokenizer_files_sha256` in the model config;
  - loads with the generic `PreTrainedTokenizerFast.from_pretrained` (`TokenizersBackend`), which runs the
    serialized pipeline as-is with the config's special tokens and chat template;
  - refuses to return a tokenizer whose normalizer, pre-tokenizer, model, decoder, post-processor or added tokens
    differ from `tokenizers.Tokenizer.from_file` on the same file, whose chat template differs from
    `tokenizer_config.json`, or whose BOS/EOS ids differ from the config.
  - No dependency changed. The downloaded files are not modified. No custom tokenizer was written.
- **BOS behaviour:** `tokenizer.json` has no BOS template (its post-processor is `ByteLevel` only), and the generic
  backend does not apply the config's `add_bos_token: true`. The chat template inserts BOS as text, so rendered
  prompts carry exactly one BOS, with or without `add_special_tokens`. Plain `encode` adds none. All generation
  prompts go through the chat template.
- **vLLM:** `VLLMBackend` now requires `reference_tokenizer` (the verified tokenizer; the CLI passes it) and refuses
  to start if `llm.get_tokenizer()` disagrees with it on the probe set (ids, decoding, BOS/EOS). vLLM's own
  tokenizer loading is therefore checked on the GPU image before any generation. vLLM incremental detokenization
  of generated text (for example `spaces_between_special_tokens`) is still unverified.
- **Validation on the pinned files** (`deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4197940add57724a7707d069478df56b1`;
  `tokenizer.json` SHA-256 `b9c9eb63a8e03059914880f918cd28a880dec8b6e15e4461e1ff677e3743dbb8`, git blob
  `e9c8e7a2…` = Hub etag; `tokenizer_config.json` SHA-256
  `8ac8c85fb242563c2260baec0909debd69d718af6a0b3d90e6cab62b4d341cd5`, blob `9967ff32…` = Hub etag;
  transformers 5.20.2, tokenizers 0.23.3, torch 2.14.0; Windows, CPU; files from the 2026-11-29 download, nothing
  new downloaded):
  - `selfcorr generate validate-tokenizer --local-dir …`: `ok: true`, class `TokenizersBackend`, vocabulary
    128,256, BOS 128000, EOS 128001, pad 128001;
  - parity against `tokenizers.Tokenizer.from_file`: **76/76 cases**. These cover encoding ids (with and without
    special tokens), exact decoding, skip-special decoding, 10 noncanonical byte-split sequences, whitespace
    (repeated spaces, newlines, CRLF, indentation, tabs), arithmetic, Unicode math, LaTeX, CJK, accents, emoji and
    a ZWJ sequence, every prefix of a byte-split multibyte sequence, `<think>` 128013 and `</think>` 128014
    (single, surviving `skip_special_tokens`), BOS/EOS/pad, no implicit BOS, chat-template ids equal to direct
    encoding of the rendered text, decode of the template ids equal to the rendered text, one leading BOS, suffix
    `[128012, 128013, 198]`, batch encoding with left and right padding and attention masks, and save/reload
    (pipeline, encodings, template, BOS);
  - template check `ok`; the network-marked `tests/realdata/test_deepseek_tokenizer_loading.py` passed with
    `SELFCORR_TOKENIZER_DIR` pointing at the same files;
  - for contrast, the `AutoTokenizer` object fails 64 of 75 parity cases (no reload case), differs in
    `pre_tokenizer`, `model` and `decoder`, and is flagged by the vLLM probe.
- **Regression tests:** `tests/unit/test_tokenizer_loading.py` (offline Llama-3-style tokenizer directory from
  `testing.tokenizer_fixtures`). Covered:
  - the loader preserves the pipeline and passes full parity;
  - this transformers version's `AutoTokenizer` replacement is detected;
  - a simulated replacement, wrong hashes, wrong special ids and missing files are refused;
  - `AutoTokenizer` is never called;
  - BOS appears once;
  - the vLLM probe and backend gate work.
- **Scope:** this establishes tokenizer parity only. It does not establish pretrained generation, vLLM
  detokenization or activation-replay parity.

## Not yet tested (needs Linux + GPU)

- **No real vLLM execution.** vLLM 0.33.0 does not run on Windows. In particular, these are unverified:
  - whether `CompletionOutput.token_ids` includes the EOS id;
  - `finish_reason`/`stop_reason` values in practice;
  - per-request seed reproducibility;
  - `TokensPrompt` handling.
- **No DeepSeek weights, bf16, 32,768-token outputs, throughput, memory, or HF research loading
  (`use_safetensors=True`).**
- **Batch invariance** under bf16 is unmeasured.
- **Not exercised end to end:** the pilot and full gate path with a real cleaned final release, and a real RunPod
  run directory on a network volume.

## Remaining blockers

1. **D-001:** experiment ownership is open, so the pilot/full `experiment_assignment` gate fails.
2. **No final cleaned release:** it needs Big-Math (gated) and Reasoning Gym (generators OPEN, D-045), plus the
   real dedup run.
3. **Open decisions:** D-091 (samples per question), D-020 (operational cap), D-090 (template still provisional).
4. **Linux/GPU validation of the vLLM backend**, on a clean committed checkout.
5. **D-030 (license):** needed before any code can be vendored from the previous repository.
6. **Annotation stage:** needed before annotation-driven stopping and P1-P5 labels.

## Commands

```bash
pip install -e ".[test,data,verify,dedup,models]" -c constraints/cpu-test.txt   # CPU; Linux: CPU torch index first
selfcorr generate smoke --model tiny_llama_32l                                    # tiny-model forward + generation
selfcorr generate fixtures                                                        # scripted synthetic fixtures
selfcorr generate plan --samples-per-question 2 --max-questions 4                 # dry run (test mode)
selfcorr generate run  --samples-per-question 2 --max-questions 4 [--resume]      # tiny-model generation (test)
selfcorr generate status
selfcorr generate inspect --run <run dir> [--trace-id <id>] [--failures]
selfcorr generate validate-tokenizer [--local-dir DIR]                            # tokenizer files only (network unless --local-dir)

# RunPod pilot (after D-001, a final cleaned release, budgets in configs/profiles/pilot.yaml, a clean commit):
pip install -e ".[data,verify,dedup,gpu,generation]"
selfcorr dedup fetch --from hf:<ORG>/selfcorr-cleaned --dataset deepmath_103k
selfcorr generate run --mode pilot --authorize-pilot --dataset deepmath_103k \
  --source cleaned:$SELFCORR_DATA_ROOT/cleaned/<release id>/deepmath_103k \
  --backend vllm --samples-per-question <N> --max-questions 200 --max-generated-tokens <budget> \
  --artifact-root /workspace/selfcorr-artifacts [--resume]
```
