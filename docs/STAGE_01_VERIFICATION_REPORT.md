# Stage 1B: Foundation Verification and Corrective Audit

Date: 2026-11-26. Scope: verify and correct the Stage 1 foundation. Stage 2 was not started. Nothing was committed or
pushed. No research computation, model download or dataset download took place.

## 1. Environment setup

| Item | Actual |
|---|---|
| `python --version` (bash PATH) | still the Microsoft Store stub ("Python was not found"): the shell predates the install |
| `py -3.12 --version` | `py` not on this shell's PATH; `%LOCALAPPDATA%\Programs\Python\Launcher\py.exe -0` lists `-V:3.12 * Python 3.12 (64-bit)` |
| Interpreter used | Per-user python.org installation of **Python 3.12.10** (CPython, 64-bit, Windows 11); the `.venv` below was created from it |
| `git --version` | 2.56.1.windows.1 |
| Virtual environment | `.venv` in the repository (git-ignored, 41 MB), created with that interpreter; all commands used `.venv\Scripts\python.exe` / `.venv\Scripts\selfcorr.exe` directly (no activation, no execution-policy change) |
| Install | `.venv/Scripts/python.exe -m pip install -e ".[test]" -c constraints/cpu-test.txt`: succeeded first time (12.7 s); **no dependency changes were needed** |

Installed versions (exact, now in `constraints/cpu-test.lock.txt`): annotated-types 0.8.0, colorama 0.4.6, iniconfig
2.3.1, packaging 26.4, pluggy 1.7.0, pydantic 2.14.3, pydantic_core 2.50.4, Pygments 2.21.0, pytest 9.2.0, PyYAML 6.0.3,
typing-inspection 0.4.5, typing_extensions 4.16.0, selfcorr 0.1.0.dev0 (editable). No torch, transformers, vLLM,
datasets, huggingface_hub or numpy is installed. Nothing was installed globally (pip ran only inside `.venv`).

## 2. Initial test results (first execution ever)

`.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider`: **305 collected, 303 passed, 2 failed, 0 skipped,
0 warnings, 10.42 s.** (Stage 1 had 168 test functions; parametrization gave 305 cases.)

## 3. Failures and defects found, with root causes

| # | Found by | Defect | Root cause |
|---|---|---|---|
| F1 | test run | `test_missing_fields_are_reported` failed | **Test defect.** It built a "persisted" record from `builders.problem_dict()`, which is model *input* and has no `schema_name`/`schema_version` (they come from field defaults). `load_record` correctly rejected it as "unknown or missing schema_name" before reaching the missing-field check the test meant to exercise. |
| F2 | test run | `test_malformed_and_invalid_lines_are_reported_with_line_numbers` failed | Same test defect as F1. |
| F3 | CLI verification | `selfcorr show model deepseek_r1_distill_llama_8b --json` (and the YAML form) crashed with `UnicodeEncodeError` and **exit 1 plus a traceback** when stdout was redirected | DeepSeek's special tokens use full-width characters (`<｜Assistant｜>`, U+FF5C). A redirected Windows stdout defaults to cp1252. Unit tests missed it because `capsys` captures in UTF-8, and the CI workflow set `PYTHONUTF8=1`, which would have masked it too. |
| F4 | CLI verification | Refusing to overwrite a manifest printed "pass overwrite=True deliberately" | A library-level message (a Python keyword argument) leaked into the CLI. |
| F5 | review | **Network policy only represented, not enforced at runtime.** `run --mode test` installed no socket block or offline environment; the `network` gate just echoed the profile flag. Only pytest blocked sockets. | `execute()` did not consult `profile.allow_network`. |
| F6 | review | **Protection was self-declared.** An Omni-MATH `ProblemRecord` with `protected_evaluation: false, split: train` validated. JSON round trips preserved the lie. | Record validation can only see the record; nothing compared it with the registry. |
| F7 | review | **A config edit could demote Omni-MATH** (role `discovery`, `protected: false`) and pass validation. | Protection lived only in each dataset's own file. |
| F8 | review | **Ids were not bound to content**: a problem or trace record could carry an arbitrary valid-looking id. | No recomputation in validators. |
| F9 | review | **Manifest integrity:** `config_digest` was not checked against `config_files`, nor against the digest prefix in the run id. | Missing validator. |
| F10 | review / context audit | **Context limits not enforced.** Nothing prevented prompt + 32,768 generated tokens from exceeding a serving limit, or annotation inputs from exceeding Qwen3-32B's 40,960 tokens. | Profiles carried only `max_new_tokens`. |
| F11 | review | DNS resolution (`socket.getaddrinfo`) was not blocked by the test guard. | Incomplete patch set. |

No defect was found in quota arithmetic, ID hashing (golden values held), path safety, schema versioning or the
pilot/full authorization gates.

## 4. Corrections

| # | Correction | Files |
|---|---|---|
| F1, F2 | Tests now start from the persisted form (`make_problem().to_dict()`) and then delete `question`. Assertions unchanged. | `tests/unit/test_contracts.py`, `tests/unit/test_jsonl_io.py` |
| F3 | `cli.main` reconfigures stdout/stderr to UTF-8 (`_force_utf8_streams`). CI no longer sets `PYTHONUTF8`, so it exercises each platform's default encoding. | `src/selfcorr/cli.py`, `.github/workflows/cpu-tests.yml` |
| F4 | CLI checks first and reports "already exists; artifacts are never overwritten, choose a new --manifest-out path" (exit 2). | `src/selfcorr/cli.py` |
| F5, F11 | `planner.execute` runs every stage inside `execution_environment(profile)`: for `allow_network: false`, `offline_environment()` + `block_network()`. `block_network` now also blocks `getaddrinfo` and tracks nesting depth. Its docstring states the scope limit (in-process Python sockets only; child processes rely on the inherited HF offline variables). `execute` takes an explicit `runner` for implemented stages. The `network` gate text now states what is enforced. | `src/selfcorr/orchestration/planner.py`, `src/selfcorr/testing/guards.py`, `src/selfcorr/orchestration/gates.py` |
| F6 | `contracts.checks.check_problem_against_registry`: protection must equal the registry's; the owner must be the assigned slot; non-synthetic records must carry the pinned source revision; unknown datasets are rejected. | `src/selfcorr/contracts/checks.py` |
| F7 | Locked `protected_evaluation_datasets` list in `collection_targets.yaml`; the registry requires it to match the dataset flags in both directions. | `configs/experiments/collection_targets.yaml`, `src/selfcorr/config/schema.py`, `src/selfcorr/config/registry.py` |
| F8 | `ProblemRecord` and `GenerationTrace` recompute their ids from their fields and reject mismatches. `trace_id` accepts `None` model revisions (random-init test models). Builders derive ids from (possibly overridden) fields. | `src/selfcorr/contracts/problem.py`, `src/selfcorr/contracts/trace.py`, `src/selfcorr/storage/ids.py`, `src/selfcorr/testing/builders.py` |
| F9 | `RunManifest` verifies `config_digest == sha256(canonical_json(config_files))` and the run-id digest prefix. | `src/selfcorr/contracts/manifest.py` |
| F10 | New `ResourceLimits.max_prompt_tokens` and `annotation_overhead_tokens`. Pilot/full set 4,096 and 8,192 (estimates; D-056, D-055). Registry rejects `prompt + generation > subject positions`. New pilot/full gates: `generation_context` (passes: 36,864 ≤ 131,072, and states the required `max_model_len`) and `annotation_context` (**fails**: ~45,056 > 40,960, citing D-055). The 32,768-token target was **not** changed. | `src/selfcorr/config/schema.py`, `src/selfcorr/config/registry.py`, `src/selfcorr/orchestration/gates.py`, `configs/profiles/*.yaml` |

## 5. Added or modified tests

Modified, with justification: the two F1/F2 tests (construction defect, assertions untouched). In
`test_pilot_authorization_alone_is_not_enough_while_ownership_is_open`, the exact expected failure set now includes
the new `annotation_context` gate; this strengthens the test. The hypothetical fully-authorized fixture
`assigned_registry` sets `annotation_overhead_tokens: 4096` so that it still isolates the authorization and storage
gates; its docstring says so. `test_new_dataset_can_be_added_through_configuration` now shows both paths: a protected
addition must also be added to the locked list, while a discovery addition needs only its file.

New regression tests (each mutation-checked: disabling the corresponding fix makes it fail, see below):

* `test_cli.py`: `test_non_ascii_config_values_print_under_a_legacy_console_encoding` (x2; subprocess with
  `PYTHONIOENCODING=cp1252`); `test_existing_manifest_is_refused_with_a_cli_level_message`.
* `test_safety_gates.py`: `test_test_mode_execution_actually_enforces_the_network_policy`,
  `test_network_block_also_refuses_dns_resolution`, `test_generation_context_gate_uses_prompt_plus_generation`,
  `test_annotation_context_gate_refuses_traces_the_judge_cannot_hold`,
  `test_prompt_plus_generation_beyond_position_limit_is_a_config_error`.
* `test_contracts.py`: `test_problem_ids_are_bound_to_their_source_fields`, `test_trace_ids_are_bound_to_their_generation_fields`,
  `test_protection_is_derived_from_the_registry_not_self_declared` (including after a JSON round trip).
* `test_dataset_registry.py`: `test_locked_protected_list_matches_the_registry`,
  `test_demoting_an_evaluation_set_through_its_dataset_file_alone_is_rejected`, `test_unlisted_protected_dataset_is_rejected`.
* `test_manifest.py`: `test_tampered_config_file_list_is_detected`.
* `test_repo_hygiene.py`: `test_source_never_bypasses_record_validation` (bans `model_construct` in `src/`).

Mutation checks (each fix disabled in turn, suite re-run, fix restored):

| Mutant | Suite result |
|---|---|
| UTF-8 stream fix removed | 2 failed |
| network policy not enforced in `execute` | 1 failed |
| protection self-declared (registry check disabled) | 1 failed |
| locked protected list ignored | 1 failed |
| problem id not bound | 1 failed |
| manifest digest unchecked | 1 failed |
| annotation context ignored | 2 failed |
| all restored | 321 passed |

## 6. Final test run 1

`.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider -W default`: **321 collected, 321 passed, 0 failed,
0 skipped, 0 warnings, 15.44 s** (16.1 s wall).

## 7. Final test run 2

Same command, run immediately afterwards: **321 passed, 0 failed, 0 skipped, 0 warnings, 21.04 s** (21.7 s wall).

Test functions vs cases: **183 test functions** (`def test_` in `tests/unit` and `tests/integration`) produce **321
collected cases** through parametrization (e.g. the integration test alone is 14 datasets x 3 modes = 42 cases).

## 8. CLI commands and outcomes (installed entry point `.venv\Scripts\selfcorr.exe`)

| Command | Exit | Outcome |
|---|---:|---|
| `selfcorr --help` / `--version` | 0 | lists `list show validate quotas plan run`, exit-code legend / `selfcorr 0.1.0.dev0` |
| `selfcorr list datasets` / `--role steering_eval` | 0 | 14 datasets, every experiment column `OPEN` / the 5 steering sets |
| `selfcorr show dataset s1` | 0 | full YAML, alias resolved to `s1_full59k` |
| `selfcorr show model deepseek_r1_distill_llama_8b --json` | **1 → 0** | crashed (F3) before the fix; now prints the full JSON, including `<｜Assistant｜><think>\n` |
| `selfcorr show experiment slot_01`, `show profile pilot --json` | 0 | dataset `null`, status `open` / pilot profile |
| `selfcorr list experiments` / `profiles` / `stages` | 0 | 7 slots, all open / 3 profiles / 12 stages, only `validate_configuration` implemented |
| `selfcorr validate` | 0 | `OK: 30 configuration files are valid and consistent`; 7 discovery, 1 backup, 1 classifier eval, 5 steering eval; ownership OPEN for 7 |
| `selfcorr quotas` | 0 | 8000/1000/1000, 4000/500/500, 2400/300/300, 1600/200/200; totals 16000/2000/2000/20000; aggregate 350000 / 70000 / 70000 / 140000 / 224 |
| `selfcorr plan --dataset deepmath --mode test` | 0 | tiny model, 8 questions, all gates pass/warn, 11 stages NOT IMPLEMENTED |
| `python -m selfcorr.run --dataset numina --mode test --dry-run --artifact-root <tmp>` | 0 | same, plus the dataset's unresolved-policy warning |
| `selfcorr run --dataset deepmath --mode test --artifact-root <tmp>` | 4 | `not implemented: pipeline stage 'load_problems' ... roadmap stage 1 ... (use --dry-run)`; **artifact root left empty** |
| `selfcorr run --dataset deepmath --mode pilot` | 3 | refused: experiment_assignment (D-001), authorization, persistent_storage, resource_budget (now also annotation_context) |
| `... --mode pilot --authorize-pilot --artifact-root <tmp>` | 3 | refused: experiment_assignment, resource_budget, annotation_context; generation_context passes (36,864 ≤ 131,072) |
| `selfcorr run --dataset deepmath --mode full` | 3 | refused: experiment_assignment, authorization, persistent_storage, resource_budget |
| `... --mode full --authorize-full slot_01 --artifact-root <tmp> --resume` | 3 | refused: slot_01 is not assigned to DeepMath (ownership OPEN), resource_budget |
| `selfcorr run --dataset omnimath --mode test` | 3 | refused: protected classifier_eval dataset |
| `selfcorr run --dataset omr --mode pilot --authorize-pilot` | 3 | refused: backup needs `--use-backup`, plus the other gates |
| `selfcorr run --dataset deepmath --mode test --resume` | 3 | refused: test profile does not support `--resume` |
| `selfcorr plan --dataset aime --mode test` | 2 | `unknown dataset 'aime'; known ids and aliases: ...` |
| `selfcorr run --dataset deepmath --mode production` | 2 | argparse: invalid choice |
| `selfcorr show model gpt5` | 2 | unknown model, lists known ids |
| `selfcorr validate --config-dir <empty dir>` | 2 | not a selfcorr configuration directory |
| `selfcorr plan --dataset s1 --mode test --manifest-out <tmp>/m/manifest.json` (twice) | 0, then 2 | first writes a valid manifest; second refuses to overwrite (message fixed by F4) |

The test profile never loads models (no loader exists; the profile can only reference random-init test models, and
no torch/transformers is installed). Pilot and full runs never fall back to simulation: they are refused before any
stage, and even a hypothetically fully authorized plan stops with `StageNotImplementedError` (tested).

## 9. Dependencies and compatibility

* CPU development environment: core `pydantic`, `PyYAML`; test `pytest`. The exact tested set is in
  `constraints/cpu-test.lock.txt` (Windows; includes colorama). `constraints/cpu-test.txt` (top-level pins) is now
  marked tested. **No dependency was added, removed or changed.**
* GPU extras are untouched and remain unresolved candidates for the RunPod image (section 13).
* Not yet verified: Linux and Python 3.11. The CI workflow covers them but has not run (no push).

## 10. Follow-up dataset audit

**s1 Full59K and Omni-MATH.** datasets-server `/filter` with `"source_type"='KbsdJames/Omni-MATH'` returns
`num_rows_total: 2566, partial: true`. `/size` shows that only **36,154 of an estimated 60,422 (card: 58,986) rows are
indexed (61%)**. So:

* *source metadata:* 2,566 rows **tagged** as Omni-MATH-sourced, in the indexed portion only;
* *dataset rows:* the true tagged count over all rows is unknown (≥ 2,566; a uniform extrapolation would suggest about
  4,200, but row order is not known to be random, so this is not reported as a finding);
* *unique questions:* not measured at scale. Of 21 retrieved sampled rows, all 21 were distinct questions;
* *confirmed mathematical duplicates:* of 24 tagged rows sampled at even offsets (21 retrieved; 3 Hub timeouts),
  **16 exactly match an Omni-MATH problem** after normalization (via Omni-MATH's own `/search`, top 5). 5 were not
  confirmed; that is a search limit (short problems rank poorly), not evidence of distinctness;
* the count does **not** capture untagged duplicates (paraphrases, problems that reached s1 through other sources such
  as `qq8933/AIME_1983_2024` or NuminaMath-derived rows). Global deduplication against all protected sets remains
  mandatory (D-013); full-scale dedup was not run.

**DeepScaleR.** The upstream `agentica-org/DeepScaleR-Preview-Dataset` card (revision
`b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29`, MIT) lists AIME 1984-2023, AMC pre-2023, **the Omni-MATH dataset** and the
STILL dataset. The suspicion is now verified at the source level; row overlap is unmeasured.

**Big-Math.** Still gated; no rows read; overlap unverified.

Configs and `docs/DATASET_REGISTRY_AUDIT.md` were updated accordingly. Retrieval was bounded: about 25 filter/search
calls returning one row or five rows each, plus card and metadata files. No dataset was downloaded.

## 11. DeepSeek-R1-Distill-Llama-8B context (revision `6a6f4aa4197940add57724a7707d069478df56b1`)

| Quantity | Value | Evidence |
|---|---|---|
| Tokenizer `model_max_length` | 16,384 | `tokenizer_config.json` @ pinned revision. A tokenizer default (affects `truncation=True` and length warnings), not a model limit |
| `max_position_embeddings` | 131,072 | `config.json` @ pinned revision |
| RoPE | `rope_type: llama3`, factor 8.0, `original_max_position_embeddings` 8192, low/high freq 1.0/4.0, theta 500000 | `config.json` |
| Official generation guidance | "maximum generation length is set to 32,768 tokens"; temperature 0.5-0.7 (0.6 recommended); top-p 0.95; no system prompt; begin output with `<think>\n` | `README.md` @ pinned revision, lines 121, 205-216 |
| Official vLLM example | `--max-model-len 32768` | `README.md` line 196 (for the Qwen-32B distill). That limit counts **prompt plus output**, so with a 32,768-token generation cap it leaves no room for the prompt |
| Transformers support | Llama with `rope_type: llama3` (config written by transformers 4.43.0.dev0); supported by transformers 4.43+ and 5.x | config `transformers_version`; not executed here |
| vLLM support | Llama-3.1 RoPE scaling supported; `max_model_len` defaults to the derived maximum (131,072) unless set | not executed here (no GPU) |
| Prompt + generation | 4,096 (budget) + 32,768 = **36,864 ≤ 131,072** | `generation_context` gate |

Conclusion: the 32,768-token pilot target is supported by the model. It is **not** supported by the card's example
`max_model_len` or by default tokenizer truncation; both are now flagged in the configs and RunPod plan, and the
gate prints the minimum `max_model_len`. The target was not changed. Enforcing it during actual generation is a
stage 4 obligation (`docs/TESTING_STRATEGY.md`).

## 12. Qwen3-32B annotation context (revision `9216db5781bf21249d130ec9da846c4624c16137`)

| Quantity | Value | Evidence |
|---|---|---|
| `max_position_embeddings` | 40,960, `rope_scaling: null`, `rope_theta` 1e6 | `config.json` |
| Tokenizer `model_max_length` | 131,072 | `tokenizer_config.json` (not a model limit) |
| Card | "32,768 natively and 131,072 tokens with YaRN"; 40,960 = "32,768 tokens for outputs and 8,192 tokens for typical prompts"; static YaRN "potentially impacting performance on shorter texts"; thinking mode: output length 32,768 (38,912 for hard math) | `README.md` lines 32, 267-315, 329 |
| Generation config | T 0.6, top-p 0.95, top-k 20 (thinking mode) | `generation_config.json` |

Budget for one maximal trace (subject-tokenizer estimates; Qwen's tokenizer will count differently and must be
measured): system/instructions + problem + reference solution (folded into the 4,096 prompt budget and the 8,192
overhead) + **complete trace 32,768** + structured response + judge reasoning. That is about **45,056 > 40,960**
before any substantial judge reasoning. With thinking enabled, Qwen recommends 32,768+ output tokens by itself.
Natively, a maximal trace cannot be judged in one pass. Options for scientific review (D-055, OPEN): static YaRN
(factor ≥ 2) with a short-text validation; non-thinking mode; segment-wise judging with overlap (needs a policy for
events that span segments); a lower operational cap (D-020); or a different judge. **Traces are never truncated**,
and the `annotation_context` gate refuses pilot/full until the decision is recorded. Nothing was implemented.

## 13. vLLM / PyTorch compatibility

* `vllm==0.33.0` (the release considered; PyPI 2026-11-02): `torch==2.14.0`, `torchaudio==2.11.0`, `torchvision==0.29.0`,
  `transformers>=5.16.1,<5.21.0`, `huggingface_hub>=1.31.0`, `tokenizers>=0.23.2`, `flashinfer-python==0.7.2.post1`,
  Python `>=3.11,<3.15`. Verified in PyPI `requires_dist`, in `requirements/cuda.txt` and `requirements/common.txt`,
  and in the build `pyproject.toml` at tag `v0.33.0` (tag object `3a4d82f569a9`, commit
  `4ba787ec9959e566d3b587a796dff07673324da5`). 0.34.0 also pins torch 2.14.0 (transformers `<5.23`).
* Wheels exist only for manylinux x86_64/aarch64, so vLLM cannot be part of the Windows CPU environment, and the CPU
  environment deliberately stays torch-free. The `gpu`/`generation` extras are for the RunPod image only.
* Future compatibility tests (stage 5/11): tokenizer ids identical in vLLM and HF; vLLM-generated ids replayed through
  HF at batch size 1; replay activations stable across runs; steering alpha=0 identity and exact delta on torch 2.14 +
  transformers 5.x; the previous repository's hooks re-validated on that stack (they were tested on transformers 4.57.6).

## 14. Licensing concerns

Details are in `docs/DATASET_REGISTRY_AUDIT.md` ("Licensing and access"). Summary:

* **MathScaleQA** CC-BY-NC-4.0: research yes, commercial no, redistribution non-commercial with attribution.
* **MathArena** CC-BY-NC-SA-4.0: as above plus share-alike for derived artifacts embedding its problems.
* **MATH-500**: no license on the HF card; upstreams MIT; unconfirmed for the subset; do not republish its text until
  confirmed.
* **Big-Math**: Apache-2.0 card, but gated, and the gate terms are unread. They were not accepted on the user's
  behalf and nothing was downloaded.
* **DeepSeek model**: the card says it is "originally licensed under llama3.1 license", so Llama 3.1 terms apply
  alongside MIT before publishing derived artifacts.
* **Omni-MATH and LEMMA** GitHub repos have no license (HF data does); never copy their code.

No project license was added (D-030 awaits the user).

## 15. Remaining limitations

Scientific (all recorded, none silently resolved): D-001 ownership OPEN; D-055 annotation context OPEN (blocks
pilot/full by gate); D-020 operational cap; D-008 dedup thresholds; D-014/D-015/D-019 annotation policy; D-021/D-023
positions and horizon; D-024/D-025/D-026 steering, partition and statistics; D-045 Reasoning Gym generators; D-012
Omni-MATH provisional. The 4,096 prompt budget and 8,192 annotation overhead are estimates (D-056, D-055).

Engineering:

1. Not yet verified on Linux or Python 3.11 (CI not run; no push).
2. The lock file is Windows-generated; a Linux lock should be produced by CI or on the pod.
3. The network block covers in-process Python sockets only; child processes rely on inherited HF offline variables.
4. Record-level validation cannot guarantee that future stages call the cross-record checks; the obligations are
   listed in `docs/TESTING_STRATEGY.md` ("Invariants that need enforcement in later stages").
5. No model loader exists; `guard_model_load` must be wired into it in stage 3/4.
6. Big-Math rows and gate terms unverified; s1/Omni overlap measured only on a sample of the indexed portion.

## 16. Files changed in Stage 1B

* Source: `src/selfcorr/cli.py`, `config/schema.py`, `config/registry.py`, `contracts/checks.py`,
  `contracts/manifest.py`, `contracts/problem.py`, `contracts/trace.py`, `orchestration/gates.py`,
  `orchestration/planner.py`, `storage/ids.py`, `testing/builders.py`, `testing/guards.py`.
* Configs: `configs/profiles/{test,pilot,full}.yaml`, `configs/experiments/collection_targets.yaml`,
  `configs/datasets/{s1_full59k,omni_math,deepscaler_difficulty}.yaml`,
  `configs/models/{deepseek_r1_distill_llama_8b,qwen3_32b}.yaml`.
* Tests: `tests/unit/{test_cli,test_contracts,test_jsonl_io,test_safety_gates,test_dataset_registry,test_manifest,test_repo_hygiene}.py`.
* Tooling: `.github/workflows/cpu-tests.yml`, `constraints/cpu-test.txt`, **new** `constraints/cpu-test.lock.txt`.
* Docs: `README.md`, `docs/{RESEARCH_DECISIONS,DATASET_REGISTRY_AUDIT,ARCHITECTURE,TESTING_STRATEGY,UPSTREAM_CODE_AUDIT,RUNPOD_DEPLOYMENT_PLAN,PREVIOUS_REPOSITORY_AUDIT,STAGE_01_REPORT}.md`,
  **new** `docs/STAGE_01_VERIFICATION_REPORT.md`.
* Local only (ignored, not committed): `.venv/`, `__pycache__/`. New: `.git/` (repository initialized).
* The previous repository was not modified (read-only clone in the scratch directory, `git fetch` only).

## 17. Git status and first-commit readiness

* `git init -b main` (no prior repository or configuration); `origin` =
  `https://github.com/RastinAghighi/Self-Correction-Mechanisms.git` (fetch/push). Current branch `main`; no commits;
  nothing staged; nothing pushed.
* A first commit (`git add .`) would contain **115 files**, all text. The largest is `tests/unit/test_contracts.py`
  at about 24 KB.
* `git check-ignore` confirms ignored: `.venv/`, `.env`, `.env.local`, `credentials.json`, `hf_token*`, `__pycache__/`,
  `artifacts/`, `data/`, `models/`, `*.safetensors`, `*.npy`, `*.zarr/`, `hf_cache/`, `outputs/`,
  `third_party/_checkouts/`, `*.tmp`. Confirmed tracked: `src/selfcorr/data/`, `configs/models/`, `.env.example`.
* Secret scan over the candidate files found no credentials. The only pattern hit is `tests/unit/test_repo_hygiene.py`,
  which contains its own detection-pattern text. `.env.example` has empty values.
* No upstream code is copied (attribution text appears only in the audit docs). No generated artifacts are present.
* Before committing: optionally decide the license (D-030); the configs name team members by role, as specified.

## 18. Verdict

**CONDITIONAL GO.** Every acceptance criterion is met on this machine:

* the package installs;
* all 321 CPU test cases pass twice;
* every implemented CLI command behaves correctly, with meaningful exit codes;
* the execution safety gates are tested;
* every critical defect found (F3, F5-F10) was fixed with mutation-checked regression tests;
* the docs were corrected;
* no research computation and no large downloads took place;
* the repository is safe to commit.

Conditions (minor, explicit):

1. The CI workflow must pass on Ubuntu and Windows with Python 3.11 and 3.12 after the first push. Only Windows and
   Python 3.12 have been exercised.
2. The pilot and full modes stay refused by design until D-001 (ownership), the resource budgets and D-055 (annotation
   context) are decided. This is intended behaviour, not a Stage 1 defect.

Stage 2 was not started.
