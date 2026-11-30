# Stage 1 Report: Repository Foundation

> **Superseded in part by `docs/STAGE_01_VERIFICATION_REPORT.md` (Stage 1B).** The suite has since been executed and
> corrected. Statements below that nothing was run, the NO-GO verdict, the "unverified" DeepScaleR/Omni-MATH overlap,
> the 112-file count and the unexecuted test counts describe the end of Stage 1 only.

Date: 2026-11-26. Scope: repository foundation, research-resource audits, data contracts, configuration, testing
infrastructure. Nothing was committed or pushed.

## 1. Executive summary

The repository foundation is written: an installable `selfcorr` package (src layout), validated configuration for
14 datasets, 5 models, 3 runtime profiles and 7 experiment slots, locked collection targets with exact arithmetic,
versioned data contracts for every artifact type, stable ids, portable artifact paths, provenance, safety gates, a
planning CLI, a CPU test suite (168 test functions) and a GitHub Actions workflow. All audits are documented, and
every pinned Hugging Face revision (13 datasets, 3 models) was confirmed to resolve on the Hub.

Key findings: s1 Full59K contains at least 2,566 Omni-MATH problems (our protected classifier evaluation set);
DeepScaleR Difficulty has only 40,308 problems (below the 50,000 target); Big-Math-RL-Verified is gated; MathScaleQA
and MathArena are non-commercial; MATH-500 states no license; LEMMA is a fine-tuning set without a held-out split;
vLLM pins `torch==2.14.0`; the subject tokenizer's `model_max_length` (16,384) is below the 32,768 pilot cap; the
Qwen3-32B judge has a 40,960-token context.

**Blocking limitation: no test was executed.** The machine has no Python interpreter, and downloading a portable
interpreter into the scratch directory was declined by the permission system. The code has been reviewed by reading
only. Verdict: **NO-GO** until the suite has been run (section 18).

## 2. Repository state before and after

| | Before | After |
|---|---|---|
| Local working directory | empty directory, not a Git repository | 112 files (listed below), still not a Git repository |
| Remote `RastinAghighi/Self-Correction-Mechanisms` | exists, no refs (`git ls-remote` returned nothing) | unchanged |
| Previous repo `RastinAghighi/Self-Correction-Steering` | 1 commit `4e7238cbe357` | unchanged (read-only clone in a scratch directory) |

## 3. Files created (all new; none modified outside this directory)

* Root: `pyproject.toml`, `README.md`, `.gitignore`, `.env.example`, `constraints/cpu-test.txt`,
  `.github/workflows/cpu-tests.yml`, `scripts/verify_upstream_pins.py`, `third_party/README.md`.
* Configs (30): `configs/datasets/{big_math_rl_verified, deepmath_103k, deepscaler_difficulty, gsm8k, humanevalplus,
  lemma, math500, matharena_final_answer, mathscaleqa_2m, numinamath_1_5, omni_math, openmathreasoning,
  reasoning_gym, s1_full59k}.yaml`; `configs/models/{deepseek_r1_distill_llama_8b, qwen3_32b, bge_m3, tiny_llama_4l,
  tiny_llama_32l}.yaml`; `configs/profiles/{test, pilot, full}.yaml`; `configs/experiments/slot_01..slot_07.yaml`,
  `collection_targets.yaml`.
* Package `src/selfcorr/`: `__init__.py`, `__main__.py`, `cli.py`, `run.py`, `errors.py`, `logs.py`;
  `config/{__init__, loader, registry, schema}.py`; `contracts/{__init__, activation, annotation, base, checks,
  common, evaluation, io, manifest, probe, problem, trace}.py`; `data/{__init__, adapters, quotas}.py`;
  `storage/{__init__, ids, paths}.py`; `orchestration/{__init__, gates, planner, provenance, stages}.py`;
  `testing/{__init__, builders, guards}.py`; docstring-only `__init__.py` for `deduplication, generation,
  annotation, activations, probing, steering, optimization, evaluation, visualization`.
* Tests: `tests/conftest.py`; `tests/unit/test_{cli, config_loading, contracts, dataset_registry, experiments, ids,
  jsonl_io, logging_and_guards, manifest, paths, profiles, quotas, repo_hygiene, safety_gates,
  stages_and_provenance}.py`; `tests/integration/test_plan_every_dataset.py`; `tests/fixtures/README.md`,
  `tests/fixtures/configs/{duplicate_key, malformed}.yaml`; `tests/end_to_end/README.md`.
* Docs: `ARCHITECTURE.md`, `RESEARCH_DECISIONS.md`, `DATASET_REGISTRY_AUDIT.md`, `UPSTREAM_CODE_AUDIT.md`,
  `PREVIOUS_REPOSITORY_AUDIT.md`, `TESTING_STRATEGY.md`, `RUNPOD_DEPLOYMENT_PLAN.md`, `IMPLEMENTATION_ROADMAP.md`,
  `STAGE_01_REPORT.md`.

Python source: about 5,600 lines across `src/` and `tests/`.

## 4. Environment audit

| Item | Finding |
|---|---|
| OS | Windows 11 Home 10.0.26200 |
| CPU / RAM / GPU | Intel CPU; 15.7 GB RAM; Intel Iris Xe (no NVIDIA GPU, no `nvidia-smi`, no CUDA) |
| Disk | ~308 GB free on C: |
| Python | **none**. `python`/`python3` are Microsoft Store stubs ("Python was not found"); no `py` launcher; no interpreter under Program Files, AppData, ProgramData or the home directory (depth 5); no conda/pyenv/uv |
| Git | 2.56.1.windows.1 |
| GitHub CLI | not installed |
| Node.js | v26.13.1 (used only to parse API JSON during the audit) |
| Network | Hub API, datasets-server, GitHub API and PyPI reachable |
| Model weights | none present; none downloaded |

No global software was installed and no system configuration was changed. One attempt to download a portable `uv`
binary into the session scratch directory (to obtain a sandboxed interpreter) was denied by the permission system;
it was not retried or worked around.

## 5. Dataset audit results

Full details: `docs/DATASET_REGISTRY_AUDIT.md`. All 14 sources are registered with pinned revisions; the 13 Hub
revisions resolve. Verified facts are distinguished from unverified ones there. Highlights:

* **Verified contamination:** s1 Full59K has >= 2,566 `KbsdJames/Omni-MATH` rows (required exclusion added) and
  >= 7,365 MATH rows; MathScaleQA contains GSM8K questions; LEMMA is built from GSM8K/MATH train; OpenMathReasoning
  contains MATH training problems.
* **Unverified suspicions:** DeepScaleR and Big-Math may contain Omni-MATH problems.
* **Feasibility:** DeepScaleR Difficulty has 40,308 problems (< 50,000); OpenMathReasoning has ~306K unique problems
  behind 5.68M solution rows.
* **Access/licensing:** Big-Math gated; MathScaleQA CC-BY-NC-4.0; MathArena CC-BY-NC-SA-4.0; MATH-500 card states no
  license; the Omni-MATH and LEMMA GitHub repos have no license file (their HF datasets do).
* **Missing answer columns:** s1 (Python-literal `metadata` string), MathScaleQA (inside GPT-3.5 completions), LEMMA,
  GSM8K (`####` suffix).
* Unique question counts were not measured for any dataset (requires downloads; roadmap stage 2).

## 6. Upstream repository audit results

Full details: `docs/UPSTREAM_CODE_AUDIT.md`. Licenses verified via the GitHub API: datatrove, llm-decontaminator,
Math-Verify, EvalPlus, reasoning-gym (Apache-2.0); test-time-reasoning, CAA, Optuna, DeepMath, MathArena (MIT);
scikit-learn (BSD-3-Clause). Key compatibility findings:

* test-time-reasoning commit `269cdeb34d5c0d5b0dd606fad80c5edf71737466` **verified**: exists, MIT at that commit,
  reachable only from branch `demo/11-20` (not from `main`), so it could become unreachable; vendor with provenance.
* vLLM 0.33/0.34 pin `torch==2.14.0` and transformers `<5.21`/`<5.23`; the previous project tested on torch 2.15 +
  transformers 4.57.6. All hook code must be re-validated on the GPU stack.
* Math-Verify's timeout uses `signal.alarm` (POSIX, main thread only) or a slow multiprocessing path on Windows.
* CAA targets transformers 4.33 and assumes tuple layer outputs; re-implement, do not vendor.
* llm-decontaminator's judge is the OpenAI API; replace with a local judge.
* numpy 2.5 / scipy 1.18 / zarr 3.4 need Python 3.12.

## 7. Previous repository reuse recommendations

Full details: `docs/PREVIOUS_REPOSITORY_AUDIT.md`. Reuse (with listed fixes): residual capture and steering hooks,
arbitrary-position extraction, tiny-model test fixtures, GPU smoke checks (chat suffix, determinism, alpha=0),
norm-matched random controls, strict GSM8K grader as a cross-check, revision-provenance checks. Discard: GSM8K
row-id splits and correctness-era layer constants. Still-open defects confirmed in code: legacy "generated" mask
predicate, unvalidated token-id conversion, missing grader validation, stale mask after exceptions, CUDA hashing,
31-bit seeds. **No previous probe or direction is a self-correction classifier** (D-046); historical test results
are not imported.

## 8. Architecture decisions and justifications

See `docs/ARCHITECTURE.md`. Main choices: pydantic v2 strict models for configs and records (typo-proof, versioned);
YAML with duplicate-key rejection; one registry that cross-validates and hashes all configs; content-derived ids
over canonical JSON; relative POSIX artifact paths with `test`/`scientific` namespaces; safety gates evaluated into a
plan before any execution; a stage registry where unimplemented stages raise. Deviations from the suggested layout
(added `config/`, `contracts/`, `constraints/`, top-level `cli.py`/`run.py`/`errors.py`/`logs.py`) are justified there.

## 9. Implemented functionality

* Package metadata, optional extras with candidate bounds, console script `selfcorr`, `python -m selfcorr.run`.
* Config loading/validation; dataset, model, profile and experiment registries; adapter registry; alias lookup.
* Exact quota arithmetic (allocations, aggregates, 224 = 7 x 32 layers).
* Data contracts: problem, generation trace, annotation (multi-event), activation, probe/direction, evaluation/steering,
  run manifest; schema versioning with migrations; JSONL/JSON I/O with atomic writes and line-numbered errors;
  cross-record checks (group-disjoint splits, trace/problem split agreement, span offsets, protected training data).
* Stable ids, run ids, artifact layout and path safety.
* Safety gates, dry-run plans, planned run manifests with git/environment/config provenance.
* Structured JSON logging; test-mode network block and offline environment.
* CLI: `list`, `show`, `validate`, `quotas`, `plan`, `run` (gates, then explicit not-implemented failure).
* CI workflow (Ubuntu + Windows, Python 3.11/3.12, suite run twice).

## 10. Explicitly unimplemented

Dataset adapters (all 9 registered, none implemented), deduplication, tiny-model construction, generation,
annotation, activation extraction/storage, probing, directions, steering, optimization, evaluation, statistics,
visualization, job queue, checkpoint/resume logic, archive upload. Pilot and full execution are **not operational**.
`scripts/verify_upstream_pins.py` was written but not run (its checks were performed with equivalent `curl`/Node
calls instead).

## 11. Exact commands executed

All read-only with respect to the system; outputs went to the session scratch directory unless stated.

```text
ls -la; git status                                         # working directory empty, not a repository
which python python3 py git gh nvidia-smi uv pip; python --version; py -0; git --version
powershell: Win32_ComputerSystem memory, Win32_VideoController, Get-PSDrive C
find <Program Files, AppData, ProgramData, HOME> -maxdepth 5 -iname "python*.exe"   # none found
git ls-remote https://github.com/RastinAghighi/Self-Correction-Mechanisms          # no refs
git ls-remote / git clone https://github.com/RastinAghighi/Self-Correction-Steering prev
git clone --filter=blob:none https://github.com/aiejvn/test-time-reasoning ttr
git cat-file -t 269cdeb; git log -1 269cdeb; git branch -r --contains 269cdeb; git show 269cdeb:LICENSE
git clone --depth 1 huggingface/Math-Verify, nrimsky/CAA, lm-sys/llm-decontaminator, huggingface/datatrove
curl https://api.github.com/repos/<14 repos>; git ls-remote HEAD and --tags for each
node tools/hfmeta.mjs ...      # Hub API, treesize, datasets-server splits/info/first-rows (2 rows) for 13 datasets
curl https://huggingface.co/datasets/<repo>/raw/<sha>/README.md    # 13 cards
node tools/stats.mjs ...       # datasets-server /statistics for s1, NuminaMath, DeepMath (HTTP 500),
                               # OpenMathReasoning, MathArena (HTTP 500), Omni-MATH, DeepScaleR Response
curl https://huggingface.co/api/models/<3 models>; raw config.json, generation_config.json, tokenizer_config.json
curl https://pypi.org/pypi/<26 packages>/json; release histories; vllm 0.33.0/0.34.0 requires_dist
printf ... | sha256sum         # golden ids for tests/unit/test_ids.py
node -e '...'                  # /api/<kind>/<repo>/revision/<sha> for all 16 pins: all 200 RESOLVES
curl -L .../uv-x86_64-pc-windows-msvc.zip                          # DENIED by permission system; not retried
```

## 12. Test results

| Command | Result |
|---|---|
| `python -m pip install -e ".[test]" -c constraints/cpu-test.txt` | **not run** (no Python) |
| `python -m pytest -q` (run 1) | **not run**: 0 passed, 0 failed, 0 skipped |
| `python -m pytest -q` (run 2) | **not run** |
| `selfcorr validate` | **not run** |

The suite contains 168 test functions (more cases after parametrization; the exact count is unknown because pytest
never collected it). Because none of it has run, **expect some failures on first execution**; the code was written
without any feedback from an interpreter.

What *was* verified by execution: Hub revision resolution for all 16 pins, the golden SHA-256 values used by
`test_ids.py`, and the character offsets of the synthetic fixture text (computed by hand, re-checked in the test).

## 13. Known bugs, blockers and limitations

1. **Blocker:** tests and CLI never executed (no interpreter).
2. Candidate dependency pins (`constraints/cpu-test.txt`, extras) are unresolved and untested; no lock file.
3. Tiny models exist as configs only; `transformers`/`torch` are not dependencies of Stage 1.
4. Big-Math rows not inspected (gated); DeepScaleR/Big-Math Omni-MATH overlap unverified.
5. `scripts/verify_upstream_pins.py` unexecuted.
6. The project has no license (D-030).
7. `git_state` reports `available: false` for this directory until it becomes a Git repository.

## 14. Deviations from the specification

* Tests were not run (environmental; see above). The specification's "run all tests at least twice" is unmet.
* Dependency pins are candidates, not "reproducible pins for tested dependencies", because nothing could be tested.
* Structure additions listed in section 8. `configs/experiments/` uses one file per slot plus a shared
  `collection_targets.yaml`.
* Slot candidate lists encode the derived constraint (the five non-PM owners share the five remaining active
  discovery datasets); no individual assignment was made.
* GSM8K's train split is marked protected (conservative) pending D-008.

## 15. Unresolved scientific decisions

OPEN: D-001 dataset ownership; D-008 dedup thresholds/allocation; D-014 ambiguous/mixed annotation policy; D-015
event vs trace target; D-019 human acceptance thresholds; D-020 operational generation cap; D-021 extraction
positions; D-023 predictive horizon and negative matching; D-027 regularization/combined layers; D-028 layer
retention; D-024 steering scaling/timing; D-029 optimization objective/budget; D-025 benchmark partition; D-026
statistical power/multiple comparisons; D-041 activation storage format; D-045 Reasoning Gym generators; D-030
project license. DEFERRED: D-050..D-054. Pending validation: D-011 (Qwen3-32B judge), D-012 (Omni-MATH), D-022 (hook
semantics), D-031 (Math-Verify), D-043 (GPU stack). See `docs/RESEARCH_DECISIONS.md`.

## 16. Recommended next step

1. Provide a Python 3.12 interpreter (install it yourself, or allow a sandboxed portable interpreter), then run:
   `python -m pip install -e ".[test]" -c constraints/cpu-test.txt`, `selfcorr validate`, and `python -m pytest -q`
   twice. Fix whatever fails; then replace `constraints/cpu-test.txt` with a full lock.
2. Initialize Git, review, commit and push so CI runs on both platforms.
3. Then roadmap stage 1 (real dataset adapters with bounded network tests) and stage 3 (tiny models, fixtures).

## 17. Git status and risks before committing

* `git status`: not a Git repository. Remote has no refs. Nothing committed or pushed.
* Before the first commit: run the suite; choose a license (D-030); review that configs name team members (they do,
  by the specification's roles) and contain no credentials (`.env.example` has empty values; hygiene tests check
  this); confirm no artifacts are present (none were created).

## 18. Verdict

**NO-GO.** All Stage 1 deliverables are written, but the required tests were never executed, so none of the
implemented functionality is verified. This becomes a candidate for GO once the suite passes twice on a supported
interpreter (and in CI) without weakening any test.
