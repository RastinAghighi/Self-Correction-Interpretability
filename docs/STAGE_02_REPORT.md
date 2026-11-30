# Stage 2 Report: Real Dataset Integration, Validation and Provisioning Infrastructure

Date: 2026-11-26. Base: commit `0274949` ("Complete Stage 1 infrastructure and verification"). Nothing was committed
or pushed. Stage 3 was not started.

## 1. Initial repository and CI state

* `HEAD = origin/main = 0274949a83ec2032c24278175e15b56edace03f4`, clean working tree.
* GitHub Actions `cpu-tests` on `0274949`: **success** on all four jobs (ubuntu/windows x Python 3.11/3.12), both test
  runs, configuration validation and the "no research libraries" check.
* Local baseline before changes: `321 passed` (Python 3.12.10, `.venv`).

## 2. Implemented architecture

A configuration-driven data layer (`src/selfcorr/data/`), detailed in `docs/ARCHITECTURE.md` ("Data layer"):

* **Access paths, never substituted for one another:**
  * `HubSource`: live, metered, bounded reads at the pinned revision;
  * `SnapshotSource`: provisioned files on disk;
  * `FixtureSource`: offline test files, records marked synthetic;
  * local procedural generation (Reasoning Gym).
  A failed live read raises (exit 5); nothing ever falls back to fixtures.
* **Byte safety:** a `ByteMeter` wraps the fsspec range fetcher and refuses any request that would exceed the budget
  *before* it is sent. Parquet reads are planned from footers (bytes per row group and column). Heavy reference-trace
  and test columns are skipped while sampling. Text formats are read in sequential, non-overlapping chunks.
* **Adapters:** one config-driven `TableAdapter`, plus 8 dataset-specific adapters (`docs/DATASET_ADAPTER_GUIDE.md`).
  The config `data_files` declare every dataset's real file layout per config/split.
* **Answer validation:** Math-Verify 0.9.0 in a persistent `spawn` worker with per-item timeouts and restart on hang.
  Every answer gets one of 11 labelled statuses.
* **Eligibility:** every record is accepted, rejected, quarantined or unsupported, always with reasons and flags.
  Required exclusion rules quarantine; proposed rules only flag.
* **Standardization:** produces `ProblemRecord` **v2** (migration from v1 registered). Protection, role and clearance
  are derived from the registry, and every record is re-checked against it.
* **Storage:** revision- and adapter-version-keyed directories, atomic checksummed JSONL shards and checkpoints, a
  resumable SQLite work database (grouping, duplicate tracking), and a `DatasetManifest` written last. A refresh
  renames the old directory and never deletes it.
* **Provisioning:** a plan (files, sizes, LFS SHA-256) plus `snapshot_download`, gated by explicit authorization, a
  byte budget and a disk check, with post-download verification.
* **Stage 3 interface:** `dedup_candidates` (registry-derived protection, exact-text hash).
* **CLI:** `selfcorr dataset list|inspect|sample|validate|prepare|provision|status|report|parity`.

## 3. Files

**New:**
* `src/selfcorr/data/{access,answers,budget,dedup_interface,eligibility,pipeline,provision,readers,standardize,store}.py`
* `src/selfcorr/data_cli.py`
* `src/selfcorr/contracts/dataset_manifest.py`
* `src/selfcorr/testing/dataset_fixtures.py`
* `tests/unit/test_data_{adapters,answers,cli,readers_access,store_protection}.py`
* `tests/unit/test_reasoning_gym_library.py`
* `tests/realdata/test_upstream_datasets.py`
* `constraints/data-test.lock.txt`
* `docs/{STAGE_02_REPORT,DATASET_ADAPTER_GUIDE,DATASET_PROVISIONING_GUIDE,DATASET_VALIDATION_MATRIX}.md`

**Modified:**
* `src/selfcorr/{__main__,cli,errors}.py`
* `src/selfcorr/config/{registry,schema}.py`
* `src/selfcorr/contracts/{__init__,problem}.py`
* `src/selfcorr/data/adapters.py` (rewritten)
* `src/selfcorr/orchestration/stages.py`
* all 14 `configs/datasets/*.yaml`
* `pyproject.toml`, `constraints/cpu-test.txt`, `.gitignore`, `.github/workflows/cpu-tests.yml`, `README.md`
* `docs/{ARCHITECTURE,DATASET_REGISTRY_AUDIT,IMPLEMENTATION_ROADMAP,RESEARCH_DECISIONS,TESTING_STRATEGY,UPSTREAM_CODE_AUDIT}.md`
* tests: `conftest.py`, `test_contracts.py`, `test_safety_gates.py`, `test_stages_and_provenance.py`,
  `integration/test_plan_every_dataset.py`

## 4. Dependencies

**Added** (new optional extras; the core install is unchanged):
* `data`: `huggingface_hub==2.4.0` (Apache-2.0) and `pyarrow==26.0.1` (Apache-2.0);
* `verify`: `math-verify==0.9.0` (Apache-2.0; brings `latex2sympy2_extended==1.11.0` (MIT), `sympy==1.14.0`,
  `antlr4-python3-runtime==4.13.2`);
* `procedural`: `reasoning-gym==0.1.25` (Apache-2.0).

All pins were at least two weeks old. Full tested lock: `constraints/data-test.lock.txt`. No torch, transformers,
vLLM, `datasets`, TensorFlow or JAX was installed; a CI step asserts this.

**Not added, deliberately:**
* `datasets`: its streaming row limits do not bound network bytes, and pyarrow gives exact planning.
* `evalplus`: 0.3.1 hard-requires transformers, openai, anthropic and google-generativeai.

**Incompatibility found:** `reasoning-gym==0.1.25` pins `pycosat==0.6.6`, which is published as a source tarball only.
Installation fails on Windows without a C compiler. Installing MSVC (global software) was not done, and no stub was
introduced. On Linux, pycosat builds with gcc; the new CI `data-extras` job installs `procedural` on Ubuntu.

## 5. Adapter status (all 14)

All 14 adapters are implemented and fixture-tested. 12 are validated against real upstream rows. Two are BLOCKED:
* Big-Math: gated;
* Reasoning Gym: platform (pycosat). Its conversion is fixture-tested; official generation and scoring run only where
  the library installs.

Full per-dataset status: `docs/DATASET_VALIDATION_MATRIX.md`.

## 6. Real upstream retrieval

Bounded samples via `python -m selfcorr dataset sample <id> --online --limit 100` (head), plus seeded `spread`
samples for 5 multi-file datasets. Every pinned revision verified through `HfApi.dataset_info`; no revision
discrepancy. Data root outside the repository; 12.7 MB of standardized records and reports.

Downloaded bytes per run: 66 KB (MathArena) to 150 MB (s1 spread). Totals:
* final validation run: about 0.24 GB;
* all exploratory and repeated runs this stage: under 1 GB.

## 7. Schema discrepancies vs the Stage 1 audit (now fixed in configs/adapters)

* **DeepScaleR:** the CSV index header is `""`, not `"Unnamed: 0"`.
* **OpenMathReasoning:** `generated_solution` was mapped as a reference solution but holds model traces.
* **MathArena:** `problem_idx` is not unique across competitions; the id is now `competition#problem_idx`.
* **s1:** answer keys vary by source, and 30-38% of sampled rows have no answer.
* **LEMMA:** corrupted duplicate tails in 1-3% of rows.
* **NuminaMath:** some answers are upstream-corrupted.

Details: `docs/DATASET_REGISTRY_AUDIT.md` ("Stage 2 corrections").

## 8. Validation and eligibility statistics

Sample statistics only; full tables in `docs/DATASET_VALIDATION_MATRIX.md`.

| Dataset | Head sample result |
|---|---|
| NuminaMath | 40 accepted / 58 unsupported (55 proofs) / 2 rejected |
| DeepMath | 96 / 4 unsupported |
| s1 | 57 accepted / 30 rejected (missing answer) / 7 quarantined (8 Omni-MATH tags) / 6 unsupported |
| DeepScaleR | 99 / 1 quarantined |
| MathScaleQA | 94 / 6 quarantined (ambiguous) |
| OpenMathReasoning | 382 / 8 / 10 of 400 |
| Omni-MATH | 95 / 3 / 2 |
| GSM8K | 200 / 0 |
| MATH-500 | 100 / 0 |
| MathArena | 100 / 0 |
| LEMMA | 97 / 3 rejected |
| HumanEval+ | 100 (unit tests; never executed) |

Within-dataset duplicate question texts observed: LEMMA 1. All samples re-validated with `dataset validate`:
0 problems.

## 9. Math-Verify integration

**Equivalence tests pass for:**
* integers;
* fractions vs decimals (1/2 = 0.5);
* algebraic forms (x²+2x+1 = (x+1)²);
* symbolic forms (√2/2 = 1/√2);
* boxed answers;
* LaTeX thousands separators;
* tuples and sets.

0.333 ≠ 1/3 at 6-digit rounding, as expected.

**Behaviour found:**
* The default `fallback_mode` returns the raw string for malformed input; `no_fallback` is used instead.
* `(b^3/4, b)` parses as an open interval, while `\left(\frac{b^3}{4}, b\right)` does not parse.
* Matrices parse.
* `\mathbb{C}(t)`, perpendicularity statements and prose do not parse.

Parse rates on real samples: 0.875-1.000. Disjunctive and list references are quarantined, not accepted.
Parseability is documented and tested as **not** correctness. A timeout test kills a hung worker and serves the next
request from a fresh worker.

**Correction:** an early exploratory probe in this session claimed pmatrix answers do not parse. That probe was
written through a shell heredoc that collapsed backslashes. The unit test caught it, and pmatrix answers do parse.

## 10. Reasoning Gym

* **Implemented:**
  * configuration-driven `validation_generators`: 6 math families, size 20, seed 1 (provisional, D-061; the research
    distribution stays OPEN, D-045);
  * stable ids `name:<config digest>:<index>`;
  * template groups `reasoning_gym:<family>`;
  * pinned-version check;
  * the official `score_answer` self-check.
* **Tested:** entry conversion (official format).
* **Not executed here:** generation, reproducibility (same seed), seed variation and official scoring. These tests
  exist (`test_reasoning_gym_library.py`, `tests/realdata`) and skip as **BLOCKED (platform)** on Windows.
* **Finding:** the package's `__version__` is `0.1.19` although the distribution is 0.1.25.

## 11. Cache and resume verification

Each behaviour below is covered by a test that passed:
* **Interrupted full preparation:** a simulated crash after 5 records with 2-record shards does not leave a manifest.
  A plain re-run is refused with "use --resume". `--resume` produces output identical to an uninterrupted run, with no
  lost or duplicated records.
* **Grouped (OpenMathReasoning) resume:** no duplicate groups.
* **Refresh:** renames the old directory and keeps its manifest.
* **Isolation:** different revisions and adapter versions get different paths.
* **Integrity:** shard checksum tampering is detected.
* **Atomicity:** writes leave no partial shard.
* **Safety refusals:** a disk budget refusal, and incomplete-run reporting in `dataset status`.

Real-data repeatability: two seeded spread runs of s1 produced identical id/status hashes.

## 12. Protected-evaluation safety tests

Protection cannot be bypassed through:
* **Row metadata:** an Omni-MATH fixture row says `protected_evaluation: false`, and the record is still protected.
* **Serialized records:**
  * a forged record keeping its role fails record validation;
  * a forged record with its role stripped fails `check_problem_against_registry` in reload and merge;
  * tampered shards fail checksums, and the bad record is reported by `dataset validate`.
* **Configuration roles:** the locked protected list (Stage 1B).
* **Alternate entry points:** `standardize` is the only record constructor, adapters cannot set protection, and
  `model_construct` is banned in `src/` by a hygiene test.
* **Dataset merging:** `dedup_candidates` re-derives protection from the registry.
* **Manual CLI arguments:** no flag can change a role or protection; `run` on protected data is still refused.

Clearance:
* All discovery records are `not_cleared`, and manifests are `not_cleared_pending_dedup`.
* `cleared` requires a duplicate group and the future Stage 3 gate.
* s1 Omni-MATH-tagged rows are quarantined, and metadata quarantine is documented as **not** deduplication (D-065).

## 13. Network and resource safety

* The default suite still blocks sockets (and now DNS); live reads under the block raise `DataAccessError`, write
  nothing and never fall back.
* Online operations need explicit `--online`, `parity --online` or provision `--authorize-download`.
* The data client is dataset-only: no model API is used, and `snapshot_download` uses `repo_type="dataset"`.
* **Byte budget:**
  * refused before sending (DeepMath R1 column chunk);
  * s1 spread refused a 247 MB row group, then the fix skips and records row groups that cannot fit;
  * full downloads are refused without authorization or with too small a budget.
* **Retries:**
  * bounded (first attempt plus `max_retries`);
  * auth failures are not retried;
  * budget errors are never retried or relabelled (a mutation-tested regression);
  * error classification works without huggingface_hub installed (a bug found in the core-only environment).
* **Tokens:** scrubbed from messages; never logged or stored.
* **Location:** real data must live outside the repository.

## 14. DTM-facing commands

```bash
python -m selfcorr dataset list
python -m selfcorr dataset inspect deepmath [--online]
python -m selfcorr dataset sample deepmath --online --limit 100 [--strategy spread --seed 7] [--max-bytes 200MB]
python -m selfcorr dataset sample reasoning_gym                       # local generation (Linux)
python -m selfcorr dataset validate deepmath
python -m selfcorr dataset provision deepmath [--authorize-download --max-download-gb 3]
python -m selfcorr dataset prepare deepmath [--dry-run | --resume | --refresh]
python -m selfcorr dataset status [deepmath]
python -m selfcorr dataset report [--out matrix.md]
python -m selfcorr dataset parity humanevalplus --online
```

Exit codes: 0 ok, 2 configuration/data error, 3 safety or budget refusal, 4 not implemented, 5 upstream
blocked/unavailable. `--data-root` or `SELFCORR_DATA_ROOT` is required, and must be outside the repository.

## 15. Installation and testing commands

```bash
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[test,data,verify]" -c constraints/cpu-test.txt
.venv/Scripts/python.exe -m pytest -q -ra                         # offline suite (twice)
.venv/Scripts/python.exe -m pytest -m network tests/realdata -rs  # real-data suite (explicit)
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv-core
.venv-core/Scripts/python.exe -m pip install -e ".[test]" -c constraints/cpu-test.txt
.venv-core/Scripts/python.exe -m pytest -q                        # minimal environment
```

`selfcorr.exe` was blocked by the Windows Application Control policy after being rewritten by pip. `python -m
selfcorr` is equivalent and was used throughout. Not bypassed.

## 16. Offline test results

* **Collected:** 432 cases. 417 selected by the default suite; 15 network cases deselected.
* **Source:** 251 test functions across unit, integration and realdata.
* **Full environment (`test,data,verify`):**
  * run 1: **417 passed, 1 skipped, 0 failed, 0 warnings** (32.0 s);
  * run 2: **417 passed, 1 skipped, 0 failed, 0 warnings** (33.3 s).
  * The skip is `test_reasoning_gym_library.py`, BLOCKED: reasoning-gym is not installable here.
* **Core-only environment (`test`):** 348 passed, 70 skipped (every skip names its missing extra), 0 failed.

**Failures found and fixed during the stage** (each fix has a regression test; the key ones were mutation-checked):
1. Per-line remote JSONL reads re-fetched blocks: 26.2 MB for a 0.45 MB file. Now 1 request.
2. LEMMA answers lost because `output` was skipped as a heavy column.
3. `with_retries` relabelled and retried budget errors.
4. Error mapping required huggingface_hub.
5. The data-root safety check was masked by a dependency error.
6. `dataset validate` crashed on malformed cached records.
7. Source files leaked (ResourceWarnings). `error::ResourceWarning` is now enforced.
8. `__main__.py` lacked the `spawn` guard, so the worker re-ran the CLI.
9. Unread trace counts were reported as 0.
10. Ambiguous multi-number MathScaleQA answers were accepted.
11. The OpenMathReasoning solution mapping was wrong (209 MB down to 35 MB).

Stage 1 tests legitimately updated:
* round-trip version assertion (problem schema v2);
* the adapter-status test;
* the first-unimplemented-stage roadmap number.

Mutation checks: 6 of 6 key defences are killed by the suite.

## 17. Real-data integration results

`python -m pytest -m network tests/realdata -rs`: **13 passed, 2 skipped** (the final run, after the last code
change; earlier runs in this stage gave the same result).

**Passed:**
* the 12 accessible Hub datasets (25-row spread samples, 200 MB budget);
* the HumanEval+ parity test.

**Skipped (BLOCKED):**
* Big-Math: gated, no `HF_TOKEN`;
* Reasoning Gym: platform.

HumanEval+ parity: **164/164 tasks identical** to the official EvalPlus v0.1.10 release. The release SHA-256
`272720b9...` is pinned.

## 18. Licensing and access blockers

* **Big-Math-RL-Verified:** gated. The user must accept the terms with their own Hub account and provide
  `HF_TOKEN`. The terms were not read or accepted on the user's behalf, and no data was downloaded.
* **MathScaleQA:** CC-BY-NC-4.0.
* **MathArena:** CC-BY-NC-SA-4.0.
* **Raw rows:** none from any dataset were committed. Fixtures are invented; docs contain only aggregates.
* **MATH-500:** license still unconfirmed.
* **DeepSeek model:** Llama 3.1 terms apply (Stage 1B).
* **Project license:** still undecided (D-030); no third-party code was copied.

## 19. Unresolved issues and scientific decisions

**OPEN:**
* D-001 dataset ownership;
* D-008 dedup thresholds;
* D-045 Reasoning Gym research distribution;
* D-055 annotation context;
* D-057 MCQ eligibility;
* D-058 proof-only problems;
* D-059 disjunctive and list reference answers;
* D-060 model-generated references.

Engineering:
* Reasoning Gym unvalidated on real generation.
* Big-Math unvalidated on real rows.
* Full provisioning never executed at scale.
* OpenMathReasoning grouping not observed in the bounded real samples (verified via exact-match queries and fixtures).
* Sample statistics are biased: head samples come from first files.
* The CI `data-extras` job has not run yet (no push).

## 20. Git status and commit readiness

* `HEAD 0274949`.
* 39 files modified and 24 new paths, all text. The largest is about 28 KB.
* No data, cache, binary or SQLite files, and no secrets (scanned).
* `.venv/` and `.venv-core/` are ignored.
* Git for Windows (`core.autocrlf`) warns about CRLF conversion on checkout. This is harmless; adding a
  `.gitattributes` with `* text=auto eol=lf` is optional.
* **Safe to commit** after review. Nothing was committed or pushed.

## 21. Recommended next stage

Stage 3: global deduplication and the protected-evaluation registry, consuming `dedup_candidates`.
1. Provision the small protected sets on the RunPod volume, then the discovery sets.
2. Exact-hash, then MinHash, then semantic dedup with protected precedence.
3. Assign `duplicate_group_id`.
4. Implement the clearance gate.

Before that, run the CI `data-extras` job (it validates Reasoning Gym on Linux), and decide D-001, D-008 and
D-057-D-060.

## Verdict

**CONDITIONAL GO.**
* All mandatory offline tests pass twice in the full environment, and also pass in the core-only environment.
* All **accessible** real-data adapter tests pass (12 datasets + parity).
* No large or unauthorized downloads took place, and no research computation was performed.
* The repository is safe to commit.

Conditions:
1. **Big-Math-RL-Verified needs user action.** Accept the dataset terms with your own Hugging Face account and set
   `HF_TOKEN`, then run `python -m pytest -m network tests/realdata -k big_math -rs`. Until then its adapter is
   validated only against a fixture built from the card's schema.
2. **Reasoning Gym needs Linux.** It must pass `test_reasoning_gym_library.py` and the realdata test there (CI
   `data-extras` on Ubuntu, or RunPod), because `pycosat` cannot be installed on this Windows machine.
3. **CI must go green.** After the commit, both CI jobs must pass on Ubuntu and Windows.

Full dataset provisioning is implemented and tested offline but **has not been executed at scale**.
