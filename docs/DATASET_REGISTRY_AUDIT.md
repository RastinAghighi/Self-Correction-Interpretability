# Dataset Registry Audit

Audit date: 2026-11-26. Machine-readable versions of everything below live in `configs/datasets/*.yaml`.

## Method and limits

Only metadata and tightly bounded samples were retrieved. No dataset was downloaded.

| Source of evidence | What it gave | Calls |
|---|---|---|
| Hub API `GET /api/datasets/<repo>` | current `sha`, `lastModified`, `gated`, `cardData.license`, file list | 1 per dataset |
| Hub API `GET /api/datasets/<repo>/treesize/main` | total repository bytes | 1 per dataset |
| Hub API `GET /api/datasets/<repo>/revision/<sha>` | confirms each pinned commit resolves (all 13 did) | 1 per dataset |
| `raw/<sha>/README.md` | dataset card at the pinned revision | 1 per dataset |
| datasets-server `/splits`, `/info` | configs, splits, row counts, features, download size | 2 per dataset |
| datasets-server `/first-rows` | first 2 rows of the first split (truncated to 400 chars per field, kept only in a scratch directory) | 1 per dataset |
| datasets-server `/statistics` | value frequencies of low-cardinality columns (source composition) | selected datasets |
| GitHub API + `git ls-remote` | repository license, default-branch HEAD, tags | upstream repos |

Limits:

* "Verified" below means "read from the authoritative source at the pinned revision". It is not legal review.
* Row counts are as published. **Unique question counts were not measured** for any dataset (that requires full
  downloads and is roadmap stage 2), except where a card states one.
* datasets-server indexes very large datasets partially; partial results are labelled.
* Big-Math-RL-Verified is gated: no rows or card body could be read without an authenticated, terms-accepted token.
* Nothing was executed against downloaded data. Adapter field mappings are derived from schemas and two sample rows.

## Summary

| Registry id | Role | Hub repo @ pinned revision | Rows (published) | License | Gated | Approx. download |
|---|---|---|---:|---|---|---:|
| `numinamath_1_5` | discovery | `project-numina/NuminaMath-1.5` @ `1b05109f9e5c` | 896,215 | Apache-2.0 | no | 0.53 GB |
| `deepmath_103k` | discovery | `zwhe99/DeepMath-103K` @ `5cf055d1fe3d` | 103,022 | MIT | no | 2.14 GB |
| `s1_full59k` | discovery | `simplescaling/data_ablation_full59K` @ `aa735bbf5129` | 58,986 (card) | Apache-2.0 | no | 5.83 GB |
| `deepscaler_difficulty` | discovery | `lime-nlp/DeepScaleR_Difficulty` @ `1124ab7e991b` | 40,308 (Difficulty Score) | MIT | no | 17.0 GB repo; one CSV needed |
| `big_math_rl_verified` | discovery | `SynthLabsAI/Big-Math-RL-Verified` @ `c75d2f117cdd` | 251,122 (card yaml) | Apache-2.0 | **yes** | 0.03 GB |
| `mathscaleqa_2m` | discovery | `fdqerq22ds/MathScaleQA-2M` @ `47b0f2b552e3` | 1,999,906 | **CC-BY-NC-4.0** | no | 2.20 GB |
| `reasoning_gym` | discovery | procedural, `reasoning-gym==0.1.25` (tag commit `21e6d2a9a581`) | n/a | Apache-2.0 | n/a | package only |
| `openmathreasoning` | backup | `nvidia/OpenMathReasoning` @ `d3d086647557` | 5,678,317 solution rows; ~306K unique problems (card) | CC-BY-4.0 | no | 49.5 GB |
| `omni_math` | classifier eval | `KbsdJames/Omni-MATH` @ `40ba231d8f16` | 4,428 | Apache-2.0 (HF card) | no | 7.5 MB |
| `gsm8k` | steering eval | `openai/gsm8k` @ `740312add88f` | 7,473 train / 1,319 test | MIT | no | 2.7 MB |
| `math500` | steering eval | `HuggingFaceH4/MATH-500` @ `6e4ed1a2a79a` | 500 | **none stated** | no | 0.45 MB |
| `matharena_final_answer` | steering eval | `MathArena/final_answer_comps` @ `b37225dbec00` | 139 | **CC-BY-NC-SA-4.0** | no | 35 KB |
| `lemma` | steering eval | `panzs19/LEMMA` @ `7ff8683da502` | 88,904 | CC-BY-4.0 | no | 87 MB |
| `humanevalplus` | steering eval | `evalplus/humanevalplus` @ `d32357cf319e` | 164 | Apache-2.0 | no | 2.9 MB |

Full 40-hex revisions are in the configs. All 13 Hub revisions plus the 3 model revisions were re-resolved through
`/revision/<sha>` on 2026-11-26.

## Cross-dataset contamination findings

| Finding | Evidence | Status | Consequence |
|---|---|---|---|
| s1 Full59K contains Omni-MATH problems | datasets-server `/filter` (Stage 1B) over the **indexed 36,154 of 58,986 rows (61%)**: 2,566 rows with `source_type = KbsdJames/Omni-MATH`. Bounded check: of 24 tagged rows sampled at even offsets, 21 were retrieved and **16 matched an Omni-MATH problem exactly** after text normalization (Omni-MATH `/search`, top 5); the other 5 were not confirmed (a search-ranking limit, not evidence of distinctness); the 21 were distinct questions. | **VERIFIED** (source tag + sample). 2,566 is a lower bound on tagged rows, not a count of unique duplicates | Required exclusion rule `protected_omni_math`; untagged duplicates and unindexed rows are unknown, so global dedup must still run. |
| s1 contains MATH problems (`qfq/openaimath/*`, 7,365+ rows) | same statistics | VERIFIED (source); overlap with MATH-500 specifically unverified | MATH-500 is a MATH test subset: dedup with protected precedence. |
| s1 contains non-math tasks (science, crossword, coding, English) | `cot_type` statistics | VERIFIED | Proposed exclusion `non_math`; scope decision pending. |
| MathScaleQA contains GSM8K questions | first row is GSM8K train #0 (Natalia's clips) | VERIFIED (one row) | Dedup against GSM8K. |
| LEMMA is built from GSM8K and MATH **train** | dataset card | VERIFIED (card) | Overlaps GSM8K train / MATH train; affects D-008 and its role as a benchmark. |
| OpenMathReasoning includes `MATH_training_set` problems | statistics (partial cot split): 9,112 rows | VERIFIED (partial) | Backup only; dedup if activated. |
| NuminaMath-1.5 includes `amc_aime` (5,872) and olympiad sources | card table and statistics | VERIFIED (source) | Possible overlap with MathArena (2025 competitions) and Omni-MATH; unverified. |
| DeepScaleR aggregates AIME/AMC/Omni-MATH/STILL | upstream `agentica-org/DeepScaleR-Preview-Dataset` card @ `b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29` lists AIME 1984-2023, AMC pre-2023, the Omni-MATH dataset and the STILL dataset (Stage 1B; Stage 1 had this as unverified) | **VERIFIED at source level**; row overlap unmeasured | Dedup with protected precedence. |
| Big-Math aggregates sources possibly including Omni-MATH, MATH, GSM8K | gated; not inspectable | **UNVERIFIED** | Check on first authenticated access. |
| DeepMath-103K claims semantic decontamination against "common benchmarks" | card | claim only | Benchmark list not confirmed to include our protected sets. |

Global deduplication (roadmap stage 2) is mandatory before any split assignment: these findings are lower bounds.

## Per-dataset details

Each section lists: source and repositories; configs/splits; size vs unique count; question/answer fields;
traces and solutions; difficulty/topic metadata; license; revision; download; quality and contamination; streaming;
transformations; unresolved issues.

### 1. NuminaMath-1.5 (`numinamath_1_5`, discovery)

* **Source:** https://huggingface.co/datasets/project-numina/NuminaMath-1.5. The card's "Repository" field is empty; it links a PDF report in `project-numina/aimo-progress-prize`. No separate code repository registered.
* **Configs/splits:** `default` / `train`.
* **Size:** 896,215 rows (datasets-server, partial=false; equals the card's source table). Unique count unmeasured.
* **Fields:** question `problem`; answer `answer` (special values `proof` and `notfound`); reference solution `solution`.
* **Traces:** none (CoT reference solutions only).
* **Metadata:** `problem_type` (domain), `question_type` (MCQ / proof / math-word-problem), `source`, `synthetic`, `problem_is_valid`, `solution_is_valid`. No difficulty.
* **Statistics:** `question_type`: 631,522 word problems, 146,449 MCQ, 110,998 proofs; `synthetic`: 311,660 true; `problem_is_valid`: 30,377 Incomplete, 5,219 NaN, 1,105 multi-problem, 158 not-a-problem.
* **License:** Apache-2.0 (cardData + card text). Verified.
* **Revision:** `1b05109f9e5c1ad06c0663519502416c30b300f8` (Hub lastModified 2026-01-29).
* **Download:** 531 MB, 3 parquet shards.
* **Quality/contamination:** proofs and `notfound` answers cannot be graded by Math-Verify (proposed exclusion); MCQ format needs an answer policy; competition sources may overlap protected sets.
* **Streaming:** expected (parquet). Not exercised.
* **Transformations:** row id = row index; exclusion rules `unverifiable_answer`, `invalid_problem` (proposed).
* **Unresolved:** eligibility of MCQ and synthetic rows.

### 2. DeepMath-103K (`deepmath_103k`, discovery)

* **Source:** https://huggingface.co/datasets/zwhe99/DeepMath-103K; code https://github.com/zwhe99/DeepMath (MIT, HEAD `0d97187a17b0e1b54ecef109c43a904b50c99506`).
* **Configs/splits:** `default` / `train`.
* **Size:** 103,022 rows (partial=false). Unique count unmeasured (card claims novelty/uniqueness).
* **Fields:** question `question`; answer `final_answer`.
* **Traces:** three DeepSeek-R1 solutions per row (`r1_solution_1..3`). These are R1 traces, not our subject model's.
* **Metadata:** `difficulty` (float; card: mostly levels 5-9), `topic` (hierarchical string, e.g. `Mathematics -> Precalculus -> Limits`).
* **License:** MIT (cardData; GitHub MIT). Verified.
* **Revision:** `5cf055d1fe3d7a2eb19719ac020211469736ae44` (lastModified 2025-05-29).
* **Download:** 2.14 GB over 10 parquet shards, dominated by R1 solutions; column projection should avoid them (untested).
* **Quality/contamination:** card (2025-05-08) reports 48 answer-leaking hints fixed; decontamination claimed against unnamed common benchmarks. datasets-server `/statistics` returned HTTP 500, so no distribution check.
* **Streaming:** expected.
* **Transformations:** row id = row index.
* **Unresolved:** none beyond global dedup.

### 3. s1 Full59K (`s1_full59k`, discovery)

* **Source:** https://huggingface.co/datasets/simplescaling/data_ablation_full59K; code https://github.com/simplescaling/s1 (Apache-2.0, HEAD `77272c6e925d610257a50b520bad15330b513389`).
* **Configs/splits:** `default` / `train`.
* **Size:** 58,986 rows per the card's `dataset_info`. datasets-server reports 36,154 because its index is partial. Unique count unmeasured.
* **Fields:** question `question`; **no answer column**: the answer sits in `metadata`, a *Python-literal* dict string (e.g. `"{'answer': '38', 'subject': ..."`), which needs `ast.literal_eval` (never `eval`). Its key layout per `source_type` is unverified beyond the first row. Reference solution `solution`.
* **Traces:** `thinking_trajectories` (list of strings) and `attempt`. Generator model not stated on the card (unverified).
* **Metadata:** `cot_type` (math/science/english/crossword/coding/health science), `source_type` (upstream dataset name).
* **License:** Apache-2.0 (cardData; GitHub Apache-2.0). Rows come from upstream datasets with their own terms.
* **Revision:** `aa735bbf5129eb7948ee528438a0554fb1eb1585`.
* **Download:** 5.83 GB, 19 parquet shards.
* **Quality/contamination:** **contains Omni-MATH (verified)**, MATH, AIME 1983-2024, GPQA, OlympiadBench, TheoremQA, AGIEval; non-math rows.
* **Streaming:** expected.
* **Transformations:** required exclusion `protected_omni_math`; proposed exclusion `non_math`; answer extraction from `metadata`.
* **Unresolved:** reference-answer reliability per `source_type`.

### 4. DeepScaleR Difficulty (`deepscaler_difficulty`, discovery)

* **Source:** https://huggingface.co/datasets/lime-nlp/DeepScaleR_Difficulty; code reference https://github.com/uscnlp-lime/verl (not inspected).
* **Configs/splits:** `Difficulty Score` / `train` (problem level, registered) and `Response` / `train` (Qwen2.5-Math-7B responses; ~17 GB CSV; not registered).
* **Size:** 40,308 problems. **Below the 50,000 initial pool target, and not expandable from this source** (D-004).
* **Fields:** question `problem`; answer `ground_truth`; row id column `Unnamed: 0`.
* **Traces:** only in the unregistered `Response` config (Qwen2.5-Math-7B, not our model).
* **Metadata:** `solved_percentage` (card: d = 100 x (1 - successes/128) for Qwen2.5-Math-7B, T=0.6, top-p 0.9, 4096 tokens). The column name suggests a solve rate while the card describes a difficulty; direction must be confirmed.
* **License:** MIT (cardData). Upstream DeepScaleR component licenses not reviewed.
* **Revision:** `1124ab7e991b3b3fd71a7aaf4f5a17aab1f3a6a5`.
* **Download:** the repo is 17.0 GB, but only `Qwen2.5-Math-7B--deepscaler--difficulty.csv` is needed (size not individually checked).
* **Quality/contamination:** suspected (unverified) inclusion of Omni-MATH/AIME/AMC problems.
* **Streaming:** unverified (CSV).
* **Unresolved:** pool feasibility.

### 5. Big-Math-RL-Verified (`big_math_rl_verified`, discovery)

* **Source:** https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified (gated `auto`).
* **Configs/splits:** `default` / `train` (from cardData).
* **Size:** 251,122 rows (cardData `dataset_info`; not cross-checked because datasets-server returned 401).
* **Fields (from cardData only):** `problem`, `answer`, `source`, `domain` (list), `llama8b_solve_rate`.
* **Traces/solutions:** none listed.
* **Metadata:** `domain`, `source`, `llama8b_solve_rate` (Llama-3.1-8B, not our model).
* **License:** Apache-2.0 (cardData). Gated access terms not read.
* **Revision:** `c75d2f117cddfecb6bd08756e61e508e59732b21`.
* **Download:** 32 MB, one parquet shard.
* **Quality/contamination:** no rows inspected; aggregation sources unverified.
* **Unresolved:** a terms-accepted HF token must be provisioned for the owner and for integration tests.

### 6. MathScaleQA-2M (`mathscaleqa_2m`, discovery)

* **Source:** https://huggingface.co/datasets/fdqerq22ds/MathScaleQA-2M, a **third-party reproduction** of MathScale (arXiv 2403.02884) generated with GPT-3.5-0613. Not an official Microsoft release.
* **Configs/splits:** `default` / `train`.
* **Size:** 1,999,906 rows. Near-duplicates likely; unmeasured.
* **Fields:** `prompt` (Alpaca template wrapping the question) and `completion` (GPT-3.5 solution). **No answer column.**
* **License:** **CC-BY-NC-4.0** (non-commercial). OpenAI terms may also bear on reuse.
* **Revision:** `47b0f2b552e32417a17e6bfed2837aaf8005d83b`.
* **Download:** 2.20 GB single JSONL.
* **Quality/contamination:** reference answers are model outputs, so "correctness" means agreement with GPT-3.5; GSM8K content present.
* **Streaming:** expected (line-based JSONL); no shard-level partial download.
* **Unresolved:** policy for model-generated reference answers.

### 7. Reasoning Gym (`reasoning_gym`, discovery, procedural)

* **Source:** https://github.com/open-thought/reasoning-gym (Apache-2.0). PyPI `reasoning-gym` 0.1.25 (uploaded 2026-03-28) = tag `v0.1.25` at `21e6d2a9a581b3e11aafe711abfd37402f8482d5`. `main` HEAD on 2026-11-26: `5aea50d292a6427f12c63c77873ec8ae945cd2c0` (unreleased changes since the tag).
* **Size:** procedural; determined by configured generators (none yet, D-045).
* **Fields:** items expected as `question` / `answer` / `metadata`, scored by the dataset's own `score_answer` (from upstream documentation; **not executed**).
* **Quality:** many tasks are not mathematics and have no single canonical answer; Math-Verify does not apply.
* **Unresolved:** generator selection, configuration and seeds.

### 8. OpenMathReasoning (`openmathreasoning`, backup)

* **Source:** https://huggingface.co/datasets/nvidia/OpenMathReasoning.
* **Configs/splits:** `default` / `cot` 3,201,061, `tir` 1,718,466, `genselect` 565,620, `additional_problems` 193,170.
* **Published size vs unique:** 5.68M solution rows vs about **306K unique problems** with solutions plus 193K problem-only rows (card; the earlier 540K figure was a pipeline-start count).
* **Fields:** `problem`, `expected_answer`, `generated_solution`, `problem_type` (`has_answer_extracted` / `no_answer_extracted` / `converted_proof`), `problem_source`, `generation_model` (DeepSeek-R1 / QwQ-32B), `pass_rate_72b_tir`, `inference_mode`, `used_in_kaggle`.
* **License:** CC-BY-4.0 (attribution).
* **Revision:** `d3d08664755704f422af97d43a7ff0ded4bd95df`.
* **Download:** 49.5 GB, 220+ parquet shards. Never download all shards to build a question pool.
* **Quality:** `expected_answer` is a majority vote when no answer was extracted; contains MATH training problems.
* **Role:** backup only; requires `--use-backup` and an assigned experiment.

### 9. Omni-MATH (`omni_math`, external classifier evaluation, protected)

* **Source:** https://huggingface.co/datasets/KbsdJames/Omni-MATH; GitHub https://github.com/KbsdJames/Omni-MATH (HEAD `23be225c8e268df51990f6c5c1448f34d3b56911`, **no license file**).
* **Configs/splits:** `default` / `test`.
* **Size:** 4,428 problems (matches card).
* **Fields:** `problem`, `answer`, `solution`, `domain` (list of hierarchical strings), `difficulty` (float, 1-9.5 observed), `source` (HMMT, IMO shortlist, USAMO, Putnam, ...).
* **License:** Apache-2.0 on the HF card; the GitHub repository has none.
* **Revision:** `40ba231d8f16e29ecd40e6407e2c8640145a8f62`.
* **Quality/contamination:** present in s1 (verified); suspected in DeepScaleR and Big-Math. Many answers are expressions or sets graded by the authors with an LLM judge (Omni-Judge); Math-Verify coverage is unmeasured.
* **Protection:** never used for classifier training or hyperparameter selection (D-007); wins dedup conflicts (D-013).

### 10. GSM8K (`gsm8k`, steering evaluation, protected)

* **Source:** https://huggingface.co/datasets/openai/gsm8k (same revision the previous repository pinned).
* **Configs/splits:** `main` / `train` 7,473, `test` 1,319 (`socratic` exists, not registered).
* **Fields:** `question`; `answer` = reference solution with `<<calc>>` annotations and final answer after `#### `.
* **License:** MIT. **Revision:** `740312add88f781978c0658806c59bc2815b9866`.
* **Notes:** both splits are protected by default (conservative, D-008); the previous repository's grader had false positives (`\boxed{1/2}` scored as 2) that were fixed there with a strict scalar grammar.

### 11. MATH-500 (`math500`, steering evaluation, protected)

* **Source:** https://huggingface.co/datasets/HuggingFaceH4/MATH-500 (from OpenAI PRM800K splits, https://github.com/openai/prm800k).
* **Splits:** `test` 500. **Fields:** `problem`, `answer`, `solution`, `subject`, `level`, `unique_id`.
* **License:** **not stated on the card** (verified absent). MATH is commonly MIT-licensed; unverified.
* **Revision:** `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` (lastModified 2025-12-15).

### 12. MathArena final-answer competitions (`matharena_final_answer`, steering evaluation, protected)

* **Source:** https://huggingface.co/datasets/MathArena/final_answer_comps; code https://github.com/eth-sri/matharena (MIT, HEAD `d98156fa67822629b7554faabeeea5682f4ad0ca`).
* **Splits:** only `train` (139 rows), although it is an evaluation set.
* **Fields:** `problem`, `answer`, `problem_idx` (unique only within a competition), `problem_type` (list), `competition`, `source`.
* **Content (card):** AIME 2025, HMMT 2025, CMIMC 2025, BRUMO 2025, Apex 2025.
* **License:** **CC-BY-NC-SA-4.0** (non-commercial, share-alike).
* **Revision:** `b37225dbec00229f4ea00c15dc87ca49027c0199`.
* **Notes:** 139 problems give low statistical power (D-026). The subject model predates most of these contests; later-updated discovery sets may contain them.

### 13. LEMMA (`lemma`, steering evaluation, protected)

* **Source:** https://huggingface.co/datasets/panzs19/LEMMA; GitHub https://github.com/pzs19/LEMMA (HEAD `b7611235e4ec5392706a311a42b2305ff7ea4559`, **no license file**).
* **Splits:** `train` 88,904. **Fields:** `instruction` (question with `### Instruction:` prefix), `input` (empty in the sample), `output` (error-corrective trajectory).
* **License:** CC-BY-4.0 (HF card).
* **Revision:** `7ff8683da502fca04d911857812cf0b841cbcf88`.
* **Compatibility issue:** LEMMA is a **fine-tuning** set of LLaMA3-8B / GPT-4o error-and-correction trajectories built from GSM8K and MATH train, filtered to correct final answers. It has no held-out split and no answer column. Its use as a steering benchmark (e.g. continuing from its error prefixes) has no defined protocol yet.

### 14. HumanEval+ (`humanevalplus`, steering evaluation, protected)

* **Source:** https://huggingface.co/datasets/evalplus/humanevalplus; harness https://github.com/evalplus/evalplus (Apache-2.0; release v0.3.1 = `e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2`, grading HumanEval+ data v0.1.10).
* **Splits:** `test` 164. **Fields:** `task_id`, `prompt`, `canonical_solution`, `entry_point`, `test`.
* **License:** Apache-2.0. **Revision:** `d32357cf319e50e9c8d8dab5ea876c72b0fd321b`.
* **Notes:** correctness = sandboxed EvalPlus tests, never host execution (D-017). Prompt parity between this HF port and EvalPlus's own v0.1.10 data must be checked before grading.

## Subject-model compatibility notes

* `tokenizer_config.json` at the pinned revision sets `model_max_length: 16384`, below the 32,768-token pilot cap
  (and far below the 131,072 position limit). Any tokenizer call with `truncation=True` and default limits would
  silently cut traces. Generation and replay must pass explicit lengths.
* Chat template ends generation prompts with `<｜Assistant｜><think>\n` (verified in the template text).
* Qwen3-32B (judge) has `max_position_embeddings: 40960` with no rope scaling at its pinned revision: a 32,768-token
  trace plus instructions and output may not fit.

## Stage 2 corrections and new observations (real bounded samples)

These supersede the Stage 1 statements where they differ. All are sample observations (`limit 100`), not full
statistics; details in `docs/DATASET_VALIDATION_MATRIX.md`.

| Dataset | Stage 1 statement | Stage 2 observation |
|---|---|---|
| s1 Full59K | answer in `metadata` (Python literal) | Confirmed, but the key set varies by `source_type`, and **30-38 of 100 sampled rows have no reference answer** (NuminaMath-CoT-sourced rows have only `source`/`messages`; OlympicArena rows can have `answer: None`; some Omni-MATH-tagged rows have an empty answer). AGIEval rows use an integer `label`. Row groups range from ~32 MB to ~247 MB, dominated by `metadata`. |
| DeepScaleR Difficulty | row id column `"Unnamed: 0"` | The CSV header of that column is the **empty string** (`"Unnamed: 0"` was pandas' display name); config corrected. No join with an upstream dataset is needed: `ground_truth` carries the answer. There is no source column, so Omni-MATH-derived rows cannot be identified from metadata (all rows flagged `upstream_contains_protected_source`). |
| OpenMathReasoning | `solution: generated_solution` | `generated_solution` holds DeepSeek-R1 / QwQ-32B traces, not reference solutions; mapping corrected to `null`. Solution rows of one problem are **not adjacent** in the files (a head sample of 100 rows per split contains no repeat); exact-match filtering confirmed 2-3 rows for sampled problems. Grouping must therefore run over the whole dataset (implemented with a resumable SQLite stage). |
| NuminaMath-1.5 | `proof` / `notfound` sentinels | Confirmed: 55/100 head rows are proofs (olympiad sources first); some answers are upstream-corrupted (e.g. `(,b,)=(k+2,k+1,k)`, a variable dropped). |
| LEMMA | answer rule unverified | Every trajectory ends "The answer is: X"; 1-3% of rows have a corrupted duplicate tail ("...final answer is: 5.he answer is: 5") and are labelled missing rather than guessed. LEMMA publishes no separate error metadata or erroneous-prefix field; `output` is kept as a hidden reference. |
| MathScaleQA-2M | answer inside completion | Answers are free-text sentences ("The answer is Weng earned $10 for babysitting yesterday."); 6/100 contain several numbers and are quarantined as ambiguous. |
| MathArena | `row_id: problem_idx` | `problem_idx` restarts per competition; the row id is now `competition#problem_idx`. `source` is null for 130/139 rows; there is no date column (competition names carry the year). |
| HumanEval+ | prompt parity unverified | **Verified:** all 164 tasks identical to EvalPlus's official v0.1.10 release (prompt, entry point, canonical solution); release SHA-256 `272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101` pinned. |
| Big-Math-RL-Verified | gated | Still gated: file listing visible, data read returns HTTP 401 (`GatedRepoError`). Not accessed, terms not accepted. |
| Reasoning Gym | API from docs | `reasoning-gym==0.1.25` cannot be installed on this Windows machine (`pycosat==0.6.6` is source-only, no compiler). The package's own `__version__` string says `0.1.19` although the distribution is 0.1.25. |

## Licensing and access (Stage 1B follow-up)

"Research" = internal analysis; "commercial" = any commercial use; "modification" = deriving data (traces, labels);
"redistribution" = publishing the data or derived artifacts that embed it (e.g. archived traces containing problem
text). Factual summary of license evidence verified 2026-11-26, not legal advice.

| Dataset | Evidence | Research | Commercial | Modification | Redistribution of derived artifacts |
|---|---|---|---|---|---|
| MathScaleQA-2M | HF cardData `cc-by-nc-4.0`; a third-party reproduction generated with GPT-3.5-0613. The MathScale code repo (`microsoft/unilm`) is MIT, which covers code, not this data | yes | **no** (NC) | yes, with attribution | non-commercial only, with attribution; OpenAI output terms not reviewed |
| MathArena final_answer_comps | HF cardData and card text `CC-BY-NC-SA-4.0`; `eth-sri/matharena` code is MIT (code only) | yes | **no** (NC) | yes | non-commercial only, with attribution, **under the same license (SA)** |
| MATH-500 | HF card has **no license** field; upstream `openai/prm800k` and `hendrycks/math` are MIT (GitHub API); `EleutherAI/hendrycks_math` card says MIT | likely yes | unconfirmed for this subset | likely yes | treat as unconfirmed; do not republish problem text until confirmed |
| Big-Math-RL-Verified | HF cardData `apache-2.0`, Hub `gated: auto`; the gate terms are **not readable without an authenticated account** and were not accepted on the user's behalf; `SynthLabsAI/big-math` code is MIT | after the user accepts the terms | Apache-2.0 plus unread gate terms | Apache-2.0 | Apache-2.0 plus gate terms (unknown) |
| Omni-MATH | HF card `apache-2.0`; GitHub repo has **no license** | yes | yes (HF data) | yes | yes for the HF data with notice; never copy the GitHub code |
| LEMMA | HF card `cc-by-4.0`; GitHub repo has **no license** | yes | yes | yes | yes with attribution; never copy the GitHub code |
| DeepScaleR Difficulty | HF card `mit`; upstream DeepScaleR-Preview card `mit` | yes | yes | yes | yes with notice; components (AIME/AMC/Omni-MATH/STILL) have their own terms |
| s1 Full59K, NuminaMath-1.5 | Apache-2.0 (cards) | yes | yes | yes | yes with notice; both aggregate third-party problems whose terms were not reviewed |
| DeepSeek-R1-Distill-Llama-8B (model) | card: weights MIT, and "derived from Llama3.1-8B-Base and is originally licensed under llama3.1 license" | yes | Llama 3.1 terms also apply | n/a (frozen) | check Llama 3.1 terms before publishing activations, directions or traces |

No project-wide license was added (D-030 awaits the user).

## Extending the registry

Add `configs/datasets/<id>.yaml` (file name = id). If the upstream layout matches an existing adapter (`hf_qa`
covers plain question/answer columns), no code changes are needed; otherwise register a new adapter in
`selfcorr/data/adapters.py`. `selfcorr validate` checks ids, aliases, adapters, pins and protection rules. The
test `test_new_dataset_can_be_added_through_configuration` exercises this path.
