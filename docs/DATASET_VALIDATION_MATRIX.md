# Dataset Validation Matrix (Stage 2)

Date: 2026-11-26. Code: working tree on top of commit `0274949` (uncommitted Stage 2 changes).
Environment: Windows 11, Python 3.12.10, `huggingface_hub==2.4.0`, `pyarrow==26.0.1`, `math-verify==0.9.0`.

**Every statistic below is a SAMPLE statistic** from a bounded retrieval (`limit 100` rows per split). None of them
describes a full dataset. No full dataset was provisioned or prepared. Real upstream results and fixture results are
reported in separate columns and never mixed.

## Integration status

| # | Dataset | Role | Adapter implemented | Offline fixture tests | Real upstream sample retrieved | Real sample standardized | Answer validation tested | Full provisioning implemented | Full provisioning executed | Access blocked | Licensing unresolved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | numinamath_1_5 | discovery | yes (`hf_qa`) | PASS | **yes** | **yes** | yes (Math-Verify) | yes | **no** | no | no |
| 2 | deepmath_103k | discovery | yes (`hf_qa`) | PASS | **yes** | **yes** | yes | yes | **no** | no | no |
| 3 | s1_full59k | discovery | yes (`hf_s1_metadata`) | PASS | **yes** | **yes** | yes | yes | **no** | no | component sources unreviewed |
| 4 | deepscaler_difficulty | discovery | yes (`hf_deepscaler_csv`) | PASS | **yes** | **yes** | yes | yes | **no** | no | component sources unreviewed |
| 5 | big_math_rl_verified | discovery | yes (`hf_qa`) | PASS (fixture schema from cardData) | **BLOCKED** | **no** | fixture only | yes | **no** | **yes: gated (terms + HF_TOKEN)** | gate terms unread |
| 6 | mathscaleqa_2m | discovery | yes (`hf_alpaca_prompt_completion`) | PASS | **yes** | **yes** | yes | yes | **no** | no | NC (known); OpenAI terms unreviewed |
| 7 | reasoning_gym | discovery | yes (`reasoning_gym`) | PASS (conversion); library tests **skipped** | **BLOCKED (platform)** | **no** | official scorer wired; **not executed here** | n/a (procedural) | n/a | **yes: pycosat has no Windows wheel** | no |
| 8 | openmathreasoning | backup | yes (`hf_openmathreasoning`) | PASS | **yes** | **yes** | yes | yes | **no** | no | no |
| 9 | omni_math | classifier eval | yes (`hf_qa`) | PASS | **yes** | **yes** | yes | yes | **no** | no | GitHub repo unlicensed (HF data Apache-2.0) |
| 10 | gsm8k | steering eval | yes (`hf_gsm8k`) | PASS | **yes** | **yes** | yes | yes | **no** | no | no |
| 11 | math500 | steering eval | yes (`hf_qa`) | PASS | **yes** | **yes** | yes | yes | **no** | no | **yes: no license on card** |
| 12 | matharena_final_answer | steering eval | yes (`hf_qa`) | PASS | **yes** | **yes** | yes | yes | **no** | no | NC-SA (known) |
| 13 | lemma | steering eval | yes (`hf_lemma_instruction`) | PASS | **yes** | **yes** | yes | yes | **no** | no | GitHub repo unlicensed (HF data CC-BY-4.0) |
| 14 | humanevalplus | steering eval | yes (`evalplus_humaneval`) | PASS | **yes** | **yes** | unit tests (not executed); **parity with EvalPlus release: 164/164 identical** | yes | **no** | no | no |

Real-data integration suite (`python -m pytest -m network tests/realdata`): **13 passed, 2 skipped (BLOCKED:
Big-Math gated, Reasoning Gym platform)**.

## Real bounded samples (head = first rows; spread = seeded row groups across files)

| Dataset | Strategy | Records | Accepted | Rejected | Quarantined | Unsupported | Math-Verify parse rate | Missing answers | Protected-source quarantined | Downloaded bytes | Requests | Skipped (heavy) columns |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| numinamath_1_5 | head | 100 | 40 | 2 | 0 | 58 | 0.930 | 2 | 0 | 2,059,036 | 3 | - |
| numinamath_1_5 | spread s7 | 100 | 36 | 23 | 0 | 41 | 0.875 | 23 | 0 | 6,928,226 | 12 | - |
| deepmath_103k | head | 100 | 96 | 0 | 0 | 4 | 0.960 | 0 | 0 | 186,702 | 2 | r1_solution_1..3 |
| deepmath_103k | spread s7 | 100 | 98 | 0 | 0 | 2 | 0.980 | 0 | 0 | 1,304,139 | 11 | r1_solution_1..3 |
| s1_full59k | head | 100 | 57 | 30 | 7 | 6 | 0.913 | 30 | 8 | 27,862,259 | 2 | thinking_trajectories, attempt |
| s1_full59k | spread s7 | 100 | 56 | 38 | 3 | 3 | 0.951 | 38 | 3 | 150,525,627 | 6 | thinking_trajectories, attempt |
| deepscaler_difficulty | head | 100 | 99 | 0 | 1 | 0 | 1.000 | 0 | 0 (no source column) | 262,144 | 1 | - |
| mathscaleqa_2m | head | 100 | 94 | 0 | 6 | 0 | 1.000 | 0 | 0 | 262,144 | 1 | - |
| openmathreasoning | head (4 splits) | 400 | 382 | 0 | 8 | 10 | 0.975 | 0 | 0 | 4,273,803 | 13 | generated_solution |
| openmathreasoning | spread s7 | 400 | 384 | 1 | 9 | 6 | 0.985 | 1 | 0 | 35,066,888 | 76 | generated_solution |
| omni_math | head | 100 | 95 | 0 | 3 | 2 | 0.979 | 0 | n/a (protected) | 524,288 | 2 | - |
| gsm8k | head (2 splits) | 200 | 200 | 0 | 0 | 0 | 1.000 | 0 | n/a | 747,965 | 4 | - |
| math500 | head | 100 | 100 | 0 | 0 | 0 | 1.000 | 0 | n/a | 262,144 | 1 | - |
| matharena_final_answer | head | 100 of 139 | 100 | 0 | 0 | 0 | 1.000 | 0 | n/a | 66,308 | 2 | - |
| lemma | head | 100 | 97 | 3 | 0 | 0 | 1.000 | 3 | n/a | 1,322,491 | 3 | - |
| lemma | spread s7 | 100 | 99 | 1 | 0 | 0 | 1.000 | 1 | n/a | 10,126,407 | 12 | - |
| humanevalplus | head | 100 | 100 | 0 | 0 | 0 | n/a (unit tests) | 0 | n/a | 120,535 | 2 | test |
| big_math_rl_verified | - | **BLOCKED** | | | | | | | | 0 data bytes | | |
| reasoning_gym | - | **BLOCKED** | | | | | | | | n/a | | |

Synthetic fixture records tested separately: 2-7 rows per dataset (see `selfcorr/testing/dataset_fixtures.py`), all
13 Hub datasets plus Reasoning Gym entry conversion. Every prepared sample re-validated with `selfcorr dataset
validate` (checksums, schema reload, registry-derived protection): **0 problems**. Validation cache on disk: 12.7 MB
(standardized records and reports only; bounded samples do not keep raw rows).

## What the reasons mean (observed)

| Reason / status | Where observed | Meaning |
|---|---|---|
| `proof_only_no_final_answer` (unsupported) | NuminaMath (55/100 head, 36/100 spread) | `answer == "proof"` / `question_type == proof`; Math-Verify cannot grade |
| `missing_reference_answer` (rejected) | s1 (30-38/100), NuminaMath `notfound` (2-23/100), LEMMA corrupted tails (1-3/100) | no reference answer available; never guessed |
| `exclusion:protected_omni_math` (quarantined) | s1 (8/100 head, 3/100 spread) | row tagged `source_type = KbsdJames/Omni-MATH` |
| `reference_answer_unparseable_by_math_verify` (unsupported) | DeepMath (`\mathbb{C}(t)`, tensors), Omni-MATH (`\text{ML} \perp \text{NK}`), NuminaMath (corrupted tuples), OMR (prose, symbolic tuples) | not an error in the data necessarily; outside Math-Verify's coverage |
| `multiple_candidate_reference_answers` (quarantined) | Omni-MATH functional equations ("f(x)=0 or f(x)=x"), DeepScaleR ("2, 3, or 4"), OMR, s1 list answers | acceptance policy for disjunctive references is undecided |
| `ambiguous_extracted_reference_answer` (quarantined) | MathScaleQA (6/100) | free-text "The answer is ..." phrase containing several numbers |
| `conflicting_reference_answers` (quarantined) | OMR fixtures (grouped rows with different `expected_answer`) | not observed within the bounded real sample (no repeated problem in it) |
| `choice_answer` (accepted flag) | NuminaMath MCQ | option letter |

## Remaining uncertainty

* Sample statistics only; first-file/head samples are biased (e.g. NuminaMath head rows are olympiad proofs).
* Unique-question counts, cross-dataset duplicates and protected overlap are not measured (Stage 3).
* OpenMathReasoning: the bounded samples contain no repeated problem, so grouping was validated on fixtures and on
  four problems checked with the datasets-server exact-match filter (2-3 solution rows each, same answer).
* Math-Verify parseability is not correctness; MathScaleQA references are GPT-3.5 outputs.
* Big-Math and Reasoning Gym have no real-data validation yet.
