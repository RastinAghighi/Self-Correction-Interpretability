# Dataset Provisioning Guide (RunPod)

Status: implemented and tested offline (fixtures, authorization and budget refusals, snapshot verification,
interrupted-run resume). **Full provisioning has not been executed at scale** for any dataset.

## 0. The approved local acquisition (GD-P1)

The 23 files of `configs/dedup/acquisition_v1.yaml`: 14 discovery files, 7 protected files and the two tokenizer files, 2,788,427,950 bytes together. The researcher's local copy was acquired and verified in GD-P2; **any other acquisition needs its own permission.**

| Command | Network | Result |
|---|---|---|
| `python -m selfcorr dedup acquire --plan [--data-root DIR]` | never | files, sizes, terms and open questions; with a data root also what is missing, damaged or verified there |
| `python -m selfcorr dedup acquire --data-root DIR --authorize-download --max-total-download-gb 3` | the publisher, after permission and budget | exit 0: all 23 verified; exit 6: something failed, the finished parts stay. The same command continues |
| `python -m selfcorr dedup characterize --data-root DIR --out NEW_DIR [--resume]` | never | `report.json`, draws, worksheets for 30 references per source; exit 6 if a part of the inventory is missing, or if a protected source has unreadable rows or another number of rows than registered: then no discovery record is called screened |

* The planned place is `C:\Dev\QMIND-Research-Data`, outside the repository. 30 GB free are recommended; what is required is computed from the files that are missing.
* The limit counts the payload of files. Repeated requests and the protocol are not measured. `--only tokenizer` (or another part) limits the selection.
* Files that differ from the plan are refused. If the publisher changed something, report it: the inventory changes by a decision and not by a download.
* A partial or unproven file is moved to `staging/set-aside` and never deleted. A file there is used again only if its bytes are exactly the published ones.
* Use the complete environment (`models`, `data` and `verify` extras): without PyTorch, transformers and tokenizers no prompt length is measured, and the result says so and stays partial. No weights are loaded.
* Both commands for genuine files need a clean clone at a commit (`characterize` records it). Another file in the checkout, also an untracked one, counts as a change.
* Worksheets contain questions and references: they stay outside Git. `review.status` changes only by a person, and an edited worksheet is never overwritten.
* **What an exact match says.** Three relations are counted: the same bytes, the same normalized question text, and the same *complete task* (question plus context that the adapter establishes). The task identity of LEMMA and
  HumanEval+ has fields that the discovery sources lack, so their complete-task matches are zero by construction, while thousands of LEMMA question texts agree with discovery questions. Zero complete-task matches is never evidence of no leakage; protected screening
  uses the normalized text, and other wordings are not looked for at this stage (GD-D4).
* **Several questions in one task** are quarantined (`several_questions_in_one_task`), never excluded, split or rewritten. Since `question-eligibility-v0.3` this covers ordered labels in LaTeX, full-width, Roman, alphabetical and
  circled notation, if the labelled parts ask or share one request. Labels of conditions, arguments and equation numbers do not count. Some ambiguous questions are decided wrongly in either direction.
* `python scripts/gd_candidate_audit.py --characterization DIR --data-root DIR --existing-audit OLD_DIR/audit --out NEW_DIR` draws 30 preliminary NuminaMath candidates for reading. It needs the implementation that made the
  characterization, refuses a place inside Git and never overwrites a worksheet; exit 6 means fewer candidates than asked for.
* The active inventory of Version 0 follows from this characterization and the screening of GD-P3, offline: `python -m selfcorr dedup v0 inventory` (section 11 of `GD_I2_PRODUCTION_DEDUPLICATION_AND_RELEASE_REPORT.md`).
* Stop there. Embeddings, retrieval, pair decisions, grouping, roles, a pilot selection and generation are later, separately authorized steps (D-185, D-186).

## 1. One-time setup on the pod

```bash
git clone https://github.com/RastinAghighi/Self-Correction-Interpretability.git && cd Self-Correction-Interpretability
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[data,verify,procedural]" -c constraints/cpu-test.txt
export SELFCORR_DATA_ROOT=/workspace/selfcorr-data      # on the network volume; never inside the checkout
export HF_HOME=/workspace/hf-home                         # Hub caches on the volume too
# Gated datasets (Big-Math-RL-Verified): accept the terms with YOUR account on the Hub page first, then
export HF_TOKEN=...                                       # via RunPod secrets; never written to files or logs
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE                  # online operations need these unset
python -m selfcorr validate
```

`selfcorr` refuses a data root inside the repository. Tokens are read by `huggingface_hub` from `HF_TOKEN` and
scrubbed from every error message.

## 2. Inspect and validate a bounded sample (cheap, recommended first)

```bash
python -m selfcorr dataset inspect deepmath --online          # revision check, file sizes, schema, row-group bytes
python -m selfcorr dataset sample deepmath --online --limit 100                 # head sample
python -m selfcorr dataset sample deepmath --online --limit 100 --strategy spread --seed 7 --max-bytes 200MB
python -m selfcorr dataset validate deepmath                  # checksums, schema reload, protection re-derivation
python -m selfcorr dataset parity humanevalplus --online      # official EvalPlus release vs the pinned HF port
```

Budgets: `--max-bytes` (default 64 MB), `--max-files`, `--max-retries` (default 2), `--timeout`. A request that
would exceed the byte budget is refused before it is sent (exit 3).

## 3. Plan and authorize a full download

```bash
python -m selfcorr dataset provision deepmath                 # plan only: files, sizes, LFS hashes, total bytes
python -m selfcorr dataset provision deepmath --authorize-download --max-download-gb 3
```

Downloads use `huggingface_hub.snapshot_download` into `$SELFCORR_DATA_ROOT/snapshots/<dataset>/<revision>/`
(resumable; files already present are skipped), then every file's size and LFS SHA-256 are verified and a marker is
written. A verified snapshot is never downloaded again. Refusals: no `--authorize-download` (exit 3), budget below
the planned total (exit 3), insufficient free disk (exit 3), gated without access (exit 5).

Approximate totals of the selected files (from the Hub tree at the pinned revisions):

| Dataset | Planned bytes | Notes |
|---|---:|---|
| numinamath_1_5 | 0.53 GB | |
| deepmath_103k | 2.14 GB | mostly R1 reference solutions |
| s1_full59k | 5.83 GB | metadata + thinking trajectories |
| deepscaler_difficulty | 0.011 GB | only the Difficulty Score CSV (the 17 GB Response CSV is not selected) |
| big_math_rl_verified | 0.03 GB | gated |
| mathscaleqa_2m | 2.20 GB | single JSONL |
| openmathreasoning | 49.5 GB | backup only; provision only if activated |
| omni_math, gsm8k, math500, matharena, lemma, humanevalplus | < 0.1 GB each | |

## 4. Prepare (standardize) the full dataset

```bash
python -m selfcorr dataset prepare deepmath --dry-run          # what would run, existing state
python -m selfcorr dataset prepare deepmath                    # streams one row group at a time
python -m selfcorr dataset prepare deepmath --resume           # after an interruption
python -m selfcorr dataset prepare deepmath --refresh          # rebuild; the old output is RENAMED, never deleted
python -m selfcorr dataset status deepmath
python -m selfcorr dataset report                              # integration matrix over the data root
```

Full preparation writes scientific-namespace records and therefore requires a clean, committed checkout. Output:
`$SELFCORR_DATA_ROOT/prepared/<dataset>/<revision[:12]>/<adapter>-v<version>/full/` with checksummed shards, a
checkpoint, a SQLite work database (grouping, duplicate tracking) and the manifest (written last). Resume continues
from the last completed shard; already finished shards are never rewritten.

## 5. What preparation does NOT do

* No research splits: every record stays `split: unassigned`.
* No clearance: discovery manifests are `not_cleared_pending_dedup` until the Stage 3 global deduplication gate.
* No generation, annotation or model downloads of any kind (the data client only accesses dataset repositories).

## Reasoning Gym

Procedural: nothing to download. `python -m selfcorr dataset sample reasoning_gym` generates the validation-only
generator set locally (`procedural` extra; Linux, because `pycosat==0.6.6` is source-only). The research generator
distribution is OPEN (D-045), so `prepare reasoning_gym` refuses until it is configured.
