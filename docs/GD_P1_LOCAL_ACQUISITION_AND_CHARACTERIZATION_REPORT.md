# GD-P1: local acquisition and characterization

Combined with TV-1-P6 (`docs/TV_1_P6_DEPLOYMENT_AND_ACQUISITION_READINESS_REPORT.md`). Baseline `17c5637` on `activations`.

> OFFLINE / SYNTHETIC. No real dataset or tokenizer file was acquired or read. No empirical dataset characterization established. No global scientific deduplication performed. No scientific population released. Scientific
> execution remains NO-GO.

**Result.** One command plans and acquires exactly 23 files, another counts what is in them. The plan needs no network; the transfer needs a permission and a limit before anybody is asked; the characterization never asks anybody. Both were
shown on invented files only. Every number below about time or memory belongs to those.

## 1. What is new and what was there

| New | Purpose |
|---|---|
| `configs/dedup/acquisition_v1.yaml` | paths and sizes of 23 files, notes on origin; fixed by a digest in the code |
| `data/acquisition.py` | the thin coordinator: plan, local state, transfer into a staging area, digests, publication |
| `dedup/characterize.py` | streaming counts, exact matches, prompt lengths, draws, worksheets |
| `testing/acquisition_world.py` | a simulated publisher and `dedup demonstrate-acquisition` |

Reused: registry and adapters, `SourceAccess`, the budget and disk checks, snapshot layout and marker, the readers, `question_eligibility`, `task_context`, the relationship and normalization definitions, Math-Verify with its
worker, the renderer and loader of the generation, stratified sampling, the measuring of stages, `profile_v0.yaml`.

Small changes to existing parts: `HubSource` can open a model repository for the two tokenizer files and refuses any other name; the readers yield Parquet in batches and can count broken lines; `dataset prepare` computes the digests of a
snapshot again, because a marker alone was trusted there; a typed statement of a publisher counts only with its type (`question-eligibility-v0.2`): the text "False" and a 0 were taken for `false` before.

## 2. The approved files

| Source | File | Bytes | Rows expected of the source |
|---|---|---:|---:|
| numinamath_1_5 (`project-numina/NuminaMath-1.5` @ `1b05109f9e5c`) | `data/train-00000-of-00003.parquet` | 195,064,200 | 896,215 |
| numinamath_1_5 (`project-numina/NuminaMath-1.5` @ `1b05109f9e5c`) | `data/train-00001-of-00003.parquet` | 175,917,356 |  |
| numinamath_1_5 (`project-numina/NuminaMath-1.5` @ `1b05109f9e5c`) | `data/train-00002-of-00003.parquet` | 160,374,171 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00000-of-00010.parquet` | 216,818,587 | 103,022 |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00001-of-00010.parquet` | 212,374,597 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00002-of-00010.parquet` | 213,616,309 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00003-of-00010.parquet` | 208,137,532 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00004-of-00010.parquet` | 207,032,084 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00005-of-00010.parquet` | 207,744,721 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00006-of-00010.parquet` | 207,048,095 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00007-of-00010.parquet` | 207,374,607 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00008-of-00010.parquet` | 273,432,098 |  |
| deepmath_103k (`zwhe99/DeepMath-103K` @ `5cf055d1fe3d`) | `data/train-00009-of-00010.parquet` | 182,527,630 |  |
| deepscaler_difficulty (`lime-nlp/DeepScaleR_Difficulty` @ `1124ab7e991b`) | `Qwen2.5-Math-7B--deepscaler--difficulty.csv` | 10,934,764 | 40,308 |
| omni_math (`KbsdJames/Omni-MATH` @ `40ba231d8f16`) | `test.jsonl` | 7,504,961 | 4,428 |
| gsm8k (`openai/gsm8k` @ `740312add88f`) | `main/train-00000-of-00001.parquet` | 2,306,545 | 8,792 |
| gsm8k (`openai/gsm8k` @ `740312add88f`) | `main/test-00000-of-00001.parquet` | 419,088 |  |
| math500 (`HuggingFaceH4/MATH-500` @ `6e4ed1a2a79a`) | `test.jsonl` | 446,564 | 500 |
| matharena_final_answer (`MathArena/final_answer_comps` @ `b37225dbec00`) | `data/train-00000-of-00001.parquet` | 34,751 | 139 |
| lemma (`panzs19/LEMMA` @ `7ff8683da502`) | `data/train-00000-of-00001.parquet` | 87,329,529 | 88,904 |
| humanevalplus (`evalplus/humanevalplus` @ `d32357cf319e`) | `data/test-00000-of-00001-5973903632b82d40.parquet` | 2,902,210 | 164 |
| tokenizer (`deepseek-ai/DeepSeek-R1-Distill-Llama-8B` @ `6a6f4aa41979`) | `tokenizer.json` | 9,084,480 |  |
| tokenizer (`deepseek-ai/DeepSeek-R1-Distill-Llama-8B` @ `6a6f4aa41979`) | `tokenizer_config.json` | 3,071 |  |

discovery: 14 files, 2,678,396,751 bytes, 1,039,545 rows; protected: 7 files, 100,943,648 bytes, 102,927 rows; datasets: 21 files, 2,779,340,399 bytes, 1,142,472 rows; tokenizer: 2 files, 9,087,551 bytes; all: 23 files, 2,788,427,950 bytes, 1,142,472 rows.

Repository, revision, split and expected rows come from the registry. Sizes and rows are historical figures and wait for a measurement. MATH-500: the direct licence field is unresolved; the MIT declarations of MATH and PRM800K are
recorded as origin only and permit no conclusion about redistribution. MathArena stays noncommercial and protected.

**Origin and possible selection.** DeepMath: its publisher standardized with GPT-4o and kept questions with consistent DeepSeek-R1 answers. That can have changed which questions and wordings exist; it does not say that every question was
rewritten, and no size of an effect is known. Agreement of models is no independent proof of a reference. The difficulty of DeepScaleR was measured with a Qwen model; its direction is uncertain, and nothing follows for DeepSeek. Both sources stay
pending. The source of each record is kept for later sensitivity analyses. Reasoning of a source is not read and never becomes a generation.

## 3. Acquisition

* `dedup acquire --plan`: 23 files, 2,788,427,950 bytes. Tested in an empty directory in a process without network and without `huggingface_hub`, `transformers`, `torch`, `pyarrow` and `numpy`.
* Order: local files, permission, limit (at most 3 GiB of payload), disk, and only then the publisher. Exactly the needed number of bytes is enough, one less is refused with no question asked.
* Expected, verified, remaining and planned bytes are separate figures. Traffic is `null`, and repeated requests and the protocol are named as not measured.
* Revision, repository, listing, size and digest are compared before a file is accepted; an additional file that a registered pattern would match is refused too.
* Each repository is finished by itself. A restart uses a file again only if its bytes are the published ones. What is not proven is moved to `staging/set-aside`; nothing is deleted.

## 4. Characterization

It hashes every input again and refuses a file that changed. One compact row per record, without question text, goes into blocks. The key of a block contains the digest of the file, the registration of the dataset, the rules, the normalization, the
identity of tokenizer and template, of the answer check and of the code, and the kind of evidence. A block is used again only if key and checksum hold.

Reported for each source and split: files, bytes, rows, schema, broken rows, repeated identifiers, statements of the publisher, origin, references and their check, context, formats, overlapping reasons, **one** exclusive outcome per record,
lengths, and three kinds of exact matches with records, groups and pairs. Quantiles are nearest rank. Every total has to add up, or no report is written.

* **Lengths** are those of the complete rendered input with the registered tokenizer, chat format and special tokens. 4,096 is allowed, 4,097 excludes from the generation only; nothing is cut.
* **Protection.** Discovery records are called preliminary candidates only if all protected sources are there, with the registered number of rows and a readable question in each. Otherwise the result is partial, exit code 6.
* **References.** 30 records per discovery source from its drawn 2,000, no wording twice, with a worksheet. Pending records are eligible for reading; shortages are reported and not filled. The worksheet keeps the check of the parser, and the answers
  *correct*, *incorrect* and *unresolved* belong to a person. No rate is claimed.
* **Memory** does not grow with the texts: batches, blocks and an index on disk. Draws keep identifiers and strata only.

It stops before embeddings, retrieval, pair decisions, grouping, a corpus, a pilot and generation. `permits` is empty, and the gate for bounded validation on real records still refuses. Seed 20261225, 2,000 per source, 1,000 queries, the index sizes 10,000/50,000/200,000,
grids, challenge size and formats of GD-I1.1 are unchanged; tuple, set and interval answers stay pending.

## 5. Demonstration

`python -m selfcorr dedup demonstrate-acquisition --out NEW_DIR`: 14 processes that share only files, on 7,991 invented discovery rows in six files, most of them repetitions.

| Step | Exit code | Questions to the publisher so far |
|---|---:|---:|
| plan of the approved inventory | 0 | 0 |
| plan of the synthetic one | 0 | 0 |
| no permission | 3 | 0 |
| one byte short | 3 | 0 |
| killed in a transfer | 9 | 11 |
| what is there now | 0 | 11 |
| continued | 0 | 51 |
| the approved inventory on synthetic files | 3 | 51 |
| characterize, stopped | 2 | 51 |
| characterize, continued | 0 | 51 |
| characterize in one piece | 0 | 51 |
| a verified file changed | 2 | 51 |
| acquired again | 0 | 55 |
| characterize after the repair | 0 | 55 |

Outcomes: excluded 8, pending 2,012, preliminary_candidate 5,962, protected_match 3, quarantined 6. Normalized matches: 8,004 records, 740 distinct, 701 groups, 41,478 pairs.
Worksheets: deepmath_103k 30 of 30, deepscaler_difficulty 5 of 30, numinamath_1_5 30 of 30.
**Measured** on this laptop in one piece: 8.5 s, of them 2.8 s for loading the tokenizer; peak memory of the process 266 MiB; 11.2 MiB of output. The rows are short and repeated, so neither figure can be
transferred to the real files. That memory does not grow with the rows was shown for this size only; the real peak is open.

## 6. Expected values from elsewhere

The tests read the invented files again with plain Python and recompute rows, distinct texts, groups, pairs within and between sources, protected matches, statements, outcomes, lengths, quantiles and the content of worksheets. They do not use the counting
code. Inputs of exactly 4,095, 4,096 and 4,097 tokens have questions that would pass by themselves. The streaming draw equals the earlier one on 40 random populations, and the quantiles equal their definition on 60. A run that was stopped, or whose block was damaged, gives the
same report as one in one piece.

## 7. Independent review

| Class | Severity | Finding | Requirement | Resolution |
|---|---|---|---|---|
| T1 | High | protection was called complete although protected rows were unreadable or missing (executed: two broken Omni-MATH lines, 2,462 preliminary candidates) | EC16, PA13, B11 | fixed: such a source leaves nobody screened, the result is partial, exit 6; two tests, one of which had the wrong expectation |
| T1 | Medium | an end between transfer and publication made the next run transfer everything again; a refused rename ended all remaining repositories | EC7, PA11, B5 | fixed: files in unfinished and set-aside places are compared and used; an error of the operating system belongs to its repository; three tests |
| T1 | Low | HumanEval+ was said to lack context, because the field was left unread here | EC12 | fixed: `context_not_read`, apart from what the publisher lacks |
| T1 | Low | found while testing: the order of files in the inventory made valid blocks stale; the simulated publisher failed without PyTorch; the network fixture of the new tests reached later tests | EC7, B14 | fixed |
| T2 | Low | a check of an answer that does not end in 5 s is a stored outcome and depends on the machine | EC18 | counted as `undecided_in_time`; a later run can repeat it in a new directory |
| T4 | Advisory | four more modules take part in making a record | B14 | added to the identity |
| T4 | Advisory | a CSV cell above 131,072 characters stops that source; one unbroken word of 20,000 letters takes seconds; an end while a worksheet is written is later called an edit | - | deferred: each refuses or is slow, none gives a wrong count |

The reviewer found no way to the network before the permission and none to a scientific authority.

## 8. Conditions

Status letters as in the other report: **E** existing and preserved · **N** newly implemented and verified offline · **P** guidance · **R** implemented, awaiting real evidence · **A** awaiting acquisition or authority · **B** blocked (none).

| Id | Status | Where |
|---|---|---|
| PR1 | E | registry; compared by the plan |
| PR2 | N | inventory, 14 files |
| PR3 | N | plan, marker and report carry terms and revisions |
| PR4 | R | expected and found rows side by side |
| PR5 | N | origin, notes and references are separate |
| PR6 | N | strict types, `question-eligibility-v0.2` |
| PR7 | E | an absent flag is unresolved |
| PR8 | E | both sources pending |
| PR9 | E | excluded rows stay in the matches |
| PR10 | E | agreement gives no validated reference |
| PR11 | P | section 2 and inventory |
| PR12 | N | source in every row, draw and worksheet |
| PR13 | P | section 2 and inventory |
| PR14 | E | engine unchanged; protected match outranks |
| PR15 | R | worksheets |
| PR16 | E | reasoning columns are not read |
| PR17 | E | no outcome of a subject model exists here |
| PR18 | E | section 9 |
| LC1 | E | registry |
| LC2 | N | inventory |
| LC3 | N | order of the plan |
| LC4 | N | identity from the model registry |
| LC5 | N | tested: no weights, no configuration of the model |
| LC6 | N | batches and blocks |
| LC7 | E | places inside the repository are refused |
| LC8 | N | completeness of the protected inventory |
| LC9 | R | every row is counted |
| LC10 | E | `profile_v0.yaml` unchanged |
| LC11 | E | the same draw, streamed |
| LC12 | N | complete rendered input |
| LC13 | N | separate fields |
| LC14 | N | overlong and excluded records stay |
| LC15 | E | statements and Math-Verify |
| LC16 | N | 30 per source |
| LC17 | N | worksheet and check |
| LC18 | P | section 4; no expansion |
| LC19 | E | none added |
| LC20 | E | nothing is generated |
| LC21 | N | `permits` is empty |
| LC22 | E | section 9 |
| PA1 | E | six sources; a missing one refuses the plan |
| PA2 | E | registry |
| PA3 | N | seven files |
| PA4 | N | both splits of GSM8K main |
| PA5 | N | no other representation is listed |
| PA6 | E | protected in spite of a `train` split |
| PA7 | E | adapter; its programs are not read or run |
| PA8 | N | terms in plan, marker, report |
| PA9 | E | outside the repository |
| PA10 | N | 23 files |
| PA11 | N | each repository by itself |
| PA12 | N | published ids and local SHA-256 in the marker |
| PA13 | R | fields, types and counts |
| PA14 | N | differences are refused or reported; the plan is fixed |
| PA15 | E | section 1 |
| PA16 | E | preserved; see EC16 |
| PA17 | N | no subject model |
| PA18 | E | section 9 |
| EC1 | N | inventory |
| EC2 | N | section 1; registry is the source of revision and split |
| EC3 | N | `--plan` |
| EC4 | R | permission first; real transfer not tried |
| EC5 | N | 3,221,225,472 bytes; separate figures |
| EC6 | N | section 3 |
| EC7 | N | section 3 |
| EC8 | N | terms and origin |
| EC9 | R | approved files only with the approved profile |
| EC10 | N | origin in marker, identity and report |
| EC11 | N | section 4 |
| EC12 | R | section 4 |
| EC13 | R | registered loader and renderer |
| EC14 | N | boundary tested |
| EC15 | R | three kinds of matches, reconciled |
| EC16 | N | missing or unreadable protection is partial |
| EC17 | R | `resources.json`, measured on invented rows |
| EC18 | E | unchanged methods |
| EC19 | N | deterministic, with basis and denominators |
| EC20 | N | unreviewed until a person writes |
| EC21 | E | none added |
| EC22 | R | open questions in the report |
| EC23 | E | `stops_before` |
| EC24 | E | section 9; planning statements in the roadmap |

## 9. Identities and regression

The thirteen established identities, the workload and the numerical policy are unchanged; the table and the regression are in section 8 and 9 of the other report. New or changed: inventory `ff9e1a2c5ccb3007dafde2eaf697234e5ce7c66f22ca6bcbffd24815174dbd33`; characterization code `c93afa0c083bb516f370c5d24e05ea611bc8d6a0e5dbc6005f04846372040a60`; `question-eligibility-v0.2`, which also changes the identity of the synthetic profile stages that use it.

## 10. What stays open

Nothing about the real files is known from here: schema, rows, lengths, matches, time and memory. A run over about 1.14 million rows is expected to take hours on a laptop; this is a projection from invented rows and no measurement.

**Commands for later. Not authorized now; each needs its own permission.** From a clean clone at the reviewed commit, with the complete environment:

```
python -m selfcorr dedup acquire --plan --data-root C:\Dev\QMIND-Research-Data
python -m selfcorr dedup acquire --data-root C:\Dev\QMIND-Research-Data --authorize-download --max-total-download-gb 3      # contacts the publisher
python -m selfcorr dedup characterize --data-root C:\Dev\QMIND-Research-Data --out C:\Dev\QMIND-Characterization
```

**Decisions for the researcher:** permission for the transfer, with a look at the terms (MATH-500 unresolved, MathArena noncommercial). If a protected file has unreadable rows or another number of rows, a decision about the registry is needed before anything is called screened.

GD-P1 READY FOR INDEPENDENT OFFLINE REVIEW
