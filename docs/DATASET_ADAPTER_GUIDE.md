# Dataset Adapter Guide

How datasets get from an upstream repository to versioned `ProblemRecord`s, and how to add another one.

## Pipeline

```
SourceAccess (HubSource | SnapshotSource | FixtureSource | procedural generation)
   -> format readers (Parquet row groups / JSONL / CSV; stable locators "<file>#<row>")
   -> Adapter.convert(row) -> Draft            dataset-specific parsing only
   -> answers.check_reference_answer           Math-Verify / choice / task scorer / unit tests
   -> eligibility.decide                       accepted | rejected | quarantined | unsupported (+ reasons)
   -> standardize.to_problem_record            identity, protection, role, clearance from the REGISTRY
   -> check_problem_against_registry           re-derives protection; refuses inconsistencies
   -> ShardWriter (atomic JSONL shards) + checkpoint + DatasetManifest + report
```

Adapters never decide protection, research splits or generation clearance: `standardize` derives them from the
registry, and every record is re-checked against it. Discovery records are always `generation_clearance:
not_cleared` until the Stage 3 global deduplication gate; protected records are always `protected_eval`.

## Adding a dataset (no code needed for a plain question/answer layout)

1. Create `configs/datasets/<id>.yaml` (file name = id). Copy a similar dataset and change:
   * `source.repo_id`, `source.revision` (a 40-hex commit; verify it with `selfcorr dataset inspect <id> --online`),
     `configs`, `splits`, and `data_files` (one entry per config/split: an fnmatch `pattern` relative to the repo
     root and a `format`: `parquet`, `jsonl` or `csv`).
   * `fields`: column names for `question`, `answer`, `solution`, `topic`, `difficulty` (+ `difficulty_scale`),
     `source`, `row_id` (or `row_id_fields` for a composite id), `retained_metadata`, `reasoning_traces`.
   * Optional answer rules: `answer_kind` (`math` | `choice` | `task_scorer` | `unit_tests`), `answer_kind_rules`
     (per-row overrides, e.g. `question_type == proof`), `answer_sentinels` (literal values meaning "proof" or
     "missing").
   * `exclusions`: `status: required` rules quarantine rows (e.g. protected-source tags); `proposed` rules only flag.
   * `eligibility_flags`: flags attached to every record (e.g. `model_generated_reference`).
   * `role`, `protected`, `protected_splits`, license and size facts. A protected dataset must also be added to
     `protected_evaluation_datasets` in `configs/pool/protected_evaluation.yaml` (locked list; moved there from the
     retired slot-era `collection_targets.yaml` in M2). A new discovery dataset is only a master-pool *candidate* until
     an approved `configs/pool/master_pool.yaml` admits it (D-133, D-175).
   * **Task-defining context (M2.1, D-177):** if the task depends on information outside the question string (a
     passage, options, tests, a task family), keep it in `retained_metadata` and register the field in
     `selfcorr.dedup.task_context.CONTEXT_FIELDS` for the adapter; otherwise identical question strings are only
     verification candidates. A new adapter that is not registered there is `unknown` and never merges
     automatically. Never reconstruct diagrams or images.
2. Use `adapter: hf_qa` if the columns map directly. Otherwise reuse a specialised adapter or write one.
3. `selfcorr validate` checks the file, adapter name, roles and the locked protected list.
4. Run `selfcorr dataset inspect <id> --online` (schema, file sizes, row-group byte costs) and then
   `selfcorr dataset sample <id> --online --limit 100` and read the report.
5. Add a fixture to `src/selfcorr/testing/dataset_fixtures.py` (invented rows in the real schema, including edge
   cases) and expectations in `tests/unit/test_data_adapters.py`; add the id to `tests/realdata/`.

## Writing an adapter (only when configuration cannot express the layout)

Subclass `TableAdapter` in `src/selfcorr/data/adapters.py`, call `self.base_draft(...)`, then fix up only what is
dataset-specific (e.g. extract an answer from text). Register the instance in `_INSTANCES`. Rules:

* Preserve notation: never normalize question or answer text (only strip a documented wrapper such as an Alpaca
  template). Keep long metadata as a digest + length rather than dropping it.
* Never set protection, role or clearance in an adapter.
* Report problems as `draft.defects` (-> rejected) or `draft.flags`; never drop a row.
* Reference solutions/traces from other models are recorded as present (`reference_traces`) and never treated as
  subject-model traces.
* Grouping adapters (several rows per problem) set `groups_rows = True` and implement `group_key` /
  `merge_group`; staging goes through the resumable SQLite work database.
* Bump `version` when behaviour changes: it is part of the cache path, so old outputs are not reused.

## Answer validation

`check_reference_answer` labels every answer: `parsed` (Math-Verify produced a mathematical object; **not** proof
of correctness), `choice`, `requires_task_scorer`, `requires_unit_tests`, `proof`, `missing`, `unparseable`,
`multiple_candidates`, `conflicting`, `timeout`, `error`. Math-Verify runs in a worker process with a per-item
timeout; a hung call kills and restarts the worker.

## Stable identifiers

`problem_id = prob_<sha256(dataset, pinned revision, config, split, row id)[:24]>`. The row id is a native id
column when one exists (MATH-500 `unique_id`, HumanEval `task_id`, MathArena `competition#problem_idx`), else the
locator `<file path>#<row index in file>`, which depends only on file contents, never on iteration order or
sampling strategy. OpenMathReasoning uses `problem-sha256:<digest of the exact problem text>`.

## Known pitfalls (found in Stage 2)

* A row limit is not a byte limit: one DeepMath row group is ~21 MB for 1,000 rows; s1 row groups reach ~247 MB.
  Bytes are planned from Parquet footers before reading, and heavy trace columns are skipped while sampling.
* Remote text files must be read in sequential chunks (per-line reads re-fetched 26 MB for a 0.45 MB file).
* A column that is both a "trace" and the answer source (LEMMA `output`) must never be skipped.
* Scripts that call selfcorr must use `if __name__ == "__main__":` (the Math-Verify worker uses `spawn`).
