# Architecture

## Principles

1. **One implementation, configured per experiment.** All seven discovery experiments run the same code; they differ
   only in configuration (dataset, owner, quotas). No per-dataset forks.
2. **Configuration is validated, cross-checked and hashed.** Every YAML file is parsed into a strict model (unknown
   keys rejected), cross-validated with the others, and its SHA-256 recorded in each run manifest.
3. **Contracts before code.** Every persisted artifact has a versioned, immutable record type whose validators encode
   the research invariants that can be checked locally.
4. **No silent fallbacks.** Pilot/full runs cannot use synthetic data or mock backends; test runs cannot load research
   weights; unimplemented stages raise `StageNotImplementedError`.
5. **Portable artifacts.** Records store relative POSIX paths and content-derived ids; machine-specific roots come
   from the environment.

## Layout

```
configs/
  datasets/      one file per registered source (14)
  models/        subject, annotator, embedding and tiny test models
  profiles/      test, pilot, full
  experiments/   slot_01..slot_07 (owners; dataset ownership OPEN) + collection_targets.yaml (LOCKED quotas)
constraints/     candidate exact pins (cpu-test.txt; untested)
src/selfcorr/
  errors.py      exception hierarchy with CLI exit codes
  logs.py        JSON-lines structured logging
  cli.py         `selfcorr` command;  run.py: `python -m selfcorr.run` (= `selfcorr run`)
  config/        schema.py (pydantic config models), loader.py (YAML, duplicate keys, config discovery),
                 registry.py (load + cross-validate + digest)
  contracts/     versioned records: problem, trace, annotation, activation, probe, evaluation, manifest;
                 base.py (registry, migrations), io.py (JSONL/JSON), checks.py (cross-record invariants)
  data/          adapters.py (adapter registry; not implemented), quotas.py (exact quota arithmetic)
  storage/       ids.py (stable ids, canonical JSON), paths.py (artifact layout, path safety)
  orchestration/ gates.py (safety gates), stages.py (pipeline stage registry), planner.py (plans, manifests),
                 provenance.py (git, environment, package versions)
  testing/       guards.py (network block, offline env), builders.py (synthetic records)
  deduplication/ generation/ annotation/ activations/ probing/ steering/ optimization/ evaluation/ visualization/
                 docstring-only packages marking future stages (no placeholder code)
tests/           unit/ integration/ end_to_end/ fixtures/
scripts/         verify_upstream_pins.py (network; re-verifies Hub pins)
third_party/     vendoring policy (nothing vendored yet)
.github/workflows/cpu-tests.yml
```

### Deviations from the suggested structure

| Deviation | Justification |
|---|---|
| Added `config/` package | Configuration models, loading and cross-validation are one concern used by every stage. |
| Added `contracts/` package for all schemas | Data contracts are shared by every stage; one place makes versioning and migrations uniform. The suggested per-stage folders will consume them. |
| Run manifest lives in `contracts/manifest.py` | It is a versioned record like the others; `orchestration/planner.py` builds it. |
| `storage/` holds ids and path conventions (not storage backends yet) | Activation storage backends are OPEN (D-041). |
| `errors.py`, `logs.py`, `cli.py`, `run.py` at package top level | Cross-cutting; `logs` avoids shadowing the stdlib `logging` name. |
| `constraints/` directory | Holds exact pins separately from the version ranges in `pyproject.toml`. |
| `configs/experiments/collection_targets.yaml` | The LOCKED quotas are shared by all slots; keeping them in one file prevents per-slot drift. |

## Configuration flow

```
YAML files --(loader: UTF-8, duplicate-key check)--> dicts --(pydantic, extra=forbid)--> config models
   --(registry: ids == file names, alias uniqueness, adapters exist, profile/model compatibility,
      experiment slots, quota recomputation)--> Registry (+ per-file SHA-256 and a combined config digest)
```

Config discovery: explicit `--config-dir`, then `$SELFCORR_CONFIG_DIR`, then the checkout containing the package,
then a `configs/` next to a `pyproject.toml` in the current directory or a parent.

## Registries

* **Datasets:** id, aliases (case/punctuation-insensitive lookup: `DeepMath-103K` -> `deepmath_103k`), role
  (`discovery`, `discovery_backup`, `classifier_eval`, `steering_eval`), protection flags, pinned source (Hub repo +
  40-hex revision, or procedural package + tag commit), field mapping, license, sizes, exclusion rules, known issues.
  Protected roles must forbid training and hyperparameter selection and list protected splits.
* **Models:** role (`subject`, `annotator`, `embedding`, `test`), pinned revisions for research models,
  architecture (verified for the subject), sampling defaults, chat-template suffix. Test models are random-init only.
* **Profiles:** `test`, `pilot`, `full` with mode-specific rules (see safety gates).
* **Experiments:** seven slots with distinct owners; `dataset` stays `null` until D-001 is decided;
  `candidate_datasets` encode only the stated E01/E02 constraint.
* **Adapters:** `selfcorr.data.adapters.ADAPTERS`; every dataset must name a registered adapter of the right kind.

## Data contracts

| Record | Key fields | Invariants enforced locally |
|---|---|---|
| `ProblemRecord` | stable id, source dataset/revision/config/split/row, question, reference answer/solution, topic, difficulty (+ scale), duplicate/template group, owner, split, protected flag, source metadata | protected problems never in train/validation/test and never owned; discovery split members have a duplicate group; exclusions carry reasons |
| `GenerationTrace` | exact prompt/generated token ids, text, model/tokenizer revisions, sampling, seed, sample index, template id, backend, precision, length, termination, truncation, runtime, error | length = token count; truncation iff max-tokens/context-limit termination; scripted backend only for synthetic; scientific traces pinned |
| `AnnotationRecord` | linked `CorrectionEvent`s (error / recognition / attempt / success spans with char and token offsets, outcome, confidence), final-answer check, trace class, truncation, policy reference, uncertainty, review status, judge provenance, guideline version | class definitions; final correctness independent of success; mixed/uncertain/truncated-negative cases need `label_policy_id`; causal span order; mock judge only for synthetic |
| `ActivationRecord` | trace, model revision, layer, hook site, positions, event-relative positions, missing mask, extraction config, precision, shape, storage ref, checksum | layer < num_layers; shape = [positions, hidden]; present positions inside the sequence and the forward context |
| `ProbeRecord` | training datasets, model revision, layer, hook site, position label, probe kind and offset, split manifest + hash, normalization, regularization, coefficients, bias, direction method/id, metrics | predictive probes read strictly before the event; normalization on train; selection never on test; training and external-eval datasets disjoint |
| `EvaluationRecord` | condition, steering spec (direction, layer, coefficient, scaling, timing, scope), benchmark problem, partition, seed, generation config, output trace, outcomes, runtime, compute | baseline has no steering; steered/control conditions need a spec |
| `RunManifest` | run id, status, mode, profile, dataset, experiment, config digest + per-file hashes, models, stages, gates, namespace, run path, git, environment | namespace matches mode; dry runs are `planned`; running/completed runs have no failed gates; scientific runs need clean committed code |

All records share `RecordProvenance` (run id, commit, dirty flag, config digest, timestamp, namespace, synthetic
flag): synthetic records are confined to the `test` namespace; scientific records need a clean commit and config
digest. Cross-record checks (`contracts/checks.py`): group-disjoint splits, traces follow their problem's split,
annotation offsets lie inside the trace and quoted text matches, protected datasets never in probe training data.

**Versioning:** each record declares `schema_name` and `schema_version`. `load_record` refuses newer versions,
upgrades older ones through registered single-step migrations, then validates.

## Identifiers

`<prefix>_<24 hex>` = first 96 bits of SHA-256 over canonical JSON of `{"kind", "payload"}` (sorted keys, no
whitespace, no NaN, string keys only). Problem ids hash (dataset, source revision, config, split, row id); trace ids
hash (problem, model revision, template, sampling, seed, sample index). Run ids are
`run_<UTC timestamp>_<config digest[:8]>_<random 24 bits>`.

## Artifact layout and namespaces

```
$SELFCORR_ARTIFACT_ROOT/
  test/<experiment key>/runs/<run id>/{manifests,problems,traces,annotations,activations,probes,...}
  scientific/<experiment key>/runs/<run id>/...
```

The experiment key is the slot id, or `unassigned_<dataset>` for test runs before ownership is decided. Paths in
records are validated relative POSIX paths (no absolute paths, drive letters, backslashes, `..`, Windows device
names). Writers refuse to overwrite existing files.

## Safety gates (`orchestration/gates.py`)

| Gate | test | pilot | full |
|---|---|---|---|
| dataset role | discovery or backup (warn) | discovery; backup only with `--use-backup`; protected always refused | same as pilot |
| experiment assignment | warn if unassigned | **must be assigned** | **must be assigned** |
| model weights | test models only (`guard_model_load`) | research models only | research models only |
| authorization | none | `--authorize-pilot` | `--authorize-full <assigned experiment id>` |
| resume | refused (not supported) | allowed | allowed |
| persistent storage | default `./artifacts` allowed | explicit root outside the checkout | explicit root outside the checkout |
| resource budget | n/a | wall-clock, GPU and storage budgets set | same |
| candidate pool | warn if empty | procedural generators required | warn below 50,000 |
| network | **enforced**: `execute()` blocks Python sockets/DNS and sets HF offline mode | allowed | allowed |
| generation context | n/a | `max_prompt_tokens + max_new_tokens` <= subject positions | same |
| annotation context | n/a | trace + prompt + overhead fits the judge (fails today, D-055) | same |

`execute(plan)` enforces the gates and then calls each stage; in Stage 1 every stage after configuration validation
raises `StageNotImplementedError` naming its roadmap stage.

## Data layer (Stage 2)

```
src/selfcorr/data/
  budget.py          DataBudget, ByteMeter (pre-authorizes every network range request), disk checks
  access.py          HubSource (metered huggingface_hub reads, revision verification, bounded retries, error
                     mapping, token scrubbing), SnapshotSource, FixtureSource
  readers.py         Parquet footer layout + row-group reads (pyarrow), sequential-chunk JSONL/CSV readers
  adapters.py        TableAdapter (config-driven) + 8 dataset-specific adapters; Draft objects
  answers.py         Math-Verify worker process (per-item timeout, restart), answer classification
  eligibility.py     accepted / rejected / quarantined / unsupported with reasons
  standardize.py     Draft -> ProblemRecord v2 (protection, role, clearance from the registry)
  store.py           data-root layout, atomic checksummed shards, checkpoints, SQLite work DB, status
  pipeline.py        sample/full preparation with resume and reports
  provision.py       full-download plan, authorization, snapshot_download, verification
  dedup_interface.py candidates for Stage 3 (registry-derived protection)
src/selfcorr/data_cli.py   `selfcorr dataset list|inspect|sample|validate|prepare|provision|status|report|parity`
src/selfcorr/testing/dataset_fixtures.py   synthetic rows in every dataset's real schema
```

Access paths are explicit and never substituted: `--online` (bounded live reads), `--fixture DIR` (offline tests,
records marked synthetic), a provisioned snapshot (`prepare`), or local generation (Reasoning Gym). New contracts:
`ProblemRecord` v2 (migration from v1 registered) and `DatasetManifest` v1. Exit code 5 = upstream blocked or
unavailable.

## Integrity rules added in Stage 1B

* Record ids are bound to content: `ProblemRecord.problem_id` and `GenerationTrace.trace_id` must equal the ids
  recomputed from their fields.
* Protection is derived, not declared: `contracts.checks.check_problem_against_registry` compares each problem's
  `protected_evaluation`, owner and source revision with the registry. Every ingesting or splitting stage must call it.
* `collection_targets.yaml` holds a locked `protected_evaluation_datasets` list that must match the dataset flags.
* Manifests verify `config_digest` against `config_files`, and the digest prefix embedded in the run id.
* `pydantic.BaseModel.model_construct` (which skips validation) is banned in `src/` by a hygiene test.
* The CLI forces UTF-8 output (configs contain non-ASCII special tokens).

## Hook semantics (D-022, pending validation)

`resid_post` at layer L is the output hidden state of decoder layer L (zero-based) for every layer, i.e.
`model.model.layers[L]` output; for the last layer this is before the final RMSNorm. In HF `output_hidden_states`
this equals `hidden_states[L + 1]` for L < n-1, but HF hidden states do not reflect forward-hook edits, so steered
activations must be read with hooks. Positions index `prompt_token_ids + generated_token_ids`.

## CLI

```
selfcorr list {datasets,models,profiles,experiments,stages,adapters} [--role R] [--json]
selfcorr show {dataset,model,profile,experiment} ID [--json]
selfcorr validate | quotas
selfcorr plan --dataset D --mode {test,pilot,full} [--resume] [--authorize-pilot] [--authorize-full EXP]
              [--use-backup] [--artifact-root DIR] [--manifest-out FILE] [--json]
selfcorr run  (same options) [--dry-run]
python -m selfcorr.run --dataset D --mode M ...        # same as `selfcorr run`
```

Exit codes: 0 success, 2 configuration/data error, 3 refused by a safety gate, 4 stage not implemented.

## Extension points

* New dataset: add a YAML file (and an adapter only for a new layout).
* New record version: bump the `schema_version` literal and register a migration from the previous version.
* New stage: implement it, flip `implemented` in `orchestration/stages.py`, add tests.
