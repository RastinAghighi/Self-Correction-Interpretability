# Testing Strategy

## Tiers

| Tier | Location | Runs | Network | Models | Purpose |
|---|---|---|---|---|---|
| Unit | `tests/unit/` | every commit (CI), locally | blocked | none in Stage 1 | configuration, registries, contracts, ids, paths, gates, CLI, hygiene |
| Integration | `tests/integration/` | every commit | blocked | none in Stage 1 | every dataset x every mode through planner -> manifest -> disk |
| End to end | `tests/end_to_end/` | from roadmap stage 10 | blocked | tiny random Llama | full pipeline on small real samples + controlled fixtures |
| Network | marked `@pytest.mark.network` | on demand (`-m network`) | allowed | none | bounded real-sample checks of every registered source (stage 1) |
| GPU smoke | `experiments`/scripts on RunPod | manually, stage 11 | allowed | real research models | tokenizer conventions, determinism, alpha=0 identity, throughput |

The default suite (`python -m pytest`) deselects `network` tests (`pyproject.toml`), sets the Hugging Face offline
variables and patches socket connections so any attempted connection raises `NetworkBlockedError`
(`tests/conftest.py`, `selfcorr.testing.guards`).

## Two kinds of tests, kept apart

* **Transformer-operation tests** (roadmap stage 3 onward) use real `transformers` Llama implementations with random
  weights (`tiny_llama_4l`: 4 layers, hidden 64; `tiny_llama_32l`: 32 layers for all-layer traversal). They check
  mechanics: hook placement, layer indexing, exact-token replay, steering arithmetic, storage round trips.
* **Synthetic scientific-outcome tests** use controlled fixtures, never tiny-model generations, because a random
  model cannot solve or self-correct. Planned fixtures: correct reasoning, incorrect reasoning, successful
  self-correction, unsuccessful correction, correct-to-incorrect revision, multiple correction events, truncated
  responses, malformed annotation responses, and activations with a planted predictive direction.

Every synthetic record is marked `synthetic` and confined to the `test` namespace by the contracts themselves.

## Stage 1 coverage

| Requirement | Tests |
|---|---|
| Valid/invalid configuration loading, missing fields, typos, wrong types | `test_config_loading.py` |
| Registry completeness, unique ids/aliases, roles, active vs backup, protected evaluation, pinning, adding a dataset | `test_dataset_registry.py` |
| Seven experiment slots, owners, OPEN ownership, assignment rules | `test_experiments.py` |
| Quota arithmetic, split ratios, 224 classifiers, table/aggregate consistency | `test_quotas.py` |
| Profile validation, incompatible settings | `test_profiles.py` |
| No research weights in test mode, no accidental pilot/full, storage/budget/authorization gates | `test_safety_gates.py` |
| Stable ids (golden values computed independently with `sha256sum`) | `test_ids.py` |
| Schema serialization, versions, migrations, malformed records, research invariants | `test_contracts.py`, `test_jsonl_io.py` |
| Cross-platform paths | `test_paths.py` |
| Run manifests | `test_manifest.py`, `tests/integration/test_plan_every_dataset.py` |
| CLI help, listing, show, validate, dry-run, explicit failure for unimplemented stages, exit codes, `python -m selfcorr.run` | `test_cli.py` |
| Structured logging, network guard | `test_logging_and_guards.py` |
| Credential and large-artifact exclusion | `test_repo_hygiene.py` |
| Stage registry, adapters not implemented, provenance (git, environment without identity) | `test_stages_and_provenance.py` |

Tests mutate copies of the real configuration (`config_copy` fixture) rather than hand-written fake configs, so a
test failure means the real configuration's rules changed.

## Commands

```bash
python -m pip install -e ".[test]" -c constraints/cpu-test.txt
python -m pytest -q            # run twice to check repeatability
python -m pytest -q -m network # bounded network checks (none in Stage 1)
```

CI (`.github/workflows/cpu-tests.yml`): Ubuntu and Windows, Python 3.11 and 3.12; asserts torch/transformers/vLLM/
datasets are not installed in the CPU environment; runs `selfcorr validate`, a dry run, and the suite twice.

## Dataset tests (Stage 2)

| Suite | How to run | Network | Data |
|---|---|---|---|
| Offline dataset tests (`tests/unit/test_data_*.py`, `test_reasoning_gym_library.py`) | default `python -m pytest` | blocked | synthetic fixtures written at test time in each dataset's real schema |
| Real-data integration (`tests/realdata/`) | `python -m pytest -m network tests/realdata -rs` (HF offline vars unset) | allowed, bounded (200 MB budget per dataset) | actual upstream rows at the pinned revisions, into a temp dir outside the repo |

Optional dependencies skip with an explicit reason: core-only environments skip Parquet, Math-Verify and
huggingface_hub tests (CI `test` job); the CI `data-extras` job installs `.[test,data,verify]` (+ `procedural` on
Linux, where Reasoning Gym's `pycosat` builds). Inaccessible resources are reported as `BLOCKED` skips, never as
passes. Routine CI never needs Hugging Face availability or credentials.

## Execution status

Stage 1 wrote the suite without executing it. Stage 1B executed it on Python 3.12.10 (Windows 11): initially 305
collected cases (303 passed; 2 failures caused by a test-construction defect), then 321 cases after corrections and
new regression tests, passing in two consecutive runs. Details: `docs/STAGE_01_VERIFICATION_REPORT.md`.

## M1 contract tests (2026-12-05)

| Suite | Covers |
|---|---|
| `tests/unit/test_m1_pool_roles.py` | canonical questions and memberships, equivalence vs leakage relevance (Q4), candidate vs verified evidence, reference disagreement and quarantine, protected precedence, dedup release consistency, research-role compatibility, group isolation, frozen evaluation, release references |
| `tests/unit/test_m1_collection_trace.py` | collection assignments, adaptive rounds, technical retries, accepted-attempt uniqueness, `ReasoningTrace` identities/views/token accounting, historical v1/v2 readability, provenance-preserving migration, the legacy-writer scientific refusal |
| `tests/unit/test_m1_capture.py` | the 20 activation completeness cases (policy-relative completeness, terminal token, post-termination and padding exclusion, plan fixed before execution, independent integrity/publication/eligibility, origin, native dtype, empty expected set) plus position sets and intervention contexts |
| `tests/unit/test_m1_retention_readiness.py` | multi-role retention, review vs authorization vs deletion, backup evidence, append-only history, compute measurements, operation-specific readiness |
| `tests/unit/test_m1_register_and_configs.py` | decision-register integrity (unique ids, superseded references, traceability, Q4 verbatim) and the inactive target configuration schemas |
| `tests/unit/test_m1_1_corrections.py` | M1.1: group-level lifecycle compatibility from bound evidence, derived balanced evaluation, manifest identity binding, release-level integrity (cross-group leakage edges, extraneous members, conflicting sources, protection, content digests), historical claims, capture cross-record provenance and layer scope, retention temporal semantics, readiness threshold/binding/prerequisite/authorization checks and operation families |

These are contract-level tests on synthetic records. They do not establish runtime enforcement (M2-M8) or any
scientific readiness.

## Network policy: what is actually enforced

* Default pytest suite: `tests/conftest.py` blocks `socket.connect`, `connect_ex`, `create_connection` and
  `getaddrinfo` for every test not marked `network`, and sets the Hugging Face offline variables.
* Test-profile execution: `orchestration.planner.execute` wraps every stage in the same socket/DNS block plus
  `offline_environment()` whenever the profile has `allow_network: false` (regression-tested; before Stage 1B the
  flag was only reported by a gate).
* Scope limit: the socket patch covers in-process Python networking only. Child processes and native libraries with
  their own sockets are not covered; the inherited `HF_HUB_OFFLINE` / `HF_DATASETS_OFFLINE` / `TRANSFORMERS_OFFLINE`
  variables are the defence there. Future stages that spawn workers must preserve that inheritance.
* Research weights: no model loader exists yet. `gates.guard_model_load` must be called by every future loader; the
  registry forbids the test profile from referencing research models; no torch/transformers is installed in the CPU
  environment.

## Invariants that need enforcement in later stages

Schema validation constrains individual records; it does not prove the pipeline will obey the invariants. Later
stages must call, and test that they call:

| Invariant | Enforcement point still to be built |
|---|---|
| Protected precedence / no protected data in training | stage 2 dedup; every ingest/split calls `check_problem_against_registry`; probe training calls `check_probe_training_data` |
| Group-disjoint splits incl. repeated generations | stage 4 selection calls `check_group_disjoint_splits` and `check_traces_follow_problem_splits` |
| No future-token leakage | stage 6 feature builders must derive `extraction_offset_tokens` from real event offsets, not caller input |
| No test-set tuning | stage 8 objectives must be unable to load test partitions |
| Exact token replay | stage 5 replays stored ids; checksum activations |
| Context limits | stage 4 engines must set `max_model_len` from the profile and refuse longer inputs; never truncate |
| Truncation not mapped to negatives | stage 4 labelling must pass a `label_policy_id` or leave traces `uncertain` |
