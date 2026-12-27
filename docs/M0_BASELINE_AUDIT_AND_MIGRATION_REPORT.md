# M0 — Baseline Audit and Migration Specification

| Item | Value |
|---|---|
| Checkpoint | M0 (inspection, audit and planning only) |
| Audit date | 2026-12-04 |
| Repository | `RastinAghighi/Self-Correction-Interpretability` (local checkout `C:\Dev\Self-Correction-Interpretability`) |
| Checked-out branch | `main` (required branch `activations` — see §3.2; identical commit and tree) |
| HEAD | `b531ae4f8f0be4d6c01bba0de09e3cc8f3f93eeb` ("Research infrastructure") |
| Offline baseline | **685 passed, 1 skipped, 21 deselected, 0 failed** (two consecutive runs) |
| Recommended M0 outcome | **CONDITIONAL GO** (§20) |
| Repository changes | This report only (untracked, not staged). No source, test, config or decision file modified. |

Evidence labels used throughout:

* **[V]** verified implementation fact (file and line read during this audit);
* **[T]** result of executing the offline suite during this audit;
* **[H]** historical result reported in an earlier stage report, not re-executed here;
* **[I]** inferred consequence;
* **[P]** proposed future architecture (not implemented, not approved);
* **[U]** unverified assumption that needs a named check.

Line numbers refer to HEAD `b531ae4`. Transformers line numbers refer to the locally installed
`transformers==5.20.2` in `.venv` (read-only inspection, no download).

---

## 1. Executive summary

### 1.1 Repository state

* The local checkout is the expected repository (remote `origin` = `https://github.com/RastinAghighi/Self-Correction-Interpretability.git`),
  HEAD `b531ae4`, clean working tree, nothing staged. **[V]**
* The checked-out branch is **`main`, not `activations`**. All eleven local branches (and their `origin/*`
  counterparts as last fetched) point at the same commit `b531ae4`, and `HEAD^{tree}` = `activations^{tree}` =
  `origin/activations^{tree}` = `0d0c7924…`. The audited content is therefore byte-identical to the
  `activations` branch, but the audit was not formally run *on* `activations`. No branch was switched. **[V]**
* The repository has a single commit (fresh history from the Stage 5D migration). **[V]**

### 1.2 Offline baseline

* Canonical command (CI and `docs/TESTING_STRATEGY.md`): `python -m pytest -q -ra` with the Hugging Face offline
  variables; pytest `addopts` deselects `network` and `browser` markers. **[V]**
* Executed twice in the project `.venv` (Python 3.12.10, torch 2.14.0+cpu, transformers 5.20.2):
  **685 passed, 1 skipped, 21 deselected, 0 failed, exit code 0**, 93–96 s each, no warnings. **[T]**
* This matches the historical Stage 5D baseline (685 passed, 1 skipped, 21 deselected,
  `docs/STAGE_05D_MIGRATION_REPORT.md` line 35). **[H]+[T]**
* The 21 deselected tests (20 `network`, 1 `browser`) were **not** executed: they download pinned tokenizer files,
  dataset samples or drive a local browser. The historical baseline is reproduced for the offline portion only.

### 1.3 Major findings

1. **The superseded architecture is structurally enforced, not just documented.** Seven experiment slots,
   per-experiment quotas (D-004/D-005), `num_discovery_experiments: 7`, the 224-classifier aggregate, the
   dedup `allocation_priority` and the D-001 ownership gate are validated by the config schema, the registry
   cross-validation, `data/quotas.py`, `dedup/engine.py`, `orchestration/gates.py` and `annotation/readiness.py`,
   and asserted by ~60 tests. Changing them is a coordinated contract migration (§17.2), not an edit. **[V]**
2. **Global dedup has one equivalence relation.** Exact and judged-duplicate edges are merged by union-find into
   one cluster per problem; there is no distinction between *equivalent questions* (to collapse) and *related
   problems* (to group for leakage only); cross-dataset clusters keep only the `allocation_priority` winner; a
   kept record does not carry its other source memberships; reference-answer conflicts across cluster members are
   not compared. The retrieval, verification, protected-precedence and release machinery is reusable. **[V]**
3. **Generation is already Transformers-capable, and vLLM is still the configured production backend.**
   `HFTransformersBackend` (explicit `GenerationConfig`, Hub-override refusal, left padding, exact prompt
   preservation, first-EOS cut) is sound and tested on tiny models. But `configs/profiles/{pilot,full}.yaml`
   set `generation_backend: vllm` and `annotation_backend: vllm`, the generate CLI defaults pilot/full to the
   profile backend, and the readiness gates require `vllm_detokenization_parity` and `pretrained_replay_parity`
   before production annotation. **[V]**
4. **No activation capture, storage or probing code exists.** `activations/`, `probing/`, `steering/`,
   `evaluation/`, `optimization/`, `visualization/` and `deduplication/` are docstring-only packages; the storage
   package holds IDs and paths only. `ActivationRecord` v1 is a replay-oriented placeholder contract. **[V]**
5. **The tokenizer safeguards are real and well tested** (generic `PreTrainedTokenizerFast` loader, SHA-256 file
   pins, Rust-pipeline component comparison, chat-template and special-ID checks, ByteLevel-faithful alignment
   with abstention). They must be preserved unchanged. **[V]**
6. **Transformers 5.20.2 constraints that shape M3/M4** (local source inspection): `output_hidden_states` replaces
   the last hidden state with the **post-final-RMSNorm** tensor; `generate()` samples with the **global** torch RNG
   (`torch.multinomial`, no per-row generator); finished rows keep being forwarded with `pad = EOS = 128001`;
   decoder-layer forward hooks receive `position_ids` and can be registered with `with_kwargs`/`prepend`. **[V]**
7. **Existing step-boundary anchors are not causally identifiable.** `AnchorPolicy.kind = "segment_end"` uses
   `paragraph-sentence-v1` segmentation, whose boundaries depend on look-ahead characters (next-character
   capitalisation, trailing whitespace, LaTeX-region closure). This conflicts with the approved
   "causally identifiable reasoning-step boundaries" policy. **[V]+[I]**
8. **The terminal emitted token has no original activation, and the annotation side does not know it.**
   `anchors_for` can emit the final generated position; under original-generation capture that position was
   never processed (unbatched) or was processed only as a post-terminal artefact of batching. **[V]+[I]**
9. **Cross-record invariant checks are not wired into any production path.** `check_group_disjoint_splits`,
   `check_traces_follow_problem_splits` and `check_probe_training_data` are called only by tests. **[V]**
10. **No scientific artefacts exist yet** (`configs/annotation/validation_status.yaml`: real DeepSeek generation,
    replay parity and dedup final release all `not_run`). Contract versions can therefore be bumped without a
    data-migration burden; only fixtures and tests move. **[V]+[I]**

### 1.4 Critical blockers

* **For M1: none that require code changes.** Two owner actions are requested (§20): confirm that the
  `main`/`activations` equivalence is acceptable for this baseline, and acknowledge the clarification questions
  in §16.4.
* For scientific operations (not M1): global dedup final release, pinned pretrained capture validation, human
  calibration, judge acceptance and the ~2K pilot all remain blocked (§15).

### 1.5 Is M1 ready to begin after owner approval?

Yes. M1 (decision register and shared data contracts) depends only on findings in this report and on the
approved A–H methodology. §17.1 gives a precise starting scope.

---

## 2. Scope and audit coverage

### 2.1 Inspected in full or in the relevant sections

| Area | Files |
|---|---|
| Decisions and architecture | `docs/RESEARCH_DECISIONS.md` (full), `docs/ARCHITECTURE.md` (full), `docs/IMPLEMENTATION_ROADMAP.md` (full), `docs/TESTING_STRATEGY.md` (full); `docs/STAGE_05D_MIGRATION_REPORT.md` (baseline lines) |
| Configuration | all `configs/experiments/*` (collection targets, three slots read in full, reduced set), `configs/profiles/*.yaml`, `configs/generation/default.yaml`, `configs/models/deepseek_r1_distill_llama_8b.yaml`, `configs/models/tiny_llama_32l.yaml`, `configs/dedup/global.yaml`, `configs/annotation/{annotation,production,validation_status}.yaml`, `configs/annotation/external_resources.yaml` (structure), all 14 `configs/datasets/*.yaml` (role, protection, size, licence, gating fields) |
| Dependencies and CI | `pyproject.toml`, `constraints/*` (4 files), `.github/workflows/cpu-tests.yml`, `.env.example`, `.gitignore` |
| Generation | `src/selfcorr/generation/{backends,models,interventions,prompts,collection,__init__}.py` (full), `tokenizer_parity.py` (header and probe set), `src/selfcorr/generate_cli.py` (full) |
| Contracts | `contracts/{trace,activation,common,probe,problem,probe_labels,checks}.py` (full or relevant sections), `contracts/trace_annotation.py` (record, coordinate frame, completion), `contracts/reasoning_source.py` (kinds) |
| Config and orchestration | `config/schema.py` (dataset, profile, experiment and collection models), `config/registry.py` (load and cross-validation), `data/quotas.py`, `orchestration/{gates,stages}.py` |
| Dedup | `dedup/engine.py` (header, scope, inputs, release status, collect/exact/minhash/embed/knn/judge/resolve/export), `dedup/backends.py` (`knn_pairs`), `dedup/distribute.py` (header), `dedup_cli.py` (slot resolution) |
| Annotation | `annotation/{eligibility,readiness}.py` (full), `annotation/labels.py` (anchors, populations, config), `annotation/segmentation.py` (method), `annotation/pipeline.py` (entry points), `annotation/judging/capabilities.py` (catalogue entries) |
| Storage and IDs | `storage/ids.py` (full), `storage/paths.py` (outline), `storage/__init__.py` |
| Placeholders | `activations/`, `probing/`, `steering/`, `evaluation/`, `optimization/`, `visualization/`, `deduplication/` `__init__.py` |
| Tests | `tests/conftest.py`, `src/selfcorr/testing/guards.py`, all marker/skip conditions, all subprocess and download call sites, function lists of the 48 collected test files, bodies of the HF-backend, replay, vLLM, inventory and hygiene tests |
| Scripts | `scripts/repository_inventory.py` (scan rules), list of all scripts |
| Upstream (local, read-only) | installed `transformers` 5.20.2: `models/llama/modeling_llama.py`, `utils/output_capturing.py`, `generation/utils.py` (`StopCheck`, `DeferredStopCheck`, `_prefill`, `_sample`, position-ID preparation, auto-compile criteria), `generation/logits_process.py` (warper classes), `cache_utils.py` (`DynamicCache` methods); `torch.nn.Module.register_forward_hook` signature; `safetensors` bf16 round trip |

### 2.2 Inspected partially or by targeted search

* `annotation/` submodules other than those above (human workflow, evaluation statistics, external adapters,
  judging strategies, escalation, costs): inspected through their decision-register entries, imports, call sites
  and tests rather than line by line. Their behaviour is preserved by the migration and is not changed by A–H.
* `data/` package (adapters, access, readers, pipeline, store, provision): inspected for conflict handling,
  template groups and registry checks only.
* Stage reports 01–05C, `UPSTREAM_CODE_AUDIT.md`, `RUNPOD_*`, dataset audits and guides: searched for vLLM, replay,
  baselines and decisions; not reread in full.

### 2.3 Not inspected or not validated

* The 21 deselected network/browser tests were not executed (downloads and local browser).
* No pretrained model, tokenizer file, dataset, external judge or GPU was used. Every statement about pretrained
  numerical behaviour is **[U]** until Level 2–3 validation.
* External upstream sources (vLLM, SAE Lens, Sparsify, Mosaic Streaming, TransformerLens, Zarr, scikit-learn) are not
  installed locally and were not fetched; statements about them are limited to what the repository records.
* `docs/REPOSITORY_INVENTORY.md` is a generated file and will not list this new report until regenerated.

---

## 3. Local environment and Git state

### 3.1 Commands executed (read-only)

```powershell
Get-Location                                  # C:\Dev\Self-Correction-Interpretability
git rev-parse --show-toplevel                 # C:/Dev/Self-Correction-Interpretability
git branch --show-current                     # main
git rev-parse HEAD                            # b531ae4f8f0be4d6c01bba0de09e3cc8f3f93eeb
git log -1 --oneline                          # b531ae4 Research infrastructure
git status --short                            # (empty)
git diff --stat                               # (empty)
git diff --cached --stat                      # (empty)
git branch -a -vv                             # 11 local branches, all b531ae4, each tracking origin/<same>
git remote -v                                 # origin https://github.com/RastinAghighi/Self-Correction-Interpretability.git (fetch/push)
git log --oneline -n 20 --all --decorate      # one commit; every local and remote branch points at it
git rev-parse "HEAD^{tree}" "activations^{tree}" "origin/activations^{tree}"
                                              # 0d0c79243b882f9f1c0f88e5aa3b2a62bdc24d41 (all three)
git status --short --ignored                  # ignored: .venv/ and __pycache__/ directories only
```

No fetch, pull, checkout, stash, reset or staging was performed. The remote URL contains no credentials.

### 3.2 Findings

| Item | Result |
|---|---|
| Repository root | `C:\Dev\Self-Correction-Interpretability` — expected project |
| Branch | `main` ≠ required `activations` (**mismatch, reported, not switched**) |
| Branch content equivalence | Same commit `b531ae4` and same tree `0d0c7924…` as local `activations` and `origin/activations` (as of the last fetch, which was not refreshed) |
| HEAD vs historical remote commit | Identical (`b531ae4f8f0be4d6c01bba0de09e3cc8f3f93eeb`) |
| Local modifications / staged changes | None before the audit |
| Relevant untracked files | None before the audit; after the audit: this report only |
| Branches present | `activations, annotation, classifier, datasets, evaluation, generation, hybrid-intervention, main, sae, steering, token-intervention` |

**Interpretation.** Because the trees are identical, the baseline and audit apply to the content of
`activations`. They are not, formally, results obtained on the `activations` branch. Remote state was not
refreshed (no fetch), so whether `origin/activations` has moved since the last fetch is **[U]**.

### 3.3 Python environment

| Item | Value |
|---|---|
| OS | Microsoft Windows 11 Home, NT 10.0.26200 |
| System interpreter on PATH | CPython 3.12.10 (user-profile installation; path redacted) |
| Project environment | `.venv` (venv, `include-system-site-packages = false`, created from the same CPython 3.12.10) — used for all tests |
| Project install | `selfcorr 0.1.0.dev0`, editable |
| Test runner | pytest 9.2.0 |
| Node.js | v26.13.1 (used by `tests/unit/test_webtool.py` for browser-logic tests; local only) |
| GPU | none (`torch.cuda.is_available() == False`; CPU build `2.14.0+cpu`) |

Installed packages relevant to the audit (exactly matching `constraints/models-test.lock.txt`):
`torch 2.14.0`, `transformers 5.20.2`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `huggingface_hub 2.4.0`,
`pyarrow 26.0.1`, `numpy 2.5.5`, `datatrove 0.10.1`, `math-verify 0.9.0`, `pydantic 2.14.3`, `PyYAML 6.0.3`,
`regex 2026.11.9`. **Not installed:** `vllm`, `accelerate`, `zarr`, `ml_dtypes`, `scikit-learn`, `scipy`,
`sentence-transformers`, `optuna`, `datasets`, `transformer_lens`, `sae_lens`, `sparsify`, `streaming`,
`reasoning-gym` (pycosat is not buildable on stock Windows). **[V]**

Dependency files: `pyproject.toml` (core + extras), `constraints/cpu-test.txt` (top-level pins),
`constraints/{cpu-test,data-test,models-test}.lock.txt` (full locks). The `.venv` corresponds to the
`test,data,verify,dedup,models` extras (the CI `models` job). Nothing was installed or upgraded.

---

## 4. Offline baseline reproduction

### 4.1 Safety analysis performed before execution

| Concern | Evidence | Conclusion |
|---|---|---|
| Network | `tests/conftest.py:20-30` autouse fixture sets `HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY`, deletes `HF_TOKEN`/`SELFCORR_*`, and wraps every non-`network` test in `block_network()` (`testing/guards.py:38-72`: patches `socket.connect`, `connect_ex`, `create_connection`, `getaddrinfo`) | In-process networking is blocked |
| Deselection | `pyproject.toml:112` `addopts = "--strict-markers -m \"not network and not browser\""` | 20 network tests and 1 browser test are never collected for execution |
| Model downloads | Only `tests/realdata/*` call `snapshot_download` (both `network`-marked). Model tests build `LlamaForCausalLM` from `LlamaConfig` with random weights (`generation/models.py:73-96`); tokenizer tests build tokenizers in `tmp_path` and load with `local_files_only=True` | No weights or tokenizer downloads |
| GPU | No `cuda` use in selected tests; CPU-only torch build | No GPU execution possible |
| Subprocesses | `test_cli.py` (`python -m selfcorr …`, inherits the monkeypatched offline environment), `test_webtool.py` (local Node), `test_repository_inventory.py` and `test_stages_and_provenance.py` (`git` in `tmp_path`) | Local only; the socket patch does not cover child processes, but they inherit the offline variables and run only `--help`, `show`, `--dry-run` |
| Paid inference / judges | Dedup judge tests use a loopback stub server (`allow_loopback`) | No external endpoint |
| Artifacts | Tests write under `tmp_path`; `-p no:cacheprovider` prevents `.pytest_cache` | Working tree unchanged after both runs (verified with `git status`) |

### 4.2 Execution

```bash
# environment (both runs)
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
# collection counts
.venv/Scripts/python.exe -m pytest --collect-only -q                     # 685/706 collected (21 deselected)
.venv/Scripts/python.exe -m pytest --collect-only -q -m "network or browser"   # the 21 deselected tests
# run 1
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider --durations=15
# run 2 (warnings shown instead of escalated, to surface any)
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider -W default
```

| Metric | Run 1 | Run 2 |
|---|---|---|
| Interpreter | `.venv` CPython 3.12.10 | same |
| Collected (selected) | 685 of 706 | 685 of 706 |
| Passed | **685** | **685** |
| Failed | 0 | 0 |
| Skipped | 1 | 1 |
| xfail / xpass | 0 / 0 | 0 / 0 |
| Deselected | 21 | 21 |
| Runtime (pytest) | 92.75 s | 93.64 s |
| Exit code | 0 | 0 |
| Warnings | none reported | none reported (with `-W default`) |

The single skip is a module-level `importorskip`: `tests/unit/test_reasoning_gym_library.py:15` —
"BLOCKED here: reasoning-gym (pycosat) is not installable". It is an environment/platform limitation recorded since
Stage 2, not a failure.

Slowest tests (run 1): `test_dedup.py::test_prepare_all_reports_blocked_procedural_and_is_idempotent` (12.7 s setup),
`test_data_adapters.py::test_every_adapter_standardizes_its_fixture[big_math_rl_verified]` (9.9 s), then all < 3 s.

### 4.3 Excluded tests (not executed)

| Test | Reason |
|---|---|
| `tests/realdata/test_upstream_datasets.py` (15 tests: 13 parametrized datasets, Reasoning Gym generation, HumanEval+ parity) | `network`: bounded downloads of upstream rows |
| `tests/realdata/test_external_annotation_samples.py` (3) | `network`: PRM800K, ProcessBench, ReasoningFlow samples |
| `tests/realdata/test_deepseek_tokenizer_loading.py::test_production_loader_matches_tokenizer_json` | `network`: downloads pinned DeepSeek tokenizer files |
| `tests/realdata/test_deepseek_tokenizer_alignment.py::test_pinned_tokenizer_alignment` | `network`: same |
| `tests/integration/test_annotation_tool_browser.py::test_annotation_pages_in_a_headless_browser` | `browser`: drives a local Chrome/Edge |

Historical status [H]: Stage 5D reports these as passed on 2026-11-30 when run deliberately. They are not part of
the offline baseline and were not re-run (download restriction).

### 4.4 Comparison with the historical baseline

The offline baseline is reproduced exactly: 685 passed / 1 skipped / 21 deselected, identical to Stage 5D. **[T]**
Caveat: executed on `main` (tree-identical to `activations`).

---

## 5. Current repository architecture

### 5.1 Implemented layers

```
configs/ ──(loader: strict YAML)──> config/schema.py ──> config/registry.py ──(cross-validate, digest)──> Registry
                                                         │ requires: 7 slots == num_discovery_experiments,
                                                         │ quotas recomputed (data/quotas.py), protected list == flags
                                                         ▼
data/ (Stage 2)  adapters → answers (Math-Verify worker) → eligibility → standardize → ProblemRecord v2 shards
                                                         ▼
dedup/ (Stage 3) collect → exact → minhash(DataTrove) → embed(BGE-M3) → knn → judge(OpenAI-compatible) → resolve
                 (union-find; protected precedence; allocation_priority winner; keep_one; 80/10/10 group-hash split)
                 → export cleaned/<dataset>/ (generation_clearance=cleared) + protected hash manifests + release status
                                                         ▼
generation/ (Stage 4) items_from_cleaned / fixtures → render_prompt (chat template, exact ids)
                 → backend {HFTransformersBackend | VLLMBackend | ScriptedBackend} → GenerationTrace v2
                 → collection.py (run key, sqlite attempts, atomic checksummed shards, resume, quarantine)
                                                         ▼
annotation/ (Stage 5A–5C) segmentation → judge request (manual/scripted backends) → pipeline (quote resolution,
                 ByteLevel alignment) → TraceAnnotation v1 → labels (populations, P1–P5 candidates, anchors)
                 human workflow (assignment, blind tasks, adjudication, browser tool) · lifecycle roles · judge
                 benchmark/freeze/acceptance · escalation · costs · eligibility roles · readiness report
                                                         ▼
activations/ probing/ steering/ evaluation/ optimization/ visualization/ deduplication/   — docstrings only
```

`orchestration/stages.py:38-56`: the integrated `selfcorr run` pipeline implements only `validate_configuration`;
dedup, generation and annotation are standalone command groups (`selfcorr dataset|dedup|generate …`). **[V]**

### 5.2 Classification of components

| Component | Status |
|---|---|
| Config registry, contracts, IDs, paths, gates, CLI, provenance | Active runtime |
| Dataset adapters, preparation, provisioning | Active runtime (12/14 sources validated on real samples [H]) |
| Global dedup engine + distribution | Active runtime, never run at scale; final release `not_run` |
| `HFTransformersBackend`, collection store | Active runtime, tested on tiny CPU models only |
| `VLLMBackend` | Implemented, exercised only through a contract stub; never executed for real |
| `ScriptedBackend`, reasoning fixtures | Test-only |
| Intervention seam (`generation/interventions.py`) | Implemented hook seam, no intervention implemented |
| Annotation pipeline, labels, human workflow, evaluation, readiness | Active runtime, offline-tested; no scientific use yet |
| Long-context strategies `contextual_segmented`, `hybrid` | Experimental (D-125) |
| `ActivationRecord`, `ProbeRecord`, `EvaluationRecord` contracts | Placeholder contracts with no producer |
| `AnnotationQuotaStop` | Interface stub that raises (`collection.py:165-182`) |
| `activations/` … `visualization/`, `deduplication/` packages | Docstring-only placeholders (the `deduplication/` docstring is stale: dedup lives in `dedup/`) |
| Historical documentation (Stage reports, roadmap, RunPod plans) | Historical; several describe vLLM/replay as the plan |

---

## 6. Approved methodology summary (A–H)

### 6.1 Approved principles (to implement; not to reopen)

* Subject model `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` @ `6a6f4aa4…` (model and tokenizer), 32 blocks, d=4096,
  frozen; existing tokenizer and template validation preserved.
* One **master discovery pool**: global dedup across all eligible sources; multiple source memberships, original
  records and variants preserved; stable canonical question IDs and leakage-group IDs; equivalent vs related
  problems distinguished; reference conflicts resolved or quarantined; protected precedence; complete dedup before
  release; no equal representation or source-specific primary classifiers required.
* Four primary trace populations (successful local self-correction; incorrect without correction; correct without
  correction; unsuccessful self-correction), harmful/uncertain/unresolved/censored kept identifiable; ~50 %
  positive / ~50 % negative as an **initial planning target**.
* Predetermined randomized/stratified candidate order; adaptive quota-based stopping independent of classifier
  test performance.
* Separated research populations (training, development validation, balanced final evaluation, natural
  calibration, untouched natural final evaluation, natural SAE reservoir, optional confirmation sets, protected
  benchmarks) with problem-group isolation; natural evaluation questions chosen before outcomes are observed.
* Annotation methodology of Batches A–D unchanged (taxonomy, evidence, lifecycle, human validation, judge protocol).
* P1–P5 operational definitions unchanged; pooled base sweep 32 × 5 = 160 classifiers.
* **Original-generation activation capture** at `resid_post` (all 32 blocks, 0–31, layer 31 before the final RMSNorm),
  native dtype, one accepted natural trace per canonical question; eligibility determined after capture; replay
  optional and never silently substituted; terminal emitted tokens without a forward pass recorded as missing.
* Transformers + PyTorch only for the primary pipeline; tokenizer loader preserved.
* Technical retries only for objective failures, with attempt provenance; never outcome-driven regeneration.
* Provider-independent, lossless, checksummed, transactional activation storage with retention roles and a natural
  reservoir.
* Five validation levels; operation-specific readiness gates; offline tests never authorize production.

### 6.2 Provisional parameters (must stay configurable and unset until decided)

~140K trace planning target; proportions of the three negative populations; allocation sizes of research roles;
training-position policy among the three candidates; prediction horizons; extraction intervals; generation caps
and batch sizes; storage format, shard size and provider; production judge, reference condition and acceptance
thresholds; dedup thresholds (D-008).

---

## 7. Decision-register impact matrix

Register state: last reviewed 2026-11-30; IDs D-001…D-131 with **D-042 absent** (gap, no entry). None of the
Batch E–H revisions is recorded yet. Statuses below are quoted from the register. **[V]**

"Approval" column: **No** = the replacement is already approved (implementation work only); **Yes** = a further
owner decision is needed. "Origin": S = user-approved scientific decision, E = engineering rule introduced during
implementation planning.

### 7.1 Category I — explicitly superseded

| ID | Current wording / status | Approved replacement | Affected paths | Checkpoint | Approval |
|---|---|---|---|---|---|
| D-001 (S) | Exact dataset ownership per experiment slot; E01/E02 divide NuminaMath/DeepMath. **OPEN** (not LOCKED) | No dataset ownership; master pool | `configs/experiments/slot_0[1-7].yaml`; `config/schema.py:480-498` (`ExperimentSlot`); `config/registry.py` slot checks; `orchestration/gates.py:87-94`; `dedup/engine.py:260-279`; `dedup_cli.py:67,137`; `annotation/readiness.py:163-169`; `contracts/checks.py:80-84`; `ProblemRecord.owner_experiment` | M1 (register), M2 (code) | No |
| D-004 (S) | 50,000-question pool per experiment, expandable. LOCKED | Master pool; no per-experiment pool | `collection_targets.yaml:7-8`; `gates.py:164-174`; `generate_cli.py:181` | M1/M2/M6 | No |
| D-005 (S) | 10k/5k/3k/2k per experiment ×7; 140,000 selected; 112k/14k/14k; 224 classifiers per position. LOCKED | ~140K initial planning target; ~50/50; negative proportions provisional; no per-experiment quotas | `collection_targets.yaml`; `data/quotas.py`; `config/schema.py:501-526`; `collection.py:165-182` | M1/M6 | No (principle); target values provisional |
| D-047 (S) | Pilot ≈200 questions per discovery dataset. LOCKED | ~2K-question end-to-end pilot | `configs/profiles/pilot.yaml:21`; roadmap stage 12 | M1/M3/M6 | No; pilot composition provisional |
| D-066 (S) | Reduced targets (one tenth) as supported alternative. LOCKED (alternative) | Superseded with D-004/D-005 | `configs/experiments/targets/reduced.yaml`; `registry.py` `SELFCORR_COLLECTION_TARGETS` | M1 | No |
| D-068 (E/S) | Dedup defaults incl. **within-dataset keep_one, cross-experiment `allocation_priority`, 80/10/10 group-hash split**. PROVISIONAL | Allocation/priority and split clauses superseded; normalization, DataTrove MinHash, BGE-M3, judge-everything retained (→ Category II for those) | `configs/dedup/global.yaml:73-88`; `dedup/engine.py:644-694` | M2 | No (allocation); thresholds stay D-008 |
| D-091 (S) | Number of generations per question. **OPEN** | One accepted natural scientific generation per canonical question; technical retries only | `generation/prompts.py:41` `samples_per_question`; `generate_cli.py:148-149`; `collection.py:395-401` | M1/M3 | No |
| D-093 (E/S) | Interventions only on HF; **vLLM for generation**; steering/patching/replay via teacher-forced HF replay. LOCKED (architecture) | HF-only primary pipeline; replay optional and separately validated; never substituted | `generation/backends.py:184-271`; `generation/interventions.py` docstring; profiles | M1/M3 | No |
| D-074 (S) | 5 tasks × 32 layers × 7 experiments = 1,120 classifiers per position. SELECTED | 32 × 5 = 160 base pooled classifiers | `collection_targets.yaml:35` (224 = P1×7×32); `data/quotas.py:89`; roadmap row 6 | M1 | No |
| D-083 (S) | Cross-dataset generalization train-on-one/evaluate-on-others (7×7). LOCKED (requirement) | Optional future investigation, not mandatory | register only (no code) | M1 | No |
| D-050 (S) | Custom SAEs in scope; "each DTM trains their own SAE". SELECTED (scope) | Custom SAE development by the project owner; layer selection after probing/steering | register; roadmap 6b/13 | M1 | No |
| D-067 (S) | Learning-curve sizes per experiment up to the 16,000-trace train split. PROVISIONAL | Pooled trace-count, event-count and extraction-density learning curves (Stage 7) | `collection_targets.yaml:38`; `data/quotas.py:91-97` | M1 | Curve sizes stay provisional |
| D-006 (S) — **partial** | Group-disjoint **80/10/10** split with the allocation table. LOCKED | Group disjointness preserved (Cat. III); 80/10/10 no longer automatically approved; roles richer than three splits | `collection_targets.yaml:16-25`; `dedup/engine.py:654-664`; `contracts/problem.py:25-26`; `contracts/trace.py:41,122-123` | M1/M2 | Role sizes provisional |

### 7.2 Category II — consequential implementation and documentation updates

| ID | Existing wording (abridged) / status | Required adjustment | Affected paths | Checkpoint | Approval |
|---|---|---|---|---|---|
| D-033 | Exact ids preserved **for activation replay**. LOCKED | Keep requirement; rationale becomes provenance, alignment and optional replay; ids never make activations replaceable | `contracts/trace.py:1-6,129-132` | M1/M3 | No |
| D-043 | One GPU env with torch 2.14.0 **for vLLM generation and HF replay**. SELECTED_PENDING_VALIDATION | Single HF/PyTorch stack; drop vLLM pin rationale; GPU image validation stays | `pyproject.toml:47-65`; `constraints/*` | M1/M3 | No |
| D-049 | DTM interface `python -m selfcorr.run --dataset X --mode …`, `--authorize-full <experiment>`. SELECTED_PENDING_VALIDATION | Pool-based interface; authorization not tied to an experiment slot | `run.py`, `cli.py`, `gates.py:120-127` | M2/M3 | Interface details: engineering |
| D-056 | Prompt budget 4,096; **serving engines** set `max_model_len`. SELECTED_PENDING_VALIDATION | Budget retained; context gate applies to the HF backend | `gates.py:187-205`; profiles | M3 | No |
| D-068 (retrieval clauses) | Normalization, DataTrove MinHash, BGE-M3, judge all candidates | Retained; extend verdict space (equivalent / related / distinct / uncertain) | `dedup/engine.py:568-642`; `dedup/backends.py` | M2 | Verdict taxonomy: owner review |
| D-069 | Final release requires every discovery dataset **required by the experiment registry** (slot candidates) | Completeness derived from the master-pool inventory, not slots | `dedup/engine.py:260-319` | M2 | No |
| D-090 | Template + loader; `VLLMBackend` refuses mismatched vLLM tokenizer | Keep loader, hashes, template; vLLM probe becomes historical/optional | `generation/models.py:119-204`; `tokenizer_parity.py:155` | M3 | No |
| D-092 | Sampling semantics; **vLLM per-request seeds**; HF batch shares one seed | Keep semantics (T=0.6, top-p 0.95, top-k 0, no min-p, rep. 1); define HF per-question RNG policy (§10) | `generation/backends.py:90-138`; `GenerationTrace.seed_scope` | M3 | RNG policy: engineering, with empirical characterisation |
| D-096 | Populations; **"seven experiments and D-005 quotas unchanged"** | Remove the seven-experiment/quota clause; keep all population principles | register; `annotation/labels.py:170-208` (policy text) | M1 | No |
| D-108 | Alignment; **vLLM detokenization** a GPU item | Keep alignment; drop vLLM item | `annotation/alignment.py:16`; `readiness.py:158` | M1/M6 | No |
| D-119 | Only natural trace annotations with verified alignment are activation-eligible | Add: and an available original activation at each anchor (capture completeness) | `annotation/eligibility.py:80-104` | M6 | No |
| D-129 | Annotation cost instrumentation | Extend to inference/capture/storage compute (separate kinds) | `annotation/costs.py` | M7 | No |
| D-130 | Readiness gates incl. GPU deployment = vLLM detok + replay parity; blockers include D-001 | Operation-specific gates (§15) | `annotation/readiness.py:155-175`; `configs/annotation/validation_status.yaml` | M1 (contract), M2/M3/M6/M8 | Gate list: owner review |
| D-131 | Role `technical_activation_replay` (pending replay parity); supplementary intervention needs replay validation | Replace with `original_activation_available`; replay a separate optional role | `annotation/eligibility.py:42-43,107-192` | M6 | Supplementary-intervention evidence rule: owner review |
| D-039 | No deletion before verified backup; "no cleanup code" | Audited, role-aware retention and deletion; still never premature | `collection.py` quarantine; future storage | M5/M6 | Retention policy parameters: provisional |
| D-040 | GitHub / RunPod volume / private HF repos | Provider-independent storage interface; providers not chosen | `.env.example`; docs | M5 | No |
| D-032 | Preserve every generated trace | Unchanged for lightweight trace records; activation retention governed separately | `collection_targets.yaml:39` | M1 (clarification) | No |
| D-048 | Test profile: tiny models, scripted generation, mock annotation | Unchanged; add tiny-model capture fixtures | `configs/profiles/test.yaml` | M4 | No |
| D-022 | `resid_post` = output of decoder layer L; validated against HF `hidden_states` | Keep semantics; validation must use hooks, not `hidden_states[-1]` (post-norm) | `contracts/common.py:35-37`; `docs/ARCHITECTURE.md` | M4 | No |

### 7.3 Category III — preserved with clarifications

D-002, D-003, D-036, D-037 (model, sampling, no forced reconsideration, pins); D-007, D-010, D-012, D-013, D-044,
D-065, D-077 (protected evaluation, precedence, metadata quarantine as first filter); D-016, D-076 (no future
leakage; clarification: anchors are processed-token positions, §11); D-018 (no test-set tuning; extends to
adaptive collection); D-034, D-035, D-102 (truncation/censoring, final-answer independence); D-094–D-095,
D-097–D-101, D-103–D-107, D-109–D-128 (annotation methodology, evidence, human validation, judge protocol,
lifecycle, external roles, interventions as separate traces; clarification on D-097: trace-level population
assignment remains distinct from event/token eligibility); D-009 (the seven sources stay registered discovery
sources; only the "seven experiments" mapping is gone); D-046, D-062–D-064, D-073 (data and embedding safety);
D-070–D-072, D-075, D-078–D-082, D-084–D-089 (research requirements); D-038 (namespaces); D-051–D-054 (deferred).

### 7.4 Category IV — genuinely unresolved

| ID | Topic | Notes |
|---|---|---|
| D-008 | Dedup thresholds; protected non-evaluation splits | Plus new: operational definition of "related problem" leakage groups |
| D-011, D-105 | Production judge | Unchanged |
| D-014, D-015 | Ambiguous/mixed events; event vs trace target | Largely structured by D-096/D-097; status still OPEN |
| D-019 | Human acceptance thresholds | Unchanged |
| D-020 | Operational generation cap | Also defines the standard boundary for extended-generation views |
| D-021 | Extraction positions | Now three approved candidate policies; selection empirical (Stage 7) |
| D-023 | Horizons | Task-specific, empirical |
| D-024, D-025, D-026, D-027, D-029 | Steering, partitions, statistics, regularization, optimization | Unchanged |
| D-028 | Layer retention criteria | Now part of the activation retention policy (M6) |
| D-030 | Repository licence | Unchanged; blocks vendoring |
| D-041 | Activation storage format | Candidates Safetensors / Zarr / memory-map; benchmark in M5 |
| D-045 | Reasoning Gym generator selection | Unchanged |
| D-055, D-101 (choice), D-112 (protected-overlap use) | Long-context strategy, reference condition | Unchanged |
| D-057–D-060 | MCQ, proof-only, disjunctive answers, model-generated references | Interacts with master-pool reference conflict handling |
| D-079 | SAE/discovery/selection/evaluation partition scheme | Now maps onto research roles |

---

## 8. Stage 3 migration assessment

### 8.1 Active dependencies on the superseded design

| Dependency | Evidence | Kind |
|---|---|---|
| Exclusive ownership / seven slots | `configs/experiments/slot_0[1-7].yaml`; `ExperimentSlot` (`config/schema.py:480-498`); registry requires `len(experiments) == num_discovery_experiments` and distinct owners, one slot per dataset (`config/registry.py` cross-validation, after the profile checks) | Runtime config validation |
| Per-experiment quotas and targets | `collection_targets.yaml`; `CollectionTargets` (`schema.py:512-526`); `validate_collection_targets` (`data/quotas.py:57-111`, aggregate `n * num_layers` at line 89) | Runtime config validation |
| Cross-dataset allocation priority | `configs/dedup/global.yaml:76-87`; `_stage_resolve` winner `min(…, key=priority)` (`dedup/engine.py:679-682`, reason `cross_experiment_duplicate`) | Runtime dedup |
| Within-dataset single representative | `within_dataset: keep_one` (`global.yaml:75`; `engine.py:687-689`) | Runtime dedup |
| Source-specific split logic | Split assigned during dedup from `registry.collection.split_ratios` (80/10/10) by salted hash (`engine.py:654-664,690`) | Runtime dedup |
| Single-source identity | `problem_id` = hash(dataset, revision, config, split, row) (`storage/ids.py:107-118`); `GenerationItem` carries one dataset (`collection.py:59-67`) | Contract |
| Release completeness from slots | `required_discovery_datasets` (`engine.py:260-279`) | Runtime release gate |
| Distribution per slot | `dedup fetch --slot` (`dedup_cli.py:67,137`); `write_cleaned_index` slot map (`engine.py:850-862`) | Runtime CLI |
| Generation experiment key | seeds `derive_seed(base, experiment_key, problem, k)` (`collection.py:91-94`); run dir `<namespace>/<experiment key>/generation/` | Runtime generation |
| Candidate-pool gate | `gates.py:164-174` compares a dataset with the 50,000 target | Runtime gate |
| Readiness | `dataset_ownership` check (`readiness.py:163-169`) | Runtime readiness |

### 8.2 Reusable as is

DataTrove MinHash integration (`dedup/minhash.py`, math-safe settings), BGE-M3 hash-verified local loading
(`dedup/backends.py`, D-073), exact kNN, judge-everything verification with judge fingerprints and invalidation,
protected precedence (`engine.py:672-677`), protected hash freezing, release-status discipline, run-ID
invalidation, resumable staged runs, atomic checksummed shards, dataset adapters, Math-Verify worker, eligibility
reasons, registry-derived protection (`check_problem_against_registry`).

### 8.3 Missing distinctions

| Concept | Present? | Evidence |
|---|---|---|
| Source record identity | Yes | `ProblemRecord.problem_id` |
| Canonical question identity | **No** | Cluster ID `cl_…` exists only inside `work.sqlite` decisions (`engine.py:667`) |
| Equivalent-question cluster vs related-problem leakage group | **No** | One union-find relation; judge verdicts are `duplicate/distinct/uncertain` (`engine.py:616-640`) |
| Leakage group | Partial | `duplicate_group_id` = cluster of the winner dataset; `template_group_id` (Reasoning Gym only) used as split key |
| Multiple source memberships on the kept record | **No** | Non-winners appear only in `exclusions.jsonl` with the winner name |
| Research lifecycle roles beyond train/validation/test | **No** for discovery (`ProblemSplit`, `contracts/problem.py:25`); yes for annotation lifecycle (`contracts/annotation_lifecycle.py`) | |
| Reference-answer provenance / cross-source conflicts | Partial | Within one source row group (`data/pipeline.py:322`, `AnswerStatus.conflicting`); not across cluster members |

**Latent defect [V]+[I]:** in `_stage_resolve`, the split key is `m[4] or group_key` per member (`engine.py:690`)
while `group_id` is per cluster. With `within_dataset: group` and members carrying different `template_group_id`
values, one `duplicate_group_id` could span several splits. The default `keep_one` hides this, and
`check_group_disjoint_splits` would catch it, but that check is not called in `src/`. Recommend a regression test in
M2.

### 8.4 Proposed master-pool migration specification [P]

**Contracts (M1, versioned):**

* `SourceRecord` = existing `ProblemRecord` v2 (unchanged identity), plus an optional back-reference to its canonical
  question once dedup has run (new version, migration from v2).
* `CanonicalQuestion` v1: `canonical_question_id` (stable hash of the cluster's member source IDs, sorted, with
  the dedup release ID kept out of the hash so the ID is stable across releases with identical membership; the
  stability rule must be specified and tested), representative text choice rule, `members: list[SourceMembership]`
  (dataset, revision, source record ID, variant text hash, licence, difficulty, domain), `leakage_group_id`,
  `protected_overlap` (always excludes from discovery), reference set (below), eligibility, `dedup_release_id`.
* `LeakageGroup` v1: group ID, member canonical IDs, evidence edges (equivalent / related / template), method.
* `ReferenceAnswerSet`: per-member answers with provenance, Math-Verify pairwise agreement, status
  (`consistent`, `resolved` with reason, `quarantined_conflict`), and model-generated flags (D-060).
* `ResearchRoleAssignment` v1: canonical question → role (`train`, `development_validation`, `balanced_final_eval`,
  `natural_calibration`, `natural_final_eval`, `natural_sae_reservoir`, `confirmation_k`, `excluded`), assigned by
  leakage group, before generation, with policy ID and seed. Role sizes come from config and stay unset until
  decided.

**Configuration:** replace `experiments/slot_*.yaml` and `collection_targets.yaml` by `configs/pool/master_pool.yaml`
(source inventory and inclusion), `configs/pool/research_roles.yaml` (role policy, sizes null) and
`configs/collection/targets.yaml` (planning targets, provisional). Keep
`protected_evaluation_datasets` as a locked list (move it, do not weaken it). Keep `configs/dedup/global.yaml`
minus `allocation_priority`/`within_dataset`/`split_salt`, plus verdict taxonomy and canonical-representative rule.

**Allocator changes:** `_stage_resolve` → (1) protected precedence unchanged; (2) clusters of *equivalent* edges
become canonical questions with all memberships; (3) *related* edges and template groups join canonical questions
into leakage groups (union-find over a second edge set); (4) no split assignment inside dedup — role assignment
becomes a separate, auditable step over leakage groups.

**Report extensions:** per-source membership counts, multi-source cluster histogram, related-edge counts, reference
conflict counts by status, protected-overlap by protected dataset, leakage-group size distribution, largest
groups (a pathological giant component is a risk, §18).

**Reference conflicts:** resolved only by Math-Verify equivalence or an explicit recorded decision; otherwise
quarantined; never by majority across sources.

**Dataset inventory audit (M2 prerequisite):** for each discovery source, plus OpenMathReasoning and every
annotation-development resource whose questions could be reused (PRM800K → MATH train/test, ProcessBench
→ GSM8K/MATH/Omni-MATH/OlympiadBench, ReasoningFlow, GenPRM/ThinkPRM data), record licence, provenance, pinned
revision, lifecycle restrictions (D-112: protected-derived splits never enter development) and protected-overlap
screening. Annotation-development resources are **not** admitted automatically.

**Protected evaluation preservation:** protected datasets remain mandatory dedup inputs; any cluster or *related*
group touching a protected item excludes its discovery members (conservative; whether related-only overlap must
exclude is an owner decision under D-008).

**Adaptive training-only collection compatibility:** roles are fixed before generation; the collection planner
draws candidates in a predetermined randomized/stratified order **only from training-eligible roles**; natural
evaluation roles are generated by a separate, outcome-blind plan.

### 8.5 Scalability (from the implementation, without running at scale) [V]+[I]

Published rows: NuminaMath 896K, MathScaleQA 2.0M, Big-Math 251K, DeepMath 103K, s1 59K, DeepScaleR 40K, plus
OpenMathReasoning (~306K unique) and protected sets (~105K, mostly LEMMA) → roughly 3.5–4 M items before eligibility.

| Stage | Behaviour | Risk |
|---|---|---|
| minhash (DataTrove) | `texts = … fetchall()` materialises every question string (`engine.py` `_stage_minhash`) | Several GB of host RAM; acceptable but unbounded |
| embed | fp16 `.npy` chunks, `max_chars: 4000` | ~4 M × 1024 × 2 B ≈ 8 GB on disk |
| knn | concatenates all chunks and casts to **float32** (`engine.py:554-566`), exact blockwise `allv[block] @ allv.T` (`backends.py:339-366`) | ~16 GB host RAM; O(N²) ≈ 1.6×10¹³ dot products × 1024 dims — GPU hours, not days, but must be measured |
| candidate pairs | Python dict of all pairs (`_stage_judge`) and per-pair LLM verdicts | MathScaleQA synthetic near-duplicates may yield millions of pairs; **judge cost dominates** |
| union-find | in-memory arrays | Fine |
| related-edge layer (new) | doubles verification work | Needs budget estimate from a stratified sample |

Mitigations that do not weaken requirements: streamed MinHash input, memory-mapped float16 kNN with block-wise top-k
merge, pair counts estimated on a stratified sample before the full run, and judge batching. Auto-accept stays
forbidden for a final release.

---

## 9. Stage 4 migration assessment

### 9.1 Existing generation implementation [V]

| Aspect | Implementation |
|---|---|
| Model loading | `load_research_model` (`generation/models.py:104-116`): `guard_model_load`, `AutoModelForCausalLM.from_pretrained(hf_repo, revision, dtype=bf16, use_safetensors=True)`. No `attn_implementation` pin, no weight-file hash verification, no `disable_compile`. |
| Tokenizer | `load_research_tokenizer` (`models.py:166-204`) — §9.3 |
| Prompt | `render_prompt` (`prompts.py:82-90`): `apply_chat_template(add_generation_prompt=True, tokenize=True)`; ids never re-derived from text; `check_template` (`prompts.py:93-119`) |
| Generation config | `_config` (`backends.py:90-100`): explicit `do_sample`, T, top-p, top-k, `min_p=None`, `typical_p=1`, rep. 1, beams 1, EOS list, pad, BOS; `_effective` (`:106-116`) merges via `model._prepare_generation_config` and refuses any drift |
| Batching | Left padding, attention mask, `BatchLayout` (`backends.py:146-155`; `interventions.py:29-38`); batches grouped by identical sampling params |
| RNG | `torch.manual_seed(seed)` before each `generate` (`backends.py:158`); batch size 1 → per-request seed, >1 → one seed for the batch (`seed_scope: batch`) |
| Termination | First EOS in the generated slice kept, rest discarded; otherwise `max_new_tokens` (`backends.py:169-176`) |
| Decoding | `tokenizer.decode(toks, skip_special_tokens=False, clean_up_tokenization_spaces=False)` |
| Errors | Any exception → `termination: error` result, preserved (`backends.py:164-165`) |
| Persistence | `collection.py`: run key = hash of the spec; `index.sqlite` attempts; atomic JSONL shards with SHA-256; quarantine; orphan adoption; budgets; lock file |
| Retries | Error terminations retried up to `max_attempts=3` with the **same trace ID and seed** (`collection.py:384-401`); attempt number only in SQLite |
| Intervention seam | Context manager around `generate` with `BatchLayout`; hooks verified to run and be removed (`test_generation.py:180-198`) |
| Context limit | Checked before generation (`backends.py:119-123`; `collection.py:340-342`) |

### 9.2 vLLM dependency inventory

| Location | Category | Retirement recommendation |
|---|---|---|
| `generation/backends.py:184-271` `VLLMBackend` | Optional/experimental code (never run for real) | Keep as historical, mark non-primary; refuse it in pilot/full profiles; remove from the default backend path. Deletion optional later. |
| `configs/profiles/{pilot,full}.yaml` `generation_backend: vllm` | **Production configuration assumption** | Change to `hf_transformers` (M3) |
| `configs/profiles/{pilot,full}.yaml` `annotation_backend: vllm` | Configuration assumption (judge serving) | **Owner clarification** (§16.4 Q1): not part of the primary generation/activation pipeline |
| `config/schema.py:421-422` backend literals | Contract | Keep literal for historical parsing; add a gate refusing `vllm` for primary generation |
| `contracts/trace.py:71`, `contracts/evaluation.py:54` backend literal | Contract | Keep (parsing old fixtures); primary scientific traces require `hf_transformers` (new validator) |
| `generate_cli.py:37,107,110-111,182,199,218-222` | Runtime CLI default | pilot/full default → HF; `--backend vllm` refused for primary capture runs |
| `configs/generation/default.yaml:25` `vllm_batch_size` | Config | Remove in the M3 config version |
| `generation/tokenizer_parity.py:155` `vllm_tokenizer_mismatches` | Reusable utility (generic parity) | Keep; generic name optional |
| `generation/models.py:211`, `orchestration/provenance.py:22` version probes | Provenance | Harmless; keep |
| `annotation/readiness.py:158` `vllm_detokenization_parity`; `validation_status.yaml:6` | **Readiness gate** | Remove from production gates (M1 contract, M6 gate) |
| `pyproject.toml:48-65` `gpu`/`generation` extras and comments | Dependency constraint | Drop `generation` extra; rewrite comments (M3) |
| `.github/workflows/cpu-tests.yml:44,90,127-128` | CI guard (vLLM must not be installed) | Keep the guard |
| `tests/unit/test_generation.py:215-280`, `tests/unit/test_tokenizer_loading.py:135-170` | Test requirement | Category 6 (historical compatibility) while the class exists |
| `dedup/backends.py` OpenAI-compatible servers (vLLM serve, TEI) | Dedup judge/embedding serving, outside the primary pipeline | Unaffected (Q1) |
| `docs/STAGE_04_REPORT.md` (20 mentions), `UPSTREAM_CODE_AUDIT.md`, `RUNPOD_*`, `RESEARCH_DECISIONS.md` (9) | Historical documentation | Preserve; add superseded notes |
| `generation/__init__.py`, `activations/__init__.py` docstrings | Stale docs | Update when the packages are implemented |

### 9.3 Tokenizer safeguards (must be preserved unchanged)

* **How the pipeline-replacement issue is avoided** [V]: `AutoTokenizer` is never used. The pinned files are
  loaded with the generic `PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)`
  (`models.py:190`), which loads `tokenizer.json` as serialized. Transformers 5.20.2 `AutoTokenizer` maps
  `tokenizer_class: LlamaTokenizerFast` to a rebuilt Metaspace/SentencePiece-style pipeline that changes ids
  (D-090; upstream issues cited there).
* **File hashes**: `tokenizer_file_hashes` (`models.py:141-145`) vs `tokenizer_files_sha256` in the model config
  (`tokenizer.json` `b9c9eb63…`, `tokenizer_config.json` `8ac8c85f…`); mismatch raises (`models.py:185-189`).
* **Serialized pipeline check**: `pipeline_differences` (`models.py:148-163`) compares normalizer, pre-tokenizer,
  model, decoder, post-processor and added tokens of the loaded backend with `tokenizers.Tokenizer.from_file`
  re-serialized; any difference raises. Chat template and BOS/EOS ids are also checked (`models.py:195-203`).
* **Exact prompt ids**: rendered once through the chat template and stored; `HFTransformersBackend` verifies that
  `generate` did not alter the prompt (`backends.py:162-163`).
* **Decoding**: `skip_special_tokens=False`, `clean_up_tokenization_spaces=False`; text is never re-tokenized.
* **Alignment**: `annotation/alignment.py` rebuilds text from ids by mirroring the Rust ByteLevel decoder
  (including added tokens) and abstains unless it equals `generated_text` (D-108).
* **Protecting tests**: `tests/unit/test_tokenizer_loading.py` (8), `tests/unit/test_annotation_alignment.py`
  (15), `test_generation.py::test_tiny_template_matches_the_deepseek_structure`,
  `::test_template_check_fails_on_a_wrong_suffix`, `::test_hf_backend_preserves_prompts_and_reproduces_seeds`;
  real-file checks in `tests/realdata/test_deepseek_tokenizer_{loading,alignment}.py` (network, passed [H]).

### 9.4 Sampling semantics

Effective parameters [V]: `do_sample=True`, `temperature=0.6`, `top_p=0.95`, `top_k=0`, `min_p=None`,
`typical_p=1.0`, `repetition_penalty=1.0`, `no_repeat_ngram_size=0`, `num_beams=1`,
`num_return_sequences=1`, explicit `max_new_tokens`, explicit EOS/pad/BOS. The Hub `generation_config` cannot
override them: `_effective` raises on drift, tested by `test_hub_generation_config_cannot_override_requested_sampling`.

| Behaviour | Status |
|---|---|
| Same seed → same tokens, batch size 1, CPU fp32 tiny model | Tested [T] (`test_hf_backend_preserves_prompts_and_reproduces_seeds`) |
| Left-padded batch = unbatched, **greedy**, tiny fp32 | Tested [T] (`test_left_padded_batches_match_unbatched_greedy`) |
| Sampled batch with shared seed | Not batch-invariant by design (`seed_scope: batch`); not equality-tested |
| Independent per-row RNG in a batch | **Not available** through `generate()` (§10) |
| bf16 GPU determinism, batched vs unbatched numerics | Unvalidated [U] (Level 2–3) |
| Historical vLLM per-request seeds | Contract stub only; never executed |

One inconsistency to note (not a contradiction of approved semantics): `GenerationConfig(min_p=None)` vs vLLM
`min_p=0.0` — equivalent "disabled" semantics, recorded differently in `effective_sampling`.

---

## 10. Transformers reuse assessment

### 10.1 Relevant verified upstream behaviour (transformers 5.20.2, torch 2.14.0, local source)

* `LlamaDecoderLayer.forward` returns a single tensor (residual + attention, then residual + MLP)
  (`models/llama/modeling_llama.py:284-313`). A forward hook on `model.model.layers[L]` therefore sees exactly
  `resid_post` for block L. **[V]**
* `LlamaModel.forward` applies `self.norm` after the last block (`modeling_llama.py:402`). With
  `output_hidden_states`, `capture_outputs` (`utils/output_capturing.py:286-305`, `tie_last_hidden_states=True`)
  **replaces the last recorded hidden state with `last_hidden_state`, i.e. the post-RMSNorm tensor**. Using
  `hidden_states[32]` as layer 31 would silently capture the wrong coordinate. **[V]**
* Decoder layers receive `position_ids` (`modeling_llama.py:393-399`); `generate` derives them from the attention
  mask (`attention_mask.cumsum(-1) - 1`, padded positions filled with 0) (`generation/utils.py:894-916`) and
  extends them per step (`:1266-1276`). Padding positions therefore share position ID 0 with the real first token. **[V]**
* `torch.nn.Module.register_forward_hook` supports `with_kwargs=True` and `prepend=True` in torch 2.14.0. **[V]**
* `_sample` draws with `torch.multinomial(probs, num_samples=1)` on the **global** RNG (`generation/utils.py:3258`);
  finished rows keep being forwarded and their next token is replaced with `pad_token_id`
  (`next_tokens * unfinished + pad * (1 - unfinished)`). **[V]**
* `DeferredStopCheck` (one extra forward, later undone) is enabled only on `mps` devices in this version
  (`generation/utils.py:402-490`); standard `StopCheck` on CUDA/CPU. Version-dependent behaviour. **[V]**
* Prefill is a single forward unless `prefill_chunk_size` is set (`generation/utils.py` `_prefill`;
  `configuration_utils.py:496`). Auto-compilation triggers only with a compilable non-`DynamicCache` cache on
  accelerators and can be disabled (`disable_compile`, `generation/utils.py:2424-2446`). **[V]**
* `DynamicCache` exposes `get_seq_length`, `crop`, `batch_select_indices` (`cache_utils.py:145-188, 272-383`);
  `generate` accepts a user `past_key_values` and slices already-cached input in `_prefill`. **[V]**
* `TemperatureLogitsWarper`, `TopPLogitsWarper`, `TopKLogitsWarper` are public (`logits_process.py:238,489,558`). **[V]**

### 10.2 Requirement-by-requirement analysis

Legend for "Custom loop necessary?": **No** = hooks/wrappers on `model.generate()` suffice; **Option** = a custom
loop is one of two viable options and must be decided on evidence in M3; **Likely** = the generate-based option has
a concrete limitation that a wrapper cannot remove.

| # | Requirement | Existing support | Relevant API | Missing capability | Minimal extension | Custom loop necessary? | Validation evidence | Risks |
|---|---|---|---|---|---|---|---|---|
| 1 | Original `resid_post` capture, 32 layers | Intervention seam; hooks proven to run (`test_generation.py:180-198`) | `register_forward_hook` on `decoder_layers(model)[L]` | Capture sink | Capture context manager registering 32 read-only hooks, copying `output` | **No** | Hook capture == independent full-sequence forward with hooks (all layers), and == `hidden_states[L+1]` for L<31, ≠ post-norm for L=31 | Using `output_hidden_states` (post-norm L31, unbounded memory) |
| 2 | Exact processed-token coordinates | `BatchLayout` gives padded positions only (`interventions.py:36`) | `with_kwargs=True` hook gets `position_ids`; attention mask from wrapper | Logical/generated/tensor/cache position mapping | Per-call step counter + per-row prompt length; record logical, generated index, tensor index, cache length separately | **No** | Planted 1-token-shift fault test; positions equal across batch layouts | Pad positions share position ID 0; never derive validity from position IDs alone |
| 3 | Prefill vs decode | — | First forward with sequence length >1 is prefill (single forward when `prefill_chunk_size=None`) | Phase tag | Assert `prefill_chunk_size is None`; tag call index 0 as prefill | **No** | Counts: prefill rows = prompt length; one decode call per emitted token except the last | Chunked prefill or future upstream change |
| 4 | Variable-length batches | Left padding + mask; greedy equality on tiny fp32 [T] | `generate(attention_mask=…)` | bf16 numerical characterisation | Keep | **No** | Level 3 batched vs unbatched comparison with frozen tolerances | Kernel numerics differ with padding (SDPA) |
| 5 | Completed-sequence tracking | First-EOS cut after the fact (`backends.py:169-176`) | `unfinished_sequences` is internal; `StoppingCriteria`/`LogitsProcessor` see `input_ids` per step | Per-step per-row finished mask for the capture hooks | A `LogitsProcessor`/`StoppingCriteria` observer that records the step at which each row emitted EOS; hooks drop rows whose input step ≥ finish step | **No** for correctness; post-finish rows still cost compute | Fault test: batch with early-finishing row captures no post-terminal positions | Wasted compute on finished rows in long-tailed batches |
| 6 | Padding exclusion | Attention mask exists | mask, layout | Mask applied to capture | Use left-pad offsets and finish steps; never store masked rows | **No** | Planted padding-contamination fault test | — |
| 7 | Genuine EOS vs padding | Works because `pad = eos = 128001` and the first EOS is kept | — | Explicit finish record | Record `finish_step` per row from the observer, not from token values | **No** | Fault test with pad = eos | A changed pad token would alter generation inputs; do not change it |
| 8 | Independent per-question RNG | Batch size 1 only (`seed_scope: request`) | `_sample` uses global RNG; no per-row generator | Per-row streams in batches | (a) batch size 1; (b) custom final `LogitsProcessor` that samples each row with its own `torch.Generator` after the approved warpers and returns a one-hot mask, making `multinomial` deterministic | **Option** — (b) is a wrapper but depends on processor ordering and `-inf` masking semantics; a thin custom loop reusing `model.forward`, `DynamicCache` and the same warpers is the alternative | Same seed → same tokens for a row regardless of batch neighbours **only modulo numerics**; record both | Independent streams do not remove numerical differences between batch configurations |
| 9 | Approved sampling semantics | Explicit config + drift refusal [T] | `GenerationConfig`, warpers | — | Keep `_config`/`_effective`; for (8b)/loop use the same warper classes | **No** | Distributional equivalence test of the sampler vs `generate` on tiny model with fixed seeds | Re-implementing top-p subtly differently |
| 10 | KV-cache management | Default dynamic cache, not returned | `past_key_values`, `return_dict_in_generate`, `DynamicCache.crop/batch_select_indices` | Cache returned/retained for continuation | Return cache for rows eligible for extension | **No** for single sequences | Continuation equals uninterrupted generation for the same RNG state (tiny model) | Memory: cache for 36K tokens × batch |
| 11 | Continuation beyond the standard boundary | — | `generate(input_ids=full, past_key_values=cache)` (slicing in `_prefill`) | RNG continuity; per-row subset continuation; no re-prefill | Single-sequence: save/restore RNG state and cache, continue with `generate`; subset of a batch needs `batch_select_indices` | **Option/Likely for batched per-row continuation** (global RNG cannot be resumed per row) | Bitwise token identity: generate to N, continue to M vs straight to M (tiny model, batch size 1) | The token emitted at the boundary is processed only in the continuation — affects the standard vs extended views (§11) |
| 12 | Sampling state preservation | Seed only | `torch.get_rng_state`, CUDA RNG state; per-row `torch.Generator.get_state` | State capture | Record RNG state at boundaries | Same as 8 | As 11 | Global RNG state is shared by the batch |
| 13 | Bounded activation streaming | — | Hooks run synchronously inside forward | Buffer, async copy, bounded queue | Pinned host ring buffer; hook blocks when full | **No** | Memory high-water mark test; no unbounded growth | Hook overhead; CUDA stream synchronisation |
| 14 | Storage backpressure | — | Blocking hook = backpressure on generation | Writer thread/process | Bounded queue between capture and the M5 writer | **No** | Fault injection: slow writer pauses generation without loss | Deadlock if writer fails; needs failure propagation |
| 15 | Capture on vs off equivalence | — | Read-only hooks | Proof hooks do not alter outputs | Hooks copy (`detach().to(…, non_blocking)`), never modify | **No** | Tiny model: identical tokens with/without capture; Level 2 on pretrained bf16 | In-place ops in a buggy hook |
| 16 | Residual steering compatibility | Seam + `BatchLayout` | Forward hooks returning modified output; `prepend` | Ordered hook registry | Ordered registry: interventions then capture (or reverse) per declared semantics | **No** | α=0 identity; exact delta | Hook order bugs |
| 17 | Natural / pre / post-intervention capture | — | Hook order | Capture-point semantics | Capture points `natural`, `pre_intervention`, `post_intervention` registered around each intervention hook | **No** | Fault test: wrong capture ordering detected | Pre-intervention activations already contain earlier interventions — must be recorded, not assumed natural |
| 18 | Computational instrumentation | `runtime_seconds` per trace only | CUDA events, `torch.cuda.max_memory_allocated` | Prefill/decode split, capture/transfer overhead | Timers in the wrapper and the capture sink | **No** | Overhead report on tiny model; real numbers at Level 3 | Timers that synchronise and distort throughput |
| 19 | Objective technical retries | Errors retried, attempts in SQLite | — | Attempt IDs, failure taxonomy, partial-capture handling | Collection-level change (M3/M6) | **No** | Fault tests: OOM, writer failure, checksum failure → new attempt, old attempt preserved | Retrying on non-objective conditions |
| 20 | Stable trace and attempt identities | `trace_id` deterministic; attempt only in SQLite | — | `attempt_id`, canonical question, collection assignment | Contract change (M1) | **No** | ID golden tests | ID change ripples into fixtures (no scientific data yet) |

### 10.3 Conclusion

* Requirements 1–7, 9, 10 (single sequence), 13–20 are achievable with `model.generate()` plus read-only decoder-layer
  hooks, a per-step observer and a bounded sink. A custom loop is **not** needed for them.
* The concrete limitations of `generate()` are (a) one global RNG for the whole batch (`utils.py:3258`), which
  blocks independent per-question streams and per-row resumable sampling state in batches, and (b) continuing only
  a subset of a batch from its exact state. Both matter only for **batched** execution.
* Recommended M3 approach: make batch size 1 with `generate()` + capture the **reference configuration**
  (already implemented semantics, simplest validation). In M3, prototype both batched options — (8b) per-row
  sampling `LogitsProcessor` and a thin custom decode loop that reuses `model.forward`, `DynamicCache` and the
  approved warpers — and choose at the M3 review on tiny-model equivalence tests and the Level 3 numerical plan.
  The final architecture choice remains subject to review.

---

## 11. Stage 5 migration assessment

### 11.1 Ordering and replay assumptions found

| Assumption | Evidence | Migration |
|---|---|---|
| Activations obtained by teacher-forced replay | `contracts/trace.py:3-5,129-132`; `contracts/activation.py:3-5`; `eligibility.py:15-17`; `stages.py:50` | Role `original_activation_available`; replay a separate optional role (`replayed_activation_validated`) |
| Production annotation needs vLLM detokenization + replay parity | `readiness.py:155-161,186-187` (`production_release` requires all earlier levels, incl. `gpu_deployment`) | Operation-specific gates (§15) |
| Dataset ownership determines readiness | `readiness.py:163-169` | Remove; replace with master-pool release check |
| Per-experiment quotas determine populations | D-096 text; `collection.py:165-182` (`AnnotationQuotaStop`) | Trace-level quota classes unchanged (`QuotaClass`); targets pooled |
| Annotation before extraction | Implicit (no extraction exists) | Capture happens during generation; annotation later; eligibility after both |

The annotation judge already works on lightweight records only: `annotate_trace(trace: GenerationTrace, …)`
(`annotation/pipeline.py:162`) reads text, ids and references; nothing loads tensors. **[V]** This must stay true:
the trace record must never embed activations, and the judge interface must not take an activation store.

### 11.2 Assessment of specific components

| Component | Status | Change needed |
|---|---|---|
| `TraceAnnotation` vs `SemanticAnnotation` (D-119) | Sound | Add reference to capture manifest only in eligibility, not in the annotation record |
| Token alignment (`alignment.py`) | Sound, generated-only and full-sequence coordinates | None |
| Probe label derivation (`labels.py`) | Sound causal contract (`probe_labels.py:56-94`) | (1) mark anchors without an original activation (terminal token) as `missing_activation`, never positive/negative; (2) add a **causal** step-boundary anchor policy (below); (3) add `every_token` anchor kind (today `token_stride` with stride 1 is equivalent) |
| Event onset / censoring (`window_state`) | Sound | Define how extended-generation views change `window_status` for traces truncated at the standard boundary |
| Lifecycle, external roles, human workflow, calibration, adjudication, judge selection, acceptance, escalation | Sound; independent of capture | None, except replacing `experiment_id` fields with pool/role identifiers where they act as grouping keys (`TraceAnnotation.experiment_id`, `ProbeLabelSet.experiment_id`) |
| Population eligibility (`eligibility.py`) | Needs role changes | Split **technical capture eligibility** (capture complete, checksums valid, natural, pinned, HF backend) from **supervised-use eligibility** (annotation accepted, alignment verified, role permits training) |
| Readiness | Needs replacement | §15 |
| Cost instrumentation | Annotation only | Extend in M7 |

**Causal step boundaries [V]+[I]:** `segment_end` anchors (`labels.py:213-232`) use segment ends from
`paragraph-sentence-v1` (`segmentation.py:7-15`): sentence boundaries need the *next* character, trailing whitespace
joins the previous segment, and an unclosed LaTeX region extends to the end of the text. Whether token p ends a
segment therefore depends on tokens after p. That is a selection effect that D-099 forbids for predictive anchors
and that does not meet "causally identifiable boundaries". A causal variant decides boundaries from tokens ≤ p only
(e.g. a boundary is the token that *completes* a newline-run or sentence terminator, without look-ahead). Its exact
definition is a methodological detail for owner review (§16.4 Q3).

**Terminal emitted token [V]+[I]:** a trace of n generated tokens has original forward passes for prompt positions
and generated tokens 0…n−2 as inputs; token n−1 (EOS or the last token at the cap) is emitted but never processed
in unbatched execution. `anchors_for` can return p = n−1 (`labels.py:232` keeps `0 <= p < n`), and
`ProbeLabelSet` accepts it (`probe_labels.py:133-134`). The label derivation must consult capture completeness.

**Standard vs extended views:** for a trace truncated at the standard cap, the extended run first *processes* the
token emitted at the boundary, so that position gains an activation only in the extended view. Annotation records
must name their view (`standard_boundary`, `extended`) and the boundary token index.

**Multiple retention roles and availability checks:** supervised-use eligibility must query the activation index
(M5) for each `(trace, attempt, layer set, position)` rather than assume availability.

---

## 12. Stage 6 infrastructure assessment

### 12.1 What exists

Nothing captures, stores or reads activations. `ActivationRecord` v1 (`contracts/activation.py`, file lines ~32-87)
and `StorageRef` (`contracts/common.py:77-82`, backends `zarr|npy_memmap|safetensors|jsonl|inline_test`) are the only
artefacts. `storage/` holds IDs and path conventions. **[V]**

### 12.2 Can current records represent the required facts?

| Required fact | `ActivationRecord` v1 / related | Gap |
|---|---|---|
| Original-generation capture | — | **Missing** `activation_origin` (`original_generation`, `replayed`, `reconstructed`) |
| Reconstructed provenance | — | Missing; replayed records must reference a validation |
| Trace and attempt identity | `trace_id` | **Missing** `attempt_id` |
| Logical token positions | `token_positions` (full-sequence) | Partially; generated index, tensor index and cache position not separate |
| Processed-token status | — | Missing (`processed`, `emitted_not_processed`, `post_terminal_excluded`) |
| Missing terminal activation | `missing_mask` (generic) | No reason codes |
| Layer and hook identity | `layer_index`, `num_layers`, `hook_site=resid_post` | OK; add `capture_point` (natural/pre/post intervention) |
| Native dtype | `source_precision`, `stored_precision` (`Precision` literal `bf16|fp16|fp32`) | Allows `stored != source` (lossy); original records must require equality and lossless encoding |
| Natural vs intervention | — | Missing (`intervention_context_id`, application order) |
| Shard references | `StorageRef` | One ref per record; needs shard index (offset, length, layout) |
| Checksums | `checksum_sha256` | Per record; need per-shard and per-block checksums |
| Completeness | — | Missing (`capture_complete`, `partial`, `failed`, `published`) |
| Retention roles | — | Missing (separate record) |
| Transactional publication | — | Missing (manifest commit protocol) |
| Technical failures | — | Missing |
| Event-relative positions | `event_id`, `event_relative_positions` | Present — but must be descriptive only; keep out of training-position records |

Also: `ActivationRecord.shape = [len(positions), hidden]` per **layer** — one record per trace and layer would mean
32 records per trace; an index record per (trace, attempt) with per-layer blocks is likely more practical [P].

### 12.3 Storage format and provider compatibility

* **Native dtype is bf16** (`configs/models/deepseek_r1_distill_llama_8b.yaml:27`). NumPy 2.5.5 has **no bfloat16**
  (`hasattr(numpy, "bfloat16") == False`; `tensor.numpy()` raises for bf16) and `ml_dtypes` is not installed.
  Safetensors 0.8.0 round-trips bf16 bit-exactly (verified locally with a small in-memory tensor). **[V]**
* Consequences for candidates [I]: **Safetensors** — native bf16, simple, immutable per file; random access by
  tensor name; good fit for write-once shards. **Zarr** (not installed) — bf16 would require `ml_dtypes` or storing
  raw `uint16` bit patterns with dtype metadata; chunked random access. **Memory-mapped arrays** — raw `uint16`
  views of bf16 with an explicit dtype header; fastest reads, no compression, needs own index.
  Any `uint16` bit-pattern storage is lossless if the dtype tag is enforced on read.
* Format and provider must stay separate: a `ShardWriter` (format) writes bytes to a `StorageProvider` (local
  filesystem, HPC filesystem, future object store) with put/get/list/delete and atomic publish semantics [P].
* **Volume estimate** [I]: all 32 layers × 4,096 × 2 bytes = **256 KiB per processed token**. A trace with 4,096
  prompt + 8,000 processed generated tokens ≈ 3.2 GB; at the 32,768-token cap ≈ 9.6 GB. Illustration only (lengths
  are unmeasured): 140,000 traces averaging 10,000 processed tokens ≈ 367 TB before any retention policy. This is
  why retention roles, policy-specific layer/position subsets and the natural reservoir must be designed before
  bulk capture, and why original activations (irreplaceable) must not be deleted prematurely.

### 12.4 Benchmark and implementation requirements

* **M4:** capture into a bounded in-memory sink behind the M5 interface; tiny-model fault suite.
* **M5:** format benchmarks (Safetensors vs Zarr vs memory-map) on synthetic bf16 shards for write throughput,
  random single-layer reads, consecutive windows and shuffled minibatches; transactional publish
  (`staging → checksum → manifest commit → visible`), completeness states, crash recovery, retention/deletion audit log.
* **M6:** retention roles and the natural reservoir; availability checks for eligibility.
* **M7:** read paths for single/multi-layer retrieval, windows, out-of-core minibatches, normalization metadata.

---

## 13. Dependency and implementation reuse inventory

### 13.1 Declared dependencies [V]

| Group | Packages | Local | Notes |
|---|---|---|---|
| core | pydantic, PyYAML | installed | |
| test | pytest | installed | |
| data | huggingface_hub, pyarrow | installed | |
| verify / annotation | math-verify 0.9.0 | installed | |
| dedup | numpy, datatrove 0.10.1, regex, tokenizers | installed | |
| dedup-gpu | sentence-transformers | not installed | BGE-M3 in-process backend |
| models | torch 2.14.0, transformers 5.20.2 | installed (CPU) | Windows needs MSVC runtime |
| gpu | torch, transformers, accelerate, safetensors | accelerate not installed | comment ties torch to vLLM |
| generation | **vllm 0.33.0** | not installed | **obsolete for the primary pipeline** |
| probing | numpy, scipy, scikit-learn | not installed | Stage 7 |
| optimization | optuna | not installed | Deferred |
| storage | numpy, zarr | not installed | Candidate only (D-041) |
| visualization | matplotlib | not installed | |
| procedural | reasoning-gym 0.1.25 | not installable on Windows | Linux CI only |

Windows constraints: reasoning-gym (pycosat) not buildable; vLLM Linux-only; CPU torch only locally.

### 13.2 Reuse status of candidate upstream components

| Component | Status |
|---|---|
| Transformers / PyTorch | Integrated and reusable; APIs in §10 locally verified |
| Hugging Face Hub | Integrated (metered access, pinned revisions) |
| PyArrow | Integrated (Parquet readers) |
| DataTrove MinHash | Integrated, pinned 0.10.1 |
| BGE-M3 | Integrated loader with hash verification; weights not local |
| Math-Verify | Integrated (worker process) |
| Safetensors | Locally available (0.8.0); bf16 round trip verified; not yet used by project code |
| Zarr | Declared candidate; not installed; bf16 support needs a compatibility audit |
| Memory-mapped tensors | numpy memmap available; bf16 requires raw `uint16` handling |
| PyTorch data utilities | Available with torch; not yet used |
| scikit-learn incremental linear models | Deferred (Stage 7); not installed; needs API/licence audit |
| CAA implementations, TransformerLens hook semantics | Documented references only; not local; TransformerLens hook naming differs from HF modules — a mapping audit is required before any reuse |
| SAE Lens, EleutherAI Sparsify | Deferred (future SAE research); not local; licence and compatibility audit required |
| Mosaic Streaming | Deferred candidate for out-of-core reads; not local; audit required |
| vLLM | Obsolete for the primary pipeline; possibly still relevant to judge serving (Q1) |

Exact verification still needed (no download performed): bf16 support and chunk semantics in Zarr ≥ 3.1; whether
`ml_dtypes` would be an acceptable extra dependency; scikit-learn `SGDClassifier.partial_fit` behaviour with
class weights for trace-balanced training; licences of Sparsify, SAE Lens and Mosaic Streaming at pinned commits.

---

## 14. Test impact matrix

Categories: 1 preserve unchanged · 2 preserve assertion, adapt implementation · 3 replace (methodology superseded)
· 4 expand · 5 move/reorganize · 6 historical compatibility · 7 needs empirical validation beyond offline.

### 14.1 Materially affected tests

| File | Test(s) | Current assertion | Category | Proposed replacement / note | Checkpoint | Regression risk |
|---|---|---|---|---|---|---|
| `tests/unit/test_experiments.py` (8) | all, e.g. `test_seven_slots_one_per_team_member`, `test_dataset_ownership_is_open_everywhere`, `test_one_dataset_cannot_belong_to_two_experiments` | Seven slots, owners, OPEN ownership, one dataset per slot | 3 | Master-pool inventory: every discovery source registered once, protected never included, backup excluded by default, multiple memberships allowed | M2 | Losing "no accidental admission" protection — keep its spirit |
| `tests/unit/test_quotas.py` (11) | `test_cross_experiment_totals`, `test_classifier_count_follows_the_subject_models_layer_count` (224) etc. | Per-experiment arithmetic and 224 | 3 (counts) / 2 (exact rational arithmetic, typo detection) | Pooled targets (provisional), 160 = 32 × 5, exact arithmetic preserved, provisional status enforced | M1 | Arithmetic guard is valuable — keep |
| `tests/unit/test_dataset_registry.py` | `test_seven_active_discovery_datasets_and_one_backup` (line 50-52, `== num_discovery_experiments == 7`) and slot assignment test (line ~171) | Seven datasets = seven experiments | 2 | Keep "seven registered discovery sources + one backup" as inventory facts, decoupled from experiment count | M2 | Low |
| `tests/unit/test_cli.py` | `test_list_datasets` (`experiment is None`), validate output `"ownership OPEN for 7"` (line 74), refusal mentioning D-001 (line 112) | CLI text for slots | 2 | New validate summary; refusal reasons from new gates | M2/M3 | Low |
| `tests/unit/test_safety_gates.py` (39) | `test_pilot_authorization_alone_is_not_enough_while_ownership_is_open`, `test_full_authorization_must_name_the_assigned_experiment`, `test_small_pool_is_flagged_for_full_runs`, `test_annotation_context_gate_…` | Gate set incl. `experiment_assignment`, slot-named authorization | 2/3 | Keep authorization, storage, budget, network, context, protected-refusal assertions; replace slot/ownership assertions with pool-release and operation-specific authorization | M2/M3 | **High** — these protect against accidental pilot/full runs |
| `tests/integration/test_plan_every_dataset.py` (42) | plans for every dataset × mode; asserts `experiment_assignment` fails for pilot/full | Per-dataset plans | 5 | Plan per operation (dedup release, capture run, annotation) rather than per dataset | M2/M3 | Medium |
| `tests/unit/test_dedup.py` (20) | `test_cli_run_resolves_planted_duplicates` (reasons incl. `cross_experiment_duplicate`, `within_dataset_duplicate`), `test_completeness_follows_the_experiment_registry`, `test_publish_to_shared_storage_and_fetch` (`--slot`) | Allocation priority, slot-derived completeness | 2/3 + 4 | Planted equivalent vs related pairs, multi-source membership preserved, reference conflict quarantine, protected precedence unchanged, completeness from inventory, canonical ID stability | M2 | Medium; retrieval/judge tests stay (1) |
| `tests/unit/test_profiles.py` (23) | scientific profiles' backends | pilot/full use `vllm` | 2 | pilot/full use `hf_transformers`; `vllm` refused for primary capture | M3 | Low |
| `tests/unit/test_generation.py` (28) | `test_vllm_backend_contract`, `test_vllm_prompt_mismatch_…` | vLLM stub behaviour | 6 | Keep while the class exists; mark historical | M3 | None |
| same | `test_saved_tokens_replay_exactly` | Teacher-forced replay reproduces greedy tokens; `len(hidden_states)==33` | 2/6 | Keep as optional replay check; add capture-vs-forward tests; never use `hidden_states[32]` as layer 31 | M4 | Medium if misread as capture validation |
| same | `test_seeds_and_annotation_stopping_interface` (seeds across `slot_0e`) | Seeds differ per experiment key | 2 | Seeds per collection assignment / canonical question | M3 | Low |
| same | `test_left_padded_batches_match_unbatched_greedy`, `test_hf_backend_preserves_prompts_and_reproduces_seeds`, `test_hub_generation_config_cannot_override_requested_sampling`, `test_eos_and_truncation`, `test_context_limit_is_enforced_before_generation`, resume/recovery tests | Core HF semantics | 1 + 4 | Expand with capture on/off equivalence, finished-row exclusion, per-row RNG | M3/M4 | **Must survive** |
| same | `test_failures_are_preserved_and_retried`, `test_corrupt_orphan_and_stale_outputs_are_recovered` | Retries reuse trace ID; corrupt shards regenerated | 2 + 4 | Attempt IDs; regenerated traces are new attempts with the old attempt preserved; never outcome-driven | M3/M6 | Medium |
| `tests/unit/test_tokenizer_loading.py` (8) | loader tests | Loader integrity | 1 | — (vLLM probe tests: 6) | — | **Must survive** |
| `tests/unit/test_annotation_alignment.py` (15) | all | ByteLevel alignment, abstention | 1 | — | — | **Must survive** |
| `tests/unit/test_annotation_labels.py` (15) | causal, censoring, population tests; `test_anchor_policies_are_event_independent` | D-098/D-099 | 1 + 4 | Add terminal-token `missing_activation`, causal step-boundary anchors, extended view | M6 | **Must survive** |
| `tests/unit/test_eligibility_roles.py` (4) | `technical_activation_replay` statuses | Replay-dependent role | 3 (role) / 1 (separation principle) | Original-capture availability role; replay optional role | M6 | Low |
| `tests/unit/test_costs_interventions_readiness.py` (7) | `test_production_is_blocked_and_implementation_is_not_validation` (D-001 blocker), `test_synthetic_records_never_satisfy_empirical_gates` (names `vllm_detokenization_parity`, `pretrained_replay_parity`) | Old gate list | 2/3 | Keep "synthetic never satisfies empirical", "claims need evidence"; replace gate names | M6/M8 | Medium |
| `tests/unit/test_contracts.py` (59) | `test_activation_shape_layer_and_position_rules`, trace backend tests with `backend="vllm"`, `owner_experiment` tests | v1/v2 contracts | 2 + 4 | Keep v-old parsing tests (migration), add v-new contract tests | M1 | Low |
| `tests/unit/test_human_assignment.py` | `test_illustrative_seven_participant_allocation` | Seven *participants* (annotators) | 1 | Not related to seven experiments | — | None |
| `tests/unit/test_paths.py` | layout uses `slot_01` as experiment key | Layout | 2 | Pool/run keys | M2/M3 | Low |
| `tests/end_to_end/test_stage5{b,c}_smoke.py` | generation → annotation → readiness | Readiness "production stays blocked" | 2 | Keep; update gate names | M6/M8 | Low |

### 14.2 Especially important tests that must survive

Tokenizer integrity (`test_tokenizer_loading.py`, realdata tokenizer tests), alignment (`test_annotation_alignment.py`),
causal labelling and censoring (`test_annotation_labels.py`), protected evaluation
(`test_contracts.py::test_protected_problems_never_enter_discovery_splits`,
`::test_protection_is_derived_from_the_registry_not_self_declared`,
`::test_protected_datasets_are_never_probe_training_data`,
`test_safety_gates.py::test_protected_evaluation_data_is_refused_in_every_mode`), group isolation
(`::test_duplicate_and_template_groups_must_be_split_disjoint`, `::test_all_generations_of_a_problem_share_its_split`),
release discipline (`test_dedup.py::test_release_requires_complete_verified_scientific_run`,
`::test_verifier_none_run_is_never_final`), failure handling (generation resume, quarantine, error preservation),
lifecycle and sample isolation, readiness evidence typing, hygiene and inventory tests, network guards.

### 14.3 Proposed future deliberate fault-detection tests (Category 4, tiny models)

One-token activation shift; wrong layer index (off-by-one); final post-RMSNorm captured as layer 31; padding rows
captured; batch-row correspondence swapped; missing or duplicated positions; terminal token mislabelled as
processed; post-terminal batch forward stored as original; corrupted shard bytes; manifest claiming `complete` with
a missing block; intervention capture ordering reversed; protected or leakage-group item reaching training roles;
future-token leakage in labels (target onset ≤ p); replayed activation labelled original; dtype downcast on store;
`hidden_states[-1]` used as `resid_post`; RNG stream reuse across questions; retry triggered by outcome.

---

## 15. Scientific readiness gates

### 15.1 Existing gates that encode superseded assumptions [V]

| Gate | Location | Superseded assumption |
|---|---|---|
| `experiment_assignment` | `gates.py:87-94` | Exclusive ownership (D-001) |
| `authorization` (full: `--authorize-full <assigned experiment>`) | `gates.py:120-127` | Slots |
| `candidate_pool` vs 50,000 target | `gates.py:164-174` | D-004 |
| dedup `required_discovery_datasets` | `engine.py:260-279` | Slot-derived completeness |
| readiness `gpu_deployment`: `vllm_detokenization_parity`, `pretrained_replay_parity` | `readiness.py:155-161` | vLLM production, replay parity |
| readiness `production_release`: `dataset_ownership` | `readiness.py:169` | D-001 |
| readiness `production_release` requires *all* earlier levels | `readiness.py:186-187` | One global gate instead of operation-specific gates |

### 15.2 Proposed operation-specific gates [P]

| Operation | Engineering prerequisites | Scientific prerequisites | Human validation | Empirical numerical validation | Resource authorization |
|---|---|---|---|---|---|
| Offline infrastructure | Offline suite passes; hygiene | — | — | — | — |
| Global dedup release | Engine M2 complete; inputs prepared | D-008 thresholds; related-group policy; inventory audit | Optional spot audit of judge verdicts | Judge verdicts complete; no auto-accept | Judge/embedding compute |
| Bounded pretrained technical validation (Level 2) | M4 capture; tokenizer validated | — | — | Capture == hook forward; layer 31 pre-norm; capture on/off token identity | Small GPU budget |
| Batching/execution validation (Level 3) | M3 batching | — | — | Frozen tolerances for batched vs unbatched, RNG policy | GPU budget |
| Human annotation calibration | Tool + tasks | Rubric version | Calibration round, adjudication | — | Annotator time |
| Judge development | Benchmark runner | — | Development labels | — | Judge compute/API |
| Independent judge acceptance | Freeze manifest | D-019 thresholds | Acceptance labels | — | — |
| ~2K pilot | M2 release, M3, M4, M5, M6 | Pilot design, caps | — (judge may be provisional; pilot labels marked provisional) | Level 2+3 passed | Explicit pilot authorization |
| Bulk natural generation + original capture | Pilot reviewed; storage retention policy | Collection targets, role sizes, candidate order policy | — | Throughput/storage measured | Explicit bulk authorization |
| Supervised corpus release | Annotation production; availability checks | Judge accepted | Acceptance passed | — | — |
| Classifier training (Stage 7) | M7 read paths | Positions, horizons | — | — | Compute |
| Steering evaluation (Stage 8) | Interventions | D-024/D-025/D-026 | — | α=0 identity | Compute |
| SAE training | Reservoir available | Layer selection after probing/steering | — | — | Compute |
| Final scientific evaluation | All above for the relevant claim | Untouched final roles | — | — | — |

Bulk capture must not be blocked by steering or SAE readiness; production annotation must not be blocked by vLLM
or replay parity.

### 15.3 Actual current readiness [V]

From `validation_status.yaml`: passed — DeepSeek tokenizer parity (2026-11-30), external resource samples,
headless scripted annotation-tool check. Not run — real DeepSeek GPU generation, global dedup final release,
human calibration, adjudication, tool usability, judge development, independent acceptance, long-context
validation, GPU judge deployment (and the obsolete vLLM/replay items). Production selections in
`configs/annotation/production.yaml` are all `null`. **No scientific operation is currently authorized; only offline
engineering is validated.**

---

## 16. Contradictions and unresolved questions

### 16.1 Already resolved scientific decisions (implementation only)

Master pool, no ownership, one accepted generation per canonical question, HF-only primary pipeline, original
capture at `resid_post` pre-norm, 160 base classifiers, separated research roles, technical-retry rules, retention
principles, operation-specific gates.

### 16.2 Consequential implementation work

Everything in §7.2, §8.4, §9.2, §11, §12.2 and §15.2.

### 16.3 Provisional empirical parameters

Collection targets and proportions, role sizes, candidate-order stratification, generation caps (D-020), batch
sizes, RNG execution policy, positions/horizons, storage format/shard size/provider, dedup thresholds, judge and
thresholds, reference condition, long-context strategy.

### 16.4 Questions requiring owner clarification

These are clarifications rather than contradictions of A–H. None of them blocks M1 contract drafting; each names
the checkpoint where it must be settled.

1. **Judge serving (M2/M6).** The vLLM retirement applies to "the primary generation or activation pipeline".
   Pilot/full profiles also set `annotation_backend: vllm`, and the dedup judge is served through any
   OpenAI-compatible server (historically vLLM). Are judge-serving engines in scope of the retirement?
   Recommendation: out of scope (judges are validated by their own acceptance protocol, D-105/D-123), recorded explicitly.
2. **Post-terminal batch computations (M4).** In batched `generate()`, a finished row's EOS may be forwarded while
   other rows continue, producing an activation that does not exist in unbatched execution. Recommendation: record
   it as `post_terminal_excluded`, never as an original activation, so semantics are batch-invariant.
3. **Causal step-boundary definition (M6/M7).** The existing `segment_end` anchors use look-ahead (§11.2). The
   approved policy requires causally identifiable boundaries; the concrete boundary rule needs owner review.
4. **Related-problem screening against protected sets (M2).** Should a *related* (not equivalent) link to a
   protected item exclude the discovery item, or only equivalence? Conservative default: exclude (D-008 OPEN).
5. **Dedup split removal (M2).** Removing split assignment from dedup means `GenerationTrace` scientific
   validation (`dataset_split ∈ {train, validation, test}`, `contracts/trace.py:122-123`) must change to research
   roles. Confirm that role assignment is a separate recorded step after dedup release.
6. **Branch (M0).** Confirm that the tree-identical `main` checkout is acceptable as the M0 baseline, or re-run the
   suite on `activations` before M1 (expected identical).

No genuine contradiction between the approved A–H methodology and the repository requires inventing new
methodology. The repository implements the older methodology consistently, and the migration path is clear.

---

## 17. Refined M1–M8 implementation plan

The approved order is kept. Two refinements (no order change): (a) M3's architecture review must include the M4
capture seam (a capture-hook prototype in tests only), because capture lives inside the generation loop; (b) gate
replacement happens in the checkpoint that introduces each operation, with the gate contract defined in M1.

### 17.1 M1 — Decision register and shared data contracts

* **Objective:** record A–H in the register; define versioned shared contracts; no pipeline behaviour change
  beyond what is needed to keep the suite green.
* **Preserve:** every existing contract (v-old parsing and migrations), `RecordProvenance`, ID scheme, namespaces.
* **Modify:** `docs/RESEARCH_DECISIONS.md` (new entries for A–H; statuses of Category I entries set to
  `SUPERSEDED` with pointers; note the D-042 gap); `docs/ARCHITECTURE.md` (superseded sections marked).
* **New [P]:** contracts `CanonicalQuestion`, `SourceMembership`, `LeakageGroup`, `ReferenceAnswerSet`,
  `ResearchRoleAssignment`, `CollectionAssignment`, `GenerationAttempt` (attempt ID, failure reason taxonomy,
  objective-failure flag), `GenerationTrace` v3 (canonical question ID, assignment ID, attempt ID, role instead of
  split, `capture_manifest_id`, boundary/view metadata; migration from v2), `ActivationIndex`/`ActivationBlock` v2
  (§12.2 fields), `RetentionRecord`, `InterventionCaptureContext`, `ComputeMeasurement`, `ReadinessGate` registry
  contract. Add a `SUPERSEDED` decision status.
* **Config:** draft `configs/pool/*.yaml` and `configs/collection/targets.yaml` schemas with provisional values
  `null`; do not yet remove slot configs (M2 does it atomically).
* **Docs:** decision register, this report's §7 mapping, testing strategy for new contract tests.
* **Tests:** new contract tests (validators, migrations v2→v3, golden IDs); existing tests unchanged.
* **Acceptance:** suite green (685 + new); every A–H decision has a register entry; every new record type is
  registered and round-trips; no behaviour change in dedup/generation.
* **Scope boundaries:** no allocator, no generation, no capture code.
* **Risks:** contract churn; mitigate by owner review of contracts before M2.
* **Review:** owner review of the register diff and contract schemas.

### 17.2 M2 — Stage 3 revision: master pool and global deduplication

* **Preserve:** retrieval, judge, protected precedence, release discipline, adapters, distribution.
* **Modify (atomic set):** remove `ExperimentSlot`/slot configs, `num_discovery_experiments`, per-experiment
  quotas from registry validation, `quotas.py` aggregates, `gates.experiment_assignment`, `required_discovery_datasets`,
  `dedup fetch --slot`, CLI summaries, `readiness.dataset_ownership`, `check_problem_against_registry` owner clause,
  and their tests (§14.1). These must land together or behind a compatibility adapter, because the registry
  refuses to load when slot count ≠ `num_discovery_experiments`.
* **New:** equivalent/related/distinct/uncertain verdicts; two-layer union-find (canonical clusters, leakage
  groups); canonical question export with memberships; reference conflict resolution/quarantine; role assignment
  step (sizes from config, unset → refuses); inventory audit report; scalability measurement on a stratified sample.
* **Wire invariants:** call `check_group_disjoint_splits`-equivalent role-isolation checks on every export.
* **Tests:** planted equivalent vs related problems (different numbers/premises must not merge), multi-source
  membership, conflict quarantine, protected precedence (unchanged), canonical ID stability, latent split defect
  regression (§8.3), completeness from inventory.
* **Acceptance:** fixture run produces canonical questions with memberships; no protected leakage; release status
  rules preserved; suite green.
* **Empirical prerequisites (not M2 acceptance):** D-008 thresholds; judge choice for the real run.

### 17.3 M3 — Stage 4 revision: Transformers-only generation

* **Preserve:** `HFTransformersBackend` semantics, tokenizer loader, prompt rendering, collection store, resume and
  quarantine.
* **Modify:** profiles (`generation_backend: hf_transformers`), generate CLI defaults, `vllm` refused for primary
  runs, `samples_per_question` removed (one accepted generation), seeds per collection assignment, attempt IDs and
  failure taxonomy, `load_research_model` (pin `attn_implementation`, `disable_compile`, record dtype/device,
  optionally verify weight hashes), per-step finished-row observer.
* **New:** predetermined randomized/stratified candidate order from training-eligible roles; adaptive quota stop
  interface (training roles only; never test performance); continuation API for single sequences (cache + RNG state);
  prototypes for batched per-row RNG (logits-processor sampler vs thin loop) with tiny-model evidence.
* **Tests:** keep core generation tests; add attempt provenance, continuation identity, RNG policy, capture-seam
  prototype (hooks registered, no storage).
* **Acceptance:** tiny-model generation with batch size 1 equals current behaviour token-for-token; no vLLM path
  reachable for primary runs; architecture decision memo for batching.
* **Empirical:** Level 3 batched numerics need GPU.

### 17.4 M4 — Stage 6A: original activation capture

* **New:** capture context (32 read-only hooks, ordered registry), coordinate mapping (logical, generated, tensor,
  cache), prefill/decode tagging, finished-row and padding exclusion, terminal-token missing records, bounded sink
  interface (in-memory test sink), capture manifest with completeness.
* **Tests:** full §14.3 fault suite on `tiny_llama_32l`; capture on/off equivalence; layer 31 pre-norm.
* **Acceptance:** all fault tests detect planted faults; capture equals an independent hooked forward on the same
  ids bit-exactly on CPU fp32.
* **Empirical:** Level 2 pretrained bf16 validation (GPU, separate authorization).

### 17.5 M5 — Stage 6B: transactional activation storage

* **New:** format-agnostic shard writer, provider interface (local FS first), index, checksums, transactional
  publish, completeness states, crash recovery, bounded async transfer, backpressure, deletion audit log.
* **Benchmarks:** Safetensors vs Zarr vs memory-map on synthetic bf16 data (installing Zarr needs separate
  authorization). No format selected without review.
* **Acceptance:** bit-exact round trip; crash at each publish step recovers to a consistent state; no visible
  partial shard.

### 17.6 M6 — Stage 5/6 integration: annotation, collection and retention

* **Modify:** eligibility (technical capture vs supervised use), label derivation (missing activations, causal
  boundary anchors, view metadata), readiness gates (annotation-specific), population counting toward pooled
  targets, `AnnotationQuotaStop` implementation for training roles.
* **New:** retention roles, natural reservoir selection before correction filtering, availability checks.
* **Acceptance:** an annotated tiny-model trace yields labels only at anchors with original activations;
  retention never deletes a trace with an active role.

### 17.7 M7 — Stage 6C: downstream compatibility and instrumentation

* **New:** single/multi-layer retrieval, windows, out-of-core minibatches (representative and shuffled),
  trace/event-balanced weights, training-only normalization metadata with original-coordinate mapping, contrastive
  population definitions (no training), compute instrumentation records.
* **Acceptance:** planted-direction fixture recoverable through the read path; normalization round trip maps
  directions back to original coordinates.

### 17.8 M8 — Integrated offline validation and release audit

End-to-end tiny-model run (pool → roles → generation + capture → storage → annotation fixtures → labels → read
path), all fault tests, gate report, documentation audit, release checklist. No scientific readiness claimed.

### 17.9 Atomic vs incremental changes

* **Atomic:** M2 slot/quota removal set (§17.2); `GenerationTrace` v3 introduction with `collection._trace` and
  fixtures; profile backend switch with gate and readiness test updates; readiness gate renaming with
  `validation_status.yaml` keys and readiness tests.
* **Incremental:** register entries, new contracts (additive), capture hooks behind a flag, storage provider
  adapters, instrumentation, documentation.
* **Compatibility adapters:** v2→v3 trace migration; keep `VLLMBackend` importable for historical tests; keep
  old `validation_status.yaml` keys readable but ignored by new gates.

---

## 18. Risk register

| ID | Description | Evidence | Consequence | Severity | Mitigation | Checkpoint | Blocks M1? |
|---|---|---|---|---|---|---|---|
| R-01 | Audit ran on `main`, not `activations` | §3.2 | Formal baseline mismatch (content identical) | Low | Owner confirmation or re-run on `activations` | M0 | No (condition) |
| R-02 | Layer 31 captured post-RMSNorm via `hidden_states` | `output_capturing.py:286-305` | Wrong coordinate for the final layer | High | Hooks only; fault test | M4 | No |
| R-03 | Shared global RNG in batched generation | `generation/utils.py:3258` | Non-independent streams; irreproducible continuation | High | Batch size 1 reference; prototype per-row sampler | M3 | No |
| R-04 | Post-finish/padding activations stored | `_sample` pad replacement; pad = EOS | Contaminated activations | High | Finish observer; fault tests | M4 | No |
| R-05 | Look-ahead in `segment_end` anchors | `segmentation.py:7-15`, `labels.py:213-232` | Selection leakage in predictive probes | High | Causal boundary policy | M6 | No |
| R-06 | Terminal token labelled without activation | `labels.py:232`; `probe_labels.py:133-134` | Labels referencing nonexistent activations | Medium | `missing_activation` state | M6 | No |
| R-07 | Slot/quota removal breaks registry loading | `registry.py` slot count check | Suite-wide failures mid-migration | Medium | Atomic change set | M2 | No |
| R-08 | Single equivalence relation merges or misses related problems | `engine.py:568-694` | Leakage or wrongly collapsed questions | High | Two-layer verdicts; planted tests | M2 | No |
| R-09 | Judge cost explosion on MathScaleQA near-duplicates | §8.5 | Budget overrun; pressure to auto-accept | High | Sample-based estimate; batching; no auto-accept | M2 | No |
| R-10 | kNN memory (float32 cast of all embeddings) | `engine.py:554-566` | OOM at ~4 M items | Medium | Memory-mapped blockwise search | M2 | No |
| R-11 | Storage volume (256 KiB per processed token) | §12.3 | Hundreds of TB; premature deletion pressure | High | Retention design before bulk; reservoir | M5/M6 | No |
| R-12 | bf16 unsupported by NumPy/Zarr without extras | §12.3 | Lossy or ad hoc storage | Medium | Safetensors or uint16 views with dtype tags | M5 | No |
| R-13 | Cross-record checks not called in production | §1.3 item 9 | Leakage undetected | Medium | Wire into exports and role assignment | M2/M6 | No |
| R-14 | Readiness gates block annotation on obsolete vLLM/replay parity | `readiness.py:155-187` | Production blocked for the wrong reason, or gate removed carelessly | Medium | Operation-specific gates | M1/M6 | No |
| R-15 | Retries reuse trace ID/seed; attempt only in SQLite | `collection.py:384-401` | Ambiguous attempt provenance with captured activations | Medium | Attempt IDs | M1/M3 | No |
| R-16 | Corrupt-shard recovery regenerates traces | `collection.py:241-246` | Second capture for the same assignment | Medium | Treat as objective-failure attempt, preserve the first | M3/M6 | No |
| R-17 | Upstream behaviour drift (DeferredStopCheck, chunked prefill, auto-compile) | §10.1 | Silent extra forwards or compiled hooks | Medium | Pin versions; assert configuration; tests | M3/M4 | No |
| R-18 | `load_research_model` lacks attention-implementation pin and weight hashes | `models.py:104-116` | Numerical drift across environments | Medium | Pin and record | M3 | No |
| R-19 | Annotation-development resources admitted to the pool without licence/lifecycle checks | D-106/D-112 | Licence or protected leakage | Medium | Inventory audit gate | M2 | No |
| R-20 | Losing valuable regression tests while removing obsolete ones | §14 | Silent weakening of safety gates | High | Category-by-category review | M2–M8 | No |
| R-21 | Generated inventory doc becomes stale | `docs/REPOSITORY_INVENTORY.md` | Documentation drift | Low | Regenerate at M1 | M1 | No |

---

## 19. Deferred research directions (preserved, not implemented)

* **Stage 7:** pooled linear classifiers; trace-count, event-count and extraction-density learning curves;
  candidate intervals 100, 50, 20, 10, 5, 2, 1 tokens; controlled-count vs naturally available comparisons;
  temporal-context classifiers (context lengths 1, 2, 5, 10, 20; concatenation, pooling, activation differences);
  classifier-driven adaptive collection using development validation only, never final test performance; repeated
  validation overfitting controls; natural-distribution calibration; lexical, position, observed-length, topic and
  difficulty controls; random-label controls; trace- and event-balanced training; dependence and redundancy analysis.
* **Stage 8:** probe-derived and contrastive activation directions (kept distinct from classifier coefficient
  directions); residual steering; conditional intervention; reverse directions; zero-strength and random-direction
  controls; directional ablation; activation patching; matched-compute and matched-budget comparisons; harmful and
  unnecessary interventions; predictive vs causal effectiveness.
* **Future SAE research:** custom SAEs developed by the project owner; layer selection after residual probing and
  steering; natural vs correction-enriched populations; feature identification, temporal ordering, feature-level
  causal analysis, restoration/patching, hybrid interventions.
* **Inference efficiency:** selective monitoring, classifier-gated intervention, informative-layer selection,
  reduced intervention frequency, adaptive strength, reduced unnecessary reasoning, temporal-context efficiency,
  selective SAE execution, cost functions, constrained optimization, accuracy–compute Pareto frontiers.
* **Separate experiment:** the token-level intervention experiment (separate team) remains separate from the
  primary mechanistic experiment (D-118, D-126).

No novelty is claimed and no architecture, hyperparameter or objective is selected here.

---

## 20. Final recommendation

**M0 status: CONDITIONAL GO.**

The audit is complete enough to review and potentially authorize M1. The offline baseline is reproduced exactly
(685/1/21), the affected components are identified with file-level evidence, and the migration path keeps the
validated infrastructure.

Conditions:

1. The owner confirms that the `main` checkout (same commit and tree as `activations`) is acceptable as the
   baseline, or the suite is re-run on `activations` before M1 begins.
2. The owner acknowledges the clarification questions in §16.4. Q1 should be answered before the M1 register entries
   are finalized; Q2–Q5 can be settled at their named checkpoints.

What this status authorizes: owner review of this report and a decision on M1. It does **not** authorize M1
automatically, any code or contract change, any download, GPU use, pilot, generation or paid inference, and it
establishes no scientific production readiness.

---

## 21. Command log and repository-change declaration

### 21.1 Commands executed

Read-only Git: `git rev-parse --show-toplevel`, `git branch --show-current`, `git rev-parse HEAD`,
`git log -1 --oneline`, `git status --short` (before and after tests), `git status --short --ignored`,
`git diff --stat`, `git diff --cached --stat`, `git branch -a -vv`, `git remote -v`,
`git log --oneline -n 20 --all --decorate`, `git rev-parse "HEAD^{tree}" "activations^{tree}" "origin/activations^{tree}"`,
`git ls-files`.

Environment: `python --version`, `Get-Command python`, interpreter prefix queries, `.venv` `pyvenv.cfg` read,
`python -m pip list` (listing only), Node `--version`, local import-availability checks
(`importlib.util.find_spec`), a local in-memory safetensors bf16 round trip and a NumPy bf16 check (no files written).

Tests: `pytest --collect-only -q` (default and `-m "network or browser"`, collection only — nothing executed),
`pytest --collect-only` per-file counts, and the two full offline runs in §4.2.

Inspection: file reads and text searches (`cat`, `sed`, `grep`, `wc`) over the repository and over the installed
`transformers` package in `.venv`.

### 21.2 Declaration

| Item | Status |
|---|---|
| Existing source files modified | None |
| Existing tests modified | None |
| Existing configurations modified | None |
| Decision register / architecture docs modified | None |
| Git mutations (commit, push, merge, rebase, reset, checkout, stash, stage, fetch) | None |
| Downloads (weights, datasets, packages) | None |
| Dependency installs or upgrades | None |
| GPU jobs | None (no GPU present) |
| Paid inference / external judges | None |
| Storage or cloud provisioning | None |
| Newly created file | `docs/M0_BASELINE_AUDIT_AND_MIGRATION_REPORT.md` (this report; untracked, not staged) |
| Temporary test artifacts | pytest `tmp_path` directories in the system temporary folder (managed by pytest); test logs in the session scratch directory outside the repository; `-p no:cacheprovider` prevented `.pytest_cache`. `__pycache__` directories already existed and are git-ignored |
| Deviations | Audit executed on branch `main` (tree-identical to `activations`) rather than on `activations`; no switch performed, as instructed |

M1 has not been started.
