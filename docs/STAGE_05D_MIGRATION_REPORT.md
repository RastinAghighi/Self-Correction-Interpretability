# Stage 5D — Migration to the Public Repository

Date: 2026-11-30. This repository starts a fresh Git history. Its content is the approved Stage 5 source tree of
the earlier private development repository, plus the intentional differences listed below. No scientific
decision was changed.

## Source

- Development repository at the approved Stage 5B commit `706ca56611f4d451b51c372f9f5f034924409915`, with the
  Stage 5C implementation and its verification staged on top. No commit was created for the migration.
- Staged source tree: **`2a44f39ee74c844de06e17858ff53b29a0d2afca`** (280 files), exported with `git archive` of that
  tree. No `.git` data, history, recovery references, virtual environments, caches, data, tokenizer files, demo or
  annotation artifacts were copied.

## Intentional differences from the source tree

| File(s) | Change | Reason |
|---|---|---|
| `configs/experiments/slot_01…07.yaml`, `tests/unit/test_experiments.py`, `docs/RESEARCH_DECISIONS.md` (D-001), `docs/ARCHITECTURE.md` | Slot owners `E01`…`E07` instead of personal names; D-001 constraint phrased with the identifiers | Public privacy. Slot behaviour, ids, roles and candidate datasets are unchanged; the mapping is kept privately. |
| `src/selfcorr/testing/dataset_fixtures.py`, `tests/unit/test_data_adapters.py` | Three MATH-500 / MathArena fixture rows (abbreviated real problems with real answers and ids) replaced by synthetic rows in the same formats | Protected-benchmark content should not be published. The adapters and parsers are still exercised. |
| `docs/STAGE_01_REPORT.md`, `src/selfcorr/annotation/human/demo.py` | Local working-directory paths removed | Machine-specific paths |
| `README.md` | Rewritten for external readers: objective, methodology, implemented vs planned, installation, testing, workflows, validation status, branches, licence status | Public repository |
| `pyproject.toml`, `docs/DATASET_PROVISIONING_GUIDE.md`, `docs/RUNPOD_DEDUP.md`, `docs/RUNPOD_DEPLOYMENT_PLAN.md` | Repository URL and name `Self-Correction-Interpretability`; `[project.urls]` added | Repository identity. The package name `selfcorr` is unchanged. |
| `docs/BRANCH_WORKFLOW.md` (new), `docs/LICENSING.md` (new) | Branch architecture and workflow; licence audit and MIT vs Apache-2.0 comparison (no licence selected) | Stage 5D |
| `docs/REPOSITORY_MIGRATION_CHECKLIST.md`, `docs/REPOSITORY_INVENTORY.md` | Findings marked resolved; inventory regenerated | Stage 5D |
| `tests/unit/test_repository_inventory.py` | The repository scan skips outside a Git work tree | Portability: a source archive has no `.git` |
| `docs/RESEARCH_DECISIONS.md` | D-030 note, change-log entry, review date | Record of the migration |

Historical mentions of the earlier repositories in stage reports and provenance notes are kept as records.

## Validation in this repository

- Fresh Python 3.12.10 virtual environment installed from `constraints/models-test.lock.txt` (package set identical
  to the tested environment; `pip check` clean; torch 2.14.0+cpu, transformers 5.20.2, tokenizers 0.23.3).
- Offline suite: **685 passed, 1 skipped** (pycosat/Reasoning Gym platform block), **21 deselected** (network and
  browser markers).
- Browser-marked test (scripted headless Chrome run of the annotation pages): passed.
- Pinned DeepSeek tokenizer (local files from the Stage 5A validation, hashes `b9c9eb63…` / `8ac8c85f…`):
  `validate_tokenizer_alignment.py` ok with the reference check, 12/12 cases verified; both tokenizer tests passed
  offline.
- Not done: human usability testing, GPU validation, scientific production readiness (all still blocked; see
  `README.md` and `python scripts/annotation_readiness.py`).
