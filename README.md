# Self-Correction-Interpretability

Research infrastructure for studying **spontaneous successful self-correction** in reasoning language models. The
aim is to find internal representations that predict when a model will notice and repair its own reasoning error,
and to test whether intervening on them causally improves error recovery and final reasoning performance.

The primary subject model is `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, pinned by revision. A positive example
contains a demonstrable reasoning error that is later successfully resolved; its final answer may still be wrong
because of a different error. The project is **not** about predicting final-answer correctness, detecting
reconsideration words, or forcing longer traces.

> **Status:** research infrastructure (Stages 1–5) is implemented and tested offline. No experimental results exist
> yet. Activation extraction, classifiers, steering and SAEs are planned but **not implemented**. Scientific
> production is blocked pending empirical validation (see [Validation status](#validation-status)).

## Methodology at a glance

1. **Seven discovery experiments** on seven mathematical reasoning datasets (NuminaMath-1.5, DeepMath-103K, s1,
   DeepScaleR, Big-Math, MathScaleQA, Reasoning Gym), each targeting 10,000 / 5,000 / 3,000 / 2,000 traces across
   four outcome classes. Protected evaluation sets (Omni-MATH, GSM8K, MATH-500, MathArena, LEMMA, HumanEval+) never
   enter discovery, training or tuning (`docs/RESEARCH_DECISIONS.md`, D-004 … D-013).
2. **Natural generation:** sampling with exact prompt and output token ids and full provenance, without forced
   reconsideration (D-036).
3. **Annotation** of every reasoning trace along three independent dimensions (mathematical validity, reasoning
   behaviour, recovery outcome), using exact-quote evidence aligned to the original tokens
   (`docs/ANNOTATION_METHODOLOGY.md`). Judges are compared against independent human annotation before any
   production use (`docs/JUDGE_EVALUATION.md`).
4. **Planned, not implemented:**
   - residual-stream activation extraction;
   - five probe tasks P1–P5 across all 32 layers;
   - custom sparse autoencoders;
   - feature-level causal analysis;
   - conditional steering, with prompting and computation-matched baselines (D-070 … D-089).

Every scientific choice is recorded as LOCKED, SELECTED_PENDING_VALIDATION, OPEN or DEFERRED in
[`docs/RESEARCH_DECISIONS.md`](docs/RESEARCH_DECISIONS.md). OPEN parameters are left unset in the configs, and the
code refuses to run rather than invent them.

## Implemented vs planned

| Component | State | Documentation |
|---|---|---|
| Configuration registries, contracts, provenance, safety gates, CLI | implemented | `docs/ARCHITECTURE.md`, `docs/STAGE_01_REPORT.md` |
| Dataset adapters, preparation, eligibility (14 datasets) | implemented; 12 validated on real samples | `docs/DATASET_ADAPTER_GUIDE.md`, `docs/DATASET_VALIDATION_MATRIX.md` |
| Global deduplication (exact, MinHash, semantic + judge) | implemented, tested offline; no final release yet | `docs/GD_I2_PRODUCTION_DEDUPLICATION_AND_RELEASE_REPORT.md`, `docs/RUNPOD_DEDUP.md`, `docs/DEDUP_RETRIEVAL_EVALUATION.md` |
| Generation (HF Transformers, vLLM), tokenizer verification | implemented; tokenizer parity validated; GPU runs pending | `docs/STAGE_04_REPORT.md` |
| Annotation contracts, evidence alignment, judge interfaces | implemented; no production judge | `docs/ANNOTATION_METHODOLOGY.md`, `docs/STAGE_05A_REPORT.md` |
| External annotation resources, sampling, human workflow, adjudication | implemented | `docs/STAGE_05B_REPORT.md`, `docs/HUMAN_ANNOTATION_GUIDE.md` |
| Judge evaluation, statistics, calibration, readiness gates, browser tool | implemented; no human or judge validation yet | `docs/STAGE_05C_REPORT.md`, `docs/JUDGE_EVALUATION.md` |
| Activation extraction and replay (Stage 6) | **planned** | `docs/IMPLEMENTATION_ROADMAP.md` |
| Linear probes / classifiers (Stage 7) | **planned** | `docs/IMPLEMENTATION_ROADMAP.md` |
| Activation steering (Stage 8) | **planned** | `docs/IMPLEMENTATION_ROADMAP.md` |
| Sparse autoencoders | **planned** (D-050) | `docs/RESEARCH_DECISIONS.md` |

## Repository organization

| Path | Contents |
|---|---|
| `src/selfcorr/` | the single Python package: `config/`, `contracts/`, `data/`, `dedup/`, `generation/`, `annotation/`, `orchestration/`, `storage/`, `testing/`; placeholder packages for future stages |
| `configs/` | validated YAML: datasets, models, profiles, experiments (anonymous slots E01–E07), generation, dedup, annotation |
| `tests/` | unit, integration, end-to-end and opt-in real-data / browser tests |
| `scripts/` | operator tools (pin verification, tokenizer alignment, annotation tool, readiness, inventory) |
| `constraints/` | dependency bounds and exact lock files of tested environments |
| `docs/` | methodology, decision register, audits, stage reports, guides, rubrics |

## Installation (CPU)

Python 3.11+ (3.12 recommended). Run these from the repository root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[test]" -c constraints/cpu-test.txt          # minimal: configs, contracts, tests
```

Exact tested environment (all CPU extras: data, verify, dedup and models, including CPU PyTorch):

```bash
python -m pip install -r constraints/models-test.lock.txt && python -m pip install -e . --no-deps
```

On Linux CPU-only machines install `torch` from `https://download.pytorch.org/whl/cpu` first. Windows needs the
Microsoft VC++ 2015–2022 runtime. GPU extras (`gpu`, vLLM) are only for the RunPod image and are not needed for
development or tests.

## Testing

```bash
python -m pytest -q                 # offline suite; network access is blocked inside tests
python -m pytest -q -m network      # opt-in: bounded real-sample checks (Hugging Face / GitHub)
python -m pytest -q -m browser      # opt-in: scripted headless run of the annotation pages (local Chrome/Edge)
selfcorr validate                   # load and cross-check every configuration file
```

CI (`.github/workflows/`) runs the offline suite on Linux and Windows for every push and pull request.

## Workflows

**Dataset preparation** (real data always outside the repository; `docs/DATASET_PROVISIONING_GUIDE.md`):

```bash
export SELFCORR_DATA_ROOT=/path/outside/the/repo
python -m selfcorr dataset list
python -m selfcorr dataset sample deepmath --online --limit 100     # bounded, metered
python -m selfcorr dataset provision deepmath                       # plan; --authorize-download to fetch
python -m selfcorr dataset prepare deepmath --resume
python -m selfcorr dedup run ...                                    # see docs/RUNPOD_DEDUP.md
```

**Generation** (`docs/STAGE_04_REPORT.md`): `selfcorr generate plan|smoke|fixtures|run|status|inspect|validate-tokenizer`.
Pilot and full runs need an experiment slot that owns the dataset (D-001 is OPEN), persistent storage outside the
checkout and explicit resource budgets. They are refused until every safety gate passes.

**Annotation** (`docs/HUMAN_ANNOTATION_GUIDE.md`, `docs/JUDGE_EVALUATION.md`):

```bash
python scripts/make_annotation_demo.py                  # synthetic demonstration (git-ignored artifacts/)
python scripts/annotation_tool.py render|import|status|adjudicate|import-adjudication ...
python scripts/annotation_readiness.py                  # machine-readable readiness gates
```

## Validation status

**Validated:**
- the offline test suite;
- dataset adapters on bounded real samples;
- external annotation adapters on bounded real samples;
- pinned DeepSeek tokenizer loading and token alignment;
- scripted headless-browser runs of the annotation pages.

**Not yet validated (production blockers):**
- real GPU generation;
- vLLM detokenization and activation-replay parity;
- the global deduplication final release;
- dataset ownership (D-001);
- human calibration and adjudication;
- annotation-tool usability with people;
- judge selection and class-specific acceptance criteria;
- long-context annotation;
- the reference condition;
- pilot parameters (anchors, horizons).

`python scripts/annotation_readiness.py` reports these gates. Synthetic tests never satisfy an empirical gate.

## Branches and contributions

One integrated package with component branches (`datasets`, `generation`, `annotation`, `activations`, `classifier`,
`steering`, `evaluation`, `sae`, `token-intervention`, `hybrid-intervention`) that merge into `main` through
reviewed pull requests. See [`docs/BRANCH_WORKFLOW.md`](docs/BRANCH_WORKFLOW.md).

Contributions:
- tests must pass;
- scientific changes are recorded in the decision register;
- data, weights, credentials and local paths are never committed.

## Rules enforced by the code

* Protected evaluation data never enters discovery, classifier training or hyperparameter selection, and wins
  deduplication conflicts.
* Test mode never loads research weights or touches the network. Pilot and full runs never use synthetic data or mocks.
* Synthetic records exist only in the `test` namespace. Scientific records need pinned revisions and a clean
  committed checkout.
* External or intervention-generated reasoning never counts toward the natural discovery quotas or primary probe
  training.

## License

**No licence has been chosen yet (D-030).** Public visibility on GitHub does not make this code open source: until
a licence is added, all rights are reserved. See [`docs/LICENSING.md`](docs/LICENSING.md) for the audit and the
MIT vs Apache-2.0 comparison.
