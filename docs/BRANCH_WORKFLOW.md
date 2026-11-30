# Branch Workflow

One integrated Python package (`selfcorr`) with component-specific, long-lived development branches. Every branch
starts from the same initial `main` commit. There are no separate per-component histories and no separate
packages; components live in their existing directories.

## Branches

| Branch | Responsibility | Main code locations | Status at migration |
|---|---|---|---|
| `main` | The complete, reviewed and integrated research system | everything | Stages 1–5 infrastructure |
| `datasets` | Dataset adapters, preparation, screening, sampling, deduplication, release manifests | `src/selfcorr/data/`, `src/selfcorr/dedup/`, `annotation/screening.py`, `annotation/sampling.py`, `configs/datasets/`, `configs/dedup/` | implemented (Stages 2–3, 5B) |
| `generation` | Model loading, tokenizer verification, generation backends, reasoning collection, generation provenance | `src/selfcorr/generation/`, `configs/generation/`, `configs/models/` | implemented (Stage 4); GPU validation pending |
| `annotation` | Annotation contracts, evidence localization, human annotation, judge evaluation, calibration, adjudication | `src/selfcorr/annotation/`, `src/selfcorr/contracts/*annotation*`, `configs/annotation/`, `docs/rubrics/` | implemented (Stage 5); no human or judge validation yet |
| `activations` | Activation extraction, storage and replay (Stage 6) | `src/selfcorr/activations/` (placeholder package only) | not started |
| `classifier` | Linear probes, CAA, layer- and token-wise analysis, diagnostics, learning curves (Stage 7) | `src/selfcorr/probing/` (placeholder package only) | not started |
| `steering` | Residual-stream and activation-level interventions (Stage 8) | `src/selfcorr/steering/` (placeholder), `generation/interventions.py` (seam only) | not started |
| `evaluation` | Shared reasoning benchmarks, behavioural evaluation, statistics, intervention comparisons, optimization | `src/selfcorr/evaluation/`, `src/selfcorr/optimization/` (placeholders), `annotation/evaluation/` (annotation statistics) | partial (annotation statistics only) |
| `sae` | Custom SAE training, feature discovery, feature-level causal interventions | none yet (D-050) | not started |
| `token-intervention` | The parallel team's token-insertion experiments, integrated only after approval | none here; record format in `docs/INTERVENTION_RECORD_FORMAT.md` | external |
| `hybrid-intervention` | Possible future combination of classifier signals and token-level intervention | none | **not an approved task** |

Branches for future components start empty of new code. No placeholder implementations are created just to give a
branch content.

## Workflow

1. Branch work from the component branch (or from `main` for cross-cutting fixes): `git switch <component>`,
   `git pull`, then a short-lived topic branch if useful.
2. Keep the change inside the component's area. Changes to shared contracts (`src/selfcorr/contracts/`) or configs
   need a note in `docs/RESEARCH_DECISIONS.md` when they affect science.
3. Before opening a pull request:
   - `python -m pytest -q` passes (network and browser tests stay opt-in);
   - `python scripts/repository_inventory.py --json` exits 0;
   - no data, weights, credentials or local paths are added.
4. Open a pull request **into `main`**. Review checks the science (decision register, limitations), the tests and
   the CI (`.github/workflows/`).
5. After merge, bring the component branch up to date with `main` (merge `main` into it) so every branch keeps
   building on the integrated system.
6. Commit messages carry the human author only; no automatic AI co-author trailers or promotional footers.

The parallel team's repository is not modified from here. Their traces enter only through the record format in
`docs/INTERVENTION_RECORD_FORMAT.md`, and any integration of their code into `token-intervention` needs explicit
approval and licence agreement (`docs/LICENSING.md`).
