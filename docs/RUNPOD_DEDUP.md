# RunPod: global deduplication

> **M2 (2026-12-05) - historical operating guide.** This guide describes the slot-era engine (judge YES/NO verdicts,
> allocation priority, per-dataset cleaned exports, `--slot`). The master-pool engine (D-133..D-137, D-167..D-176)
> produces a validated release instead (`selfcorr dedup run` -> `release/<drel id>/`), uses a two-dimensional
> relationship verifier, and refuses scientific-namespace runs without an explicit evaluated operation; production
> execution is not authorized. Do not follow this guide for a scientific run. See
> `docs/M2_MASTER_DISCOVERY_POOL_AND_DEDUP_REPORT.md` (bounded real-data profiling proposal, §10.5 and M2.1-H).
> M2.1: every scientific dedup operation (including bounded validation) is refused until separately authorized and
> the mandatory production readiness checkpoint (D-185) is passed.
> GD-I2: Version 0 uses `selfcorr dedup v0`; see `docs/GD_I2_PRODUCTION_DEDUPLICATION_AND_RELEASE_REPORT.md`.

Every step is resumable: if the pod stops, re-run the same command (add `--resume` to `dedup run`).
Scientific runs need a **clean, committed checkout**. Fixture and sample data can never be mixed with real data.

## 1. Pod and install

A GPU pod (A100/H100 80 GB) with a network volume mounted at `/workspace`. No GPU-memory co-residency of the
embedder, the search and the judge is assumed (section 3 runs them one after another).

```bash
cd /workspace
git clone https://github.com/RastinAghighi/Self-Correction-Interpretability.git && cd Self-Correction-Interpretability
git checkout <COMMIT>                       # must be committed; `git status` must be clean
python3 -m venv /workspace/venv && source /workspace/venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[data,verify,dedup,gpu,dedup-gpu]" -c constraints/cpu-test.txt

export SELFCORR_DATA_ROOT=/workspace/selfcorr-data   # outside the checkout (enforced)
export HF_HOME=/workspace/hf-home
export HF_TOKEN=<token>                               # Hub uploads; Big-Math stays blocked until access is granted
selfcorr validate
```

The judge model runs in a separate environment so that vLLM's pins cannot change the research environment:

```bash
python3 -m venv /workspace/vllm-venv
/workspace/vllm-venv/bin/pip install vllm==0.33.0
```

## 2. Prepare every dataset (one command)

```bash
selfcorr dataset prepare-all --authorize-download --max-total-download-gb 300 --json | tee prepare-all.json
```

The command downloads any missing snapshots and fully prepares the 6 protected evaluation datasets and every
discovery dataset (backup included). It skips preparations that are already complete and resumes interrupted
ones. Reasoning Gym is reported as `blocked`, since its generators are OPEN under D-045. Big-Math is reported as
`blocked` until gated access is granted. The exit code is 0 when every protected dataset is ready.

## 3. Run global deduplication: sequential GPU phases (default)

**Running the embedder, the search and a 32B judge on one GPU at the same time has not been validated.**
The default is therefore three invocations of the same command. Each phase releases the GPU before the next one
starts, and all of them share one run id. The embedding model defaults to `BAAI/bge-m3` pinned at
`5617a9f61b028005a4858fdac845db406aefb181` (`configs/dedup/global.yaml`).

```bash
tmux new -s dedup
COMMON="--embedding-backend sentence-transformers"     # add --allow-missing-discovery only for an infrastructure test

# Phase A: collect, exact, MinHash (CPU), then BGE-M3 embeddings (GPU). The model is freed after this phase.
selfcorr dedup run $COMMON --stop-after embed --json | tee dedup-a.json

# Phase B: exact nearest-neighbour search (GPU via torch; the embedder is not loaded again).
selfcorr dedup run $COMMON --resume --stop-after knn --json | tee dedup-b.json

# Phase C: start the judge only now, with the GPU free; then judge every MinHash and semantic candidate,
# resolve and export. --verifier-revision must be the revision vLLM serves (part of the judge fingerprint).
/workspace/vllm-venv/bin/vllm serve Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --port 8000 --max-model-len 16384 &          # or in a second tmux window; wait until /v1/models answers
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; done
selfcorr dedup run $COMMON --resume \
  --verifier openai --verifier-url http://127.0.0.1:8000 --verifier-model Qwen/Qwen3-32B \
  --verifier-revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --verifier-extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' --json | tee dedup-c.json
kill %1                                        # stop the judge

selfcorr dedup status                          # stages, judge backend, release status
```

Phase A downloads only the pinned BGE-M3 dense-model files to `$SELFCORR_DATA_ROOT/models/` and verifies each
one against the sizes and hashes in `configs/dedup/global.yaml`. It then loads that local copy offline through
torch's weights-only unpickler (D-073). A mismatch stops the run. MinHash uses the DataTrove backend
(`minhash.backend`).

MinHash and embedding similarity only propose candidates. The judge decides every candidate pair, and auto-accept
is off. Plan judge capacity for the number of candidate pairs that `dedup status` reports after phase B.

After an interruption, re-run the same phase command with `--resume`. Embedding chunks, the neighbour table and
judge verdicts already written are reused. The judge identity covers model, revision, prompt, decoding and
parser. Resuming with a different judge invalidates the judge, resolve and export results: old outputs move to
`superseded/`, and verdicts stay cached per judge. The published identity is `<run id>-j<judge fingerprint>`. If GPU memory runs out during the search, set `--knn-device cpu` (slow) or use
a larger GPU. `--verifier none` applies the conservative policy (unjudged protected pairs count as duplicates) and is
for infrastructure tests only: such a run can never be a final release. Running everything in one invocation (all flags together, judge already serving) is possible, but it
is not validated.

The run writes to `$SELFCORR_DATA_ROOT/dedup/<run id>/`:

| Path | Contents |
|---|---|
| `run.json` | stage checkpoints, inputs, judge backend, release status |
| `work.sqlite` | items, edges, neighbour pairs, verifier verdicts and decisions |
| `minhash/`, `embeddings/` | per-chunk arrays |
| `report.json` | overlap with protected sets, cross-experiment matrix, edge counts |
| `cleaned/<dataset>/` | shards, `exclusions.jsonl` and `manifest.json` for each discovery dataset |
| `protected/<dataset>/manifest.json` | frozen hash of each protected set |

### Final release versus infrastructure test

A run is the **final release** only if all of the following hold:

- its inputs are scientific: a clean commit and provisioned snapshots;
- it includes **every selected discovery dataset** (the seven with role `discovery`) and every protected
  evaluation dataset;
- exact, MinHash and semantic dedup are all enabled;
- the embedding model is pinned and its files are hash-verified;
- the judge is real, has a pinned revision and gave a definite verdict for every candidate pair;
- no auto-accept is configured.

The required discovery datasets come from the experiment slots (assigned dataset, or candidates while D-001 is
open). A replacement dataset needs a recorded decision and a registry edit. Nothing is substituted automatically.

Any other run is labelled `infrastructure_test` in every manifest. While Big-Math (gated) or Reasoning Gym
(generators OPEN) is missing, runs need `--allow-missing-discovery` and can only be infrastructure tests.
Thresholds and allocation policy (`configs/dedup/global.yaml`) are PROVISIONAL (D-008, D-068). Changing that file,
any input, or the embedder gives a new run id. An existing run is never overwritten.

## 4. Publish

```bash
# final release: shared RunPod storage and/or a private Hub repo (verified licenses only; protected data never)
selfcorr dedup publish --to-dir /workspace/shared/cleaned
selfcorr dedup publish --to-hub <ORG>/selfcorr-cleaned --authorize-upload
# a partial run, for infrastructure testing only: published under infrastructure-test/, never as latest.json
selfcorr dedup publish --to-dir /workspace/shared/cleaned --infrastructure-test
```

## 5. Each DTM: fetch your cleaned dataset (no dedup needed)

```bash
pip install -e ".[data,dedup]"    # in your own environment
export SELFCORR_DATA_ROOT=/workspace/selfcorr-data
selfcorr dedup fetch --from hf:<ORG>/selfcorr-cleaned --dataset deepmath_103k
# or from shared storage (the historical --slot selector was removed in M2; D-001 was superseded):
selfcorr dedup fetch --from /workspace/shared/cleaned --dataset deepmath_103k
# infrastructure-test data only with --infrastructure-test (refused for anything else)
```

Fetched data lands in `$SELFCORR_DATA_ROOT/cleaned/<run id>/<dataset>/` with its checksums verified. In Python,
`selfcorr.dedup.engine.iter_cleaned(path)` yields the cleared `ProblemRecord`s. Each record carries `split`,
`duplicate_group_id` and `generation_clearance="cleared"`. It refuses infrastructure-test output unless
`allow_infrastructure_test=True`.
