# TV-I2.2 Bounded Pretrained and Independent Reference Execution Report

2026-12-23. **OFFLINE / SYNTHETIC.** No network, download, pretrained file, GPU, provider, payment, owner identity or
scientific execution was used. Base: branch `activations`, commit `48e1213`, with the uncommitted work of TV-I1 to
TV-I2.1.1. Nothing was staged or committed. The repository contains no `CLAUDE.md`. This report declares no acceptance.

## A. Executive summary

**Implemented.** The execution path that a real technical validation would use now exists and runs: a technical approval, local-only
loading, planned assignments, natural and controlled generation through the Stage 6 engine, bounded references, a durable
campaign ledger with recovery and one retry, durable results, and incidents for TV-I2.3. It ran end to end on tiny
random-weight models: the complete TV-1 smoke in planned order, controlled feeds, the long decode in miniature and one
RP11 sequence.

**Not established.** Nothing about the subject model, a GPU, a provider, throughput, device memory, cost or the metadata size.
Under the production identity the code refuses to start, for the reasons in section I.

**Scientific significance.** None yet. The increment decides how evidence will be obtained and accounted for; it contains no
observation about self-correction and no qualification. The hybrid reference stays an unqualified candidate.

## B. Architecture

```text
signed plan -> TechnicalAuthority -> observe files, device, commit -> load -> TechnicalRunner
   each operation:  dependencies -> complete bound -> durable reservation -> guarded work
                    -> verification from what was published -> result.json -> settlement with its digest
```

- **One generation core.** `generation/engine.py` decodes everything. It gained a technical envelope and controlled ids; the
  offline limits (64 rows, 4,096 new tokens, 4,096 prompt tokens) are unchanged.
- **One runner.** `runner.py` executes a real model or a fixture. What differs is the authority, not a flag.
- **Authorization.** A model runs only if it was loaded under a `TechnicalAuthority`, which is checked again at loading,
  admission, every session and, through the guard, before forwards. There is no bypass argument
  (`test_no_bypass_argument_exists`).
- **References.** `bounded.py` runs separate cache-free forwards with validator-owned hooks and shares no code with capture or storage.
- **Reused from Stage 6:** engine, samplers, `DynamicCache` handling, row compaction, capture observer, storage sink, store,
  reader, recovery, collection records, execution ledger, signature verification, trust configuration.
- **New, and why:** the ledger of a campaign (one execution's ledger cannot know the others), the bounded observer (the
  miniature oracle keeps every tensor), assignments, results, preflight, monitor. Section L lists every file.

## C. Technical assignment and provenance

- `assignments.py` turns a planned slot into an ordinary collection assignment with a technical `ExecutionIdentity`. Purpose
  and origin come from the signed document; a case of the other origin is refused.
- The unit of work is the slot of the frozen plan. Renaming, regrouping, a new session or a changed configuration gives no new unit.
- A natural sequence has a seed scope and a question; a controlled one has `generation_kind="controlled"`, no question and no
  sampled token. `build_trace` of the scientific path refuses controlled outcomes.
- `require_scientific` refuses these records for several independent reasons (purpose, lineage, acceptance, authorization).
- The result names assignment, attempt, trace, capture, verified inventory and execution document; its digest settles the
  ledger. That is the verified link from execution to output that TV-I2.1 lacked. No scientific consumer was opened by it.

## D. Generation

- Existing behavior is preserved: engine, sampling and capture tests are unchanged and pass. The smoke controls without capture and with
  `model.generate` reproduce the ids of their source exactly (FP32, eight of eight). The two eager controls ran as their own configuration and
  signature; whether their ids agree is recorded as a finding, not as a pass.
- Loading: absolute local directory, exact file inventory with hashes, safetensors only, no remote code, quantization or precision
  conversion, architecture and tokenizer checks, weights digested again after loading.
- Envelope: prompt up to 4,096, generated up to 32,768, assigned context up to 36,864 columns with padding, realized up to 36,863.
- A controlled feed makes the real incremental forwards and keeps the original logits; only the choice of the next token is predetermined.
- An exception ends the unfinished rows of a batch; finished rows keep their verified outcome. Hooks, writer threads and
  buffers end with the operation, also after an operator's cancellation.

## E. References

- Isolated prefix: one unpadded cache-free forward of exactly P+i+1 tokens for each coordinate. Complete causal: one forward over the
  processed sequence. Changed suffix: equal length, all shared positions of all layers.
- Obligations come from the frozen rule applied to **realized** length, storage boundaries and row removals, read back from settled records. The
  ledger refuses realized facts without such a result.
- Reuse needs a complete and equal identity. A coordinate is part of it. A stored reference settles its unit with zero
  forwards; a failed forward is never stored.
- Batch rows are compared with the references of their solo twin; the plan prices no references of their own.
- Layer outputs are released at the next layer. Selected positions keep the full vocabulary; there is no top-k shortcut.
- Success is `SequenceEvidence.require_successful` (hybrid) or complete isolated evidence. Missing, invalid or investigated
  observations block. An original that is missing is never filled from a reference.

## F. Resource enforcement

| | Primary | Retry reserve | Total |
|---|---|---|---|
| questions | 32 | 0 | 32 |
| generation attempts | 668 | 668 | 1,336 |
| generated tokens | 900,000 | 100,000 | 1,000,000 |
| storage | 450 GiB | 50 GiB | 500 GiB |
| H200 time | 18 h | 2 h | 20 h |
| money | USD 135 | USD 15 | USD 150 |
| external calls | 0 | 0 | 0 |

- The limits are the versioned successor `tv-campaign/2`; the earlier allocation keeps its digest. Approved limits are no signed permission.
- `campaign_ledger.py` keeps one history for all signed executions of a campaign in the owner's accounting directory. It reads and replays the
  history itself; a shortened, reordered, duplicated or edited one is refused. Phase limits narrow it.
- Before an operation starts, its complete bound is durable. Afterwards the proven use is charged; whatever is unknown stays charged.
- Loading, checks and idle time of a session are reserved and settled as overhead. The provider's bill counts when it is higher.
- **Retry.** One per unit, from the reserve, after a new admission. It needs a notice of the provider for the time in which the operation ran. A
  category stated by a caller is refused. A crash without a notice is an unknown cause and is not retried.
- **Recovery.** A result that was published completes its operation; it is neither repeated nor a retry. Otherwise the whole reservation is charged.
- **Shutdown.** Work starts only if it can end before the external shutdown with a margin. Without an armed shutdown, a clock and a bill nothing
  is admitted. No such source exists for a real provider.
- **Unknown:** throughput, device peaks, price, bill, metadata. The operation limits contain floors for speed, below which work
  stops; they are not predictions, and their real values need the owner.

## G. Numerical and memory verification

| Check | Result |
|---|---|
| bounded forward against the full-retention oracle, FP32 and BF16 | identical bits for blocks, normalization input and output, and logits; equal metrics and classes |
| smoke in FP32, four prompts, A-B / A-C / B-C | all green; no investigation, failure or undefined value |
| controlled feeds, batch rows against twins, long decode (three regimes), RP11 with 500 suffix comparisons, FP32 | all green |
| the same references in BF16, `tv1-ari-1` | all green |
| the same references in BF16, `tv1-alg-1` | no failure, no undefined value; **investigations**: 1 of 105 in A-B, 1 of 133 in A-C, 3 of 105 in B-C. The case stays unsuccessful and gives an open F4 incident |
| exact integrity (same forward, storage) | every stored coordinate verified; one changed value or one flipped byte is found |

The BF16 investigation is not hidden, renamed or tolerated; the thresholds are the frozen ones. It says that forwards of different shape
differ on a random four-layer CPU model and nothing about the subject model.

Memory: weak references to the storage of each layer show that only the input of the running block is alive and nothing survives the
call, also after an exception; a view that keeps a whole layer is detected. This is structural evidence, **not** a bound for an H200.

## H. Demonstrations

`python scripts/tv_bounded_execution.py demonstrate --out DIR`; outputs are in the package (`evidence/demonstrations`).
Simulated in all of them: weights, tokenizer, provider, signing key, owner directory. Everything else is the production code.

| | Path | Outcome |
|---|---|---|
| A natural | smoke of `tv1-ari-1`, `alg`, `num`, `tok` with controls | complete, verified, dependencies of the next stage satisfied |
| B controlled | solo, padded batch, extension | predetermined ids, no sampled token, store verified |
| C isolated | padding and extension references | distinct coordinates; repeated prefixes reused with zero forwards |
| D hybrid | complete causal, sentinels, changed suffix | three direct pairs, coverage complete, candidate stays unqualified |
| E recovery | two interruptions with a notice; end after publication; end without a notice | one retry, then refused; continued from its result; charged and refused |
| F refusals | eight attempts without complete authority | all refused with the actual reason |
| G evidence | missing original, changed result; in tests also wrong layer, coordinate, reuse, corrupted store and fabricated boundaries | blocked, not repeated |

A child process that ends with `os._exit` in the middle of an operation is recovered in `test_a_process_that_really_ends_is_recovered_from_its_records`.

## I. Workload and admission

Recomputed from the frozen plans, none written into the logic:

| | Regular forwards / tokens | Conservative forwards / tokens |
|---|---|---|
| isolated baseline | 8,346 / 72,809,876 | 109,802 / 1,088,753,992 |
| hybrid candidate | 3,331 / 10,280,078 | 28,059 / 75,379,152 |
| RP11 (15 sequences) | 30 / 215,764 | 30 / 215,764 |
| long-decode supplement | 43 / 611,021 | 90 / 1,285,871 |
| hybrid with both | 3,404 / 11,106,863 | 28,179 / 76,880,787 |
| with one retry of everything | - | 56,358 / 153,761,574 |

Generated tokens: 179,398 + 32,767 = 212,165; with retries 312,165. Stored payload at most 68,772,388,608 bytes before metadata.
No figure changed.

**Metadata** has no verified bound. The runner reports what each operation left behind (journal, indexes, records); a bound would need the
number and size of real blocks and records. In the miniature, 31 positions in 4 layers (32 blocks of at most 4 rows) left about 56 KB of it beside 23 to 39 KB of
shards. No projection is made from that. The 10 GiB remain a provisional allowance.

**TV-1** (`inspect-tv1`): 31 required and 2 target cases, four calibration prompts, 580 sampled tokens, 56 regular forwards over 9,430 tokens. It
is **not admitted**. The reasons are derived, not listed by hand: no owner identity; no unmodified commit; no source of allocation time, bill, shutdown or
interruption notices; no observed files, tokenizer, device or prompt lengths; no throughput, price or device peak; no
standard boundary; no signature; no independent review. None of them waits for a result of the smoke itself (RCX23).

With the byte-level test tokenizer the long prompts `tv1-lng-2` to `-4` exceed their planned lengths. The preflight reports that and truncates
nothing. Whether it happens with the real tokenizer is unknown until its files are read.

## J. Adversarial self-review

Defects found in this increment's own code, each with a regression test:

| Found | Correction | Test |
|---|---|---|
| dictionaries inside the frozen plan and fixture could be changed after their digests were checked | the content is digested again before every operation | `test_changing_a_frozen_record_in_place_stops_all_work` |
| the writer thread and buffers of asynchronous storage survived every operation | the sink is released on every way out | `test_cancellation_while_writes_are_pending_leaves_nothing_running` |
| one sequence of RP11, or the supplement's feed without its regimes, counted as the whole | every sequence and regime is required; an unknown name is never successful | `test_a_partial_calibration_or_supplement_is_not_successful` |
| tensors left by a killed process could block a reference for good if the next forward differed by a bit | tensor files are named by their content | `test_tensors_of_a_killed_process_do_not_block_the_reference` |
| a notice dated at the moment of the reservation justified a retry | the notice must follow the start | `test_a_notice_outside_the_operation_and_an_owner_stop_permit_no_retry` |
| after the campaign directory was removed, the same execution could open a fresh one | use that no campaign counts blocks every opening | `test_a_shortened_changed_or_reordered_history_is_refused` |
| loading and idle time were not charged | session reservation and a stop when it is used up | `test_loading_and_idle_time_are_charged_and_bounded` |
| capture in memory had no limit of its own | refused above the approved host memory, before admission | `test_a_capture_that_stays_in_memory_fits_the_approved_memory` |
| a supplement for another block size was refused only after its decode | checked before loading | `test_a_runner_is_bound_to_its_document` |

Also attempted without success: direct use of the engine, an unregistered or copied model, forged signature, expired or revoked approval between and
during operations, crossed documents, renamed campaign or unit, changed configuration, repeated release, retry after success or
owner stop, repeated finished rows, fabricated boundaries, a result copied from another operation, failed publication, leaked hooks.

**Residual risks.**

1. The owner's accounting directory is trusted. Whoever can delete it completely, or forge it consistently, defeats the accounting.
2. The result directory is less protected. A result that was already settled cannot be changed unnoticed. But someone who can write there
   while an operation is open could place a complete invented result before recovery, and could replace a stored reference together with its record.
3. Machine time before the first session of an allocation is not known to the runner; the real monitor must supply it.
4. An in-process attacker can replace functions of Python. The checks protect against mistakes and shortcuts, not against that.
5. A kernel that a GPU chooses silently is not observable here.

## K. Verification and regression

Commands: `tools/suite.py full` (sequential groups that never overlap, stop below 400 MB of free memory), `tools/reconcile.py full`.

| | TV-I2.1.1 | now |
|---|---|---|
| test ids collected | 2,532 | 2,675 |
| passed / failed | 2,532 / 0 | 2,675 / 0 |
| modules skipped | 1 | 1 |
| deselected | 21 | 21 |
| groups | 20 | 21 |

- 143 ids were added and none removed: bounded 30, loading 26, ledger 37, runner 30, adversarial 17, inspection 3.
- Ids collected as a whole and ids executed by group agree in both directions; no duplicate. No group was interrupted; the lowest free memory
  was 1,395 MB. The groups took about 32 minutes together.
- While group 5 ran, `runner.py` and `test_tv_i22_adversarial.py` changed once (the memory limit of section J). No earlier group uses either file. The collection was repeated
  afterwards, and the tree was byte-identical at the end of the run (`evidence/tree_frozen.sha256`).
- During development, tests of this increment ran in parallel processes; the recorded regression did not.
- After the last documentation change the tests that read documents or the repository ran again (`evidence/runs/final`).

**Changed assertions in existing tests** (two; nothing was removed or weakened):

- `test_tv_i2_contracts.py`: the refusal without an approval reads "no technical authorization can be verified"; before, the text
  added that no such path existed. The refusal is the same.
- `test_tv_admission.py`: runner, reuse at run time and technical identity are no longer listed as missing. In their place "provider safeguards" and
  "independent review of the TV-I2.2 execution path" are open for every stage.

## L. Change inventory

New (`src/selfcorr/`): `generation/authority.py`; `validation/technical/` `assignments`, `bounded`, `calibration`, `campaign`,
`campaign_ledger`, `compare`, `inspection`, `monitor`, `outputs`, `preflight`, `results`, `runner`; `testing/tv_execution_world.py`,
`testing/tv_crash.py`. New: `scripts/tv_bounded_execution.py`, six modules `tests/unit/test_tv_i22_*.py`, this report.

| Changed Stage 6 component | Why | Historical behavior |
|---|---|---|
| `generation/engine.py` | technical envelope and controlled ids, only with a technical authority | offline limits and results unchanged |
| `generation/natural.py` | the scientific trace builder refuses other generation kinds | natural traces unchanged |
| `generation/models.py` | a tokenizer from exactly the inspected files | existing loaders unchanged |
| `activations/capture.py` | asks the shared model authorization | same for fixtures |
| `authorization/verify.py`, `ledger.py` | a ledger states the purpose it serves; an optional detail in its records | records without detail are byte-identical |
| `research/authorized_rounds.py` | accepts the scientific ledger only | unchanged |
| `orchestration/provenance.py` | reads Git without optional locks | same result |
| `testing/m8_authorization.py` | the disposable key can be opened again after a crash | unchanged |

Changed in `validation/technical/`: `execution` (signed binding, synthetic twin of the document), `work` (seed and name of realized
sequences), `budget` (further failure classes that are not transient), `accounting` (open items). Documents: traceability, architecture,
testing strategy, inventory. Earlier TV reports are unchanged.

**Identities.** All nine accepted identities are unchanged (`evidence/identities.json`). New:

| | |
|---|---|
| campaign configuration `tv-campaign/2`, hybrid plan | `3419692fee9a9e39cc3751753d7fe51309738397442c95890194892aa1076085` |
| the same for the isolated plan | `8e9567aa1992c7e679ea55c20f6b083ae9fc5de6e0da0aabf924f2c7e4335436` |
| RP11 calibration `tv-rp11/1` | `ce7e1243f0b699d9819dd4c5cfc3f76bc4e25d87015f260c5d8d43db26c673b1` |
| predecessor allocation, unchanged | `d10ef75327237dffe8d315b28bd8f75fe52c6b0600a6167164ad44e844bfa5dc` |

## M. Traceability and remaining work

`docs/TV_TRACEABILITY.md` keeps all 146 TV-I2 conditions. 88 rows changed. Of the 132 conditions of D2 to D7, 47 are operational and exercised offline, 13 operational with a simulated provider, 27
verified as pure rules, 22 partial, 9 contracts only, 11 deferred to TV-I2.3, and 3 need the owner. "Provider simulated" is listed apart.

**TV-I2.3:** the multi-metric gate G1, verified reconciliation of incidents (R7), the readiness proposal for TV-1, integrated
demonstration across the three increments, a format for owner decisions about further attempts and plan revisions.

**Before any real execution:** review of this increment; an owner identity; verified model and tokenizer files, obtained under their own
approval; an approved environment with price, clock, bill, external shutdown and interruption notices; operation limits; a standard boundary; a
justified metadata bound; a clean commit; a signature for the stage.

**Decisions for the owner now:** none is needed to review this increment. Provider, operation limits and enrolment belong to TV-I2.3.

TV-I2.2 is ready for independent offline review. Validation levels 2-5 remain unestablished. Scientific execution remains NO-GO.
TV-I2.3 has not started.
