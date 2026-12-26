# TV-1-P5.1: accounting and loading corrections

OFFLINE / SYNTHETIC. Nothing was downloaded, asked, rented, paid or executed on a GPU, and no pretrained model ran. Provider compatibility is unestablished. TV-1 is NOT
ADMITTED. Scientific execution remains NO-GO. The deduplication corrections of the same session: `docs/GD_I1_1_RETRIEVAL_AND_CHECKPOINT_CORRECTIONS_REPORT.md`.

## 1. Baseline

Branch `activations` at `388ca55`, with TV-1-P4 to P5 and GD-I1 uncommitted. The archives of TV-1-P5 and GD-I1 have the stated SHA-256, and the working tree was equal to the source
of the P5 archive (637 files). The unrelated file `tatus --short` was neither opened nor changed.

| Before the correction, on the unchanged tree | Result |
|---|---|
| R1: machine A quoted at 800, observed at 2,000 cents an hour, 360 s, refused, ended and released; then machine B with 2,340 s of exposure | B was **admitted** at 80 + 520 = 600 of 700 cents |
| R2: the scheduled stop is removed while the files are hashed | the weights **were loaded** |

Evidence: `evidence/baseline_reproductions.txt` of the package.

## 2. R1: an observed higher price stays (T1 HIGH; FO10, FO12, FO13, FO16, SD11, SD15)

**Cause.** The observed price was used to refuse work and then forgotten. The records of a machine had its times and no price, so every later calculation priced it at the ceiling.

**Correction**, in the existing accounting:

- A record of a machine may state `observed_minor_units_per_hour` and what its quotation adds (`liabilities.py`). It only rises. It is written together with the use, before
  any refusal (`campaign_ledger._keep_machine`, `workflow._ask_and_record`), and in the reconciliation (`workflow.reconcile`).
- The allocation is charged for its **whole life at the highest price seen**, and never below the approved ceiling. That is conservative for a price that changed; nobody knows since when.
- An allocation without a price of its own takes the highest one of the other lives of the same Pod.
- A price whose beginning is missing or lies in the future is kept for the Pod. It charges nothing by itself, and every life of that Pod has it as soon as one is known.
- A started increment, a minimum and storage beside the hours have the observed price too. Fixed fees, the stopped disk and the volume stay what they were.
- The exposure at admission, before the loading and at every poll uses the observed price (`resources.exposure_problems`).
- A bill is compared with the calculated cost, the higher one counts, and they are never added. A price is no bill.
- `expenditure` shows approved ceiling, observed and counted price of an allocation apart.

| Example, 700 cents for TV-1 | Before | After |
|---|---|---|
| A: 360 s | 80 | 200 |
| exposure of B: 2,340 s at 800 | 520 | 520 |
| decision about B | 600: admitted | **720: refused** |

**Changed identity.** The rule is part of what a researcher approves. The accounting is therefore `tv-provider-accounting/4` (guaranteed) and `/5` (supervised). Version 2 and 3
stay readable: the account of an earlier launch can be finished, and no new work begins under it. The resource policy `4a9ac588...` and all other identities are unchanged.
Records without a price cost what they did.

## 3. R2: a new look after the check of the files (T1 MEDIUM; SD15, SD16, PB16)

**Cause.** The safeguards were read before the hashing of 16 GB, and after it only owner stop and authority were asked again.

**Correction.** `load_verified_model` calls `TechnicalRunner.before_weights` directly before the weights are read. That is the existing check with a new request: stop, authority,
allocation, state of the provider, scheduled shutdown, exposure, price, quotation, session time, room for loading and publication, memory and storage. Consumption is written
before it refuses, and the time is read after the answer has arrived. A real authority without the genuine runner of its execution is refused, so no callback or other entry
avoids the look. Every loading now has one GET more, at its own boundary.

The limit stays as stated: a Python guard cannot interrupt a kernel or a loading that is already running.

## 4. A1 to A3

| Point | Correction |
|---|---|
| A1 (PB5, PB21) | `tv-provider-inspection/2` compares the id in the answer with the Pod that was asked for. Missing or ambiguous: `identity` says so, no field is understood, nothing is proposed and the command ends with 1. Another id: refused. Still one GET, sanitized, without authority |
| A2 (MA5) | A link or junction as the model or tokenizer directory is refused before a resolution hides it, and `..` in the path as well. A mounted volume is no link. The checks inside are unchanged |
| A3 (MA27) | `tv-model-verification/2` has the bytes read, the seconds of a monotonic clock, the bytes per second, what they cover and what they do not say. It is measured in the one existing pass |

`docs/TV_RESEARCHER_QUICK_START.md` says which reads happen outside and inside a session.

## 5. Tests

`tests/unit/test_tv_p51_corrections.py`:

| Requirement | Test |
|---|---|
| 720 instead of 600 through the researcher's commands | `test_a_refused_higher_price_counts_when_the_next_machine_is_admitted` |
| equal, below and above; malformed fields; missing safeguards; higher then lower; silence; without a beginning; only in the reconciliation; new quotation | `test_what_was_seen_decides_about_the_next_machine` (19 histories) |
| lower and higher bills, never both | `test_the_higher_of_price_and_bill_counts_and_never_both` |
| lives of one Pod, guaranteed arrangement, price during the work | `test_each_life_of_a_pod_has_its_own_price`, `test_the_guaranteed_arrangement_keeps_the_price_too`, `test_a_higher_price_while_work_runs_is_kept` |
| conservation: costs, bills, stopped disk and shared volume after each step | `test_the_ledger_agrees_after_every_step` (10 steps by hand), `test_random_histories_with_prices_cost_what_plain_arithmetic_says` (15 histories second by second) |
| R2 | `test_a_change_during_the_verification_refuses_the_loading`, `test_the_time_of_the_last_look_counts`, `test_a_quotation_that_ends_during_the_verification_refuses`, `test_an_unchanged_machine_reaches_the_weights_after_one_more_look`, `test_only_the_runner_of_this_execution_supervises_a_loading` |

The regressions with 744 and 1,001 cents pass unchanged.

## 6. Changed accepted assertions

| Test | Change | Reason |
|---|---|---|
| `test_tv_p4_provider.py`, terms of a machine | also has the observed price of 800 | R1 |
| `test_tv_p41_safety.py`, name of the accounting | version 2 became version 4 | R1, section 2 |

No other accepted assertion changed; the additional look needed none.

## 7. Adversarial verification

One read-only reviewer looked for reachable counterexamples to the four corrected invariants of both tracks, after implementation and focused tests.

| Finding | Class | Disposition |
|---|---|---|
| A price without a beginning, seen by a poll, was compared with the ceiling without the storage billed beside it: 790 + 40 = 830 was counted as 800 | T1 Medium, FO12 | corrected in `campaign_ledger._keep_price`; `test_a_price_without_a_beginning_has_its_storage_beside_it` |
| `charge_allocation` dropped such a price if time and bill are both unknown. Only tests call it | T4 | corrected, one line |
| A real runner whose inner check was replaced on the object would have been accepted. It needs code inside the process | T4 | refused: no method may be replaced on the object; `test_only_the_runner_of_this_execution_supervises_a_loading` |

Own review, before that: a price in the reconciliation was first written although it was known (two useless records); a price of another life was first given to the wrong
allocation; a launch that named no accounting was accepted for a moment, which an existing test found. All were corrected before the focused runs.

No counterexample was found for the look before the weights. By reading, the reviewer confirmed: the price is written before each refusal, nothing lowers it, bill and price are never
added, and the only other caller of the loader works with synthetic authority only.

## 8. Regression and identities

The tree was frozen before the first group: 641 files, SHA-256 of the list `003d6697045bb1d049ca8462b264133957694dfdf957aceb629545f318d38f9c`. It was the same after the last one. The groups
ran one after the other; afterwards only the reports were completed. One regression covers both increments.

| Group | Result | Accepted before |
|---|---|---|
| models, once | 4,246 passed, 2 skipped (symbolic links), one optional module skipped, 21 network tests deselected | 4,139 passed; all are there and pass |
| core, twice | 1,548 passed, equal both times | 1,531 passed; none changed |
| data, twice | 1,859 passed, equal both times | 1,812 passed; none changed |

Three things happened on the way, and their logs are in the package:

- The system stopped the runner for low memory after 145 of 186 files. The tree was unchanged, and the interrupted file was repeated in full.
- **One accepted test failed in its first run** and passed when its file was repeated in full: `test_m8_workflow_a.py::test_one_real_chain_from_generation_to_a_weighted_normalized_stream`. It is
  intermittent, and the unchanged baseline fails in this file as well (one of six runs; the final tree one of three further runs). The release id and with it the seeds differ in
  each run. The random model can end a trace at its first token; then nothing is there to store, and the test expects a stored trace. It is no part of either increment and was not changed.
- The first data run reached a time limit of the shell and overlapped the second core run. Neither counts; data 1, core 2 and data 2 were run again in sequence.

All 13 accepted identities and the resource policy `4a9ac588...` match. The workload is unchanged: TV-1 33 cases, 30 operations, at most 580 sampled tokens; references 56 / 9,430
planned, 128 / 21,276 conservative, 256 / 42,552 with retries.

## 9. What remains

- Real prices, bills, answers of the provider and the reviewed binding.
- The time of a machine of which only a price is known stays unknown until somebody states it or the provider answers.
- Tests with symbolic links are skipped where the account may not create them; the same check is tested with junctions.
- Everything that TV-1-P5 lists before TV-1 can be admitted. No decision is needed for this increment.
