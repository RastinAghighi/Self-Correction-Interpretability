# TV-1-P2.1 Provider Accounting and Runtime Enforcement Report

2026-12-24. **OFFLINE / SYNTHETIC.** No network, download, installation, pretrained file, GPU, provider, payment, owner identity or
technical validation was used. Nothing was staged or committed. This report declares no acceptance: it asks for an independent review.
TV-1 stays **NOT ADMITTED**. TV-1-P3 has not started.

## A. Baseline and archive verification

| Check | Result |
|---|---|
| reviewed archive of TV-1-P2 | SHA-256 `44efed5e3e115c3db5777e034a410c317e13eac7026d3eb0353bb4e56c061d31`, matches |
| branch, HEAD | `activations`, `7c59f4f576c0ad30feab52f738018b566a18a970`, nothing staged |
| working tree against the `source/` of that archive | 580 files, all equal |
| identities before the correction | nine frozen, two campaign, RP11 and resource policy: all match |

The correction starts from the uncommitted implementation of TV-1-P2, which is kept. The owner decisions D1-D3 are recorded here and change no
figure: the 90/10 split of 1 GiB guarantees no retry for every operation, and exhaustion blocks; 10 GiB for the campaign stays provisional, and
the requirement of 25,630,993,274 bytes without TV-5 is not shown to fit; per-second billing is preferred, then per-minute, then short minimums
that conservative admission accepts, and a whole-hour tariff is inadmissible. None of them authorizes a provider, an acquisition or an execution.

## B. R1: an invalid second reading (T1, HIGH; OL4, OL7, OL9)

*Cause.* `charge_allocation` validated one reading and `_outside` took another. There, `int(x or 0)` turned an unknown figure into zero. The
reservation of a session had the same gap, and the identity of the machine was a third, separate question.

First reading 1,801 s and 701 cents, later readings as in the column:

| Path, on a phase of 1,800 s and 700 cents | Second reading | TV-1-P2 | Now |
|---|---|---|---|
| final charge (seconds, cents) | both absent | 0, 0 | 1,801, 701 |
| | time absent | 0, 701 | 1,801, 701 |
| | bill absent | 1,801, 51 | 1,801, 701 |
| reservation of a session | both, time or bill absent | admitted | refused; the known use is recorded |

*Correction.* `monitor.observe` takes one look: figures, notices and the machine, whose identity is asked before and after the figures. Admission,
session reservation, final charge, settlement and every poll decide on one such observation and pass it on.

## C. R2: cumulative limits and loading (T1, HIGH; OL4, OL7, OL9, OL10, OL11)

*Cause.* The guard compared only the time of its own operation, and the check before loading asked only for memory and workspace.

| Case, through the real runner | TV-1-P2 | Now |
|---|---|---|
| a poll reports 1,001 of 700 cents at the third forward | the operation succeeds | stopped with `resource_ceiling`; no fourth forward; 1,001 cents on disk |
| a poll reports 1,801 of 1,800 s | the operation succeeds | stopped the same way; 1,801 s on disk |
| the external shutdown is disarmed after the reservation | the model is loaded | refused; the loading function is not reached |
| one second is left before the shutdown | the model is loaded | refused; the loading function is not reached |

*Correction.* The guard gives the observation of each poll to `CampaignLedger.consumption_problem`. The ledger records an overrun before it returns
the reason, and the operation fails without a retry. `_before_loading` repeats every condition of the reservation directly before the loading.

## D. Observations and the ledger

- For one machine, what is charged and what is reported are two views of the same use. **The higher one counts, never their sum.** The charges are
  all units and sessions on that allocation, outstanding reservations included.
- A machine costs its bill, or the price of its whole clock where that is higher. The price of single intervals is no longer added to a bill
  that contains them already (finding S2).
- The highest known figures are kept. A figure that becomes unknown, or lower, takes nothing back.
- A report above the charges becomes an ordinary overhead record with the highest figures in its detail (`observed`). The signed limits hold
  what they can, the settlement states all of it. A repetition finds only the difference. There is no second ledger.
- An unknown figure admits nothing and keeps the reservation of the session. `charge_allocation` records the figure it knows and refuses, because
  the account is not complete. If the machine is not certain, nothing is charged to any.
- Compared are the primary pool of the phase, the primary allocation of the campaign and the signed execution. Use that no unit owns belongs to the
  primary pool, as before; the retry pool is compared with its own charges.
- *Beginning and finishing differ.* Before and during work the time kept for the shutdown (120 s and its price) must stay free. Work that has
  ended may have used a limit exactly; one second or one cent more fails it.

## E. Polls and loading

The cadence is still 5 s. Between polls a forward costs one comparison of host clocks; no provider is asked and no record is read. The clock is read
again after the comparison (R7), and `complete` asks everything once more. A Python guard cannot interrupt a running kernel: use between two polls
is found at the next one, and the independent external shutdown remains necessary.

Directly before loading, after the reservation: approval and owner stop, every source, armed shutdown, the same machine, reported use together
with the rest of the session, memory and workspace, and a shutdown window of the remaining session time plus the approved margin
(at most 300 + 120 s). There is no new threshold. A refusal settles the session through the existing path.

## F. Boundaries, interruptions and recovery

| Question | Evidence in `test_tv_p21_enforcement.py` |
|---|---|
| exactly at a limit, and one above | `test_finished_work_may_reach_a_limit_and_not_pass_it`, `test_running_work_leaves_what_the_shutdown_needs`, `test_work_that_would_pass_a_limit_does_not_begin` |
| overrun before the first forward, at the last check, at settlement | `test_an_overrun_at_either_end_of_an_operation`, `test_an_overrun_found_at_settlement_leaves_the_finished_result_and_stops_the_rest` |
| the process ends while it records the overrun | `test_a_process_that_ends_while_it_records_an_overrun` (before and after the reservation is on disk) |
| the process ends before the result is committed, then no provider answers | `test_an_overrun_survives_a_failed_publication_and_a_restart_without_a_provider` |
| settlement releases a reservation that covered a report | `test_a_released_reservation_does_not_release_what_was_reported` |
| no second attempt after an overrun | asserted in the first two |
| another machine, session or document | `test_another_allocation_or_document_renews_nothing` |
| sixteen conditions before loading, and the smallest sufficient window | `test_nothing_is_loaded_after_a_condition_of_the_reservation_went`, `test_the_smallest_sufficient_window_loads` |

## G. Independent account

`test_tv_p21_oracle.py` keeps a second account in plain integers and shares no code with the ledger. 24 random histories mix sessions, machines,
released and unknown use, ended processes, second attempts, late bills, repeated charges and unreadable figures. Both accounts agree after every
step and again in a process that has no provider. Six defects were put into copies of the corrected ledger one at a time; the account notices all six
(`evidence/focused/oracle_mutants.txt`). The first version of the histories missed one of them, a forgotten report; a step was added for it.

The account knows the rules of section D. It confirms that the ledger follows them, not that a real provider bills this way.

## H. Findings

| Finding | Class, severity | Requirement and consequence | Disposition and test |
|---|---|---|---|
| R1 | T1, HIGH | OL4, OL7, OL9: known use could disappear | corrected; `test_r1_*`, 6 tests, all fail on TV-1-P2 |
| R2 | T1, HIGH | OL4, OL7, OL9-OL11: work went on above a limit; loading without a shutdown | corrected; `test_r2_*`, 4 tests, all fail on TV-1-P2 |
| S1 identity of the machine asked apart from the figures | T1, MEDIUM | OL7: use could be charged to another machine | corrected with R1; `test_a_reading_without_a_certain_machine_is_charged_to_none` |
| S2 seconds after a recorded bill were priced on top of it | T1, MEDIUM | OL7: a double charge, against the project; present in TV-1-P2 | corrected; `test_an_unknown_figure_admits_nothing_and_is_never_recorded_as_zero`, oracle (5 of 24 histories of its first version differ on TV-1-P2) |
| S3 a released reservation could release a report | T1, MEDIUM | OL9: a restart could forget it | corrected; `test_a_released_reservation_does_not_release_what_was_reported` |
| S4 negative or malformed figures passed the final charge | T1, MEDIUM | OL7 | corrected; five kinds for both figures |
| S5 without a policy, an unreadable last bill cost nothing | T1, MEDIUM | R1, same pattern in the older path | corrected; `test_without_a_policy_an_unreadable_last_bill_keeps_the_money_of_the_session` (0 before, 9 now) |
| S6 accounting lock taken twice | T1, HIGH | only in a draft of this correction: a refusal waited 30 s and lost its reason | corrected before any accepted run |
| S7 a recorded overrun was no longer reported as one | T1, MEDIUM | only in a draft of this correction | corrected; last assertion of `test_finished_work_may_reach_a_limit_and_not_pass_it` |
| S8 use between two polls, or inside one kernel call | T3, ADVISORY | limit of a guard in the same process | stated in E; the external shutdown |
| S9 a provider that corrects a bill downwards | T3, LOW | the higher figure stays charged | conservative; an owner decision if it ever happens |

T1: defect against an approved requirement. T3: limitation that needs no change now. No T2 or T4 finding is open.

## I. Identities and workload

All thirteen identities are unchanged, among them the resource policy
`6273352fff2f627326b43bb7e9214d8b4afc078df87f3fa1eb4ab2d689df29f1` and RP11. The generated proposal and metadata report are byte for byte those of
TV-1-P2. The figures therefore stand: 33 cases; references 56 / 9,430 planned, 128 / 21,276 conservative, 256 / 42,552 with one retry; metadata
171,101,353, 154,316,112 and 25,630,993,274 bytes; 656 + 900 = 1,556 s, 120 s margin and 124 s of headroom; 389 cents at a per-second tariff;
943,851,177 bytes of storage. The implementation has another source digest, because three modules changed (section K).

## J. Regression and profiles

One process at a time on a frozen tree of 584 files; the raw digests before and after are equal, also after both profiles.

| Profile | TV-1-P2 | Now | Not run |
|---|---|---|---|
| models, 30 sequential groups | 3,113 passed | **3,205 passed, 0 failed** | the same optional module skipped, 21 network tests deselected |
| core, twice | 1,341 passed, 1,088 skipped | 1,341 passed, 1,180 skipped, both times | 21 deselected |
| data, twice | 1,564 passed, 903 skipped | 1,564 passed, 995 skipped, both times | 21 deselected |

Collected and executed ids agree in both directions without a duplicate. All 3,113 ids of TV-1-P2 are there and pass; 92 are new: 57 enforcement,
25 oracle, 10 reproductions. The 92 further skips of each lightweight profile are exactly these, which need a model library. The fourteen
demonstrations A-N end as expected and are the same after a restart; their charges in seconds and money equal those of TV-1-P2. After the
regression only this section was completed, and the tests that read documents ran again.

During development two groups of affected tests ran out of the time that they were given and proved nothing; each was run again in full. They were
slow because two groups ran side by side, not because of the correction (one module, alone: 131 s before, 132 s after).

## K. Changed files and assertions

| File | Change |
|---|---|
| `src/selfcorr/validation/technical/monitor.py` | `Observation`, `observe`; the guard uses them and asks `consumed` |
| `src/selfcorr/validation/technical/campaign_ledger.py` | one observation for each decision, `consumption_problem`, record of an overrun, cost of a machine |
| `src/selfcorr/validation/technical/runner.py` | conditions directly before loading, the guard's comparison, last bill without a policy |
| `tests/unit/test_tv_p21_reproductions.py`, `test_tv_p21_enforcement.py`, `test_tv_p21_oracle.py` | new |
| `docs/` | this report; additions to `ARCHITECTURE.md`, `TESTING_STRATEGY.md`, `TV_TRACEABILITY.md`; one sentence of `TV_1_OFFLINE_READINESS_PROPOSAL.md`; the generated `REPOSITORY_INVENTORY.md` |

**No existing test file was changed**, so no assertion, expectation or refusal of an accepted test was weakened.

## L. Limitations and deferred work

- Everything was shown with a simulated provider and random-weight models. No real clock, bill, shutdown or memory was read.
- If the approval ends at the moment an overrun is found, nothing new can be reserved. The settlement of the session then carries the overrun; if the
  process also dies first, the full reservations stay, and the next session has to read the provider before anything starts.
- An execution without a resource policy is synthetic only and keeps its earlier meaning: cumulative use is not compared during its work.
- Deferred, as instructed: later phases, TV-5, the metadata of the campaign, the choice of a provider, CUDA optimization.

## M. Admission of TV-1

Unchanged: **NOT ADMITTED**. The open items are those of `docs/TV_1_OFFLINE_READINESS_PROPOSAL.md`, first the independent closure review. The hybrid
reference remains an unqualified candidate, validation levels 2-5 remain unestablished and scientific execution remains NO-GO.

## N. Git and restrictions

Only read-only Git commands were used. HEAD and the index are as in section A; the new files are untracked. The unrelated untracked file in the
repository root was not opened, changed or packaged. Earlier archives and reports are unchanged.
