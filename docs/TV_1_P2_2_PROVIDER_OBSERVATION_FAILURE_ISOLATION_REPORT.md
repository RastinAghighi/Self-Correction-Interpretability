# TV-1-P2.2 Provider Observation Failure Isolation Report

2026-12-24. **OFFLINE / SYNTHETIC.** No network, download, installation, pretrained file, GPU, provider, payment, owner identity or
technical validation was used. Nothing was staged or committed. This report declares no acceptance: it asks for an independent review.
TV-1 stays **NOT ADMITTED**. TV-1-P3 has not started.

## A. Baseline and archive verification

| Check | Result |
|---|---|
| reviewed archive of TV-1-P2.1 | SHA-256 `6ed79e0f23af91868c0294670f903db9ef656f5aa764db4457783f927f3d0ccf`, matches; its internal checksums match |
| branch, HEAD | `activations`, `7c59f4f576c0ad30feab52f738018b566a18a970`, nothing staged |
| working tree against the `source/` of that archive | 584 files, all equal |
| identities before the correction | all thirteen match |

The correction starts from the uncommitted implementation of TV-1-P2.1, which is kept.

## B. R3 before the correction (T1, HIGH; R1, R2, OL4, OL7, OL9, OL10)

A session has reserved 300 s and 67 cents, nothing else is charged. The machine then reports 1,801 s and 701 cents, and `events()` raises
`TimeoutError`. Every row has a control in which `events()` answers; all controls pass on TV-1-P2.1.

| Path | Control | TV-1-P2.1, notices fail | Now, notices fail |
|---|---|---|---|
| `_session_use` | 1,801 s, 701 c | 300 s, 67 c | 1,801 s, 701 c |
| settlement of the session, read from the disk by another process | 1,801 s, 701 c | 300 s, 67 c | 1,801 s, 701 c |
| final charge of the machine | 1,801 s, 701 c | refused, nothing recorded | 1,801 s, 701 c |
| a poll that sees the overrun, then the process ends | 1,801 s, 701 c | the overrun is not noticed | 1,801 s, 701 c |
| last bill of a run without a policy (40 c, 9 reserved) | 40 c | 9 c | 40 c |

The understatement of the review, 1,501 s and 634 cents, is reproduced exactly.

## C. Cause and correction

*Cause.* `monitor.observe` asked four questions inside one exception handler. Any failure replaced all answers, the identity of the machine included.

*Correction.* Each source is asked once and by itself. One that fails is absent and becomes a named problem; the answers of the others stay. What
`read()` returns must be `Readings`, otherwise it counts as a failed source. Order, number of questions, the class `Observation` and all of its
users are unchanged. The self-review found the same pattern in two neighbouring places of the ledger, S1 and S2 in section H.

## D. Validity and attribution

- A figure counts if it is a whole number, not negative, and the machine it is about is certain. An unknown figure is never zero; a reported zero is.
- One unknown figure leaves the other one as it is.
- The identity is asked before and after the figures, also when the notices fail. If it is missing, fails or changes, nothing is charged to any
  machine. The figures stay visible in the observation, the reservation stays charged, and the next look with a certain machine finds the difference.
- Nothing is asked again because something else failed: one look asks two times for the identity, once for the figures and once for the notices.

## E. Permission and account

| Question | Decided by |
|---|---|
| May work begin or go on? | every source: one missing safeguard refuses |
| Does a figure count? | this figure and the identity of the machine |
| Is the account complete? | clock, bill and identity. The final charge therefore works without notices and is refused without a clock or a bill |

Failure of the notices at each boundary, through the real runner:

| Moment | Work | Charged |
|---|---|---|
| before the reservation | refused, no session | 500 s, 200 c: the cost of the machine so far |
| after the reservation, before loading | the loading function is not reached | 40 s, 200 c with the session |
| admission of an operation | refused, no forward | 40 s, 200 c with the session |
| poll at the third forward | no fourth forward; `resource_ceiling`; no retry, also when the notices are back | the bill of 200 or 1,001 c, and the 66 s bound of the failed operation |
| last check | the evidence is kept, no success | clock and bill |
| settlement of the session | finished work stays finished | clock and bill |
| final charge | the next session is refused | only the difference (30 s, 3 c), then nothing |

An overrun is on disk before the work is told to stop. Below the limits a report is in the memory of the process until the operation or the session is
settled; if the process ends first, the full reservations stay.

## F. Partial failures

Charge of a session that reserved 300 s and 67 cents. The result is the same for all five states of the notices: none came, one about something
else, no source, `TimeoutError`, another exception. An hour costs 100 cents, so 1,801 s are 51.

| Reported time, bill | Charged | Reported time, bill | Charged |
|---|---|---|---|
| 1,801, 701 | 1,801 s, 701 c | 0, 0 | 0 s, 0 c |
| 100, 5 | 100 s, 5 c | 0, unknown | 0 s, 67 c |
| 1,801, unknown | 1,801 s, 67 c | -1,801, 701 | 300 s, 701 c |
| unknown, 701 | 300 s, 701 c | 1,801, `"701"` or `True` | 1,801 s, 67 c |
| both unknown | 300 s, 67 c | 1,801.5, 701 | 300 s, 701 c |
| `read()` fails, or returns another object | 300 s, 67 c | | |

Work is admitted in four of the 65 combinations: 0, 0 and 100, 5, with a source of notices that answers. In these the test finishes one operation that
states one cent, so 0, 0 becomes 0 s, 1 c.

## G. Ended approval, interruption and restart

| Situation | Result | On disk | Only in memory |
|---|---|---|---|
| the approval ends during an operation | `authorization_ended`, no further forward, no new session | reservations, then the settlement, which needs no approval: clock and bill | - |
| it ends while a poll reads 1,001 cents | `resource_ceiling`, no success | the reservations; no new record can be made | the 1,001 cents |
| then the session is settled, whether the provider answers or not | | 1,001 cents | - |
| the process ends before that settlement | the 1,001 cents of the memory are lost | session 300 s and 9 c, operation 66 s and 2 c | - |
| restart without an approval, provider silent | only accounting is possible; nothing can be reserved or admitted | the same | - |
| restart without an approval, provider answers | the existing `accounting_only` session settles the old one; a repetition changes nothing | 1,001 cents | - |
| a new approval | refused while the provider is silent, and by the limit when it answers | 1,001 cents | - |
| an operation without an outcome | it failed for an unknown reason; its reservation stays | 360 s, 69 c, then with the session 1,801 s, 701 c | - |

The limitation stated in TV-1-P2.1 is confirmed and conservative: no permission, no renewed capacity, no lost reservation. It violates no approved
requirement, so nothing was changed. A late bill after *all* sessions are settled is a new record; without a valid approval `charge_allocation`
refuses it visibly, and the next approved session finds it.

Approvals were ended with the clock of the synthetic authority. No signing mechanism was added.

## H. Self-review

| Finding | Class, severity | Requirement and consequence | Disposition and test |
|---|---|---|---|
| R3 | T1, HIGH | R1, R2, OL4, OL7, OL9, OL10 | corrected; `test_r3_*`: five cases fail on TV-1-P2.1, their controls pass |
| S1 a session refused for a missing safeguard forgot clock and bill | T1, MEDIUM | R1, OL9: with 1,801 s and 701 c spent nothing was recorded, and another machine was offered the full limits | corrected in `_keep_refused`; `test_s1_*` |
| S2 the same failure while an unknown error of the work was being recorded | T1, MEDIUM | RT2, RT3: the operation stayed open without its last sign of life, a later process took an older notice for the cause and offered an automatic retry; use beyond the bound was lost | corrected in `_observe`; `test_s2_*`, `test_use_beyond_the_bound_is_kept_when_the_notices_fail`; `evidence/focused/retry_probe.txt` |
| S3 a refused session with only one figure, below the limits, records nothing | T3, LOW | an accepted test demands it; the next look at the machine finds the figure | documented; `test_a_refused_session_records_an_overrun_and_a_complete_account` |
| S4 an overrun seen when the approval ends is in memory only | T3, LOW | section G | documented and tested |
| S5 each source may wait for its own time limit | T3, ADVISORY | a poll with several silent sources takes longer than before; its time is charged (R7) and the work stops | documented; a limit for adapters of a real provider |

For S2, a recovery by another process still waits for the source as before: it can ask again, nothing is lost, and the reservation stays.
No finding of class T2 or T4 is open.

*Independent expectations.* The charges in the tests are written as numbers. The account of TV-1-P2.1, which shares no code with the ledger, agrees
in eight random histories in which the notices fail at every settlement and late bill. Seven defects were put into copies one at a time, among them the
return of each corrected place to its old form. The new tests noticed all seven (`evidence/focused/planted_defects.txt`).

## I. Identities and workload

All thirteen identities are unchanged, among them the resource policy
`6273352fff2f627326b43bb7e9214d8b4afc078df87f3fa1eb4ab2d689df29f1` and RP11. The generated proposal and metadata report are byte for byte those of
TV-1-P2.1. The figures therefore stand: 33 cases, 580 tokens, 30 operations; references 56 / 9,430 planned, 128 / 21,276 conservative, 256 / 42,552
with one retry; metadata 966,367,641 and 107,374,183 allocated, 171,101,353, 154,316,112 and 25,630,993,274 needed; 656 + 900 = 1,556 s, 120 s margin
and 124 s of headroom; 389 cents; 943,851,177 bytes of storage. The implementation has another source digest, because two modules changed.

## J. Regression and profiles

One process at a time on a frozen tree of 587 files; the raw digests before and after are equal, also after both profiles.

| Profile | TV-1-P2.1 | Now | Not run |
|---|---|---|---|
| models, 30 sequential groups | 3,205 passed | **3,340 passed, 0 failed** | the same optional module skipped, 21 network tests deselected |
| core, twice | 1,341 passed, 1,180 skipped | 1,341 passed, 1,315 skipped, both times | 21 deselected |
| data, twice | 1,564 passed, 995 skipped | 1,564 passed, 1,130 skipped, both times | 21 deselected |

Collected and executed ids agree in both directions without a duplicate. All 3,205 ids of TV-1-P2.1 are there and pass; none was renamed, removed or
newly skipped. 135 are new: 120 isolation, 15 reproductions. The 135 further skips of each lightweight profile are exactly these, which need a model
library.

After group 27 the computer ran low on memory and the run was stopped from outside. The tree was compared and was unchanged; group 28, which had been
interrupted, was repeated in full from its beginning, then 29 and 30 ran. Its first log is kept.

The fourteen demonstrations A-N end as expected and are the same after a restart. Their charges in seconds and money equal those of TV-1-P2.1; a few
recorded sizes differ by at most 5 bytes, because records contain times of varying length. After the regression only this section was completed, and
the tests that read documents ran again.

## K. Changed files and assertions

| File | Change |
|---|---|
| `src/selfcorr/validation/technical/monitor.py` | `observe` asks each source by itself |
| `src/selfcorr/validation/technical/campaign_ledger.py` | `_keep_refused` (S1) and its call in `reserve_overhead`; `_observe` (S2) |
| `tests/unit/test_tv_p22_reproductions.py`, `test_tv_p22_isolation.py` | new |
| `docs/` | this report; additions to `ARCHITECTURE.md`, `TESTING_STRATEGY.md`, `TV_TRACEABILITY.md`; one sentence of `TV_1_OFFLINE_READINESS_PROPOSAL.md`; the generated `REPOSITORY_INVENTORY.md` |

**No existing test file was changed**, so no assertion, expectation or refusal of an accepted test was weakened.

## L. Limitations

- Everything was shown with a simulated provider and random-weight models. No real clock, bill, notice, shutdown or memory was read.
- A machine that changes and changes back within one look is not noticed.
- Use between two polls is found at the next one, and a kernel cannot be interrupted; the external shutdown remains necessary.
- What was seen but not settled when a process ends is only covered by its reservations until the provider is read again (section G).
- An execution without a resource policy is synthetic only; its cumulative use is not compared during the work.

## M. Admission of TV-1

Unchanged: **NOT ADMITTED**. The open items are those of `docs/TV_1_OFFLINE_READINESS_PROPOSAL.md`, first the independent closure review. The hybrid
reference remains an unqualified candidate, validation levels 2-5 remain unestablished and scientific execution remains NO-GO.

## N. Git and restrictions

Only read-only Git commands were used. HEAD and the index are as in section A; the new files are untracked. The unrelated untracked file in the
repository root was not opened, changed or packaged. Earlier archives and reports are unchanged.
