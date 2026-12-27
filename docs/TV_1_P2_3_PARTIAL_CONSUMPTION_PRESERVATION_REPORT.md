# TV-1-P2.3 Partial Consumption Preservation Report

2026-12-24. **OFFLINE / SYNTHETIC.** No network, download, installation, pretrained file, GPU, provider, payment, owner identity or
technical validation was used. Nothing was staged or committed. This report declares no acceptance: it asks for an independent review.
TV-1 stays **NOT ADMITTED**. TV-1-P3 has not started.

## A. Baseline and archive verification

| Check | Result |
|---|---|
| reviewed archive of TV-1-P2.2 | SHA-256 `a7043d855e80b4550b2dd751c04d9c41ad15e8f3bd40799ebc6bb4dc6dd8f7fa`, matches; its internal checksums match |
| branch, HEAD | `activations`, `7c59f4f576c0ad30feab52f738018b566a18a970`, nothing staged |
| working tree against the `source/` of that archive | 587 files, all equal |
| identities before the correction | all thirteen match |

The correction starts from the uncommitted TV-1-P2.2, which is kept.

## B. R4 before the correction (T1, HIGH; OL4, OL7, OL9, R1, R3)

An hour costs 800 cents: 300 s are 67, the 120 s kept for the shutdown are 27. The limits are 1,800 s and 700 cents.

| Step | TV-1-P2.2 | Now |
|---|---|---|
| machine A reports 650 c; time and notices are unknown | session refused | session refused |
| recorded | **0 s, 0 c** | 0 s, 650 c |
| machine B asks for a session: 650 + 67 + 27 = 744 c | **admitted** | refused, `744` of at most 700 |
| the same with 1,500 s known and the bill unknown: 1,500 + 300 + 120 = 1,920 s | **admitted** | recorded 1,500 s, 334 c; refused, 1,920 of at most 1,800 |

Both hold in the same process, after a restart and for another signed document of the campaign. Through the real runner a model was loaded on machine B
with TV-1-P2.2; now the loading function is not reached.

The tests were written before the correction. On the unchanged TV-1-P2.2 21 of 24 reproductions fail and the three controls, in which both figures
are known, pass (`evidence/focused/reproductions_on_tv_1_p2_2.txt`). All 24 pass now.

## C. Cause and correction

*Cause.* `_keep_refused` recorded a refused look only if both figures were known or one of them already broke a limit. Otherwise it even took the figure
out of memory, on the assumption that the next look at the same machine would find it again. Nobody can rely on seeing that machine again.

*Correction.* `_keep_refused` is gone. One rule, `_remember`, notes a look and records every allocation whose known cost is above everything charged on it
and not recorded yet. Every decision that is based on a look now ends in it. Ledger, record format, policy, prices, limits and polling interval are
unchanged; there is no second account.

| Path | Before | Now |
|---|---|---|
| session refused, whatever the reason | complete looks and overruns only; nothing after an owner stop or without a quotation | always recorded |
| launch refused before its reservation | nothing | recorded; a look that finds no problem is kept in memory for the next decision |
| operation admitted or refused | overruns only | recorded beyond the charges |
| refusal by the signed limits, the last check | nothing | recorded |
| poll, last check of an operation | overruns only | recorded as soon as it is above the charges |
| settlement of a session | its own machine | another machine that the same look shows as well |
| settlement of an operation, recovery, final charge | recorded | unchanged |

## D. Corrected historical assertions

Three accepted expectations required the defect. Each was checked against the requirements before it was changed. Names and test ids are the same, no
test was removed or skipped, and every other assertion stands. The complete difference is `evidence/assertions/changed_assertions.diff`.

| Test | Original assertion | Why it was wrong | Now |
|---|---|---|---|
| `test_an_unknown_figure_admits_nothing_and_is_never_recorded_as_zero` (`test_tv_p21_enforcement.py`, 10 cases) | after the refusal `not ledger.overhead.gpu_seconds` | with 500 s known and the bill unknown it required that 500 s of paid time are recorded as nothing. It contradicts OL7 and its own title: the unknown bill took the known time with it | no session is outstanding; 500 s and 14 c, or 40 c, are charged |
| `test_a_refused_session_records_an_overrun_and_a_complete_account` (`test_tv_p22_isolation.py`, 2 of 3 cases) | `(0, 0)` for one figure below the limits | the review shows the consequence: 744 of 700 cents admitted. Contradicts OL4, OL9 and R3 | `(0, 200)` for the bill, `(500, 14)` for the time |
| `History.start` of `test_tv_p21_oracle.py` | the paper ignored the known figure of a refused session, and nothing was compared at that moment | the paper repeated the assumption of the ledger, so it could not find the defect | the paper covers the figure, and both are compared right after the refusal |

The defect was shown first (section B). The corrected tests, run on the source of TV-1-P2.2, fail in 23 cases: 10, 2 and 11 histories
(`evidence/focused/corrected_assertions_on_tv_1_p2_2.txt`), so a return of the defect is noticed.

TV-1-P2.2 had described this behaviour as its finding S3, class T3, because an accepted test demanded it. That was a wrong classification: the test
contradicted an approved requirement.

## E. Semantics of partial consumption

Charged after a refused session on a machine with no other charge:

| Reported | Charged | Reported | Charged |
|---|---|---|---|
| 1,500 s, bill unknown | 1,500 s, 334 c | 1,500 s and 650 c | 1,500 s, 650 c |
| 1,800 s, bill unknown | 1,800 s, 400 c | 1,500 s and 100 c | 1,500 s, 334 c |
| 1,801 s, bill unknown | 1,801 s, 401 c | both unknown | nothing |
| 650, 700 or 701 c, time unknown | 0 s and that bill | `"1500"` or -1 as time, 650 c | 0 s, 650 c |
| 0 s or 0 c, the other unknown | nothing | 1,500 s, `"650"` or -1 as bill | 1,500 s, 334 c |

- The same holds with notices, without a source of notices and with one that fails: 45 cases, each read again from the disk by another process.
- A known time has the approved price of the whole clock. Of price and bill the higher one counts, never the sum.
- "0 s" beside a bill means that no time is *charged*. The missing time stays an open problem of that look and blocks work on the machine.
- If the quotation names fixed charges, they are due once for each machine from the first certain look at it, also at a clock of zero.
- A machine whose identity is missing, fails or changes within a look is charged nothing, as before.
- A refused look creates no session, operation, attempt, retry or evidence. The record is of the existing kind `allocation`.
- Without a valid approval nothing new can be recorded. Then nothing is admitted either, and the figure is only in memory.

## F. Several machines

| History | Result |
|---|---|
| A 650 c; B asks | 744 of 700 c, refused |
| A 1,500 s; B asks | 1,920 of 1,800 s, refused |
| A 310 c, B 300 c; C asks | 704 c, refused |
| A 900 s (200 c), B 407 c; C asks | 701 c, refused, although 1,320 s would fit |
| A 1,381 s (307 c), B 100 c; C asks | 1,801 s, refused, although 501 c would fit |
| A 606 c; B asks | exactly 700 c, admitted; charged 673 c, after the settlement 636 c |
| A 607 c; B asks | 701 c, refused |
| A 200 c, B 100 c, then A 250 c, then A complete with 900 s and 260 c, then 1,500 s | 300, 350, 360, 434 c: only the differences |

## G. Reconciliation, interruption and restart

*Figures that come and go.* Ten looks at one machine (repeated, lower, one or both unknown, complete after partial, price above the bill, bill above the price)
give the highest of each figure and each cent once. The result is the same for refused sessions and for final charges, with and without a restart
after every step. A further final charge finds nothing.

| Where the process ends or a source goes | On disk afterwards |
|---|---|
| after the record of a refused session | the figure; it binds another machine and another document |
| between the reservation and the settlement of that record | the same amounts, as a reservation; the next process repeats nothing |
| before the record is written | nothing. The figure was only in memory and nothing had been admitted on it; the next look completes the account |
| all sources fail after a valid figure | the figure stays charged, nothing is admitted |
| during a session: bill above its reservation, then time unknown at the settlement | the bill, and the whole reservation of time |

*Known only in memory* are figures inside a reservation that is still open (the full reservation covers them) and those seen without a valid approval.

## H. Independent account

The paper of TV-1-P2.1 shares no code with the ledger. It was extended to twenty histories of three machines that come, go and return, with refused,
ended and settled sessions, polls, late bills and figures that are missing, malformed or lower. After each step charged time, charged money and the open
reservations are compared, and before each session the paper predicts from the remaining capacity whether it may begin. All agree, as do the 24 corrected
older histories. With the old rule of R4 put back into the ledger, 31 of these 44 histories fail (`evidence/focused/oracle_with_r4_back.txt`).

Eleven defects were put into copies one at a time: the return of R4, of each neighbouring correction, and double charges. The new tests noticed all eleven
(`evidence/focused/planted_defects.txt`).

## I. Findings

| Finding | Class, severity | Requirement and consequence | Disposition and test |
|---|---|---|---|
| R4 | T1, HIGH | OL4, OL7, OL9, R1, R3; section B | corrected; `test_r4_*` |
| S1 a launch refused before its reservation told the ledger nothing | T1, HIGH | the same: 650 c known, next machine admitted | corrected; `test_s1_*` |
| S2 nothing was kept after an owner stop or with an incomplete quotation | T1, MEDIUM | the same | corrected; `test_s2_*` |
| S3 admission and polls kept only overruns | T1, MEDIUM | if the process ended before a settlement, cost above its reservations was lost | corrected; `test_s3_*` |
| S4 another machine seen by a settlement was only in memory | T1, MEDIUM | 761 of 700 c could be admitted after a restart | corrected; `test_s4_*` |
| S5 time recorded early was charged again when the session was settled | T1, MEDIUM | OL7: 1,801 s and 401 c became 3,302 s and 735 c. It existed in TV-1-P2.2 for overruns; S3 would have made it frequent | corrected in `_session_use`; `test_s5_*` |
| S6 the refusal by the signed limits kept nothing | T1, MEDIUM | OL4, OL9 | corrected; `test_s6_*` |
| S7 the provider became silent between the two looks of a launch | T1, MEDIUM | the first look was forgotten | corrected; `test_s7_*` |
| S8 fixed charges of a machine whose clock is at zero were in memory only | T1, LOW | OL8, OL9: capacity changed after a restart. Found in the final adversarial pass; only with a quotation that names such charges | corrected; `test_the_quoted_fee_of_a_machine_that_just_started` |
| S9 polls can write records | T3, ADVISORY | at most one for each poll whose figures rose above the charges; 2,675 bytes are charged for each, 963,000 for thirty minutes of such polls. Inside the reservations nothing is written | documented; `test_polls_inside_the_reservation_write_nothing` |
| S10 an operation that uses more than its bound while a poll already recorded the time is charged too much until its session is settled | T3, ADVISORY | conservative; the bound is no longer believed and nothing is admitted | documented |

S4 and S5 of the TV-1-P2.2 report are other findings than those above. They are as they were. No finding of class T2 or T4 is open.

## J. Identities and workload

All thirteen identities are unchanged, among them the resource policy
`6273352fff2f627326b43bb7e9214d8b4afc078df87f3fa1eb4ab2d689df29f1` and RP11. The generated proposal and metadata report are byte for byte those of
TV-1-P2.2. The figures therefore stand: 33 cases, 580 tokens, 30 operations; references 56 / 9,430 planned, 128 / 21,276 conservative, 256 / 42,552
with one retry; metadata 966,367,641 and 107,374,183 allocated, 171,101,353, 154,316,112 and 25,630,993,274 needed; 656 + 900 = 1,556 s, 120 s margin
and 124 s of headroom; 389 cents; 943,851,177 bytes of storage. The implementation has another source digest, because two modules changed.

## K. Regression and profiles

One process at a time on a frozen tree of 590 files; the raw digests before and after are equal, also after both profiles.

| Profile | TV-1-P2.2 | Now | Not run |
|---|---|---|---|
| models, 31 sequential groups | 3,340 passed | **3,457 passed, 0 failed** | the same optional module skipped, 21 network tests deselected |
| core, twice | 1,341 passed, 1,315 skipped | 1,341 passed, 1,432 skipped, both times | 21 deselected |
| data, twice | 1,564 passed, 1,130 skipped | 1,564 passed, 1,247 skipped, both times | 21 deselected |

Collected and executed ids agree in both directions without a duplicate. All 3,340 ids of TV-1-P2.2 are there and pass; none was renamed, removed or
newly skipped. 117 are new: 93 histories, 24 reproductions. The 117 further skips of each lightweight profile are exactly these, which need a model
library. The changed assertions are those of section D and no others.

During group 20 the computer ran low on memory and the run was stopped from outside. The tree was compared and was unchanged; group 20 was repeated in
full from its beginning, then the others ran. Its first log is kept. Two more test files make 31 groups instead of 30; the last one ran after a first
reconciliation had reported its 42 ids as missing.

The fourteen demonstrations A-N end as expected and are the same after a restart. Their charges in seconds and money equal those of TV-1-P2.2; a few
recorded sizes differ by at most 5 bytes, because records contain times of varying length. After the regression only this section was completed, and
the tests that read documents ran again.

## L. Changed files

| File | Change |
|---|---|
| `src/selfcorr/validation/technical/campaign_ledger.py` | `_remember`, `_remember_now`, `remember_consumption`, `_unwritten`, `_reserve_or_remember` instead of `_keep_refused` and `_keep_now`; their calls; `_session_use` |
| `src/selfcorr/validation/technical/runner.py` | `_before_loading` gives its look to the ledger |
| `tests/unit/test_tv_p23_reproductions.py`, `test_tv_p23_histories.py` | new, 24 and 93 tests |
| `tests/unit/test_tv_p21_enforcement.py`, `test_tv_p21_oracle.py`, `test_tv_p22_isolation.py` | the assertions of section D |
| `docs/` | this report; additions to `ARCHITECTURE.md`, `TESTING_STRATEGY.md`, `TV_TRACEABILITY.md`; one sentence of `TV_1_OFFLINE_READINESS_PROPOSAL.md`; the generated `REPOSITORY_INVENTORY.md` |

## M. Limitations

- Everything was shown with a simulated provider and random-weight models. No real clock, bill, notice, shutdown or memory was read.
- What no source ever reported cannot be charged. A machine that is rented and never seen by a look is invisible to this ledger.
- A single wrong but valid figure that is too high stays charged; there is no way to take it back without the owner.
- A figure seen without a valid approval is lost if the process ends before the approval is renewed or a session is settled.
- Use between two polls is found at the next one; the external shutdown remains necessary.

## N. Admission of TV-1

Unchanged: **NOT ADMITTED**. The open items are those of `docs/TV_1_OFFLINE_READINESS_PROPOSAL.md`, first the independent closure review. The hybrid
reference remains an unqualified candidate, validation levels 2-5 remain unestablished and scientific execution remains NO-GO.

## O. Git and restrictions

Only read-only Git commands were used. HEAD and the index are as in section A; the new files are untracked. The unrelated untracked file in the
repository root was not opened, changed or packaged. Earlier archives and reports are unchanged.
