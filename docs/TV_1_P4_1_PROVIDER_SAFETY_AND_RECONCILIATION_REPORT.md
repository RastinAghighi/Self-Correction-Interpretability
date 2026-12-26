# TV-1-P4.1: provider observation, reconciliation and shutdown exposure

OFFLINE / SYNTHETIC. No real provider was asked, no credential was used, nothing was downloaded, built, rented or paid for, and no pretrained model ran.
Actual provider compatibility is unestablished. TV-1 is not admitted. Scientific execution remains NO-GO.

## 1. Baseline

Archive of TV-1-P4: SHA-256 `b3f2187f71d46fa6711f9e597eddf4744cdd118337c0e6f11ebbacd226fb3813`, as stated. The working tree on `activations` at `388ca55` was equal to its source
(615 files), apart from the untracked, unrelated `tatus --short`, which was not opened. The 13 accepted identities and the workload matched.

## 2. R1: a condition that the last answer showed was lost

A look asks for the Pod three times: identity, readings, identity. The last answer was used for the identity only.

| Only the third answer shows | Before | Now |
|---|---|---|
| a lock (the reported case) | armed, no problem | not armed, refused |
| no shutdown, or restart policy `ALWAYS` | armed, no problem | not armed, refused |
| not running, or interruptible | no problem | refused |
| shutdown moved a day away | no problem | refused by its exposure |
| 9 USD per hour | no problem | refused: more than quoted |
| the Pod began again, or no answer | refused, but 600 s and 300 cents were lost | refused, 600 s and 300 cents recorded |

Raw output: `evidence/r1_r2_on_p4.txt` and `evidence/r1_r2_corrected.txt`.

**Correction.** The look stays bounded at the same requests. Every answer is kept whole. `conditions()` ends the look and reports what any answer has against work; the
readings are then the worst of all answers: armed only if every answer says so, the shortest time left, the latest shutdown, the highest price. A Pod that began again is
attributed to the earlier life without a bound. No separate final check exists that could override an earlier one.

**Found by the new tests.** The first of the looks before a loading checked memory only. After the first correction it also applied the safeguards, but still not the price and the
exposure, so an unsafe price or a moved shutdown in that look alone was replaced by the next sound one. Now `campaign_ledger.unsafe` applies everything there too.

A look later than the unsafe one is believed again only in a new request, which looks at everything anew. Work that runs is stopped for good by one unsafe look.

## 3. R2: a refused statement took the bill with it

| | Before | Now |
|---|---|---|
| recorded 10; provider says 1,001 and running; `--final` | refused, 10 on disk | refused, **1,001 on disk** |
| replacement afterwards | 10 + new use | refused: 1,001 + 120 = 1,121 of 700 |

**Correction.** `reconcile` has two parts. First the valid bill, and the time for which the machine was seen running, are recorded by themselves. Then the statements on end, release and
finality are judged against what is now known. A refused one is not written in any form.

| Path that ends early | What is kept |
|---|---|
| unknown account, invalid amount, missing reference | nothing was asked and nothing valid was given |
| state or bill silent, wrong, or an unexpected error | the other one |
| provider says it runs; impossible end or release; contradiction | bill and time |
| incomplete finality | bill, time, and a valid end or release |
| the record cannot be written | the refusal names the figure as unresolved |
| process ends after the bill and before the statement | bill; a later request completes the account once |

A foreign, negative, future, malformed or stale bill is still not recorded. A higher bill replaces a lower one, and a repetition writes nothing.

**D3.** Finality rests on evidence. A bill above the one called final, or a machine seen running after its end, opens the account again; there is no waiting time.

## 4. D4: exposure to the independent shutdown

    exposure = time until the scheduled shutdown + guaranteed delay
    required: what is used until now + exposure + everything else that is outstanding <= every remaining limit on time and money

The machine is looked at as if it had run until that end. Of this time and everything reserved on it the higher counts, so a reservation inside the time is not added to it.
Its price is rounded once, with increments, minimum and fixed charges. Other machines, stopped disks and the volume count with what they will have cost by then. Phase, campaign and signed
limits are compared; retry money does not help. It is a condition: nothing of it is recorded or charged.

It is checked at admission, at the reservation, directly before the loading, and at every poll. A moved shutdown, a higher tariff or a late bill of another machine therefore ends work.

| Case (1,800 s, 700 cents, 800 cents per hour) | Arithmetic | Result |
|---|---|---|
| shutdown 1,680 s after the start, delay 120 s | 1,800 s, 400 cents | admitted |
| 1,681 s | 1,801 s | refused |
| 24 h | 86,520 s | refused |
| delay 60 s: 1,740 s / 1,741 s | 1,800 / 1,801 s | admitted / refused |
| fixed charges 300 / 301 | 400 + 300 / 301 | admitted / refused: money binds first |
| minimum charge of 1,350 s / 1,355 s, counted as a further charge | 400 + 300 / 302 | admitted / refused |
| bill of an earlier machine 580 / 581, new one 420 + 120 s | 580 / 581 + 120 | admitted / refused |
| earlier machine 1,260 / 1,261 s, new one 540 s | 1,800 / 1,801 s | admitted / refused |
| unseen machine until 1,120 s, volume in its second hour, new one 680 s, fixed 297 / 298 | 249 + 2 + 152 + 297 / 298 | admitted / refused |

**Limit of the condition.** After the shutdown the disk of the stopped Pod and the volume go on costing until a person releases them. They are counted to the end of the exposure and
then as time passes, because nobody can bound when a person acts.

## 5. The complete approved smoke

33 cases, 30 operations, 3 sessions. The walkthrough runs every session and operation for ALL of its conservative time through the production ledger and guard
(`test_the_whole_smoke_fits_by_four_seconds`).

| | Seconds | Kind |
|---|---|---|
| three sessions of 300 s | 900 | reserved; elapses in the worst case |
| 30 operations | 656 | reserved; elapses in the worst case |
| **work** | **1,556** | |
| kept before the shutdown to publish | 120 | existing check, additional time |
| **latest necessary shutdown** | **1,676** | allowed: 1,680 |
| guaranteed delay of the shutdown | 120 | elapses only if the process does not end by itself |
| **total** | **1,796** | allowed: 1,800 |

The 120 s that the phase keeps for the shutdown are the same 120 s as the delay and are not added again. Session reservations overlap the machine time and are not added to it.

**It fits, with 4 s to spare.** If the first session begins 4 s after the start of the Pod the complete worst case passes; with 5 s the last operation is refused. Before D4 this was 124 s.
This does not refuse a slower start: each operation is admitted by what is really left, and regular operations are planned with 563 s instead of 656 s. But completion is then no
longer guaranteed, and an incomplete run stops safely.

**Smallest decision, only if completion must be guaranteed with a slower start of `s` seconds:** `s - 4` more seconds for TV-1, or a guaranteed delay that is shorter by as much. No
safeguard was relaxed. Money does not bind: 1,800 s cost 400 of 700 cents.

## 6. End-to-end verification

All by the researcher's command with a saved manifest and a real workspace; every request starts from the files only.

| Scenario | Test (`test_tv_p41_*`) |
|---|---|
| 15 defects in the 1st, 2nd or 3rd answer: refused, cost kept | `safety::whichever_answer` (45) |
| 8 defects at the answers between the request and the loading | `safety::no_answer_on_the_way` |
| 9 defects while work runs, each answer; stays stopped | `safety::running_work_stops` (27) |
| a lock while the model generates; the next process finds the incident | `safety::ends_a_real_operation` |
| a Pod that began again: 134 and 23 cents, each once | `safety::both_lives_once` |
| 10 to 1,001 cents, in one process and in separate ones | `reconciliation::1001_cents`, `reconciliation::processes_of_their_own` |
| ten refused statements, then a replacement | `reconciliation::no_refusal_loses` |
| end of the process between bill and statement | `reconciliation::between_the_bill` |
| random histories against the independent oracle | accepted `p4_accounting`, unchanged |

54 defects were planted in copies of the source: the 34 of TV-1-P4 and 20 that each take back a part of this correction. Every one is noticed (`evidence/planted_defects`). One, a missing start read as zero, was first not noticed because
the judgement of the whole look hid it; a direct test was added.

## 7. Self-review

| Finding | Class | Severity | Requirement | Disposition |
|---|---|---|---|---|
| the last answer of a look was used for the identity only | T1 | high | PM11, PM14, PM15 | corrected |
| a changed or missing last identity lost valid cost | T1 | high | PM17 | corrected |
| the first look before the loading left price and exposure to the next one | T1 | high | PM10, PM14 | corrected; found by the new tests |
| refused statements lost bills | T1 | high | PM7-PM9, PM17, PI8 | corrected |
| an unexpected error of one source ended the account before the other was recorded | T1 | medium | PM17 | corrected |
| a removed shutdown went on bounding the cost of a machine that `reconcile` saw running | T1 | medium | PM14, PM17 | corrected |
| a final account ignored later evidence | T1 | medium | D3 | corrected |
| the exposure was shown and not enforced | T1 | high | D4 | corrected |
| completion of the worst case needs a start within 4 s | T2 | medium | D4 | safe refusal; section 5 |
| costs after the shutdown until a person releases | T3 | low | D4 | documented; section 4 |
| the bill is asked for once a minute, so a jump is seen up to 60 s later | T3 | low | PM11 | accepted in TV-1-P4; the calculated price counts meanwhile |

## 8. Changed expectations of accepted tests

No test was removed or weakened. Accepted tests simulated a shutdown 24 h away; D4 refuses exactly that. The unchanged tests of TV-1-P4 on the new source are in `evidence/old_tests_on_new_source.txt`.

| Where | Original assumption | Now | What it still protects |
|---|---|---|---|
| `tv_runpod_world.rent`, helpers `on` | shutdown one day after the start | 1,680 s after the start | every other property, unchanged |
| replacement by bill: 606, 607, 650 (ids `[606-loading]`, `[607-701]`, `[650-744]`) | a replacement needs 300 + 120 s in 67 + 27 cents | 580, 581, 650 (`[580-loading]`, `[581-701]`, `[650-770]`): 540 s, 120 cents | the earlier bill binds to the cent |
| replacement by time: 1,380, 1,381, 1,500 (ids `[1380-loading]`, `[1381-1801]`, `[1500-1920]`) | 300 + 120 s | 1,260, 1,261, 1,500 (`[1260-loading]`, `[1261-1801]`, `[1500-2040]`): 420 + 120 s | the earlier time binds to the second |
| `nobody_ended`, `armed_shutdown_bounds`, `restarted_pod`, `volume_costs_once`, two reconciliation tests | as above | explicit shutdown; sums with 120 instead of 94 cents or 540 instead of 420 s | the same rule at the new boundary |

So six parametrized ids are replaced by six; every other accepted id exists.

## 9. Regression

On a frozen tree of 618 files, 2026-12-26 02:08 to 03:56 UTC, strictly one test file after the other, each in a process of its own, then the lightweight profiles one after the
other. Nothing else that this work started ran at the same time.

| Profile | TV-1-P4 | Now | Not run |
|---|---|---|---|
| models, 179 files | 3,772 passed | **3,920 passed, 0 failed** | the same optional module skipped, 21 network and browser tests deselected |
| core, twice | 1,411 passed, 1,677 skipped | 1,462 passed, 1,774 skipped, both times | 21 deselected |
| data, twice | 1,634 passed, 1,492 skipped | 1,685 passed, 1,589 skipped, both times | 21 deselected |

3,766 of the 3,772 accepted ids are there and pass; the other six are those of section 8. Of the 154 new ids, 148 are in the two new files and six replace those. Collected and executed ids
agree in both directions without a duplicate. No other accepted lightweight result changed. The digests of the tree before and after are equal. Six files end with exit code 5 because all
their tests are deselected or skipped.

**Two interruptions** (`evidence/regression/interruptions.txt`). The computer ran low on memory and the run was stopped from outside after 15 finished files; the unfinished
file, `test_tv_p4_workflow.py`, was repeated completely and the run went on in slices. Later both data runs were ended by a time limit that the assistant had set too low;
they were discarded and repeated completely. No test had failed before either interruption. After the run only this section was written.

## 10. Identities

All 13 accepted identities and the workload are unchanged: 33 cases, 580 sampled tokens, campaign references 28,179 forwards over 76,880,787 tokens, resource policy `6273352f`, ceilings
1,800 s and 7.00 USD. **New:** the execution policy `ProviderAccounting` is now `tv-provider-accounting/2`, because it states the exposure rule. A manifest prepared under version 1 has to be
prepared again; no real one exists.

## 11. Decisions

| | Decision | State |
|---|---|---|
| D1 | a defensible bound of the delay | kept: a typical figure is refused; the bound itself is missing |
| D2 | 10 USD for shared infrastructure inside the 150 USD | recorded, **not implemented**: next resource policy. Storage still counts against TV-1 |
| D3 | finality by evidence | implemented |
| D4 | exposure inside every remaining limit | implemented |
| D5 | authenticated access | not authorized; the binding stays `null` and `--pod` is refused |

Still to be verified externally: the form of real answers, a written bound of the shutdown delay, real bills, image, CUDA build and driver, and the network volume.

## 12. Files and Git

| | Files |
|---|---|
| source | `monitor.py`, `provider.py`, `resources.py`, `campaign_ledger.py`, `runner.py`, `workflow.py` (all in `validation/technical/`), `authorization/liabilities.py`, `authorization/researcher.py`, `testing/tv_runpod_world.py` |
| new tests | `tests/unit/test_tv_p41_safety.py` (113), `tests/unit/test_tv_p41_reconciliation.py` (35) |
| changed tests | `tests/unit/test_tv_p4_accounting.py`, `test_tv_p4_reconciliation.py`, `test_tv_p4_workflow.py`; section 8 |
| documents | this report; architecture, testing strategy, quick start, traceability, Runpod plan, inventory |

The exact list is `changes/changed_files.tsv`.

Branch `activations`, HEAD `388ca55`, nothing staged. The assistant made no Git write. The report of TV-1-P4 and its archive are unchanged.
