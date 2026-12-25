# TV-1-P3.1: end-to-end execution ordering and accounting correction

OFFLINE / SYNTHETIC, 2026-12-25. Awaiting independent closure review. TV-1 is NOT ADMITTED. Nothing was acquired, provisioned or paid for, and no
pretrained model was executed. The provider, the prices of the scenarios and all model weights are simulated.

## 1. Baseline

The archive of TV-1-P3 has SHA-256 `616bd6bf...ccfc2`. The working tree was identical to its 600 source files before the first change. HEAD is `28503ee`,
the accepted TV-1-P2.3; nothing is staged.

## 2. The two defects on unchanged TV-1-P3

Reproduced with the real command (`scripts/tv.py`), a new process for each step (`evidence/focused/r1_r2_on_p3.txt`).

| | What was done | Result in TV-1-P3 |
|---|---|---|
| R1 | `prepare --out`, end of the process, `run --manifest FILE --execute` | a model is loaded, then `eager-tv1-ari-1: natural-tv1-ari-1: no successful result` |
| R2 | A reports 650 cents, time and notices unknown: refused. Then B asks | the accounting holds nothing about A; B is admitted and loads a model |

32 of the 34 tests selected from the first version of the new test file fail on TV-1-P3 (`evidence/focused/tests_on_p3.txt`). The two others describe behaviour that was correct.

## 3. Causes and corrections

**R1 (T1 HIGH; IS5, IS6, IS9, IS12).** The runner went through `manifest.documents` in the order of the object. The command writes sorted keys, and the
digest rightly ignores order, so the same manifest had two schedules. No test had read a saved file back.

- `workflow.schedule` now derives the sessions from the approved plan and the dependencies of its cases. It uses no document name and no order of a file.
- A need that neither a successful result nor the schedule meets refuses the request before a session is paid for. The same is asked before each later session.
- The JSON writer, the manifest digest, the comparison with what is there now and the dependency check of the runner are unchanged.

**R2 (T1 HIGH; IS7, OL4, OL7, OL9, R1-R4).** The admission of the workflow looked at the provider before any ledger existed, and a refusal dropped the answer.

- A request with `--execute` first takes one look and writes what is known about the machine into `consumption/` of the workspace, before anything is
  decided. The same look is then judged. Unknown figures are kept as unknown.
- `CampaignLedger` reads these records at every replay into the table of reports that it already had. For each machine the higher of report and charges
  counts, never both. No launch, session, result or approval is made up for it.
- A request without `--manifest` takes the same way; before, the command looked and forgot.
- The record needs only the directory, so a damaged history knows the cost after its restoration. Without a usable place the provider is not asked, and
  the refusal says that the cost is unresolved. If writing fails, the figures stand in the refusal and nothing starts.

## 4. The serialized workflow

Three processes prepared, executed and analyzed the complete miniature: 3 sessions, 34 of 34 executed cases completed, state `complete`, no open incident.
Order, outcomes, tokens, attempts, time and money equal those of the workflow on the object in memory; only the bytes of records differ, with the length of
paths. Nine representations of the manifest (all six orders of its documents, everything reversed, compact, as written) have one digest and one schedule. A changed
manifest is refused. A process that ended between two sessions was continued with another representation, and no finished case was repeated.

## 5. Accounting across machines

All through the command; the session costs 67 cents and 300 s, 27 cents and 120 s are kept for the shutdown.

| Refused before | New machine | Result |
|---|---|---|
| 650 cents | 650 + 67 + 27 = 744 of 700 | refused, no model loaded; also in two real processes |
| 607 cents | 701 of 700 | refused |
| 606 cents | 700 of 700 | the capacity of the session fits and loading is reached. Each operation is then admitted by itself |
| 310 and 300 cents | 704 of 700 | refused |
| 310 and 296 cents; 310 and 297 | 700; 701 | fits; refused |
| 1,500 s, bill unknown | 1,920 of 1,800 s | refused |
| the same machine: 310, 310, 300, 340, 340 | - | 340 in all; its later session is charged beside nothing else |

Eight kinds of early refusal keep the cost. An unidentified or changing machine is charged to nothing, as before, and the refusal now names the figure.
`prepare`, `analyze` and `run` without `--execute` change no charge. `analyze` of an existing campaign opens a reading session, as in TV-1-P3: 160 bytes of
administrative metadata, no money, time or attempt.

## 6. Independent internal review

A separate reviewer agent with a fresh context and read-only orders traced the workflows and ran its own scripts, in two rounds. It confirmed R1 and found:

| | Finding | Class | Disposition |
|---|---|---|---|
| F1 | a cost was written into a copied workspace, which never counts; in the second round also into a part of a copy | T1 HIGH | corrected: a copy is not used; what cannot be told apart from a damaged original is recorded and named as unresolved |
| F2 | a bill that a reservation covered was lost when the process died after the commitment and another machine took over; older than TV-1-P3 | T1 MEDIUM (OL7, OL9) | corrected: the commitment that permits the release carries the figure. The field is optional, older records stay valid |
| F3 | the fixed charges of a mistyped or foreign quotation became consumption for good | T1 MEDIUM | corrected: only the acceptable quotation of the prepared manifest counts; otherwise the refusal names the charge |
| F4 | a session can fit exactly while no operation does: one load without work | T4 LOW | unchanged; session capacity and the admission of operations are separate decisions |
| F5 | `analyze` writes session records | T4 LOW | unchanged, stated in section 5 |
| F6 | a reader could take a record that was just being written for a missing one | T1 LOW | corrected |

The second round found no double charge, also with a bill that rises during operations and over a restart (684 billed, 684 charged). The texts that
answer its last finding were checked by tests, not by a third round. The reviewer is an agent of the same tool as the implementer; the closure review is still needed.

## 7. Reverted corrections

Fourteen reversions, each in a copy outside the repository, are all noticed by the end-to-end tests (`evidence/focused/reverted_corrections.txt`): three for R1,
five for R2 and its double charge, four for the review findings, one lost record and one unrequested look.

## 8. Regression

On a frozen tree of 602 files, strictly one test file after the other, each in a process of its own, then the profiles one after the other.

| Profile | TV-1-P3 | Now | Not run |
|---|---|---|---|
| models | 3,588 passed | **3,632 passed, 0 failed** | the same optional module skipped, 21 network and browser tests deselected |
| core, twice | 1,367 passed, 1,537 skipped | 1,367 passed, 1,581 skipped, both times | 21 deselected |
| data, twice | 1,590 passed, 1,352 skipped | 1,590 passed, 1,396 skipped, both times | 21 deselected |

All 3,588 test ids of TV-1-P3 are there and pass; 44 are new and need the models profile. Collected and executed ids agree in both directions without a duplicate.

**One corrected assertion.** A first run was stopped from outside for lack of memory after 19 files. One of them had failed: `test_the_same_when_the_process_ends_before_its_settlement`
in `test_tv_p22_isolation.py`. It expected that 1,001 cents, which the ledger had seen, are lost when the process ends, with the comment that nobody could write
them down. After the correction of F2 the commitment of the failed operation states them, so 1,001 instead of 11 cents stay charged. OL7 and OL9 require
that, so this one expectation was corrected; everything else in the test, also that no new work starts, is unchanged. The whole regression was then started again from zero;
the first run is not counted (`evidence/stopped_and_one_conflict/`). The digests of the tree were written after its first 15 files; no file of the
repository is newer than its start.

## 9. Preserved

The 13 accepted identities, the workload figures and the resource policy `6273352f...9df29f1` are the same. No scientific, numerical, incident or freshness rule, no
limit and no gate was changed. Managed execution needs its signatures as before. D1 (decisions of a researcher at qualification gates) is approved by
the owner and deferred; no gate was opened.

## 10. Changed files

| File | Why |
|---|---|
| `validation/technical/workflow.py` | schedule; one accounted look; refusal texts |
| `validation/technical/campaign_ledger.py` | reads the records; the commitment carries a covered report |
| `authorization/researcher.py` | writes and reads `consumption/` |
| `scripts/tv.py` | no second look without a manifest; the demonstration reads its saved manifest |
| `testing/tv_researcher_world.py`, `testing/tv_researcher_command.py` (new) | the command on a synthetic world in a process of its own |
| `tests/unit/test_tv_p31_workflow.py` (new) | 44 acceptance tests |
| `tests/unit/test_tv_p22_isolation.py` | one expectation, see section 8 |
| `docs/` | this report; ARCHITECTURE, TESTING_STRATEGY, TV_TRACEABILITY, REPOSITORY_INVENTORY and the quick start |

One accepted assertion was corrected (section 8). Historical reports are unchanged.

## 11. Limitations

- No adapter for a real provider exists. The real monitor reports no machine and no bill, so every real launch is still refused.
- A cost that nobody reports, or a request that ends before the provider is asked (for example an unreadable manifest file), is not known here.
- If a launch expires or is withdrawn while a session runs and the process then dies before settling, a report beyond the charges is only in its memory
  unless an operation committed after it. The
  same holds for a cost that rises between the request and the reservation of the session, if the process dies in that moment. Both are older than this increment.
- Whoever can write to the workspace can change it; records show what was done and prove no person.
- Everything above was shown with random weights and a simulated provider. Validation levels 2 to 5 remain unestablished.
