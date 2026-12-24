# TV-I2.2.1 Execution Integrity Corrections Report

2026-12-23. **OFFLINE / SYNTHETIC.** No network, download, pretrained file, GPU, provider, payment, owner identity or
scientific execution was used. Base: branch `activations`, commit `48e1213`, with the uncommitted work up to TV-I2.2. Nothing was
staged or committed. This report declares no acceptance.

## A. Executive summary

The independent review of TV-I2.2 found six defects or gaps (R1-R6) and asked for two reporting corrections (A1, A2). All six were
reproduced first and are corrected in the technical runner, its ledger, its guard and its result store. No scientific,
numerical, resource or architectural decision changed.

| ID | Type, severity | Requirement | Before | Correction | Tests | Residual limitation | Status, recommendation |
|---|---|---|---|---|---|---|---|
| R1 | T1 CRITICAL | RCX11, RCX13, RCX17 | a poll ignored a lost shutdown; a forward started at the exact limit; an overrun of the last forward was a success | every poll asks all that admission requires; a forward starts only if it fits; one more check before success | `test_tv_i221_safeguards` | a running kernel is not interrupted; the external shutdown does that | implemented, provider simulated; close |
| R2 | T2 CRITICAL | RCX9, IR1-IR22 | a file with the public attempt ids completed an open operation, without any forward | the executing session commits to the exact result in the owner's ledger before it is published | `test_tv_i221_recovery`, `test_tv_i221_ledger` | trust in the owner's directory | implemented and exercised offline; close |
| R3 | T1 HIGH | RE18, RE21, RC3-RC6 | a replaced tensor with adjusted metadata was reused; any settled result established a realized sequence | a completion record per finished prefix; realized facts equal the committed facts of their own generation | both | as R2 | implemented and exercised offline; close |
| R4 | T1 HIGH | RT2, RT3 | a notice hours later made an unknown failure retryable | a notice names allocation and session and lies in the approved time of the operation | `test_tv_i221_ledger` | no real provider sends such notices yet | implemented, provider simulated; close |
| R5 | T1 HIGH | RCX9, RT7 | a second recovery failed for ever | an existing observation is verified and reused | both | - | implemented and exercised offline; close |
| R6 | T1 MEDIUM | RCX16 | the size of a result was guessed | the size is computed from the canonical bytes as a proven bound | `test_tv_i221_recovery` | G6: no bound for the metadata of a whole campaign | implemented and exercised offline; close |
| A1 | reporting | - | overlapping test processes were not described | section K | - | - | clarified |
| A2 | verification | - | - | frozen, sequential run, reconciled both ways | section K | - | done |

## B. Initial state

The working tree was compared with the package of TV-I2.2 (SHA-256 `2106e64e...a964`, verified): source and tests were identical. A copy of
that state is the baseline of every comparison here. The nine frozen identities and the workload figures were recomputed.

## C. Reproduction

`evidence/baseline` holds one executable file. Every assertion in it states the defective behavior; all 12 passed on the
unchanged TV-I2.2 source. Against the corrected source, the nine about R1-R5 fail.

| Finding | Reproduction | Kind | Root cause |
|---|---|---|---|
| R1 | the shutdown disarms after 10 s and the poll permits; `during()` at exactly 100 of 100 s permits; the last forward takes 10,000 s and the case is successful; the same time disappears from the accounts of a stopped operation | executed | `_ask` skipped absent values; `>` instead of `>=`; no check after the last forward; a failure stated no use beyond its reservation |
| R2 | an invented `result.json` with correct ids: "continued from its durable result", 0 GPU seconds charged | executed | the directory of results was believed |
| R3 | tensors and their JSON replaced together: accepted. Result of another question as `established_by`: admitted | executed | records proved only themselves; membership in a set of digests |
| R4 | a notice six hours after the crash: `failed: hardware_fault`, "automatic retry" | executed | the interval ended at the time of recovery |
| R5 | crash between observation and settlement, recovery in another session: `StoreIntegrityError`, the operation stays open | executed | the observation contained the observing session and was made anew |
| R6 | 300 settlement entries: estimate 8,058, actual 87,842 bytes. Real results: 41,584 charged for 19,924 | executed on the formula and on real results | `2 * len(str(content))` before the last fields existed |

The three R6 checks describe the old formula, so they have no "after". The corrected path is measured in section F.

## D. Trusted boundary and order

The trusted boundary is unchanged: the owner's accounting directory. Results and tensors lie outside it and may be replaced.

```text
reserve -> guarded work -> guard once more -> stage exact bytes -> COMMIT in the ledger -> publish (link) -> settle
```

- **Commitment** (`technical/<execution>/commit-NNNNNN.json`, `tv-commitment/1`). It names campaign, execution, session, execution document, digest
  of the reservation, SHA-256 and length of the result, every tensor file, state, failure, use and references of every ordered
  attempt, and per completed sequence: exact ids by digest, length, end, storage boundaries, events and capture.
- **No circle.** The result does not contain its digest or its commitment. The commitment contains the digest of the result, the
  settlement that of the commitment. Nothing changes after the commitment.
- **Who can commit.** Only the session that holds the reservation. Recovery and discovery cannot.
- **Who checks.** Settlement, recovery, reload of the ledger, dependencies, `establish`, calibration and realized facts. All ask the ledger first, then
  compare the files with it.
- **Reference completion** (`reference-<identity>.json`, `tv-reference/1`). One record per finished prefix forward. That is the smallest reusable
  unit; no record exists per coordinate or layer. It is checked against the unit that was charged: same input, configuration,
  method, position and length.
- **Earlier records.** A settlement of TV-I2.2 has no commitment. It keeps its charge, its units are not repeated, and it is
  evidence of nothing further. `report()` counts these.

## E. Interruption, recovery and retry

| The process ends | Durable | Recovery without a forward | Charge | Automatic retry |
|---|---|---|---|---|
| after the reservation, during work | reservation; finished prefixes | failed; finished prefixes stay usable | whole reservation | only with an applicable notice |
| after staging, before the commitment | also a file without meaning | failed, the file is not used | whole reservation | none, even with a notice: an outcome existed and nobody can say which |
| after the commitment | exact outcome | publication and settlement are completed | committed use | as committed: none |
| after publication | the same | settlement is completed | committed use | none |
| after the observation of an interruption | observation | the same observation settles | whole reservation | as observed |
| after settlement | everything | nothing to do | unchanged | as settled |
| committed result missing or altered | commitment | refused; the operation stays open | whole reservation | none |

- **Applicable notice:** right allocation, the session named (`<execution>/<session>`), after the reservation, not before the last
  known progress, not after the approved seconds of the operation. Two kinds, or one event id with two contents, explain nothing.
  One event may name several sessions.
- **Never retryable:** everything the execution itself established (it is committed), out of memory, an owner stop, unknown causes.
- `InfrastructureEvent` gained the optional fields `allocation_id` and `affected`. A notice without them is readable and explains nothing.

## F. Bytes

The size of a result is part of the result. The runner serializes the complete result, commitment, settlement and event once with
999,999,999,999,999,999 for every number that depends on a size. A real number has at most as many digits, the rest is identical, and
canonical JSON has no other freedom. So the real bytes are at most these. Larger amounts are refused.

| Quantity | Status |
|---|---|
| growth of store, payloads and references; records in the ledger so far | exact, measured |
| result, commitment, settlement with event | proven bound |
| staged and published result | one file with two names, counted once |
| dense, retained, temporary, cumulative | separate as before, never added up |
| metadata of future work; 10 GiB | planning allowance, **no bound** (G6) |

If the total exceeds the reservation, the result is not published as success. The operation fails as `resource_ceiling`, the tensors stay, and
nothing is refunded. Direct count of all files, natural case and its references: growth never exceeded the charge, and the charge was
less than 200 bytes per record above it. New bookkeeping for these two operations: 2 commitments (6,275 bytes) and 15 completions
(16,740 bytes). This is implementation metadata. It adds no sequence, token or forward.

## G. Combined scenarios

| Scenario | Outcome |
|---|---|
| 1 safeguard lost after a prefix | operation `resource_ceiling`, one forward ran, prefix reusable, all units charged, no retry |
| 2 fabricated result, open reservation | not used, whole reservation, no retry, also with a notice |
| 3 committed, settlement interrupted | completed without a forward, committed use |
| 4 reference replaced with its metadata | refused, no forward |
| 5 result of another operation as source | not admitted |
| 6 crash after the observation | same bytes of the observation, one settlement |
| 7 other session, unrelated later notice | `runtime_exception`, no retry |
| 8 numerical finding and a hardware event | the finding is completed and blocks, no retry |
| 9 result grows in the finalization | `resource_ceiling`, evidence kept, no refund |
| 10 repeated recovery, reserve used up | one charge each, then refused |

## H. Internal review

The review traced each durable transition, each reader of untrusted files and each direct construction. Findings beyond R1-R6:

| Finding | Class | Evidence | Disposition |
|---|---|---|---|
| time beyond the reservation was lost when an operation was stopped | T1 HIGH | reproduced (R1d) | corrected: charged, and the overrun blocks further work |
| a failure without a commitment could state less than its reservation | T1 MEDIUM | inspection of the new code | corrected: only committed outcomes release anything |
| a known overrun was forgotten if the process ended before settlement | T1 LOW | inspection, then a test | corrected: it is part of the observation |
| an uncommitted outcome plus a notice would have allowed a repetition | T2 MEDIUM | inspection | resolved conservatively: no automatic retry |
| the allocation could change under a running operation | T2 LOW | inspection | the guard stops |
| files of `sessions/`, `incidents/` and `comparisons/` are charged to no unit | T4 LOW | inspection; as in TV-I2.2, a few kB | future work, with G6 |
| no source reports a notice, an allocation identity or a bill | known | - | needs a real provider; the production identity still refuses |

No T3 decision arose. **Future work (optional):** charge the files above; keep the last poll of a crashed process as evidence.

## I. Identities and workload

All nine frozen identities, the two campaign identities and RP11 are unchanged (`evidence/identities.json`, `evidence/workload.json`; the workload file equals
that of TV-I2.2). Regular 3,404 forwards / 11,106,863 tokens; conservative 28,179 / 76,880,787; with retries 56,358 / 153,761,574;
generated 212,165 and 312,165 with retries. New are record formats, not policies. No versioned successor of an identity was needed.

## J. Scientific regression

Two natural questions with isolated and complete references in FP32 and BF16 give the same tokens, comparisons, coverage and blockers as
TV-I2.2 (`evidence/precision.json`). FP32 is green. BF16 has investigations for one question. They still block, are recorded as an incident and are not
explained away. This says nothing about the subject model. The miniature oracle and all tests of alignment, feeds, BOS and
EOS, processed length, coordinates, suffix and isolation are unchanged.

## K. Regression

**A1, about TV-I2.2.** Its 21 groups ran one after another. Two focused test runs and one collection ran beside parts of that sequence, which its report
did not say clearly. The groups did not overlap each other; the auxiliary processes shared the machine with them.

**A2, this increment.** The tree was frozen (501 files; digest of the list `9f671e8b...7b760365`), collected once, and run in 21 sequential
groups with a memory watchdog and blocked network. **2,889 passed, 0 failed, 1 optional module skipped, 21 deselected.** The digest was the same
afterwards. Collected and executed node ids agree in both directions, without duplicates.

- *Interruption.* The background job was stopped from outside during group 13, because the system was low on memory. Groups 1-12 were complete. The
  tree was unchanged and no test process was left. The partial log of group 13 is kept, the whole group was run again, and groups 14-21 followed in the
  order 14, 15, 16, 17, 18, 21, 19, 20. So the accepted run has two parts on one frozen tree. No group failed or was repeated for another reason.
- *Concurrency.* No other pytest or collection process ran beside a group. Small file work for the package (copying logs and tools outside
  the repository) ran beside the first groups.
- *Against the 2,675 passed tests of TV-I2.2:* 2,673 have the same id and pass. Two were renamed or parametrized (section M) and are three now. 213
  are new: 55 safeguards, 95 ledger, 63 recovery. 2,673 + 3 + 213 = 2,889.
- *Afterwards* only this report changed. The tests that read documents ran again (`evidence/runs/final`).

During development, focused tests ran in up to six parallel processes. Those runs are no part of the accepted result.

## L. Changed files

| File | Change |
|---|---|
| `validation/technical/monitor.py` | R1; scope of a notice |
| `validation/technical/campaign_ledger.py` | commitments, completions, realized facts, attribution, observation |
| `validation/technical/results.py` | staging, publication of committed bytes, payload check, references through the ledger |
| `validation/technical/runner.py` | order of an operation, sizes, facts of a sequence, recovery |
| `validation/technical/work.py` | `source_of`: which case a reference recomputes |
| `testing/tv_execution_world.py` | allocation, sessions and scoped notices of the simulated provider; crash helper |
| `tests/unit/test_tv_i221_*.py` | three new files |
| three files `tests/unit/test_tv_i22_*.py` | section M |
| documents | this report, traceability, architecture, testing strategy, inventory |

The inventory is generated. The entry of the unrelated file `tatus --short` was taken out again, as in earlier increments. The scan of the
repository script and the hygiene tests read every file Git would carry, that one included; it was not changed or packaged.

No file of Stage 6 changed.

## M. Changed expectations of existing tests

| Test | Change | Why |
|---|---|---|
| `test_tv_i22_campaign_ledger`: helper `Session.done` and the overrun test | commit before settling | R2: no outcome without a commitment |
| `test_a_durable_result_is_a_continuation...`, now `test_a_committed_result_is_a_continuation...` | the outcome is committed; a caller can no longer hand over a partial one, and a committed failure is not retried | R2, R4 |
| `test_a_process_that_ends_inside_the_ledger...` | settles through `interrupted` | settling without a commitment is refused |
| `test_realized_facts_need_a_settled_durable_result` | the source commits to its facts | R3 |
| `test_a_failed_publication...`, `test_a_partial_calibration...` | signatures and seam of the stand-ins | same assertions |
| `test_tensors_of_a_killed_process...` | a real crash and retry instead of direct calls with invented attempts | R3 refuses invented attempts |
| `test_a_result_copied_from_another_operation...` | the copy is ignored and the operation settles conservatively; before, recovery stopped | R2 |
| `test_stops_and_failures...` | the time limit is reached by less than one step, not by 10,000 s | such an overrun now blocks the campaign, which has its own test |
| `test_a_failed_reference_is_not_stored...` | counts completions in the ledger | R3 |

No threshold, comparison or scientific expectation changed.

## N. Traceability and limitations

`docs/TV_TRACEABILITY.md`, section 7. Status by category: **implemented and exercised offline:** R2, R3, R5, R6; **implemented, needs a real
provider:** R1, R4; **partially established:** RCX16 (G6); **deferred:** everything of TV-I2.3.

Remaining: whoever can write the owner's directory can forge a commitment; a forward that hangs is ended only by the external shutdown;
the floors of speed that decide whether a forward fits are owner limits, not measurements.

## O. Package

`tv_i2_2_1_review_package.zip` with source, previous versions, the difference against TV-I2.2, evidence, logs and tools. Its `README.md` gives the commands
for a clean extraction.

## P. Restrictions and readiness

All restrictions held. No Git state was written; the unrelated file and earlier packages were not touched. Pretrained execution
remains unauthorized. The hybrid reference remains an unqualified candidate. Validation levels 2-5 remain unestablished. Scientific
execution remains NO-GO. TV-I2.3 has not started. **Decisions for the owner now:** none.
