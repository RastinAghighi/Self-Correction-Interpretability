# GD-I2.1: evidence integrity, Batch reconciliation and independent release validation

Baseline `6116b84` on `activations`, with the uncommitted GD-I2 changes kept. Date 2026-12-28. This report holds no text of a dataset.

> OFFLINE, CPU, SYNTHETIC EVIDENCE. No provider, model, accelerator or credential was used. Scientific execution remains NO-GO; no verifier, threshold or capacity is admitted.

## 1. Result

1. **The four findings are confirmed, corrected and covered by permanent tests.** The reproductions show seven defective cases on GD-I2 and none now (section 2).
2. **The architecture, the active inventory, the 138 conditions and the refinement of D-172 are unchanged.** So are all seven unresolved processing permissions and every refusal of genuine work.
3. **An independent review of the corrected state found no further T1 defect.** Its two T2 findings and two of the smaller ones were corrected and checked again; the rest is documented (section 5).
4. **No accepted test or assertion was changed.**

## 2. Before and after

| Case | GD-I2 | GD-I2.1 |
|---|---|---|
| R1: contradicting answer after grouping, then release | released, 2 retained | refused; after `resolve` and `group` 0 retained |
| R1: stored raw answer changed, `resolve` repeated | returned as verified | refused |
| R2: only request entry deleted, permission refused | 1 transport call | refused, 0 transport calls |
| R3: second `custom_id` in a line | answer given to the other request | kept as malformed, no request answered |
| R4 A: protected overlength called local | loaded | refused |
| R4 B: `not_processed: open for small` in a release | loaded | refused |
| R4 C: unresolved relationship called `verified` | loaded | refused |

## 3. Corrections

**R1, stale evidence (T1; D-364).** The sealed verdicts name a digest of what the evidence says about the comparisons of the run. It is derived again, after every relevant stored answer, request, task, manifest and batch was checked,
before finished verdicts are reused, before `group`, `blockers`, `verify` and `release`, and once more at the publication, while nobody else can write to the evidence. The state keeps where the evidence is, so other processes find
a change too. Equal answers, costs, the order of imports, other campaigns and other comparisons change nothing. Published releases are never modified.

**R2, request manifests (T1; D-365).** Before a submission, the file, the manifest, the request entries and the tasks have to describe the same requests one to one. Each line is rendered again from the texts of the run. Both endpoints
need a permission on that day. The entries are compared again inside the transaction that claims the manifest, and the checked bytes are the sent bytes. A refusal before the claim leaves the manifest `prepared`; a lost, unusable or
unstorable confirmation leaves it `submitting` and needs a reconciliation.

**R3, identity of answers (T1; D-365).** Lines are read strictly: UTF-8, no field twice at any depth, no constants outside JSON. A line that fails belongs to no request. It is kept byte for byte, counted as
`lines_without_a_request`, decides nothing and uses no attempt; its neighbors are imported. An answer with an error beside it, another role, a tool call or another interface is malformed.

**R4, release validation (T1; D-366).** The scope of a gap follows from channel, reason and protection, and has to be named by every record of an identical task. The outcome and the reason of an open pair follow from its attempts,
which have to reach the end of the chain that the manifest names. The verdict of a record equals the one in the list. Too many open pairs count as a failure of the verifier here too. The seal of every stage has to be named. Rows have one canonical form.
Short documents of the DataTrove channel remain a restriction of that channel, and pairs of two protected questions remain deferred.

**What files can show.** A release is refused if its content contradicts its labels. An omission that was made everywhere, an invented attempt with a fitting verdict, or attempts that a verifier without a usable answer still had, can only be
found against the sealed run and its evidence. Digests that fit each other do not prove who made a release.

## 4. Requirements concerned

| Finding | Conditions of GD-I2 | Tests |
|---|---|---|
| R1 | VE5, VE18, VE19, BA12, BA13, GR4, GR16, GR18, GR21, GR22, GR24, GR27, GR28 | section R1 of `tests/unit/test_gd_i21_corrections.py` |
| R2 | VE12, VE16, VE19, BA7, BA8, BA10, BA11, GR5, GR22 | section R2 |
| R3 | VE5, VE19, VE20, BA11, BA12 | section R3 |
| R4 | SR6, SR14, SR20, VE14, GR14 to GR18, GR25, GR27, GR29 | section R4 |

The other conditions are not affected. Their status in the report of GD-I2 holds.

## 5. Inspection and independent review

Found by the secondary inspection and corrected (all T1 or T2 of the same classes): an import into damaged entries, a repeated import that covered a loss, lost entries written over an existing manifest, an evidence database
created anew when it was missing, gaps named by only one of several identical records, an earlier use of a known record listed as unmatched, and repeated fields in the files of a release.

| # | Class | Finding of the reviewer | Result |
|---|---|---|---|
| F1 | T2 | rows of verdicts or groups changed in the run database were not noticed by a process that had checked them before | corrected: read again at every reuse and before a release |
| F2 | T2 | the long check of the evidence ran while other processes were kept from writing; their error was not readable | corrected: checked before, repeated under the lock only if somebody wrote; readable refusal |
| F3 | T3 | an answer stored for a verifier after the deciding one asks for a new resolution although the outcome stays the same | documented; conservative and always continuable |
| F4 | T3 | attempts that were still possible cannot be seen from the files | documented (section 3) |
| F5 | T3 | a release without the seals of its stages was accepted | corrected |
| F6 | T3 | a caller that passes incomplete lines can complete an interrupted import | documented; the command always reads the complete results |
| F7 | T3 | the permission was that of the day of the first question | corrected |
| F8 | T3 | the contract gained required fields without a new version | documented: synthetic releases of GD-I2 do not load any more, genuine ones do not exist |
| F9 | T4 | a record without a question text would make every release fail | cannot reach the active inventory (`missing_question` is excluded before); a failure would be a refusal |

The first recheck closed F1, F2, F5 and F7 and named two smaller points (T3), which were corrected too: `group` and `blockers` did not read all stages they rest on, and two writes gave an unreadable error while
the evidence was held. Every step now reads all stages below it again. A second and a third recheck of these last changes found nothing. After the last one only the test of an inflated number of required pairs was added; no source changed.

**Planted defects:** 144 of 144 are found. 62 come unchanged from GD-I2, one of GD-I2 was aimed at the code that replaced its target, and one of GD-I2 was dropped because its code no longer exists; the other 81 target the four findings and the points
of the reviewer. In earlier rounds one defect (required relationships not counted) was missed, because another check refused the same forgery first. A release that names too many required pairs is now a test of its own.

## 6. Verification

Run on one frozen source state, in this order; inside a step up to three test files at the same time, each in its own process.

| Step | Result |
|---|---|
| 1. GD-I2 (249) and GD-I2.1 (167) tests | 416 passed |
| 2. GD-I1, GD-P1, GD-P2.1, relationships, releases, authorization, provenance, integrity (30 files) | 778 passed |
| 3. Hygiene, commands, configuration, documents | 124 passed |
| 4. Demonstration in separate processes | 109 steps, 19 of 19 checks true; its two tests passed |
| 5. Scale, synthetic | 1,986 records in 9 s; 8,929 records in 42 s, 367 MB peak |
| 6. Core and data environments | 117 and 147 passed; files that need numpy or torch are skipped there, as before |
| Reproductions | 7 defects on GD-I2, 0 now |

**Reconciliation by test id** for the 47 files: 1,153 in GD-I2, 1,320 now, all executed and passed, none missing; the 167 new ones are one new file. All test files of GD-I2 are byte-identical.

**Runs that do not count:** the first regression failed at once because the runner had not created its temporary folder. The next one found a real side effect of the last correction (a run with other settings was refused with a less useful reason);
the order of the checks was corrected and everything was repeated. One round was ended by the computer for low memory and was repeated with fewer processes.

**No regression over all five profiles was made.** The changed code is used only by the V0 package, its command and its test tools, all of which were tested; no shared module, dependency or workflow changed.

**Preserved:** implementation identity of the characterization `0bf8697077320e27...`, dataset registry `9e541ff7005895fd...`, GD-P2.1, GD-P3, TV-1-P7.1 and the private manifests. No Git write was made.

## 7. Remaining limitations

* Everything open in sections 12 and 13 of the report of GD-I2 stays open: permissions, BGE-M3, qualification, the limit for a systematic failure, block sizes, full-scale time and memory.
* The check of the evidence reads all relevant answers each time. It was measured only for some thousand comparisons (about 1 ms each); a full run may need many minutes per step. If somebody writes during the check before a publication, it is repeated while others wait.
* Somebody who deletes answers *and* the entry of their batch leaves no trace in the evidence. The sealed verdicts still refuse; a new resolution would not know of the loss.
* Whoever can rewrite a state, its seals and its evidence can forge all of them.
