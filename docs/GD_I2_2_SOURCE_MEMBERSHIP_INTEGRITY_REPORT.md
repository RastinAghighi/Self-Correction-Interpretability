# GD-I2.2: source memberships at the boundary of external processing

Baseline `6116b84` on `activations`, with the uncommitted GD-I2 and GD-I2.1 changes kept. Date 2026-12-28. This report holds no text of a dataset.

> OFFLINE, CPU, SYNTHETIC EVIDENCE. No provider, model, accelerator or credential was used. Scientific execution remains NO-GO; nothing is admitted and all seven external-processing permissions stay unresolved.

> Sections 1 to 6 describe the first version of GD-I2.2, which the external review examined. Section 7 describes the final corrections and replaces two statements of the first version, marked below.

## 1. Result

1. **Finding R5 (T1, high) is confirmed, corrected and covered by permanent tests.** All four reported cases appear on GD-I2.1 and none now.
2. **The seven earlier reproductions of R1 to R4 stay refused.** No accepted test or assertion was changed.
3. **The defect was wider than reported:** `prepare` did not read the records at all, so a newly started process would not have noticed the damage either.
4. **A targeted independent review found no way to send or prepare a text without permission.** Its two T2 findings are corrected (section 4).

| Case | GD-I2.1 | GD-I2.2 |
|---|---|---|
| A: protected membership deleted, `submit` | accepted by the synthetic provider | refused, 0 transport calls |
| B: protected record deleted, `submit` | accepted by the synthetic provider | refused, 0 transport calls |
| C: protected membership deleted, `prepare` | 1 manifest | refused, no file |
| D: as C, wording shared with a discovery record | 1 manifest | refused, no file |

## 2. Cause

Three things came together:

* `State.require` compares the rows of a stage with its seal once per process. `submit` relied on that; `prepare` and `requests` did not ask for it.
* The lookup of the sources of a text joined records and memberships in a way that left out what was missing. A deleted membership of a protected source removed its permission requirement with it.
* The answer about a permission was remembered in the object and could outlive the operation that had looked it up.

## 3. Correction (engineering, D-367)

* **Read for the decision.** `requests`, `prepare` and `submit` each compare records, memberships, texts, nodes and pairs with their seals again. That happens once per operation, never per pair. Remembered permissions are dropped first.
* **One snapshot.** The comparison, every permission and the rendering of the texts use one snapshot of the database, on a new read-only connection. It holds up nobody who writes and has ended before the provider is asked.
* **Nothing follows from a gap.** The records of a text are found through their nodes and by their own text. A missing record, membership or node, a wrong number of members, a source that contradicts its membership, or a missing revision refuses.
  Every source and revision that has the wording needs its permission.
* **Nothing changes unnoticed before the claim.** A second new connection watches from before the check until the manifest is claimed. If anybody writes to the run meanwhile, nothing is sent and the manifest stays `prepared`. **This promised more than the first version did: see R6 in section 7.**
* **Kept:** the checked bytes are the sent bytes, one submission per manifest, reconciliation, freshness of the evidence, reuse of answers, recovery.

Changed sources: `dedup/v0/processing.py`, `state.py` and `records.py` (one index). Runs name the digest of the implementation, so a synthetic run made with GD-I2.1 has to be made again.

**Adjacent paths.** `resolve` already read all stages again and now drops remembered permissions too. `retire`, `reconcile`, `inspect` and `import` decide no permission, and a manifest that returns to `prepared` is checked completely at its submission.
`group`, `blockers`, `verify` and `release` read all stages again since GD-I2.1.

## 4. Independent review

| # | Class | Finding | Result |
|---|---|---|---|
| T2-1 | T2 | a half-read query of the caller kept the connection at an old state, so later damage stayed hidden from the check; permissions still followed the intact rows | corrected: new connections for the check and the watch; recheck: closed |
| T2-2 | T2 | found in the recheck: that correction refused runs in directories with `#` or `%` in their name | corrected as the reviewer had tried out, with a test; **not rechecked by the reviewer** |
| T3-1 | T3 | rows that change while `resolve` works can give a wrong reason in the verdicts | documented: nothing is sent, and the next step refuses |
| T3-2 | T3 | `not_permitted`, called directly, may answer from memory | documented in the code; no operation relies on it |

## 5. Verification

Run on one frozen source state.

| Step | Result |
|---|---|
| GD-I2 (249), GD-I2.1 (167) and new GD-I2.2 (72) tests | 488 passed |
| Related state, inventory, release and command tests (8 files) | 375 passed |
| Hygiene, configuration, documents (6 files) | 98 passed |
| Demonstration in separate processes, end to end | 2 passed |
| Planted defects in the correction | 26 of 26 found |
| Reproductions of R5 | 4 defects on GD-I2.1, 0 now |
| Reproductions of R1 to R4 | 0 defects |

An earlier form of the new test file (66 tests) was also run against GD-I2.1: 59 failed; the other 7 describe behaviour that was already right. In the first round of planted defects one of 23 was missed (a record without a node whose
node has another text); a test was added.

**Not run, as the brief allows:** the regression over all five profiles, the scale experiment and the earlier planted defects. Only three files of the V0 package changed.

**Cost, measured once on synthetic data:** one check took 0.13 s for 1,983 records and 1,017 pairs. The full scale was not measured.

**Preserved:** the 138 conditions, GD-P2.1, GD-P3, TV-1-P7.1, the seven unresolved permissions and every refusal of genuine work. No genuine data was read or changed. No Git write was made.

## 6. Remaining limitations

* Whoever rewrites rows, seals and the seal file together can still forge a run. Nothing here proves where a row came from.
* A change after the claim of a manifest is not looked for: the checked bytes are then on their way.
* Files that `prepare` writes while somebody damages the run come from the intact snapshot; their submission checks everything again and refuses.
* If another program compacts the database file during the check, the submission may refuse once and has to be repeated.
* Some kinds of damage (a dropped table, unreadable text) are refused with an error of the database instead of a readable one.
* The day that decides the expiry of a permission is fixed when the verification object is made; the command makes a new one each time.
* `scope.py` cannot read its own work file in directories with `#` or `%` in their name (corrected, section 7).
* Everything open in the reports of GD-I2 and GD-I2.1 stays open.

## 7. Final corrections (2026-12-28)

### 7.1 Who did what

1. **First version of GD-I2.2:** archive `GD-I2.2-review.zip`, SHA-256 `d12e0208...`. It is kept unchanged.
2. **External review:** reported finding R6 (T1, high) with two reproductions, confirmed the path limitation (T2, low), and stated that it had tested corrections of its own in a separate environment. **Its archive was not available here: it was not received, checked or applied.**
   Only its written specification was used.
3. **This implementation:** written again in this repository from that specification. It makes no claim to be byte-identical to the reviewer's.
4. **Evidence below:** tests of this project with its installed dependencies, and a separate read-only review of this implementation.

### 7.2 R6: the claim of a manifest

**Cause.** The run and the evidence are two SQLite databases. The first version compared the version of the run once, inside the transaction of the evidence. That transaction keeps nobody away from the run: a change committed after the comparison and before the
claim was committed went unnoticed, and the text was sent.

| Deletion of the protected membership by another connection | First version | Now |
|---|---|---|
| R6-A: directly before the `UPDATE` of the claim | committed, 1 transport call | `SQLITE_BUSY`, not committed; the intact manifest is sent |
| R6-B: directly before the `COMMIT` of the claim | committed, 1 transport call | `SQLITE_BUSY`, not committed; the intact manifest is sent |

Each case gave the same outcome in 20 of 20 new synthetic worlds.

**Correction (within D-367).** `submit` works in this order:

1. A new connection to the run (`mode=rw`, no waiting) notes `PRAGMA data_version`.
2. The complete check of memberships and permissions runs on its snapshot, without any lock.
3. `BEGIN IMMEDIATE` on the connection of step 1 reserves the run; then the version is compared on that same connection.
4. The claim is made in the evidence database and committed.
5. The reservation ends. Only then is the provider called.

**Three additions to the specified structure:**

* **A run that can only be read is refused.** If SQLite cannot open the file for writing, it silently opens it for reading, and `BEGIN IMMEDIATE` then succeeds without reserving anything. The independent recheck found this and sent a text that way. A statement that changes no row
  (`DELETE FROM meta WHERE 0`) now shows it, and the submission refuses.
* **A refused `COMMIT` is rolled back** (`State.transaction`, used by both databases). SQLite leaves the transaction open in that case, so the claim stayed visible to the process and the evidence stayed locked. Nothing was sent, but the manifest was not `prepared` again.
* **The claim tests also cover** a change directly before the reservation and a missing run.

**For the operator.** `submit` needs a run on a local disk that can be written, although it changes nothing there. If the run is busy, was changed or cannot be written, it refuses, nothing is sent and the manifest stays `prepared`: let the other process end, then submit again.
A provider call that gives no answer still needs `reconcile`.

### 7.3 Paths of the characterization evidence

Independent of R6. `reconcile` and `evidence_rows_sha256` in `scope.py` put the path into a SQLite URI without quoting it. With `#`, `%20` or `%25` in the name of a directory both failed. They now share `_immutable_uri`. Reading stays read-only and `immutable`; hashing, checks and the
accepted identity of GD-P2.1 are unchanged. No genuine evidence was opened.

### 7.4 Tests

| Tests | First version | Now |
|---|---|---|
| Accepted GD-I2.2 memberships | 72 of 72 | 72 of 72 |
| Accepted GD-I2 scope | 27 of 27 | 27 of 27 |
| Claim, the 4 specified cases | 1 of 4 | 4 of 4 |
| Paths, the 3 specified cases | 0 of 3 | 3 of 3 |
| **Specified matrix** | **100 of 106** | **106 of 106** |
| Further claim tests (change before the reservation, missing run, read-only run, refused `COMMIT`) | 1 of 4 (one fails only because there was no reservation at all) | 4 of 4 |
| Further path test (still read as a finished file) | 0 of 1, because it uses the new helper; no defect of the first version | 1 of 1 |

| Step on the final source | Result |
|---|---|
| Focused regression (23 files) | 973 passed, 0 failed, 0 skipped |
| Claim tests, repeated in 25 new processes | 8 of 8 passed every time |
| Planted defects | 17 of 17 found: 15 by the new tests, 2 by the accepted membership tests; an unplanted control copy passed |
| Reproductions of R1 to R5 | 0 defects |
| Demonstration in separate processes | all 19 checks true; its 2 end-to-end tests passed |
| Core and data profiles without the optional packages | related files, each in its own process: core 296 passed / 91 skipped, data 407 passed / 14 skipped, 0 failed. The claim tests need torch and are skipped there, the path tests run |

The specification expected 968 tests. Five more were added, so the number is 973; every one of the 961 accepted tests is present with the same outcome. The regression over all five profiles and the scale experiment were not run, as the brief allows.

### 7.5 Independent recheck of this implementation

| # | Class | Finding | Result |
|---|---|---|---|
| F1 | T2 with the consequence of a T1 | a run that can only be read was "reserved" without a lock, and a text was sent after a deletion | corrected with a test; the reviewer rechecked the final code: closed, no new T1 or T2 |
| F2 | T3 | if the run is locked exclusively when the watch begins, `submit` stops with an error of the database instead of `StateBusy` | documented; nothing is sent |
| F3 | T3 | tests did not notice a missing `immutable`, a longer waiting time, or the reversed order of the two locks | test for `immutable` added; the other two change speed and blocking, not what is sent |
| F4 | T4 | while `submit` waits for the evidence (at most 30 s) the run cannot be written; two submissions of one run at the same moment can refuse each other | documented; both can be repeated |
| F5 | T4 | an `UPDATE` that writes identical values is no change for SQLite | harmless |
| F6 | T4 | runs of the first version cannot be continued | intended, see 7.6 |

The reviewer also tried the deletion before every SQL statement and before every executed line of `state.py` and `processing.py` during a submission: the first version sent the text after the deletion at 3 of 38 statements and 19 of 500 lines, the candidate at none. No cycle of locks was found.

### 7.6 What is guaranteed, and what is not

This is a guarantee between SQLite connections on one computer: no other connection can commit a change of the run between the last successful comparison and the committed claim. It does **not** cover:

* replacing a database file, or programs that ignore the locks of SQLite;
* rewriting rows, seals and the seal file together;
* changes after the claim. A writer that had to wait can write then; the claim stays valid.

**Runs name the digest of the implementation:** synthetic runs made with the first version have to be made again. The remaining points of section 6 stay open. POSIX systems, two real accounts and a loss of power during the `COMMIT` were not tried.

**Two notes on running the tests.** In one shared process, the acquisition tests make later files fail in their setup; this order effect was known before and is why each file has its own process. The planted defect that keeps the run reserved after an error takes 11 minutes, because later steps wait for the lock.

No scientific qualification took place. All seven external-processing permissions stay unresolved, TV-1 stays NOT ADMITTED and scientific execution stays NO-GO.
