# TV-I2.3 Qualification, Reconciliation and Readiness Report

2026-12-23. **OFFLINE / SYNTHETIC.** No network, download, pretrained file, GPU, provider, payment, owner identity or
scientific execution was used. Base: branch `activations`, commit `48e1213`, with the uncommitted work up to TV-I2.2.1. Nothing was
staged or committed. This report declares no acceptance.

## A. Executive summary and scope

- **R7 is corrected.** The guard compared the next forward with a time read *before* the poll. A slow poll could use up the operation and
  the forward still began. Eight of 19 new tests failed before the correction and pass now.
- **The multi-metric gate exists** as version `multi-metric/2` of the numerical component of `execution_configuration_validation`, inside the
  Stage 6 readiness, freshness and decision mechanisms. Scalar records stay readable and open no dependent operation.
- **Verdicts are derived, never supplied.** `full`, `restricted` and `none` follow from committed results, the stored states and verified
  decisions, at every evaluation again.
- **Incidents are settled by evidence and a signature together.** Neither alone has an effect, and an incident never disappears.
- **The TV-1 proposal is complete within the offline scope and NOT ADMITTED.** Sixteen items are open, eleven of them for the owner.
- **The self-review found eight defects in the new code (T1).** All are corrected, each with a test that fails without the correction.
- **One gap matters later:** the runner executes no TV-5 case (storage, retrieval and recovery on the target). TV-1 does not need it. A real
  verdict stays `none` until it exists (sections K and P).

No threshold, partition, reference policy, limit or scientific rule changed.

## B. Baseline and R7

The working tree was compared with the package of TV-I2.2.1 (SHA-256 `b39a6050...d86c`): source and tests were identical. A copy of
that state is the baseline of every comparison here.

| | Before | After |
|---|---|---|
| time that decides whether a forward may begin | read before the poll | read after every other check; a poll is followed by a second comparison |
| forward of 2 s at 8 of 10 s, poll takes 1, 2 or 3 s | begins at 9, 10 and 11 s | does not begin |
| last check after the work, ending late | success | `execution_time_limit`; the time is charged |
| lost safeguard and exhausted time at once | - | the reason of the safeguard is kept |
| `test_tv_i23_guard.py` | 8 failed, 11 passed | 19 passed |

The tests go through the real forward hook of a real model. Two run a complete generation and a complete reference operation. A kernel that has
started is not interrupted; the external shutdown does that. Evidence: `evidence/r7/`.

## C. Qualification architecture and Stage 6 integration

```text
ledger + committed results + store + signed documents -> observations -> checks -+
the same records -> incidents -> scope from plan dependencies -------------------+-> judge -> full | restricted | none
signed decisions -> verified -> compared with what the evidence supports now ----+
```

- `reader.py` holds the reading half of the former runner. The runner executes; an evaluation has the same reading rules and no model.
- `qualification.qualify(source, decisions, trust, now)` is the only way to a verdict. `trust` belongs to the receiver. A `Qualification` object, a
  report or a readiness record is a claim; `gate_problems` derives the verdict again and compares digests.
- Reused and not duplicated: thresholds (`numerics.LIMITS`), the verdict rule (`evidence.judge`), signatures and revocation
  (`authorization/verify.py`), readiness, freshness, D-328, the campaign ledger, the store.
- What a source hands over beside its ledger (plan, fixture, supplement, calibration, architecture, assignments, documents) has to match what the
  owner signed for the campaign.

Order of a synthetic success: criteria approved, calibration executed, calibration reviewed, independent cases executed, verdict derived, verdict accepted.

## D. Numerical policy, exact boundaries and compatibility

| Metric | Green, inclusive | Investigate, inclusive | Otherwise |
|---|---|---|---|
| relative L2 | <= 0.005 | <= 0.02 | fail |
| cosine | >= 0.99998 | >= 0.9998 | fail |
| normalized peak | <= 0.10 | <= 0.50 | fail |
| raw total variation | <= 0.005 | <= 0.02 | fail |
| transformed total variation | <= 0.01 | <= 0.03 | fail |

G4 (reference RMS at or below 1e-8 is no pass, no regularization) is unchanged. The digest of the policy is `33e27efa...`. Exact boundaries and
the neighbouring representable values are tested at the metric; both sides are tested again at the status of an observation. For three campaigns every
zone, every count and the worst values were **recomputed with plain NumPy from the stored states**, with the limits typed in again. They agree.

An observation takes its worst zone from the counts, never from a stated summary. A report lists up to 200 coordinates that are not green; if the list
is cut, the finding counts for every numerical check.

*Compatibility.* `scalar/1` applies to a context that states `activation_tolerance` and no policy identity. Its records keep bytes, ids and reading.
As a prerequisite of another operation it is refused with that reason. No tolerance is translated into a policy.

## E. Matrix, scope and dependencies

- The expected scope comes from the plan (`qualification_scope`). A missing, repeated, conflicting or unexpected check gives `none`.
- A cell is supported if its own checks pass, no open incident concerns it and its batch-1 reference cell is supported.
- A claim can narrow the support. An empty, repeated or unsupported claim gives `none`.
- `configuration_identity` binds model, files, tokenizer, template, commit, software, device, memory, attention, precision, cache, generation, capture
  and storage. Each part was changed alone; each gives another configuration. Workload and allocation are not part of it.
- A dependent operation has to state its environment and cells; anything outside the qualified ones is refused.
- *Cache-free references* of a batch case are charged to its cell and also to the shared checks, because the plan gives them no cell. A
  missing one therefore gives `none`, not `restricted`. This is stricter than necessary and was left so (K9).

## F. Calibration independence and investigations

- The signed plan of every execution names the approval of the criteria. So the approval existed when the owner signed. Its time also has to
  precede the first ledger entry. An approval dated later is refused.
- Independent cases need the owner's review of the calibration, named in their signed plan, about exactly the results that the ledger holds. The
  runner refuses without it (`checkpoint_problems`), the evaluation derives it again.
- Amended criteria need independent cases of the same group *under the amended policy*. The calibration that led to them is no confirmation.
- An investigation is an open incident. It blocks its scope and is not averaged, counted against a percentage or closed by a signature.
- The BF16 investigations of the miniature model remain blocking observations. Nothing in this increment resolves them.

## G. Incident identity and reconciliation

Incidents are computed from committed records on every reading, so none can be lost, duplicated or softened in a file. The identity covers
execution, attempt, configuration, requirement, scope, evidence and policy.

*Scope.* Only the categories F4 (numerical), F8 (resource), F9 (interruption) and F11 (coverage) can concern one execution alone, and only if the plan
shows that nothing but batch cells contains the case, depends on it or is compared with it. Otherwise everything is affected.

| Finding | Way out | Evidence that has to exist now |
|---|---|---|
| failure | D-328 `resolve_failure` | an own campaign with another configuration and the **same** policies, in which every run of that case is complete without a finding |
| investigation, undefined | `frozen_methodology` | the unchanged comparison, repeated from the stored original states, is green |
| | `corrective_implementation` | as for a failure, with both commits named |
| | `methodology_amendment` | criteria approved in advance and independent evidence under them |
| interruption | `completed_retry` | the one permitted retry completed |
| isolated finding | `scope_exclusion` | the isolation above; the cells stay unsupported and visible |

A rejection prevails over an approval, in any order. A predecessor campaign in the same accounting that was not handed over, or whose documents
are missing, gives `none`.

## H. Owner decisions and synthetic trust

Five kinds were added to the Stage 6 `EvidenceDecision`: `approve_criteria`, `review_calibration`, `dispose_finding`,
`approve_reference_method`, `accept_qualification`. Each names a `DecisionSubject`: campaign, plan, configuration, both policies, procedure,
scope, evidence, route and replacement. The receiver derives every value and compares. A technical decision cannot be signed for a scientific purpose,
approves no execution, and cannot stand in for another kind.

Signatures here come from disposable keys under synthetic trust. For the gate, a decision under such trust settles no real requirement and synthetic
evidence qualifies nothing. A complete synthetic campaign with an accepted verdict fails the gate for exactly that one reason.

## I. Retention and resource accounting

- Original activations and evidence are category A, diagnostics B, reference states C. A temporary file is *releasable* only when the verdict derived
  now is supported, the owner accepted it and every incident is resolved. **Nothing is ever released by this code.** In the demonstration
  172,480 bytes could be released and 0 were.
- `storage_account` adds what no operation reserves: ledger, decisions, reports. Dense, retained, temporary, live-peak and cumulative volumes stay
  apart; peaks are not added. What an operation could not establish is counted as such.
- An evaluation reserves nothing, spends nothing and grants no attempt.
- Not established: bytes that a device physically writes; a bound for the metadata of a real campaign (G6).

## J. End-to-end synthetic demonstration

`python scripts/tv_bounded_execution.py demonstrate --only qualification`. The plan is a **labelled miniature** of 17 cases with the cells 24x1,
24x2 and 48x1 (`5ae5e2e5...`), not the frozen one. Model, tokenizer, provider and keys are simulated; ledger, runner, engine, capture,
store, references and evaluation are the real code.

| Scenario | Verdict | Supported |
|---|---|---|
| 1 every obligation met | full | 24x1, 24x2, 48x1 |
| 2 a failure in one cell | restricted | 24x1, 48x1 |
| 3 an investigation in one cell | restricted | 24x1, 48x1 |
| 4 an authentic decision about something else | restricted | 24x1, 48x1 |
| 5 a corrected campaign without a decision | restricted | 24x1, 48x1 |
| 6 the same with an evidence-bound D-328 decision | full | 24x1, 24x2, 48x1 |
| 7 the same after revocation | restricted | 24x1, 48x1 |
| 8 a failure on which every cell depends | none | - |

By integrated tests on the same campaigns: the hybrid reference (`test_an_unqualified_hybrid_reference_supports_nothing`), a technical artifact
offered to a scientific consumer (`test_a_technical_record_is_no_research_material`), interruption with the one retry, two crash points around
publication, an operation in progress, memory, time and storage failures, an amended policy, a chain of three campaigns.

## K. Adversarial verification and findings

The review followed sections 11A to 11E of the brief. Independent means were: metrics recomputed in plain NumPy; checks removed one by one; identities changed one by
one; reload from disk; the actual readiness, freshness and consumer paths. Severity is stated as if the defect had been released.

| ID | Type, severity | Basis | Mechanism and consequence | Status | Correction | Disposition |
|---|---|---|---|---|---|---|
| K1 | T1 HIGH | IR11, IR12 | an approval of criteria under synthetic trust satisfied `multi_metric_criteria` | reproduced | production trust is required | closed |
| K2 | T1 HIGH | Q18 | a readiness record of another commit or model could point to this evidence | reproduced | commit, model and revisions are compared | closed |
| K3 | T1 HIGH | IR19 | the caller told the retention plan that the obligations were closed | reproduced | closure is derived | closed |
| K4 | T1 HIGH | Q9 | the stored inventory was compared with its own count, so a complete omission looked complete | source-confirmed | the count is computed from the committed ids and layers | closed |
| K5 | T1 HIGH | IR12, IR13 | a green repetition by the same implementation was accepted as corrective evidence for a signed D-328 decision; repeating until green would settle a failure | reproduced | the configuration has to differ | closed |
| K6 | T1 HIGH | Q4, IR14 | a campaign under wider limits was accepted as correction of a failure | reproduced | the policies have to be the same | closed |
| K7 | T1 HIGH | Q3, Q4 | plan, calibration, architecture and assignments of a source were believed; fewer layers would have meant fewer expected rows | reproduced | compared with the signed configuration | closed |
| K8 | T1 HIGH | IR13, IR18 | an earlier campaign handed over without its documents lost its incidents silently | reproduced | its problems give `none`; indirect predecessors are included | closed |
| K9 | T2 LOW | Q17 | the plan assigns cache-free references of batch cases to no cell | source-confirmed | none: charged to the cell and to the shared checks | conservative, kept |
| K10 | T2 MEDIUM | IV16 | no approved increment assigns the execution path of the TV-5 cases; the runner refuses them | source-confirmed | none here | deferred, required before TV-5; fails closed |
| K11 | T2 LOW | IR13 | a campaign in another accounting directory cannot be found | source-confirmed | none possible from here; it has to be declared | limitation |
| K12 | T4 ADVISORY | RCX15 | the reading of peak device memory was never executed on a device | hypothetical | none | TV-1 |

"Reproduced": the correction was removed from a copy and the named test failed (`evidence/adversarial/mutations.txt`). K1 to K8 arose and were corrected
inside this increment; the submitted TV-I2.2.1 did not contain that code. No T3 decision arose. No finding is open that concerns the approved
scope of TV-I2.

*Could a system that rejects everything pass?* No: scenario 1 and 6 above need a positive verdict, and removing any required check changes it.

## L. Frozen identities and workload

All nine frozen identities, both campaign identities and RP11 were recomputed and are unchanged (`evidence/identities.json`, `evidence/workload.json`).

| Figure | Value |
|---|---|
| hybrid regular | 3,404 forwards / 11,106,863 tokens |
| hybrid with both calibrations, conservative | 28,179 / 76,880,787 |
| the same with one retry of every unit | 56,358 / 153,761,574 |
| generated tokens, and with retries | 212,165 / 312,165 |
| limits | 32 questions; 668 first attempts and at most 668 retries; 0 external calls; USD 150; 20 GPU h; 1,000,000 tokens; 500 GiB |

New are the version `multi-metric/2`, the procedure `b6c0fe8d...` and the decision version `tv-decision/1`. They stand beside the historical ones. The 10 GiB
metadata allowance stays provisional.

## M. Regression, interruptions and clean extraction

**3,046 passed, 0 failed, 1 optional module skipped, 21 deselected.** The tree was frozen (567 files; digest of the list `b2d4ac32...b35cd`), collected once and
run in 20 groups, strictly one after another, with a memory watchdog and blocked network. The digest was the same afterwards. Collected and executed node ids
agree in both directions, without duplicates. No group was interrupted, aborted or repeated.

- *Concurrency.* No other test or collection process of this work ran beside a group. Small file work for the package and one collection-free comparison of node ids
  ran beside the first groups. An unrelated program of the owner used the processor during the whole time and was left alone.
- *Against the 2,889 passed tests of TV-I2.2.1:* all 2,889 have the same id and pass. **157 are new:** guard 19, qualification 29, reconciliation 31, gate 21,
  integration 12, adversarial 28, proposal 6, and 11 in existing files (5 policy criteria, 5 components of freshness, 1 for the file that is never opened).
  2,889 + 157 = 3,046. None was removed or renamed. Changed assertions: section O.
- *Deselected* are the 21 browser, network and real-data tests, as before.
- *Afterwards* only this report changed. The tests that read documents ran again (`evidence/runs/final`).
- *Clean extraction.* A package with the same source was extracted outside the repository. Checksums, identities and workload agree, and **161 tests** (all 146 of
  this increment and the readiness suite) pass from the copy (`evidence/runs/clean_extraction.txt`).
- *Precision.* FP32 and BF16 give the same tokens, comparisons, coverage and blockers as TV-I2.2.1 (`evidence/precision.json`). One BF16 question still has open
  investigations, and they still block.

During development focused tests ran in up to five parallel processes. Two of them once received an empty list, started the whole suite and were stopped
after three minutes. Those runs are no part of the accepted result.

## N. Changed files and justified Stage 6 changes

| Stage 6 file | Change | Why the existing interface was not enough |
|---|---|---|
| `contracts/operation_readiness.py` | numerical component in two versions; five policy and scope identities; `record_problems`, `scope_problems`; optional live `qualifications` | a requirement could only compare one number with one tolerance, and a passing record was believed as far as its report was intact |
| `contracts/execution_plan.py` | five technical decision kinds with a `DecisionSubject`; absent subjects are not serialized | a decision could only name one failed and one passing gate record; criteria, investigations, reviews and verdicts had no form |
| `authorization/verify.py` | `verified_decisions`; the authenticity checks of D-328 were moved into one function that both use | D-328 returned settled failures only; a second verifier would have been a parallel system |
| `validation/freshness.py` | the new identities with their reasons; the same `record_problems` | freshness would have accepted what readiness refuses |

Records from before keep bytes and ids (`test_decisions_from_before_keep_their_identity_and_bytes`).

Technical layer, new: `reader.py` (moved out of `runner.py`), `qualification.py`, `reconciliation.py`, `proposal.py`, `testing/tv_qualification_world.py`.
Changed: `monitor.py` (R7), `runner.py` (reader taken out, review of the calibration, device peak), `outputs.py` and `evidence.py` (one rule for findings and for the
verdict, used by both sides), `plan.py` and `accounting.py` (wording of admission items; no figure), `testing/tv_execution_world.py`,
`testing/target_builders.py`. Scripts: `tv_bounded_execution.py` (`propose-tv1`, qualification scenarios); both inventory scripts leave out the unrelated
local file by name before anything is opened. The complete list with the difference against TV-I2.2.1 is in `C_changes/`.

## O. Changed test assertions

| Test | Change | Why |
|---|---|---|
| `test_m8_readiness`, `test_m8_freshness_and_release`, `test_m81_evidence_integrity`, two in `test_m8_authorization` | the validation result is `multi_metric_numerics` instead of `batching_numerics`; the live derivation is replaced by a visible fixture | they test readiness, freshness and authorization around a satisfied validation; the derivation has its own tests |
| `test_m81_evidence_integrity`: scalar tolerance | the validation behaves as before; the dependent operation is **refused** also for a passed scalar result | Q2 |
| the same file, new | the same table for policy identities | Q1, Q4 |
| `test_m1_1_corrections`: tolerance of a validation | the context names no policy identity | that is what makes it a historical one |
| `test_m8_freshness_and_release`: title and dependencies | "Multi-metric qualification"; five identities more, each changed alone | Q18, Q20 |
| `test_tv_admission` | the gate and the reconciliation are no longer listed as missing; the review item names TV-I2 | they exist now |
| `test_tv_offline_run`: synthetic evidence and the gate | the stand-in serves the positive control only | the refusal is still tested without it |
| `test_repo_hygiene`, `test_repository_inventory` | the unrelated file is skipped by name; a new test proves that it is never opened | restriction of the brief |

No scientific or numerical expectation was weakened. No test was removed.

## P. Requirement closure and limitations

`docs/TV_TRACEABILITY.md` states for each of the 146 conditions meaning, source, implementation, tests, evidence, status, dependency and phase.

| Decision | Implemented and verified offline | Implemented, awaiting real empirical evidence | Contract only | Partially implemented | Deferred under an approved later phase | Unresolved implementation defect | Awaiting owner decision or authorization |
|---|---|---|---|---|---|---|---|
| TV-I2-D1 (P) | 14 | 0 | 0 | 0 | 0 | 0 | 0 |
| TV-I2-D2 (E) | 5 | 13 | 0 | 0 | 0 | 0 | 2 |
| TV-I2-D3 (RE) | 9 | 13 | 0 | 0 | 0 | 0 | 0 |
| TV-I2-D4 (RCX) | 11 | 7 | 0 | 1 | 0 | 0 | 5 |
| TV-I2-D5 (Q) | 19 | 3 | 0 | 0 | 0 | 0 | 2 |
| TV-I2-D6 (IR) | 21 | 0 | 0 | 0 | 0 | 0 | 1 |
| TV-I2-D7 (IV) | 16 | 1 | 0 | 1 | 0 | 0 | 2 |
| 146 conditions | 95 | 37 | 0 | 2 | 0 | 0 | 12 |

**1. Implementation defects that remain:** none known in the approved scope of TV-I2.

**2. Ambiguities of the specification**
- Who builds the execution path of the TV-5 cases (codecs, writers, retrieval, recovery on the target). The runner refuses them; offline mechanics are tested by
  the Stage 6 suite. Without it a real verdict cannot be `full` or `restricted`, because these cases are required. `Partially implemented`, not "awaiting evidence".
- To which cell the cache-free reference of a batch case belongs (K9). Read conservatively.

**3. Owner decisions**
- *Now:* none is needed to review this increment.
- *Before acquisition or execution:* the eleven items of the proposal, among them G6, the operation limits, the identity of the owner, provider and price.
- *After TV-3:* the review of the calibration and, only if wanted, the approval of the hybrid reference.

**4. Optional improvements, not made:** a separate check for references of batch cases; discovery of campaigns in other accounting directories; caching of
repeated evaluations.

**5. Measurements that cannot exist offline:** numerics of the real model in BF16; peak device memory; throughput and duration; metadata of real
sequences; prompt lengths; RP11; behavior of a real file system and provider.

**6. Missing authorization:** acquisition of the files, a machine, a provider, enrolment, signatures, spending, every execution.

**7. Left to later phases:** TV-1 to TV-6, the B300 comparison, asynchronous transfer (H13), GPU replicas. None is prepared beyond planning.

*Limits of what was shown.* The miniature campaigns use a random model with a few layers on a CPU. They show that rules, order and refusals work. They say nothing about the
numerics, memory, speed or cost of the subject model, and acceptance area A6 is not touched by them. A predecessor in another accounting directory has to be
declared. The code that reads the device peak has never run on a device. The owner's accounting directory is trusted, as before.

## Q. TV-1 readiness

`docs/TV_1_OFFLINE_READINESS_PROPOSAL.md`, generated from the frozen plan. **NOT ADMITTED.**

- 33 cases (31 required, 2 target) on four calibration questions; no held-out prompt; 22 generated sequences, at most 580 sampled tokens, 56 reference
  forwards with 9,430 tokens, 723 stored positions, 189,530,112 bytes of raw activations.
- Sixteen open items in an order in which each can be closed. No item needs a result of the smoke itself: what the smoke measures (time, peak memory, metadata) is
  bounded before by limits and stops.
- Hardware is a candidate. No performance is claimed. H13 stays undecided.
- The proposal contains no executable document. Under the production identity the runner refuses for every open item.

## R. Reproduction and package

`C:\Dev\QMIND-Review-Archives\TV-I2.3\tv_i2_3_review_package.zip` with a `.sha256` beside it. The digest of the archive cannot be part of a file inside it. The
`README.md` of the package lists content, commands and the way to the baseline.

```text
python -m pytest tests/unit/test_tv_i23_guard.py tests/unit/test_tv_i23_qualification.py tests/unit/test_tv_i23_reconciliation.py
python -m pytest tests/unit/test_tv_i23_gate.py tests/unit/test_tv_i23_integration.py tests/unit/test_tv_i23_adversarial.py
python scripts/tv_bounded_execution.py demonstrate --only qualification --out <new directory>
python scripts/tv_bounded_execution.py propose-tv1 --out <new directory>
```

## S. Restrictions and Git state

All restrictions of the brief were kept: offline, synthetic, no acquisition, no real key, no spending, no pretrained or scientific execution, no bypass
switch. Nothing was staged, committed or pushed; branch and commit are unchanged. The unrelated file `tatus --short` was not opened, hashed,
changed or packaged. Earlier reports and archives are unchanged.

No real technical validation has been performed. Pretrained execution remains unauthorized. The hybrid reference remains an unqualified candidate.
Validation levels 2-5 remain unestablished. Scientific execution remains NO-GO. This increment awaits independent review.
