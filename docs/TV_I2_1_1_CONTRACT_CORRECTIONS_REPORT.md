# TV-I2.1.1 Focused Contract Corrections Report

Date: 2026-12-23. Branch `activations`, base commit `48e1213` plus the uncommitted work of TV-I1 and TV-I2.1.
**OFFLINE / SYNTHETIC.** For independent review; this report does not declare acceptance. It corrects
`docs/TV_I2_1_EXECUTION_CONTRACTS_AND_ISOLATION_REPORT.md`, which stays unchanged and describes the state of its date.
Paths are relative to `src/selfcorr/validation/technical/` unless they start with another folder.

## A. Summary

Four contract defects were reproduced on the unchanged code, corrected and covered by tests. None had an effect yet,
because no runner uses these contracts. The 132 conditions of TV-I2-D2 to D7 are now traced one by one.

| | On the unchanged code | Root cause | Now |
|---|---|---|---|
| A | A completed attempt with `failure = hardware_fault` and no evidence was valid, and a second attempt after it was accepted | The two failure fields were only checked together, and the history looked at the class, not at the state | Each field by itself belongs to failed attempts only; a retry needs a failed original before it |
| B | After a failed unit and its retry, a new plan digest gave an empty problem list. A second required prefix of a sequence was refused as changed work | The plan digest was part of the identity; the coordinate was not | Identity is the slot of the planned work; coordinate and regime are part of it |
| C | Coverage `failed` (storage outcome at index 999999) with `outstanding == []` | Extra observations are no obligations, and nothing else had to be asked | `blockers` and `require_successful` |
| D | 32 questions with 0 in reserve were refused; a generation could be charged as 0 attempts | One percentage for all seven dimensions; attempts came from the caller | The 9:1 rule covers four dimensions; attempts and questions are derived |

Machine-readable: `evidence/ad_before.json` and `evidence/ad_after.json` in the review package.

## B. Attempts and histories (A)

`UnitAttempt` requires failure class and evidence digest on failed records and refuses either one on completed and reserved
records. Construction, reload and every use of a history apply the same check, so an object changed by a non-validating
copy does not pass. A history is append-only and belongs to one campaign. It is refused when it contains a duplicate, a retry
without or before its original, a retry after anything but a documented transient failure, or other content at the same
slot. Memory exhaustion and unknown exceptions stay ineligible. There is still no ledger.

## C. Logical work and references (B)

New: `work.py`. It is separate from the accounting because it reads the plan, and the plan was not consulted before.

- `WorkSlot`: campaign, case, planned run, sequence **number**, method, and for references the coordinate (isolated prefix)
  or regime (complete forward of the supplement). `unit_id` follows from the slot alone.
- `LogicalUnit` (version 2) adds provenance: purpose and origin, plan or supplement digest, question, assignment, seed, input,
  configuration. `attempt_id` covers slot, provenance and number; an attempt and its retry must agree in all of it.
- `PlannedWork` finds the slot in the frozen plan. A renamed case, an additional run, a subdivided sequence, another method,
  question or seed has no slot. Approved repetitions are the planned runs, nothing else.
- An isolated prefix needs a `RealizedSequence` with its length and every kind of storage boundary. The frozen selection
  rules are applied to it; an index without obligation is refused, and planning defaults are not accepted.
- **A changed plan is blocked.** The same slot keeps its id across revisions, so a used retry stays used. Any other work after
  a plan change is refused too, because a renamed case could not be recognized otherwise. The prompt permits an approved
  mapping or a block. No signature for such a mapping can be verified today, so a mapping field would only be a claim.
- Optional and separately scoped cases have slots of their own and are refused until they are authorized separately.

| Situation | Result |
|---|---|
| Two distinct required prefixes of a sequence | both admissible |
| The same prefix again, after success or after its retry | refused |
| Changed seed, input or configuration at a used slot | refused, in the next check and in a replay |
| Changed plan after a retry, or before any retry | refused |
| Planned repetitions (4 runs of 4 sequences) | 16 independent units |
| A fifth run, renamed or subdivided work | refused |

## D. Evidence (C)

`outstanding` keeps its meaning: obligations without a verified outcome. `blockers(authoritative)` lists everything that
speaks against using the record as success: foreign or invalid content, any status other than `complete`, problems of
required methods, rejected and additional observations, and open direct pairs. `require_successful` refuses while that list is
not empty. An empty sequence is `not_applicable` and therefore no success. Failed evidence can still be received, stored and
reported. An additional *verified* observation does no harm. `qualification` stays `none` in every case.

## E. Allocations and counts (D)

- The 9:1 rule applies to money, GPU time, generated tokens and storage. External calls must be zero in both parts.
- A generation or controlled feed is one attempt, a reference or storage unit is none. A record that says otherwise is
  refused, also as unknown or for failed work.
- A question is an identity from the plan. Controls, phases, retries and resumptions that use it again add nothing. A retry
  never brings a question, so the reserve holds none.
- `CAMPAIGN` is unchanged, digest `d10ef753…`. Questions and attempts are unresolved there and **block every generation**.

Proposed figures, checked as a test scenario only, **approved by nobody**:

| Selected plan, required and target cases | Questions | First attempts | Retries at most |
|---|---|---|---|
| Isolated or hybrid plan | 32 | 667 | 667 |
| With the long-decode supplement | 32 | 668 | 668 |

The test counts the plan a second time without the new code; both agree with the earlier estimate of 667. The RP11
calibration is reference work and adds no attempt. The 668 retries are an upper bound: tokens, GPU time and storage in the
shared reserve still decide. The estimates without retries keep figures and digests.

## F. Scope and evidence (E)

Scientific population consumers stay closed. The owner's signature on a candidate frame verifies authorized **inputs** only.
It does not show that a trace or its activations are the output of the authorized run. That link has to be verified before
any scientific consumer opens; this is now stated in `src/selfcorr/authorization/eligibility.py` and in the traceability (P4, E17,
RCX22). No signing workflow was added.

## G. Traceability and identities

`docs/TV_TRACEABILITY.md`, section 5, lists all 132 conditions with their approved condensed meaning, implementation, tests,
status and later responsibility. A named contract is no completed condition: 31 are implemented and verified offline, 34
have a contract without operation, 34 are partial, 18 wait for TV-I2.2, 13 for TV-I2.3, 2 for the owner. P1-P14 and all
earlier rows are kept.

The nine accepted identities are unchanged; F1 and F2 behave as after TV-I2.1. `LogicalUnit` and `UnitAttempt` are version 2.
Version 1 records carry no slot and are refused; none was ever stored.

## H. Regression

Command per group: `python -m pytest -q --tb=short <files>` (`tools/suite.py`): 20 groups in sequence, never overlapping, on
unchanged code (`evidence/code_at_full_run.txt`, compared again afterwards).

| | After TV-I2.1 | Now |
|---|---|---|
| Passed | 2,520 | 2,532 |
| Failed | 0 | 0 |
| Skipped | 1 module | 1 module |
| Deselected by default (`network`, `browser`) | 21 | 21 |

- **Node ids.** Collected in one process: 2,532. Collected and executed in the groups: the same ones, nothing missing,
  additional or repeated. No earlier id disappeared; the 12 new ones are in `test_tv_i2_contracts.py`.
- **Memory.** Watchdog limit 400 MB of free memory, lowest value 1,878 MB. No interruption. 18 minutes in total.
- **Skip.** The Reasoning Gym library tests skip as a module because that optional package is not installable here. The
  recorder sees no node id for them.
- **During development** three of the new tests failed once: two through their own set-up, one because a blocker repeated the
  status `not_applicable`. All were corrected before the complete run.
- **After the last documentation change** all TV tests and the repository and contract tests ran again:
  `evidence/runs/i211_final`. Same-process integration: `test_tv_i2_integration.py` and the end-to-end files.
- **Limit.** Groups are separate processes. CPU and Windows only.

**Changed assertions**, all in `tests/unit/test_tv_i2_contracts.py`, a file of TV-I2.1:

| Test | Change and reason |
|---|---|
| `test_the_retry_unit_cannot_be_renewed` | other seed, input or configuration now has the *same* unit id; before, it had another one and was refused by its place |
| `test_failed_work_is_charged_and_the_reserve_is_shared` | under `CAMPAIGN` a generation is refused for its unresolved attempt limit; before, it was admitted with zero attempts |
| `test_a_phase_limit_narrows_the_campaign_and_counts_retries` | expects the exact messages, attempts included |

The helpers of that file now use real slots of the plan. No other existing test changed.

## I. Changes and limits

| File | Change |
|---|---|
| `work.py` | new: slots, provenance, realized sequences, derived counts |
| `budget.py` | attempt and history rules, derived attempts and questions, 9:1 rule for four dimensions |
| `records.py` | `blockers`, `require_successful` |
| `src/selfcorr/authorization/eligibility.py` | docstring only |
| `tests/unit/test_tv_i2_contracts.py` | 12 new tests, adapted helpers |
| `docs/` | this report, traceability, architecture, testing strategy, inventory |

Limits:

- These are pure rules over the history they receive. A withheld attempt or an invented campaign name is only excluded by the
  durable ledger and the owner's authorization (TV-I2.2).
- `RealizedSequence` states what an execution established; nothing verifies yet that it did. For a natural source, cap and
  seed are compared with the plan; for a controlled source only the length, because the plan names no seed.
- After an approved plan revision, work stays blocked until TV-I2.2 can verify a signed mapping.
- The RP11 calibration is a proposal without cases in a plan and therefore has no slots.

## J. Open

Decisions for the owner:

1. Approve the counts: 32 questions, 668 first attempts, 668 retries. Without them every generation stays blocked.
2. Confirm the three transient failure classes and that memory exhaustion is not retried automatically.

External calls are settled as zero by RCX2. TV-I2.2 and TV-I2.3 have not started. Validation levels 2-5 remain
unestablished, the hybrid reference remains an unqualified candidate, and scientific execution remains NO-GO.
