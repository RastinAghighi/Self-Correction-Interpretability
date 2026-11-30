# Development Annotation Rubric — `rubric-dev-v2`

Status: **development rubric, not validated by humans.** It refines `rubric-dev-v1` with decision rules and
difficult worked examples. It does **not** change any approved taxonomy definition (D-095 … D-104). No agreement
has been measured yet; that happens in the calibration rounds (`docs/HUMAN_ANNOTATION_GUIDE.md`).

The rubric text is version-locked: `configs/annotation/rubrics.yaml` stores its SHA-256 (LF-normalized). A frozen
judge configuration records the rubric version and hash, so a later edit cannot silently change how frozen
acceptance data are interpreted. Any edit needs a new version.

## 1. Procedure

1. Read the problem and the **whole** trace first. Reference material appears only under a guided condition, and
   alternative valid methods are never errors.
2. Annotate three independent dimensions:
   - **validity**: `original_error`, `propagated_error`, `uncertain_validity`, with commitment
     `committed` / `exploratory` / `uncertain`;
   - **behaviour**: exploration, explicit/implicit recognition, suspicion, false recognition, reconsideration,
     correction attempt, verification;
   - **outcome per error**: direct repair, alternative recovery, partial, failed, harmful revision, unresolved,
     censored, uncertain, not applicable.
3. **Evidence** = segment number + exact quote (+ zero-based occurrence if the quote repeats in that segment). One
   event may cite several separate quotes. Quote the words that show the event; do not paraphrase.
4. **Relations**: `depends_on`, `recognizes`, `suspects`, `evidenced_by`, `attempts_repair`, `outcome_of`,
   `realized_by`, `introduces`, `reconsiders`, `verifies`.
5. Every committed error needs at least one outcome. Each attempt on an error gets its own outcome.
6. **Uncertainty is an answer.** Use `uncertain_validity`, commitment `uncertain`, outcome `uncertain` or the
   `annotator_uncertain` flag. Abstain with a reason if the trace cannot be annotated. Never force a definite class.
7. Describe the text only; never claim internal awareness. Final-answer correctness is verified separately and
   never decides a local label.
8. **Intervention traces:** text inserted by an intervention (e.g. an injected "Wait") is not evidence that the
   model *spontaneously* recognized anything. Annotate what follows it on its own merits. Do not try to guess the
   condition: the tool hides it, but the inserted text itself may reveal it, and that is accepted (D-126).

## 2. Decision rules

| Situation | Rule |
|---|---|
| New mistake vs inherited value | Own new mistake → `original_error` (+ `depends_on` if it also uses an earlier error). Only carries an earlier wrong value forward → `propagated_error` with `depends_on`. |
| Correct answer, invalid steps | The steps are still errors (E02). The final answer never validates steps. |
| Valid steps, wrong final statement | Only the wrong statement is an error (E03). |
| Hypothesis tried and rejected | `exploration`; any wrong claim inside it is `exploratory` and needs no outcome (E04). It is committed only if later reasoning uses it. |
| "Wait", "hmm", "let me check" | `reconsideration` (questioning) or `verification` (routine checking). Recognition requires the text to identify a problem (E08). |
| Recognition without words | `implicit_recognition`, only when evidenced by a revision (`evidenced_by` → attempt) (E05). |
| Tentative doubt about a real error | `error_suspicion` → `suspects` the error (E07). |
| Claimed error where there is none | `false_recognition`, with no link to any error. If it changes a correct value into a wrong one, also `harmful_revision` that `introduces` a new committed error (E07, E12). |
| Several attempts on one error | One outcome per attempt; a failed attempt value is not a new original error unless it makes a *different* mistake (E09). |
| Different valid route to the right value | `successful_alternative_recovery` (E10). |
| Attempt fixes part of the error | `partial_recovery` (E11). |
| Repair of an error others depend on | Resolves only the linked error. Dependents need their own outcomes (E11). |
| Recovery then a new error | Separate events. The trace is still a successful correction (E13). |
| Wrong final answer after a repair | Local recovery stands; the wrong final statement is its own error (E14). |
| Far-apart error and repair | Same annotation as a local one; quote each where it occurs (E15). |
| Cut-off trace | `censored`, never `unresolved_error` (E16). |
| Validity cannot be decided | `uncertain_validity` with commitment `uncertain` (E17). |

## 3. Worked examples

All examples are **synthetic** (hand-written for this rubric), **not human-validated gold annotations**. Their
machine-readable form is `src/selfcorr/annotation/rubric_examples.py`; tests check that each is a valid annotation
and gives the stated population. `[n]` = segment.

| ID | Topic | Text (abridged) | Annotation | Population |
|---|---|---|---|---|
| E01 | original vs propagated | `[0] … 2 + 3 = 6. [1] Then 6 × 2 = 12.` | e1 original; e2 propagated → depends_on e1; both unresolved | error without correction |
| E02 | right answer, invalid steps | `Since 2^3 = 2 × 3 = 6, we get 6 + 3 = 9.` (answer 9 is correct) | two original errors (e2 also depends_on e1), unresolved | error without correction |
| E03 | valid steps, wrong conclusion | `7 × 8 = 56 … 56 - 6 = 50. So the answer is 52.` | only "So the answer is 52." is an error | error without correction |
| E04 | rejected hypothesis | `Suppose x = 2. … that guess fails. Try x = 3 …` | exploration + exploratory error (no outcome) + verification | directly correct |
| E05 | implicit recognition | `9 × 8 = 81. Rewriting, 9 × 8 = 72.` | implicit_recognition evidenced_by the attempt; direct repair | successful correction |
| E06 | explicit recognition | `12 ÷ 4 = 4. Wait, that is wrong: 12 ÷ 4 = 3.` | explicit recognition; direct repair | successful correction |
| E07 | suspicion, false recognition | `Hmm, maybe 5 + 9 is off. Also 3 × 4 = 12 looks wrong, but it is fine.` | suspicion → suspects e1 (left unresolved); false recognition unlinked; total propagates e1 | error without correction |
| E08 | reconsideration vs verification | `Let me double-check: 8 + 5 = 13. Wait, should we add or multiply?` | verification; reconsideration; no error | directly correct |
| E09 | repeated attempts | `15 × 4 = 50 … 15 × 4 = 55 … 15 × 4 = 60` | failed_recovery (1st), successful repair (2nd) | successful correction |
| E10 | alternative recovery | `guessing x = 6. Instead, subtract 3 from both sides: x = 10 - 3 = 7` | implicit recognition; alternative recovery | successful correction |
| E11 | partial and failed recovery | `(3 + 4) × 5 = 8 × 6 = 48 … = 7 × 6 = 42 … 9 + 9 = 17 … 9 + 9 = 19 … total is 61` | partial (e1), failed (e2), propagated total depends_on both | unsuccessful correction |
| E12 | harmful revision | `5 × 6 = 30. Actually, let me redo that: 5 × 6 = 36.` | false recognition; harmful_revision introduces e1 (unresolved) | harmful-revision auxiliary |
| E13 | recovery, then independent error | `3 + 4 = 8. Wait, 3 + 4 = 7. Then 7 × 2 = 16.` | repair of e1; new independent e2 unresolved | successful correction |
| E14 | wrong final answer after recovery | `6 × 4 = 28. No, 6 × 4 = 24. … So the answer is 26.` | repair of e1; final statement is e2 | successful correction |
| E15 | long-distance | error in [0], eight unrelated sentences, `Going back to the first product, 13 × 3 = 39, not 36.` | explicit recognition + direct repair across the gap | successful correction |
| E16 | truncated | `15 + 27 = 41. Let me continue … before` (token cap) | censored outcome | censored |
| E17 | undecidable validity | `The limit equals 1 by the squeeze argument above.` | uncertain_validity (uncertain) | uncertain |

**External illustration (PRM800K, MIT, openai/prm800k `7ecc7947` README).** The step *"I know that
$200,\!000 = 2^5\cdot 10^4 = 2^9\cdot 5^4$."* is rated −1. In our terms it is a committed error, but the −1 alone does
not say whether it is original or propagated, and labelling stopped there (phase 2). Use PRM800K only to calibrate
the validity dimension. ProcessBench (earliest error only) and ReasoningFlow (discourse cues; reflection ≠
recognition, backtracking ≠ recovery) follow the limits recorded in their mappings (D-110).

## 4. Hard cases to record, not resolve by convention

- Onset spread over several sentences: quote the earliest plausible place as `onset_from`.
- Restating a wrong value inside a correction: extra evidence of the error, not a new error.
- Recovery correct for the wrong reason: outcome `uncertain`, with the reason in the rationale.
- Silent switch to a correct method that the text does not show: `uncertain`.
- Ill-posed problem: abstain (`bad_problem`).

## 5. Version history

| Version | Date | Status | Change |
|---|---|---|---|
| rubric-dev-v1 | 2026-11-30 | superseded (development) | Initial rubric (`docs/rubrics/rubric-dev-v1.md`). |
| rubric-dev-v2 | 2026-11-30 | development, not human-validated | Decision table; 17 synthetic worked examples with machine-readable twins; intervention-text guidance. No taxonomy change. |
