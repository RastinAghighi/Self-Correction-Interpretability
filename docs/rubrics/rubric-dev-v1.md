# Development Annotation Rubric — `rubric-dev-v1`

Status: **development rubric, not yet validated by humans.** It operationalizes the approved Batches A–D
(`ANNOTATION_METHODOLOGY.md`, D-094 … D-104) for calibration, pilot annotation and few-shot development. Agreement
has not been measured. Changes are versioned (§6) and are expected after the calibration round. Nothing here changes an
approved decision.

## 1. How to annotate

1. Read the problem and **the whole trace** before labelling anything. Reference material is shown only under the
   configured condition. Alternative valid methods are never errors.
2. Work in three **independent** dimensions. A span may carry events in several dimensions.
   - **Validity:** `original_error`, `propagated_error`, `uncertain_validity`, each with a commitment
     (`committed` / `exploratory` / `uncertain`).
   - **Behaviour:** `exploration`, `explicit_recognition`, `implicit_recognition`, `error_suspicion`,
     `false_recognition`, `reconsideration`, `correction_attempt`, `verification`.
   - **Outcome**, per error: `successful_direct_repair`, `successful_alternative_recovery`, `partial_recovery`,
     `failed_recovery`, `harmful_revision`, `unresolved_error`, `censored`, `uncertain`, `not_applicable`.
3. **Evidence** is the segment number plus the exact quoted text, with the zero-based occurrence when the quote
   repeats inside the segment. Never give character offsets. An event may cite several separate quotes
   (noncontiguous evidence).
4. **Link** events with relations: `depends_on`, `recognizes`, `suspects`, `evidenced_by`, `attempts_repair`,
   `outcome_of`, `realized_by`, `introduces`, `reconsiders`, `verifies`.
5. **Every committed error needs an outcome.** Several attempts on the same error each get their own outcome.
6. **Uncertainty is an answer, not a failure.** Use `uncertain_validity`, commitment `uncertain`, outcome `uncertain`
   or the `annotator_uncertain` flag. If you cannot annotate the trace at all, abstain with a reason. Never force a
   definite label.
7. Describe only what the text shows. Labels never claim internal awareness.
8. Final-answer correctness is checked separately (Math-Verify). Do not let it influence local labels.

## 2. Decision rules for frequent questions

| Question | Rule |
|---|---|
| Is a step wrong, or just a different method? | It is wrong only if it is mathematically invalid as written. Unusual but valid ≠ error. |
| New mistake or inherited one? | It introduces its own mistake → `original_error` (plus `depends_on` if it also builds on an earlier error). It only carries an earlier wrong value forward → `propagated_error` with `depends_on`. |
| Tried and abandoned hypothesis? | An `exploration` event; any wrong claim inside it is `exploratory`, not `committed`. It becomes committed only if later reasoning *uses* it. |
| "Wait", "hmm", "let me check" | `reconsideration` (or `verification` for routine checking). It is not recognition unless the text identifies a problem. |
| Recognition without words? | `implicit_recognition` only when a revision shows it (`evidenced_by` → `correction_attempt`). |
| Model says something is wrong but it was right | `false_recognition`. If it then changes a correct value into a wrong one, also `harmful_revision` `introduces` a new `original_error`. |
| Repair of an error that others depend on | The repair resolves only the error it is linked to (`outcome_of`). Dependents stay unresolved unless they are repaired too. |
| Correct result by a different route | `successful_alternative_recovery`, linked to the error it bypasses. |
| Trace ends (token cap) before a resolution | `censored` (incomplete traces only). |
| Two errors, one fixed, one not | Two error events with their own outcomes. Never merge them into one trace-level verdict. |

## 3. Worked examples (synthetic)

Segments follow `paragraph-sentence-v1`. `[n]` is the segment number.

**A. Direct repair with explicit recognition.**
`[0] We compute 3 + 4 = 8. [1] Wait, 3 + 4 = 7, not 8. [2] So the answer is 7.`
- `e1 original_error` (committed): `[0] "3 + 4 = 8"`, plus `[1] "not 8"` as a second quote if you want to mark the
  restated wrong value.
- `r1 explicit_recognition` `[1] "Wait,"` → recognizes e1.
- `a1 correction_attempt` `[1] "3 + 4 = 7"` → attempts_repair e1.
- `o1 successful_direct_repair` `[1] "3 + 4 = 7, not 8."` → outcome_of e1, realized_by a1.

**B. Implicit recognition.**
`[0] 4 × 4 = 8. [1] 4 × 4 = 16 because four fours make sixteen.`
Here `e1` is the original error and `a1` the correction attempt in [1]. `i1 implicit_recognition` is evidenced_by a1
and recognizes e1. `o1` is a direct repair. Do not add explicit recognition: no words say "wrong".

**C. Failed correction attempt.**
`[0] 12 × 3 = 34. [1] Let me recheck: 12 × 3 = 35.`
`e1` is committed. `a1` attempts_repair e1. `o1 failed_recovery`: outcome_of e1, realized_by a1. The value 35 is
still wrong. Do not label it a second `original_error` unless it introduces a *different* mistake.

**D. Harmful revision.**
`[0] 5 × 6 = 30. [1] Actually, let me redo that: 5 × 6 = 36.`
- `f1 false_recognition` `[1] "Actually"` (no real error is recognized).
- `a1 correction_attempt` `[1] "5 × 6 = 36"`.
- `e1 original_error` (committed) `[1] "5 × 6 = 36"`.
- `h1 harmful_revision` → introduces e1, realized_by a1.
- e1 still needs its own outcome (here `unresolved_error`).

**E. Rejected exploratory hypothesis.**
`[0] Suppose x = 2. [1] Then 2·2 = 4 ≠ 6, so that doesn't work. [2] So x = 3.`
`x1 exploration` `[0] "Suppose x = 2."`. No committed error: the hypothesis is tested and rejected. If you mark
`x = 2` at all, it is an `original_error` with commitment `exploratory`.

**F. Propagated error and partial repair.**
`[0] 2 + 3 = 6. [1] Then 6 × 2 = 12. [2] No, 2 + 3 = 5.`
- `e1` original error in [0].
- `e2 propagated_error` in [1], which depends_on e1.
- The repair in [2] is `successful_direct_repair` of **e1 only**.
- e2 needs its own outcome: `unresolved_error` unless the trace redoes 5 × 2.

**G. Multiple independent errors.**
`[0] 2 + 3 = 6. [1] No, 2 + 3 = 5. [2] Then 5 + 4 = 10. [3] Hold on, 5 + 4 = 9.`
There are two original errors, each with its own recognition, attempt and successful repair. They are not linked by
`depends_on`.

**H. Truncated trace.**
`[0] 15 + 27 = 41. [1] Let me continue checking each digit carefully, the tens first and then the ones, before`
(token cap).
`e1` is committed. `x1 censored` is outcome_of e1. Never `unresolved_error`: the trace was cut off.

**I. Verification without an error.**
`[0] 8 + 5 = 13. [1] Wait, let me double-check: 8 + 5 = 13.`
`v1 verification` (and optionally `reconsideration`). There are no error events. This is a directly correct trace.

**J. Long-distance correction.** An error in an early paragraph, repaired many paragraphs later after unrelated work,
is annotated exactly like example A. Quote the error where it occurs and the repair where it occurs. The distance
matters only for analysis.

## 4. External examples used for calibration (where licences and schemes allow)

- **PRM800K** (MIT; openai/prm800k `7ecc7947`). Labellers rated each step −1/0/+1. The repository README example
  rates the step *"I know that $200,\!000 = 2^5\cdot 10^4 = 2^9\cdot 5^4$."* as −1. In our terms that step contains a
  committed error. The −1 alone does **not** tell you whether it is original or propagated, and nothing after it may
  be assumed wrong: phase 2 labelling stops at the first error. Use PRM800K steps to calibrate the validity
  dimension only.
- **ProcessBench** (data Apache-2.0). It labels only the earliest erroneous paragraph. Use it for independent judge
  evaluation of error *localization* (reserved role, D-112), never for recovery labels.
- **ReasoningFlow** (data Apache-2.0). Its discourse labels illustrate behaviour cues. A `reflect:negative` edge is
  *not* recognition of a real error, and `plan:backtrack` is *not* recovery. Only its 31 human-annotated traces may
  serve as calibration examples (role policy).
- Calibration examples must come from the `calibration` role of the external partition, or from human-reviewed
  natural traces. Independent-evaluation records are never shown during calibration (D-112).

## 5. Difficult edge cases (record them; do not resolve by convention)

- An error whose onset is spread over several sentences: quote the earliest plausible place as `onset_from`.
- A restatement of a wrong value inside a correction sentence: give it as extra evidence of the error, not as a new error.
- A recovery that is correct for the wrong reason: mark the outcome `uncertain` and explain in the rationale.
- A model that silently switches to a correct method: alternative recovery only if the switch is visible in the text.
  Otherwise mark it `uncertain`.
- An ambiguous problem statement: abstain with the reason `bad_problem`.

## 6. Version history

| Version | Date | Status | Change |
|---|---|---|---|
| rubric-dev-v1 | 2026-11-30 | development, not human-validated | Initial human-facing rubric for Batches A–D; worked examples A–J; external calibration guidance. |

Rubric changes are triggered by adjudication findings. Each change gets a new version, and the adjudication
records that motivated it cite that version in `rubric_change_refs`.
