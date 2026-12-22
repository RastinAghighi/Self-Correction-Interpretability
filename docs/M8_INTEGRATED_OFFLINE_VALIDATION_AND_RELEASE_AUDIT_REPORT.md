# M8 Integrated Offline Validation and Release Audit Report

Stage 6, checkpoint M8. Date: 2026-12-21. Owner decisions M8-D1..M8-D12 = D-322..D-333; engineering choices D-334..D-345
(`docs/RESEARCH_DECISIONS.md`).

M8 implementation complete. M8 offline verification complete. Independent acceptance pending. Owner publication pending.
**Scientific production NO-GO.**

Sections 1-32 describe M8 as first submitted. The independent review found seven defects (C1-C7); section 33 records their
correction (M8.1) and takes precedence where it differs, in particular from sections 12-14, 18-20, 24-27, 31 and 32.
Section 34 records the correction of one further finding (M8.2, R1) and takes precedence over 33.6 and 33.9 for resumed
rounds.

Words used for evidence: *measured* (observed in a recorded run), *calculated* (arithmetic from stated inputs),
*estimated*, *unverified*. Everything measured here is offline, on a CPU, with synthetic data.

## 1. Starting repository state and baseline

- Branch `activations`, HEAD `3b2731e849d60010509f1b625da804219e47240e`, equal to its remote branch; no staged or modified
  file. Its 456 reviewed files are identical to the accepted M7.3 package. One unrelated untracked local file was left
  untouched and is excluded from every inventory.
- Baseline before any change (measured): 1840 passed, 1 skipped, 21 deselected, exit 0, 805.63 s.
- D-322 and later identifiers were unused.

## 2. Requirements and scope

M8 integrates and tests what M1-M7 built, corrects demonstrated defects narrowly, and adds the missing trusted
authorization. It does not change methodology, thresholds, populations, capture, storage formats or retention. Not
performed: pretrained weights, GPU, paid or remote services, real data, human annotation, judge acceptance, classifier or
SAE training, steering, density comparisons, activation release or deletion, owner credential enrolment.

## 3. Traceability of D1-D12

| Decision | Implementation | Verification | State |
|---|---|---|---|
| D1 acceptance (D-322) | `validation/acceptance.py` | `test_m8_freshness_and_release.py` | implemented, offline validated |
| D2 workflows (D-323) | `testing/m8_fixtures.py` | `test_m8_workflow_a.py`, `test_m8_integrated.py` | offline validated |
| D3 lineage (D-324) | `validation/lineage.py` | same two files | implemented, offline validated |
| D4 invariants (D-325) | tests only | `test_m8_invariants.py`, `test_m8_integrated.py` | offline validated |
| D5 readiness (D-326) | `contracts/operation_readiness.py` | `test_m8_readiness.py` | corrected, offline validated |
| D6 authorization (D-327) | `authorization/`, `contracts/execution_plan.py` | `test_m8_authorization.py` | mechanism validated with disposable keys; owner identity not enrolled |
| D7 freshness (D-328) | `validation/freshness.py` | `test_m8_freshness_and_release.py` | implemented, offline validated |
| D8 leakage (D-329) | `validation/leakage.py` | `test_m8_integrated.py` | implemented; retrieval recall is empirical and open |
| D9 recovery (D-330) | `testing/m8_crash.py` | `test_m8_recovery.py` and the tests of section 16 | validated for process termination |
| D10 resources (D-331) | `validation/preflight.py`, `research/authorized_rounds.py` | `test_m8_budget_and_preflight.py`, `test_m8_recovery.py` | validated; production figures unverified |
| D11 release (D-332) | `scripts/release_inventory.py` | `test_m8_freshness_and_release.py` | implemented; publication pending |
| D12 completion (D-333) | `docs/IMPLEMENTATION_ROADMAP.md` | section 30 | documented |

## 4. Architecture and integration

Two packages were added. `selfcorr.authorization` verifies signed owner plans and accounts for one execution.
`selfcorr.validation` holds read-only audits and estimates. `research.authorized_rounds` connects the existing round
controller and the ledger; neither depends on the other. Nothing replaces an existing store, validator or readiness
vocabulary. See "M8 integrated offline validation" in `docs/ARCHITECTURE.md`.

Record formats: contracts gained optional fields with defaults, and two new record types (`execution_plan`,
`evidence_decision`). Old records stay readable. One meaning moved: a `storage_round_trip` result now belongs to the
operation `target_storage_validation` (section 11).

## 5. Workflow A: tiny-model mechanics

`test_m8_workflow_a.py` starts from synthetic source files for the discovery and protected datasets and runs the real
preparation, deduplication engine, reference comparison, release, role publication, assignment, generation, capture
hooks, storage, verification, alignment, eligibility, populations, retrieval, weighting, normalization and counters.

| Real | Synthetic |
|---|---|
| every component named above | source texts, admissions, embedder, relationship verdicts, judge replies, judge acceptance basis, model weights (random) |

- No protected, derived, disputed or acceptance question reaches generation.
- Every delivered vector equals an independent full forward of the same model within 2e-5 (numerical, because that
  forward uses no cache).
- The model produces meaningless text. The test expects no natural termination and no correction.

## 6. Workflow B: scripted scientific semantics

Eighteen short reasoning texts with hand-marked spans cover the required situations: successful local correction, directly
correct, active original and propagated invalidity, repaired invalidity, recognition with and without recovery, failure
to recognize, reconsideration of valid and invalid reasoning, verification without reconsideration, unsuccessful
attempts, unnecessary reconsideration, a correct start that became wrong (not a recovery), several errors with one
repaired, uncertain onset, natural termination, truncation and a pending annotation. Human disagreement and adjudication
use the existing human workflow. Missing activations are covered by `test_m7_integrated.py` (Integration B).

An oracle written from the marks alone decides every label. For all processed positions, all annotated stories and all
five tasks the production labels equal the oracle: zero differences (measured). Each task has positive and negative
positions. The tokens are forced through the real tiny model, so capture and storage are genuine.

## 7. Workflow C: P1-P5 through genuine storage

For each task the training population is streamed from the activation store and compared with an independent hook that saw
the same forward passes: values are bitwise equal, and labels, order, weights, membership and absence of the pending trace
match. Payloads of neighbouring positions, other layers and other traces differ, so a substitution would be visible;
substituted bindings are refused. The complete-trace SAE core excludes the truncated trace and includes the complete
trace whose annotation is pending.

## 8. Lineage audit

`audit_lineage` takes any subset of the record sections and an explicit record limit. It re-validates each record, then
checks references, ownership, membership, release and coordinates. Sections that were not supplied are listed as not
examined. The complete chains of both workflows are clean, and planted defects of every main kind are found: dangling
reference, duplicate claim, invalid record, wrong ownership, cross-release use, wrong coordinate map, stale verification.
The audit writes nothing (checked by file sizes and times).

## 9. Independent scientific invariants

| Area | Evidence |
|---|---|
| D4.1 alignment | bitwise equality with same-forward hooks at first, middle and last position of four layers; final layer is before the final norm; the last emitted token has no activation |
| D4.2 causality | positions just before, at, inside and after an onset, exactly at the horizon and one beyond; intervals crossing the horizon; censoring; prefix-invariance of boundaries |
| D4.3 semantics | section 6; trace-level outcome separate from position labels |
| D4.4 weights | `1/n_t`, equal traces, recomputed after filtering; three aggregation values computed by pair enumeration differ as defined |
| D4.5 mathematics | statistics, score, intercept, displacement, controls, ablation and direction against plain arithmetic, three dtypes and batch sizes |
| D4.6 SAE | bottom-k rule recomputed from its definition; every correction outcome changed, reservoir identical |
| D4.7 collection | stage counts against hand counts; the position states of each task partition the processed tokens |
| D4.8 compute | overhead and cost arithmetic; incompatible currency, pairing and workload refused |

Existing tests cover the remaining parts, for example near-zero variance and padding.

## 10. Leakage and isolation

`audit_isolation` checks complete leakage groups over every use and lifecycle, fitted artifacts, protected data and nested
evaluation. Eleven planted violations are each reported by rule. Authorized reuse passes: training with SAE, and judge
development data for classifier training. The balanced evaluation is drawn by its frozen policy, reports its overlap and
is stated not to be a replication.

This enforces known relations. Whether deduplication finds all related questions is an empirical question (D-185).

## 11. Readiness and noncircular corrections

Five validations required their own result before they could run. Each now declares it as a result that dependents need:

| Validation | Its result | Needed by |
|---|---|---|
| execution configuration | batching numerics | pilot |
| human annotation calibration | calibration round | judge development |
| judge development | development benchmark | judge acceptance |
| judge acceptance | acceptance run | supervised corpus release |
| target storage (new operation) | storage round trip | original activation capture |

Conflicting evidence blocks in either order. Subject-model, tokenizer, release and judge identities agree through the
whole prerequisite chain. With complete synthetic evidence and matching structural records, no scientific operation is
executable through the shared gates or any family's own entry check.

## 12. Authorization design and owner workflow

1. A bounded plan is prepared: operation, execution id, reviewed implementation, configuration, models and revisions,
   inventory and release, scope in words, thresholds, policies, limits in seven dimensions, validity, resume policy.
2. The owner reads the rendered text and signs exactly that text once, with their own key, outside this software.
3. The runtime re-renders the text, verifies the signature with the system OpenSSH against the installed public identity,
   and compares every field with what is about to run.
4. The execution proceeds in batches and resumptions within the remaining budget. No repeated confirmation is needed.
5. Any material change, expiry or revocation stops new work. A changed plan needs a new signature.

A production identity is one public key in a fixed system directory outside the checkout that the executing account cannot
write. It is not installed, so every scientific plan is refused. Scientific entry points also still refuse by checkpoint;
enabling one after M8 is a separate reviewed change.

## 13. Threat assumptions

- The owner's private key is not available to the executing account or to any agent working in it.
- An administrator installs and protects the trust directory. The software refuses it when it can write to it.
- The interpreter, this package and OpenSSH are the reviewed ones. A process can always bypass checks in its own code; a
  signature proves consent, it does not confine a process.
- One machine, one process and one ledger. Copying a ledger to a second machine is not detected.
- Production always uses the system clock; a wrong clock affects validity periods.

## 14. Invalidation and reconciliation

Evidence is compared only on the components it depends on. A changed or unstated component makes it stale or unknown; it is
never assumed equal. The implementation identity covers source, configuration, constraint and project files, so a
documentation change invalidates nothing and any source change does. A failure and a pass for the same configuration are a
conflict. Only a signed owner decision that names both and explains the cause resolves it; the failure remains listed.

## 15. Stale-evidence examples

Produced by `assess_freshness` from synthetic evidence. Record references are left out and the unaffected lists shortened:

```
Batching validation
  Status:     STALE
  Reason:     Execution precision changed from FP16 to BF16
  Why:        numerical results at one precision say nothing about another
    Affected:   pilot generation, bulk collection, supervised corpus release, classifier training, steering
              evaluation, sae training, final scientific evaluation
  Required:   Repeat: batched vs unbatched numerics within frozen tolerances
    Unaffected: Classifier results review, Complete deduplication run, Corpus integrity audit, Human annotation
              calibration, Independent acceptance labels, Judge acceptance run, Judge development benchmark, Offline
              test suite, Pinned model file verification, Source inventory validation, Target storage validation,
              ...

Batching validation
  Status:     CONFLICT
  Reason:     1 failed and 1 passing result(s) exist for the current configuration
  Why:        a later pass does not explain an earlier failure of the same configuration
    Affected:   pilot generation, bulk collection, supervised corpus release, classifier training, steering
              evaluation, sae training, final scientific evaluation
  Required:   Find the cause of the failure and record a signed owner decision naming both results
    Unaffected: Classifier results review, Complete deduplication run, Corpus integrity audit, Human annotation
              calibration, Independent acceptance labels, Judge acceptance run, Judge development benchmark, Offline
              test suite, Pilot review, Pinned model file verification, Pretrained capture validation, Source
              inventory validation, Target storage validation, ...

Human annotation calibration
  Status:     STALE
  Reason:     Annotation policy changed from pol-1 to rubric-v3
  Why:        labels were produced under other instructions
    Affected:   judge development, independent judge acceptance, supervised corpus release, classifier training,
              steering evaluation, sae training, final scientific evaluation
  Required:   Repeat: closed calibration round
    Unaffected: Batching validation, Classifier results review, Complete deduplication run, Offline test suite,
              Pinned model file verification, Pretrained capture validation, Source inventory validation, Target
              storage validation, ...
```

## 16. Fault testing

| Scenario | Evidence |
|---|---|
| 1 crash after assignment | `test_m8_recovery.py` (real termination) |
| 2 after generation, before acceptance | `test_m8_recovery.py` (real termination) |
| 3 isolated capture failure | `test_m4_capture_collection.py`, `test_m5p2_grouped_collection.py` |
| 4 unclassified or ambiguous completion | `test_m4_capture_collection.py`, `test_m5_storage_collection.py` |
| 5 storage committed, trace not published | `test_m8_recovery.py` (real termination) |
| 6 corrupted payload | `test_m5_integrity_readers.py`, `test_m6e_retention.py`, `test_m7_integrated.py` |
| 7 stale or inconsistent index | `test_m6a_indexed_store.py`, `test_m6_1_corrections.py` |
| 8 pending annotation across restart | `test_m8_recovery.py` |
| 9 crash around annotation selection | `test_m6_2_integrated.py`, `test_m6b_annotation_integration.py` (real termination) |
| 10 interrupted round admission | `test_m8_recovery.py` (seven stages, real termination), `test_m6_3_integrated.py` |
| 11 backlog or resource pause | `test_m8_budget_and_preflight.py` and the M6 round tests |
| 12 interrupted reservoir or core selection | `test_m6_2_integrated.py`, `test_m6_3_integrated.py` (real termination) |
| 13 interrupted downstream streaming | `test_m8_recovery.py` (real termination) |
| 14 new obligation after a release plan | `test_m1_1_corrections.py`, `test_m6e_retention.py` |
| 15 interrupted authorized accounting | `test_m8_recovery.py`, `test_m8_authorization.py` |

## 17. Recovery equivalence and missingness

For each interrupted collection the resumed result equals an uninterrupted one in roles, order, prompts, tokens, processed
counts, availability and every activation value. An execution that ended before its generation was recorded is repeated
once as a recorded technical retry; a completed generation is never repeated. A further restart executes nothing. For
authorized rounds the admitted questions, acceptances and charged amounts equal the clean run after all seven interruption
points. A consumer killed after two batches continues without a duplicate or a gap.

These results hold for termination of a process, not for an operating-system crash or power loss.

## 18. Resource estimation

Every component is expected, bounded, observed or unknown. An unknown part prevents a "fits" answer.

- Activation payload per processed token (calculated): 32 layers x 4096 x 2 bytes = 262,144 bytes.
- Illustration (calculated, not a plan): 2,000 questions x 1,000 generated tokens = 524,288,000,000 bytes for one copy,
  before metadata, indexes, temporary copies and pending data, and without any assumed compression.
- Memory separates weights, key-value cache, capture buffers, writer queues and transformations. Framework overhead is
  unknown until measured, so tensor payload is never presented as process memory.
- GPU time and money appear only with an observed throughput and a supplied price. No production price is recorded.

## 19. Bounded collection rounds

The approved plan is first compared with the collection environment itself: release, model, revisions and the digest of the
complete execution identity (protocol, sampling and token limits, engine, precision, batching, prompt, capture). Before a
round, its maximum is reserved in every dimension: all permitted attempts at the full token limit. The number of
admitted questions is reduced to what fits. Afterwards actual use is settled from the durable collection history. Token
limits, layers, eligibility, order and targets are inputs of the frozen protocol and cannot be changed by this layer.

## 20. Cumulative budget examples

| Situation (synthetic) | Result |
|---|---|
| limit 100 questions, 60 used, resumed | 40 left |
| limit 3 questions, rounds of 2 | admits 2, then 1, then refuses; each round alone would have fitted |
| killed with 2 questions in flight, limit 3 | 2 stay charged; 1 left until the outcome is established |
| storage limit 250 bytes, 100 bytes per question, round of 4 | admits 2 |
| questions admitted outside the accounting | the next authorized round is refused |

## 21. Retention safeguards

No activation was released or deleted, and no code path was added that could do so. Written data stays charged, and data
that might become releasable is not counted as free. Obligations are part of the lineage audit. Release execution remains
unavailable, and earlier obligation and staleness tests are unchanged.

## 22. Release identity

`scripts/release_inventory.py --write PATH` records file digests, base commit, implementation identity and package
versions outside the repository. After publication, `--verify PATH --commit REV` compares the commit with the reviewed tree.
The published commit is unknown now and recorded as such. The inventory is not part of the tree it describes. The review
package contains the inventory of this tree.

Environment (measured): Python 3.12, Windows; torch 2.14.0 (CPU), transformers 5.20.2, pydantic 2.14, pytest 9.2; exact
versions are in the inventory. Offline seeds and configurations are fixed in the test fixtures.

## 23. Existing defects found and corrected

Each was reproduced on an unmodified copy of the start version.

| Defect | Kind | Correction |
|---|---|---|
| R1 five validations required their own result | genuine defect | D-334 |
| R2 a pass and a failure for the same configuration reported ready | genuine defect | D-326, D-328 |
| R3 a handwritten record reported execution as authorized | previously deferred limitation | D-338 |
| R4 a different model identity passed through an operation that does not bind it | genuine defect | D-336 |
| R5 the shared evaluation and the entry points disagreed about authorization | consequence of R3 | D-338 |

No scientific run was possible through any of them: every entry point refused throughout. Not a defect but documented:
`check_compute_matched` ignores aggregation bases; correcting it belongs to the deferred compute-matched work.

## 24. Existing tests changed

Five test functions asserted what D-326 and D-327 change. No test was removed, skipped or weakened.

| Test | Reason | Safeguard now |
|---|---|---|
| `test_m1_1_corrections.py::test_threshold_evidence_must_match_the_current_threshold` | batching numerics is a result | the threshold still decides whether the result is established |
| `test_m1_1_corrections.py::test_authorization_must_match_scope_and_implementation` | structural records do not authorize | match and mismatch still distinguished; neither authorizes |
| `test_m1_retention_readiness.py::test_pretrained_validation_needs_scientific_evidence_and_explicit_authorization` | same | same |
| `test_m2_roles_readiness.py::test_bounded_validation_permission_is_separate_from_its_results` | same | same |
| `test_m3_generation.py`, one assertion of the generation readiness test | same | same |

`testing/m7_fixtures.real_world` gained two optional arguments; existing uses are unchanged.

## 25. New test evidence

122 new tests in eight files (listed in `docs/TESTING_STRATEGY.md`). They use public interfaces, no mocked validator and no
hand-filled readiness result.

## 26. Final regression

Full suite, alone, `python -m pytest -q -p no:cacheprovider -W default` (measured): 1962 passed, 1 skipped, 21 deselected, 0 failed, no warnings, exit 0, 945.32 s.
The baseline selection is unchanged: 1840 baseline tests plus 122 new ones.

Documentation and hygiene tests were repeated after the last documentation edit (outputs in the review package).

## 27. Resource monitoring

The complete process tree was sampled every second with a 400 MB available-memory threshold.

| Run | Elapsed | Lowest available memory | Highest process-tree working set |
|---|---|---|---|
| baseline | 809.3 s | 1268 MB | 741 MB |
| final full suite | 949.1 s | 909 MB | 924 MB |

The threshold was not reached in either run. Two earlier starts of the final suite did not finish and are not evidence: one
was stopped to add the environment check of section 19, and one was stopped by the operator's tooling after 70 s because the
machine was short of memory. The reported run is a complete run from the beginning.

## 28. Hygiene

No secret, credential, signing key, weight, payload or personal path is in the changed files (scanned). Test keys are
generated inside temporary directories. No earlier review package was changed.

## 29. Limitations and blockers

- Everything is offline evidence of level 1. Levels 2-5 of D-153 have not been performed.
- No owner identity is enrolled, and scientific entry points refuse by checkpoint.
- The D-185 deduplication checkpoint, including retrieval recall, is open.
- Judge acceptance has no authoritative result workflow (D-281); tests use an explicit fixture basis.
- Production storage format, provider and commitment policy, retry limit and capture tolerances are open.
- Capture metadata size at production scale has not been measured.
- Durability after an OS crash or power loss is not established.
- `check_compute_matched` ignores aggregation bases; compute-matched comparison is deferred.
- The implementation identity is conservative: any source change makes implementation-bound evidence stale unless the owner
  signs an equivalence decision.
- The lineage audit checks supplied records only and holds them in memory within the given limit.

## 30. Post-M8 workflow

The order of D-247 is unchanged (`docs/IMPLEMENTATION_ROADMAP.md`): technical validation of the pinned model; pilot of about
2,000 questions; human calibration and adjudication; judge development; judge acceptance; pilot completion and adequacy;
production collection; downstream evaluation. The pilot does not need an accepted judge.

Can proceed in parallel: the D-185 checkpoint, technical validation, target-storage validation and calibration design.
Blocked: the pilot until those validations and a role-assigned release exist; corpus release until the pilot, production
collection and judge acceptance; every step until the owner authorizes it.

## 31. Engineering choices needing attention

These were not specified by the owner:

1. OpenSSH signatures and the fixed production trust directory (D-338).
2. The new operation `target_storage_validation` (D-334).
3. An unstated dependency invalidates evidence once the current context states it (D-335).
4. The per-question reservation is every permitted attempt at the full token limit, so an unset retry limit cannot be
   budgeted (D-342).
5. A plan's configuration digest for collection is the digest of the complete execution identity (D-342).
6. Work already finished can be settled after an approval expires (D-339).
7. Exactly one trusted identity; replacing it is an administrator action.

## 32. Acceptance checklist and recommendation

| Item | State |
|---|---|
| D1-D12 implemented and traced | yes |
| Baseline tests preserved | yes, five functions changed as listed |
| Defects reproduced before correction | yes |
| Complete final full suite | yes |
| Scientific operation executable | none |
| Independent acceptance | pending |
| Owner publication | pending |

Offline outcome by area:

```
Regression integrity: PASSED - complete suite: 1962 passed, 1 skipped, 21 deselected, exit 0
Integrated workflows: PASSED - workflows A, B and C through public interfaces
Evidence lineage: PASSED - complete chains clean; planted defects found
Independent scientific invariants: PASSED - independent oracles agree
Operation-specific readiness: PASSED - noncircular; nothing scientific executable
Trusted authorization verification: PASSED - mechanism verified with disposable identities; no owner enrolled
Evidence freshness and conflicts: PASSED - stale, missing, modified, failed and conflicting evidence explained
Leakage protection: PASSED - known relations enforced; recall stays empirical (D-185)
Failure and recovery: PASSED - fifteen scenarios; process termination only
Resource preflight: PASSED - bounds, unknowns and cumulative budgets
Release reproducibility: PASSED - reviewed inventory and comparison procedure; publication pending
Documentation and transition readiness: PASSED - current documents updated; D-247 and D-185 preserved
Offline validation level 1: complete
```

Recommendation: submit M8 for independent review. This report does not accept M8 or Stage 6.

## 33. M8.1 independent review corrections

M8.1 corrective implementation complete. M8.1 offline verification complete. Independent re-review pending. **Scientific
production NO-GO.** Engineering decisions D-346..D-353; no owner decision and no scientific definition changed.

### 33.1 Baseline and source identity

- Branch `activations`, HEAD `3b2731e849d60010509f1b625da804219e47240e`, nothing staged. The working tree was byte-identical to
  the submitted M8 package, whose implementation identity is `impl-716c930a84f9a4afed67e33911f1b32040c57dc12c82d959fdbc60c7674bc3b5`.
- The implementation identity of the corrected tree is in `implementation_identity.txt` of the review package.
- The original package and the unrelated untracked local file are unchanged.

### 33.2 Reproduction and results before and after (measured)

One script with the same public calls ran on both versions. Every finding was reproduced; none was only a changed interface.

| Finding | Submitted M8 | M8.1 |
|---|---|---|
| C1 | with a limit of 10 questions, a second directory granted another 10 | refused: the execution is registered with its directory |
| C2.1 | a superseded session reserved and settled | refused, and closing it changes nothing |
| C2.2 | a session opened after revocation; an outstanding round then admitted 2 questions and ran 2 attempts | opening refused; the round reports `not_authorized` with 0 admitted and 0 attempts |
| C3 | with every report missing, freshness said UNKNOWN but the pilot was ready; removing "precision" from the context turned an unestablished result into a pass | the pilot is not ready; the result stays unestablished |
| C4 | the validation run was ready without any tolerance | blocked, and the blocker names the tolerance |
| C5.1 | 12 bytes were said to fit 12 bytes of space; zlib level 6 wrote 21 | not established without a storage configuration; with one, the bound is at least the written size |
| C5.2 | 512 bytes in the preflight, 12 in the proposed limit | one definition, equal results |
| C5.3 | 1 byte per question was accepted | refused where activations are stored, before anything is admitted |
| C6 | another frame, order, horizon, task, adequacy rule, backlog limit or operation ran | refused with nothing reserved, admitted or run |
| C7.1 | complete with 1 area passed and 11 not applicable | not complete |
| C7.2 | an omitted position, an omitted member and a flipped label were clean after recomputing identities | each is reported |

Narrower than reported: in C3, freshness already recognised missing reports, so the defect was the disagreement between
the two evaluations. In C4, the other four results of D-334 already required their thresholds or protocols first. In
C5.3, a scripted test environment without activation storage has no physical size to compare with: there the bound is the
one in the signed plan, and the value object itself still accepts any number.

### 33.3 Additional defects found while correcting

1. A round interrupted after admission and closed by a pause later admitted a full new batch under the same reservation.
   It now completes only what it admitted.
2. A question whose attempt was cut off was committed as final when it was reconciled under a pause, although a retry was
   permitted, and was never resumed. It now stays unfinished and resumes. This is in the M6 controller and matters here
   because an expired or revoked approval acts as a pause.

### 33.4 Implementation changes

New: `contracts/evidence_support.py`. Changed: `authorization/` (`trust`, `verify`, `ledger`), `research/authorized_rounds.py`,
`research/rounds.py`, `contracts/operation_readiness.py`, the readiness entry points of deduplication, generation and
research, `validation/` (`freshness`, `preflight`, `lineage`, `acceptance`) and two bound functions in `activations/store/`.
No stored format, encoding or existing record identity changed.

### 33.5 Ledger identity (C1)

The trusted configuration, not the caller, determines the accounting location. The first launch registers execution, plan
and directory. An alias of the directory is the same ledger; a copy is not. Missing accounting is refused and never
recreated, so resuming needs the original records. In production an administrator prepares one more directory
(`C:/ProgramData/selfcorr/accounting` or `/var/lib/selfcorr/accounting`). It does not exist now.

### 33.6 Session ownership and recovery (C2)

| Situation after termination (measured, real child process) | Approval revoked: model forwards | Reservation of 2 questions |
|---|---|---|
| after reservation, before the round, or after admission | 0 | stays charged |
| after collection, after the first commitment, or before settlement | 0 | settled from the durable records |
| one of two questions generated, the other cut off | 0 | stays charged |

When the approval is valid again, every case ends with the same admissions, acceptances and charges as an uninterrupted
run, except that the attempt that was cut off is charged in addition. The same rules apply after expiry.

### 33.7 Evidence integrity (C3)

A report carries one line naming the result it documents (`subject_line`). A missing, modified, unidentified or foreign
report leaves the result unestablished, blocks its dependents, and is explained with the action needed. Unrelated
operations are unaffected. A valid owner approval does not replace it. `structurally_ready` keeps the former evaluation
of records alone and enables nothing.

### 33.8 Predetermined criteria (C4)

| Tolerance | Result | The run may be performed | Dependents |
|---|---|---|---|
| missing | none | no | blocked |
| approved | none | yes | blocked |
| approved | failed | yes, as an authorized repetition | blocked |
| approved | passed | yes | eligible |
| changed | passed under the earlier value | after the new value is approved | blocked |

Contradictory or wrongly bound tolerance approvals block. No tolerance was selected.

### 33.9 Logical and physical storage bounds (C5)

The largest encoded size is computed for each block and the worst way of splitting rows into blocks. It was compared with
actual output of all supported codec levels on incompressible data. Measured in authorized rounds with the tiny model and
real storage, see `storage_bounds_and_measurements.txt` in the review package. The shard manifests, journals, indexes and
records are metadata: their allowance is declared in the signed plan and checked against measured use after each round.
That check comes after the fact: one round can exceed a wrong allowance before admission stops.

### 33.10 Signed collection identity (C6)

The signed text shows, for example, "4 questions in predetermined order" with the frame digest and "P3 within 64 tokens".
The total byte bound of the controller stays operational: the signed storage limit governs.

### 33.11 Exhaustive lineage (C7.2)

Expected membership comes from the population and eligibility records and, in the test, equals the hand-marked spans of the
stories. A set is `exhaustive_membership_established` only if nothing remained open. The audit does not decide whether a
population contains every trace it could have contained, and does not derive labels again from the annotation text.

### 33.12 Mandatory areas (C7.1)

All twelve areas must pass. Subordinate checks may be inapplicable with a reason.

### 33.13 Integrated evidence

| Workflow | Test |
|---|---|
| A authorization, ledger, recovery | `test_m81_recovery.py` |
| B evidence integrity | `test_m81_evidence_integrity.py` |
| C predetermined thresholds | `test_m81_evidence_integrity.py` |
| D storage | `test_m81_storage_rounds.py` |
| E collection identity | `test_m81_collection_identity.py`, `test_m81_storage_rounds.py` |
| F lineage and acceptance | `test_m81_lineage.py`, `test_m81_acceptance.py` |

### 33.14 Existing tests changed

No test was removed, skipped or weakened. All changes are marked `M8.1` in place.

| Test file | Contradiction | Change |
|---|---|---|
| `test_m1_1_corrections.py`, `test_m1_retention_readiness.py`, `test_m2_roles_readiness.py`, `test_m3_generation.py`, `test_m8_authorization.py` | expected readiness from records whose reports never existed (C3) | intact reports are supplied; the first file also approves a tolerance (C4) |
| `test_m8_readiness.py` | the same; one test relied on fixtures that state no component | intact reports; that test uses explicitly silent evidence |
| `test_m8_freshness_and_release.py` | the same; report text did not name its result | intact reports; the text names it |
| `test_m8_budget_and_preflight.py`, three tests | a "fits" answer and a plan limit without a codec (C5); an outdated bound was accepted for a longer token limit | storage configuration and metadata stated; the earlier refusal is asserted as well |

The changed M1-M3 files follow from the corrected evidence contract. Shared fixtures now state evidence components and
write real reports, and the authorized-round fixture signs the complete collection identity.

### 33.15 New tests

127 new tests in eight files (`docs/TESTING_STRATEGY.md`). They use public interfaces, real signatures, real process
termination and real encoded payloads.

### 33.16 Final regression

Full suite, alone, `python -m pytest -q -p no:cacheprovider -W default` (measured): 2089 passed, 1 skipped, 21
deselected, 0 failed, no warnings, exit 0, 1237.90 s.
All 1962 tests of M8 are still present. Documentation and hygiene tests were repeated after the last documentation edit.

### 33.17 Resource monitoring

The complete process tree was sampled every second with a 400 MB available-memory threshold. Suites ran one after another.

| Run | Result | Elapsed | Lowest available memory | Highest process-tree working set |
|---|---|---|---|---|
| focused M8.1 unit tests | 97 passed | 45.7 s | 2357 MB | 349 MB |
| integrated M8.1 tests | 30 passed | 153.3 s | 1939 MB | 740 MB |
| M8 and directly affected earlier tests | 244 passed | 287.5 s | 1936 MB | 790 MB |
| final full suite | 2089 passed | 1241.6 s | 1155 MB | 773 MB |

The threshold was not reached and no run was interrupted. During development small focused tests ran in parallel; they are
not counted as evidence.

### 33.18 Limitations

- Everything in section 29 still applies.
- Someone who controls the executing account can delete the registration and the ledger together, or change the software.
  The accounting prevents mistakes and unapproved reuse; it does not confine a hostile process.
- One machine only. A second machine has another accounting location and is not detected.
- Locks and exclusive publication were tested for process termination, not for an operating-system crash or a network
  file system.
- Codec bounds hold for the installed standard-library codecs and were measured on this platform.
- Free space is measured before a round and can be used by other programs meanwhile.
- The lineage audit still holds the supplied records in memory within its limit.

### 33.19 Engineering choices for review

1. The fixed production accounting directory is separate from the trust directory, because the executing account must
   write to it (D-346).
2. A report must contain a line that names its result, which future validation reports have to include (D-348).
3. Metadata is a declared allowance in the signed plan rather than a formula (D-350).
4. Use above a reservation stops the execution until a corrected plan is approved (D-350).
5. The collection identity is stored in the existing `policies` field, so the plan format is unchanged (D-351).
6. When nothing was admitted and the approval has ended, the reservation stays charged instead of being settled at zero
   (D-347).

### 33.20 Updated acceptance checklist

| Item | State |
|---|---|
| C1-C7 reproduced on the submitted version | yes |
| C1-C7 corrected with regression tests | yes |
| Existing tests preserved | yes, changes listed in 33.14 |
| Complete final full suite | yes |
| Twelve areas passed offline | yes (`offline_acceptance.txt` in the review package) |
| Scientific operation executable | none |
| Independent re-review | pending |
| Owner publication | pending |

Recommendation: submit M8.1 for independent re-review. This report does not accept M8.1 or Stage 6.

## 34. M8.2 correction of finding R1: free space when interrupted work resumes

M8.2 correction complete. M8.2 offline verification complete. Independent review pending. **Scientific production NO-GO.**
Engineering decision D-354. The independent review accepted the corrections C1-C7, and the owner accepted the six choices
in 33.19; neither was reopened.

### 34.1 Baseline

Branch `activations`, HEAD `3b2731e849d60010509f1b625da804219e47240e`, nothing staged. All 491 files were identical to the M8.1
release inventory. Accepted baseline: 2089 passed, 1 skipped, 21 deselected.

### 34.2 Defect and reproduction (measured)

A new round measured the free space before it reserved anything. A round that found an outstanding reservation continued
without measuring. One script ran the public round interface on both versions, with a disposable signed approval, the M6
controller, the tiny model and a real M5 store. Each case reserves two questions with ample space, is interrupted, and
resumes with zero free bytes.

| Interrupted | M8.1: measurements / forwards on resume | M8.2 on resume | M8.2 after space is restored |
|---|---|---|---|
| after the reservation | 0 / 2 | 1 / 0, `insufficient_storage`, nothing admitted | 2 forwards, one reservation |
| after the admission | 0 / 2 | 1 / 0, `insufficient_storage`, 2 admitted | 2 forwards, one reservation |
| during the second question | 0 / 1 | 1 / 0, `insufficient_storage`, 2 outstanding | 1 forward, one reservation |
| after generation, before settlement | 0 / 0, settled | 0 / 0, settled | not applicable |

A new round with zero free bytes was, and is, refused.

### 34.3 Root cause

The measurement was part of computing how many questions a new reservation may cover. The branch for an outstanding
reservation skipped that computation, because its accounting was already settled. The accounting reservation was thereby
taken as proof of disk space, which other programs can use in the meantime.

### 34.4 Corrected behaviour

| State when resumed | Behaviour |
|---|---|
| Reserved, nothing admitted | the whole reservation and the staging space must be free; otherwise the controller is not called |
| Admitted, not started or partly executed | what may still be written and the staging space must be free; otherwise finished questions are reconciled without a forward and the rest waits |
| No generation remaining | reconciled and settled, no measurement |
| Space short | status `insufficient_storage` with the measured and required bytes; a later call continues under the same approval and reservation |
| Approval expired or revoked, session superseded | as in 33.6; free space is not considered |

The controller records the pause with its existing pause mechanism (D-285), so its record names an owner pause whose detail
states the missing disk space. Repeating a pause adds no record.

### 34.5 Remaining physical storage

Nothing admitted: the reserved bytes. Otherwise the sum of:

- for each unfinished question, its bound (all attempts, metadata, all copies) less one encoded payload for every attempt
  already dispatched. An interrupted attempt is never continued, so it writes nothing more;
- for each finished question of the reservation, its further copies, if more than one copy is planned.

The free space measured now already excludes what was written, so written bytes are not subtracted a second time. The
metadata allowance is not reduced, because metadata already written cannot be assigned to a question with certainty. An
attempt counts as finished only with readable completion evidence. The staging bound of D-350 is added once.

Measured example (two questions, `zlib:6`, 251,648 bytes per question of which 200,000 metadata):

| Interrupted | Reserved | May still be written | Staging | Required free | One byte less | Exactly |
|---|---|---|---|---|---|---|
| after the reservation or admission | 503,296 | 503,296 | 8,388,608 | 8,891,904 | paused | ran |
| during the second question | 503,296 | 225,824 | 8,388,608 | 8,614,432 | paused | ran |
| after generation | 503,296 | 0 | not needed | 0 | not applicable | settled |

If the work has already stored more than was reserved, its bound is disproved and the remaining need is not established.
The round then pauses for an owner review, whatever the free space.

### 34.6 Partly completed work

Finished questions are committed once and keep their stored activations. A generation that was cut off is recorded as a
technical failure and is retried only when the round continues, within the approved attempts. The reservation is settled
once, when all its questions are finished.

### 34.7 Settlement without new work

Settlement and reconciliation write small records and need no space for a collection round. Their files are published
completely or not at all; if the disk is entirely full, the write fails, nothing is lost and the call can be repeated.

### 34.8 Authorization and accounting

The approval, limits, sessions and cumulative use are unchanged. A pause creates no reservation, releases none and settles
only finished work. Restored space does not help an expired or revoked approval, a superseded session or an exhausted
authorization. Token limits, layers, positions, codec, tasks, order and retention are not inputs of the new check.

### 34.9 Tests

`tests/end_to_end/test_m82_storage_recovery.py` has 16 cases. All use the real M5 store, M6 controller and M8.1 ledger; most
use a killed child process. They compare admissions, forwards, attempts, shard bytes and ledger records, and the resumed
results with an uninterrupted run (tokens and every stored vector). No existing test was changed; all 2,089 earlier test
identifiers are still collected. The test support `testing/m81_fixtures.py` can now also terminate during a question.

### 34.10 Final verification

Suites ran one after another, each alone, under the 400 MB available-memory threshold.

| Run | Result | Elapsed | Lowest available memory | Highest process-tree working set |
|---|---|---|---|---|
| focused R1 tests | 16 passed, exit 0 | 152.0 s | 2523 MB | 714 MB |
| relevant M6.3, M8 and M8.1 tests | 156 passed, exit 0 | 219.6 s | 1656 MB | 717 MB |
| full suite | 2105 passed, 1 skipped, 21 deselected, 0 failed, no warnings, exit 0 | 951.0 s | 2454 MB | 939 MB |

No run was interrupted. After the full suite only this table was filled in; the documentation and hygiene tests were then
run again. During development small focused tests also ran in parallel; they are not counted as evidence.

### 34.11 Limitations

- Free space is measured when a call starts. Another program can use it during the round, as with a new round.
- The requirement is an upper bound: a pause can occur although the remaining work would have fitted.
- Work that stored more than its reservation cannot continue without an owner review.
- A process killed during a generation leaves the collection's exclusive lock (behaviour since M3). An operator who has
  established that the process ended must break it before resuming; the authorized round does not do this itself.
- Free space was simulated. No disk was filled, and only process termination was tested.
- The limitations in 33.18 still apply.

Recommendation: submit M8.2 for independent review of R1. This report accepts neither M8 nor Stage 6.
