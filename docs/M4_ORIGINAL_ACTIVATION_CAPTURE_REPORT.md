# M4 — Original Activation Capture: Implementation Report

> **M4.1 (2026-12-05):** the independent source review found six issues (C1-C6); they are corrected and documented in
> section "M4.1 — Independent source-review corrections" at the end of this report. Where the original sections below
> describe superseded behaviour (blanket isolation of decoder-invocation anomalies, the failure-classification table,
> the EOS example), they have been corrected in place and marked "M4.1".

Date: 2026-12-05. Branch `activations`, base HEAD `3c1beb21812952625f0cb360749e5cf3ac8f963f`. Offline, random-weight
tiny CPU fixtures only. Nothing in this milestone loads a pretrained model, downloads data or tokenizers, uses a GPU or
runs production collection. No git write was performed (owner performs all commits).

## 1. Executive summary

M4 adds failure-aware original activation capture to the existing Transformers natural-generation path. During the same
prefill/decode forwards that produce the tokens, forward hooks on the actual decoder blocks copy `resid_post` (decoder
block output, before the final RMSNorm) for every expected (layer, position) coordinate into a bounded in-process sink,
under a per-forward stage/commit/quarantine transaction. Each attempt gets a `CaptureManifest` (v2) bound to its trace,
attempt and completion record. The seven owner decisions are recorded as D-208, D-209, D-215, D-211, D-216, D-217 and
D-214; engineering choices as D-210, D-212, D-213, D-218; D-198's temporary M3.1 behaviour is partially superseded.

Key behaviour: a completed, compliant, integrity-validated generation is accepted regardless of capture outcome when the
only failures are explicitly isolated capture-only failures (capacity, write rejection, staged-data modification;
M4.1: a missing/duplicate decoder invocation is no longer isolated); its partial capture is preserved and labelled. Any other observer failure fails closed exactly as in
M3.1. Nothing is retried automatically. Tensors are not written to durable storage (M5).

Result: focused M4 tests 59 passed; full offline suite see section 15. Ready for independent offline review. Scientific
production: **NO-GO**.

## 2. Baseline verification

* Branch `activations`, HEAD `3c1beb2` ("update transformers generation pipeline"), as expected.
* Working tree at start: clean except an untracked file named `tatus --short` (a stray user file; left untouched and
  excluded from the review package).
* Environment: Python 3.12.10, torch 2.14.0+cpu, transformers 5.20.2 (existing `.venv`; nothing installed).
* Baseline suite: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider` → 1016 passed, 1 skipped, 21 deselected,
  exit 0 (139.72 s).
* Inspected installed Transformers: `LlamaDecoderLayer.forward` returns a bare `torch.Tensor`; `LlamaModel` applies
  `self.norm` after the layer loop; with `output_hidden_states=True` the last entry is replaced by the post-norm
  `last_hidden_state`. Hence `hidden_states[L+1]` equals block L output for L < N-1 only.

## 3. Approved decision mapping

| Owner decision | Register | Implementation |
|---|---|---|
| D1 independent generation acceptance | D-208 | `natural._check_capture_evidence`, completion v2, `accepted_capture_incomplete`; same validator at completion, recovery, resume, marker and audit |
| D2 failure isolation / conditional continuation | D-209 | `activations.capture.ISOLATED_REASONS`, `ObservationFailureRecord`, engine `isolated_failure` observation, `ObserverHookError` |
| D3 partial preservation | D-215 | manifests keep exact captured sets; `incomplete`/`failed` never relabelled; never primary-eligible |
| D4 capture-related retries | D-211 | `failed_technical(capture_failure)` awaits policy; D-196 still OPEN |
| D5 replay provenance distinct | D-216 | failures/missing only for `original_generation`; no replay engine |
| D6 policy-relative completeness | D-217 | `build_capture_manifest` expected set, exclusions, `not_applicable`, `not_observed` dtype |
| D7 failure-related selection-bias evidence | D-214 | `activations.missingness`, failed-attempt `partial_generation`/`capture_evidence` |

Engineering: D-210 (manifest/trace/completion v2), D-212 (bounded in-process sink, no durable tensors), D-213 (plan fixed
before execution, physical policies only), D-218 (capture point and coordinate binding).

D-198 → **PARTIALLY_SUPERSEDED** by D-208, D-209, D-211. Superseded: blocking of every completed generation with a failed
observation (now only unclassified failures block) and the deferrals answered by D-209/D-211. Remains in force: separate
evidence, no erasure/fabrication, never marked complete, never primary-eligible by itself, M3.1 handling of unclassified
failures. D-195, D-199, D-202 and D-207 are unchanged.

## 4. Actual inspected implementation architecture

Reused unchanged in shape: `DecodingSession` forward lifecycle (D-203), `ForwardContext`/`RowForward` (row, cache row,
tensor column, logical positions, segment, execution phase), row compaction (D-197), `ForwardFailure`/`SessionSummary`,
`check_generation_acceptance` (D-202), protocol-scoped store (D-199), model authorization (`authorize_offline_model`,
D-200). M4 adds one observer implementation (`OriginalActivationCapture`) behind the existing observer seam and the
store/acceptance extensions for capture evidence. See `docs/ARCHITECTURE.md` "M4 original activation capture".

## 5. Files added and modified

Added:
* `src/selfcorr/activations/capture.py` — policy check, config/plan digest, bounded sink, observer, manifest builder,
  validator.
* `src/selfcorr/activations/missingness.py` — per-attempt missingness evidence and summary.
* `src/selfcorr/testing/capture_fixtures.py` — tiny sessions, independent recorder, cache-free recompute.
* `tests/unit/test_m4_capture_runtime.py` (14), `tests/unit/test_m4_capture_failures.py` (24),
  `tests/unit/test_m4_capture_contracts.py` (8), `tests/end_to_end/test_m4_capture_collection.py` (13).
* `docs/M4_ORIGINAL_ACTIVATION_CAPTURE_REPORT.md` (this file).

Modified:
* `src/selfcorr/contracts/capture.py` — manifest v2, `ObservationFailureRecord`, `TRACE_CAPTURE_STATE`, v1→v2 migration.
* `src/selfcorr/contracts/reasoning_trace.py` — trace v2 capture states, v1→v2 migration.
* `src/selfcorr/generation/engine.py` — attach phase, hook-failure origin, `isolated_failure`, partial evidence, capture
  executor wiring.
* `src/selfcorr/generation/natural.py` — capture identity, manifest publication, completion v2, D-208 acceptance,
  failure evidence, measurements.
* `src/selfcorr/testing/generation_fixtures.py` — `capture_policy`, capture options on protocol/environment fixtures.
* `docs/RESEARCH_DECISIONS.md`, `docs/ARCHITECTURE.md`, `docs/IMPLEMENTATION_ROADMAP.md`, `docs/TESTING_STRATEGY.md`.

## 6. Capture interfaces and data flow

`TransformersExecutor(..., capture=CaptureConfig(policy, max_vectors, max_bytes))` (mutually exclusive with a custom
observer factory) creates one `OriginalActivationCapture` per decoding session sharing one `BoundedCaptureSink`.
Lifecycle per session: `attach` (authorize model, resolve decoder blocks, verify module identity/class, register hooks
for expected layers only) → per forward `before_forward(ctx)` (forward map entry, prefix-only position selection,
`sink.begin`) → hook per layer (validate tensor type, shape `(batch, input_len, hidden)`, dtype; owned copy; `stage`) →
`after_forward` (every hooked layer fired exactly once → `commit`, checksums re-verified) or `abort_forward` (quarantine,
failure record) → `close` (remove hooks, `close_session`). The outcome carries a `SequenceCapture`; `natural` builds and
validates the manifest, publishes it before the completion record, and binds plan/manifest id/digest/status into
completion v2.

## 7. Position and layer accounting

State at logical position p predicts token p+1. With prompt length P, generated token k (0-based) sits at P+k and is
processed by decode forward k+1; the terminal emitted token is never processed. Expected set for the default scope
`generated_processed`: positions `[P, P + processed)` × policy layers; `prompt_and_generated_processed` adds `[0, P)`.
Exclusions recorded: `emitted_not_processed` (the terminal token's position) and `artificial_padding` (left-padding
columns; never data). Example verified in tests (corrected in M4.1): prompt length 6; generated tokens 0-2 at positions
6, 7, 8 are processed and captured; EOS is the **fourth** emitted token (generated index 3, position 9), emitted but not
processed, so position 9 is excluded (`emitted_not_processed`). Fixed-interval selection is prefix-only (decided at the forward that processes the position), so selection
never depends on future tokens. Each coordinate records session, forward index, attempt, assignment, layer, logical and
generated position, segment, execution phase, batch row, cache row, tensor column and cache column (D-218).

## 8. Tensor ownership and resource bounds

Vectors are `detach().to("cpu", copy=True).contiguous()` copies whose storage is checked not to alias the source;
readers receive clones; `verify()` recomputes SHA-256 per vector. The sink enforces `max_vectors` and `max_bytes` by
reservation before staging; exhaustion is an explicit isolated failure (`sink_capacity_exhausted`) disabling capture for
the session — never silent dropping or overflow. Peak usage is reported in `stats()` and in
`activation_capture_overhead`/`storage_consumption` measurements. Defaults (200,000 vectors, 256 MiB) are fixture
bounds, not production sizing. Tensors live only in process memory; `release()` frees them (D-212).

## 9. Failure classification and lifecycle

| Stage | Example | Classification | Generation |
|---|---|---|---|
| attach | invalid layer, non-decoder modules | unclassified | `failed_technical(capture_failure)`, origin `observer_attach`, zero forwards |
| hook | capacity, write rejection | isolated (component disabled) | continues unchanged |
| hook | arbitrary exception | unclassified | interrupted, origin `observer_hook`, staged vectors quarantined |
| model_forward | model raises | not a capture failure | `runtime_exception`, staged vectors quarantined |
| after_forward | hooked layer did not fire exactly once (M4.1 C1) | unclassified (`decoder_invocation_anomaly`) | interrupted, origin `observer_after_forward`, forward quarantined, earlier captures kept, no retry |
| finalization | the sink's own staged copy modified | isolated (`staged_data_modified`) | continues |
| after_forward | arbitrary commit exception | unclassified | interrupted, origin `observer_after_forward` |
| cleanup | hook removal fails | unclassified | generation kept, observation `failed`, leaked hook recorded |

Exceptions escaping the observer's own logic are never reclassified as isolated; secondary abort/cleanup errors are
recorded in `secondary_errors` and never hide the original. M4.1 (C4): the isolated combinations (reason, stage,
component) are one shared table, `contracts.capture.ISOLATED_FAILURE_RULES`, used by the runtime, the
`ObservationFailureRecord` contract and the acceptance validator; the former `staging_validation_failed` isolated reason
no longer exists.

## 10. Generation acceptance changes

Observation outcomes: `complete`, `not_observed`, `isolated_failure` (new), `failed`. `check_generation_acceptance`
(D-202) gains `_check_capture_evidence` for v2 completions: plan digest equals the store's; manifest bytes match the
completion digest; status/observation consistency; trace and attempt binding; `complete` ⇒ complete/not_applicable with
no failures; `isolated_failure` ⇒ every failure isolated with model forward completed; no unexplained missing
coordinates. M4.1 (C4, C6) adds: every failure matches the shared isolation rules; failures name forwards of the
completion's session; missing coordinates are attributed exactly and consistently with the failing forward and with
disabled components; the manifest's sink limits equal the execution identity's. `failed` remains unresolved (completed, `not_decided`, deferred). The identical check runs at normal
completion, crash recovery (tested via an injected crash before the marker), resume, marker validation and
`verify_store`.

## 11. Capture manifest and schema changes

`CaptureManifest` v2: optional `captured_dtype` with `dtype_source` `not_observed` exactly when nothing was observed;
`observation_failures`; failure scope must lie inside expected layers/positions; original-generation only.
`ReasoningTrace` v2: `activation_capture` ∈ {not_captured, unknown, captured, partially_captured, capture_failed,
no_expected_coordinates}; manifests listed exactly for attempted states; must equal `TRACE_CAPTURE_STATE[status]`.
Completion v2 adds `capture_plan_sha256`, `capture_manifest_id`, `capture_manifest_sha256`, `capture_status`.
`ActivationIndex` refuses a manifest with no observed dtype.

## 12. Historical compatibility

v1 manifests and traces upgrade via registered migrations without semantic change; legacy migrated traces cannot claim
any attempted-capture state. v1 completions never carry `isolated_failure`; a forged v2 record in a v1 store is an
integrity failure, and M3.1 unresolved records are never reinterpreted as accepted (tested). Capture-disabled
collection still writes v1 completions and no capture identity keys (M3 behaviour unchanged). No existing test changed.

## 13. Standard/extended capture semantics

One execution, one capture. `view_coverage` reports per view (standard boundary, extended) the expected and captured
counts. The standard-boundary token is logically standard but processed in the continuation forward; it is captured
exactly once and attributed by logical position. Extended continuation is not recaptured or replayed.

## 14. Missingness evidence

`capture_missingness_evidence(store)` yields one row per attempt (assignment, role, leakage group, status, failure
reason/origin, observation, capture status, expected/captured/missing/unselected counts, failure records, partial
generation counts); unknown values stay `None`. `summarize` keeps all attempts in the denominator. No statistics or
reweighting (D-214).

## 15. Technical test methodology and results

Methodology: actual tiny random-weight Llama fixtures (4 and 32 layers) executed through `DecodingSession` /
`run_collection`; independent references (test-owned hooks; cache-free recompute); faults injected by wrapping sink or
observer methods or mutating in-process metadata (marked INJECTED).

Focused M4 tests:
`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/unit/test_m4_capture_runtime.py tests/unit/test_m4_capture_failures.py tests/unit/test_m4_capture_contracts.py tests/end_to_end/test_m4_capture_collection.py`
→ 59 passed, exit 0.

Full offline suite: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider` → 1075 passed, 1 skipped, 21 deselected, 0 warnings reported (run with `-W default`), exit 0 (146.32 s). Baseline 1016 + 59 new M4 tests; no existing test was modified or removed.

## 16. Numerical comparison findings

* Independent recorder (same forwards): captured vectors are bitwise equal to the decoder-block outputs.
* Cache-free recompute (3 sequences, prompts 2-6 tokens, cap 10): 4-layer fixture, 84 vectors, max |diff| 2.2e-8 for
  non-final layers; final layer after applying the model norm vs post-norm hidden state 7.2e-7. 32-layer fixture, 672
  vectors, 4.5e-8 and 7.2e-7. Test tolerance 1e-5 (tiny-CPU-fixture tolerance, not a production tolerance).
* The captured final-layer vector differs from `hidden_states[-1]` (confirming pre-norm capture).
* Capture is a no-op for generation: identical tokens and RNG digests with and without capture.

## 17. Failure-injection findings

All injected faults in `test_m4_capture_failures.py` are detected or handled as specified: isolated failures keep
identical generation and exact earlier captures; unclassified failures fail closed with the correct origin and
quarantine; manifest validation detects wrong layer, shifted position, wrong row after compaction, padding column,
stale/foreign forward, cross-attempt and cross-trace contamination, dtype, shape, duplicates, missing coordinates, plan
mismatch and false completeness. A post-norm substitution of a correctly shaped tensor is structurally indistinguishable
to metadata validation and is detected only by the independent reference — validation is metadata/integrity, not
numerical truth.

## 18. Known defects or limitations

* Only Llama-style decoders whose layer returns a bare tensor are supported; other output shapes fail closed.
* Detector-triggered, causal-step-boundary and explicit-position policies are refused (M6 detector).
* Tensors are held in process memory only; a crash loses captured vectors (manifest evidence survives). Durable
  transactional storage is M5.
* Sink bounds are fixture defaults; production sizing, GPU memory behaviour and throughput are unmeasured.
* Numerical equivalence is shown on random-weight fp32 CPU fixtures only; bf16/GPU behaviour is unvalidated.
* Leaked hooks after a cleanup failure are recorded and fail closed if invoked but are not auto-removed.
* The filesystem store's scalability limits (D-206) still apply.
* Auxiliary eligibility of partial captures (D-215), retry policy (D-196) and selection-bias analysis (D-214) are OPEN.

## 19. Security and operational readiness safeguards

Capture attaches only to models passing `authorize_offline_model` (registered tiny fixtures, unchanged weights, CPU);
unregistered or relabelled models are refused before any hook or forward. `load_research_model(...,
operation="original_activation_capture")` and the `original_activation_capture` readiness operation remain refused
before `from_pretrained`. Fixture records are `test`-namespace and synthetic and never satisfy primary-corpus rules. No
network, downloads, installs, GPU, paid APIs or production collection were used.

## 20. Explicit M5–M8 integration requirements

* M5: transactional durable storage of the sink's finalized vectors keyed by `CapturedCoordinate.key`, preserving
  checksums, quarantine, per-session closure and manifest binding; crash consistency between tensors, manifest and
  completion; storage sizing.
* M6: causal-boundary detector policies; auxiliary eligibility for partial captures (D-215); retention; indexed store
  (D-206); trace reuse (D-207); selection-bias analysis over `capture_missingness_evidence` (D-214); retry policy (D-196).
* M7: read paths over stored captures that respect manifest status, exclusions and replay provenance (D-216);
  instrumentation of overhead/storage.
* M8: pretrained-model, bf16 and GPU validation of capture point and coordinates (D-218), trusted owner authorization,
  release audit.

## 21. Final offline GO/NO-GO recommendation

* Independent offline review of M4: **GO** (ready for review).
* Pretrained-model capture, GPU execution, pilot or production scientific collection: **NO-GO** — requires M5-M8 and
  separate owner authorization. Passing tests do not establish pretrained-model correctness, GPU safety, production
  throughput, scientific eligibility or production readiness.

---

# M4.1 — Independent source-review corrections (2026-12-05)

Scope: six targeted issues (C1-C6) from the owner/independent review of the uncommitted M4 tree. The M4 architecture,
capture mechanism and numerical validation were accepted in principle and are unchanged: raw `resid_post` decoder-block
hooks, same-forward and cache-free references, the 32-layer fixture, original-vs-replay provenance, owned tensor copies,
bounded staged/finalized/quarantined accounting, empty scopes, observed dtype, standard/extended semantics and optional
prompt capture. The seven owner decisions are not reopened; C1-C6 are engineering corrections implementing them and are
recorded as **D-219** with dated notes on D-209, D-210, D-212, D-213, D-214 and D-218. No git write was made; HEAD is
still `3c1beb2`; `tatus --short` was not touched.

## M4.1-A. Reproduction method

The pre-M4.1 sources were restored from the M4 review archive into a separate scratch tree (never into the repository)
and the same reproduction script (`repro_m41.py`, in the review package) was run against both trees on the
random-weight tiny CPU fixture:

| Finding | Original M4 (observed) | After M4.1 |
|---|---|---|
| C1 decoder block 3 skipped at forward 2 (model.forward returns) | `termination=max_new_tokens`, `observation=isolated_failure`, 6 tokens kept, failure `(isolated_capture_only, staging_validation_failed)` | `termination=error`, `observation=failed`, no trace, failure `(unclassified, decoder_invocation_anomaly)` |
| C2 caller appends layer 3 to its policy after executor construction | bound plan unchanged but the session hooked layers `[0, 2, 3]`; session plan ≠ bound plan (detected only after generation) | layers `[0, 2]`; session plan = bound plan |
| C3 corrupt `generated_index`, `assignment_id`, `cache_column`, `phase` of a finalized vector | all four ACCEPTED by `validate_capture` | all four rejected |
| C4 record `isolated / model_forward / model_forward_failed / completed=True`; isolated record with unknown reason | both ACCEPTED by `ObservationFailureRecord` | both rejected |
| C5 two interrupted attempts with equal aggregates | durable evidence had no per-layer position fields | `captured_by_layer`, `processed_positions`, `unresolved_positions` and per-failure `missing_by_layer`/`quarantined_by_layer` |
| C6 identity with `max_vectors` 200000 vs 7 | identical | different (resume refused) |

## M4.1-B. Per-issue report

### C1 — Unexplained decoder invocation anomalies

1. *Reproduction:* above; also the former tests injecting a removed or duplicated observer hook produced an accepted
   `isolated_failure`.
2. *Root cause:* `after_forward` classified any "hooked layer did not fire exactly once" as the isolated
   `staging_validation_failed`, and cleared the anomaly when every capture component was already disabled, although
   such an anomaly can stem from non-compliant model execution that a returned `model.forward` does not exclude.
3. *Correction:* the anomaly is the unclassified `decoder_invocation_anomaly`: the observer quarantines the forward's
   staged vectors, attributes its selected coordinates, records the failure once (the engine's subsequent
   `abort_forward` reuses it via a per-forward record) and raises; the engine records origin `observer_after_forward`,
   the attempt becomes `failed_technical(capture_failure)` (partial evidence kept, no trace, no automatic retry).
   The count check is never skipped: hooks stay registered after a component is disabled and keep counting; only
   staging/finalization stop. `staging_validation_failed` was removed from the isolated set. `staged_data_modified`
   remains isolated because the checksum proves the change is confined to the sink's own independently owned copy.
4. *Files/functions:* `activations/capture.py` — `OriginalActivationCapture.after_forward`, `_invocation_anomaly` (new),
   `abort_forward`, `_hook_failure`, `DecoderInvocationAnomaly` (new); `contracts/capture.py` —
   `ISOLATED_FAILURE_RULES`.
5. *Tests:* `test_c1_duplicate_observer_invocation_fails_closed`,
   `test_c1_missing_observer_invocation_preserves_earlier_captures`,
   `test_c1_actual_decoder_block_execution_anomaly_is_not_accepted[skipped_block|repeated_block]` (a real decoder
   block skipped, or block 1 executed twice and block 3 skipped, with `model.forward` returning normally),
   `test_c1_invocation_check_continues_after_capture_was_disabled`,
   `test_c1_staged_copy_mutation_stays_isolated_because_it_is_confined_to_the_sink`,
   `test_c1_decoder_execution_anomaly_never_yields_an_accepted_generation` (collection: no acceptance, earlier
   captures preserved, rerun executes nothing).
6. *Result:* all pass; both real execution anomalies are caught by the invocation check.
7. *Limitations:* the check counts hook invocations of the hooked decoder modules; an anomaly that leaves every hooked
   block executing exactly once (e.g. a non-decoder submodule misbehaving) is not detectable this way. With a
   specialized-layer policy only the hooked layers are counted.

### C2 — Capture plan frozen at the execution boundary

1. *Reproduction:* above (mutation reached execution; detected only after generation).
2. *Root cause:* `CaptureConfig` was a frozen dataclass holding the caller's mutable `PositionPolicy` (whose `layers`
   list is mutable even though the pydantic model is frozen); observers read layers from it at attach time.
3. *Correction:* `CaptureConfig` validates and copies the policy into canonical JSON at construction and keeps an
   immutable `CaptureSelection` (tuples/scalars); `policy` returns a fresh copy on every access; attributes cannot be
   set. Plan digest, layer selection, position selection and observer construction derive from the snapshot. The
   executor exposes `capture`, `capture_plan_sha256`, `capture_policy_id`, `capture_sink` as read-only properties,
   re-derives plan and sink limits before every session (`check_capture_binding`, raises before the session exists),
   and passes the bound digest to the observer, whose `attach` refuses a different plan before any hook or forward.
   Existing post-execution plan checks are kept.
4. *Files/functions:* `activations/capture.py` — `CaptureConfig`, `CaptureSelection`, `position_selected`,
   `OriginalActivationCapture.__init__/attach/before_forward`; `generation/engine.py` — `TransformersExecutor`.
5. *Tests:* `test_c2_mutating_the_original_layer_list_has_no_effect`,
   `test_c2_mutation_after_executor_construction_never_reaches_execution`,
   `test_c2_a_changed_effective_plan_is_refused_before_any_forward` (zero model forwards).
6. *Result:* mutation has no effect; a forced change (bypassing immutability via `object.__setattr__`) is refused
   before execution.
7. *Limitations:* Python cannot prevent deliberate in-process tampering with private state; the per-session
   re-derivation and the observer check make such tampering fail closed rather than impossible.

### C3 — All consequential coordinates validated

1. *Reproduction:* above (four corrupted fields accepted).
2. *Root cause:* `validate_capture` did not cross-check `assignment_id`, `generated_index`, `cache_column`, `phase`.
3. *Correction:* the forward map (M3 `RowForward` metadata) now also records assignment id, prompt length, generated
   start and masked cache columns; `validate_capture` checks assignment (against the attempt's assignment, the
   capture's and the forward's row), generated index = position − prompt length (none for prompt positions),
   phase = the forward's recorded phase, cache column = `cache_length_before + tensor_column` and not masked padding;
   the manifest's prompt length equals the observed prefill; the completed forwards' processed scope equals
   `[0, P + processed)`; each prefill processes exactly the prompt and each decode one generated position; failures
   name forwards of the capture's session. `natural._capture_manifest` passes the assignment id.
4. *Files/functions:* `activations/capture.py` — `before_forward` (forward map), `SequenceCapture.assignment_id`,
   `validate_capture`.
5. *Tests:* `test_c3_structurally_valid_tensor_with_corrupted_identity_is_rejected` (5 cases),
   `test_c3_attempt_assignment_prompt_length_and_accounting_are_bound`; the existing runtime tests (variable prompts,
   prompt capture, compaction, live continuation, 32 layers) run the stricter validator unchanged.
6. *Result:* all pass.
7. *Limitations:* metadata validation does not establish numerical truth (unchanged; see section 17).

### C4 — Consistent isolated-failure evidence in contracts and recovery

1. *Reproduction:* above (contradictory and unknown-reason isolated records accepted); the acceptance validator
   checked only the classification flag, `model_forward_completed` and the literal `missing_without_failure_evidence`.
2. *Root cause:* runtime, contract and acceptance each encoded isolation differently; missing coordinates were linked
   to failures only through free-text reasons, and failure records stored union layers × union positions.
3. *Correction:*
   * C4.1 — `contracts.capture.ISOLATED_FAILURE_RULES` (reason → allowed stages, component disabled) is the single
     policy; `activations.capture.ISOLATED_REASONS` is the same object. `ObservationFailureRecord` rejects unknown
     isolated reasons, wrong stages or components, isolated records that explain nothing, multi-layer layer-disabling
     records and disabling unclassified records; forward stages require a forward id whose index equals
     `forward_index` (attach/cleanup forbid one); `model_forward_completed` must equal the value the stage implies
     (`before_forward`/`model_forward` False, `after_forward`/`finalization` True, `hook` True only if isolated).
   * C4.2 — records carry their exact per-layer scope (`missing`, and `quarantined` for C5; `layers`/`positions` are
     validated unions). `CaptureFailure.observation_failure` references the explaining record; the manifest requires
     matching reasons, no dangling or double references, unreferenced missing coordinates only as
     `missing_without_failure_evidence`, and per (record, layer) exact equality between the record's scope and the
     coordinates attributed to it, so a union cannot claim finalized coordinates. `failure_forward_problems` checks
     that no failure explains coordinates of earlier forwards and that every expected coordinate of a later forward at
     a component disabled by an isolated failure is missing and attributed to a disabling failure. The builder
     attributes each missing coordinate to the first failure naming it and refuses a failure that claims a finalized
     coordinate. Records affecting no expected coordinate remain valid.
   * C4.3 — `_check_capture_evidence` (used by the unified `check_generation_acceptance` at completion, recovery,
     resume, marker validation and `verify_store`) adds: shared-rule isolation for every failure of an
     `isolated_failure` observation, session consistency with the completion, `failure_forward_problems`, structured
     unexplained-missing detection, and sink-limit binding (C6). The run loop no longer crashes when acceptance
     validation fails: the attempt is left unresolved (preserved, never accepted, never regenerated), as recovery
     already did. Historical v1 records keep M3.1 semantics; a forged v2 record in a v1 history is refused.
   Manifest v2 was never published outside this uncommitted tree, so it was amended in place (no v3, no migration).
4. *Files/functions:* `contracts/capture.py` — `ISOLATED_FAILURE_RULES`, `LayerPositions`, `ObservationFailureRecord`,
   `CaptureFailure.observation_failure`, `CaptureManifest._check_failures`, `forward_index_of_position`,
   `failure_forward_problems`, `forward_session`; `activations/capture.py` — `build_capture_manifest`,
   `_failure_view`; `generation/natural.py` — `_check_capture_evidence`, `run_collection`;
   `testing/target_builders.py` — `manifest(failures=...)` accepts a failure index.
5. *Tests:* `test_c4_runtime_contract_and_acceptance_share_one_isolation_policy`,
   `test_c4_contradictory_failure_records_are_rejected` (13 cases incl. the reviewer's example),
   `test_c4_layer_disabling_failure_is_scoped_to_one_layer`,
   `test_c4_attribution_is_exact_per_layer_not_a_product_of_unions`,
   `test_c4_inconsistent_attribution_is_rejected_by_the_contract` (5 cases),
   `test_c4_disabled_component_and_forward_attribution_are_checked`,
   `test_c4_a_failure_that_affected_no_expected_coordinate_is_legitimate`,
   `test_c4_internally_inconsistent_evidence_is_rejected_everywhere` (4 contract-valid, digest-valid
   inconsistencies: coordinate captured after capture was disabled, foreign session, sink limits, unclassified
   failures under a self-declared `isolated_failure`; each rejected for that reason at completion, again on rerun
   via recovery/resume, and by `check_generation_acceptance`/`verify_store`).
6. *Result:* all pass.
7. *Limitations:* the forward/position relation encodes the M3 single-session decoding convention (prefill = forward
   0; decode forward k+1 processes generated token k); a different engine needs its own mapping. No cryptographic
   attestation (out of scope).

### C5 — Detailed evidence for interrupted attempts

1. *Reproduction:* above (no per-layer position fields).
2. *Root cause:* `SequenceCapture.evidence()` dropped the per-layer `missing` mapping and kept only aggregate counts;
   quarantine was tracked as counts only.
3. *Correction:* quarantine is tracked per attempt/layer/position; `evidence()` records `captured_by_layer`,
   `processed_positions` (completed forwards), `unresolved_positions` and `unresolved_forwards` (attempted, not
   completed — never assumed processed), and per failure its identity, forward context, `missing_by_layer` and
   `quarantined_by_layer`, all as `PositionSet` JSON. `capture_missingness_evidence` exposes the same fields
   (`captured_by_layer`, `missing_by_layer`, `quarantined_by_layer`, `processed_positions`, `unresolved_positions`) from
   the durable attempt record for interrupted attempts and from the manifest for completed generations.
4. *Files/functions:* `activations/capture.py` — `_staged_scope`, `_merge_scope`, `_failure_view`,
   `SequenceCapture.evidence`; `activations/missingness.py` — `_evidence_fields`, `_manifest_fields`.
5. *Tests:* `test_c5_interrupted_attempt_evidence_is_per_layer_and_json_durable`,
   `test_c5_interrupted_attempts_with_equal_counts_remain_distinguishable` (sink released before reading),
   `test_c5_completed_generations_expose_the_same_detail_from_the_manifest`.
6. *Result:* all pass.
7. *Limitations:* the evidence lives in the filesystem attempt records (bounded offline store, D-206); no indexing,
   weighting or statistics.

### C6 — Sink limits bound to the execution identity

1. *Reproduction:* above (identity unchanged by `max_vectors`); the existing test asserted it.
2. *Root cause:* `_capture_identity` bound only the plan digest and policy id.
3. *Correction:* the identity adds `capture_sink_max_vectors` and `capture_sink_max_bytes` read from the sink actually
   constructed (`TransformersExecutor.capture_sink_limits`); the plan digest stays policy-specific. Resume with either
   limit changed is refused by the existing identity check before any forward. The acceptance validator requires the
   manifest's recorded `sink_bounds` to equal the identity. Capture-disabled identities are unchanged. No compatibility
   shim was needed because no capture-enabled identity was ever published.
4. *Files/functions:* `generation/engine.py` — `TransformersExecutor.capture_sink_limits`; `generation/natural.py` —
   `_capture_identity`, `_check_capture_evidence`.
5. *Tests:* `test_c6_effective_sink_limits_are_part_of_the_execution_identity[max_vectors|max_bytes]` (zero forwards
   on refusal), `test_c6_capture_disabled_identity_is_unchanged`; updated
   `test_capture_plan_is_fixed_before_execution`.
6. *Result:* all pass.
7. *Limitations:* no production resource configuration is approved; the limits remain fixture values.

### Additional latent defect found while testing C4

When no consistent manifest could be built for a completed generation, the v2 completion (plan bound, no manifest)
was rejected by `_check_completion_shape`, which crashed the collection. The rule is now: a v2 completion always binds
the plan; manifest id, digest and status are present together, and may all be absent only for a `failed`
observation, so the generation is preserved and deferred
(`test_m41_unbuildable_manifest_defers_the_completed_generation_instead_of_crashing`,
`test_v2_completion_binds_the_plan_and_omits_the_manifest_only_for_a_failed_observation`).

## M4.1-C. Existing tests changed, and why

| Test | Change | Reason |
|---|---|---|
| `test_m4_capture_failures.py::test_partial_forward_invalidation_when_a_hooked_layer_does_not_fire` | removed (replaced) | encoded the unsafe blanket isolation (C1); replaced by the C1 tests |
| `test_m4_capture_failures.py::test_duplicate_hook_invocation_invalidates_the_transaction` | removed (replaced) | same |
| `test_m4_capture_contracts.py::test_observation_failure_records_are_structured_and_scoped` | rewritten | per-layer scope and shared rules (C4); more rejected cases |
| `test_m4_capture_collection.py::test_capture_plan_is_fixed_before_execution` | assertion inverted | asserted identity unchanged under a changed `max_vectors` (C6) |
| `test_m4_capture_collection.py::test_m31_unresolved_records_are_never_reinterpreted` | accepts the earlier refusal | the forged v2 record is now refused as malformed (plan required) before the deferral check; still never accepted |

No M1-M3 test and no unrelated regression test was changed. All are documented in place in the test files.

## M4.1-D. Documentation

`docs/RESEARCH_DECISIONS.md` (D-219; dated notes on D-209, D-210, D-212, D-213, D-214, D-218; traceability; change
log), `docs/ARCHITECTURE.md`, `docs/TESTING_STRATEGY.md`, and this report (EOS example corrected in section 7: EOS is
the **fourth** emitted token; failure table in section 9; sections 1, 10).

## M4.1-E. Final verification

Environment: Windows 11, Python 3.12.10, torch 2.14.0+cpu, transformers 5.20.2 (existing `.venv`; nothing installed,
no network, no GPU).

Focused M4 + M4.1 tests:
`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/unit/test_m4_capture_runtime.py tests/unit/test_m4_capture_failures.py tests/unit/test_m4_capture_contracts.py tests/end_to_end/test_m4_capture_collection.py tests/unit/test_m4_1_corrections.py tests/end_to_end/test_m4_1_collection_corrections.py`
→ 108 passed, exit 0 (57 M4 tests after removing the 2 superseded ones, plus 51 new M4.1 tests: 40 unit, 11 end-to-end).

Full offline suite: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default` → **1124 passed, 1 skipped,
21 deselected, 0 failed, 0 warnings reported, exit 0** (170.55 s; a candidate run before the last documentation edits
gave the same counts).

| Reference | Passed | Difference |
|---|---|---|
| Accepted M3 baseline | 1016 | +108 (all M4 and M4.1 tests) |
| Initial M4 candidate | 1075 | +49 (= +51 new M4.1 tests − 2 superseded M4 tests) |

The 1 skip and 21 deselections are identical to the accepted M3 baseline.

## M4.1-F. Changed files (M4 + M4.1 working tree; read-only `git status`/`git diff --stat`)

Base commit `3c1beb21812952625f0cb360749e5cf3ac8f963f` (branch `activations`), unchanged. Tracked files modified
(`git diff --stat`: 10 files, +886/−65 relative to HEAD, M4 and M4.1 together):
`docs/ARCHITECTURE.md`, `docs/IMPLEMENTATION_ROADMAP.md`, `docs/RESEARCH_DECISIONS.md`, `docs/TESTING_STRATEGY.md`,
`src/selfcorr/contracts/capture.py`, `src/selfcorr/contracts/reasoning_trace.py`, `src/selfcorr/generation/engine.py`,
`src/selfcorr/generation/natural.py`, `src/selfcorr/testing/generation_fixtures.py`,
`src/selfcorr/testing/target_builders.py` (new in M4.1: optional failure index in the test manifest builder).

Untracked M4/M4.1 files: `src/selfcorr/activations/capture.py`, `src/selfcorr/activations/missingness.py`,
`src/selfcorr/testing/capture_fixtures.py`, `tests/unit/test_m4_capture_runtime.py`,
`tests/unit/test_m4_capture_failures.py`, `tests/unit/test_m4_capture_contracts.py`,
`tests/end_to_end/test_m4_capture_collection.py`, `tests/unit/test_m4_1_corrections.py` (new in M4.1),
`tests/end_to_end/test_m4_1_collection_corrections.py` (new in M4.1), `docs/M4_ORIGINAL_ACTIVATION_CAPTURE_REPORT.md`.
The unrelated untracked user file `tatus --short` was not touched and is excluded from the review package.

M4.1 changes by file: `contracts/capture.py` (C4), `activations/capture.py` (C1-C5), `activations/missingness.py`
(C5), `generation/engine.py` (C2, C6), `generation/natural.py` (C3, C4.3, C6, completion binding),
`testing/target_builders.py` (tests), the four docs.

## M4.1-G. Recommendation

* Independent offline source review of M4 + M4.1: **GO** (ready for review).
* Scientific production, pretrained-model capture, GPU execution, pilot or production collection: **NO-GO**.
  Passing tests do not establish pretrained-model correctness, GPU safety, production throughput, scientific
  eligibility or production readiness. M5 was not started.
