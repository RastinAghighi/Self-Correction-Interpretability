# CI-1: offline compatibility and numerical regression corrections

Status: **CI-1 READY FOR INDEPENDENT OFFLINE REVIEW.** Remote CI confirmation pending researcher publication.
Base: `326f0522f63ba56b0a3566a3763ef3153a6f1b7a` on `activations`. Nothing is staged or committed. All work was offline, on CPU, with random-weight models.

## 1. Result

| Item | Cause | Correction | Class, severity |
|---|---|---|---|
| CI-R1 | `Path.is_mount()` does not exist on Windows before Python 3.12 | production: `os.path.ismount`, after the place itself was asked; every doubt refuses | T1, high |
| CI-R2 | the checker was right; the test assumed that two matrix shapes give the same bits on every machine | test only: the expected rows are established independently | T1 (invalid test assumption), medium |
| CI-R3 | the classifier was right; the test assumed that BF16 leaves a value in the middle zone on every machine | test only: metrics, zones and verdict computed in the test; planted values for every class | T1 (invalid test assumption), medium |
| CI-R4 | 40 minutes are too few for the Windows models job | 90 minutes there; everything else unchanged | T1 (CI configuration), medium |
| CI-R5 | the first sampled token can be the end-of-sequence id: a legitimately empty capture | fixture only, plus a controlled test of the empty case | T1 (test fixture), medium |

T1: defect against an approved requirement, also in a test or the CI file. T2: decision of the owner needed. T3: limitation that needs no change now. T4: outside this increment. No T2 or T4 finding is open.

Original requirements: R1 authorization and provisioning evidence (PB11, PB13, MA26); R2 "any difference keeps the full output; no tolerance is applied" (TV-I2.2); R3 numerical limits of TV-D4 with G4 and "a value in the middle zone blocks";
R4 the offline suite on both systems; R5 emitted is not processed, and complete storage of what was captured (D-217, D-232).

The only production change is in `src/selfcorr/validation/technical/workflow.py`. No threshold, limit, eligibility rule, sampling, end-of-sequence or storage behaviour changed.

## 2. CI-R1: mount inspection

`Path.is_mount` raised `NotImplementedError`, so the preparation ended in an exception. There is no Python 3.11 here; the same exception was planted in `Path.is_mount`, which gives the reported failure on the old code.

* `_mount_problem` first lists the directory, then asks `os.path.ismount`. The listing is needed: on Windows `os.path.ismount` calls the root of an *absent* drive a mount.
* `OSError`, `ValueError` and `NotImplementedError` become the refusal "it cannot be established that the volume is mounted ...". Before, an inaccessible place could end in an exception.
* `_lies_on` keeps the resolved containment and the device comparison. What cannot be asked does not lie on the volume.
* A mount says nothing about which volume it is. The checks of allocation, volume and simulated evidence are unchanged and tested together with a valid mount.

New tests (11 cases): valid mount with and without `Path.is_mount`; ordinary directory; absent place; file; absent drive; four kinds of error in both calls; workspace or output beside the mount, also by `..`; another device; a place that cannot be asked; another volume; another allocation; simulated evidence for a real plan.
`test_synthetic_evidence_opens_no_real_run` is unchanged. All of them run without PyTorch, so also in the job that failed.

## 3. CI-R2: selected against full logits

Python 3.12.10, PyTorch 2.14.0+cpu, Transformers 5.20.2, Intel Core i7-1195G7 (AVX-512), 4 threads. Rows of 264 logits at positions 0, 5 and 59; five repetitions. The states that enter the head were bitwise equal in every case.

| Setting | FP32: other elements per row | largest absolute difference | relative L2 | BF16 |
|---|---|---|---|---|
| native; 1, 2, 3, 4 or 8 threads; ATen default or AVX2; oneDNN AVX2 or SSE4.1 | 0 / 0 / 0 | 0 | 0 | equal |
| `MKL_ENABLE_INSTRUCTIONS=AVX2`, `MKL_CBWR=AVX2` | 211 / 218 / 215 | 1.5e-7 | 1.6e-7 to 1.8e-7 | equal |
| `MKL_ENABLE_INSTRUCTIONS=SSE4_2` | 223 / 219 / 223 | 1.2e-7 | 1.7e-7 | equal |
| `MKL_CBWR=COMPATIBLE` | 208 / 204 / 206 | 8.9e-8 | 1.5e-7 | equal |

* The most likely token was the same everywhere, and every setting repeated its own bits.
* The head alone, given identical input, shows the same kind of difference. So it comes from the shape of the projection (60 rows against 3) in the FP32 matrix product of MKL and from nothing before it.
* On the unchanged test these settings give the failure of CI: FP32 only, positions 0, 5 and 59.
* **Not measured:** the processors and the numerical magnitudes of the CI runs.

Selected logits stay unqualified. The full logits are the reference and the comparison stays bitwise. One call site computes references and it asks for full logits; a static test and a test of the real reference path both hold that.

## 4. CI-R3: BF16 and asynchronous storage

Zones (green / investigate) of one execution of 32 emitted tokens; no value was undefined or failed.

| ATen path | A-B (105) | A-C (133) | B-C (105) | worst relative L2 of B-C | Coverage, verdict |
|---|---|---|---|---|---|
| AVX-512 (native) | 104 / 1 | 132 / 1 | 102 / 3 | 0.00559 | investigate, 6 blockers, not successful |
| AVX2 | 105 / 0 | 133 / 0 | 105 / 0 | 0.00433 | complete, no blocker, successful |
| default | 105 / 0 | 133 / 0 | 105 / 0 | 0 | complete, no blocker, successful |

* The zero of CI is therefore explained by genuine agreement below the unchanged limit of 0.005: with ATen on AVX2 the unchanged test fails here with the same zero. That the runner used this path is plausible and was not observed.
* The three B-C values are one deviation at index 16, seen in block 3, before and after the final norm (0.00557, 0.00557, 0.00559).
* Synchronous and asynchronous storage gave identical stored bits, metrics, blockers and verdicts in all nine settings. All 124 stored rows (4 layers, 31 positions) were read back against the digests of the validator.
* No comparison was missing. The number of comparisons follows from the required indices: 7 each (4 blocks, 2 final states, 1 distribution).

The natural test now computes relative L2, cosine, peak and total variation in plain Python from the compared states, applies the approved limits written out as numbers, and requires exactly the zones, blockers, coverage and verdict that follow, in both directions.
A second test plants values that BF16 represents exactly: green, investigate, fail, undefined, missing layer, missing state and changed stored bits, each through the real path behind asynchronous storage.

## 5. CI-R4: time limit

`timeout-minutes: ${{ matrix.os == 'windows-latest' && 90 || 40 }}` in the models job, and a comment. Nothing else in the file changed. `tests/unit/test_ci1_workflow.py` reads the file and holds the matrix, the commands, the offline variables and the limits (20, 30, 40, 90).
This is a check of the structure. Whether 90 minutes are enough is shown only by GitHub; about 67 to 69 % in 40 minutes suggest about 60.

## 6. CI-R5: the M8 chain

| Run | Result |
|---|---|
| unchanged baseline, 6 fresh processes, other temporary roots | 6 of 6 passed; other release, assignments and seeds in every run, also with a fixed clock of the engine |
| the real sampler on the 8 real prompts, 20,000 first draws | end first in 73 (0.37 %); from the distribution 0.47 % per question, **3.7 % per chain**, about one run in 27 |
| unchanged baseline, one seed whose first draw is the end-of-sequence id | fails at the assertion of CI |
| corrected chain, 6 processes, one with that seed and one with ATen AVX2, and 3 more on the frozen tree | 9 of 9 passed; in the first 6 every trace 12 emitted, 11 processed, 44 of 44 coordinates stored |

An affected trace, from the failing run: `eos`, 1 token emitted, 0 processed, 0 coordinates expected, 0 captured, 0 stored, capture and storage `not_applicable`, 0 blocks to verify, not eligible. Nothing that existed is missing, so there is no storage defect.

**Demonstrated:** this mechanism gives exactly the reported assertion on unchanged code, with a fitting frequency. **Not confirmed:** that run #25 had this cause; its traces were not recorded.

* The release id covers the prepared files, which differ in every run. So the seeds differ, and no seed had been fixed that one could look at.
* The chain now gets an end-of-sequence id outside the vocabulary through a new optional argument of two test fixtures. No seed was chosen and nothing is repeated. The id is part of the recorded execution identity. The assertion on complete storage stays and now also names all 44 coordinates of each trace.
* `tests/end_to_end/test_ci1_immediate_eos.py` runs the empty case beside non-empty questions: the token is emitted and not processed, no coordinate exists, no block, no anchor, no member, no observation.
* `storage_status: not_applicable` alone also appears when *every* capture failed. The new test therefore accepts it only where the trace itself has no processed token, and shows that a failed capture and a missing position are found.

## 7. Changed assertions

| Test | Earlier assumption | Why invalid | Requirement that binds | Replacement |
|---|---|---|---|---|
| `test_selective_logits_need_their_own_proof`, first assertion | selected logits have the bits of the full ones | false in FP32 where MKL has no AVX-512 | bitwise, no tolerance | the checker reports exactly the rows whose raw bytes differ; equality and single bits in tests of their own. The perturbed head is unchanged |
| `test_bf16_with_asynchronous_storage_reports_what_it_finds` | B-C has at least one value in the middle zone, so the case is blocked | depends on the processor | limits, blocking, coverage | exact zones and verdict from independent metrics, sync against async; the handling itself with planted values. "No failure, nothing undefined, store passes" stays |
| `test_one_real_chain_...` | none removed | - | complete storage | added: ending, 11 processed positions, 44 stored coordinates |

No test was removed, skipped or marked. 34 new cases: 11 mount, 9 logits, 8 BF16 and reference path, 2 workflow, 4 immediate end.

## 8. Verification that the tests find defects

27 temporary defects in scratch copies, all found by the final tests (`evidence/mutations_final.txt`): mount check bypassed (6 forms), simulated evidence accepted, mismatch ignored, tolerance instead of bits, one altered logit, selected logits in the real path, missing comparison, layer not compared,
investigation promoted, undefined as green, wider limit, altered stored activation, missing expected position, coverage not judged, emitted end counted as processed, first draw is the end, four changes of the matrix or the limits, a dropped repetition.
In a first round one defect was paired with tests that do not cover it and was missed there; the accepted M5 storage tests find it.

One independent reviewer read the change without writing. No material defect in R1 to R5. Advisories:

| Advisory | State |
|---|---|
| A1: two assertions of the immediate-end test hold only for the present seeds of the fixture | T1, low; corrected |
| A2: the M8 chain still samples other tokens in every run; an empty training population is conceivable (about 1 in 100,000) | open, T3, low; wording corrected |
| A3: the M8 chain no longer meets a natural end by chance | accepted, T3, low; the new test covers the end on the M7 chain, without release and normalization |
| A4: the test's top-p rule broke ties in another way than the approved one | T1, low; corrected; total variation is now compared too |
| A5: the natural BF16 test still expects no *failure*; processors with native BF16 were not tried | open, T3, low; the earlier test expected the same |
| A6: a drive root or `/` is a valid mount | unchanged from the earlier rule, T3, low |
| A7: a link to a mount refuses now also on Linux with Python 3.11 | accepted, T3, low: stricter, and the rule of Python 3.12 |
| A8: the static test of selected logits can be avoided through an alias | accepted, T3, low; the test of the real path covers it |

## 9. Final regression

Source, tests, configuration, workflow and documentation were frozen and hashed first; the hash list has the SHA-256 `7386a678129911ff2ee5f72505b2df028dda6178088b6fec9c0d08bd39c18b70`. The stages ran one after another under one lock, and the tree was identical after each.

| Stage | Result |
|---|---|
| Focused: the changed and new test files, except the M8 chain, and GD-P2.1 | 269 passed |
| M8 chain, 3 fresh processes | 3 passed each time |
| BF16 tests, 3 fresh processes | 8 passed each time |
| Models profile, once: 192 files, one process each | 4,498 passed, 0 failed, 2 skipped, 21 deselected |
| Core profile, twice | 1,694 passed, 2,017 skipped, 21 deselected; the same result per test |
| Data profile, twice | 2,060 passed, 1,774 skipped, 21 deselected; the same result per test |

* Models: 4,500 tests collected as a whole, by file and executed; none missing, additional or repeated. The 21 deselected tests need the network or real data.
* The skips of the models profile: two symbolic-link cases that this Windows account may not create, and the module for `reasoning-gym`, which is not installed. The skips of core and data are tests whose packages these profiles leave out.
* Against the last accepted full regression (TV-1-P6-GD-P1, 4,377 tests) no test is missing. 123 are new: the 89 of GD-P2.1, all passed, and the 34 of CI-1.
* This report was added after the freeze. The tests that read the files of the repository were then repeated: 566 passed in 20 files; afterwards only this sentence was completed.

## 10. Preserved identities

Computed from the baseline and from the working tree:

| Identity | Value | Against the baseline |
|---|---|---|
| GD-P2.1 characterization code, with eligibility | `0bf8697077320e27c840f98681bbad70f8056530a7a18df5a4bcfba260cb0007` | unchanged |
| Numerical limits | `33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d` | unchanged |
| Qualification procedure | `b6c0fe8d7cbd0268ef63c91e6b500999553131703531f09e8112af3ad9c93b17` | unchanged |
| Technical implementation (all of `src`, `configs`, `constraints`, `pyproject.toml`) | `impl-186e94ff3630ce616bef31e924ebec2f46a0365210124f8edd1f0aee54fea35e` | **changed**, was `impl-6b86f4211e9d51a738fe5389c5d2940239b2587645767bc715f2cedffd3039b6` |

The last one covers `workflow.py` and the two fixture files, so evidence bound to the earlier implementation counts as stale. That is intended. Nine files are changed and two test files and this report are new; no configuration, schema, threshold, resource policy or data artifact is among them.

## 11. Limits

* Not available here: Linux, Python 3.11, AMD processors, native BF16, GitHub Actions.
* The processor paths were chosen through environment variables on one Intel machine. That shows the mechanism, not the values on the runners.

GD-P2.1 preserved. TV-1 NOT ADMITTED. No GPU, pretrained execution, provisioning or spending. Scientific execution remains NO-GO.
