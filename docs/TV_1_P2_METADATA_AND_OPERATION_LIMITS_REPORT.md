# TV-1-P2 Metadata Bounds and Operation Limits Report

2026-12-24. **OFFLINE / SYNTHETIC.** No network, download, installation, pretrained file, GPU, provider, payment, owner identity or
technical validation was used. Base: branch `activations`, commit `7c59f4f`. Nothing was staged or committed. This report declares no
acceptance: it asks for an independent review. TV-1 stays **NOT ADMITTED**.

## A. Executive summary and scope

- **Both accounting omissions are corrected.** The proposal and the inspection show the conservative reference work (128 forwards, 21,276
  tokens) beside the planned one (56, 9,430). Session overhead is charged to its phase as well as to the campaign.
- **Metadata has a proven bound per operation and an enforced limit per pool.** The bound follows from the plan, the storage contract and
  canonical bytes; a record that has no room is refused before it is written.
- **The approved limits of TV-1 are one versioned policy**, signed by digest, checked at admission, before loading, before a store record and
  at settlement, on the existing campaign ledger. There is no second ledger.
- **1 GiB is enough for one complete conservative TV-1 pass**: 171,101,353 bytes needed at the bound, 966,367,641 available. It is not enough for one
  retry of *everything* at the bound (154,316,112 against 107,374,183); each single retry fits.
- **10 GiB is not shown to be enough for the whole campaign.** The bound without TV-5 is 25,630,993,274 bytes. The limit stays as approved and
  stops the campaign; no scientific work was reduced and no compression was assumed.
- **No real figure was measured.** Rates, prices, memory and metadata of the real execution remain unestablished.

No prompt, partition, seed, reference policy, threshold, retention rule or frozen identity changed. TV-1-P3 has not started.

## B. Baseline and identities

HEAD was `7c59f4f576c0ad30feab52f738018b566a18a970` with a clean source tree and one unrelated untracked file, which was never opened. The nine frozen
identities and three campaign identities were recomputed on that commit and matched. Section L repeats them for the final tree.

## C. Reproduction of the two omissions

| | Unchanged commit | Now |
|---|---|---|
| **1.** conservative reference work of TV-1 in the proposal | absent: 56 / 9,430, retry figure 112 / 18,860, "at most" 13,281 processed tokens | 56 / 9,430 planned; 128 / 21,276 conservative; 256 / 42,552 with one conditional retry; at most 25,127 processed tokens |
| **2.** four sessions of 300 s in a phase of 1,000 s | all admitted; the phase saw 0 s used, and an operation of 900 s had no objection | the fourth is refused: `phase TV-1: gpu_seconds: 1200 needed, 1000 available` |

*Cause of 1.* `plan.reference_envelope` existed, but the smoke proposal read only the planned checkpoints. A storage block may close early, every
closed block adds a checkpoint, and the hybrid policy then needs every prefix: 4 × 31 prefixes (20,553 tokens) and 4 hidden-state controls (723).
`inspection.smoke_references` now uses that envelope for TV-1. The planned checkpoints themselves are unchanged.

*Cause of 2.* A record of session overhead named no phase, and the phase check summed units only. The record now names its phase and
`phase_use` adds it. An older record names none; it counts against every phase, because nobody can say which one it was. Evidence:
`evidence/baseline/`; tests `test_a_phase_pays_for_its_sessions_also_without_a_policy`, `test_the_smoke_shows_planned_and_conservative_reference_work_apart`.

## D. Metadata architecture and inventory

```text
approved plan + storage configuration -> metadata.py: Need = work + end + recovery -> request -> ledger: phase pool, campaign pool
                                                             |                                           |
                                  meter in front of every store record and reference completion      settlement: measured bytes of a clean
                                                             |                                       success; everything else stays charged
                                                 refused before the write -> resource_ceiling
```

Metadata is every durable file that is no tensor container (`*.shard`, `*.safetensors`). It is a subset of the reserved storage, never added
to it. A hard link is one file, two copies are two. Its amounts stand in the `detail` of the reservations and settlements that already exist.

| Family | Kind | Multiplicity from | Charged to |
|---|---|---|---|
| M1 storage identity, configuration | limit, measured | one store; one record per campaign and execution | administrative share |
| M2 block and group journals | bound | one block per captured row and layer | operation |
| M3 shard manifests | bound | one entry per block; shards from the shard limit | operation |
| M4 activation indexes | bound | one per captured sequence, one entry per block | operation |
| M5 storage and capture records | bound; one storage failure as a limit | one per sequence, one row per layer | operation |
| M6 generation evidence | bound for ids, digests, text; fixed records as a limit | one result per operation | operation |
| M7 reference completions | bound | one per reference unit | operation |
| M8 comparisons, coverage, diagnostics | limit per position | every processed position | operation |
| M9 accounting | bound | reservation, commitment, settlement, events | operation or session |
| M10 observations, quarantine, recovery | bound; notices as a limit | three copies of the open shard's entries, one of every manifest | operation |
| M11 incidents, decisions | limit; decisions measured before they are kept | one per unit and finding | operation; administrative share |
| M12 session records and reports | bound; others measured before writing | one per session; on demand | session; administrative share |

Producer, publication point and recovery of each family: `metadata.FAMILIES`, printed in the machine-readable report
(`tv_metadata_report.json`, `.md`). Temporary files exist only under their final byte count: a staged record and its published name are one
file. A pending asynchronous block has no journal entry yet, so the meter counts it when it is committed. Ledger bytes of an operation are
counted once, from the ledger's own counter. Retention stays category A (kept with the campaign); nothing is deleted automatically.

## E. Upper bounds and measured sizes

Sizes come from serializing the real record types with the widest values their contracts allow: digits, escaped Unicode, every optional field.
Early closure is taken literally: one block for each captured row. That is the worst case of the storage contract, not a multiple of the regular case.

| TV-1, conservative | Bytes |
|---|---|
| all 30 model operations | 154,316,112 |
| three sessions | 8,025 |
| administrative share | 16,777,216 |
| **primary, needed / limit** | **171,101,353 / 966,367,641** |
| **one retry of everything / limit** | **154,316,112 / 107,374,183** |
| storage, primary, needed / limit | 943,851,177 / 6,442,450,944 |
| storage, one retry of everything / limit | 927,065,936 / 2,147,483,648 |

- *Is 1 GiB defensible?* For the primary pass yes, with a factor of 5.6 at the bound. For retries: each of the 30 operations fits alone and eight of the
  largest fit together. All thirty at once do not; the pool then stops further retries. This is reported and not repaired by a larger limit.
- *512 KiB per sequence (OL17).* 10 of 30 operations fit. 20 need a structured reservation, because each row may become a block with its own journal,
  manifest and index entry. The largest is `prefill-tv1-tok-1` with 22,345,130 bytes. With a policy the runner reserves the structured bound; the
  approved starting value stays in the profile and decides nothing by itself.
- *Campaign.* 25,630,993,274 bytes without TV-5, against 9,663,676,416. TV-5 has no producer; its shape gives about 7.2 GB more. Most of it is the
  journal of hypothetical one-row blocks. A tighter figure needs either observations of the real store or an owner decision about block closure.
- *Synthetic measurement.* On the CPU fixtures every operation stayed below its bound, also with one row per block, asynchronous writing and group commit.
  The tests count bytes with their own directory walk. These sizes say nothing about the subject model.

## F. Approved limits as implemented

`resources.ResourcePolicy` (`tv-campaign-resources/1`) holds the campaign metadata pools, the TV-1 allocation, the operation profile and the scope binding.
It names the unchanged campaign configuration as its predecessor. The signed plan names the digest of the policy, its phase and the price quotation.

| Group | Values | Enforced in |
|---|---|---|
| 5A campaign | unchanged | `campaign.py`, `campaign_ledger.py` |
| 5B campaign metadata | 9,663,676,416 + 1,073,741,824 | `_pool_problems` |
| 5C phase | 4 questions; 22 + 22; 580 + 580; 128 / 21,276 twice; 1,800 + 900 s; 700 + 300 c; 6 + 2 GiB; 966,367,641 + 107,374,183; no external call | `_pool` |
| 5D operation | 300 s; 10 s; 4/s; 128/s; 800 c/h; 524,288; 256 and 512 MiB; 1 GiB; 32/32 GiB | `runner.py`, `monitor.py` |
| 5D before loading | 48 GiB host, 64 GiB device, 16 GiB workspace; 64 GiB host preferred, reported and not required | `loading_problems`, twice in the constructor |

Every check adds what is charged, what is outstanding, what is new and what is kept for the end. No pool borrows from another. A restart, another
document, another session name or a narrower scope reads the same records and renews nothing.

## G. Finalization and recovery

- *Inside an operation* the bound has a part for its end (result, commitment, settlement, incidents) and one for recovery. The store meter
  cannot use them, so an operation without room can still record its failure.
- *Inside the phase* 120 s with their price and the administrative share are kept from every admission; 8 session records of it are for recovery only.
- *Permission to finish is no permission to compute.* `finish_interrupted` works with an accounting-only ledger, without a model and without new capacity,
  also when every pool is empty. New work is refused at the same moment (scenario L).
- *Settlement.* Only a clean success returns unused metadata. A failure, an investigation or an unknown outcome keeps the whole reservation.
- *Repairs.* A repair may use metadata that was reserved and never written. An interrupted repair and the next one were executed on a store
  copied at the moment of a crash: three copies, inside the bound. A repair without room leaves the operation open and needs the owner.

## H. Reference work

| TV-1 | Forwards | Tokens |
|---|---|---|
| at the planned checkpoints | 56 | 9,430 |
| conservative, blocks closed early | 128 | 21,276 |
| conservative, with one conditional retry of each | 256 | 42,552 |

The admission envelope is the conservative row; the approved phase limit equals it, so nothing beyond it is admitted. Actual work is recorded separately.
Metadata is sized for the conservative row and does not assume that a reference is reused. The campaign figures are unchanged: 3,404 / 11,106,863 planned,
28,179 / 76,880,787 conservative, 56,358 / 153,761,574 with retries.

## I. Time, price and memory

T = 10 s + ⌈decode steps / 4⌉ + ⌈context tokens / 128⌉. The rate floors are admission assumptions, not throughput.

| TV-1 | Operations | Seconds, planned | Seconds, conservative |
|---|---|---|---|
| natural | 4 | 79 | 79 |
| isolated references | 4 | 109 | 202 |
| controls | 18 | 327 | 327 |
| hidden states | 4 | 48 | 48 |
| **sum** | **30** | **563** | **656** |
| three sessions of 300 s | | | 900 |
| **together, of 1,800** | | | **1,556** (244 left, 124 after the 120 s kept for shutdown) |

At the ceiling of 800 cents per hour the reservation is 161 + 201 + 27 (kept) = 389 of 700 cents. **This is no price and no estimate of the cost of TV-1.**

| Invented tariff | Reserved, cents | Admitted |
|---|---|---|
| per second | 389 | yes |
| per minute; the same with three machines | 403; 431 | yes |
| 10 minutes at least, 50 cents to start | 573 | yes |
| whole hours | 1,189 | no |
| commitment of 500 cents | 889 | no |
| 801 cents per hour; an unknown charge; no quotation | - | no |

- *Allocation time.* Before each session the clock and the bill of the allocation are compared with everything charged on it. Provisioning, idle
  time and gaps are charged once, however many sessions share the machine. `charge_allocation` records shutdown time and a late bill, also above a limit.
- *Loading.* The memory checks run before any capacity is reserved and again directly before the weights are read.
- *Memory zones* of H10 are unchanged. No device was measured; an absent reading is a refusal.
- *Monitoring* keeps the poll of 5 s, the check before each forward, the reread of R7 and the margin of 120 s. A running kernel cannot be stopped from Python;
  the independent external shutdown stays a requirement and does not exist.

## J. Demonstrations

`python scripts/tv_bounded_execution.py demonstrate --only limits` runs fourteen scenarios through the real runner, store, ledger and recovery with a miniature
model and labelled synthetic limits. Every one had the expected outcome and the same accounting after a restart.

| | Scenario | Outcome |
|---|---|---|
| A | valid execution | completed |
| B | phase exhausted, campaign not | refused by the phase: 487 s of 486 |
| C | session overhead alone | refused before loading |
| D | conservative reference work above the limit | refused: 16 of 13 forwards |
| E, F | metadata alone, storage alone | refused by that dimension only |
| G | settlement delayed | reservation kept |
| H | repair and repeated repair | conserved |
| I, J | eligible retry, second retry | paid by the retry pool; refused |
| K | stop of the owner | failure with its incident |
| L | pools empty, work interrupted | repaired; new work refused |
| M | no shutdown, unknown charge, no quotation | nothing admitted |
| N | synthetic success | nothing qualified; no production identity |

Records: `evidence/demonstrations/limits.json`.

## K. Findings of the internal adversarial review

T1 implementation, T2 evidence or documentation, T3 owner decision, T4 later work. All T1 were found in the new code and are corrected.

| # | Class | Finding and consequence | Disposition |
|---|---|---|---|
| P1 | T1 HIGH | The incident bound multiplied units by positions. Campaign totals became absurd and unusable for admission. | Linear; `test_the_bound_grows_with_rows_and_never_with_a_square` |
| P2 | T1 MEDIUM | Recovery counted two copies of everything. A second interrupted repair writes a third copy of the open shard. | Three copies of the open shard, one of each manifest; executed in `test_an_interrupted_repair_and_the_next_one_stay_inside_what_was_kept` |
| P3 | T1 MEDIUM | Nothing recorded machine time after the last session or a bill that arrives late. | `charge_allocation`; two tests |
| P4 | T1 MEDIUM | A bill above the signed execution limits could not be recorded: the reservation was refused. | What is left is reserved, the settlement states the whole bill |
| P5 | T1 LOW | `charge_allocation` read an absent clock or bill as zero. | Refused as unknown |
| P6 | T3 MEDIUM | One retry of every operation does not fit 107,374,183 bytes at the bound. | Reported; the limit stops it. The owner may keep it |
| P7 | T3 HIGH, later phases | The campaign bound exceeds 10 GiB. TV-1 is not affected. | Reported; needed before TV-3 and TV-4 |
| P8 | T3 MEDIUM | A provider that bills whole hours cannot be admitted within 700 cents for three sessions. | Reported; affects the choice of a provider |
| P9 | T4 MEDIUM | A campaign continues only with the policy it began with. A later phase needs its own approved policy *and* a reviewed succession rule. | Fails closed; before TV-2 |
| P10 | T4 LOW | A further repair without unused metadata needs the owner. | Fails closed |
| P11 | T4 LOW | An accounting-only session does not charge its own machine time; the next session or `charge_allocation` does, from the clock of the allocation. | Documented |
| P12 | ADVISORY | Metadata is measured by walking the directories twice per operation. | Accepted for the smoke; measure before long runs |

Checked without a finding: double counting of shared and outstanding time, renewal by another document, session name or restart, another policy, profile,
quotation or phase after the signature, a removed metadata entry in a record, one byte above each limit, competing reservations, meters inside synchronous and
asynchronous writers, a policy for real work that is absent. Byte counts, reference figures and times were recomputed in tests without the production helpers.

## L. Identities

| Identity | Digest | |
|---|---|---|
| fixture | `0744c30ce35dbed6f0a11ebf48d26c8a57effff2b75cd25a6c12ad8ddec25ea6` | unchanged |
| numerical policy | `33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d` | unchanged |
| isolated checkpoint policy | `4ddc5deb8365c97759cf48af3ce88222747e3b65736fa6e1d69b4e63333c562e` | unchanged |
| isolated plan | `00ae0db271d87b895dcf75b514f24c30452727dceda57503e2485bdf1a11735e` | unchanged |
| hybrid reference policy | `88182476684ab16040a0a08fe6313fedad5dab344ef79c5e0a5a65375e639be4` | unchanged |
| hybrid plan | `504749bc097859b7d8554e76bd1eaa1a5336e4938deac08fff49c3d1cfe7619f` | unchanged |
| supplement | `70126130602cbd66c8f7fca932699aa5296e60864ba127778fac1a913e5a242a` | unchanged |
| isolated planning basis | `bed6eb7e1426db37063be2d56a78910c6f46c3e45ef9eb8280c19637f58a6eee` | unchanged |
| hybrid planning basis | `51410752a302a3c86ad4f478f27f2f2d34dc903e1020e77b07a31298c92b180a` | unchanged |
| hybrid campaign | `3419692fee9a9e39cc3751753d7fe51309738397442c95890194892aa1076085` | unchanged; predecessor of the policy |
| isolated campaign | `8e9567aa1992c7e679ea55c20f6b083ae9fc5de6e0da0aabf924f2c7e4335436` | unchanged |
| RP11 | `ce7e1243f0b699d9819dd4c5cfc3f76bc4e25d87015f260c5d8d43db26c673b1` | unchanged |
| **resource policy, new** | `6273352fff2f627326b43bb7e9214d8b4afc078df87f3fa1eb4ab2d689df29f1` | see below |

*Why a new identity.* The campaign configuration calls its metadata figure provisional and has no phase limits. Changing it would reinterpret an existing
digest. The policy stands beside it, names it as predecessor and adds the pools, the TV-1 allocation, the profile and the scope. A real identity without a policy is
refused (`test_the_earlier_provisional_allowance_admits_no_real_work`); a synthetic one keeps its historical meaning.

## M. Tests

| Profile | TV-1-P1.1 | Now | Failed |
|---|---|---|---|
| models | 3,047 passed, one module skipped, 21 deselected | **3,113 passed**, one module skipped, 21 deselected | 0 |
| data extras, twice | 1,544 passed, 857 skipped | 1,564 passed, 903 skipped, both times | 0 |
| core, twice | 1,321 passed, 1,042 skipped | 1,341 passed, 1,088 skipped, both times | 0 |

- The 66 new tests are 20 in `test_tv_p2_sizing.py`, 17 in `test_tv_p2_ledger.py` and 29 in `test_tv_p2_runner.py`. Only the first module runs without PyTorch;
  the other 46 are skipped in the two lightweight profiles because the packages are absent there.
- All 3,047 accepted test ids exist and pass. Collected and executed ids agree in both directions.
- The models regression ran in 21 groups, one after another. During group 12 the environment stopped it because the computer was short of memory. The raw
  digests of all 580 files were compared before it went on; the interrupted group was repeated in full. The digests were equal again after the last group and after
  both profiles. The smallest free memory during a group was 1,531 MB.
- An earlier run on unfinished source had nine failures in `test_tv_i221_recovery.py`: a private helper of the runner had another signature. The accepted
  signature was restored in the source; those tests are unchanged.
- After the regression only this report changed. The tests that read documents were run again.
- No linter or type checker is installed; unused imports were looked for with a script. The network tests were not run.

## N. Changes of Stage 6 components

Only `activations/store/backend.py` and `recovery.py`: a hook (`store.room`, absent by default) is asked with the exact bytes before a journal entry, manifest, index,
record or quarantine reason is written. No format, order, digest or durability rule changed. Without the hook the store behaves as before.

## O. Changed assertions

One existing test module, `test_tv_i23_proposal.py`, had statements that the approved decisions replace:

| Before | Now |
|---|---|
| no metadata bound is stated | the bound is stated, equals its families and lies below the approved pool |
| every need is `open` | G6 and the operation limits say that their implementation awaits the review; all others are open and the two are no longer owner decisions |
| (not covered) | the reference work in three kinds, and the retry figure on the conservative basis |

No other expectation was relaxed. No test was removed.

## P. What TV-1 still depends on

Independent review of this work; enrolment of an owner identity; the acquired model and tokenizer with their digests; the environment and hardware; a source of
allocation time and bill, an external shutdown and interruption notices; a verified quotation; a signed plan that names the policy, the phase and the quotation.
The proposal lists them with their order. None waits for a result that only TV-1 can give.

## Q. Limitations and owner decisions

Limitations: no real measurement of metadata, throughput, memory or price; the provider is simulated; bounds assume the frozen storage configuration and at most 256 bytes
per token string (checked against the tokenizer before loading); TV-5 has no adapter (TV-I3).

Owner decisions that remain (T3): whether the metadata retry pool of TV-1 stays as it is (P6); how the metadata of later phases is handled (P7); which billing model is
acceptable (P8). None is needed for the review.

## R. Package and reproduction

`tv_1_p2_metadata_and_operation_limits_review_package.zip` with a SHA-256 sidecar. Its `README.md` names each step; the final verification is an external file.

```text
python -m pytest -q tests/unit/test_tv_p2_sizing.py tests/unit/test_tv_p2_ledger.py tests/unit/test_tv_p2_runner.py
python scripts/tv_bounded_execution.py demonstrate --only limits --out DIR
python scripts/tv_bounded_execution.py propose-tv1 --out DIR
```

## S. Restrictions and Git

Offline and synthetic throughout. Git was only read. All changes are uncommitted for the owner. The unrelated untracked file is excluded by name everywhere.

## T. The forty conditions

Status: **V** implemented and verified offline; **M** implemented, awaiting a real measurement; **C** contract only; **P** partial; **A** awaiting a provider or the owner.
S, L, R: `test_tv_p2_sizing.py`, `test_tv_p2_ledger.py`, `test_tv_p2_runner.py`; A-N: scenarios.

| Condition | Meaning | Implementation | Tests | Status | Limitation |
|---|---|---|---|---|---|
| MB1 | campaign maximum inside the storage | `resources.ResourcePolicy.nesting_problems` | S `test_a_policy_that_leaves_its_campaign_is_refused` | V | the campaign bound is higher (P7) |
| MB2 | two pools, no borrowing | `campaign_ledger._pool` | L `test_restarts_and_other_names_renew_nothing_and_never_use_the_retry_pool`; I, J | V | - |
| MB3 | TV-1 split and feasibility | `resources.smoke_allocation`, `sizing.smoke_metadata` | S `test_the_bound_covers_every_family_and_fits_the_approved_pools` | V | not all retries at once (P6) |
| MB4 | twelve families | `metadata.FAMILIES` | the same; R `test_every_family_of_the_store_stays_inside_its_own_bound` | V | TV-5 without producer |
| MB5 | measurements apart | `runner._accounting`, `ledger.resources` | R `test_real_bytes_stay_inside_the_bound_when_every_row_is_its_own_block` | M | physical writes are not observable |
| MB6 | multiplicity from the plan, early closure | `metadata.generation_need` | S `test_the_bound_grows_with_rows_and_never_with_a_square` | V | - |
| MB7 | canonical sizes | `metadata.size`, `runner._sized` | S `test_sizes_are_those_of_the_canonical_bytes` | V | - |
| MB8 | conservative references | `metadata.reference_need`, `inspection.smoke_references` | S `test_the_smoke_shows_planned_and_conservative_reference_work_apart`; D | V | - |
| MB9 | subset of storage, links once | `metadata.held` | S `test_two_names_of_one_file_count_once_and_two_copies_twice` | V | - |
| MB10 | refused before writing | `metadata.MetadataMeter`, `backend._publish` | R `test_a_store_record_without_room_is_not_written_and_the_failure_is`; E | V | - |
| MB11 | room for the end | `metadata.ending_of`, `finish_interrupted` | R the same; L | V | - |
| MB12 | conservation in recovery | `campaign_ledger._settle_units`, `unused_metadata` | R `test_an_interrupted_repair_and_the_next_one_stay_inside_what_was_kept`; G, H | V | P10 |
| MB13 | administrative growth | `admit_administrative`, `_may_open` | L `test_administrative_growth_stops_admission_and_leaves_room_to_finish` | V | - |
| MB14 | reconciliation | `campaign_ledger.resources` | L `test_success_returns_metadata_and_a_failure_keeps_it` | V | - |
| MB15 | no scientific reduction | identities of section L | identity and workload tools | V | - |
| MB16 | retention | unchanged; nothing deletes | `test_tv_i23_reconciliation.py` | V | - |
| MB17 | adversarial tests | - | S, L, R | V | - |
| MB18 | versioned report | `sizing.metadata_report` | S `test_the_bound_covers_every_family_and_fits_the_approved_pools` | V | measured values are empty |
| OL1 | profile, bound by digest | `resources.OperationProfile` | S `test_the_policy_holds_the_approved_figures_beside_an_unchanged_campaign` | V | - |
| OL2 | no more capacity | `nesting_problems` | S `test_a_policy_that_leaves_its_campaign_is_refused` | V | - |
| OL3 | bound to scope and dependencies | `resources.ScopeBinding`, `scope_problems` | S `test_a_changed_dependency_makes_the_approval_stale`; R `test_a_cheaper_profile_after_the_signature_is_refused` | A | machine, model and tokenizer files are bound when observed |
| OL4 | cumulative and nested | `phase_use`, `_pool_problems` | L `test_the_pool_of_the_campaign_binds_while_the_phase_has_room`; B | V | P9 |
| OL5 | time of an operation | `OperationLimits.seconds` | S `test_the_times_of_the_smoke_from_the_rate_floors` | M | floors, no throughput |
| OL6 | 300 s for each session | `reserve_overhead` | L `test_restarts_and_other_names_...`; C | V | - |
| OL7 | phase time with allocation time | `_outside`, `_session_use`, `charge_allocation` | L `test_time_between_sessions_is_charged_once`, `test_time_after_the_last_session_and_a_late_bill_are_charged_once` | M | P11 |
| OL8 | money and quotation | `resources.quote_problems` | S `test_unknown_foreign_dear_or_simulated_prices_are_refused` | A | no real quotation |
| OL9 | conservative billing | `resources.PriceQuote` | S `test_a_bill_never_exceeds_the_linear_price_and_the_surcharge`; M | A | invented tariffs |
| OL10 | monitoring | `monitor.OperationGuard` | `test_tv_i23_guard.py`, `test_tv_i221_safeguards.py` | M | duration of real polls |
| OL11 | external protection | `monitor.missing_safeguards` | M | A | none exists |
| OL12 | device memory before loading | `resources.loading_problems` | S `test_nothing_is_loaded_without_free_memory_and_workspace`; R `test_the_model_is_not_loaded_without_free_memory` | M | simulated readings |
| OL13 | host memory | the same | the same | M | simulated readings |
| OL14 | validator and reference memory | `runner.generation_bound` | `test_tv_i22_bounded.py`, `test_tv_i22_runner.py` | M | - |
| OL15 | occupancy zones | unchanged (H10) | `test_tv_corrections.py` | M | no device |
| OL16 | artifacts, temporary, workspace | `_pool`, `loading_problems`, `runner._guard` | F; S | V | model files are reported apart |
| OL17 | 512 KiB only as a start | `sizing.smoke_metadata` | S `test_the_bound_covers_every_family_and_fits_the_approved_pools` | V | 20 operations need more |
| OL18 | smoke scope | `_pool_problems` | R `test_the_policy_of_the_smoke_permits_no_later_phase`; L `test_no_work_without_the_session_and_none_of_another_phase` | V | - |
| OL19 | retries | unchanged rules, own pool | I, J; R `test_a_store_record_without_room_...` | V | - |
| OL20 | no scientific fallback | nothing falls back; refusals only | D, E | V | - |
| OL21 | measurement records | `runner._accounting`, `accounting.py` | `test_consumption_is_kept_by_kind_and_timings_are_never_added` | M | no real run |
| OL22 | adversarial tests | - | S, L, R | V | - |
