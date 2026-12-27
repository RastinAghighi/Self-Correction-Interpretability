# TV-1-P5: supervised execution, model preparation, financial oversight and Runpod readiness

OFFLINE / SYNTHETIC. Nothing was downloaded, asked, rented, paid or executed on a GPU, and no pretrained model ran. Actual provider compatibility is unestablished; the actual
model and the target environment are unverified. TV-1 is NOT ADMITTED. Scientific execution remains NO-GO.

## 1. Baseline and actual changes

Branch `activations` at `388ca55`, with TV-1-P4, P4.1 and GD-I1 uncommitted. The archive of TV-1-P4.1 has the stated SHA-256. The working tree was equal to the source of the GD-I1 archive
(631 files, tree digest `3ccde798...`). The 13 accepted identities and the workload matched. The unrelated file `tatus --short` was neither opened nor changed.

| Module | Change |
|---|---|
| `resources.py` | second resource policy, supervised quotation `/3` and accounting `/3`, planning allowance |
| `campaign_ledger.py`, `authorization/liabilities.py` | shared infrastructure beside the money of the phase; who uses a volume |
| `provider.py`, `monitor.py` | one request per look; limits on requests; documented mapping, reviewed binding, provisioning evidence, inspection |
| `artifacts.py` (new) | seven published files: expected, observed, verified |
| `preflight.py`, `environment.py` | driver build and CUDA level from public sources; specification `/2` |
| `workflow.py` | manifest `/3` with artifacts, provisioning and filesystems; four separate answers after a run |
| `sizing.py`, `proposal.py`, `scripts/tv.py` | the supervised calculation; two commands: `verify-model`, `inspect-provider` |
| `configs/validation/` | new `tv_model_artifacts_v1.yaml`, `tv_environment_v2.yaml`; `tv_provider_binding.yaml` in its second form |

## 2. The 96 conditions

"Tested" means tested offline on synthetic material. Tests without a file are in `test_tv_p5_supervised.py` or `test_tv_p5_artifacts.py`; a name in brackets is one parameter of
`test_every_unsafe_field_refuses_before_the_loading` or of the test named before it.

| Condition | Implementation | Test | Status | Evidence that only reality gives |
|---|---|---|---|---|
| SD1 | `resources.SupervisedQuote`, accounting `/3` | `test_prepare_run_analyze_and_reconcile_in_processes_of_their_own` | implemented, tested; real evidence open | real use |
| SD2 | quotation (Runpod, one on-demand H200), binding, evidence; `shutdown_problems` (TV-1 only) | `test_guaranteed_and_supervised_shutdowns_stay_apart` | implemented, tested; real evidence open | real use |
| SD3 | no guaranteed delay in the form `/3` | same | implemented, tested | none |
| SD4 | `longest_guarantee` stays 120 s; managed mode untouched | all P2 to P4.1 tests | implemented, tested | none |
| SD5 | `external_shutdown_armed` from the scheduled stop of the provider | `test_every_unsafe_field_refuses_before_the_loading[no stop]` | implemented, tested; real evidence open | real stop |
| SD6 | same Pod answer gives id, `startedAt`, `stopAt`; a stop before the start refuses | `[stop before start]`, `[identity]` | implemented, tested; real evidence open | real stop |
| SD7 | `STATEMENTS`: unlocked, never restarts | `[lock]`, `[no lock]`, `[restart]` | implemented, tested; real evidence open | real answer |
| SD8 | launch summary, quick start, `_separately` | `test_prepare_run_...` | implemented, tested; real evidence open | the researcher |
| SD9 | `supervised_allocation`: 2,700 s | `test_the_policy_holds_the_approved_figures_beside_an_unchanged_campaign` | implemented, tested | none |
| SD10 | only two fields of the phase changed | `test_the_partition_of_the_approved_money` | implemented, tested | none |
| SD11 | 700 and 300 cents, 800 an hour | `test_the_money_binds_by_one_cent` | implemented, tested; real evidence open | real price |
| SD12 | `PLANNING_SECONDS`; wording in quotation, summary and proposal | `test_guaranteed_and_supervised_shutdowns_stay_apart` | implemented, tested | none |
| SD13 | `exposure_of`, `_exposure_problems` | `test_the_latest_stop_of_an_unused_allocation`, `test_what_an_earlier_machine_used_makes_the_stop_earlier` | implemented, tested | none |
| SD14 | `shutdown_margin_seconds` stays 120, apart from the 300 | `test_the_policy_holds_...`, `test_the_times_of_the_smoke_from_the_rate_floors` | implemented, tested | none |
| SD15 | existing exposure rule with `shutdown_delay` | `test_a_stop_that_moves_before_the_loading_refuses`, `test_the_money_binds_by_one_cent` | implemented, tested | none |
| SD16 | `runner`, `OperationGuard` unchanged | `test_a_stop_that_moves_while_work_runs_ends_it` | implemented, tested | none |
| SD17 | `machine_terms` gives no bound; `reconcile` neither | `test_passing_the_stop_and_the_allowance_ends_no_liability`, `test_reconciling_a_running_supervised_pod_gives_it_no_bound` | implemented, tested; real evidence open | real late bill |
| SD18 | summary, section 7, quick start | `test_prepare_run_...` (text) | implemented, tested | none |
| MA1 | model config unchanged | `test_the_real_manifest_states_what_is_known_and_what_is_not` | implemented, tested | none |
| MA2 | `tv_model_artifacts_v1.yaml`, `model_problems` | same | implemented, tested | none |
| MA3 | same | same | implemented, tested | none |
| MA4 | `ArtifactManifest`: seven roles; shard names only from the index | same, `test_every_other_set_of_files_is_refused[another numbering]` | implemented, tested; real evidence open | the two names (T2-1) |
| MA5 | `take_inventory`, `compare` | `test_every_other_set_of_files_is_refused` | implemented, tested | none |
| MA6 | both digests as expected values | `test_the_real_manifest_...` | implemented, tested; real evidence open | observation |
| MA7 | compared with the model config | same | implemented, tested | none |
| MA8 | states missing, unresolved, different, verified | `test_a_first_observation_is_no_expectation` | implemented, tested; real evidence open | three published digests |
| MA9 | `tv.py verify-model` | `test_the_command_reports_an_absent_model` | implemented, tested; real evidence open | the files |
| MA10 | `load_verified_model` unchanged | `test_tv_i22_loading.py` | implemented, tested | none |
| MA11 | `inspect_model_files` unchanged, now also in `verify-model` | `test_tv_i22_loading.py`, `[wrong membership]` | implemented, tested; real evidence open | the files |
| MA12 | `load_research_tokenizer` unchanged | existing tokenizer tests | implemented, tested | none |
| MA13 | `inspect_tokenizer` unchanged | same | implemented, tested; real evidence open | the files |
| MA14 | unchanged | existing generation tests | implemented, tested | none |
| MA15 | `tv_environment_v2.yaml` | `test_the_environment_is_specified_and_not_claimed` | implemented, tested; real evidence open | the machine |
| MA16 | `torch_build: cu130`; cu126 refused by this version | same | implemented, tested; real evidence open | the machine |
| MA17 | same; `resolved_dependencies` in `check-environment --out` | same | implemented, tested; real evidence open | the machine |
| MA18 | separate observations in `accelerator_facts` | `test_accelerator_facts_come_from_the_device_and_have_no_fallback` | implemented, tested; real evidence open | the machine |
| MA19 | `driver_build`, `driver_cuda_level` (`cuDriverGetVersion`); the private call is gone | same | implemented, tested; real evidence open | the machine |
| MA20 | unchanged | existing tests | implemented, tested | none |
| MA21 | image by digest in `ProvisioningEvidence` | `test_the_evidence_of_a_person_is_about_exactly_this_allocation` | implemented, tested; real evidence open | the image |
| MA22 | quick start, "The model" | no code: text reviewed | documented | acquisition |
| MA23 | same; route B before C | `test_every_open_item_is_classified_and_none_needs_a_later_step` | documented | acquisition |
| MA24 | `volume` in the specification | `test_the_environment_is_specified_and_not_claimed` | implemented, tested; real evidence open | the volume |
| MA25 | quick start, "The model" | no code: text reviewed | documented | acquisition |
| MA26 | `check_storage` at every start; filesystems in the manifest; `_provisioning_problems` | `test_a_manifest_belongs_to_the_filesystems_that_it_was_prepared_on` | implemented, tested; real evidence open | the volume |
| MA27 | quick start; no copy is made | no code: text reviewed | documented | measurement |
| FO1 | existing ledger and liabilities extended | all accounting tests | implemented, tested | none |
| FO2 | campaign configuration unchanged, 15,000 cents | `test_the_partition_of_the_approved_money` | implemented, tested | none |
| FO3 | `InfrastructureAllowance` inside the primary money | same | implemented, tested | none |
| FO4 | 64,800 and 7,200 s unchanged | same | implemented, tested | none |
| FO5 | 700 and 300 cents | `test_the_policy_holds_...` | implemented, tested | none |
| FO6 | `campaign_ledger.infrastructure` | `test_who_pays_for_the_volume[1000-shared-None]` and `[1001-...]` | implemented, tested; real evidence open | real volume |
| FO7 | `used_by: TV-1`; stopped disks | `[100-TV-1-None]`, `[101-...]` | implemented, tested | none |
| FO8 | `Volume` by id since its creation | `test_a_shared_volume_counts_once_over_machines_and_its_whole_life` | implemented, tested | none |
| FO9 | records and liabilities; a word cannot move a cost | same, `test_nobody_moves_the_cost_of_a_volume_with_another_word`, `test_a_restart_of_the_pod_renews_nothing` | implemented, tested | none |
| FO10 | `terms_of`; `billing_url` optional | `test_no_bill_is_ever_asked_for_and_one_look_is_one_request` | implemented, tested | none |
| FO11 | `expenditure`: calculated, observed, retained, outstanding | `test_prepare_run_...` | implemented, tested | none |
| FO12 | `_rows`, `_uncovered` unchanged in this | `test_tv_p4_accounting.py` (oracle) | implemented, tested | none |
| FO13 | record before decision; host failure keeps the provider's facts | `test_a_refused_session_keeps_what_the_machine_cost`, `test_a_machine_whose_own_resources_cannot_be_read_still_costs` | implemented, tested | none |
| FO14 | `reconcile` | `test_tv_p41_reconciliation.py` | implemented, tested | none |
| FO15 | `Liabilities.final` | `test_passing_the_stop_...` | implemented, tested | none |
| FO16 | `unpriced`, `quote_problems` | `test_without_a_bill_and_without_a_complete_price_nothing_starts` | implemented, tested | none |
| FO17 | `workflow._separately` | `test_prepare_run_...` | implemented, tested | none |
| FO18 | `tv.py reconcile` | same | implemented, tested | none |
| FO19 | nothing added | no code: text reviewed | documented | none |
| FO20 | nothing added | no code: text reviewed | documented | none |
| FO21 | `storage_kinds` in the proposal | `test_tv_i23_proposal.py` | implemented, tested; real evidence open | retention decision |
| FO22 | no such method exists | `test_the_adapter_can_change_nothing` | implemented, tested; real evidence open | the researcher |
| PB1 | `RunpodMonitor` | `test_tv_p4_provider.py` | implemented, tested | none |
| PB2 | `DocumentedMapping.pod_url` | `test_the_request_and_its_limits` | implemented, tested; real evidence open | a real answer |
| PB3 | same | same | implemented, tested; real evidence open | a key with read permission |
| PB4 | GET only | `test_the_adapter_can_change_nothing` | implemented, tested | none |
| PB5 | `own_pod_variable` | `does not run on the Pod` in several tests | implemented, tested; real evidence open | real value |
| PB6 | allocation id = Pod and `startedAt` | `[start]`, `test_a_restart_of_the_pod_renews_nothing` | implemented, tested | none |
| PB7 | `running` | `[state]` | implemented, tested; real evidence open | field name (open) |
| PB8 | `understand` | `[naive stop]`, `[no start]`, `[stop before start]`, P4.1 `stale` | implemented, tested; real evidence open | real answer |
| PB9 | `STATEMENTS` | `[lock]`, `[no lock]`, `[restart]` | implemented, tested; real evidence open | real answer |
| PB10 | same | `[hardware]`, `[two]`, `[cloud]` | implemented, tested; real evidence open | field names (open) |
| PB11 | `ProvisioningEvidence.on_demand`; `interruptible` refuses | `test_on_demand_is_stated_and_never_inferred`, `[spot]` | implemented, tested; real evidence open | evidence of the allocation |
| PB12 | rate for one hour | `[price]` | implemented, tested; real evidence open | real answer |
| PB13 | `evidence_problems` | `[place]`, `[image]`, `[volume]` | implemented, tested; real evidence open | field names (open) |
| PB14 | `billing_url: null` | `test_no_bill_is_ever_asked_for_...` | implemented, tested | none |
| PB15 | `RunpodMonitor.look` | same, `test_the_look_is_bounded_and_every_answer_counts` | implemented, tested | none |
| PB16 | cadence and boundaries unchanged | `test_no_answer_on_the_way_to_the_loading_is_ignored` | implemented, tested | none |
| PB17 | `HttpsTransport` unchanged in this | `test_tv_p4_provider.py` | implemented, tested | none |
| PB18 | `rate_limit`, `RateLimited`, `_get` | `test_a_limit_on_requests_blocks_and_is_not_asked_again` | implemented, tested; real evidence open | real headers |
| PB19 | accounting `/3`: disabled | `test_even_a_proven_interruption_is_not_repeated_automatically` | implemented, tested | none |
| PB20 | `inspect_pod` reports kinds and three understood values | `test_an_inspection_is_one_request_that_permits_nothing` | implemented, tested | none |
| PB21 | two sections of `tv_provider_binding.yaml` | same | implemented, tested; real evidence open | a real answer |
| PB22 | binding `null`; `inspect-provider` needs no manifest | same | implemented, tested; real evidence open | authorization |
| PB23 | `permits: []` everywhere | `test_nothing_but_an_explicit_execution_loads_or_launches` | implemented, tested | none |
| PB24 | two commands added | same | implemented, tested | none |
| PB25 | quick start; steps A to D | `test_every_open_item_is_classified_...` | implemented, tested | none |
| PB26 | nothing loads outside `run` | same | implemented, tested | none |
| PB27 | `provisioning`, `storage`, `software` in the manifest | `test_a_restart_of_the_pod_renews_nothing` | implemented, tested | none |
| PB28 | frozen identities and workload | `test_identities_and_work_are_what_they_were` | implemented, tested | none |
| PB29 | status lines | `test_synthetic_evidence_opens_no_real_run` | implemented, tested | none |

## 3. Simplifications, and what was not built

One Pod request per look instead of three. No live billing, notice feed or guaranteed delay is needed for a supervised TV-1. A changed Pod needs no commit. Not built: downloader, image, S3 client,
resource controller, billing system, background service, further approval, automatic limit at 300 or 400 USD.

## 4. Changed policies and identities

| Identity | Before | Now | Why |
|---|---|---|---|
| resource policy | `6273352f...` | `4a9ac588...` | `version`; `reason`; primary seconds of TV-1 1,800 to 2,700; protected seconds 120 to 300; `infrastructure` 1,000 cents |
| provider accounting, supervised | none | `08500236...` | no guaranteed delay, no automatic retry. The guaranteed form keeps `75caba72...` |
| environment specification | `/1` | `8409a71e...` (`/2`) | Ubuntu 24.04, x86-64, CUDA runtime, driver level, compute capability, BF16 as separate entries |
| manifest of a run | `/2` | `/3` | artifacts, provisioning, filesystems. A `/2` file is read with its own digest and never executed |
| artifact manifest | none | `59be0f13...` | new |

The digest of the campaign configuration (`3419692f...`) and all other accepted identities are unchanged; `approved_resources(first_version=True)` still gives the first policy. A campaign that was launched
under the first policy is refused with the second one, in reading and in execution: nothing is reset, moved or renewed. No such real campaign is known.

## 5. Model and environment

Seven files, two directories, revision `6a6f4aa4197940add57724a7707d069478df56b1`. Expected digests are recorded for both shards and both tokenizer files. Those of `config.json`,
`generation_config.json` and the index are **unresolved** and block a real run until published values are entered. The names of the shards come from the index and are checked: exactly two, numbered, with the
expected digests. BF16, architecture, 8,030,261,248 parameters, index and tokenizer pipeline are checked by the existing functions.

Environment: Ubuntu 24.04, x86-64, Python 3.12, torch 2.14.0+cu130, transformers 5.20.2, tokenizers 0.23.3, safetensors 0.8.0, numpy 2.5.5. The driver build is read from `/proc/driver/nvidia/version` or
`nvidia-smi`, the CUDA level with `cuDriverGetVersion` of the driver library; what cannot be read is "unavailable" and refuses. None of this was run on Linux or with a GPU.

## 6. Provider mapping, and what no real answer has confirmed

`configs/validation/tv_provider_binding.yaml` has two parts. `documented` holds what your specification states: the address `GET /v2/pods/{id}`, Bearer authentication, `startedAt`, `stopAt`, `locked`,
`restarts.policy`, the hourly `cost`. Only `inspect-provider` uses it. `binding` decides executions and is `null`: every real run is refused. Open until one real answer was seen: the names for state, GPU model and
count, secure cloud, data centre, image, volume and mount; the unit of `cost`; the headers for limits on requests; whether the kind of rental is shown at all. A CPU Pod can answer all of it except the GPU fields.

## 7. Shutdown: calculation and residual risk

    1,556 s work + 120 s to publish + 300 s planned for the shutdown = 1,976 s;  2,700 s - 1,976 s = 724 s for the preparation
    latest stop of an unused allocation = 2,700 s - 300 s = 2,400 s after its start; the exposure then is 2,700 s = 600 cents

The 724 s are a calculation. The 1,556 s rest on rate floors that nobody measured. What can go wrong and is not prevented:

- A hung kernel cannot be interrupted. The machine then runs until the scheduled stop, and longer if the provider is late. The account keeps growing until its end is shown.
- Each of the three sessions hashes 16.1 GB twice and loads it once inside its 300 s. Below about 160 MB per second the session ends unfinished and its time is paid. `verify-model` on the machine shows the rate before.
- A driver library or kernel module that answers differently from its documentation refuses the run after the machine is rented.

## 8. Money and storage

| Part | Cents | Used by |
|---|---|---|
| execution | 12,500 | all phases; TV-1 has 700 of it |
| shared infrastructure | 1,000 | volumes that say `shared`; inside the former 13,500 |
| retries | 1,500 | TV-1 has 300 of it |

Examples from the tests: a shared volume of 1,000 cents is admitted, 1,001 refused; one of TV-1 fits with 100 beside the exposure of 600, not with 101. At one cent an hour, a volume created 10 h before the
machine counts 13 begun hours at 7,300 s, over two Pods and a pause, once. A late bill of 950 cents opens a final account and makes a replacement cost 950 + 600 = 1,550: refused.

A volume whose quotation does not say who uses it is paid by the phase. Storage is reported in five kinds (`TV_1_OFFLINE_READINESS_PROPOSAL.md`); no cost is derived from the volume of captured activations.

## 9. Integrated scenarios

| | Result | Main tests |
|---|---|---|
| A | pass | `test_prepare_run_analyze_and_reconcile_in_processes_of_their_own` |
| B | pass | the seven tests of section B of the file, `test_a_stop_that_moves_at_the_settlement_loses_no_result`, `test_an_interrupted_session_is_taken_over_on_another_pod_within_the_same_time` |
| C | pass | `test_passing_the_stop_and_the_allowance_ends_no_liability` |
| D | pass | `test_the_partition_of_the_approved_money`, `test_who_pays_for_the_volume`, `test_a_shared_volume_counts_once_over_machines_and_its_whole_life` |
| E | pass, see below | `test_650_and_67_and_27_are_744`, `test_tv_p41_reconciliation.py` (10 and 1,001) |
| F | pass | `test_every_unsafe_field_refuses_before_the_loading`, `test_a_limit_on_requests_blocks_and_is_not_asked_again`, `test_tv_p41_safety.py` (timeouts, stale answers) |
| G | pass | `test_no_bill_is_ever_asked_for_and_one_look_is_one_request`, `test_without_a_bill_and_without_a_complete_price_nothing_starts` |
| H | pass | A runs without a feed; `test_even_a_proven_interruption_is_not_repeated_automatically` |
| I | pass | `test_every_other_set_of_files_is_refused`, `test_a_first_observation_is_no_expectation`, `test_a_link_is_no_ordinary_file` |
| J | pass, simulated devices only | `test_accelerator_facts_come_from_the_device_and_have_no_fallback`, `test_tv_p4_provider.py` |
| K | pass | `test_a_manifest_belongs_to_the_filesystems_that_it_was_prepared_on`, storage tests of P4 |
| L | pass | `test_nothing_but_an_explicit_execution_loads_or_launches`, `test_synthetic_evidence_opens_no_real_run` |
| M | pass | `test_an_interrupted_session_...`, `test_a_restart_of_the_pod_renews_nothing`, `test_tv_p4_reconciliation.py` |
| N | pass | `test_identities_and_work_are_what_they_were`, `evidence/identities_after.txt`, `evidence/workload_after.json` |
| O | pass | `test_the_real_preparation_names_what_is_missing_and_starts_nothing` |

E: 650 + 67 + 27 = 744 is already above 700. The refusal of a supervised machine names 810, because the whole exposure counts since TV-1-P4.1: at least 420 s to the stop and 300 s planned are 160 cents.

## 10. Review

An independent read-only reviewer inside this session read the requirements and the changes and wrote reproductions. No Critical or High finding.

| Finding | Class | Severity | Disposition |
|---|---|---|---|
| R1 a volume that nobody called shared was moved out of the money of the phase | T1, FO7, SD4 | Medium | fixed; the phase pays unless "shared" is said |
| R2 a released machine was reported as costing money until a bill came | T1, FO17 | Medium | fixed |
| R3 a comment promised that campaigns of the first policy can be analyzed | T1, wording of section 6 | Low | text corrected; section 4 |
| R4 `prepare` said COMPLETE without the filesystems | T1, MA26 | Medium | fixed |
| R5 a limit on requests seen in one answer was replaced by the next | T1, PB15, PB18 | Low | fixed |
| R6 a TV-1 quotation accepted a volume of TV-2 | T1, FO7 | Low | refused |
| R7 a bill was lost when the start of the Pod was missing (older than P5) | T1, FO13 | Medium | fixed |
| R8 an image named by its tag would refuse every run | T2 | Low | a tag neither confirms nor contradicts the stated digest; the name has to agree |
| R9 long pauses were cut to an hour; older header form; displayed remainder too high | T1, PB18; display | Low | fixed |
| R9 the first environment specification has no reader any more | T4 | Advisory | the file is kept |

Found by my own review and tests: `verify-model` ended with an error on a changed tokenizer (T1, MA9, Low); an unreadable host lost the time of the Pod (T1, FO13, Medium); the preparation did not name
the missing binding, digests and evidence (T1, scenario O, Medium); "execution: complete" was shown while required cases had not run (T1, FO17, Medium; the state of the phase itself was right). All fixed.

Seven tests for the findings of the reviewer fail on the sources before the correction (`evidence/review_defects_before_fix.txt`). Ten defects were planted one at a time in a copy; nine were noticed at once,
the tenth, a workflow check with a second one behind it in the monitor, after its test was made to ask for both (`evidence/planted_defects.txt`).

## 11. Regression

The source was frozen before the first accepted group and was the same after the last one: 637 files, SHA-256 of the list `53926045161fa52a30691efd46aa3eeebc358b2ada11f8359e18a42c9c99e74a` (`evidence/tree_before.sha256`). After that only this
section was completed. One test process at a time; no group was interrupted for memory. One slice of the models suite outlasted the limit of the calling tool and went on to its end by itself; a lock kept others from starting beside it.

| Profile | Accepted before | Now | Runs |
|---|---|---|---|
| models | 4,064 passed | 4,139 passed, 0 failed (184 files) | once |
| core | 1,548 passed, 1,725 skipped | 1,531 passed, 1,817 skipped | twice, equal |
| data | 1,829 passed, 1,542 skipped | 1,812 passed, 1,634 skipped | twice, equal |

Node ids: collected and executed agree in both directions; none twice. 4,064 - 30 + 105 = 4,139. The 30 are `test_whichever_answer_shows_it_the_look_refuses_and_keeps_the_cost` with `[-2]` and `[-3]`: the second and third
answer of a look that has one answer now (section 12, `evidence/explained_missing_ids.json`). Of the 105 new ones 92 need a model and are skipped in core and data: 1,548 - 30 + 13 = 1,531 and 1,829 - 30 + 13 = 1,812. Every other
accepted id has its earlier result. 21 tests are deselected as before (they need the network or real files), and one module still cannot run here (`reasoning-gym`).

## 12. Changed expectations of accepted tests

| Test file | Was | Is | Why |
|---|---|---|---|
| `test_tv_p41_safety.py` | a defect in the first, second or third Pod answer of a look (`[-1]`, `[-2]`, `[-3]`) | the one answer of a look: 30 ids with 2 and 3 are gone | PB15: one GET. "Nothing observed is dropped" is still tested for every field and every look |
| same | 12 requests on the way to the loading; n-th answer while work runs | 4 looks; n-th poll | same |
| same | a Pod that restarts between two answers of a look | between two looks | same |
| same | a silent or malformed third answer keeps the first ones | that look knows nothing and refuses | same; what earlier looks recorded stays |
| `test_tv_p4_provider.py` | quotation `/3` is unknown; environment `/1` | `/4` is unknown; `/2` | new versions |
| `test_tv_i22_loading.py` | driver from a private torch function | from the driver; no fallback | MA19 |
| `test_tv_p2_sizing.py`, `test_tv_p3_workflow.py` | 1,800 s; 120 s protected | 2,700 s; 300 s | SD9, SD12 |
| `test_tv_p3_governance.py` | digest of the first policy; checklist | the second digest; two more items | section 4; scenario O |

No threshold, tolerance or refusal was weakened.

## 13. Science and numbers

Unchanged: fixture (32 questions, 8 and 24), thresholds and G4, isolated reference, RP11, supplement, H13, sampling, capture, retention, retries, qualification, metadata limits. TV-1 has 33 cases, 30 operations, at most
580 sampled tokens; 56 forwards / 9,430 tokens, 128 / 21,276, 256 / 42,552. The hybrid campaign has 28,179 / 76,880,787 and 56,358 / 153,761,574. No file of GD-I1 was changed. The hybrid reference stays an unqualified candidate.

## 14. What is still needed from outside

1. Your review and commit. 2. One accounting history, whose id is committed. 3. Three published digests. 4. One reviewed real answer of the provider and the binding made from it. 5. The model on the volume, verified there.
6. The storage check on that volume, from a second machine too. 7. Quotation and evidence of the actual Pod. 8. The observed environment. 9. Your approval of the criteria, and your word on a standard storage boundary. 10. Your explicit start.

## 15. Procedure, in this order

1. **Commit** the reviewed code. 2. **Look:** `inspect-provider` on a Pod of yours, the published digests; commit both. 3. **Acquire:** volume, the seven files, `verify-model`, `check-storage`. 4. **Rent** one H200 with
`stopAt` at most 2,400 s after its start; `check-environment`, `prepare` with quotation and evidence. 5. **Execute** with `run --execute`, watching. 6. Stop, release and confirm it; `analyze`; `reconcile`.

Each step needs its own authorization. The commands are in `TV_RESEARCHER_QUICK_START.md`.

## 16. Decisions that need you

None blocks the review. Two facts are yours to supply: the published digests of three small files, and the review of one real provider answer. The two shard names are taken from the index of the publisher, because the
repository does not record them (T2).

TV-1-P5 READY FOR INDEPENDENT OFFLINE REVIEW. No acquisition, provisioning or spending is authorized. Pretrained execution remains unauthorized. Validation levels 2 to 5 remain unestablished.
