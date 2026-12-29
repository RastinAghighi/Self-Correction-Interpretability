# TV-1-P7.2: network volumes in the documented form of the RunPod API v2

Status: **final correction complete, ready for independent acceptance.** Section 10 has the correction of the finding T2. Base: `300d7c9ac150ffe43e857a04cc8ded516327e567` on `activations`. Nothing is staged or committed. All work was offline, on the CPU, with invented answers. No provider was asked, and
no observed answer of a real Pod exists. `binding` in `configs/validation/tv_provider_binding.yaml` is still `null`. TV-1 is NOT ADMITTED; scientific execution is NO-GO.

T1: defect against an approved requirement. T2: decision of the owner needed. T3: limitation that needs no change now. T4: cosmetic.

## 1. Source of the documented form

The owner supplied it with the approved brief; it was not looked up again here and it is no evidence about a real answer.

| | |
|---|---|
| Repository and commit | `runpod/docs`, `f2816d8b9fcad61c2615fd9f1ad08001679da423` |
| Specification | `api-reference-v2/openapi.json`: `BaseMounts`, `Mounts` (about line 1941), `PersistentMount`, `NetworkMount` (2015), `PodRestartPolicy` (4607), `PodRestarts` (4616), `PodRestartsInput` (4671) |
| `mounts.network` | a list of at most four entries |
| one entry | an object with exactly `volumeId` and `path`, both text and both required |
| `mounts.persistent` | the persistent volume disk, a `PersistentMount` object. It and network volumes exclude each other |
| meaning | each volume once, mount paths do not overlap, can be changed after the Pod was made |
| restart policy | `ALWAYS` (default), `ON_FAILURE`, `NEVER`. `NEVER` stays required; an answer with `max: null` is accepted. When a Pod is made with `NEVER`, `max` is left out |

## 2. What was wrong before

`evidence/before.json` of the review archive has the baseline against the same eight answers.

* The adapter reads names joined by dots through objects. No such name, also none with an index, reaches into a list. The two names that were listed, `networkVolumeId` and `networkVolume.id`, are not in the documented answer.
* A binding with a volume name therefore refused every documented answer, also the right one. A binding **without** one was permitted and accepted every answer: another path, no volume, a volume named twice.
* Even a matching single name confirmed the identifier only. That the provider mounts this volume at the path of the evidence was never compared.
* `inspect-provider` did not report the list at all.

No unauthorized execution followed from this: the real binding was and is `null`, and every real execution is refused.

## 3. What decides now

`network_volumes()` in `src/selfcorr/validation/technical/provider.py` reads exactly `mounts.network`. It is no query language and uses no position. The result is `none`, `valid` or `invalid`; if one entry is wrong, no entry is used.

* **Same entry.** `attachment_problems()` asks for exactly one entry with the `volume_id` *and* the `mount` of the provisioning evidence. The order of the list means nothing.
* **Refused as a whole:** a wrong type of `mounts`, list or entry; a missing, empty or unusable value; an undocumented property of an entry; more than four entries; a volume or a path that appears twice; a mount inside another one; the field `mounts.persistent` beside an entry (section 10).
* **Paths** are judged as text with the rules of a Linux container on every host: absolute, printable ASCII without space and backslash, no `.`, `..`, `//` and no `/` at the end. Upper and lower case differ. `/workspace/cache` lies inside `/workspace`, `/workspace2` does not. Nothing is
  corrected: another spelling is refused.
* **Older single names** never confirm anything. If the answer has one and it names a volume that is not in the list, the answer contradicts itself and is refused.
* **At every look.** The comparison is part of `evidence_problems`, which `RunpodMonitor.look` calls for the request, the session, the reservation, the last look before the weights and every poll of the guard. A volume that is moved, replaced or removed ends the work like every other lost
  safeguard.
* **Accounting goes on.** The reader never raises. Identity, time, price and scheduled shutdown of the same answer are kept and recorded, and `reconcile` does not ask about volumes.
* Quotation against evidence, the local mount, and the places of workspace and output are checked as before.

## 4. Bindings

| Binding | `network_volumes: mounts.network` |
|---|---|
| real | required. `load_binding` refuses a file without it, so `--pod` and `reviewed` refuse too. The monitor also refuses at each look, if such a binding came to it in another way |
| simulated, of the accepted tests | may leave it out; those contracts with invented names are unchanged |
| the reviewed file | `binding: null`, unchanged |

Only the one value can be written, so no other place can be named. `volume_id` remains for the older simulated contract; beside the list it can only refuse. Without provisioning evidence, a real binding or one with the list reports that no volume is stated.

## 5. The look for a person

`tv-provider-inspection/3` has a new part `network_volumes`: `state`, the kinds of `mounts`, `persistent` and `network`, the number of attachments, for up to four entries the kinds and whether they are usable, the number of undocumented properties, and the contradictions in fixed sentences. It
repeats no identifier, no path and no name of an undocumented property. A Pod without a network volume is `none` and no error. An answer about another Pod is refused as before; if the answer does not name its Pod, only the form is reported. The report permits nothing.

## 6. Requirements

Tests are in `tests/unit/test_tv_p72_network_mounts.py`.

| | Implementation | Tests |
|---|---|---|
| NV1 | `network_volumes`, `RunpodBinding.network_volumes` | `test_the_volume_at_its_path_is_confirmed`, `test_no_other_place_can_be_named` |
| NV2 | `network_volumes`, `container_path`, `MOST_VOLUMES`, `VOLUME_ID` | `test_everything_else_confirms_nothing` (B, D) |
| NV3 | `attachment_problems`; `workflow._provisioning_problems` unchanged | `test_identifier_and_path_on_different_entries_confirm_nothing`, `test_quotation_and_evidence_name_one_volume`, `test_the_local_place_is_still_judged` |
| NV4 | exact entry, sorted attachments | `test_the_order_of_the_list_means_nothing`, `test_another_order_at_every_look_changes_nothing` |
| NV5 | `network_volumes`, `OLDER_NAMES`, `attachment_problems` | `test_everything_else_confirms_nothing` (B, C), `test_a_single_name_can_only_refuse_beside_the_list`, `test_a_persistent_field_beside_a_right_volume_refuses`, `test_other_kinds_of_mounts_are_no_conflict` |
| NV6 | `network_volumes`, `container_path` | `test_everything_else_confirms_nothing` (C5 to C7, D) |
| NV7 | `evidence_problems`, `RunpodMonitor.look` | `test_every_look_judges_the_volumes_again`, `test_a_volume_that_changes_before_the_loading_refuses`, `test_a_volume_that_changes_while_work_runs_ends_it`, `test_a_damaged_list_hides_no_running_machine`, `test_a_right_volume_excuses_nothing_else`, `test_a_disk_that_appears_before_the_loading_refuses_and_is_charged`, `test_a_disk_that_appears_while_work_runs_ends_it` |
| NV8 | `inspect_pod` | `test_an_inspection_reports_the_form_and_no_value`, `test_an_inspection_of_another_pod_says_nothing`, `test_nothing_sensitive_is_ever_repeated`, `test_an_inspection_tells_a_disk_and_opens_nothing`, `test_a_conflict_repeats_nothing_of_the_disk` |
| NV9 | `load_binding`, `NOT_READ`, `NO_VOLUME_STATED` | `test_a_real_binding_without_the_list_is_never_loaded`, `test_without_evidence_no_volume_is_confirmed`, `test_without_the_reviewed_binding_nothing_is_asked` |
| NV10 | the test file; no accepted test was changed | planted defects in the review archive |
| NV11 | only `provider.py` and `tv_provider_binding.yaml` changed outside tests and documents | accepted suites, section 7 |
| NV12 | this report, the deployment guide, the comments of the configuration | - |

## 7. Verification of the first version

Results of the first version (176 tests, archive `TV-1-P7.2`, SHA-256 `156a98a2...`). Section 10 has those of the final one.

| | Result |
|---|---|
| before and after | eight documented answers. Before: no binding confirms the right pair, and a binding without a volume accepts all eight. Now: both orders of the right pair are accepted, the six others are refused |
| models profile, 69 files | 2,885 passed, 2 skipped (symbolic links need a privilege on Windows), 0 failed |
| compared per test with the last accepted run (TV-1-P7, P7.1) | 2,711 tests: none missing, none with another outcome. Added: the 176 tests of this increment |
| core and data profiles, 12 files each | 672 passed, 328 skipped, 0 failed in each. The skipped tests need the libraries of the models profile, 47 of them in the new file |
| planted defects, in copies | 29 of 29 found; the unchanged copy passes all 176 tests |
| independent read-only review | one small T1 and one wording corrected and rechecked; one T2, corrected later (section 10) |

Files: all `test_tv_*`, the related storage, ledger, authorization, freshness, configuration, hygiene, inventory, command and register tests. Each file ran in a process of its own. The complete regression in five profiles was not run, because outside tests and documents only the provider adapter and its
configuration changed. A first round of planted defects was discarded: its unchanged copy failed, because its temporary directory lay inside the copied checkout. The background run was stopped once for low memory after 44 files; the files that were not finished ran afterwards.

## 8. Identities

| | |
|---|---|
| implementation identity | changes, because one source and one configuration file changed: `impl-05e7a790b242` to `impl-b8ec0d421a38` |
| what that invalidates | anything that names the earlier implementation or commit: a run manifest, an approval of the criteria, an evidence record. **None exists for a real TV-1**, so nothing has to be repeated. `prepare` and `approve-criteria` come after the commit of this change |
| inspection report | `tv-provider-inspection/2` to `/3`. No real report exists |
| unchanged | execution plans, reference schedules, tolerances, resource policy, accounting, dependency pins, model revision and files, container context (`build_inputs_sha256` covers no file of `src` or `configs`), dataset inventories and the formats of binding, evidence, quotation and manifest |
| image | an image is named by the commit that it was built from. None was built |

## 9. What only a real Pod can show

1. That a real answer has `mounts.network` in the documented form, on a CPU Pod and on the H200. The operator runs `inspect-provider` once with permission and looks for `state: valid`, the expected number of attachments and no undocumented property.
2. How a Pod without a network volume looks: no `network`, an empty list or `null`. The first two are `none`, `null` is `invalid`. All three refuse an execution.
3. That the provider writes the path as it was entered. If it adds a `/` at the end, the answer is refused and the rule needs a decision; it is not repaired silently.
4. That identifiers fit the contract of evidence and quotation (letters, digits, `_`, `-`, at most 64).
5. That `mounts.persistent` is absent on a Pod with a network volume. If a real answer has `null` there, it is refused, and only a review of that answer may change the rule.
6. The remaining fields of the binding, which this increment did not touch.

Known limits (T3): the supervised tests need a temporary directory without spaces and with ASCII names. An additional property that the provider adds to `NetworkMount` later will refuse until somebody reviews it. The provider's statement
does not prove what is mounted inside the container; the marker of `check-storage` and the local checks remain necessary.

## 10. Final correction: a persistent volume disk beside network volumes (T2)

**Finding.** The specification says that a persistent volume disk and network volumes exclude each other. The first version accepted an answer with both if the network volume was right, because the supplied definitions did not name the field. The owner then supplied it from the same commit: `BaseMounts`
has `persistent` (a `PersistentMount` object) and `network`. It was not looked up here.

**Rule.** If `mounts.network` has an entry, `mounts.persistent` has to be **absent**. Every value that stands there refuses every execution, whatever the identifier and the path say.

| `mounts.persistent` | beside network volumes | without network volumes |
|---|---|---|
| absent | no conflict | `none`, no execution |
| an object, also an empty one | refused | reported as `object`, `none`, no execution |
| `null` | **refused.** The definition gives `null` no meaning, so it does not show that there is no disk. It is present, not absent, and is reported as `null` | reported as `null`, `none`, no execution |
| false, zero, text, a list, any other value | refused | reported with its kind, `none`, no execution |

* Only the presence of the name is judged. Its value decides nothing, is never repeated and is not validated further: this is no reader of storage in general.
* Other kinds of mounts are no conflict, and nothing outside `mounts` with this name is.
* The comparison is part of the reader, so the last look before the weights and every poll see a disk that appears later. Time, price, shutdown and reconciliation go on as with every damaged list.
* The identity of the implementation changes again, to `impl-944f09dd8a96`. Section 8 holds unchanged: no real record names an earlier one.

**Before and after**, with the same 15 invented answers (`evidence/t2_before.json`, `t2_after.json`): the first version accepted all eleven answers that have a persistent field beside the right volume; now all eleven are refused. The two valid ones (network only, another kind of mount beside it) are
accepted before and after, and the two without a network volume are refused before and after.

| Verification of the final version | Result |
|---|---|
| models profile, 24 affected files | 1,382 passed, 2 skipped (symbolic links need a privilege on Windows), 0 failed |
| compared per test | 1,150 tests of the last accepted run: none missing, none with another outcome. The 176 tests of the first version: text unchanged, all passed. Added: 58 |
| core and data profiles, 7 files each | 284 passed, 176 skipped (they need the models libraries), 0 failed in each |
| planted defects, in copies | 38 of 38 found, among them the comparison left out, truthiness only, and `null` taken for absent; the unchanged copy passes all 234 tests |
| independent read-only recheck | T2 closed; no finding T1 to T3; one wording of this report corrected |

The affected files are those of provider, supervised workflow, accounting, reconciliation, safety, inspection, artifacts, deployment, container, commands, freshness, configuration, hygiene, inventory and register. The complete regression was not repeated, because the code changed in one function of the provider adapter only.
