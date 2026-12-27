# TV-1-P6: deployment and acquisition readiness

Combined with GD-P1 (`docs/GD_P1_LOCAL_ACQUISITION_AND_CHARACTERIZATION_REPORT.md`). Baseline: `17c5637` on `activations`, the accepted package TV-1-P5.1/GD-I1.1
(`d769b72adba4d261ade20351431157f2de3c294d7919a4335a29bd596a85272b`).

> OFFLINE / SYNTHETIC. TV-1 NOT ADMITTED. No real provider compatibility established. No real model or tokenizer artifacts acquired or executed. No empirical dataset characterization
> established. No global scientific deduplication performed. No scientific population released. Hybrid reference remains an unqualified candidate. Validation levels 2-5 remain unestablished. No
> expenditure or provisioning authorized. Scientific execution remains NO-GO.

**Result.** What the publisher states about all seven model files is now recorded, and none of these files is here. The software of the H200, a fallback image and the order of all steps are prepared and were never
tried. Costs that begin before the first launch can be recorded without a new budget. `tv.py prepare` says of every open item what closes it. No limit, threshold, policy or authority changed.

**State.** `HEAD` is still `17c5637` on `activations`; nothing is staged, committed or pushed. 30 files are modified and 12 are new and untracked, 653 together; none is gone. The lists of both tracks are in `changes/` of the package. An unrelated
untracked file of the owner was not opened; while it lies there, a checkout does not count as clean, so real commands need a clean clone. New: `configs/dedup/acquisition_v1.yaml`, `constraints/tv1-h200.txt`, `containers/tv1-h200/Dockerfile`, `docs/GD_P1_LOCAL_ACQUISITION_AND_CHARACTERIZATION_REPORT.md`, `docs/TV_1_DEPLOYMENT_GUIDE.md`, `docs/TV_1_P6_DEPLOYMENT_AND_ACQUISITION_READINESS_REPORT.md`, `src/selfcorr/data/acquisition.py`, `src/selfcorr/dedup/characterize.py`, `src/selfcorr/testing/acquisition_world.py`, `tests/unit/test_gd_p1_acquisition.py`, `tests/unit/test_gd_p1_characterization.py`, `tests/unit/test_tv_p6_deployment.py`.

## 1. What changed

| Part | Change | Why |
|---|---|---|
| `configs/validation/tv_model_artifacts_v1.yaml` | three git blob ids, seven sizes, source TV-1-P6-D1 | MD2-MD6 |
| `validation/technical/artifacts.py` | published sizes are compared; the specification (`established`, `incomplete`) and the local files (`missing`, `present_unverified`, `invalid`, `verified`) are reported apart | MD8 |
| `authorization/liabilities.py`, `campaign_ledger.py` | a Pod that was stated to have no accelerator: no GPU seconds, its own price, refused for every execution; one that was charged, timed or priced before cannot be stated so | FR9, AP16, AP17 |
| `workflow.py`, `scripts/tv.py` | `open-account` for a volume or CPU Pod before the first launch; `readiness` groups the existing open conditions by kind | FR9, FR17 |
| `proposal.py` and the regenerated proposal | two closed items: the published identities and the storage boundary of TV-1 | FR1, FR12 |
| `constraints/tv1-h200.txt`, `containers/tv1-h200/Dockerfile` | requirements with `torch==2.14.0+cu130`, which no CPU wheel satisfies; a fallback image without a default base, so that no digest is invented | DE2-DE6, FR3, FR4 |
| `docs/TV_1_DEPLOYMENT_GUIDE.md` | 23 steps with place, needed state, network, cost, success and refusal | FR6 |

Reused without a change of their rules: `prepare`, `run`, `analyze`, `reconcile`, `verify-model`, `check-environment`, `check-storage`, `inspect-provider`, `approve-criteria`, `init-accounting`, the ledger, the smoke plan, the
environment specification and the preflight checks.

## 2. The seven files

Repository `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, revision `6a6f4aa4197940add57724a7707d069478df56b1`. The ids of the small files and the sizes are inputs that the researcher established in the review TV-1-P6-D1 (tree listing
and matching ETags). Nothing was looked up for this increment. A git blob id is not the SHA-1 of the raw file; the existing computation is kept.

| File | Bytes | Published identity |
|---|---:|---|
| `config.json` | 826 | git blob `cccf055d6f8f210387a248c91dc40e0c7a4bafab` |
| `generation_config.json` | 181 | git blob `b0334803c2c033a8276ccec19455277343e0b5d3` |
| `model.safetensors.index.json` | 24,240 | git blob `a280ed71c93ae808a4fde848adcbee94fe5ee3d4` |
| shard 1, seen as `model-00001-of-000002.safetensors` | 8,667,826,246 | SHA-256 `7e6b24744354ef4ba547547cc758339090f46ba2da917845cfc69f7d4ded9edb` |
| shard 2, seen as `model-00002-of-000002.safetensors` | 7,392,730,108 | SHA-256 `19fb83b79bd0d06d49b7cf6f86b83f5183cd292aa2c028d633ca4fceac1ae742` |
| `tokenizer.json` | 9,084,480 | SHA-256 `b9c9eb63a8e03059914880f918cd28a880dec8b6e15e4461e1ff677e3743dbb8` |
| `tokenizer_config.json` | 3,071 | SHA-256 `8ac8c85fb242563c2260baec0909debd69d718af6a0b3d90e6cab62b4d341cd5` |
| **seven files** | **16,069,669,152** | |

The index names the shards; the names above are what D1 saw and are not built into the check. The unusual total `000002` is accepted because of the index and not because of a rule about names.

## 3. Costs before the first launch

`open-account --account volume:ID` and `open-account --account POD@START --without-accelerator --minor-units-per-hour N` write an ordinary consumption record from the real beginning, so the existing ledger counts it.

| Checked with plain numbers | Expected | Found |
|---|---|---|
| CPU Pod, 2 h at 50 cents, beside 600 cents for the H200 | 700 of 700 cents: loads | loads |
| the same at 51 cents | 702: refused | refused, `money_minor_units: 702` |
| CPU Pod 100 cents, first H200 100 s (23 cents), replacement stops 2,296 s after its start (577 cents) | 700: loads | loads |
| the same, one second later | 701: refused | refused, `money_minor_units: 701` |
| volume opened 4 h before the H200, two machines use it | charged once by the hour, from the shared 10 USD | one account, 6 begun hours, 6 cents |
| CPU Pod: 7,200 s | 0 GPU seconds; the 2,700 s stay whole | whole |

A CPU Pod is paid from the money of TV-1 and reduces what is left for the H200. That is the conservative reading of the existing budgets, not a new one. The identity text of `ProviderAccounting` speaks of the ceiling rate of the
quotation; for such a Pod the stated or observed price of the Pod takes its place. The text is unchanged because it is part of an established identity.

## 4. What the real preparation says today

`python scripts/tv.py prepare --phase TV-1 --no-standard-storage-boundary` is `INCOMPLETE, not executable`. Open are the external files, observations of the machine, evidence of the provider, the commit, and the approvals; under *blocker
of the implementation* stands nothing. `verify-model` says `specification of the publisher: established; local files: missing` and ends with exit code 1. `run --execute` on that manifest is refused before anything is loaded.
`accounting_id` and the provider binding are `null`. No approval of criteria was recorded.

The stated absence of a storage boundary counts for TV-1 only. The plan keeps every storage reference, transition and boundary check, and `analyze` asks for each; TV-5 keeps its own obligation.

## 5. Demonstration

`demo_p6.py` in the package, eleven processes in sequence: the real files are missing; the real preparation is incomplete; the real run is refused; a volume and a CPU Pod get accounts; the Pod ends; a synthetic H200 is prepared; a start
away from it is refused; it ends; a replacement is prepared with the time that is left, and loads three times. Four accounts exist at the end, one for the volume. Random weights, an invented provider.

## 6. Independent review

One fresh reviewer read the whole change set without writing to it, and executed probes on copies. Findings about this track; those about the other are in its report.

| Class | Severity | Finding | Requirement | Resolution |
|---|---|---|---|---|
| T1 | Medium | a Pod with an older record that holds only seconds, a bill or a price could be stated to have no accelerator, and its GPU seconds disappeared (executed: 4,200 s became startable) | AP16, FR9, A7 | fixed in `Liabilities`, so for every writer; `test_a_pod_that_was_charged_or_timed_before_never_loses_its_seconds` |
| T1 | Low | two empty artifact directories were `invalid` instead of `missing` | MD8 | fixed; `test_empty_directories_are_missing_files_and_not_invalid_ones` |
| T1 | Medium | found while writing: the first draft of the deployment guide had wrong blob ids | MD2, FR6 | replaced from the configuration and compared with the brief; a test now binds identities, sizes and options of the guide to the configuration and the command |
| T1 | Low | fault injection: no test of this increment noticed when the comparison of blob ids was removed (one of TV-1-P5 did) | A3 | `test_a_small_file_of_the_right_size_with_other_content_is_refused` |
| T2 | Low | who pays the CPU Pod, and that it has no GPU seconds | FR9 | TV-1, charged in full; see *Decisions* |
| T4 | Advisory | the generated inventory lists its own e-mail-like strings again with each generation | - | deferred, older behaviour |

Fault injection on temporary copies: 15 corrections of both tracks were removed one at a time. Each named test passed without and failed with the change (`evidence/fault_injection`).

## 7. Conditions

Status: **E** existing, preserved and verified offline · **N** newly implemented and verified offline · **P** procedural guidance completed · **R** implemented, awaiting real evidence · **A** awaiting external acquisition or authority · **B** blocked by an
identified issue (none).

| Id | Status | Where |
|---|---|---|
| MD1 | E | repository and revision in the manifest |
| MD2 | N | three blob ids and sizes |
| MD3 | N | source text of the manifest; no external call was made |
| MD4 | E | four SHA-256 values unchanged |
| MD5 | E | shards from the index; six-digit total tested |
| MD6 | E | seven files, extra files refused; total 16,069,669,152 bytes |
| MD7 | N | section 8 |
| MD8 | N | `specification`, `local` |
| DE1 | A | guide, step 14 |
| DE2 | E | `tv_environment_v2.yaml` unchanged; `tv1-h200.txt` agrees with it (test) |
| DE3 | P | guide, S4 |
| DE4 | N | `containers/tv1-h200/Dockerfile`; inspected and never built |
| DE5 | E | an image without a digest is refused; the recipe has no default digest |
| DE6 | P | the build context is `constraints/` alone |
| DE7 | P | guide, S2 |
| DE8 | P | guide, step 2 |
| DE9 | E | a dirty or unidentified checkout is refused |
| DE10 | P | guide, S3 |
| DE11 | P | guide, order of the stages |
| DE12 | R | `verify-model` at the final place, steps 10 and 16 |
| DE13 | E | `check-environment`, `check-storage` |
| DE14 | R | throughput printed by `verify-model`, step 16 |
| DE15 | P | stated as a wish; no code compares it |
| DE16 | E | 300 s and 2,400 s, money unchanged |
| DE17 | E | policy `4a9ac588…` unchanged |
| DE18 | P | stages S0 to S6 |
| AP1 | P | guide, S2 and S3 |
| AP2 | P | guide, S3 |
| AP3 | P | guide, step 2 |
| AP4 | P | guide, S2 |
| AP5 | P | pinned revision in both download commands |
| AP6 | P | small files first, compared before the shards |
| AP7 | R | index and digests; verified on synthetic files |
| AP8 | R | both digests and the loader of the generation; synthetic files |
| AP9 | E | links, junctions, caches and extra files are refused |
| AP10 | E | no second verification exists |
| AP11 | P | guide, step 9 |
| AP12 | P | guide, table of what each machine can show |
| AP13 | N | `constraints/tv1-h200.txt` |
| AP14 | P | guide, S4 |
| AP15 | P | guide, S4; build context |
| AP16 | N | one history; replacement tested |
| AP17 | N | section 3 |
| AP18 | E | sections 1 and 8 |
| FR1 | N | section 2 |
| FR2 | E | seven files, tests of P5 and P6 |
| FR3 | N | `constraints/tv1-h200.txt` |
| FR4 | N | recipe, inspected and never built |
| FR5 | P | guide, S4 |
| FR6 | P | `docs/TV_1_DEPLOYMENT_GUIDE.md`, tested against the configuration |
| FR7 | P | guide, step 6 |
| FR8 | E | `null` |
| FR9 | N | section 3 |
| FR10 | E | `33e27efa…` |
| FR11 | A | guide, step 13; no approval exists |
| FR12 | N | decision recorded in proposal, quick start and guide |
| FR13 | E | tested by removing a boundary record |
| FR14 | E | `null`, refused |
| FR15 | P | guide, *The look at the provider* |
| FR16 | P | guide; the ledger refuses a CPU Pod for execution |
| FR17 | N | `workflow.readiness`, section 4 |
| FR18 | E | sections 1 and 8 |

## 8. Identities

All recomputed from the final source and equal to the accepted ones; the workload is equal too.

| Unchanged | SHA-256 |
|---|---|
| fixture | `0744c30ce35dbed6f0a11ebf48d26c8a57effff2b75cd25a6c12ad8ddec25ea6` |
| numerical policy | `33e27efa6dea58e57a214a57529a58e31d396f699ac0189e9a8625e2d20ec71d` |
| isolated checkpoint policy | `4ddc5deb8365c97759cf48af3ce88222747e3b65736fa6e1d69b4e63333c562e` |
| isolated plan | `00ae0db271d87b895dcf75b514f24c30452727dceda57503e2485bdf1a11735e` |
| hybrid reference policy | `88182476684ab16040a0a08fe6313fedad5dab344ef79c5e0a5a65375e639be4` |
| hybrid plan | `504749bc097859b7d8554e76bd1eaa1a5336e4938deac08fff49c3d1cfe7619f` |
| supplement | `70126130602cbd66c8f7fca932699aa5296e60864ba127778fac1a913e5a242a` |
| isolated planning basis | `bed6eb7e1426db37063be2d56a78910c6f46c3e45ef9eb8280c19637f58a6eee` |
| hybrid planning basis | `51410752a302a3c86ad4f478f27f2f2d34dc903e1020e77b07a31298c92b180a` |
| hybrid campaign | `3419692fee9a9e39cc3751753d7fe51309738397442c95890194892aa1076085` |
| isolated campaign | `8e9567aa1992c7e679ea55c20f6b083ae9fc5de6e0da0aabf924f2c7e4335436` |
| RP11 | `ce7e1243f0b699d9819dd4c5cfc3f76bc4e25d87015f260c5d8d43db26c673b1` |
| resource policy, version 1 | `6273352fff2f627326b43bb7e9214d8b4afc078df87f3fa1eb4ab2d689df29f1` |
| resource policy, version 2 (new) | `4a9ac5888c2b18d62a6cdae59a1899f50393bc9ce9953890006dbb3f11edadb2` |

| Changed | Now | Reason |
|---|---|---|
| specification of the model files | `de030218304a6e31de42354230b6aad22e33705c13b4551319574aae69a5b72a` | three ids, seven sizes, their source |
| implementation of technical validation | follows from the commit; none is named for a working tree with changes | sources changed |

## 9. Regression

| Profile | Run | Outcomes | Accepted baseline |
|---|---|---|---|
| models | once, file by file | {'passed': 4375, 'skipped': 2}, 21 deselected (network) | 4,246 passed |
| core | twice, same result: True | {'skipped': 1959, 'passed': 1597} | {'skipped': 1879, 'passed': 1548} |
| data | twice, same result: True | {'passed': 1961, 'skipped': 1723} | {'passed': 1859, 'skipped': 1696} |

Nothing failed, and the test that is known to fail intermittently (`test_m8_workflow_a`, end-of-sequence as first token) passed this time; it is not fixed. In both directions no collected test is missing. Of the accepted tests exactly one is absent, the renamed one below.
Two symbolic-link tests are skipped where Windows permits no links, `reasoning_gym` is not installed, and 21 network tests are deselected, as before. The source and configuration were the same before and after.

**What did not go straight.** The computer ran low on memory twice and ended a background run; finished groups were kept, unfinished ones repeated in full. The first data runs had five failures in `test_m2_integrated_pool`: the network fixture of the two new GD-P1 test files
outlived them and blocked the local event loop of later tests in the same process. It was reproduced with two tests, and the fixture now relies on the existing guard. One group had also been started twice at once by mistake; its results were discarded. Only those two test files
changed, so they were repeated in the models profile, where each file has its own process, and core and data were repeated completely, twice each. All superseded logs are in the package. Focused tests before the freeze ran in up to three small parallel
processes; the regression itself had one process at a time.

Changed expectations of older tests, all because the three identities and the storage decision are no longer open or because of the approved tokenizer acquisition:

| Test | Before | Now |
|---|---|---|
| `test_tv_p5_artifacts`: the real manifest | three files without an expectation | none, and the three have blob ids |
| `test_tv_p5_artifacts`: the command on an absent model | three times `UNRESOLVED` | none; `local files: missing`; still exit 1, nothing permitted |
| `test_tv_p5_supervised`: open items | contained the published digests | does not contain them; the other required items stay |
| `test_tv_p3_governance`: closed items | three | five: the two of section 1 are added |
| `test_data_readers_access`: `test_hub_source_is_dataset_only` | the text of the module had no model access | renamed `test_hub_source_never_reaches_model_weights`: every request for a model file other than the two of the tokenizer is refused |
| `test_repo_hygiene` | scanned eight roots | nine, with `containers` |

## 10. What stays open

Not verified, because nothing real was used: an installation of the CUDA wheel, the recipe, an image, the CPU Pod, multipart transfer, the volume, throughput, the fields of the provider, prices and bills, the driver, BF16, loading and every
numerical result. The commands of the guide are **not authorized now**. The order of permissions: commit; a look at the provider; volume and CPU Pod; the seven files; if needed an image; the H200; TV-1.

**Decisions for the researcher**

1. Confirm that the temporary CPU Pod is paid from the money of TV-1 (7 USD), as implemented. Paying it from the shared 10 USD would be a new allocation decision.
2. Give the separate permissions, one stage at a time.

TV-1-P6 READY FOR INDEPENDENT OFFLINE REVIEW
