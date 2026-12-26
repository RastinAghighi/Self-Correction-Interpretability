# TV-1-P4: provider integration, environment and storage readiness

OFFLINE / SYNTHETIC. No real provider was asked, no credential was used, nothing was downloaded, built, rented or paid for, and no pretrained model ran.
Actual provider and target filesystem compatibility are unestablished. TV-1 is not admitted. Scientific execution remains NO-GO.

## 1. Baseline and change

Baseline: commit `388ca55` on `activations`; the working tree was equal to the source of the TV-1-P3.1 package (SHA-256 `4e321b23...`), apart from the untracked,
unrelated `tatus --short`. Local tracking shows `origin/activations` at `7c59f4f`, two commits behind; whether the later commits were pushed cannot be
seen without a network.

| New | Purpose |
|---|---|
| `src/selfcorr/validation/technical/provider.py` | reads one Runpod Pod: binding, transport, monitor |
| `src/selfcorr/authorization/liabilities.py` | what unseen machines, stopped disks and a volume cost; pure function of the records |
| `src/selfcorr/validation/technical/storage_check.py` | production primitives on a given filesystem |
| `src/selfcorr/validation/technical/environment.py`, `configs/validation/tv_environment_v1.yaml` | specified environment and its comparison |
| `configs/validation/tv_provider_binding.yaml` | where facts stand in real answers: `null` |
| `src/selfcorr/testing/tv_runpod_world.py`, four `tests/unit/test_tv_p4_*.py` | simulated answers and tests |

Changed: `monitor.py`, `resources.py`, `campaign_ledger.py`, `workflow.py`, `runner.py` (two call sites), `authorization/researcher.py`, `scripts/tv.py`,
`testing/tv_researcher_command.py`, and the documents quick start, architecture, testing strategy, traceability, inventory and Runpod plan.

## 2. The 70 approved conditions

Status: **V** implemented and verified offline. **R** implemented and verified on simulated answers; needs real verification. **S** specified or planned, by its
nature not executable offline.

| # | Condition | Status | Where, and evidence |
|---|---|---|---|
| PF1 | Runpod Secure Cloud primary | R | `AllocationQuote.instance`, statement `secure_cloud`; `test_an_unsafe_machine_loads_nothing` |
| PF2 | one on-demand H200 | R | `provider.understand`; the same test |
| PF3 | Modal not now | V | no code |
| PF4 | B300 optional later | V | no code; another accelerator is refused |
| PF5 | no interruptible instance | R | statement `on_demand` |
| PF6 | every ceiling unchanged | V | policy digest `6273352f...` unchanged; section 11 |
| PF7 | complete price verified | R | `quote_problems`, `allocation_problems` compare the quotation with the live hourly price |
| PF8 | independent shutdown, no restart | R | `never_restarts`, `unlocked`, `stopAt` |
| PF9 | accounting survives replacement | V | `consumption/`; replacement tests |
| PF10 | availability and meaning of monitoring | S | binding is `null`; every real use is refused |
| PF11 | only approved accounting amendments | V | `ProviderAccounting`, a policy of its own |
| PF12 | little provider-specific code | V | one module, no change of execution |
| PM1 | H200 configuration | R | as PF1, PF2 |
| PM2 | scientific and numerical requirements | V | section 11 |
| PM3 | campaign, phase, operation, reserve ceilings | V | `test_the_bill_of_a_refused_machine_binds_its_replacement`, accepted ledger suites |
| PM4 | quotation for one allocation, bounded in time | V | `allocation_id`, `quoted_at`, `valid_until` |
| PM5 | every charge included | V | 11 charge fields; any `null` refuses |
| PM6 | calculated cost without a live bill | V | `test_a_session_without_a_bill_is_charged_by_its_price`, three processes without a bill |
| PM7 | calculated and observed kept apart | V | `expenditure()` in the analysis |
| PM8 | the higher one, never both | V | `campaign_ledger._uncovered`; independent oracle |
| PM9 | reconciliation, open liabilities stay | V | `workflow.reconcile`, `Liabilities.outstanding` |
| PM10 | unknown identity, time or price blocks | V | `test_an_incomplete_quotation_loads_nothing`, `test_an_unknown_beginning_is_unknown_and_never_zero` |
| PM11 | 5 s poll and forward guards | V | `OperationGuard` unchanged except for its terms; whole request limited to 3 s |
| PM12 | no notice feed only without retries | V | `Terms`, `_accounting_problems` |
| PM13 | retry, incident, recovery protections | V | `_repeatable`; accepted recovery suites |
| PM14 | shutdown checked before and during | R | `test_a_change_stops_the_work_at_the_next_poll` |
| PM15 | locked, restarting, unscheduled refused | R | `test_an_unsafe_machine_loads_nothing` |
| PM16 | delay of the shutdown known before renting | V | `shutdown_problems`: guaranteed and at most 120 s |
| PM17 | cumulative through every interruption | V | oracle; reconciliation tests |
| PM18 | credentials outside everything | V | `test_nothing_of_the_provider_or_the_credential_is_repeated` |
| PM19 | reuse | V | section 3 |
| PM20 | adversarial verification | V | sections 8 and 9 |
| ES1 | versioned Linux GPU environment | S | `tv_environment_v1.yaml`, digest in the manifest |
| ES2 | Python 3.12 | S | the same |
| ES3 | pins | V | compared with `constraints/models-test.lock.txt` by a test |
| ES4 | verified GPU, driver, CUDA, software | S | four `null` entries refuse |
| ES5 | BF16, original capture, numerics | V | unchanged |
| ES6 | Transformers and PyTorch | V | unchanged |
| ES7 | model files apart | S | layout in the specification |
| ES8 | 100 GB volume | S | planned in the specification; not provisioned |
| ES9 | storage ceilings | V | unchanged |
| ES10 | accounting on persistent storage | V | `lasting` check refuses overlay and tmpfs in a real run |
| ES11 | primitives verified | V locally | `storage_check.py`, 12 checks, on NTFS |
| ES12 | incompatible filesystem refused | V | five simulated defects; before every launch |
| ES13 | one writer | V | existing locks; checked between processes |
| ES14 | evidence outside ephemeral storage | V | as ES10 |
| ES15 | storage cost across GPU gaps | V | `test_a_volume_costs_once_and_also_while_nothing_runs` |
| ES16 | no preparation on the paid GPU | S | quick start, "Machine" |
| ES17 | identities preserved | V | manifest `tv-run-manifest/2` |
| ES18 | credentials outside artifacts | V | as PM18 |
| ES19 | no standard storage boundary, TV-1 only | V | `test_the_stated_absence_of_a_boundary_removes_no_obligation` |
| ES20 | no needless services | V | none |
| PI1 | manual provisioning | V | the adapter only reads |
| PI2 | Runpod only | V | one adapter |
| PI3 | existing execution | V | section 3 |
| PI4 | PF, PM, ES preserved | V | this table |
| PI5 | no purchasing or account management | V | `test_the_adapter_can_change_nothing` |
| PI6 | small and replaceable | V | methods `read`, `allocation`, `events`, `conditions`, `lifecycle` |
| PI7 | conservative now, reconciled later | V | section 5 |
| PI8 | P2 R1 to R4 | V | the accepted suites, unchanged |
| PI9 | notices | V | section 6 |
| PI10 | shutdown; no unsupported guarantee | V | a typical delay is refused |
| PI11 | filesystem through production primitives | V | section 7 |
| PI12 | no download or build | V | none |
| PI13 | unaffected identities | V | section 11 |
| PI14 | changed identities explained | V | section 11 |
| PI15 | credentials | V | as PM18 |
| PI16 | serialized workflow, adversarial tests | V | section 8 |
| PI17 | frozen sequential regression, archive check | V | section 10; result beside the archive |
| PI18 | real execution blocked | V | `prepare` and `run` on the real inputs refuse |

## 3. Architecture and reuse

There is still one execution path. The runner, guard, campaign ledger, manifest, incident handling, activation store and authorization are the existing ones. The
provider is a monitor with the methods the simulated one always had, plus two optional ones: `conditions()` (what stands against work) and `lifecycle()` (beginning,
shutdown, hourly price). What sources may be silent is one value, `Terms`; every mode but a researcher's launch with a complete `AllocationQuote` keeps the strict one.

## 4. What the provider integration does

It reads the state and the bill of one Pod with GET, at most 3 s for a whole request, without redirects, with a credential from one environment variable. It
refuses answers that are malformed, about another Pod, or more than 30 s from the clock of the machine. It checks that its own process runs on that Pod.
It cannot rent, start, stop or change anything.

**The binding is not established.** No address, field name or value of the real API is claimed. `RunpodBinding` names what has to be filled in; the tests use invented names
except for the public facts `startedAt`, `stopAt` and `NEVER`. While `tv_provider_binding.yaml` is `null`, `--pod` is refused.

## 5. Calculated cost and reconciliation

- *Calculated*: allocated time at the approved ceiling rate, increments, minimum and every fixed charge. *Observed*: the bill as reported.
- What one Pod costs in all its lives is one scope: the higher of the sum of its calculated costs and its bill. Different Pods and the volume are added.
- A reservation is not released early: without a bill, a session keeps its reserved money.
- A machine that nobody sees any more counts as running until its stated end, the next start of the same Pod, or its armed shutdown plus the guaranteed delay; without any of
  these, until now. An end or release that a later look contradicts is ignored.
- The disk of a stopped Pod is charged until its release. An unknown price of it blocks. A volume is charged once by its id, per begun hour, from its creation, over a month of 28 days.
- `reconcile` records ends, releases and bills. `--final` needs all of them, a person's statement, and no contradiction by the provider. It lowers no observed figure and permits nothing.

## 6. Without a notice feed

An unavailable feed is not a healthy feed without events. It is accepted only if the launch disables automatic retries. Then no second attempt is admitted, by this or a later launch,
even for a proven interruption; an owner decision is needed. An unexplained interruption is not classified as transient. Managed and simple-quotation launches are unchanged.

## 7. Environment and filesystem

`check-storage` runs 12 checks through the production functions: synchronized exclusive publication, identical and conflicting publication, locking, interrupted writes, reopening, damage,
capacity, and four with competing or ended processes. Before each launch the output and the workspace are checked again. Three statements are kept apart:

| Statement | State |
|---|---|
| the primitives work on this computer (NTFS) | verified |
| they work on the network volume | not verified |
| records survive a replacement of the machine | not verified; `--leave-marker`, then `--verify-marker` on another machine |

The environment is a specification. Image digest, CUDA build and driver are `null` and refuse. The CPU suite says nothing about CUDA.

## 8. Acceptance matrix

All through the command `scripts/tv.py` unless noted. W, A, P, R are `test_tv_p4_{workflow,accounting,provider,reconciliation}.py`.

| | Scenario | Result | Test |
|---|---|---|---|
| A | complete sequence in separate processes | pass | W `three_processes[billed]` |
| B | no live bill | pass, reconciliation outstanding | W `three_processes[no live bill]` |
| C | unbounded price | refused before loading | W `an_incomplete_quotation` (11) |
| D | higher bill kept, lower erases nothing | pass | W `restarted_pod`; A `one_bill_covers`; R `lowers_no_observed_figure` |
| E | no notice feed | pass | A `silence_about`, `even_a_proven`; W `simple_quotation` |
| F | replacement, changed start | pass | W `replacement` (6), `restarted_pod` |
| G, H | shutdown, lock, restart policy | refused, and stopped at the next poll | W `an_unsafe_machine` (19); A `next_poll` (9) |
| I | missing, negative, malformed, stale, contradictory | pass | W `a_wrong_bill` (5); P |
| J | storage or lock unavailable | refused | W `without_a_primitive`; R `another_process_holds` |
| K | interruptions | pass | R `ends_around_the_record`; accepted recovery suites |
| L | volume once across gaps | pass | W `a_volume_costs_once`; oracle |
| M | changed quotation, machine, environment, policy | refused | W `a_manifest_belongs` (4) |
| N | 744, 700, 701, 1,920 | pass | W; accepted P3.1 tests |
| O | isolation of modes | pass | A `only_a_researcher`; accepted governance tests |
| P | science closed | pass | W (`NO-GO`); accepted gate tests |
| Q | secrets | pass | W `is_repeated`; P `a_status_is_all` |
| R | absent storage boundary | obligations identical | W `removes_no_obligation` |

The oracle (A `random_histories`, 24 histories of up to three Pods, disks and a volume) decides second by second from the invented history and shares no code with the accounting.
34 defects were planted in copies of the source; every one is noticed (`evidence/planted_defects`). One, a missing start read as zero, was first not noticed because the unknown
identity hid it; a direct test was added.

## 9. Self-review

A separate read-only reviewer attacked the integrated implementation. All T1 findings are corrected and have a test.

| Finding | Class | Severity | Disposition |
|---|---|---|---|
| a stated release held although the Pod or volume was seen again: storage became free | T1 | high | corrected; `test_a_release_is_refuted_by_a_later_life_or_look` |
| the CUDA build was compared with metadata that can lack it: a correct machine was refused | T1 | high | corrected; read from `torch/version.py` |
| a stale answer could bound the cost of a machine | T1 | high | corrected |
| reconciliation took contradictions of the provider for silence, and an old answer for an end | T1 | medium | corrected |
| unknown price of a stopped disk was charged as zero | T1 | medium | corrected: it blocks; `reconcile --stopped-minor-units-per-hour` |
| a final bill stayed final for a later life of the Pod | T1 | medium | corrected |
| extreme times raised an unhandled error before the cost was written | T1 | medium | corrected |
| the 3 s limit did not hold for slow senders | T1 | medium | corrected |
| `charge_allocation` took a wrong bill for a missing one | T1 | low | corrected |
| the quick start lacked the section on the machine | T1 | medium | corrected |
| temporary filesystems were called compatible | T2 | medium | refused for real use |
| a refused `--final` lost what it had found (own review) | T1 | medium | corrected: recorded first |
| a silent billing address was asked at every poll (own review) | T1 | low | corrected: once a minute |
| a shutdown a day away leaves a large exposure if the process dies | T3 | medium | shown before each launch; decision 4 |
| time before the first session counts against 1,800 s | T2 | medium | conservative reading kept; quick start says what to prepare |
| provider notices, automatic quotations | T4 | - | not done |

## 10. Regression

On a frozen tree of 615 files, 2026-12-25 23:18 to 2026-12-26 00:54 UTC, strictly one test file after the other, each in a process of its own, then the
lightweight profiles one after the other. Nothing else that this work started ran at the same time.

| Profile | TV-1-P3.1 | Now | Not run |
|---|---|---|---|
| models, 177 files | 3,632 passed | **3,772 passed, 0 failed** | the same optional module skipped, 21 network and browser tests deselected |
| core, twice | 1,367 passed, 1,581 skipped | 1,411 passed, 1,677 skipped, both times | 21 deselected |
| data, twice | 1,590 passed, 1,396 skipped | 1,634 passed, 1,492 skipped, both times | 21 deselected |

All 3,632 accepted test ids are there and pass; 140 are new, of which 44 also run in the lightweight profiles. Collected and executed ids agree in both directions
without a duplicate. No accepted lightweight result changed. The digests of the tree before and after are equal. The run was neither interrupted nor repeated.
Six files end with exit code 5 because all their tests are deselected or skipped.

**No accepted test and no accepted expectation was changed.** After the run only this section was written.

During development some of the new tests failed first: through defects listed in section 9 and through mistakes in the tests themselves. An earlier development run
of accepted ledger tests showed one unclosed-file warning in `test_a_repair_without_room_leaves_the_operation_open`; the test passes.

## 11. Identities and workload

All 13 accepted identities are unchanged, among them fixture `0744c30c`, numerical policy `33e27efa`, isolated plan `00ae0db2`, hybrid plan `504749bc`, supplement `70126130`, campaigns
`3419692f` and `8e9567aa`, RP11 `ce7e1243` and resource policy `6273352f`. The workload is identical: 33 cases, 580 sampled tokens, campaign references 28,179 forwards over 76,880,787
tokens. Ceilings: 1,800 s, 7.00 USD, 6 GiB for the smoke.

| New or changed | Why |
|---|---|
| `tv-provider-accounting/1` (`4e3b4fa6...`) | the approved amendment, beside the untouched resource policy |
| `tv-price-quote/2` | one allocation, all charges, volume, delay of the shutdown; version 1 keeps its meaning |
| `tv-run-manifest/2` | names the accounting and the environment; a manifest of version 1 has to be prepared again (none exists for a real phase) |
| `tv-consumption/2` | beginning and bound of a machine, or a volume; version 1 records are read as before |
| launch policies `provider_accounting_sha256`, `automatic_retries` | only in launches that use the amendment |

BF16 investigations, the unqualified status of the hybrid reference, qualification restrictions and the scientific NO-GO are unchanged.

## 12. What remains unverified

1. Every address, field, value and permission of the Runpod API, and how late bills are complete.
2. Whether any upper bound of the shutdown delay is guaranteed. The typical 90 s is refused as proof.
3. Whether a scheduled shutdown works as described for this kind of Pod, and what a stopped Pod and a volume cost.
4. Publication, locking and durability on the network volume.
5. Image, CUDA build, driver, and numerical behaviour on an H200.
6. That the `Date` of an answer is its time; a cache in between is refused only by the 30 s limit.
7. After the last look, removal of `stopAt` by somebody is not seen until the machine or its bill is looked at again. The account stays outstanding meanwhile.

## 13. Next authorized steps

Offline, now:

```
python scripts/tv.py prepare --phase TV-1
python scripts/tv.py check-storage --target DIR
python scripts/tv.py check-environment
python scripts/tv.py demonstrate --out NEW_DIR
```

After the review the owner commits the change. Everything else (one real answer of each kind, the volume, the machine) needs a separate authorization;
the order and the commands are in `docs/TV_RESEARCHER_QUICK_START.md`, section "Machine".

## 14. Decisions required from the researcher

1. **Delay of the shutdown.** How is a guaranteed bound of at most 120 s obtained? Without one TV-1 stays refused. A longer kept time would change the approved resource policy.
2. **The volume and TV-1's 7.00 USD.** Its cost counts from its creation. If it exists for weeks before TV-1, it uses a part of the limit. Create it late, or approve a budget of its own.
3. **Final bills.** How long after the end is a bill accepted as complete, as long as the provider's latency is not established?
4. **Latest shutdown.** Should `stopAt` be refused beyond a chosen exposure? Now the exposure is only shown.
5. **Binding.** Authorize reading one real answer of each kind with a read-only credential.
