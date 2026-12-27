# TV-1 offline readiness proposal

Generated on 2026-12-26 by `python scripts/tv_bounded_execution.py propose-tv1 --out DIR`, which also writes the same content as JSON and the
metadata report. The scientific figures come from the frozen plan, fixture and limits and are unchanged since TV-1-P2. New since TV-1-P6: the published identities of the
small model files and the decision about a storage boundary are closed. "What the execution path answers today" describes managed execution in the working tree of that day; for
the researcher's workflow `python scripts/tv.py prepare --phase TV-1` answers the same question, and `docs/TV_1_DEPLOYMENT_GUIDE.md` has the steps.

**NOT ADMITTED** · OFFLINE / SYNTHETIC - validation levels 2-5 unestablished - scientific execution NO-GO

This document permits nothing: no acquisition, provisioning, download, spending or execution.

## Scope

31 required + 2 target = 33 cases of the frozen plan `504749bc097859b7d8554e76bd1eaa1a5336e4938deac08fff49c3d1cfe7619f`, on tv1-alg-1, tv1-ari-1, tv1-num-1, tv1-tok-1 (calibration only; no held-out prompt).

| Case | Tier | Operation | Attention | Depends on | Runs | Sequences | Prompt ≤ | Sampled ≤ | Reference forwards / tokens ≤ | Stored positions | Raw activation bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| verify-environment | required | bounded_pretrained_generation_validation | sdpa | - | 1 | 0 | 0 | 0 | 0 / 0 | 0 | 0 |
| verify-model-and-tokenizer | required | bounded_pretrained_generation_validation | sdpa | verify-environment | 1 | 0 | 0 | 0 | 0 / 0 | 0 | 0 |
| natural-tv1-ari-1 | required | bounded_pretrained_validation | sdpa | verify-model-and-tokenizer | 1 | 1 | 169 | 32 | 0 / 0 | 31 | 8126464 |
| cache-free-tv1-ari-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-ari-1 | 1 | 0 | 0 | 0 | 13 / 2427 | 0 | 0 |
| natural-tv1-alg-1 | required | bounded_pretrained_validation | sdpa | verify-model-and-tokenizer | 1 | 1 | 107 | 32 | 0 / 0 | 31 | 8126464 |
| cache-free-tv1-alg-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-alg-1 | 1 | 0 | 0 | 0 | 13 / 1621 | 0 | 0 |
| natural-tv1-num-1 | required | bounded_pretrained_validation | sdpa | verify-model-and-tokenizer | 1 | 1 | 129 | 32 | 0 / 0 | 31 | 8126464 |
| cache-free-tv1-num-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-num-1 | 1 | 0 | 0 | 0 | 13 / 1907 | 0 | 0 |
| natural-tv1-tok-1 | required | bounded_pretrained_validation | sdpa | verify-model-and-tokenizer | 1 | 1 | 194 | 32 | 0 / 0 | 31 | 8126464 |
| cache-free-tv1-tok-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-tok-1 | 1 | 0 | 0 | 0 | 13 / 2752 | 0 | 0 |
| no-capture-tv1-ari-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-ari-1 | 1 | 1 | 169 | 32 | 0 / 0 | 0 | 0 |
| hf-generate-tv1-ari-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-ari-1 | 1 | 1 | 169 | 32 | 0 / 0 | 0 | 0 |
| greedy-tv1-ari-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-ari-1 | 1 | 1 | 169 | 32 | 0 / 0 | 0 | 0 |
| no-capture-tv1-alg-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-alg-1 | 1 | 1 | 107 | 32 | 0 / 0 | 0 | 0 |
| hf-generate-tv1-alg-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-alg-1 | 1 | 1 | 107 | 32 | 0 / 0 | 0 | 0 |
| greedy-tv1-alg-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-alg-1 | 1 | 1 | 107 | 32 | 0 / 0 | 0 | 0 |
| no-capture-tv1-num-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-num-1 | 1 | 1 | 129 | 32 | 0 / 0 | 0 | 0 |
| hf-generate-tv1-num-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-num-1 | 1 | 1 | 129 | 32 | 0 / 0 | 0 | 0 |
| greedy-tv1-num-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-num-1 | 1 | 1 | 129 | 32 | 0 / 0 | 0 | 0 |
| no-capture-tv1-tok-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-tok-1 | 1 | 1 | 194 | 32 | 0 / 0 | 0 | 0 |
| hf-generate-tv1-tok-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-tok-1 | 1 | 1 | 194 | 32 | 0 / 0 | 0 | 0 |
| greedy-tv1-tok-1 | required | bounded_pretrained_generation_validation | sdpa | natural-tv1-tok-1 | 1 | 1 | 194 | 32 | 0 / 0 | 0 | 0 |
| eager-tv1-ari-1 | target | bounded_pretrained_generation_validation | eager | natural-tv1-ari-1 | 1 | 1 | 169 | 32 | 0 / 0 | 0 | 0 |
| eager-tv1-alg-1 | target | bounded_pretrained_generation_validation | eager | natural-tv1-alg-1 | 1 | 1 | 107 | 32 | 0 / 0 | 0 | 0 |
| prefill-tv1-ari-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-ari-1 | 1 | 1 | 169 | 1 | 0 / 0 | 169 | 44302336 |
| prefill-tv1-alg-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-alg-1 | 1 | 1 | 107 | 1 | 0 / 0 | 107 | 28049408 |
| prefill-tv1-num-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-num-1 | 1 | 1 | 129 | 1 | 0 / 0 | 129 | 33816576 |
| prefill-tv1-tok-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-tok-1 | 1 | 1 | 194 | 1 | 0 / 0 | 194 | 50855936 |
| hidden-states-tv1-ari-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-ari-1 | 1 | 0 | 0 | 0 | 1 / 200 | 0 | 0 |
| hidden-states-tv1-alg-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-alg-1 | 1 | 0 | 0 | 0 | 1 / 138 | 0 | 0 |
| hidden-states-tv1-num-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-num-1 | 1 | 0 | 0 | 0 | 1 / 160 | 0 | 0 |
| hidden-states-tv1-tok-1 | required | bounded_pretrained_validation | sdpa | natural-tv1-tok-1 | 1 | 0 | 0 | 0 | 1 / 225 | 0 | 0 |
| smoke-complete | required | none | sdpa | verify-environment, verify-model-and-tokenizer, natural-tv1-ari-1, cache-free-tv1-ari-1, natural-tv1-alg-1, cache-free-tv1-alg-1, natural-tv1-num-1, cache-free-tv1-num-1, natural-tv1-tok-1, cache-free-tv1-tok-1, no-capture-tv1-ari-1, hf-generate-tv1-ari-1, greedy-tv1-ari-1, no-capture-tv1-alg-1, hf-generate-tv1-alg-1, greedy-tv1-alg-1, no-capture-tv1-num-1, hf-generate-tv1-num-1, greedy-tv1-num-1, no-capture-tv1-tok-1, hf-generate-tv1-tok-1, greedy-tv1-tok-1, prefill-tv1-ari-1, prefill-tv1-alg-1, prefill-tv1-num-1, prefill-tv1-tok-1, hidden-states-tv1-ari-1, hidden-states-tv1-alg-1, hidden-states-tv1-num-1, hidden-states-tv1-tok-1 | 1 | 0 | 0 | 0 | 0 / 0 | 0 | 0 |

## Bounds

| Quantity | Value |
|---|---|
| sampled tokens | 580 |
| generation sequences | 22 |
| stored positions | 723 |
| processed tokens at planned checkpoints | 13281 |
| processed tokens at most | 25127 |
| raw activation bytes | 189530112 |
| temporary bytes | 12845056 |
| metadata bound bytes | 154316112 |
| sampled tokens with one retry of everything | 1160 |

| Reference work | Forwards | Tokens |
|---|---|---|
| at the planned checkpoints | 56 | 9430 |
| conservative, blocks closed early | 128 | 21276 |
| conservative with one conditional retry of each | 256 | 42552 |

### Limits of TV-1

Resource policy `4a9ac5888c2b18d62a6cdae59a1899f50393bc9ce9953890006dbb3f11edadb2`, approved limits (TV-1-P2 D1-C, D2-C; TV-1-P5 SD9, SD12, FO3); they admit nothing. Predecessor: campaign configuration `3419692fee9a9e39cc3751753d7fe51309738397442c95890194892aa1076085`, unchanged. Observed only later: model and tokenizer file digests, implementation commit, software identity, device and its memory, price quotation, identity of the allocation.

| Limit | Primary | Retry reserve |
|---|---|---|
| questions | 4 | 0 |
| generation attempts | 22 | 22 |
| generated tokens | 580 | 580 |
| storage bytes | 6442450944 | 2147483648 |
| gpu seconds | 2700 | 900 |
| external calls | 0 | 0 |
| money minor units | 700 | 300 |
| reference forwards | 128 | 128 |
| reference tokens | 21276 | 21276 |
| metadata bytes | 966367641 | 107374183 |

Sessions: each session reserves its own seconds before it loads; time that the allocation cost before it is charged with it. All of it comes from the primary limits of the campaign and of TV-1; a restart renews nothing.

Kept: time to shut down, the administrative share, and inside each reservation the bytes that record its own end and its repair. 300 s and 16777216 bytes.

### Time and money at the rate floors

| Group | Operations | Seconds, planned checkpoints | Seconds, conservative |
|---|---|---|---|
| natural | 4 | 79 | 79 |
| cache_free | 4 | 109 | 202 |
| control | 18 | 327 | 327 |
| hidden_states | 4 | 48 | 48 |
| all | 30 | 563 | 656 |

With 3 sessions of 300 s: 1556 of 2700 s, 1144 s left, 844 s of them after the time to shut down. Largest reference operation: 61 s. At the ceiling price: 161 + 201 + 67 cents, before any charge of a provider beside the hours. Basis: rate floors are assumptions of admission, not measured throughput; no H200 was measured. USD 8.00 per hour is a ceiling, no observed price; USD 10.00 for the phase is no permission to spend.

Supervised shutdown: 1556 s of conservative work + 120 s to publish + 300 s planned for the shutdown = 1976 of 2700 s; 724 s remain for the preparation on the machine. The scheduled stop of an unused allocation is at most 2400 s after its start. This is a calculation, neither a measurement nor a guarantee: nobody guarantees how long a stop takes.

Money of the campaign in cents: execution 12500, shared infrastructure 1000, retries 1500.

| Storage | What is known |
|---|---|
| dense activation capture | 189530112 bytes at most in TV-1, raw size of the planned positions |
| temporary processing | 12845056 bytes at the peak, beside the free space that is asked for |
| provisioned storage | the volume of the quotation, paid by the hour from its creation to its release, full or empty |
| retained scientific activations | undecided; nothing of TV-1 enters a scientific population, and no cost is derived from the capture volume |
| metadata and evidence | 154316112 bytes at most in TV-1, beside the activations |

| Invented tariff | Reserved, cents | Fits | Why not |
|---|---|---|---|
| billed by the second | 429 | True | - |
| billed by the minute | 443 | True | - |
| billed by the minute, a machine for each session | 471 | True | - |
| ten minutes at least, start 50 | 613 | True | - |
| whole hours | 1229 | False | 1229 needed, 700 approved |
| storage beside the machine | 429 | True | - |
| commitment of 500 | 929 | False | 929 needed, 700 approved |
| above the approved ceiling | 429 | False | 801 per hour, at most 800 |
| unknown storage charge | None | False | unknown: storage_minor_units_per_hour |

### Metadata and storage

| Quantity | Needed at the bound | Limit |
|---|---|---|
| metadata, primary | 171101353 | 966367641 |
| metadata, one retry of everything | 154316112 | 107374183 |
| storage, primary | 943851177 | 6442450944 |
| storage, one retry of everything | 927065936 | 2147483648 |

Every operation can be retried alone; the retry pool holds 8 of the largest at once. 20 of 30 operations need more than the starting value of 524288 bytes, because a storage block may be closed after every row; each block then has its journal, manifest and index entry, and a repair may write those of the open shard again.

### Machine

| Condition | Before loading | Before an operation |
|---|---|---|
| free device memory | 64 GiB | 32 GiB |
| free host memory | 48 GiB | 32 GiB |
| free workspace | 16 GiB | its reservation and 1 GiB |

Preferred, no condition: 64 GiB of host memory. The guard cannot interrupt a running kernel; an external shutdown that does not depend on this process is required.

| Campaign limit | Primary | Shared retry reserve |
|---|---|---|
| questions | 32 | 0 |
| generation attempts | 668 | 668 |
| generated tokens | 900000 | 100000 |
| storage bytes | 483183820800 | 53687091200 |
| gpu seconds | 64800 | 7200 |
| external calls | 0 | 0 |
| money minor units | 13500 | 1500 |

## What is known, bounded, estimated and unknown

| Quantity | Kind | Basis |
|---|---|---|
| cases, prompts, seeds, caps, planned reference work | verified fact | frozen plan and fixture, checked by digest |
| reference work if storage closes blocks early | enforceable bound | every processed position as an isolated prefix; reserved and quoted, never mixed with the planned checkpoints |
| metadata | enforceable bound | largest canonical records times largest counts, with one row in every block; the limits of the pools are checked before each write |
| attempts, tokens, bytes, seconds, money | enforceable bound | reserved before every operation and checked during it; time is checked between forwards, never inside one |
| time of one forward | planning estimate | a conservative estimate from the approved rate floors decides whether a forward may start: it has to fit into the time left, read again after each poll of the safeguards (R7). The guard cannot interrupt a running forward; an overrun is found when the forward has ended, and none follows. Only the independent external shutdown ends a forward that hangs |
| activation bytes | planning estimate | raw size of the planned positions at their upper bounds |
| device memory of model, cache and capture | planning estimate | known tensors only; workspace and allocator are not included |
| throughput and duration | measured in the smoke | no value is required before; a floor bounds what an unknown one may cost |
| peak device memory | measured in the smoke | before it, only the approved free memory protects the run: 64 GiB before loading, 32 GiB before each operation |
| metadata bytes of real sequences | measured in the smoke | observed per operation beside its bound; no size of a real record is known |
| overhead of synchronous capture | measured in a later phase | TV-3, against inference alone (H13) |
| batch and context limits | measured in a later phase | TV-3 profiling |
| equivalence of the hybrid reference (RP11) | measured in a later phase | calibration; the smoke uses isolated prefixes as the main method |
| price, safeguards, file and machine identities, approvals | prevents admission | see the open items |

## Checklist for researcher-controlled execution (the intended way)

No enrolment, key or signature is needed. Nothing here is authorized by being listed.

### A. Completed offline

| Item | Status | After | How |
|---|---|---|---|
| independent closure review | still required | - | the review of this increment; the one of TV-1-P2 ended with commit 28503ee |
| owner identity and trust | managed execution only | - | no enrolment and no key; the launch is an explicit, recorded act |
| metadata bound (G6) | satisfied offline | - | approved, enforced and reviewed; the manifest names the digest of the resource policy |
| operation limits | satisfied offline | - | approved, enforced and reviewed; a launch that names other limits is refused |
| standard storage boundary | satisfied offline | - | decided by the researcher for TV-1 only (TV-1-P6, FR12): no additional one applies. It is stated with every command as `--no-standard-storage-boundary`; the checks at every storage boundary of the plan stay, and TV-5 keeps its own obligation |
| published digests of the small model files | satisfied offline | - | all seven files have a published identity in configs/validation/tv_model_artifacts_v1.yaml: three git blob ids from the researcher's review TV-1-P6-D1 and four SHA-256. This is the expectation; no local file was ever compared with it |
| reviewed provider binding | awaits a separate owner authorization | - | one read-only look at a Pod that exists anyway, such as the CPU Pod that receives the model: `tv.py inspect-provider --pod ID`. A person reviews the answer and writes the binding into configs/validation/tv_provider_binding.yaml. It needs no manifest, no GPU and no earlier run, and it comes before the commit |
| clear incident record | satisfied offline | - | nothing was executed, so nothing is open; every later run derives it again before it starts |
| cumulative accounting history | still required | independent closure review | `tv.py init-accounting` once; the owner writes its id into configs/validation/tv_campaign_accounting.yaml. This comes before the commit, because the commit covers that file |
| clean implementation commit | still required | independent closure review; cumulative accounting history; published digests of the small model files; reviewed provider binding | the owner's commit; the working tree must hold no other file, also no untracked one |
| approval of the criteria | replaced by the researcher-controlled workflow | cumulative accounting history; clean implementation commit | still a decision before the first observation: `tv.py approve-criteria` records it with the time of that moment, without a signature |

### B. Needs the separately authorized acquisition of the model files

| Item | Status | After | How |
|---|---|---|---|
| acquisition of model and tokenizer files | awaits a separate owner authorization | - | the pinned revision as seven local files on the persistent volume, before the GPU is rented: docs/TV_1_DEPLOYMENT_GUIDE.md; no command of this repository downloads weights |
| file identities | awaits real evidence | acquisition of model and tokenizer files | `tv.py verify-model`, then `tv.py prepare --model-dir --tokenizer-dir`; both need no authorization and no GPU |
| real prompt lengths | awaits real evidence | file identities | the same `prepare`; no model is loaded |

### C. Needs separately authorized provisioning or information of a provider

| Item | Status | After | How |
|---|---|---|---|
| provider and price | awaits a separate owner authorization | - | a quotation in which every charge is known, within the approved ceilings: form `tv-price-quote/3` for the supervised shutdown, with who uses the volume |
| safeguard sources | awaits a separate owner authorization | provider and price; reviewed provider binding | the scheduled stop, the start and the state of the Pod through the reviewed binding, and the provisioning evidence of this allocation. A bill is optional; a source of notices does not exist, so nothing is repeated automatically |
| machine and software environment | awaits a separate owner authorization | provider and price; clean implementation commit | `tv.py check-environment --inspect-machine`, `tv.py check-storage` on the volume and `tv.py prepare --inspect-machine` on the provisioned machine. What they find stands in the manifest, not in the sources |
| complete execution documents | awaits real evidence | file identities; real prompt lengths; machine and software environment; safeguard sources; operation limits; metadata bound (G6); standard storage boundary; approval of the criteria | `prepare` writes them into one manifest; it is complete when nothing is unresolved |

### D. Needs the explicitly authorized experiment

| Item | Status | After | How |
|---|---|---|---|
| signed execution authorization | replaced by the researcher-controlled workflow | complete execution documents; clear incident record | the owner authorizes the experiment and its cost; then `tv.py run --manifest FILE --execute` |

### Circles that no longer exist

- An observation of the environment needed an authorization whose text is that observation: `prepare` inspects without an authority and grants none; the execution observes everything again.
- The incident record waited for the authorization that it is a condition of: before the first launch it is empty; afterwards every run derives it first.
- What a rented machine shows had to be committed, and the commit had to exist before the machine: observations stand in the manifest and in the evidence of the allocation (TV-1-P5); only the mapping of the provider is committed, and any Pod can establish it.
- The accounting id is part of the sources that the commit identifies: the history is created first, then named, then committed; it contains no commit.
- Figures that only the smoke can measure: limits and bounds stand in for them; no result of the smoke is a condition of the smoke.

## Managed execution: open items in the order in which they can be closed

| # | Item | State | After | Where | Evidence that closes it | Authority |
|---|---|---|---|---|---|---|
| 1 | independent closure review | open | - | owner decision | the reviewed package and its checksum | an independent reviewer, then the owner |
| 2 | clean implementation commit | open | independent closure review | offline | the owner's commit of the reviewed sources; `implementation_commit` accepts nothing else | the owner writes Git state |
| 3 | owner identity and trust | open | independent closure review | owner decision | production trust directory outside the checkout, not writable by the executing account, with one enrolled signer | enrolment by the owner |
| 4 | metadata bound (G6) | limits approved and enforced offline; awaits the review | independent closure review | offline | the review of the enforced pools and computed bounds; the signed plan then names the digest of the resource policy | the owner approved the limits (TV-1-P2 D1, option C) |
| 5 | operation limits | limits approved and enforced offline; awaits the review | independent closure review | offline | the review of the operation profile and the limits of TV-1. They are stops, not predictions; the smoke calibrates them | the owner approved the values (TV-1-P2 D2, option C) |
| 6 | standard storage boundary | open | independent closure review | owner decision | a configured index, or the decision that none applies to the smoke | the owner |
| 7 | approval of the criteria | open | clean implementation commit; owner identity and trust | owner decision | a signed `approve_criteria` decision over plan, policies, procedure and scope, dated before the first observation (D-349) | the owner |
| 8 | acquisition of model and tokenizer files | open | owner identity and trust | separately authorized acquisition | the pinned revisions as local safetensors and tokenizer files | a separate approval; this proposal permits no download |
| 9 | provider and price | open | operation limits | owner decision | a chosen provider and a quotation in which every charge is known (`PriceQuote`): at most USD 8.00 per hour in total, with fixed and minimum charges that leave the smoke inside USD 7.00, and USD 3.00 for retries | the owner |
| 10 | file identities | open | acquisition of model and tokenizer files | offline | inventory and SHA-256 of every file, special tokens, template digest, architecture check (`preflight`) | none beyond the acquisition |
| 11 | safeguard sources | open | provider and price | separately authorized provisioning | an implemented and tested source for billing, allocation time, armed external shutdown, its deadline, allocation identity and interruption notices | a separate approval; account data are the owner's |
| 12 | machine and software environment | open | provider and price; clean implementation commit | separately authorized provisioning | observed device, memory, driver and software identity on the allocated machine | a separate approval; no machine is provisioned |
| 13 | real prompt lengths | open | file identities | offline | `measure_prompts` within the planned upper bounds | none beyond the acquisition |
| 14 | complete execution documents | open | file identities; real prompt lengths; machine and software environment; operation limits; metadata bound (G6); standard storage boundary; approval of the criteria | offline | one document per operation and attention backend without an unresolved field | none; a document permits nothing |
| 15 | signed execution authorization | open | complete execution documents; safeguard sources | owner decision | a signature over exactly these documents and limits, for the smoke alone | the owner |
| 16 | clear incident record | open | signed execution authorization | offline | no open incident of an earlier attempt or campaign (`reconciliation.open_incidents`) | the owner where one has to be settled |

## What the execution path answers today

- **owner identity**: missing trust configuration: no production owner identity is enrolled
- **implementation**: the running sources are not an unmodified commit
- **resource monitoring**: no source for allocated_seconds; no source for billed_minor_units; no source for device_memory_free_bytes; no source for external_shutdown_armed; no source for seconds_until_shutdown; no source of interruption notices; no source for the identity of the allocation
- **documents · bounded_pretrained_validation / sdpa**: unresolved: environment.model_files_sha256; unresolved: environment.tokenizer_files_sha256; unresolved: environment.special_tokens; unresolved: environment.prompt_template_sha256; unresolved: environment.implementation_commit; unresolved: environment.software_sha256; unresolved: environment.device; unresolved: environment.device_memory_bytes; unresolved: resource_allocation_sha256; unresolved: authorization_plan_id; nothing was observed: the plan is a declaration; no technical authorization can be verified
- **documents · bounded_pretrained_generation_validation / sdpa**: unresolved: environment.model_files_sha256; unresolved: environment.tokenizer_files_sha256; unresolved: environment.special_tokens; unresolved: environment.prompt_template_sha256; unresolved: environment.implementation_commit; unresolved: environment.software_sha256; unresolved: environment.device; unresolved: environment.device_memory_bytes; unresolved: resource_allocation_sha256; unresolved: authorization_plan_id; nothing was observed: the plan is a declaration; no technical authorization can be verified
- **documents · bounded_pretrained_generation_validation / eager**: unresolved: environment.model_files_sha256; unresolved: environment.tokenizer_files_sha256; unresolved: environment.special_tokens; unresolved: environment.prompt_template_sha256; unresolved: environment.implementation_commit; unresolved: environment.software_sha256; unresolved: environment.device; unresolved: environment.device_memory_bytes; unresolved: resource_allocation_sha256; unresolved: authorization_plan_id; nothing was observed: the plan is a declaration; no technical authorization can be verified
- **planning items**: independent review of the TV-I2 implementation: the items above are implemented and exercised offline only; their acceptance is not this table's; GPU time: an upper limit is approved; no throughput was observed; financial cost: an upper limit is approved; no quoted price; provider safeguards: no source of billing, allocation time, external shutdown or interruption notices exists; without one the ledger admits nothing under the production identity; peak device memory: known tensor parts only; the approved free memory (TV-1-P2) protects the smoke, which measures the peak; storage metadata bound: each operation is bounded and the pools are enforced (TV-1-P2); the size of real records was never measured, and the bound of the whole campaign exceeds its pool; real prompt lengths: planned lengths are upper bounds from the text size; model and tokenizer files: no file hash was observed; standard boundary: not configured; priced as two indices at an unknown place; retry allowance: the campaign ledger applies one automatic retry from the approved reserve; it needs provider notices, and these figures contain no retry; resource figures for the final plan: all present figures are provisional; hardware and software environment: candidates only; owner identity: none is enrolled; signed execution authorization: each stage needs its own

## No item waits for its own result

| Planning item | What is needed before the smoke |
|---|---|
| GPU time | approved rate floors and the enforced limits of the phase; the duration itself is measured by the smoke |
| financial cost | the quoted price times the enforced seconds; the bill is observed during the smoke |
| peak device memory | the approved free memory before loading and before each operation; the peak is measured by the smoke |
| storage metadata bound | the computed bound of each operation and the enforced pools; the smoke measures the metadata of real sequences |
| real prompt lengths | tokenization of the verified files, without a model |
| resource figures for the final plan | figures priced again with the measured prompt lengths and the quoted price |

## Hardware

- Primary: one H200 SXM (candidate; not chosen, not provisioned).
- Comparison: B300, optional, for performance only, scoped apart.
- Later: independent GPU replicas, a future investigation.
- H13: inference without capture; then existing synchronous capture; then bounded asynchronous capture, only if the measured overhead justifies it. Criterion: total research time saved, less implementation, testing, qualification, maintenance and delay. Now: undecided.
- Performance claims: none: CPU tests of random models say nothing about throughput, memory or price.
- Ceiling: USD 150, provisional, no spending is approved.

## Retention

- original activations and evidence: A, kept; nothing is deleted automatically.
- diagnostics: B.
- reference states: C, releasable only after the obligations closed and the owner accepted the verdict.
- recovery: transactional store and trusted ledger; one local copy, and every case is durable before its reference starts.

## Decisions only the owner can take

1. independent closure review
2. owner identity and trust
3. standard storage boundary
4. approval of the criteria
5. acquisition of model and tokenizer files
6. provider and price
7. safeguard sources
8. machine and software environment
9. signed execution authorization

## Afterwards

TV-1 smoke; TV-2 parity; TV-3 calibration and profiling; TV-R owner review; TV-4 qualification; TV-5 storage and recovery; TV-6 integrated technical review. Each later phase needs its own documents and signature; TV-4 additionally the owner's review of the calibration (TV-R); scientific execution is a separate decision and stays NO-GO.
