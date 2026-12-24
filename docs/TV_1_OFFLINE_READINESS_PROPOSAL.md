# TV-1 offline readiness proposal

Generated on 2026-12-23 by `python scripts/tv_bounded_execution.py propose-tv1 --out DIR`, which also writes the same content as JSON. The
figures come from the frozen plan, fixture and limits. The section "What the execution path answers today" describes the working tree
of that day; it was not yet reviewed then.

Release preparation (TV-1-P1, 2026-12-23): only the two rows on time in "What is known, bounded, estimated and unknown" were reworded.
The guard decides whether a forward may start; it cannot stop one that runs. The independent review accepted TV-I2 and the owner closed it
within its offline scope after the generation, which settles open item 1; the lists below stay as generated. Nothing is admitted by that.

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
| reference forwards | 56 |
| reference tokens | 9430 |
| stored positions | 723 |
| processed tokens at most | 13281 |
| raw activation bytes | 189530112 |
| temporary bytes | 12845056 |
| metadata allowance bytes | 10737418240 |
| metadata bound bytes | None |
| smoke limit | none of its own is approved; the campaign limits apply |
| with one retry of everything | {'sampled_tokens': 1160, 'reference_forwards': 112, 'reference_tokens': 18860} |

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
| cases, prompts, seeds, caps, reference work | verified fact | frozen plan and fixture, checked by digest |
| attempts, tokens, bytes, seconds, money | enforceable bound | reserved before every operation and checked during it; time is checked between forwards, never inside one |
| time of one forward | planning estimate | a conservative estimate from the approved rate floors decides whether a forward may start: it has to fit into the time left, read again after each poll of the safeguards (R7). The guard cannot interrupt a running forward; an overrun is found when the forward has ended, and none follows. Only the independent external shutdown ends a forward that hangs |
| activation bytes | planning estimate | raw size of the planned positions at their upper bounds |
| device memory of model, cache and capture | planning estimate | known tensors only; workspace and allocator are not included |
| throughput and duration | measured in the smoke | no value is required before; a floor bounds what an unknown one may cost |
| peak device memory | measured in the smoke | before it, only the approved reserve and the free memory check protect the run |
| metadata bytes of real sequences | measured in the smoke | observed per operation; the allowance stops, and is no bound |
| overhead of synchronous capture | measured in a later phase | TV-3, against inference alone (H13) |
| batch and context limits | measured in a later phase | TV-3 profiling |
| equivalence of the hybrid reference (RP11) | measured in a later phase | calibration; the smoke uses isolated prefixes as the main method |
| price, safeguards, file and machine identities, approvals | prevents admission | see the open items |

## Open items in the order in which they can be closed

| # | Item | After | Where | Evidence that closes it | Authority |
|---|---|---|---|---|---|
| 1 | independent closure review | - | owner decision | the reviewed package and its checksum | an independent reviewer, then the owner |
| 2 | clean implementation commit | independent closure review | offline | the owner's commit of the reviewed sources; `implementation_commit` accepts nothing else | the owner writes Git state |
| 3 | owner identity and trust | independent closure review | owner decision | production trust directory outside the checkout, not writable by the executing account, with one enrolled signer | enrolment by the owner |
| 4 | metadata bound (G6) | independent closure review | owner decision | a decision whether the 10 GiB planning allowance is accepted as an enforced stop or a computed bound is required | the owner |
| 5 | operation limits | independent closure review | owner decision | values for `OperationLimits`: rate floors, base and session seconds, host and device memory, temporary disk, metadata, hourly price ceiling. They are stops, not predictions | the owner |
| 6 | standard storage boundary | independent closure review | owner decision | a configured index, or the decision that none applies to the smoke | the owner |
| 7 | approval of the criteria | clean implementation commit; owner identity and trust | owner decision | a signed `approve_criteria` decision over plan, policies, procedure and scope, dated before the first observation (D-349) | the owner |
| 8 | acquisition of model and tokenizer files | owner identity and trust | separately authorized acquisition | the pinned revisions as local safetensors and tokenizer files | a separate approval; this proposal permits no download |
| 9 | provider and price | operation limits | owner decision | a chosen provider, a quoted price and a conservative cost inside USD 150 | the owner |
| 10 | file identities | acquisition of model and tokenizer files | offline | inventory and SHA-256 of every file, special tokens, template digest, architecture check (`preflight`) | none beyond the acquisition |
| 11 | safeguard sources | provider and price | separately authorized provisioning | an implemented and tested source for billing, allocation time, armed external shutdown, its deadline, allocation identity and interruption notices | a separate approval; account data are the owner's |
| 12 | machine and software environment | provider and price; clean implementation commit | separately authorized provisioning | observed device, memory, driver and software identity on the allocated machine | a separate approval; no machine is provisioned |
| 13 | real prompt lengths | file identities | offline | `measure_prompts` within the planned upper bounds | none beyond the acquisition |
| 14 | complete execution documents | file identities; real prompt lengths; machine and software environment; operation limits; metadata bound (G6); standard storage boundary; approval of the criteria | offline | one document per operation and attention backend without an unresolved field | none; a document permits nothing |
| 15 | signed execution authorization | complete execution documents; safeguard sources | owner decision | a signature over exactly these documents and limits, for the smoke alone | the owner |
| 16 | clear incident record | signed execution authorization | offline | no open incident of an earlier attempt or campaign (`reconciliation.open_incidents`) | the owner where one has to be settled |

## What the execution path answers today

- **owner identity**: missing trust configuration: no production owner identity is enrolled
- **implementation**: the running sources are not an unmodified commit
- **resource monitoring**: no source for allocated_seconds; no source for billed_minor_units; no source for device_memory_free_bytes; no source for external_shutdown_armed; no source for seconds_until_shutdown; no source of interruption notices; no source for the identity of the allocation
- **documents · bounded_pretrained_validation / sdpa**: unresolved: environment.model_files_sha256; unresolved: environment.tokenizer_files_sha256; unresolved: environment.special_tokens; unresolved: environment.prompt_template_sha256; unresolved: environment.implementation_commit; unresolved: environment.software_sha256; unresolved: environment.device; unresolved: environment.device_memory_bytes; unresolved: resource_allocation_sha256; unresolved: authorization_plan_id; nothing was observed: the plan is a declaration; no technical authorization can be verified
- **documents · bounded_pretrained_generation_validation / sdpa**: unresolved: environment.model_files_sha256; unresolved: environment.tokenizer_files_sha256; unresolved: environment.special_tokens; unresolved: environment.prompt_template_sha256; unresolved: environment.implementation_commit; unresolved: environment.software_sha256; unresolved: environment.device; unresolved: environment.device_memory_bytes; unresolved: resource_allocation_sha256; unresolved: authorization_plan_id; nothing was observed: the plan is a declaration; no technical authorization can be verified
- **documents · bounded_pretrained_generation_validation / eager**: unresolved: environment.model_files_sha256; unresolved: environment.tokenizer_files_sha256; unresolved: environment.special_tokens; unresolved: environment.prompt_template_sha256; unresolved: environment.implementation_commit; unresolved: environment.software_sha256; unresolved: environment.device; unresolved: environment.device_memory_bytes; unresolved: resource_allocation_sha256; unresolved: authorization_plan_id; nothing was observed: the plan is a declaration; no technical authorization can be verified
- **planning items**: independent review of the TV-I2 implementation: the items above are implemented and exercised offline only; their acceptance is not this table's; GPU time: an upper limit is approved; no throughput was observed; financial cost: an upper limit is approved; no quoted price; provider safeguards: no source of billing, allocation time, external shutdown or interruption notices exists; without one the ledger admits nothing under the production identity; peak device memory: known tensor parts only; smoke needs an approved reserve and is what measures the peak; storage metadata bound: the 10 GiB allowance is no bound; real prompt lengths: planned lengths are upper bounds from the text size; model and tokenizer files: no file hash was observed; standard boundary: not configured; priced as two indices at an unknown place; retry allowance: the campaign ledger applies one automatic retry from the approved reserve; it needs provider notices, and these figures contain no retry; resource figures for the final plan: all present figures are provisional; hardware and software environment: candidates only; owner identity: none is enrolled; signed execution authorization: each stage needs its own

## No item waits for its own result

| Planning item | What is needed before the smoke |
|---|---|
| GPU time | approved rate floors and the enforced limits of allocation; the duration itself is measured by the smoke |
| financial cost | the quoted price times the enforced seconds; the bill is observed during the smoke |
| peak device memory | an approved reserve above the known tensors and the free-memory check; the peak is measured by the smoke |
| storage metadata bound | the owner's decision G6; the smoke measures the metadata of real sequences |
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
3. metadata bound (G6)
4. operation limits
5. standard storage boundary
6. approval of the criteria
7. acquisition of model and tokenizer files
8. provider and price
9. safeguard sources
10. machine and software environment
11. signed execution authorization

## Afterwards

TV-1 smoke; TV-2 parity; TV-3 calibration and profiling; TV-R owner review; TV-4 qualification; TV-5 storage and recovery; TV-6 integrated technical review. Each later phase needs its own documents and signature; TV-4 additionally the owner's review of the calibration (TV-R); scientific execution is a separate decision and stays NO-GO.
