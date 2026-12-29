# Researcher Quick Start: technical validation

For the researcher who starts and supervises TV-1 personally. **Today nothing real can be started, and no command here acquires, rents or pays
for anything.** The order of all steps on the CPU Pod and the H200, with network, cost and what to do after a refusal: `docs/TV_1_DEPLOYMENT_GUIDE.md`.

## Which mode is it?

Every report and manifest says so in its second line.

| Mode | Recognized by | Consent | Can run a pretrained model |
|---|---|---|---|
| researcher-controlled (default) | `mode: researcher-controlled` | your explicit `--execute`, recorded as a launch | yes, when nothing is unresolved |
| managed | a signed plan; not reachable from `scripts/tv.py` | the owner's signature under an enrolled identity | yes, under its own rules |
| synthetic testing | the banner `OFFLINE / SYNTHETIC` | none; disposable | never |

No option turns one into another. A launch says what was started and when. It does not prove who did it.

## 1. Look at what is missing

```
python scripts/tv.py prepare --phase TV-1 --out C:\somewhere\outside\the\repository
```

It works without a model, a GPU or a workspace. `readiness` sorts every open item by what closes it: a prepared procedure, files, an observation, evidence of the
provider, your approval, or a blocker of the implementation (none is known). `missing` lists what the manifest still needs, `against a start at this moment` lists what the
computer and the provider do not offer. Nothing is authorized by preparing.

## 2. Close the open items, in this order

Four things stay apart, and each needs its own permission: **looking** (a published listing, one read-only request), **acquiring** files, **renting** a machine,
**executing**. No command of the first three can start an execution.

### Before the commit, without a GPU

| Step | You need | Command or act |
|---|---|---|
| A1 | the review of the code | - |
| A2 | one accounting history | `tv.py init-accounting --workspace DIR --researcher NAME [--place PATH]`; write the printed id into `configs/validation/tv_campaign_accounting.yaml` |
| A3 | - | done in TV-1-P6: the identities of `config.json`, `generation_config.json` and `model.safetensors.index.json` that you read from the publisher are in `configs/validation/tv_model_artifacts_v1.yaml` |
| A4 | the reviewed binding of the provider | on any running Pod of yours, also a CPU Pod: `tv.py inspect-provider --pod ID` (one GET). It has to say `matched` for the identity of the Pod; otherwise its fields belong to nobody and it proposes nothing. Compare, complete from the documentation what the report leaves open, write `configs/validation/tv_provider_binding.yaml`, with `network_volumes: mounts.network` once the report calls that list `valid` |
| A5 | a clean commit | commit; no other file may be left, also no untracked one (`tatus --short` counts) |
| A6 | your approval of the frozen criteria, before the first observation | `tv.py approve-criteria --phase TV-1 --workspace DIR --explanation ... --report ...` |
| A7 | - | decided for TV-1 (TV-1-P6): no additional standard storage boundary. State it with `--no-standard-storage-boundary` in every command that takes it. It removes no storage reference or obligation and decides nothing for a later phase |

`--place` is the path at which the workspace will lie on the executing machine. It counts there and nowhere else. Keep it on storage that outlives
the machine: a lost history is refused and never started again. On Windows keep workspace and output paths short (paths end at 260 characters).

### The model, before the H200 is rented (separately authorized acquisition)

Model `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, revision `6a6f4aa4197940add57724a7707d069478df56b1`, about 16.1 GB, exactly seven files in two directories:

| Directory | Files |
|---|---|
| model | `config.json`, `generation_config.json`, `model.safetensors.index.json`, and the two shards that the index names |
| tokenizer | `tokenizer.json`, `tokenizer_config.json` |

1. Create the persistent network volume, 100 GB as a plan, in a region that offers the H200. It costs money from this moment until you delete it.
2. Bring the files onto it, outside Git and outside the image, in one of two ways: from a CPU Pod in the same region that has the volume mounted, or through the S3 interface
   of the volume where the region has one. Files above 500 MB, so both shards, need a multipart transfer there. Copy ordinary files: a cache with links is refused, and so is
   any other file or folder beside the seven, such as the `.cache` that a download tool leaves.
3. On the machine that has the volume mounted: `tv.py verify-model --model-dir DIR --tokenizer-dir DIR`. It has to print `VERIFIED`. What the
   publisher states is established for all seven files; whether local files agree is another question and answered here only. Both directories have to be ordinary ones: a link or a junction is refused, a mounted volume is not. Load directly from the volume; a local
   copy is worth it only if measured time says so. **The command prints how many bytes it read, how long that took and the bytes per second.** That is what this one pass of
   hashing delivered with the caches as they were: no bandwidth of the volume and no promise about another machine. For planning: looking at the environment reads the model once
   before a session is reserved, where the 300 s do not run but the machine costs money. Inside each of the three sessions the check of the files and the loading read the 16.1 GB
   again; a cache can keep a part of it from the volume. The transfer to the device and the fingerprint of the loaded weights take time as well.
4. `tv.py check-storage --target VOLUME_DIR --leave-marker` here, and `--verify-marker FILE --sha256 DIGEST` on the next machine. Only another machine shows anything about a
   replacement, and a check of your own disk shows nothing about the volume. Every start checks workspace and output again.

## Machine (separately authorized; nothing here was tried on a real one)

One on-demand H200 Pod in the secure cloud, rented by hand and **supervised by you**. No command rents, stops or changes anything.

**Environment** (`configs/validation/tv_environment_v2.yaml`): Ubuntu 24.04, x86-64, Python 3.12, `torch 2.14.0+cu130`, transformers 5.20.2, tokenizers 0.23.3, safetensors 0.8.0,
numpy 2.5.5. cu126 only after its own evidence and requalification. `check-environment --inspect-machine` shows driver build, CUDA level of the driver, CUDA runtime of PyTorch, compute
capability and native BF16 one by one; what cannot be read is refused. Use an image by its digest. Put neither model files nor a credential into it.

**Settings:** restart policy `NEVER`, not locked, `stopAt` set.

| | Seconds |
|---|---|
| conservative work with three sessions | 1,556 |
| time to publish before the stop | 120 |
| planned for the shutdown, **guaranteed by nobody** | 300 |
| together | 1,976 |
| primary time of TV-1 | 2,700 |
| left for the preparation on the machine | 724 |

The time counts from the start of the Pod, idle or not. For an unused phase `stopAt` is **at most 2,400 s after the start**. Every earlier second, Pod or charge makes it earlier; a later one is
refused before the loading, and work stops if it is moved. These are calculations, no measured durations. If less is left, work is refused or stops safely and stays incomplete.
Python cannot interrupt a running or hung kernel. **Watch the Pod, and confirm yourself that it stopped and was released**: until then it counts as costing money, also after `stopAt`.

1. Rent, and write `provisioned.json` from what you see there. It is about this start of this Pod only:

```json
{"version": "tv-provisioning-evidence/1", "simulated": false, "allocation_id": "POD@START", "on_demand": true, "image": "NAME@sha256:DIGEST", "data_center": "ID",
 "volume_id": "ID", "mount": "/workspace", "seen_in": "which page or receipt showed it", "stated_by": "NAME", "stated_at": "TIME"}
```

2. `check-environment --inspect-machine`, `check-storage --verify-marker ...`, `prepare ... --pod ID --quote quote.json --inspect-machine`. With `"allocation_id": null` in the quotation it
   prints the id of this start of the Pod.
3. Complete both files and run `prepare` again with `--provisioned provisioned.json` and `--out`. A restarted Pod is another allocation and needs both again, but no new commit.
4. `run ... --pod ID --quote quote.json --provisioned provisioned.json --inspect-machine --manifest FILE --execute`.

The credential is only in the environment variable that the binding names, with permission to read Pods and nothing more. No bill is asked for unless the binding names a source.

```json
{"version": "tv-price-quote/3", "simulated": false, "provider": "Runpod", "currency": "USD", "instance": "one on-demand H200, secure cloud",
 "evidence": "where and when the figures were read", "allocation_id": null, "quoted_at": "TIME", "valid_until": "TIME",
 "hourly_minor_units": null, "storage_minor_units_per_hour": null, "billing_increment_seconds": null, "minimum_seconds": null,
 "startup_minor_units": null, "transfer_minor_units": null, "shutdown_minor_units": null, "commitment_minor_units": null,
 "stopped_minor_units_per_hour": null, "other_minor_units": null,
 "volume": {"volume_id": "ID", "size_gb": 100, "minor_units_per_month": null, "billed_since": "TIME", "used_by": "shared"},
 "shutdown_arrangement": "scheduled by the provider, supervised by the researcher; no guaranteed delay", "shutdown_planning_seconds": 300}
```

Amounts are cents, rounded up. `null` means unknown and refuses; write 0 only for a charge that you know does not apply. **Money:** 125 USD for the execution of all phases, 10 USD for
infrastructure that phases share, 15 USD for retries; TV-1 has 7 and 3 of it. A volume with `"used_by": "shared"` is paid from the 10 USD, once, by the hour from its creation to its
release, with or without a GPU. With `"used_by": "TV-1"` TV-1 pays for it. The first statement decides. A quotation that does not say it leaves the volume to TV-1. Do not put a price of the volume into `other_minor_units` too.

A provider that guarantees in writing to stop within 120 s can still be used with the earlier form `tv-price-quote/2`.

**Afterwards.** Stop and release the Pod yourself. Until its end is known it counts as running. Then, as often as something new is known:

```
python scripts/tv.py reconcile --phase TV-1 --account POD@START --report "what you rely on" [--ended-at TIME] [--released-at TIME]
                               [--billed-minor-units N] [--final]  <the same locations>
```

The account of the volume is `volume:ID`. A volume or CPU Pod that began to cost money before any launch is recorded with `open-account`, from its real beginning (deployment guide, *Costs of the preparation*). A valid bill is recorded even if `--final`, an end or a release is refused. `--final` is your statement that the bill is complete;
a higher bill or a running machine opens the account again. It never lowers a charge and starts nothing. `analyze` lists
calculated, observed and retained cost and what each account still lacks. After an interruption nothing is repeated automatically.

## 3. Start it (only after the experiment and its cost are authorized)

```
python scripts/tv.py run --phase TV-1 --manifest DIR/run_manifest.json --execute  <the same locations>
```

It shows phase, mode, model, cases, limits, hardware, output and the decision, checks everything again and refuses any difference. Without
`--execute` it only shows. The same command continues an incomplete run. After an ended process add `--take-over "how you know that it ended"`.

With `--execute` the first step is to write down what the provider says the machine has cost, also when the request is then refused. It counts against the limits
on every later machine. Never edit, copy or remove `consumption/` in the workspace; a missing record blocks everything. If a refusal says that a cost is
*unresolved* or *charged to nothing*, note it and restore the workspace before another machine is used.

## 4. Analyze

```
python scripts/tv.py analyze --phase TV-1 --out NEW_DIR  <the same locations>
```

| State | Meaning |
|---|---|
| incomplete | evidence is missing; the next step is named |
| blocked | the evidence, its place or the accounting cannot be trusted; review it |
| investigation open | an incident needs a decision that its evidence supports: `tv.py decide --incident ID --route ROUTE ...` |
| failed | a result contradicts the criteria. No decision passes it |
| complete | this phase only. It qualifies nothing by itself and starts nothing |

`analyze` answers four questions separately: is the execution complete, is the evidence valid, is the machine released, is the bill final. You can study the evidence while the
bill is open; a later higher bill opens the account again.

`tv.py withdraw` ends a launch or a decision; a decision can also replace earlier ones with `--supersedes`.

## 5. Try it without anything real

`python scripts/tv.py demonstrate --out NEW_DIR` (about 90 s): random weights, a simulated provider and four outcomes.

## Still not authorized

Acquisition, provisioning, spending, any pretrained execution, any scientific collection. A later phase needs its own preparation.
