# TV-1 deployment guide

For the researcher who prepares and supervises TV-1. It gives one order for everything between the reviewed commit and the end of the phase. `docs/TV_RESEARCHER_QUICK_START.md`
explains modes, records and states; this guide does not repeat it.

**Nothing in this guide is authorized by being written here, and nothing in it was tried on a real machine.** Every stage needs its own permission:

| Stage | What is permitted then | Cost |
|---|---|---|
| S0 | commit and publication of the reviewed code (the owner does it) | none |
| S1 | looking at the provider: availability, prices, one read-only request about a Pod of yours | none by itself |
| S2 | provisioning: a network volume and a temporary CPU Pod | **from the first minute** |
| S3 | acquisition of the seven model files | none for the files; the Pod and the volume run on |
| S4a | looking up the digest of the base image; building and verifying the image on GitHub, without publication | minutes of GitHub Actions, if your plan charges them |
| S4b | publishing the image; its visibility; a registry credential at the provider | storage and transfer of the registry, if your plan charges them |
| S5 | provisioning of one H200 | **from the first minute** |
| S6 | execution of TV-1 | the running H200 |

## Decisions that are already made

* TV-1 has no additional standard storage boundary (researcher decision, TV-1-P6). Add `--no-standard-storage-boundary` to every command that takes it. This is about TV-1 only: no storage
  reference, transition or boundary obligation is dropped, and nothing is decided about TV-5 or the production storage.
* One on-demand H200 of the secure cloud, supervised by a person. Volume: 100 GB as a plan.
* The three small model files are compared with the git blob ids that the researcher read from the publisher (TV-1-P6-D1); the weights and both tokenizer files with SHA-256 digests.
* Seven files, 16,069,669,152 bytes together. Nothing else belongs into the two final directories.

## Places on the volume

The mount that the machine really shows counts; `/workspace` is an example.

```
/workspace/qmind/
  repository/                     a clean checkout of the reviewed commit
  artifacts/deepseek/model/       config.json, generation_config.json, model.safetensors.index.json, two shards
  artifacts/deepseek/tokenizer/   tokenizer.json, tokenizer_config.json
  tv/accounting/                  the ONE accounting history (`--workspace`)
  tv/manifests/  tv/outputs/  tv/evidence/
  staging/                        everything unfinished; never an argument of a command below
```

## The commands

`<places>` stands for `--workspace /workspace/qmind/tv/accounting --output /workspace/qmind/tv/outputs --model-dir /workspace/qmind/artifacts/deepseek/model
--tokenizer-dir /workspace/qmind/artifacts/deepseek/tokenizer --no-standard-storage-boundary`. "Your PC" is any computer with the repository. A refusal has exit code 1, 2 or 3 and never changes a
limit: read the sentence, repair what it names, repeat. Do not edit a record to get past it.

### S0 and S1: before anything costs money

| # | Command | Where | Needs before | Network | Cost | Success | If it refuses |
|---|---|---|---|---|---|---|---|
| 1 | `python scripts/tv.py prepare --phase TV-1 --no-standard-storage-boundary --out NEW_DIR` | your PC | - | no | no | `readiness` lists what is open, by kind; `INCOMPLETE` is right at this stage | an entry under *blocker of the implementation* stops everything; report it |
| 2 | look in the console of the provider for **one data centre** with a CPU Pod, an on-demand H200 of the secure cloud and a network volume of 100 GB | your browser | S1 | yes | no | all three are offered at the same place, and you wrote down where and when you saw the prices | choose another place. Do not create a volume first: it binds you to its data centre |
| 3 | the review of the binding: `python scripts/tv.py inspect-provider` | your PC | - | no | no | the fields that the documentation leaves open are listed | - |

A volume can be attached only where it was made. If the H200 is not offered there when you need it, waiting costs the volume; moving means transferring and verifying again.

### S2: the volume and a temporary CPU Pod

Create the volume, then rent the cheapest CPU Pod that mounts it, on demand, with a stop time. **Do not rent the H200 at the same time.** Write down when each one began: charges count from then on, also those
that arise before the accounting history exists. On the CPU Pod:

| # | Command | Where | Needs before | Network | Cost | Success | If it refuses |
|---|---|---|---|---|---|---|---|
| 4 | `git clone URL /workspace/qmind/repository`, `git checkout COMMIT`, `git status --short` | CPU Pod | S2, a published commit | yes | the Pod | the commit is the reviewed one, and status prints nothing | remove no file of others; make a new clone beside it |
| 5 | `python scripts/tv.py check-storage --target /workspace/qmind/tv/accounting --out NEW_DIR` | CPU Pod | 4 | no | the Pod | every check of the filesystem passes | this place cannot hold the history or the outputs; stop |
| 6 | `python scripts/tv.py init-accounting --workspace /workspace/qmind/tv/accounting --researcher NAME` | CPU Pod | 5, permission to begin the real history | no | the Pod | it prints the id of the history. **Once in the life of the campaign** | a history is there already: use that one |
| 7 | write the id into `configs/validation/tv_campaign_accounting.yaml` and the reviewed binding into `configs/validation/tv_provider_binding.yaml`; review; the owner commits; update the clean checkout | your PC, CPU Pod | 6, 9 | git only | the Pod | `git status --short` prints nothing | - |
| 8 | `python scripts/tv.py open-account --phase TV-1 <places> --quote quote.json --account volume:ID --report "receipt ..."` and `... --account POD@START --without-accelerator --minor-units-per-hour N --report "receipt ..."` | CPU Pod | 7, the figures of both receipts | no | the Pod | both accounts are open from their real beginning, with `paid_by` | see *Costs of the preparation* |
| 9 | `python scripts/tv.py inspect-provider --pod ID --out NEW_DIR` | CPU Pod | S1, a read-only key in the environment variable that the binding names | one GET | the Pod | `matched` for the identity of the Pod | see *The look at the provider* |

The order is 4, 5, 6, 9, 7, 8: the commit of step 7 contains what steps 6 and 9 showed. Preparation of packages (`constraints/tv1-h200.txt`) can be tried on the CPU Pod too: PyTorch with CUDA installs without a GPU, but nothing that the Pod
shows about CUDA, a driver, memory or BF16 is evidence about the H200.

### S3: the seven files

Main way: on the CPU Pod, directly to the volume. Other way: on your PC, then to the volume through the interface that the provider offers there (large files need a multipart transfer), and the same checks on a
machine that has the volume mounted. In both, download only these names at revision `6a6f4aa4197940add57724a7707d069478df56b1`, first the five small ones:

```
hf download deepseek-ai/DeepSeek-R1-Distill-Llama-8B config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json \
   --revision 6a6f4aa4197940add57724a7707d069478df56b1 --local-dir /workspace/qmind/staging/deepseek          # S3; contacts the publisher; writes into staging only
git hash-object --no-filters /workspace/qmind/staging/deepseek/config.json                                    # and the two other small files; compare with the table
```

| File | Bytes | Identity |
|---|---|---|
| `config.json` | 826 | git blob `cccf055d6f8f210387a248c91dc40e0c7a4bafab` |
| `generation_config.json` | 181 | git blob `b0334803c2c033a8276ccec19455277343e0b5d3` |
| `model.safetensors.index.json` | 24,240 | git blob `a280ed71c93ae808a4fde848adcbee94fe5ee3d4` |

Only when all three agree is the index the one that names the shards. Then the two shards, one after the other, with the same command and their two names. Then move the ordinary files into `model/` and
`tokenizer/`. The `.cache` that the tool leaves stays in `staging`. No links.

| # | Command | Where | Needs before | Network | Cost | Success | If it refuses |
|---|---|---|---|---|---|---|---|
| 10 | `python scripts/tv.py verify-model --model-dir /workspace/qmind/artifacts/deepseek/model --tokenizer-dir /workspace/qmind/artifacts/deepseek/tokenizer --out NEW_DIR` | CPU Pod, then again on the H200 | the files at their final place | no | the Pod | `VERIFIED`: specification established, local files verified | each file has its own sentence. Move a wrong file back to `staging` and transfer that one again. Never change an expected value to fit a file |
| 11 | `python scripts/tv.py check-storage --target /workspace/qmind/tv/evidence --leave-marker --out NEW_DIR` | CPU Pod | 10 | no | the Pod | prints file and digest of the marker; keep both for step 16 | - |
| 12 | stop **and remove** the CPU Pod; then `python scripts/tv.py reconcile --phase TV-1 <places> --quote quote.json --account POD@START --report "receipt" --ended-at TIME --released-at TIME --billed-minor-units N` | console; then any machine with the volume | 10, 11 | console only | ends the Pod, not the volume | the account shows end, release and the bill | without a bill leave that option out; the calculated charge stays and the account stays open |

`verify-model` prints how many bytes per second that pass read. About 300 MB/s is a wish for planning and no condition. A second pass can come from a cache and says nothing about the volume, and a CPU Pod says nothing
about the H200.

### S4: the software

Prefer an existing image. It has to pass step 15 unchanged: Ubuntu 24.04, x86-64, Python 3.12, `torch 2.14.0+cu130`, CUDA 13.0, transformers 5.20.2, tokenizers 0.23.3, safetensors 0.8.0, numpy 2.5.5. Only if none does:
`containers/tv1-h200/Dockerfile`, built by the workflow `tv1-image` as below. Files of the model, credentials, the accounting history and outputs never enter an image. **Nothing below was ever run.**

| # | Step | Needs before | Network, credential | Success | If it refuses |
|---|---|---|---|---|---|
| a | review the commit; look up the digest of `ubuntu:24.04` for linux/amd64 at Docker Hub, for example `docker buildx imagetools inspect ubuntu:24.04`; write it with `by`, `at` and `seen_in` into `containers/tv1-h200/base_image.json`; review; the owner commits and pushes `activations` | S4a | Docker Hub, read only | the file has a digest that a second look confirms | without a digest every build is refused. Never copy one from an untrusted place |
| b | make the workflow available: GitHub offers a manual start only if `.github/workflows/tv1-image.yml` is also on the **default branch** (`main`). The owner brings it there, by merging or with a commit of that file | a | git only; a push to `main` starts the CPU tests | *Actions* lists `tv1-image` | a workflow that is only on `activations` cannot be started from the page |
| c | *Run workflow*, branch `activations`, `build-and-verify`, `source_commit` = the 40 characters of its head, confirmation empty | S4a, b | Docker Hub, Ubuntu, PyPI and PyTorch are downloaded on the runner; the run's own read-only token | the job is green and its summary shows `"status": "verified"` | the sentence after `REFUSED` names the reason; `started, not finished` means that the runner stopped the job. A full disk is stated as such; no larger or paid runner is chosen |
| d | read the evidence in the summary: commit, `build_inputs_sha256`, base, `software` with `not_in_the_lock`, `ssh`, `disk_free_bytes`, `build_seconds`. Copy it, with its SHA-256, to the records of the campaign | c | no | you know how close the disk came to its end and which CUDA packages were resolved | do not go on |
| e | a **new** run: `build-verify-and-publish`, the same commit, confirmation `PUBLISH ghcr.io/rastinaghighi/self-correction-tv1-h200 FROM <source_commit>` | S4b, d | as c, and the run's own token may write packages in this one job | `"status": "published"` | `publication not confirmed`: a tag may exist at the registry; use nothing of it and look there |
| f | compare `registry_manifest_digest` with the page of the package, and look at the visibility there | e | your browser | both show the same digest | - |

A run repeated with *Re-run* publishes nothing, because it would use the old permission. Step e builds again: the image of step c is gone with its runner. The two images are not bit for bit the same, since packages of Ubuntu and
two CUDA packages without an exact version (`triton`, `cuda-bindings`) can change in between; therefore step e verifies its own image completely before it pushes that one.

| Identity in the evidence | What it is |
|---|---|
| `registry_manifest_digest` | what the registry has under the tag. **`image_for_provisioned_json` = name and this digest: it goes into `provisioned.json` and into the template of the Pod** |
| `platform_manifest_digest` | the manifest for linux/amd64; the same unless the registry has an index |
| `config_digest`, `local_image_id` | the image on the runner. No Pod is rented by it |
| `base.reviewed_digest` | the Ubuntu image from which it was built |

**Visibility.** The workflow changes and checks none. A *private* package needs a registry credential at the provider that can only read packages: a new credential, stored there and nowhere else, with its own permission. A *public* one needs
none, but everybody can load it, the terms of the CUDA libraries in it have to allow that, and GitHub does not let a public package become private again. The owner decides this in the settings of the package.

### S4: access by SSH

The image starts an SSH daemon and nothing else: no `tv.py`, no download, no installation.

* **In the template of the Pod:** the image by its digest, no start command, TCP port 22 exposed, a public IP. The provider gives the outer port. Its proxied SSH is not enough for `scp`.
* **Key:** the variable `PUBLIC_KEY` has your registered public key, one `ssh-ed25519 ...` line per key. The provider is expected to set it from the keys of your account; if it does not, set it in the template. A public key is no secret.
  All lines have to be plain Ed25519 keys. If one is not, for example an RSA key of the same account, the container ends with code 64 and says so in its log. It costs money until you release the Pod.
* **First login:** the log of the container shows `host key of this container: 256 SHA256:...`. Compare it with what `ssh -p PORT -i KEY root@IP` shows, then accept. A new container has a new host key.
* A login has `/opt/venv` first in its path, the offline settings, `RUNPOD_POD_ID` and `/workspace`. There is no password and no other user. Forwarding is off; `scp` and `sftp` work.
* **At the first login with a terminal**, run `command -v python; echo "$HF_HUB_OFFLINE$TRANSFORMERS_OFFLINE"`. It has to say `/opt/venv/bin/python` and `11`. The build tests logins without a terminal only, and a start-up file of the shell could change the path. If it says anything else, stop.
* If a build refuses with `the registered key logs in does not hold`, look at the state of the root account in the base image (`passwd -S root`) before anything is changed. Never enable a password.
* **A lost connection ends what runs in it, and a stop of the Pod kills it without a warning.** Start step 19 as `nohup python scripts/tv.py run ... --execute > /workspace/qmind/tv/evidence/run.log 2>&1 &` and watch it with `tail -f`; stay with the machine all the same.

**The credential of the provider.** Two different keys can have the same name `RUNPOD_API_KEY`:

| | Set by | Use |
|---|---|---|
| the read-only key | you: a restricted key, made in the console for this campaign, that can read Pods and nothing more | the only one for `--pod` and `inspect-provider` |
| a key of the Pod | possibly the provider, in the environment of the container; what it may do was not looked at | **never** |

The second one does not reach an SSH session, so in a new one `echo "${RUNPOD_API_KEY-absent}"` says `absent`; anything else is a reason to stop. Then `read -rs RUNPOD_API_KEY && export RUNPOD_API_KEY`, paste the read-only key, and `unset` it at the end.
Do not put it into the template, a file or a command line. The web terminal of the provider can have the environment of the container: run no `tv.py` there. `tv.py` cannot tell the two keys apart.

### S5 and S6: the H200

Have ready before renting: steps 1 to 12, a quotation, the approval of the criteria, and the time to stay with the machine. For an unused phase `stopAt` is at most 2,400 s after the start; everything that was spent before
from the money of TV-1 can make it earlier.

| # | Command | Where | Needs before | Network | Cost | Success | If it refuses |
|---|---|---|---|---|---|---|---|
| 13 | `python scripts/tv.py approve-criteria --phase TV-1 <places> --explanation "..." --report "..."` | CPU Pod or your PC with the volume | 7; permission; **before the first real observation** | no | no | a record that names the criteria and the clean implementation | the checkout is not clean, or the criteria are not the approved ones |
| 14 | rent one on-demand H200 with the volume; restart policy `NEVER`; `stopAt` | console | S5 | yes | **the H200** | you wrote `provisioned.json` from what the console shows, with the digest of the image | another GPU, count, kind of rent or place: release it |
| 15 | `python scripts/tv.py check-environment --inspect-machine --out NEW_DIR` | H200 | 14 | no | the H200 | every line agrees, native BF16 included | release the machine; no version is replaced by another |
| 16 | `python scripts/tv.py check-storage --target /workspace/qmind/tv/evidence --verify-marker FILE --sha256 DIGEST --out NEW_DIR`, and step 10 again | H200 | 11 | no | the H200 | the marker of the other machine is there; `VERIFIED`; the rate of this pass is printed | the volume is not the one you prepared; stop |
| 17 | `python scripts/tv.py prepare --phase TV-1 <places> --pod ID --quote quote.json --provisioned provisioned.json --inspect-machine --out NEW_DIR` | H200 | 13, 15, 16 | one GET | the H200 | nothing under `missing`, nothing `against a start at this moment` | each entry names its kind and its procedure. If less than the needed time is left, release the Pod |
| 18 | `python scripts/tv.py run --phase TV-1 <places> --pod ID --quote quote.json --provisioned provisioned.json --inspect-machine --manifest FILE` | H200 | 17 | one GET | the H200 | shows model, 33 cases, limits, hardware and place; nothing starts | compare with what you authorized |
| 19 | the same with `--execute` | H200 | S6 | GETs while it runs | the H200 | the launch ends and every case has its record | it is a decision of the software to refuse or stop; the work already done is kept. Repeat only the same command |

Stay with the machine. The 300 s after `stopAt` are planned and guaranteed by nobody.

### Afterwards

| # | Command | Where | Needs before | Network | Cost | Success | If it refuses |
|---|---|---|---|---|---|---|---|
| 20 | stop and remove the Pod in the console; look that it is gone | console | - | yes | ends the H200 | you saw both, with times | it counts as running until you know the end |
| 21 | `python scripts/tv.py reconcile --phase TV-1 <places> --quote quote.json --account POD@START --report "receipt" --ended-at TIME --released-at TIME [--billed-minor-units N]`, later `--final` | a machine with the volume, also a new CPU Pod (then steps 8 and 12 for that Pod) | 20 | no | that machine | calculated, observed and billed cost are listed | the bill is kept even if the rest is refused |
| 22 | `python scripts/tv.py analyze --phase TV-1 <places> --out /workspace/qmind/tv/evidence/NEW_DIR` | the same | 19 | no | that machine | one of the states of the quick start; none of them qualifies anything by itself | `blocked` needs a review, not a repetition |
| 23 | copy `tv/` complete to a second place, compare the digests of the copy, and only then decide about the volume | the same | 22 | yes | the transfer; the volume until it is removed | every digest agrees | keep the volume |

Never copy `tv/accounting` back over the original and never use a copy to go on: there is one history.

## Costs of the preparation

`open-account` records a machine or a volume that began to cost money before any launch, from its real beginning. No machine in the past is invented, no bill is made up and no budget changes.

* The **volume** is charged by the hour from its creation, once, whichever machines use it. `"used_by": "shared"` in the quotation puts it on the 10 USD for shared infrastructure.
* The **CPU Pod** (`--without-accelerator`) has no GPU seconds and is charged at its own price, from its start until its known end, to the money of TV-1. It therefore reduces what is left for the H200. A Pod that was
  stated to have no accelerator is refused for every execution, and a Pod that ran as a GPU machine cannot be stated to have none.
* What an account lacks (a bill, an end, a release) stays visible as open. An open Pod counts as running.
* If the history starts later than the volume, open the account with the creation time of the volume; the hours before are charged then.

A new decision would be needed to pay the CPU Pod from another budget. Until somebody makes it, the first rule holds.

## The look at the provider

One GET for one Pod of yours, with a key that can only read. `--out` writes the names and types of the fields and the values that the review needs. Before you put anything into a report:

1. Compare `id` with the Pod that you asked about. If it does not match, use nothing from the answer.
2. Complete from the documentation what the answer does not show. A field that nobody can point to stays `null`, and `null` refuses.
3. Remove names, addresses, environment variables and keys. Never store the raw answer, a header or a screenshot with a credential in the repository or a report.
4. **Network volumes.** The report has a part `network_volumes`: `state` is `valid`, `none` or `invalid`, with the number of attachments and the kind of `volumeId` and `path` of each one. It never shows an identifier or a path; compare
   those in the console. The Pod with your volume has to say `valid`. Only then write `network_volumes: mounts.network` into the binding; a binding without it is refused, and so is every execution with it. Leave `volume_id` out.
   `persistent` has to say `missing`: a persistent volume disk and network volumes exclude each other. `null` is not `missing` and refuses an execution; if a real answer has it, stop and have the rule reviewed.
5. A second person compares the binding with the answer. Then it is committed.

The volume of a run is confirmed only if one attachment has both the `volume_id` and the `mount` of `provisioned.json`. Write the path exactly as the provider shows it, without a `/` at the end; it is compared as text. Every look during a run asks again, and a volume
that was moved, replaced or removed ends the work. Mount paths with spaces, `..`, `//` or a `/` at the end are refused: create the Pod with a plain path such as `/workspace`, never with one mount inside another, and without a persistent volume disk.

| Seen on | Says something about | Says nothing about |
|---|---|---|
| a CPU Pod | names and types of the fields; identity, state, start, price, stop time and volume of that Pod; the filesystem | GPU name and count, driver, CUDA, BF16, capacity and price of an H200, how a GPU Pod reports an unset field |
| the H200 Pod | all of these for this start of this Pod | the next start, another Pod |

Keep both observations and say with each which machine showed it. The binding is confirmed for the GPU fields only by step 17 on the H200.

## A machine is lost or replaced

The volume with the history stays. A replacement is another allocation: new quotation id, new `provisioned.json`, steps 15 to 17 again, no new commit and no new history. Seconds and money of the first machine stay used.
Nothing that was finished is repeated, and nothing is retried automatically.
