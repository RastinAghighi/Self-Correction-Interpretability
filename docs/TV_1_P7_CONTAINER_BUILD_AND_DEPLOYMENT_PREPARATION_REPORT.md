# TV-1-P7: container build and deployment preparation, with the Windows data time limit of CI-1

Status: **TV-1-P7.1 READY FOR INDEPENDENT OFFLINE REVIEW.** The independent review of TV-1-P7 found two defects; section 11 has their correction. Base: `3328aa0b0c4e7d9f9e6838e15de655d25a9654ee` on `activations`. Nothing is staged or committed.
All work was offline. No image was built, no daemon ran, no workflow was dispatched and nothing was published.

T1: defect against an approved requirement. T2: decision of the owner needed. T3: limitation that needs no change now.

## 1. What exists now

| File | Purpose |
|---|---|
| `.github/workflows/tv1-image.yml` | started by hand only: check the inputs, then *either* build and verify *or* build, verify and publish |
| `containers/tv1-h200/build_image.py` | everything the runner does; standard library only |
| `containers/tv1-h200/verify_image.py` | runs inside the built image, from the mounted checkout, and compares with `tv_environment_v2.yaml` through the accepted `environment.py` |
| `containers/tv1-h200/start_ssh.py`, `sshd_config` | the start of the container: check the keys, make a host key, become the SSH daemon |
| `containers/tv1-h200/base_image.json` | the reviewed base image. Its digest is `null`: nobody has looked one up, so **every dispatch refuses today, before it downloads anything** |
| `containers/tv1-h200/Dockerfile` | extended: check of the base, `openssh-server`, the two access files, port 22, another start command |
| `.github/workflows/cpu-tests.yml` | data job: 60 minutes on Windows, 30 on Ubuntu as before |

`src`, `configs`, `constraints`, `scripts` and `pyproject.toml` are unchanged, byte for byte. Procedure for the operator: `docs/TV_1_DEPLOYMENT_GUIDE.md`, S4, steps a to f, and *Access by SSH*.

## 2. Software of the image

* The recipe installs what P6 approved, from the unchanged `constraints/tv1-h200.txt`.
* **The pins agree with each other.** Computed from the metadata of the installed packages with the markers of Linux: 38 packages, no conflict with the lock.
* Seven packages that the CUDA wheel of torch asks for are not in the lock. Five are fixed exactly by torch. Two are not: `triton~=3.8.0` and `cuda-bindings>=13.0.3,<14`. Nothing was changed; the evidence of a build lists what was resolved (T3).
* `tv.py prepare` was run here with only those packages: it starts and needs nothing more. The same is part of the check of an image.
* A passed check is about software. Driver, GPU, native BF16 and memory are listed as `not_judged_here` and stay with `check-environment --inspect-machine`.

## 3. Access

* `PUBLIC_KEY` has to hold plain Ed25519 lines only. If it is missing or one line is anything else, the container ends with code 64 and no daemon starts. Options and comments of a key are not carried over.
* Public keys only; no password, no keyboard-interactive, no PAM, no other configuration file, only `root`. The host key is made at the first start; those that the Ubuntu package makes are deleted in the layer that made them.
* The daemon replaces the start program as process 1, so a stop ends it with 0. Running work is then killed; the guide says how to start long work so that at least a lost connection does not end it.
* **`RUNPOD_API_KEY`.** The daemon starts with a new environment, so a key that the provider injects under this name reaches no SSH session. The approved read-only key is typed into the session by the researcher. The provider adapter is unchanged and cannot tell two keys apart;
  the web terminal of the provider can still have the injected one, and the guide forbids `tv.py` there.

## 4. Permission to build and permission to publish

| | build | publish |
|---|---|---|
| permission of the job | `contents: read` | `contents: read`, `packages: write` |
| confirmation | has to be empty | `PUBLISH <image> FROM <commit>`, exactly |
| repeated run | allowed | refused: it would reuse the old authorization |
| token | only to fetch the commit | also in the one publishing step, by standard input |

* Both need a start by hand, this repository, branch `activations` or `main`, and `source_commit` equal to the commit of the dispatch. Inputs reach the program as variables and never become a part of a script.
* The publishing job builds once, verifies, and pushes that image by its id. The publishing step decides again and accepts only the evidence of the same run with every check passed. The tag is commit and run, never `latest`.
* After the push the manifest is read back. Its digest has to be the pushed one and it has to name the verified image, else the state is `publication not confirmed`.
* No GitHub action is used, because no reviewed commit hash of one is recorded here. Visibility is neither changed nor looked at.

A build inside the publishing job runs while the job *could* write packages. The build steps do not get the token (T3; the alternative is to move an image of several gigabytes between two jobs).

## 5. What the runner checks for real, once it is dispatched

The build contains a real SSH test over the loopback interface with throw-away keys: refusal without and with a malformed key, login shell and single command, a foreign key, other ways of authentication, the effective configuration, running processes, a stop.

Disk: 14 GiB free are asked for before the build. **This is an estimate and not measured.** Free space is recorded before, after the build and after the check. A full disk is named as the reason; nothing is cleaned up and no other runner is chosen.

## 6. Windows data job

Run 52169649095 timed out there in the second pass. The limit is now `${{ matrix.os == 'windows-latest' && 60 || 30 }}`; one line and a comment. The one expectation in `test_ci1_workflow.py` follows. Everything else in both files is the same. That 60 minutes are enough is shown only by the next run.

## 7. Findings

One separate reviewer read the increment without writing.

| Finding | Class | State |
|---|---|---|
| F1: throw-away keys of the SSH check stayed on the runner if an early check failed | T1, low | fixed; found by the tests |
| F2: a command without an end would have blocked the job until its limit | T1, low | fixed: 900 s, registry reads too |
| F3: a full disk could hide its own diagnosis and lose the evidence, and the report then said that nothing had begun | T1, medium; review | fixed: evidence exists before the build, 1 MiB is kept for it, the log has it as well |
| F4: with the containerd store of newer Docker versions, the id could have been read wrongly: a false refusal after a complete build | T1, medium; review | fixed: the id is asked from Docker; both stores tested in simulation |
| F5: an unexpected error after a push left the headline `verified` | T1, low; review | fixed |
| F6: any process with `sshd` in its arguments counted as the daemon | T1, low; review | fixed |
| F7: `docker stop --time` is deprecated | T3; review | `-t` |
| F8: the registry limits the size of one layer (about 10 GB, from memory) | T3; review | open; only a push shows it |

## 8. Tests

(State of TV-1-P7; for TV-1-P7.1 see section 11.) `tests/unit/test_tv_p7_container.py`, 172 cases, runs in all profiles. It executes the real programs against a simulated Docker, registry and SSH server, the script of the workflow in a real bash with a stand-in for git, and a real `ssh-keygen`.

74 planted defects were all found (`evidence/planted_defects.json`). In a first round of 67, one was missed because a second check covers it; a case was added.

**Structure or simulation only:** recipe, workflow, Docker, registry, SSH login. **Really executed here:** the decision about inputs, base record, staging of the context, comparison of software versions, key check, the fetch script, `ssh-keygen`.

**Final regression.** The tree was frozen first; the hash list has the SHA-256 `21177aa1026a7b1313bbbd846146ad53c29d49769e9adb20bff6c7b33b7bfd90`. The stages ran one after another under one lock, and the tree was identical after each.

| Stage | Result | CI-1 |
|---|---|---|
| focused: P7, CI-1, P6, hygiene, inventory, GD-P2.1 | 312 passed | - |
| models, once: 193 files, one process each | 4,670 passed, 0 failed, 2 skipped, 21 deselected | 4,498 passed |
| core, twice | 1,866 passed, 2,017 skipped, 21 deselected; the same result per test | 1,694 passed |
| data, twice | 2,232 passed, 1,774 skipped, 21 deselected; the same result per test | 2,060 passed |

* Compared by test id with CI-1: in each profile no earlier test is missing and none has another outcome. The 172 additional ones are all in `test_tv_p7_container.py`.
* Two interruptions, both by the working environment because the computer was low on memory, neither by a test: after 10 files of the models stage, and in the second data run. The unfinished file and the unfinished run were repeated completely. The models stage continued in slices.
* This report was completed after the freeze; the tests that read the files of the repository were then repeated (`logs/after_report.txt`).

## 9. Accepted expectations and identities

* Changed expectation: only the Windows data limit, 30 to 60.
* The accepted test of the recipe allows exactly one `COPY` line. It is unchanged: the two access files come through a read-only mount of the same context (`RUN --mount`, which needs BuildKit, the default of current Docker versions). A new test pins all files that the recipe takes, whichever way they come in.
* Implementation identity, numerical limits, qualification procedure, resource policy, workload and the GD-P2.1 code are computed from files that did not change, so all of them and the evidence bound to them stay valid. The commit itself will be a new one.

## 10. What needs the outside, and who decides

| | Needs |
|---|---|
| digest of `ubuntu:24.04` | a look at Docker Hub, a review, a commit |
| the workflow on the default branch | a Git step of the owner; `activations` alone is not enough for a manual start |
| build | dispatch; downloads; minutes of Actions, if charged |
| publication | its own permission and confirmation; storage of GHCR, if charged |
| public or private image | T2: public needs the terms of the CUDA libraries to allow it and cannot be taken back; private needs a new credential at the provider |
| Pod | whether the provider sets `PUBLIC_KEY`, maps port 22 and injects a key of its own was **not verified** |
| H200 | the existing checks, steps 15 to 17 |

Unchanged and open: provider binding, accounting history, approval of the criteria, model files, quotation, provisioning evidence.

## 11. TV-1-P7.1: complete evidence, and the exit status of the SSH commands

Changed: `build_image.py`, its tests, and four documents. The recipe, the workflow, the SSH files, `verify_image.py`, `base_image.json` (digest still `null`) and the Windows limit are as in TV-1-P7.
Here T1 is a defect against an approved requirement, T2 an omitted requirement, T3 a proposal or decision, T4 evidence that does not exist offline.

**R1, high, T1: fixed.** The publication accepted evidence with a missing SSH result, with `{"x": "false"}`, and with `passed: true` beside a problem.
* One list, `SSH_CHECKS`, names the ten required checks. The verification can record no other name and none twice.
* One judgment, `evidence_gaps`, is used twice: by the build before it says `verified`, and by the publication before it touches tag, login or push. The stated status alone means nothing.
* It requires exactly the known fields, every SSH result exactly `true`, the same operation, commit, branch, run, attempt and actor, the reviewed base, the digests of the five build inputs of the checkout, and an image other than the base.
* Of the software it requires success without a problem, the approved versions, system, Python and CUDA runtime, and the comparison with the lock that the image check also makes.
* The local image is looked up again under the name of this run and has to be the one in the evidence. Unreadable or malformed evidence, and a name that stands twice in it, are refused.

**R2, medium, T1: fixed.** Right words of an SSH command that failed counted as success.
* Every command that has to succeed is judged by its exit status first.
* The text for the login shell starts with `set -eu`. Each step stands alone, because a shell does not notice a failure inside the argument of `echo` or before the end of an `&&` list. A last line, `complete=yes`, shows that all of it ran. Order and number of the lines are fixed.

**Second review.** A separate reader examined the corrected paths twice, without writing.

| Finding | Class | State |
|---|---|---|
| the list of resolved packages was not compared with the lock, and local versions were ignored | T1, medium-low | fixed |
| the evidence could state its own disk requirement | T1, low | fixed |
| an unreadable checkout or a deeply nested `base_image.json` ended in an error instead of a refusal, always before the registry | T1, low | fixed |
| `report` failed on undecodable or deeply nested evidence | T1, low | fixed |
| some new tests did not prove the reason of the refusal | low | fixed: they compare the reason |
| an indirect dependency that is missing or listed twice is not noticed here | T3, low | open; `pip check` inside the image judges this |
| the size of the image and the digest of the specification are checked for their form only | T3, low | open; the image id binds the image |
| after a refused publication the evidence file still says `verified`; the refusal is in the log and the job fails | T3, low | open |

**Two concerns about compatibility. Neither can be settled offline (T4), and nothing was changed for them.**
* *PATH of a login shell.* `sshd` passes `/opt/venv/bin` first. A start-up file of the shell could replace it. Whether Ubuntu's files do so, and whether its bash reads them without a terminal, was not established. If the value were lost in the tested logins, the check of `python` would refuse the build.
  A login **with** a terminal is not tested by the build; the guide has a check for the first one.
* *State of the root account.* With `UsePAM no` the daemon refuses an account that is locked with `!`, even with a key. The base image is not known here. If it were locked so, the check `the registered key logs in` would refuse the build. An unlock was not added on suspicion.

**Tests.** `test_tv_p7_container.py` has 365 cases now (172 before). The three reproduced R1 states and both R2 states were accepted before the correction and are refused after it, with no tag, login or push.

| Stage, one after another | Result |
|---|---|
| focused: P7, CI-1, P6, hygiene, inventory, GD-P2.1 | 505 passed |
| P7 and CI-1 with the core and the data profile | 367 passed each, the same result per test |
| provider, workflow, safety, supervision, artifacts and publication: 8 files | 429 passed, 2 skipped (symbolic links on Windows) |

* Compared by test id with TV-1-P7 for these 14 files: none of the 743 earlier tests is missing or has another outcome. The 193 additional ones are all in `test_tv_p7_container.py`. The complete five passes were not repeated, because nothing outside the container helpers, their tests and documents changed.
* 120 planted defects: all found. Two were missed in earlier rounds (one of 108, one of 120), each because another rule also refused; a case was added each time and the defect repeated.
* The frozen tree was identical after these stages. This text was completed afterwards and the tests that read documents were repeated (`logs/after_report.txt`).
* A first attempt to run the 8 files in one process ended at a time limit of its own (570 s). It counts for nothing and was repeated completely.

**Really executed:** the judgment of the evidence, the login text in a real bash with stand-ins for `python` and `/workspace`, `ssh-keygen`, the fetch script. **Simulated:** Docker, registry, SSH connection, and every publication. **Depends on a real build:** the image, real output of the image check, the daemon and the logins, the two concerns above, disk and layer size.

Container build and publication infrastructure prepared offline. Actual container build, publication, SSH connectivity, provider compatibility and GPU environment remain unverified.

TV-1 NOT ADMITTED. No acquisition, provisioning, spending or pretrained execution. Scientific execution remains NO-GO.
