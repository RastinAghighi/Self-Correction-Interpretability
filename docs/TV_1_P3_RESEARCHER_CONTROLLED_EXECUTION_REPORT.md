# TV-1-P3 Researcher-Controlled Execution Report

2026-12-25. Submitted for independent offline review; not accepted. **OFFLINE / SYNTHETIC. TV-1 NOT ADMITTED.** A researcher can now prepare, start and
analyze TV-1 without a cryptographic owner identity. Every scientific, numerical, resource and accounting requirement stands. A real start is still
refused, for the reasons in section N. Use: `docs/TV_RESEARCHER_QUICK_START.md`.

## A. Baseline

| Check | Result |
|---|---|
| Accepted archive TV-1-P2.3 | SHA-256 `06c6700769ad093cdd3aeca276f748b462089df5a0a8506bb357c5b3eaab3a9d` as expected; its internal checksums match |
| Branch, HEAD, index | `activations`, `28503ee37103a906b5b4816e2a89444f23d4cd2f`, nothing staged |
| Working tree before the first change | 590 files, byte for byte the accepted source; P2.3 is committed as HEAD |
| Identities and workload | all 13 identities and every workload figure as accepted |
| Unrelated file `tatus --short` | present, untracked, never opened, changed or packaged |

## B. Architecture

What the signed path did, and what became of each part:

| Class | Checks | Now |
|---|---|---|
| only cryptographic or administrative | OpenSSH signature, enrolled signer, protected machine-wide trust and accounting directories | managed only |
| scientific validity | frozen plan and criteria, references, derived verdicts, isolation of scientific consumers | shared, unchanged |
| resources | ledger, reservations, settlement, retry rules, guard, safeguards | shared, unchanged; the place comes from the authority |
| provenance | digests of document, files, software, commit, prompts, results | shared; additionally frozen in one manifest |
| shared authorization | period, withdrawal, exact context, recheck at every forward | the same functions for both kinds of record |

Before: document, signature, authority, observation, ledger, runner; no command connected them, and the observation that the document contains needed
the authority over that document. After: `prepare` (inspection without authority) → manifest → `run --execute` (built again, compared, admitted) →
recorded launch → the same authority, observation, ledger and runner → `analyze`.

| New | Lines | Purpose |
|---|---|---|
| `authorization/researcher.py` | 257 | workspace, launches, decisions, withdrawals, the one history |
| `validation/technical/workflow.py` | 791 | manifest, prepare, run, analyze, decisions |
| `preflight.inspect_environment` | 62 | facts before the manifest |
| `scripts/tv.py` | 272 | arguments and reports |
| `testing/tv_researcher_world.py` | 108 | the synthetic counterpart |
| `configs/validation/tv_campaign_accounting.yaml` | 7 | names the one history; now none |

Complexity removed for the researcher: enrolment, a production key, a signing account, administrator-owned directories, hand-built documents and one
signature for each document and decision. No service, dependency, provider or second pipeline was added.

## C. IS1-IS16

| | Status | Evidence |
|---|---|---|
| IS1 | done | `scripts/tv.py` serves researcher mode; only `run` with `execute is True` starts |
| IS2 | done | no key is read or made on this path; launch, scope, binding and readiness are kept |
| IS3 | done | managed code paths and tests unchanged; mixed pairs refused in both directions |
| IS4 | done | every report says `permits: []`; no command downloads, provisions or pays |
| IS5 | done | 13 identities equal; the numerics, reference, plan, calibration and evidence modules have no change |
| IS6 | done | `RunManifest` binds all listed identities; rebuilt before every start |
| IS7 | done | the ledger rules are unchanged; R1-R4 pass under a launch |
| IS8 | done | one lock, one session, one history, one execution at a time |
| IS9 | done | `inspect_environment`; section N lists the four circles that ended |
| IS10 | done | `ResearcherDecision`: type, subject, digest, scope, outcome, reason, time, supersession, withdrawal |
| IS11 | done | the derivation of evidence, incidents and verdicts is shared; gates stay closed |
| IS12 | done | three commands over existing modules |
| IS13, IS14 | done | sections J and M; one archive |
| IS15 | done | no question was needed; section N lists what only the owner can decide |
| IS16 | done | nothing for later phases, providers or several workers |

## D. Superseded administrative requirements

For researcher-controlled execution only. Historical reports that state them are unchanged.

| Superseded | It protected | Now protected by |
|---|---|---|
| owner enrolment, production key | that a person consented | explicit `--execute` and a recorded launch. It shows intent and scope, not identity |
| signature on the plan | exact content | digest of the plan, equality with the recorded file, digest of the manifest |
| signature on a decision | exact subject and time | the recorded file; the time is taken by the program; the evidence is derived again |
| machine-wide trust directory | that the executing account cannot change its permission | **not replaced.** The account that runs can change the workspace (section P) |
| machine-wide accounting directory | one cumulative history | the one history named in the committed sources, bound to its place |

## E. What is preserved

No numerical, reference, calibration, fixture, plan, supplement, campaign or resource figure changed. The files that define them have no difference to
the accepted release, except additions to `resources.py` (a function that derives the approved digests) and `qualification.py` (the gates stay closed to
researcher decisions). All existing tests of TV-D1 to D8, MB1-MB18, OL1-OL22, RT1-RT10, R1-R4, R7, F1, F2, G4, G6, H13 and RP11 pass unchanged.

New metadata: launches, manifests, decisions and withdrawals are counted as administrative metadata of the campaign, inside the approved 16 MiB share.
A complete synthetic run used 26,244 bytes of it, each analysis 160 more. No derived bound changes.

## F. Modes

`execution_mode` is part of plan, document, decision, manifest and campaign record. Managed records do not have the field, so their identities are the old ones.

| Attempt | Result |
|---|---|
| signed plan or managed decision in a researcher workspace | refused: no recorded launch, other governance |
| launch or researcher decision under managed trust | refused: no signed owner approval, other governance |
| owner signs a plan that says researcher-controlled | refused: no managed plan |
| synthetic workspace with a real document, or the reverse | refused |
| accounting of one governance continued by the other | refused in both directions |
| scientific plan or scientific consumer with a launch | refused |

Synthetic follows from the purpose of the workspace and the type of the documents. There is no argument, option or variable for it.

## G. Decisions

A decision is a statement of the named researcher about exactly one subject whose digest is derived from evidence. It never makes a verdict.

- Criteria are approved before the first execution; the time cannot be stated by the caller; a rejection, withdrawal or another subject blocks.
- An incident is closed only by a route that its evidence supports now. The demonstration shows that a later success leaves the incident open.
- A contradiction of the criteria has no route except corrected evidence. There is no "force pass", and no function accepts one.
- Decisions are shown with `cryptographically_verified: false`.

## H. Commands and demonstration

`prepare`, `run`, `analyze`; beside them `init-accounting`, `approve-criteria`, `decide`, `withdraw`, `demonstrate`. The command `tv_bounded_execution.py` is unchanged.

| Offline on this computer | Exit | Result |
|---|---|---|
| `prepare --phase TV-1` | 0 | INCOMPLETE: nine missing inputs, eleven refusals at this moment |
| `run --phase TV-1` | 2 | shows the summary, starts nothing |
| `run --phase TV-1 --execute`, also with the prepared manifest | 2 | refused before anything was loaded |
| `analyze --phase TV-1` | 1 | BLOCKED: no workspace |
| `demonstrate` | 0 | the four outcomes below |

| Demonstration (simulated: weights, tokenizer, commit, provider, price, resource figures, researcher) | Analysis |
|---|---|
| 34 cases in three launches: generation, capture, storage, references, comparisons, controls | complete; 580 tokens charged; verdict none |
| no criteria approved, no armed shutdown | refused before loading; no launch recorded |
| process ends during generation, provider reports it, run continued | first refused without a reason; then every case completed, the lost work charged, **investigation open** |
| one layer scaled by 5 % | references disagree: **failed**; another run is refused |

Nothing in them validates a real model.

## I. Accounting

`CampaignLedger`, its calculations, reservations, settlement, commitments, recovery and retry rules are used as they are. Four additions: the mode in
the campaign record, refusal of the other governance, refusal of a campaign that disappeared, and refusal of limits other than the approved ones.

`init-accounting` creates an empty history once. It counts only if `configs/validation/tv_campaign_accounting.yaml` names its id, which is covered by the
implementation commit. The file names none now, so **no real launch can be admitted**. A second, copied, moved, replaced or lost history is refused.

## J. Adversarial verification and findings

| Area | Shown by |
|---|---|
| A modes | `test_tv_p3_governance.py`, `test_a_real_workspace_executes_no_synthetic_document_and_the_reverse`, `test_a_manifest_cannot_change_its_mode` |
| B launch | 19 missing or changed inputs, each with a loader and a forward function that fail the test when reached |
| C science | changed evidence in six places; a numerical defect; timing of the criteria; closed gate; the accepted qualification and isolation tests, whose code is shared |
| D resources | the accepted functions of R1-R4 run under a launch: 650 + 67 + 27 = 744 cents refused; 700 admitted and 701 refused; other machine, restart, repeated settlement, lost history |
| E positive path | `test_the_complete_workflow`, `demonstrate` |
| F lost checks | the table below; eight planted defects, each noticed by a focused test |

| Check of the signed path | Classification |
|---|---|
| scope, operation, implementation, model, revisions | preserved elsewhere: `context_problems`, unchanged |
| execution identity, one registration | preserved elsewhere: the ledger; the launch is written once |
| limits of the approval | preserved through the new workflow: only the approved configuration and policy |
| freshness, expiry, withdrawal | preserved elsewhere (`validity_problems`) and by rebuilding the manifest; a launch lasts four hours |
| subject of a decision | preserved elsewhere: derived again where it is used |
| continuity of the campaign | preserved through the new workflow: section I |
| separation from science | preserved elsewhere and additionally in contract, verification and gates |
| proof of a person's consent, protection against the own account | intentionally superseded |

No unresolved defect is known. Findings of this increment, all found and corrected before submission except F6:

| | Class, severity | Requirement | Consequence and minimal reproduction | Disposition and evidence |
|---|---|---|---|---|
| F1 | T1 HIGH | §13 analyze verifies integrity | a changed byte in a stored activation, record, index or journal still gave "complete": change one shard after a run, analyze | every committed capture is read again block by block; `test_changed_evidence_is_never_a_success` |
| F2 | T1 HIGH | IS7 | a launch could have named larger limits, which only a signature used to cover: a policy with other figures in a real workspace | `_policy_problems` derives the approved digests; `test_a_launch_cannot_name_other_limits` |
| F3 | T1 LOW | §13 run | after the references of two cases ran in one operation the second was requested again; the ledger refused it and the run stopped | completed cases are recognized; `test_the_complete_workflow` |
| F4 | T1 LOW | §13 analyze | real evidence would have been unreadable without passing the quotation again | the manifest's quotation is used |
| F5 | T2 MEDIUM | §11 | a history bound to its place could not be named in a commit before a rented machine existed | `--place`; `test_a_history_made_for_another_place_counts_only_there` |
| F6 | T3 ADVISORY | IS11 | whether a researcher's decision may ever close the gates `multi_metric_*` is not decided anywhere | kept closed; an owner decision, needed only for later phases |

## K. Corrected assertions

None. No existing test was changed, removed or skipped. Managed enrolment and signatures are still demanded by the accepted tests.

## L. Identities and workload

| Identity | |
|---|---|
| 13 accepted identities, among them the resource policy `6273352fff2f627326b43bb7e9214d8b4afc078df87f3fa1eb4ab2d689df29f1` | unchanged, computed again |
| 33 cases, 31 + 2; 580 tokens; 30 operations; 56 / 9,430, 128 / 21,276, 256 / 42,552 reference work | unchanged |
| 1,556 s, 389 cents, 943,851,177 bytes; metadata 171,101,353, 154,316,112, 25,630,993,274 | unchanged |
| implementation | another source; it has no commit yet, and `prepare` says so |

## M. Regression

On a frozen tree of 598 files; its raw digests are the same before the first and after the last test. Every test file ran in a process of its own.

| Profile | TV-1-P2.3 | Now | Not run |
|---|---|---|---|
| models | 3,457 passed | **3,588 passed, 0 failed** | the same optional module skipped, 21 network and browser tests deselected |
| core, twice | 1,341 passed, 1,432 skipped | 1,367 passed, 1,537 skipped, both times | 21 deselected |
| data, twice | 1,564 passed, 1,247 skipped | 1,590 passed, 1,352 skipped, both times | 21 deselected |

All 3,457 accepted test ids are there and pass. 131 are new: 26 governance tests, which run in every profile, and 105 that need a model library and are
the additional skips of the lightweight profiles. Collected and executed ids agree in both directions without a duplicate.

Departure from the instruction to run groups sequentially: up to three files ran at the same time, each in its own process and temporary directory, and a
further one started only with enough free memory.

Two runs of the suite went wrong because of its runner, not of the tested code. Nothing of them is counted, and their logs are kept.

1. The first run was stopped from outside for lack of memory after 61 files. It had also given temporary directories long names. 22 files failed, because
   paths reached 260 characters, the limit of this computer. That run was discarded as a whole and started again with short names
   (`evidence/discarded_long_paths/`).
2. In the second run two runners overlapped for a time, because one outlived its time limit. Two files that both had executed were voided and repeated in
   full; a lock now prevents it (`evidence/voided_overlap/`).

The limit of 260 characters also holds for real work on such a computer: workspace and output need short paths there.

## N. Readiness checklist

The 16 items of the managed list and the accounting history, classified for researcher-controlled execution. Full text with the managed list:
`docs/TV_1_OFFLINE_READINESS_PROPOSAL.md`.

| Step | Still open, in this order | Already closed or replaced |
|---|---|---|
| A offline | review of this increment; accounting history and its id; clean commit (the file `tatus --short` has to go or be ignored); approval of the criteria; decision about the storage boundary | metadata bound, operation limits, incident record: satisfied. Owner identity: managed only |
| B acquisition, separately authorized | model and tokenizer files; then file identities and prompt lengths by `prepare` | - |
| C provisioning, separately authorized | provider and price; sources of bill, time, notices and independent shutdown; machine and software; complete manifest | - |
| D experiment, separately authorized | the owner's authorization of experiment and cost; `run --execute` | signature: replaced by the launch |

Four circles ended: observation and approval; incident record and authorization; accounting id and commit; measurements that only the smoke can make.
No result of the smoke is a condition of it.

## O. Changed files

| File | Why |
|---|---|
| `contracts/execution_plan.py` | mode; launch and decision of a researcher |
| `authorization/researcher.py` (new), `verify.py`, `__init__.py` | second governance, same checks |
| `generation/authority.py` | an authority can stand on a workspace |
| `validation/technical/workflow.py` (new) | the three steps |
| `validation/technical/preflight.py` | inspection without authority |
| `validation/technical/execution.py`, `campaign_ledger.py`, `resources.py` | mode in document and campaign; one history; approved limits only |
| `validation/technical/qualification.py`, `reconciliation.py` | gates stay closed; both kinds of decision are kept and read |
| `validation/technical/proposal.py` | classification and checklist |
| `testing/tv_researcher_world.py` (new) | synthetic campaigns under a launch |
| `scripts/tv.py`, `configs/validation/tv_campaign_accounting.yaml` (new) | command; the anchor |
| three test modules (new) | 131 tests |
| `docs/` | this report, the quick start, `ARCHITECTURE.md`, `TESTING_STRATEGY.md`, `TV_TRACEABILITY.md`, readiness proposal, generated inventory |

## P. Limitations and Git state

- A launch does not prove who started it. The account that runs can edit the workspace, restore an older copy at the same place or change the sources. The
  design notices accidents and shortcuts; it does not resist its own user. Managed execution remains for that.
- The history must lie on storage that outlives the machine. If it is lost, real execution is refused until the owner reviews it.
- No source for a real provider exists, so bill, time, notices and shutdown are unknown to every real run. This blocks and was not worked around.
- `analyze` needs the tokenizer files, and it reads every stored activation; for a real TV-1 it will take correspondingly long.
- Everything was shown with random weights and a simulated provider. Validation levels 2-5 are unestablished, the hybrid reference is an unqualified
  candidate, scientific execution is NO-GO. TV-1-P4 has not started.

Git: read-only commands only. HEAD and index are as in section A; 11 files are modified and 8 new source, test and configuration files are untracked, beside
the documents. Nothing was downloaded, installed, enrolled, signed for production, rented or executed on a GPU. Disposable keys and workspaces lay in
temporary directories.
