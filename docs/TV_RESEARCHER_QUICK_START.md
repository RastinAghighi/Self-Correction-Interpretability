# Researcher Quick Start: technical validation

For the researcher who starts and supervises TV-1 personally. **Today nothing real can be started, and no command here acquires, rents or pays
for anything.** Background: `docs/TV_1_P3_RESEARCHER_CONTROLLED_EXECUTION_REPORT.md`.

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

It works without a model, a GPU or a workspace. `missing` lists what the manifest still needs, `against a start at this moment` lists what the
computer and the provider do not offer. Nothing is authorized by preparing.

## 2. Close the open items, in this order

| Step | You need | Command or act |
|---|---|---|
| A1 | the review of the code | - |
| A2 | one accounting history | `tv.py init-accounting --workspace DIR --researcher NAME [--place PATH]`; write the printed id into `configs/validation/tv_campaign_accounting.yaml` |
| A3 | a clean commit | commit; no other file may be left, also no untracked one (`tatus --short` counts) |
| A4 | your approval of the frozen criteria, before the first observation | `tv.py approve-criteria --phase TV-1 --workspace DIR --explanation ... --report ...` |
| A5 | your decision about a standard storage boundary | `--no-standard-storage-boundary` with every later command, if none applies |
| B | **separately authorized:** the pinned model and tokenizer files | `prepare ... --model-dir DIR --tokenizer-dir DIR` |
| C | **separately authorized:** provider, price, safeguards, machine | a quotation file (`--quote`), sources for bill, time, notices and an independent shutdown; then `prepare ... --inspect-machine` on that machine |

`--place` is the path at which the workspace will lie on the executing machine. It counts there and nowhere else. Keep it on storage that outlives
the machine: a lost history is refused and never started again.
On Windows keep workspace and output paths short (paths end at 260 characters unless long paths are enabled).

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

`tv.py withdraw` ends a launch or a decision; a decision can also replace earlier ones with `--supersedes`.

## 5. Try it without anything real

`python scripts/tv.py demonstrate --out NEW_DIR` (about 90 s): random weights, a simulated provider and four outcomes.

## Still not authorized

Acquisition, provisioning, spending, any pretrained execution, any scientific collection. A later phase needs its own preparation.
