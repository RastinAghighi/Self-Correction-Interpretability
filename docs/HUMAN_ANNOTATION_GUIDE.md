# Human Annotation Operator Guide (Stage 5C)

Canonical format: the backend-independent JSON task/response records (`HumanTask` → `HumanResponse` →
`HumanAnnotationSubmission`). The offline browser page is a convenience editor for that format. Label Studio
remains an optional span editor (D-117, D-121).

Rubric: `docs/rubrics/rubric-dev-v2.md` (development rubric, not human-validated). Decisions: D-115, D-116, D-121,
D-122.

## 1. Roles and rules

- Participants are pseudonymous (`P01` …). Names never enter records.
- **Independent annotation:** each participant opens only their own page. It contains the problem, the complete
  trace as numbered segments and any permitted reference. It never shows:
  - judge output or screening signals;
  - sampling purpose;
  - other annotators' answers;
  - trace ids;
  - intervention metadata.
- Text inserted by an intervention stays in the trace, because the reasoning text is preserved exactly. Complete
  condition blinding is therefore **not** claimed when the intervention is visible in the text.
- Submissions are append-only. A second submission for the same assignment is refused.
- Adjudication pages exist only after every assigned participant has submitted.

## 2. Workflow

```text
# 1. Operator: write each participant's page (one self-contained HTML file; no network, no install)
python scripts/annotation_tool.py render --plan plan.json --traces traces.jsonl --problems problems.jsonl \
    --participant P01 --out P01.html          # external items: add --external external.jsonl

# 2. Participant: open P01.html in a browser and work through the queue
#    - create an event, choose its kind (and commitment for validity events)
#    - select text inside ONE numbered segment, click "Add quote from selection"; repeat for noncontiguous quotes
#    - optionally "use as onset" (earliest plausible onset) or "mark confirming" (confirmation quote)
#    - add relations (source, relation, target); tick "annotator uncertain" where unsure; or abstain with a reason
#    - the Validation panel checks the contract rules live; "Export response" is disabled while errors remain
#    - "Save draft" keeps work in this browser; "Download draft" / "Load draft" move it between machines
#    - "Export response" downloads response_<task>.json (send it to the operator)

# 3. Operator: validate against the full contracts and store (refuses invalid or duplicate submissions)
python scripts/annotation_tool.py import --plan plan.json --traces traces.jsonl --response response_X.json \
    --store human_store/                       # --namespace scientific only from a clean committed checkout

# 3b. Operator: see which items are complete (item ids are shown to operators only)
python scripts/annotation_tool.py status --plan plan.json --store human_store/

# 4. Operator: once every assigned participant has submitted, write the adjudication page
python scripts/annotation_tool.py adjudicate --plan plan.json --traces traces.jsonl --problems problems.jsonl \
    --item <trace or external id> --store human_store/ --adjudicator P03 --out adj.html
#    The adjudicator records a decision, comment and mathematical justification per disagreement (or leaves it
#    unresolved) and exports adjudication_<item>.json. Import it (validated, append-only):
python scripts/annotation_tool.py import-adjudication --plan plan.json --traces traces.jsonl \
    --adjudication adjudication_X.json --store human_store/
#    Originals are never modified; unresolved items keep no definitive label.
```

## 3. Testing the interface

Three levels of evidence are kept apart:

| Level | What it shows | How |
|---|---|---|
| Automated logic tests | rendering, blindness, script-safe embedding, `node --check`, validation and quote-selection logic under Node, import/store/adjudication round trips | offline suite (`tests/unit/test_webtool.py`, `test_annotation_operator.py`) |
| Scripted headless-browser check | the real page runs in Chrome/Edge: scripted selections, clicks, edits, relations, abstention, draft save **and resume after relaunch**, export; the exported files pass the canonical importers; adjudication page likewise | `python scripts/annotation_tool_headless_check.py` or `pytest -m browser` (local Chrome/Edge, nothing installed) |
| Manual browser test and human usability | whether a person can actually work with it, on long traces, efficiently | the checklist below, then the first calibration round |

Only the third establishes usability. Record it in `configs/annotation/validation_status.yaml`
(`annotation_tool_browser_usability`) with a dated reference to the written result.

### Demonstration assignment (synthetic)

`python scripts/make_annotation_demo.py` writes `artifacts/demo/annotation_tool/` (git-ignored):
- `P01.html` and `P02.html`;
- plan, traces, problems and external records;
- pre-made synthetic P02 responses;
- `queue_order.json` (which case each task is);
- a `README.txt` with the PowerShell commands.

The seven items are:
1. a directly correct trace;
2. an original error with a propagated error;
3. a successful self-correction with noncontiguous evidence;
4. a failed correction;
5. a harmful revision;
6. several linked events (suspicion, recognition, repair, then a new error);
7. an external ProcessBench-format record without token coordinates.

### Manual checklist (about 30 minutes, as participant P01)

1. **Evidence selection:** select a phrase inside one segment, then "Add quote from selection". It is highlighted
   and listed. A selection spanning two segments is refused. A repeated phrase records its occurrence number.
2. **Event creation and editing:** create events, change their kind, and set the commitment for validity events.
   Delete an event: its relations disappear too.
3. **Multiple evidence spans:** in the self-correction trace, give the original error two quotes in different
   segments (`13 × 3 = 36` and `not 36`). Use "use as onset" and "mark confirming" at least once.
4. **Relationships:** link `propagated_error --depends_on--> original_error`, `recognizes`, `attempts_repair`,
   `outcome_of` and `realized_by`. An impossible link (e.g. `recognizes` from an error) is reported.
5. **Uncertainty and abstention:**
   - tick "annotator uncertain" on one event;
   - use `uncertain_validity` or an `uncertain` outcome once;
   - abstain on one task: a reason is required.
6. **Draft saving and resumption:**
   - save a draft, close the tab, reopen the file and confirm the work is there;
   - download the draft, clear site data, load the draft file and confirm it is restored.
7. **Response export:** "Export response" stays disabled while the Validation panel lists errors. Export each
   task.
8. **Response import and validation:** import the files with `annotation_tool.py import` (`README.txt`).
   - A valid file prints a submission id.
   - Edit an exported file by hand (change a quote) and import it again: it must be refused with a contract
     error.
   - Importing the same assignment twice must be refused.
9. **Independent annotation and adjudication:**
   - run `adjudicate` for an item before P02's response is imported: it must be refused;
   - import the P02 responses and use `status` to find items ready for adjudication;
   - open the adjudication page: both submissions and the detected disagreements are shown, and every decision
     except "unresolved" needs a justification;
   - export the file and import it with `import-adjudication`.
10. **Notes:** record the time per trace and any usability problems as calibration feedback
    (`CalibrationRound.feedback`, category `interface`).

**Human usability** (can researchers annotate long traces efficiently and consistently?) is measured in the first
calibration round. None of the above establishes it.

### Token alignment on import

Without `--tokenizer-dir`, natural traces are imported with character-level evidence only (token alignment
`not_attempted`). Human references for evaluation do not need tokens, but token-level metrics and probe-label
comparisons do. To align on import, pass `--tokenizer-dir <local pinned tokenizer files>` (needs the `models`
extra; the default model is `deepseek_r1_distill_llama_8b`).

## 4. Label Studio reassessment

The Stage 5B bridge (`annotation/human/label_studio.py`) still works for teams that prefer Label Studio.
Limitations of the Community edition:
- no task overlap or assignment;
- no hiding of other annotators' work;
- contiguous regions only;
- region-less outcomes must be typed into text boxes;
- 60 Python dependencies, so it needs a separate environment.

It is not needed for the workflow above. It was not installed, and the bridge has not been validated against a
running instance.

## 5. Records produced

| Step | Record | Notes |
|---|---|---|
| plan | `assignment_plan` | assignment counts and unique items per purpose |
| submission | `human_annotation_submission` | `trace_annotation` (natural/intervention) or `semantic_annotation` (external, char-only) |
| adjudication | `annotation_adjudication` | disagreements, resolutions with justification, new adjudicated annotation |
| calibration | `calibration_round` | agreement, disagreement counts, feedback, rubric change proposals |
