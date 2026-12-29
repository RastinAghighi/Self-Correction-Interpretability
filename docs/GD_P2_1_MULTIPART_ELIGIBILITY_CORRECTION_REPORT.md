# GD-P2.1: multipart eligibility correction

Baseline `08a008e` on `activations`. Continues GD-P2, the first characterization of the acquired files. This report holds no text of a dataset.

> LOCAL EXISTING DATA / CPU ONLY. **The correction is implemented and tested. The empirical recharacterization is pending: it needs the researcher's commit (section 4).** The numbers in section 5 come from a diagnostic
> preview and are no characterization result. No semantic retrieval, global deduplication, release, pilot or generation. Scientific execution remains NO-GO.

## 1. Result

1. **The missed notations are found.** Seven of the eleven tested forms were missed before; all eleven are quarantined now. The reason stays `several_questions_in_one_task` and the disposition stays quarantined.
2. **Expected effect (diagnostic preview): 137,860 candidates become 127,504**, 10,356 fewer (7.51%). 10,345 are multipart, 11 are yes/no answers written as marks or Chinese words. 9,445 of them are in shard 1.
3. **Nothing becomes a candidate** in the preview, no earlier reason disappears, and every loss has a new reason.
4. **The real run is blocked by the approved gate**, which was not touched: genuine files are characterized only from a clean checkout at a commit.

## 2. What changed

| File | Change |
|---|---|
| `src/selfcorr/dedup/question_eligibility.py` | `_labelled_parts` beside the earlier pattern (either one is enough); marks and Chinese words for yes/no are unsupported answers; version `question-eligibility-v0.3` |
| `scripts/gd_candidate_audit.py` | the draw of 30 candidates (GD-D5) |
| `tests/unit/test_gd_p21_multipart.py` | 89 tests; no existing assertion was changed |
| `docs/` | roadmap (GD-D1 to GD-D8), provisioning guide, architecture, testing strategy, inventory |

Identities: characterization code `c93afa0c083bb516f370c5d24e05ea611bc8d6a0e5dbc6005f04846372040a60` before, `0bf8697077320e27c840f98681bbad70f8056530a7a18df5a4bcfba260cb0007` now. Unchanged: inventory, tokenizer, template,
profile configuration `24fb777e...`, sampling, normalization.

**The rule.** A label counts where a clause begins: `(1)`, `$(1)$`, `$(1) ...$`, `\((1)\)`, `\text{(1)}`, `(\text{I})`, full-width brackets, Roman (also the Unicode characters), letters, circled numbers. Labels must come in order,
first one, then two. They are parts of a task if the first part asks something, if two parts ask, or if all share the request before them ("Calculate: (1) ... (2) ..."). Labelled conditions state something and one
request follows, so they are kept. Several numbered problems of a contest set (`p1.`, `p2.`) count too. The rule reads a copy of the text and changes nothing. Multiple choice is still decided first, and exclusion outranks quarantine.

**Yes/no answers (GD-D3).** English words were refused already. A path existed: √ and × were read as expressions, and so were Chinese words such as those for "true" or "does not exist". A closed list of them is now refused as
`answer_format_unsupported`. These records stay in characterization and contamination screening.

## 3. Decisions

| Decision | State |
|---|---|
| GD-R1 | implemented |
| GD-R2 | prepared, waits for the commit |
| GD-R3 | tool implemented and rehearsed on the preview; the empirical tables wait for GD-R2 |
| GD-D1, D2, D4, D6, D7 | recorded in `docs/IMPLEMENTATION_ROADMAP.md` and section 0 of `docs/DATASET_PROVISIONING_GUIDE.md`; nothing built |
| GD-D3 | confirmed for English words, smallest correction for marks and Chinese words |
| GD-D5 | script and tests ready; the draw waits for GD-R2. The 90 existing worksheet rows are untouched |
| GD-D8 | preserved: no numerical policy, sampling rule, budget or annotation plan changed |

**Zero complete-task matches with LEMMA or HumanEval+ is never evidence of no leakage (GD-D4).** Their task identity has fields that the discovery sources lack. Protected screening uses the normalized text.

## 4. Pending: post-commit empirical recharacterization

`characterize` refuses genuine files unless Git reports a commit and no change. A copy without Git has no commit, a changed clone is dirty, and a commit in another clone would be a Git write and an invented identity. The researcher's
commit is therefore necessary. In PowerShell, in the repository:

```powershell
git add src/selfcorr/dedup/question_eligibility.py scripts/gd_candidate_audit.py tests/unit/test_gd_p21_multipart.py docs/GD_P2_1_MULTIPART_ELIGIBILITY_CORRECTION_REPORT.md docs/ARCHITECTURE.md docs/DATASET_PROVISIONING_GUIDE.md docs/IMPLEMENTATION_ROADMAP.md docs/TESTING_STRATEGY.md docs/REPOSITORY_INVENTORY.md
git commit -m "Correct multipart eligibility detection and add the candidate audit draw"
.\.venv\Scripts\python.exe C:\Dev\QMIND-Review-Archives\GD-P2.1\scripts\post_commit.py
```

The last command stays offline. It checks that the commit holds the reviewed rule, clones it locally, runs `python -m selfcorr dedup characterize --data-root C:\Dev\QMIND-Research-Data --out C:\Dev\QMIND-Characterization-P2.1`,
compares both characterizations record by record, draws the 30 candidates and confirms that the previous output is unchanged. After an interruption the same command continues. GD-P2 needed about 35 minutes, 1.1 GB of memory and
1.6 GB of disk; every block is computed again, because the rule is part of its key.

## 5. Diagnostic preview (no characterization)

The corrected text rules were applied to the local questions and the stored GD-P2 rows. Tokenizer, matching and task contexts were not computed again. It served to judge the rule.

| Source | Candidates | Quarantined | Pending | Excluded | Protected match | Multipart reason |
|---|---|---|---|---|---|---|
| NuminaMath | 137,860 -> 127,504 | 109,463 -> 122,723 | 19,229 -> 16,325 | 628,639 | 1,024 | 54,958 -> 78,246 |
| DeepScaleR | 0 | 2,912 -> 3,752 | 25,813 -> 24,973 | 626 | 10,957 | 1,738 -> 2,635 |
| DeepMath | 0 | 24,697 -> 24,698 | 70,168 -> 70,167 | 2,775 | 5,382 | 1,496 -> 1,497 |

| Collection | Candidates before | after | lost |
|---|---|---|---|
| cn_k12 | 71,656 | 61,558 | 10,098 (14.09%) |
| olympiads | 48,096 | 48,046 | 50 (0.10%) |
| aops_forum | 9,248 | 9,056 | 192 (2.08%) |
| cn_contest | 6,878 | 6,868 | 10 (0.15%) |
| amc_aime | 691 | 691 | 0 |
| inequalities | 686 | 681 | 5 (0.73%) |
| olympiads_ref | 427 | 427 | 0 |
| number_theory | 178 | 177 | 1 (0.56%) |

| Shard | Candidates before | after | lost |
|---|---|---|---|
| 0 | 63,316 | 62,421 | 895 |
| 1 | 66,802 | 57,357 | 9,445 |
| 2 | 7,742 | 7,726 | 16 |

* Other records that get the multipart reason: 7,975 already quarantined, 3,745 pending (now quarantined), 2,116 excluded, 5 protected matches.
* The broad pattern of GD-P2 found 10,044 candidates. The close totals are no confirmation: the rule leaves out labelled conditions that the pattern counted, and finds circled numbers, `\((1)\)` and problem sets that it missed.
* Answer formats and prompt lengths of the candidates are in the evidence. Longer prompts lose more: 834 of 1,950 candidates with 257 to 512 tokens.

**Private inspection.** Read by Claude, not by a person; purposive samples, 15 of each 30 from shard 1. No error rate follows.

| Class | 30 newly flagged | 30 retained with labels |
|---|---|---|
| Clear multipart question | 30 | 3 |
| Single question with several conditions or statements | 0 | 22 |
| Mathematical notation or equation reference | 0 | 2 |
| Ambiguous | 0 | 2 |
| Other | 0 | 1 |

## 6. Tests and review

| Check | Result |
|---|---|
| Missed forms on the unchanged code | 7 of 11 missed; with the correction none |
| New tests | 89 passed. Without `_labelled_parts` the new forms are missed again; an interrupted run equals a clean one; a changed rule leaves no reusable block |
| Focused regression: eligibility, characterization, acquisition, sampling, profile, retrieval, deduplication, data, contracts, provenance, gates, generation | 740 passed, 0 failed |
| Repository hygiene (inventory, invariants, release scan) | 40 passed |
| Comparison tool | notices a planted change of a token count and a planted admission |
| Full regression | not run; no shared contract, configuration or schema changed |

One order of test files fails: with `test_gd_p1_acquisition.py` *before* `test_gd_i1_profile.py` in one process, the profile tests end in setup errors, because the first file patches `HubSource` while another module imports it. The
usual order is not affected, the same tests pass, and the cause is older than this change (T4).

One fresh reviewer read the change without writing. Findings:

| Finding | Class | State |
|---|---|---|
| `\((1)\)` and its doubly escaped form were missed, more than 300 candidates | T1, high | corrected |
| Chinese yes/no words were candidates | T1/T2, medium | corrected with a closed list |
| `(\text{I})` was missed | T1, low | corrected |
| An unreviewed worksheet could hide an earlier review; unusual line separators; leftover blocks; an interruption between two files; output inside the characterization | T1/T4, low | corrected, tested except for the line separators |
| Labels without an opening bracket (`a)`, `Ⅰ.`) in the middle of a line | T2, low | open, about 30 candidates |
| `Determine all n: (1) ... (2) ...` with conditions, or a system of equations, may be quarantined | T4 | accepted: conservative |

## 7. Limits and open points

* The rule reads form and not meaning. It misses tasks whose second question has no label or no recognizable request, and "find a such that: (1) ... (2) ..." can mean one task or two. The earlier pattern still quarantines some
  single tasks with labelled conditions; it was kept so that nothing is weakened.
* About 18 candidates have other Chinese words as answers (names, units, "sufficient but not necessary"). English words are refused there. *For the researcher:* should Chinese words be refused too?
* *For the researcher:* should labels without an opening bracket count?
* The candidates stay preliminary: exact and normalized text only, no semantic screening, and references nobody has verified.
