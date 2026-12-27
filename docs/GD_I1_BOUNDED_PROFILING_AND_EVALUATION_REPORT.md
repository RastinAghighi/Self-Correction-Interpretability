# GD-I1: bounded deduplication profiling and evaluation

Offline and synthetic only. Baseline: the accepted TV-1-P4.1 working tree on commit `388ca55b3c95e469256e891295adcccd7cfa609a`.

**Result.** `selfcorr dedup` can now profile a small population from prepared files to a report, evaluate a challenge set, and
demonstrate both with one command. Every record in this evidence was generated for the tests, and every embedding and verdict is scripted.
The numbers show that the workflow counts and blocks correctly. They say nothing about real datasets, BGE-M3 or a real verifier.

## 1. Baseline

| Check | Result |
|---|---|
| Accepted P4.1 archive, SHA-256 | `ee8b47365a508c4c409d227aed3648378ac9a26ae75c725827b4cdbb9ba49ed3`, as recorded |
| Working tree before the first change | 618 files, byte-identical to the P4.1 snapshot |
| Historical row counts in the repository | 103,022 + 896,215 + 40,308 = 1,039,545 discovery rows; 102,927 protected rows |

The row counts are historical. They are not current, unique or eligible counts.

## 2. Infrastructure reused and changed

| Need | Before GD-I1 | GD-I1 |
|---|---|---|
| Prepared records, manifests, checksums | exists | reused |
| Task context and identity (D-177) | exists | reused; image placeholders now count as missing context (`task-context-v2`) |
| MinHash (DataTrove, native) | exists; a group cap dropped pairs without a report | reused; the cap is now reported |
| Relationship contract, verifier fingerprint, verdict cache | exists | reused; a checksum for each stored verdict and an escalation step are added |
| Canonical questions, leakage groups, protected precedence | `master_pool.build_master_pool` | reused unchanged as the only grouping code |
| Readiness gates | exists | reused unchanged; no new gate and no new authorization |
| Eligibility with every reason, sampling design, retrieval grid, challenge sets, exact bounds, projections | missing | new modules below |

New modules in `src/selfcorr/dedup/`: `question_eligibility`, `sampling`, `retrieval_profile`, `challenge`, `statistics`, `projection`
and `profile`, which connects them. The synthetic population is `src/selfcorr/testing/profile_world.py`. The planned real profile is
`configs/dedup/profile_v0.yaml`, a draft that can only be printed. `dedup/engine.py` gained three shared functions, which replaced
private code with the same behavior, and an option to narrow the discovery sources.

## 3. Provisional inventory

| Tier | Sources |
|---|---|
| Core | DeepMath-103K, NuminaMath-1.5 |
| Conditional third | DeepScaleR-Difficulty |
| First expansion candidate | Big-Math-RL-Verified |
| Deferred | s1 Full59K, OpenMathReasoning |
| Outside Version 0 | MathScaleQA-2M |
| Separate investigation | Reasoning Gym |
| Outside discovery admission | PRM800K, ProcessBench, ReasoningFlow, SPARE, GenPRM, ThinkPRM |
| Protected | Omni-MATH, GSM8K, MATH-500, MathArena, LEMMA, HumanEval+ |

Selection admits nothing. Admission still needs a verified revision, licence, schema, provenance, task context and protection for each
source. Admission states and protected precedence are unchanged.

## 4. Eligibility and exclusion

Each record keeps every reason that applies, and one disposition: eligible, excluded, quarantined or pending. Three questions stay
separate: does it take part in deduplication, may it be generated from, and may it enter the pilot (closed). An excluded question still
takes part in duplicate and leakage detection.

- **DeepMath and DeepScaleR:** origin and reference reliability are recorded as unresolved, because neither source publishes a field for them. Under these
  rules **every question of these two sources stays pending** until the researcher decides (section 14).
- **NuminaMath:** `synthetic`, `problem_is_valid` and `solution_is_valid` must be affirmative.
- `solved_percentage` is kept without assuming its direction. R1 solutions are never part of an input.
- Wording is never rewritten and prompts are never cut. The scripted tokenizer proves no real token budget; the reports say `unverified`.
- Subject-model outcomes, reasoning length and self-correction have no field in the assessment.

## 5. Sampling and nesting

The draft plans 2,000 records per source for characterization, nested indexes of 10,000, 50,000 and 200,000, and 1,000 queries per source.
Draws are ordered by a seeded hash of the record identity, so neither input order nor a restart changes them. A short source is reported as
short; nothing is substituted or drawn twice. Every row carries its inclusion probability and weight. An index is the first part of the next larger
one, which is checked again from the stored files before a profile counts as complete.

Indexes are drawn from the pooled population, so sources appear in proportion to their size. With the historical counts, NuminaMath would
be about 86 % of each index. That is a choice to confirm (section 14).

## 6. Retrieval grid and challenge sets

All 24 combinations of top-k and threshold are read from one ranked search. A direct calculation from the stored vectors gives the same
counts for every cell. Three searches stay separate: discovery to discovery, discovery to protected, protected to discovery. Reported for each: saturation,
omitted neighbors, channel overlap, what each channel finds alone, and questions that were too long to embed.

A question whose search was cut off cannot be used. If a *protected* question could not be searched, every discovery question is blocked,
because any of them could overlap with it.

The miniature challenge set has 35 pairs in 32 families: 14 development and 21 acceptance. The planned set has 2,000 pairs; the report states how
many are missing in each category. Related families in both partitions are refused by comparing wording. This finds copies and light
variants. It cannot prove that two families are unrelated, so real families need human review.

## 7. Relationships and grouping

Only an identical complete task gives identity. Everything else needs a verdict on both dimensions. Uncertain, malformed, one-sided and
contradictory answers go to the second verifier; if it does not settle them, both questions wait for review. Two verifiers that contradict each other
on a definite dimension stay unresolved. Pairs inside the protected data are kept as deferred and never called distinct (D-182).

Groups are never split. One blocked member blocks its whole group (D-184). The canonical wording is an original wording; members without
artificial reasoning instructions come first, and a seed decides among equals.

## 8. Statistics and independent checks

Exact one-sided 95 % bounds are computed without a new dependency. Checked against `0.05 ** (1/n)` and against the smallest samples:

| Lower bound | 95 % | 98 % | 99 % | 99.5 % | 99.9 % |
|---|---|---|---|---|---|
| Independent successes needed, no miss | 59 | 149 | 299 | 598 | 2,995 |

Variants of one family count as one trial for a bound. Weighted samples get no binomial bound. Each bound stands alone; no joint confidence is claimed.
`qualified` is always false: a figure can meet a target, but only a person can qualify a method. Recall is never derived from retrieved
pairs alone. An audit sample of retrieved pairs is drawn with known probabilities and left without labels.

## 9. Resources

Each number carries a unit and one of four bases: measured, estimated, hypothetical or unknown. A missing price stays unknown and is not
treated as zero. `P = N * d / 2` is checked on the consolidated graph. The draft configuration has no scenario, because no price, throughput or
density is known. There is no spending cutoff, no signature and no purchasing. The TV financial policy is unchanged.

## 10. Demonstration

`selfcorr dedup demonstrate` runs seven separate processes that share only files. The profile is computed once with a stop after verification and once in
one piece; both give the same result digest.

| Measured on the synthetic population | Value |
|---|---|
| Discovery records | 185: 126 eligible, 11 excluded, 9 quarantined, 39 pending |
| Records that take part, with protected ones | 200 in 195 identity classes |
| Pairs from all channels, before and after consolidation | 9,789 and 7,498 |
| Pairs that need a verdict | 7,497, of which 255 cross into protected data |
| Verdicts | 7,491 by the first verifier, 1 by the second, 3 unresolved, 2 blocked for missing context |
| Canonical questions and leakage groups | 187 and 184 |
| Usable in this synthetic population | 9 |
| Discovery queries over capacity at top-k 100 | 125, with 3,000 neighbors omitted and reported |
| Protected neighbors a joint search would lose (threshold 0.90) | 250 of 257 |
| Silent truncation, silent acceptance of unresolved pairs | 0 and 0 |

Only 9 questions are usable by design: 125 near-identical records were planted to overflow every top-k.

Six wrong or missing verdicts were planted in the challenge set and all six are listed as errors. On the development part, equivalence precision is 3 of 4
with a lower bound of 0.25. The set is far too small to support any target.

## 11. Adversarial review

I reviewed my own work; no second reviewer was used.

| # | Finding | Class, severity | Requirement | State |
|---|---|---|---|---|
| 1 | Image placeholders counted as complete context, so two different pictures could become one question | T1 high | D-177 | corrected |
| 2 | The MinHash group cap dropped pairs without a report, also in the existing engine | T1 high | no unreported omission | corrected; the engine reports it, the profile also blocks |
| 3 | A protected question too long to search blocked nothing | T1 high | protected precedence | corrected |
| 4 | The second verifier could overrule a definite first verdict, and the first was lost | T1 high | D-169 | corrected |
| 5 | The frozen acceptance identity did not include the deduplication configuration | T1 high | frozen acceptance | corrected |
| 6 | A changed configuration left an old digest in the provenance of the groups | T1 medium | stale evidence | corrected |
| 7 | "3 or 4" was accepted as an expression | T1 medium | ambiguous answers | corrected |
| 8 | A standard error of 0 was reported when each sampled stratum was all or nothing | T1 medium | uncertainty | corrected; now "not estimated" |
| 9 | Questions too long to embed were missing from the sampled tables | T1 medium | long inputs | corrected |
| 10 | Small strata were sampled above their proportion | T1 low | sample allocation | corrected |
| 11 | Two tests passed although the behavior was removed: masked comparison of short questions, preference for natural wording | T1 low | defect detection | tests strengthened |
| 12 | The brief does not say how a definite answer on an ambiguous pair counts | T2 | precision | counted as wrong |
| 13 | The brief does not say what a cut-off search means for use | T2 | no silent omission | the question is blocked |
| 14 | Index composition, unresolved origins, token budget and others | T3 | section 14 | open |
| 15 | Mathematical normalization as another channel | T4 | optional | deferred |

36 defects were planted one at a time in private copies of the source. 34 were noticed at once. The two others led to finding 11 and are noticed now.

**Known limits.** The rules for hints, reasoning instructions, several questions in one task and proof tasks are text patterns and were
never measured on real data. The scripted verifier sees both texts in full; a real one has its own input limit. The exhaustive search is a
reference for at most 5,000 questions.

## 12. Regression and identities

Run one after the other on a frozen tree of 631 files. The digest was the same before and after; only this section was written later.

| Environment | Passed | Accepted in P4.1 | New | Failed | Changed accepted results |
|---|---|---|---|---|---|
| models, once | 4,064 | 3,920 | 144 | 0 | 0 |
| core, twice alike | 1,548 | 1,462 | 86 | 0 | 0 |
| data, twice alike | 1,829 | 1,685 | 144 | 0 | 0 |

- 21 network tests stay deselected and one optional module (`reasoning_gym`) stays skipped, as in P4.1. In core, the retrieval and end-to-end files of GD-I1 are
  skipped because numpy is absent there.
- **One interruption:** after 32 files of the models suite the host application stopped the run because system memory was low. No test had failed. The file in
  progress (`test_tv_p21_oracle.py`) was run again from its start, and no finished file was repeated.
- All 13 accepted TV identities and the accepted workload figures are identical. The accounting tests of P4.1 pass unchanged. No TV source was
  touched, so the BF16 investigations and the unqualified state of the hybrid reference stand as they were.

## 13. Changed assertions

No accepted test file was changed. The new tests are in three new files.

## 14. What remains

**Decisions the researcher has to make before a real profile**

1. *Origin and reference basis of DeepMath and DeepScaleR.* Without a decision, all their questions stay pending and Version 0 has one usable source.
2. *Index composition.* Proportional to source size (now), or a fixed share for each source.
3. *Prompt budget and tokenizer* for discovery questions.
4. *Answer formats:* which of tuples, sets and intervals to validate, and how.
5. *Long protected questions:* a longer embedding input, or another complete search. Otherwise one such question blocks all.
6. *Inference for related variants and several metrics together*, before targets can become qualification criteria.

**Real measurements, each after its own approval:** admission checks for each source, characterization, neighborhood growth over the three indexes, a human-labelled challenge set,
retrieval and verifier quality, throughput and prices, a labelled audit sample.

**GD-I2:** the production GPU search, the full verification queue, grouping at scale, database integrity, release construction and publication.

### Traceability by family

The wording of the 182 numbered conditions is not in the repository. This table follows the families of the approved brief and does not
guess single numbers. Tests are in `test_gd_i1_core.py` (C), `test_gd_i1_retrieval.py` (R) and `test_gd_i1_profile.py` (E).

| Family | Verified offline in GD-I1 | Reused | Future measurement | GD-I2 | Open decision |
|---|---|---|---|---|---|
| GD1-GD14 inventory and methodology | tiers, targets and draft status (C: draft design); drafts refused (E: `test_w_*`) | registry, admission states | current sizes, revisions, licences | global execution | - |
| DS1-DS18 source scope | rules for each source, protected sources refused as discovery (C); original memberships kept (E: `test_b_*`) | adapters | schema and provenance of real revisions | expansion sources | 1 |
| QE1-QE26 eligibility and references | every reason, no inflated totals (C; E: `test_h_*`, `test_i_*`); conflicts quarantined (E: `test_g_*`) | Math-Verify, answer sentinels, reference claims | error rate of the text rules, real token lengths | assessment at scale | 1, 3, 4 |
| RV1-RV28 retrieval and verification | grid, ties, boundaries, caps (R; E: `test_o_*`, `test_p_*`); protected search (E: `test_e_*`); no silent independence (E: `test_l_*`) | MinHash, relationship contract, cache | recall of BGE-M3 and MinHash, verifier quality | GPU search, verification queue | 5 |
| CG1-CG30 grouping and release | components, group restriction, bridges, wording (E: `test_d_*`, `test_j_*`); agreement with the engine (E: `test_the_profile_agrees_*`) | `build_master_pool`, diagnostics, release validator | real group sizes | grouping at scale, release | - |
| EP1-EP36 profiling and statistics | nesting, weights, bounds, frozen acceptance (C; E: `test_m_*`, `test_n_*`, `test_q_*`, `test_r_*`) | - | all real estimates, human labels | - | 2, 6 |
| GI1-GI30 implementation | one command, restart, damage, stale evidence, no gate opened (E: `test_s*`, `test_t_*`, `test_u_*`, `test_v_*`, `test_w_*`) | readiness, locks, disk check | real throughput and memory | production workflow | - |

D-133..D-144, D-168..D-186, D-247, D-326, D-328, D-329 and the rules of M6 to M8 are unchanged. No decision was added to the register.

## 15. Commands

In an environment with the extras `data`, `verify` and `dedup`, from the repository root. The directory must be new or empty and outside the repository.

```
python -m selfcorr dedup demonstrate --out <new directory>     # the complete demonstration, about one minute
python -m selfcorr dedup profile --plan                        # the planned real profile in numbers; reads no data
python -m pytest -q tests/unit/test_gd_i1_core.py tests/unit/test_gd_i1_retrieval.py tests/end_to_end/test_gd_i1_profile.py
```

`summary.json` in that directory holds the main figures, `profile/report.json` the whole profile, `evaluation/` both evaluations. The single steps
are `dedup profile` (with `--resume` and `--stop-after`) and `dedup evaluate`. Both accept only synthetic inputs and scripted backends.
