# MinHash candidate retrieval: DataTrove vs native (controlled evaluation)

Reproduce with `selfcorr dedup evaluate-retrieval --json`. `tests/unit/test_dedup.py` pins the numbers below.

**Scope.** These results cover 20 hand-written mathematical pairs (11 duplicates, 9 non-duplicates, 32 distinct
texts retrieved as one corpus). They show qualitative behaviour only. They are **not** full-scale precision or
recall, which has not been measured. Retrieval proposes pairs for the equivalence judge and is not evidence of
equivalence.

**Configurations** (`configs/dedup/global.yaml`):

- **DataTrove 0.10.1:** the official `MinhashDedupSignature` and `MinhashDedupBuckets` steps.
  - Word/symbol 3-grams; 14 buckets × 8 hashes; seed 1; sha1 hashing at 64-bit precision.
  - Math-safe normalization: DataTrove's defaults map every number to `0` and delete `+ - = ^ ( )`, so they are
    off. Also off: diacritic normalization.
  - A math-symbol tokenizer replaces DataTrove's spaCy English tokenizer.
- **Native:** character 5-gram shingles; 128 permutations in 32 bands × 4; candidates kept at estimated
  Jaccard ≥ 0.75. Text is lowercased and whitespace-collapsed first.

| Backend | Precision | Recall | TP | FP | FN | TN | Pairs retrieved between unrelated cases |
|---|---|---|---|---|---|---|---|
| DataTrove | 0.538 | 0.636 | 7 | 6 | 4 | 3 | 5 |
| Native | 0.417 | 0.455 | 5 | 7 | 6 | 2 | 4 |

"Positive" means the pair was retrieved as a candidate.

| Case | Label | DataTrove (bucket fraction) | Native (est. Jaccard) |
|---|---|---|---|
| whitespace/case | dup | yes (1.00) | yes (1.00) |
| LaTeX spacing `x^2 + 5x` / `x^2+5x` | dup | yes (1.00) | **no** |
| `\frac` / `\dfrac` | dup | **no** | yes (0.82) |
| added "Solve the following math problem." | dup | yes (0.21) | **no** |
| added "Express your answer as a common fraction." | dup | yes (0.07) | **no** |
| punctuation | dup | yes (1.00) | yes (0.99) |
| sentence order swapped | dup | yes (0.21) | yes (0.95) |
| `×` / `\times` | dup | no | no |
| variable renamed (f(x) / g(t)) | dup | no | no |
| paraphrase | dup | no | no |
| short exact (case only) | dup | yes (1.00) | yes (1.00) |
| one number changed (12 → 13 m) | different | yes (0.36) | yes (0.93) |
| operator changed (+5x → −5x) | different | yes (0.14) | yes (0.85) |
| target changed (area → perimeter) | different | yes (0.07) | yes (0.77) |
| condition added | different | yes (0.14) | yes (0.93) |
| exponent changed (x² → x³) | different | **no** | yes (0.88) |
| dice sum 8 → 9 | different | yes (0.29) | yes (0.96) |
| time changed | different | yes (0.43) | yes (0.91) |
| short template (5+7 / 9+3) | different | no | no |
| shared boilerplate, different problem | different | no | no |

**Disagreements** (5 of 20): LaTeX spacing, the two boilerplate additions and the exponent change (DataTrove better);
`\dfrac` (native better).

**Conclusions and limitations**

- Neither backend can separate a problem from a copy with one changed number, operator, condition or target. Both
  retrieve such pairs, often with high scores. This is why every MinHash candidate goes to the equivalence judge:
  `verification.minhash_auto_accept: null`, and a final release requires it.
- Neither backend finds paraphrases, renamed variables or Unicode/LaTeX operator variants. Those need the semantic
  stage, which these numbers do not cover.
- DataTrove's word n-grams give no shingles for texts shorter than `n_grams` tokens. Such texts are never retrieved:
  only the exact stage catches them.
- DataTrove's `.dups` output links only consecutive equal signatures in a bucket. `selfcorr.dedup.minhash` expands
  each colliding group to all pairs (capped at 200 members), so a dissimilar member cannot hide duplicates behind it.
- The scores are not comparable: DataTrove reports the fraction of colliding buckets, native the estimated Jaccard.
- DataTrove is the default backend (original research plan; better on this set). Native stays available for
  comparison (`minhash.backend: native`).
