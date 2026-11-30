# Stage 5A Upstream Source and Licence Audit (annotation)

Audited **2026-11-29**. Revisions and licences come from the public GitHub API (`/repos`, `/commits/HEAD`, `/license`) and raw files at the pinned commits. Files were read only and nothing was executed. Paper pages were fetched once.
**No upstream code, prompt text or data was copied or vendored**, so there are no modifications to record. The project licence (D-030) is still OPEN.

## Repositories

| Resource | Pinned revision (HEAD, date) | Licence | Relevant content inspected | Reuse decision |
|---|---|---|---|---|
| [QwenLM/ProcessBench](https://github.com/QwenLM/ProcessBench) | `e8024636bcabdf8bd514440551b531d3f90dd18b` (2025-05-20) | **None declared** (no LICENSE file; the API reports no licence) | `code/run_eval.py` (steps wrapped as `<paragraph_i>` tags, judge returns the earliest error index in `\boxed{}`, `-1` = none); `code/templates/critique_template.txt` | Design reference only: numbered, tagged segment view. The label scheme (first error only) is narrower than ours. Not vendored: unlicensed. |
| [TaeminYeom/Tagged_Span_Annotation](https://github.com/TaeminYeom/Tagged_Span_Annotation) | `5cf53da388233ea97dd17283069a9609322f6bff` (2025-11-25) | **None declared** | `inference/TSA.py` (inline `<vN>…</vN>` tags), with ablations returning text spans (`GEMBA.py`) and character indices (`Direct-index.py`); `scripts/extract_from_tsv.py`, `scripts/evaluate.py` | Design reference only. It supports having judges *quote/tag* evidence rather than emit indices, which is what we chose. Inline tagging is not used because it would make the judge rewrite the trace text. Not vendored: unlicensed. |
| [jinulee-v/reasoningflow](https://github.com/jinulee-v/reasoningflow) | `4087f15ec1078a80b8fdc33a49200b2ef6b9f433` (2026-10-17) | **None declared** | `parser/prompts/1_node_segmentation_prompt.txt` (LLM "reasoning unit" segmentation, sentence-level with role-based splits); `2_node_classification_prompt.txt`; `4_edge_prompt.txt`; `parser/llm_labeler.py` (`fuzzy_find`, `optimal_alignment`: greedy exact match plus DP alignment of LLM sentences back to the source text) | Design reference only. Our segmentation is deterministic and needs no back-alignment. The edge-typed graph informed our many-to-many relations. Not vendored: unlicensed. |
| [openai/prm800k](https://github.com/openai/prm800k) | `7ecc794703b2877f63226f2477a49b34f9b25163` (2023-06-01) | **MIT** (LICENSE file) | `README.md` data format: per-step completions rated −1/0/+1 plus a `flagged` field; phase 2 labels only up to the first mistake; `grading/` answer normalization | Format recorded for the Stage 5B adapter. Grading code is not needed (Math-Verify, D-031). Nothing copied. |
| [UKPLab/aaai2026-spare-prm](https://github.com/UKPLab/aaai2026-spare-prm) | `d1076e02de3a326bca2a2c3dc92c8821c078175b` (2026-03-31) | **Apache-2.0** (LICENSE, NOTICE) | `spare-prm/data/rm_utils.py` (step-tag insertion ` ки\n`, step-label targets from `student_step` and `label` grades); `prompting/structured/*` | Compatible licence, but nothing Stage 5A needs: its utilities prepare PRM training targets, not evidence localization. Reuse can be reconsidered for the Stage 5B adapter, with NOTICE retention. |

## Papers

| Paper | Reachable | Findings relevant to Stage 5A |
|---|---|---|
| *Beyond the First Error: Process Reward Models for Reflective Mathematical Reasoning*, Findings of EMNLP 2025 ([aclanthology 2025.findings-emnlp.253](https://aclanthology.org/2025.findings-emnlp.253/)) | Landing page and abstract yes. **PDF text could not be extracted** (no PDF tooling installed; none was installed). | Abstract only: prior PRM labelling assumes every step after the first error is incorrect. With reflection, correct and incorrect steps alternate, which motivates "error propagation" and "error cessation". An LLM judge produced the labels. The step-level scheme for post-error steps was **not verified**. Our `propagated_error` / outcome links cover the concept. |
| *ReasoningFlow: Discourse Structures for Understanding LLM Reasoning Traces* ([arXiv 2606.05402v1](https://arxiv.org/html/2606.05402v1)) | Yes (truncated) | DAG of contiguous, non-overlapping nodes. Eight node labels: Reasoning, Planning, Reflection, Fact, Restatement, Assumption, Example, Conclusion. Edge families Reason / Plan / Reflect / Validate. Node α = 0.885 and edge α = 0.919 (31 human traces). Segment alignment to the source text was not stated in the part that was read. |
| *SPARE: Single-Pass Annotation with Reference-Guided Evaluation* ([arXiv 2506.15498](https://arxiv.org/abs/2506.15498)) | Yes | Per step, a single generation outputs an explanation, relevant context/output/reference steps, error categories (MATH set including Calculation and Propagation) and a binary label. Validation: about 76% (MATH) and 88% (GSM8K) step accuracy on small manual samples. Informs our `solution_guided` condition and the error-category field. |
| *Let's Verify Step by Step* ([arXiv 2305.20050](https://arxiv.org/abs/2305.20050)) | Yes | Steps rated positive/negative/neutral; supervision stops at the first incorrect step. PRM800K is the released data. Labelers saw final answers. Our labels deliberately go beyond the first error. |

## Consequences

- External labels keep their original schemes and provenance. None is converted automatically into our labels, and no external trace counts toward natural DeepSeek quotas (`configs/annotation/external_resources.yaml`, D-106).
- Adapters and downloads are Stage 5B work. Before any vendoring: D-030 must be decided, the upstream revision pinned and the licence/NOTICE retained. Unlicensed repositories (ProcessBench, TSA, ReasoningFlow) cannot be vendored without permission. Their *datasets* are hosted separately (e.g. `Qwen/ProcessBench` on the Hub), and their licences must be checked in Stage 5B.

## Stage 5B data audit (2026-11-30)

Method: Hub and GitHub metadata APIs, Git LFS pointer files and bounded HTTP range reads of the pinned files. Nothing
was vendored and nothing was written into the repository. Data licences are recorded **separately** from code
licences, because public accessibility does not grant permission to redistribute. Pins:
`configs/annotation/external_resources.yaml` (schema 2).

| Resource | Data location and revision read | Data licence | Format actually served (vs documentation) | Adapter |
|---|---|---|---|---|
| PRM800K | Git LFS objects in openai/prm800k `7ecc7947`: `phase1_{train,test}`, `phase2_{train,test}.jsonl` (7.9 MB, 0.8 MB, 456 MB, 12.2 MB; LFS sha256 pinned) | MIT (repository LICENSE); problems from MATH (MIT) | Matches the README. Real `give_up` rows can lack any reasoning path; these are reported as skipped, not dropped. | `prm800k-adapter-v1` / `prm800k-map-v1` |
| ProcessBench | Hub `Qwen/ProcessBench` `3bdcd537` (`gsm8k/math/olympiadbench/omnimath.json`, 0.6–2.8 MB) | Apache-2.0 (dataset card); the code repository declares none | Matches the card: `id, generator, problem, steps, final_answer_correct, label` | `processbench-adapter-v1` / `processbench-map-v1` |
| ReasoningFlow | Hub `jinulee-v/reasoningflow` `0b98f82b` (`data/train.jsonl` 115 MB, `data/test.jsonl` 0.9 MB) | Apache-2.0 (dataset card); the code repository declares none | **Differs from the card.** Nodes use `label` (card: `type`). Edges use `source_node_id`/`dest_node_id` (card: `src`/`dst`). Each row has `metadata.is_human_annotated`, `annotator`, `generator`, optional `correctness`. No step-validity labels. | `reasoningflow-adapter-v1` / `reasoningflow-map-v1` |
| SPARE | None. The repository at `d1076e02` holds code only; the Hub lists two trained PRMs (`UKPLab/Qwen2.5-3b-spare-prm-math`, `UKPLab/Llama-3-8b-spare-prm-math`) and no dataset | n/a | n/a | **No adapter.** Kept as a reference-guided evaluation baseline. No replacement corpus generated. |

Protected-evaluation overlap declared by source split (D-112):
- PRM800K `*_test` → `math500` (its MATH test split is the MATH-500 source);
- ProcessBench `gsm8k` → `gsm8k`, `math` → `math500`, `omnimath` → `omni_math`.

The role policy excludes these groups by default. Problem-group matching is exact-normalized only; near-duplicate
overlap needs the global dedup run.

Bounded real-sample checks (`tests/realdata/test_external_annotation_samples.py`, network-marked) passed on
2026-11-30:
- ReasoningFlow test prefix: about 0.4 MB;
- ProcessBench `gsm8k`: complete, 0.57 MB;
- PRM800K `phase1_test` prefix: 0.3 MB.

An ad-hoc scratch run on a 0.8 MB prefix of PRM800K `phase2_test` converted 132 records:
- 1,379 steps after the first error stayed `unannotated` (never assumed valid or invalid);
- 119 first-error labels mapped only as partial `step_invalid` / `first_labelled_error_segment`.

## Stage 5C judge and statistics audit (2026-11-30)

GitHub API metadata and raw files at the pinned commits; nothing executed, vendored or downloaded (no weights).

| Resource | Revision | Licence | Output format actually implemented upstream | Use here |
|---|---|---|---|---|
| [RyanLiu112/GenPRM](https://github.com/RyanLiu112/GenPRM) | `a08da3f6b636be370e0d53f9bdbdc455cdece939` | MIT | `src/prm_evaluation/genprm_inference.py`: one call per step. `<analyze>` critique, optional `<verify>` Python block that the code **executes with `exec`**, `<output>` "**Judgement**: $\boxed{Yes\|No}". Reward = softmax P(Yes) over the Yes/No log-probs. Optional majority over several paths. | Parser `parse_genprm_steps` (labels from the boxed verdict; scores passed through). Code execution needs an isolated sandbox (D-017). Not vendored. |
| [mukhal/thinkprm](https://github.com/mukhal/thinkprm) | `045b1aed5d72301690a8fc08e846c90b757672c8` | MIT | `prm/thinkprm.py`: one verification CoT with `Step N: … \boxed{correct\|incorrect}`, then a prefix score from P(" Yes") after "Is the solution correct?". **Steps after an incorrect step are padded with 0 (incorrect).** | Parser `parse_thinkprm` keeps unverdicted steps `unlabelled` (padding not reproduced). |
| [UKPLab/aaai2026-spare-prm](https://github.com/UKPLab/aaai2026-spare-prm) | `d1076e02…` | Apache-2.0 | Released trained PRMs (step scores); the reference-guided annotation method is described in the paper, but its corpus is not released (Stage 5B). | `from_step_scores` (no labels without a reviewed threshold); SPARE-style reference-guided critique as a manual-exchange prompt family. |
| [QwenLM/ProcessBench](https://github.com/QwenLM/ProcessBench) | `e8024636…` | none declared | Critique template; earliest wrong paragraph in `\boxed{}` (-1 none). | `parse_processbench_critique` (later steps unlabelled). Template not vendored. |
| [jinulee-v/reasoningflow](https://github.com/jinulee-v/reasoningflow) | `4087f15e…` | none declared | LLM discourse-DAG pipeline. | Behaviour cues only (Stage 5B mapping); not runnable here. |
| [aangelopoulos/ppi_py](https://github.com/aangelopoulos/ppi_py) | `3d1f0c668444907b39bd045cb9dd38e479ce7dd6` (PyPI `ppi-python` 0.2.3) | MIT | PPI estimators; requires numba, pandas, statsmodels, scikit-learn, gdown. | **Not added.** A minimal PPI mean estimator (`evaluation/stats.py::ppi_mean`) is implemented from the published method; population-level only. |

Label Studio was reassessed for Stage 5C (`docs/HUMAN_ANNOTATION_GUIDE.md` §4). It was not installed; the offline
page replaces it for the canonical workflow.
