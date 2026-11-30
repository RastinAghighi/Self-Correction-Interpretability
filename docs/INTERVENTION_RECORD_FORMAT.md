# Minimum Record Format for Intervention-Generated Reasoning (Stage 5C, D-118, D-126)

For the parallel token-level intervention experiment (periodic insertion of self-correction tokens, entropy-gated
insertion, future probe-gated insertion, and natural unmodified generation as the control). This repository does
not implement any intervention and does not modify the other team's code. It only defines what it needs to
annotate and evaluate their traces.

## 1. One generation record per trace: `GenerationTrace` v2 (`contracts/trace.py`)

Required fields:
- `prompt_token_ids` and `generated_token_ids`: the exact ids, including inserted tokens, in generation order;
- `generated_text`: decoded with the Stage 4 rule (`skip_special_tokens=False`, `clean_up_tokenization_spaces=False`);
- `model_id`, `model_revision` and `tokenizer_revision` (40-hex pins for scientific records);
- `sampling`, `seed`, `effective_seed`, `termination`, `truncated`, `generation_length`, `backend`, `precision`;
- `problem_id`, `dataset_id`, `dataset_revision` and `duplicate_group_id`.

`backend` must be `hf_transformers` (interventions run only on HF, D-093).

## 2. One intervention record per trace: `InterventionProvenance` (`contracts/reasoning_source.py`)

| Field | Required | Meaning |
|---|---|---|
| `intervention_id` | yes | unique id of the intervention run/configuration |
| `condition` | yes | `natural_control`, `periodic_insertion`, `entropy_gated_insertion`, `probe_gated_insertion`, … |
| `method` | yes | short method name |
| `parameters` | yes | everything needed to reproduce it (inserted string, entropy threshold, probe id, …) |
| `frequency` | yes | e.g. `{"every_n_tokens": 256}` or `{"entropy_threshold": 2.5}` |
| `inserted_token_spans` | yes | generated-token positions `[token_start, token_end)` of every insertion, **with `token_ids`** |
| `inserted_spans` | yes | the same insertions in generated-text characters (one-to-one with the token spans) |
| `generation_budget_tokens` | yes | the generation budget used (comparable budgets across conditions) |
| `model_id`, `model_revision`, `tokenizer_revision` | yes | must match the trace |
| `implementation_repo`, `implementation_revision` | yes | their code and its commit |
| `paired_natural_trace_id` | if available | the natural trace on the same problem and seed, for paired comparison |

Checks (`annotation/interventions.py::check_inserted_tokens`):
- the declared inserted ids must equal the stored `generated_token_ids` at those positions;
- spans must lie inside the generation;
- the generation must respect the declared budget.

## 3. How the records are used

- **Annotation:** the same `TraceAnnotation` contracts and the same rubric. Annotators see the full text, including
  inserted tokens, but never the condition or parameters. Complete blinding is not claimed when the insertion is
  visible in the text.
- **Inserted cues ≠ spontaneous recognition.** `spontaneous_behavior_events` separates behaviour events supported
  only by inserted text (`inserted_cue_only`), mixed evidence (`mixed_review`) and model-generated evidence. Only
  the last counts as model-generated recognition, reconsideration or correction.
- **Separate evaluation.** Natural and intervention traces are evaluated per condition (`split_by_condition`) and
  never pooled. Intervention traces never count toward the natural collection quotas (`count_natural_quota`
  refuses them) and are never activation-eligible for natural probe training (`activation_eligibility`).
