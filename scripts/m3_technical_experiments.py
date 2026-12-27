"""M3 bounded technical experiments (offline, CPU, random-weight tiny Llama only).

Reproduces the measurements quoted in docs/M3_TRANSFORMERS_GENERATION_AND_EXECUTION_REPORT.md section 19:

* HF reference comparison: prefill and stepwise logits of the engine's cached loop vs an uncached full forward,
  greedy/sampled token parity with ``generate()``;
* batch numerical comparison: last-position logits of a row alone vs left-padded inside a batch, and token-sequence
  agreement of sampled generations across batch sizes and orders;
* continuation: interrupted-and-resumed vs uninterrupted execution (prefix, tokens, generator state, cache length);
* decoder-layer semantics with TEMPORARY forward hooks (technical instrumentation only; nothing is stored);
* bounded CPU timings (tiny model; never extrapolated to the 8B subject model).

Nothing is downloaded; no pretrained weights are loaded. Usage::

    python scripts/m3_technical_experiments.py [--json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time


def _setup(model_id: str = "tiny_llama_4l"):
    import torch

    from selfcorr.config.registry import Registry
    from selfcorr.generation.models import build_tiny_model, tiny_tokenizer
    from selfcorr.generation.prompts import load_generation_config, render_prompt

    torch.set_num_threads(1)
    tok = tiny_tokenizer()
    model = build_tiny_model(Registry.load().model(model_id), tok)
    t = load_generation_config()[0].prompt_templates["tiny_test_v1"]
    qs = ["What is 2 + 3?", "Compute 12 times 15 and explain the steps carefully, one by one.", "Hi?",
          "Add seven and nine, then subtract four."]
    return model, tok, [render_prompt(tok, t, q).token_ids for q in qs]


def hf_reference(model, tok, prompts) -> dict:
    import torch

    from selfcorr.contracts.common import SamplingParams
    from selfcorr.generation.backends import GenerationRequest, HFTransformersBackend
    from selfcorr.generation.engine import DecodingSession, SequenceRequest

    greedy = SamplingParams(temperature=0.0, top_p=0.95, top_k=0, max_new_tokens=32)
    sampled = greedy.model_copy(update={"temperature": 0.6})
    hf = HFTransformersBackend(model, tok, precision="fp32", batch_size=1)
    out = {"greedy_equal": 0, "sampled_equal": 0, "cases": 0}
    for i, p in enumerate(prompts):
        for s, key in ((greedy, "greedy_equal"), (sampled, "sampled_equal")):
            ref = hf.generate([GenerationRequest("r", p, s, 300 + i)])[0].generated_token_ids
            sess = DecodingSession(model, [SequenceRequest("a", "c", p, s, 32, 300 + i)],
                                   eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id)
            sess.run()
            out[key] += int(sess.outcomes()[0].generated_token_ids == ref)
        out["cases"] += 1
    # cached stepwise logits vs uncached full recomputation along the greedy path
    p = list(prompts[1])
    diffs, prefill_diff = [], None
    with torch.inference_mode():
        ids = torch.tensor([p])
        o = model(input_ids=ids, use_cache=True)
        cache = o.past_key_values
        logits = o.logits[:, -1]
        prefill_diff = float((logits - model(input_ids=ids, use_cache=False).logits[:, -1]).abs().max())
        seq = list(p)
        for _ in range(24):
            nxt = int(logits.argmax(-1))
            seq.append(nxt)
            o = model(input_ids=torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
            cache, logits = o.past_key_values, o.logits[:, -1]
            full = model(input_ids=torch.tensor([seq]), use_cache=False).logits[:, -1]
            diffs.append(float((logits - full).abs().max()))
    out.update(prefill_cached_vs_uncached_max_abs=prefill_diff, stepwise_cached_vs_uncached_max_abs=max(diffs),
               steps=len(diffs))
    return out


def batch_numerics(model, tok, prompts) -> dict:
    import torch

    from selfcorr.contracts.common import SamplingParams
    from selfcorr.generation.engine import DecodingSession, SequenceRequest

    with torch.inference_mode():
        width = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), width), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for i, p in enumerate(prompts):
            ids[i, width - len(p):] = torch.tensor(p)
            mask[i, width - len(p):] = 1
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
        batched = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -1]
        solo = torch.stack([model(input_ids=torch.tensor([p])).logits[0, -1] for p in prompts])
        per_row = [float(x) for x in (batched - solo).abs().amax(-1)]
    s = SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=48)
    trials, agree, total = 8, 0, 0
    lengths = set()
    for t in range(trials):
        reqs = [SequenceRequest(f"s{i}", "c", p, s, 48, 1000 * t + i) for i, p in enumerate(prompts)]
        solo_tokens = {}
        for r in reqs:
            ses = DecodingSession(model, [r], eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id)
            ses.run()
            solo_tokens[r.sequence_id] = ses.outcomes()[0].generated_token_ids
        for order in (reqs, list(reversed(reqs))):
            ses = DecodingSession(model, order, eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id)
            ses.run()
            for o in ses.outcomes():
                total += 1
                agree += int(o.generated_token_ids == solo_tokens[o.sequence_id])
                lengths.add(o.emitted_generated_tokens)
    return {"prefill_last_logits_batched_vs_solo_max_abs_per_row": per_row,
            "sampled_sequences_identical": agree, "sampled_sequences_compared": total,
            "distinct_generation_lengths": sorted(lengths)}


def continuation(model, tok, prompts) -> dict:
    from selfcorr.contracts.common import SamplingParams
    from selfcorr.generation.engine import DecodingSession, RecordingObserver, SequenceRequest

    s = SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=40)
    reqs = [SequenceRequest(f"s{i}", "c", p, s, 16, 77 + i) for i, p in enumerate(prompts)]
    whole = DecodingSession(model, reqs, eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id)
    whole.run()
    obs = RecordingObserver()
    part = DecodingSession(model, reqs, eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id,
                           observer=obs)
    part.run(until=16)
    at_boundary = {sid: (len(part.emitted(sid)), part.processed(sid)) for sid in part.live_sequence_ids}
    cache_at_boundary = part.cache_length()
    part.run()
    same = all(a.generated_token_ids == b.generated_token_ids for a, b in zip(whole.outcomes(), part.outcomes()))
    rng = all(a.rng_state_digest == b.rng_state_digest and a.rng_draws == b.rng_draws
              for a, b in zip(whole.outcomes(), part.outcomes()))
    views = {o.sequence_id: [(v.kind, v.generated_token_end, v.processed_at_boundary, v.termination,
                              v.processed_after_boundary) for v in o.views] for o in part.outcomes()}
    width = max(len(p) for p in prompts)
    caches = [c.cache_length_before for c in obs.contexts]
    return {"identical_tokens": same, "identical_rng_state_and_draws": rng, "at_standard_boundary": at_boundary,
            "cache_length_at_boundary": cache_at_boundary, "prefill_width": width,
            "cache_progression_monotone_plus_one": all(b == a + (width if i == 0 else 1) for i, (a, b) in
                                                       enumerate(zip(caches, caches[1:]))),
            "views": views}


def layer_semantics(model_id: str = "tiny_llama_4l") -> dict:
    """TEMPORARY technical hooks (removed before returning; outputs are summarized, never stored)."""
    import torch

    from selfcorr.generation.models import decoder_layers

    model, tok, prompts = _setup(model_id)
    layers = decoder_layers(model)
    seen: list = []
    handles = [layer.register_forward_hook(lambda m, a, o, i=i: seen.append((i, o)))
               for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            ids = torch.tensor([list(prompts[0])])
            out = model(input_ids=ids, output_hidden_states=True, use_cache=True)
            prefill = list(seen)
            seen.clear()
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
            decode = list(seen)
    finally:
        for h in handles:
            h.remove()
    hs = out.hidden_states
    last_raw = prefill[-1][1]
    with torch.inference_mode():
        normed = model.model.norm(last_raw)
        embedded = model.model.embed_tokens(ids)
    return {
        "decoder_layers": len(layers), "hook_order": [i for i, _ in prefill],
        "hook_output_type": type(prefill[0][1]).__name__,
        "prefill_output_shape": list(prefill[0][1].shape), "decode_output_shape": list(decode[0][1].shape),
        "hidden_states_entries": len(hs),
        "hidden_states_0_is_embedding_output": bool(torch.equal(hs[0], embedded)),
        "hidden_states_i_plus_1_equals_layer_i_output_for_i_below_last": all(
            torch.equal(hs[i + 1], prefill[i][1]) for i in range(len(layers) - 1)),
        "hidden_states_last_equals_raw_last_layer_output": bool(torch.equal(hs[-1], last_raw)),
        "hidden_states_last_equals_final_norm_of_last_layer_output": bool(torch.allclose(hs[-1], normed)),
        "max_abs_last_raw_minus_final_norm": float((last_raw - normed).abs().max()),
    }


def timings(model, tok, prompts, reps: int = 5) -> dict:
    import torch

    from selfcorr.contracts.common import SamplingParams
    from selfcorr.generation.engine import DecodingSession, RecordingObserver, SequenceRequest

    s = SamplingParams(temperature=0.0, top_p=0.95, top_k=0, max_new_tokens=32)
    reqs = [SequenceRequest(f"s{i}", "c", p, s, 32, i) for i, p in enumerate(prompts)]

    def run(observer):
        ses = DecodingSession(model, reqs, eos_token_ids=[-1], pad_token_id=tok.pad_token_id, observer=observer)
        t0 = time.perf_counter()
        ses.run()
        return time.perf_counter() - t0, ses.prefill_seconds, ses.decode_seconds

    run(None)
    plain = [run(None) for _ in range(reps)]
    observed = [run(RecordingObserver()) for _ in range(reps)]

    def uncached():
        seqs = [list(p) for p in prompts]
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(32):
                for sq in seqs:
                    sq.append(int(model(input_ids=torch.tensor([sq]), use_cache=False).logits[0, -1].argmax()))
        return time.perf_counter() - t0

    nocache = [uncached() for _ in range(2)]
    med = lambda xs: statistics.median(xs)  # noqa: E731
    return {"batch_rows": len(reqs), "new_tokens_per_row": 32, "reps": reps,
            "engine_total_s_median": med([x[0] for x in plain]),
            "engine_prefill_s_median": med([x[1] for x in plain]),
            "engine_decode_s_median": med([x[2] for x in plain]),
            "engine_with_recording_observer_total_s_median": med([x[0] for x in observed]),
            "uncached_full_recompute_s_median": med(nocache),
            "torch_threads": torch.get_num_threads(),
            "note": "CPU, random-weight 4-layer model; not indicative of 8B GPU throughput"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.parse_args()
    import torch
    import transformers

    model, tok, prompts = _setup()
    res = {"environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                           "attn_implementation": model.config._attn_implementation, "device": "cpu",
                           "dtype": str(next(model.parameters()).dtype)},
           "hf_reference": hf_reference(model, tok, prompts),
           "batch_numerics": batch_numerics(model, tok, prompts),
           "continuation": continuation(model, tok, prompts),
           "layer_semantics_4l": layer_semantics("tiny_llama_4l"),
           "layer_semantics_32l": layer_semantics("tiny_llama_32l"),
           "timings": timings(model, tok, prompts)}
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
