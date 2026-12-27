"""Generation backends behind one request/result interface.

* ``HFTransformersBackend`` - ``model.generate`` (official Transformers API) with a fully explicit
  ``GenerationConfig``. Transformers 5.x fills only ``None`` fields from the checkpoint's Hub ``generation_config``;
  the backend computes the merged configuration, records it, and refuses to run if any sampling value differs
  from the request (reference fix: Self-Correction-Steering ``sampling_config``, written for transformers 4.57's
  ``use_model_defaults=False``, which 5.x removed). Left padding, per-row request order,
  prefix-preservation check, cut after the first EOS. ``batch_size=1`` seeds every sequence individually
  (``seed_scope: request``); larger batches share one seed (``seed_scope: batch``) and are not batch-invariant.
* ``VLLMBackend`` - ``vllm.LLM.generate`` with ``TokensPrompt`` (exact prompt ids, no re-tokenization) and one
  ``SamplingParams`` per request carrying its own seed (API verified against vLLM v0.33.0 sources). Linux/GPU only.
* ``ScriptedBackend`` - returns pre-written synthetic reasoning (controlled fixtures); never used for science.

Every backend returns exactly the generated token ids; text is decoded from them with
``skip_special_tokens=False`` (HF) or taken from vLLM's own detokenizer with the same setting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from ..contracts.common import SamplingParams
from ..errors import ConfigError, SafetyGateError
from .interventions import BatchLayout, Intervention, no_intervention
from .models import authorize_execution_model, library_versions

DECODE = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str                 # the trace id
    prompt_token_ids: tuple[int, ...]
    sampling: SamplingParams
    seed: int
    problem_id: str = ""


@dataclass
class GenerationResult:
    request_id: str
    generated_token_ids: list[int]
    text: str
    termination: str                # eos | stop_sequence | max_new_tokens | context_limit | error
    eos_emitted: bool
    stop_reason: Optional[str]
    effective_seed: Optional[int]
    seed_scope: Optional[str]
    effective_sampling: dict
    batch_size: int
    runtime_seconds: float
    error: Optional[str] = None


def _check_ids(ids: Sequence[int], what: str) -> None:
    # Strict: no float/bool coercion (reference finding F4: int() silently truncated 5.9 to 5).
    if not ids or any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in ids):
        raise ConfigError(f"{what} must be a non-empty list of non-negative ints")


def _error_results(requests: Sequence[GenerationRequest], exc: BaseException, runtime: float,
                   batch_size: int) -> list[GenerationResult]:
    msg = f"{type(exc).__name__}: {exc}"[:2000]
    return [GenerationResult(r.request_id, [], "", "error", False, None, None, None, {}, batch_size, runtime, msg)
            for r in requests]


class HFTransformersBackend:
    name = "hf_transformers"

    def __init__(self, model: Any, tokenizer: Any, *, precision: str, batch_size: int = 1,
                 max_context_tokens: Optional[int] = None, intervention: Intervention = no_intervention):
        if tokenizer.pad_token_id is None:
            raise ConfigError("tokenizer has no pad_token_id; set one before generating")
        # M3.1 closure (D-200): before anything touches the model - only an authorized offline fixture, or a research
        # model returned by load_research_model after its readiness gate (impossible in M3), is executable here.
        self.authorized_operation = authorize_execution_model(model)
        self.model, self.tokenizer, self.precision = model, tokenizer, precision
        self.batch_size, self.intervention = batch_size, intervention
        self.device = str(next(model.parameters()).device)
        limit = getattr(model.config, "max_position_embeddings", None)
        self.max_context_tokens = min(x for x in (max_context_tokens, limit) if x) if (max_context_tokens or limit) \
            else None
        eos = model.generation_config.eos_token_id
        eos = eos if eos is not None else tokenizer.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos)

    def library_versions(self) -> dict:
        return library_versions()

    def _config(self, s: SamplingParams):
        from transformers import GenerationConfig

        sample = s.temperature > 0
        return GenerationConfig(
            do_sample=sample, temperature=float(s.temperature) if sample else 1.0,
            top_p=float(s.top_p) if sample else 1.0, top_k=int(s.top_k) if sample else 0, min_p=None,
            typical_p=1.0, repetition_penalty=1.0, no_repeat_ngram_size=0, num_beams=1, num_return_sequences=1,
            max_new_tokens=int(s.max_new_tokens), eos_token_id=sorted(self.eos_ids),
            pad_token_id=self.tokenizer.pad_token_id, bos_token_id=self.tokenizer.bos_token_id,
        )

    KEYS = ("do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty",
            "no_repeat_ngram_size", "num_beams", "num_return_sequences", "max_new_tokens", "eos_token_id",
            "pad_token_id")

    def _effective(self, cfg, batch: int) -> dict:
        """The configuration generate() will actually use (after merging the model's generation_config)."""
        merged = cfg
        prepare = getattr(self.model, "_prepare_generation_config", None)
        if prepare is not None:
            merged, _ = prepare(cfg)
        eff = {k: getattr(merged, k, None) for k in self.KEYS}
        for k in ("do_sample", "temperature", "top_p", "top_k", "max_new_tokens", "num_beams", "repetition_penalty"):
            if eff[k] != getattr(cfg, k):
                raise RuntimeError(f"generation_config.{k} would be {eff[k]!r}, requested {getattr(cfg, k)!r}")
        return {**eff, "batch_size": batch, "padding_side": "left", "decode": DECODE}

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        authorize_execution_model(self.model)   # re-checked per call (weights may not change after construction)
        for r in requests:
            _check_ids(r.prompt_token_ids, f"{r.request_id}: prompt_token_ids")
            if self.max_context_tokens and len(r.prompt_token_ids) + r.sampling.max_new_tokens > self.max_context_tokens:
                raise ConfigError(f"{r.request_id}: prompt {len(r.prompt_token_ids)} + max_new_tokens "
                                  f"{r.sampling.max_new_tokens} exceeds the context limit {self.max_context_tokens}")
        out: list[GenerationResult] = []
        if self.batch_size == 1:
            for r in requests:
                out += self._run([r], seed=r.seed, scope="request")
            return out
        groups: dict[tuple, list[GenerationRequest]] = {}
        for r in requests:
            groups.setdefault(tuple(sorted(r.sampling.model_dump().items())), []).append(r)
        by_id = {}
        for group in groups.values():
            for start in range(0, len(group), self.batch_size):
                chunk = group[start:start + self.batch_size]
                for res in self._run(chunk, seed=chunk[0].seed, scope="batch"):
                    by_id[res.request_id] = res
        return [by_id[r.request_id] for r in requests]

    def _run(self, chunk: list[GenerationRequest], *, seed: int, scope: str) -> list[GenerationResult]:
        import torch

        t0 = time.perf_counter()
        try:
            cfg = self._config(chunk[0].sampling)
            length = max(len(r.prompt_token_ids) for r in chunk)
            pad = self.tokenizer.pad_token_id
            ids = torch.full((len(chunk), length), pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), length), dtype=torch.long)
            for i, r in enumerate(chunk):
                ids[i, length - len(r.prompt_token_ids):] = torch.tensor(r.prompt_token_ids)
                mask[i, length - len(r.prompt_token_ids):] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            layout = BatchLayout(tuple(r.request_id for r in chunk), tuple(len(r.prompt_token_ids) for r in chunk),
                                 tuple(length - len(r.prompt_token_ids) for r in chunk), length)
            # generate() samples with torch's global RNG; seed it with the full 63-bit seed (transformers.set_seed
            # would truncate to 32 bits for numpy, reintroducing seed collisions).
            torch.manual_seed(int(seed))
            effective = self._effective(cfg, len(chunk))
            with torch.no_grad(), self.intervention(self.model, layout):
                gen = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg)
            if not torch.equal(gen[:, :length].cpu(), ids.cpu()):
                raise RuntimeError("model.generate altered the input prompt")
        except Exception as exc:  # noqa: BLE001 - every failure becomes a preserved error trace
            return _error_results(chunk, exc, time.perf_counter() - t0, len(chunk))
        runtime = time.perf_counter() - t0
        results = []
        for i, r in enumerate(chunk):
            new = gen[i, length:].tolist()
            stop = next((k for k, t in enumerate(new) if t in self.eos_ids), None)
            if stop is not None:
                toks, term = new[:stop + 1], "eos"   # keep the EOS token: it was generated
            else:
                toks, term = new, "max_new_tokens"
                if len(toks) != r.sampling.max_new_tokens:  # pragma: no cover - defensive
                    raise RuntimeError(f"{r.request_id}: no EOS but {len(toks)} != max_new_tokens")
            results.append(GenerationResult(
                r.request_id, toks, self.tokenizer.decode(toks, **DECODE), term, term == "eos",
                "eos" if term == "eos" else "length", int(seed), scope, effective, len(chunk),
                runtime / len(chunk)))
        return results


class VLLMBackend:
    """vLLM offline engine (Linux + CUDA). ``vllm_module`` lets tests substitute a contract stub for ``vllm``."""

    name = "vllm"

    def __init__(self, *, model: str, revision: str, tokenizer_revision: str, max_model_len: int, dtype: str = "bfloat16",
                 precision: str = "bf16", engine_seed: int = 0, gpu_memory_utilization: float = 0.90,
                 tensor_parallel_size: int = 1, enforce_eager: bool = False, vllm_module: Any = None,
                 intervention: Optional[Intervention] = None, reference_tokenizer: Any = None):
        """``reference_tokenizer`` is the verified research tokenizer (``load_research_tokenizer``); vLLM's own
        tokenizer must agree with it on the parity probe before any generation (transformers#45488)."""
        if intervention is not None:
            raise SafetyGateError("interventions are not supported on the vLLM backend (see generation.interventions)")
        # M3.1 closure (D-143, D-200): vLLM is retired as the subject-model backend and would load pretrained weights
        # in its engine; only contract stubs are accepted here (no real-engine path, no override).
        if vllm_module is None or getattr(vllm_module, "__name__", None) == "vllm":
            raise SafetyGateError("the vLLM engine is retired as the subject-model backend (D-143) and pretrained "
                                  "execution is not authorized in M3; only contract stubs are accepted")
        self.vllm = vllm_module
        self.precision, self.max_context_tokens, self.device = precision, max_model_len, "cuda"
        self.engine_args = dict(model=model, tokenizer=model, revision=revision, tokenizer_revision=tokenizer_revision,
                                dtype=dtype, max_model_len=max_model_len, seed=engine_seed,
                                gpu_memory_utilization=gpu_memory_utilization,
                                tensor_parallel_size=tensor_parallel_size, enforce_eager=enforce_eager)
        self.llm = vllm_module.LLM(**self.engine_args)
        tok = self.llm.get_tokenizer()
        if reference_tokenizer is None:
            raise SafetyGateError("the vLLM backend needs reference_tokenizer (the verified research tokenizer)")
        from .tokenizer_parity import vllm_tokenizer_mismatches

        mismatches = vllm_tokenizer_mismatches(tok, reference_tokenizer)
        if mismatches:
            raise SafetyGateError(f"vLLM's tokenizer ({type(tok).__name__}) disagrees with the verified research "
                                  f"tokenizer: {mismatches[:3]}")
        self.eos_ids = {tok.eos_token_id}

    def library_versions(self) -> dict:
        return {**library_versions(), "vllm": getattr(self.vllm, "__version__", "unknown")}

    def _params(self, r: GenerationRequest):
        s = r.sampling
        return self.vllm.SamplingParams(n=1, temperature=float(s.temperature), top_p=float(s.top_p),
                                        top_k=int(s.top_k), min_p=0.0, repetition_penalty=1.0, seed=int(r.seed),
                                        max_tokens=int(s.max_new_tokens), ignore_eos=False, stop=None,
                                        stop_token_ids=None, skip_special_tokens=False, detokenize=True)

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        for r in requests:
            _check_ids(r.prompt_token_ids, f"{r.request_id}: prompt_token_ids")
            if len(r.prompt_token_ids) + r.sampling.max_new_tokens > self.max_context_tokens:
                raise ConfigError(f"{r.request_id}: prompt + max_new_tokens exceeds max_model_len "
                                  f"{self.max_context_tokens}")
        t0 = time.perf_counter()
        try:
            from_inputs = getattr(self.vllm, "inputs", None)
            tokens_prompt = from_inputs.TokensPrompt if from_inputs is not None else dict
            prompts = [tokens_prompt(prompt_token_ids=list(r.prompt_token_ids)) for r in requests]
            params = [self._params(r) for r in requests]
            outputs = self.llm.generate(prompts, params, use_tqdm=False)
        except Exception as exc:  # noqa: BLE001
            return _error_results(requests, exc, time.perf_counter() - t0, len(requests))
        runtime = (time.perf_counter() - t0) / max(1, len(requests))
        results = []
        for r, out, p in zip(requests, outputs, params):
            try:
                if list(out.prompt_token_ids) != list(r.prompt_token_ids):
                    raise RuntimeError("vLLM reported different prompt token ids")
                comp = out.outputs[0]
                toks = [int(t) for t in comp.token_ids]
                finish, stop = comp.finish_reason, comp.stop_reason
                if finish == "stop" and stop is None:
                    term = "eos"
                elif finish == "stop":
                    term = "stop_sequence"
                elif finish == "length":
                    term = "max_new_tokens" if len(toks) == r.sampling.max_new_tokens else "context_limit"
                else:
                    raise RuntimeError(f"vLLM finish_reason {finish!r}")
                effective = {k: getattr(p, k, None) for k in ("n", "temperature", "top_p", "top_k", "min_p",
                                                            "repetition_penalty", "seed", "max_tokens", "ignore_eos",
                                                            "skip_special_tokens")}
                results.append(GenerationResult(
                    r.request_id, toks, comp.text, term, term == "eos", f"{finish}:{stop}", int(r.seed), "request",
                    {**effective, "engine": {k: v for k, v in self.engine_args.items() if k != "model"}},
                    len(requests), runtime))
            except Exception as exc:  # noqa: BLE001
                results += _error_results([r], exc, runtime, len(requests))
        return results


class ScriptedBackend:
    """Synthetic reasoning for controlled fixtures: the scripted text is tokenized once (exact ids), then EOS."""

    name = "scripted_fixture"
    precision = "fp32"
    device = "cpu"

    def __init__(self, tokenizer: Any, scripts: Mapping[str, str], max_context_tokens: Optional[int] = None):
        self.tokenizer, self.scripts, self.max_context_tokens = tokenizer, dict(scripts), max_context_tokens

    def library_versions(self) -> dict:
        return library_versions()

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        out = []
        for r in requests:
            t0 = time.perf_counter()
            text = self.scripts.get(r.problem_id)
            if text is None:  # never improvise: a missing script is an error trace
                out += _error_results([r], KeyError(f"no script for {r.problem_id}"), 0.0, 1)
                continue
            toks = self.tokenizer.encode(text, add_special_tokens=False) + [self.tokenizer.eos_token_id]
            limit = r.sampling.max_new_tokens
            term = "eos" if len(toks) <= limit else "max_new_tokens"
            toks = toks[:limit]
            out.append(GenerationResult(r.request_id, toks, self.tokenizer.decode(toks, **DECODE), term, term == "eos",
                                        "scripted", r.seed, "request", {"scripted": True, "max_new_tokens": limit,
                                                                        "decode": DECODE},
                                        1, time.perf_counter() - t0))
        return out
