"""M4 capture test support: random-weight tiny-model sessions with original activation capture, and INDEPENDENT
reference observations of the actual decoder tensors. Nothing here loads pretrained weights or downloads anything.

Two kinds of reference, kept separate from the code under test:

* :class:`IndependentDecoderRecorder` - the test's own forward hooks on the same decoder blocks during the same
  execution, keyed by the engine's forward index (exact, bitwise comparison of the very tensors the model produced);
* :func:`recompute_hidden_states` - a separate cache-free forward of ``prompt + processed generated tokens`` with
  ``output_hidden_states=True``: ``hidden_states[L + 1]`` is the output of decoder block ``L`` for every block but the
  last, whose entry Transformers replaces with the post-final-norm state (numerical comparison; tolerances here are
  tiny-CPU-fixture tolerances, never production tolerances).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ..contracts.common import RecordProvenance, SamplingParams
from .builders import provenance

TEST_PROVENANCE = provenance()


def tiny(model_id: str = "tiny_llama_4l"):
    from ..config.registry import Registry
    from ..generation.models import build_tiny_model, tiny_tokenizer

    tok = tiny_tokenizer()
    return build_tiny_model(Registry.load().model(model_id), tok), tok


def requests(prompts: Sequence[Sequence[int]], *, cap: int = 8, standard: Optional[int] = None,
             seed0: int = 100, temperature: float = 0.6):
    from ..generation.engine import SequenceRequest

    sp = SamplingParams(temperature=temperature, top_p=0.95, top_k=0, max_new_tokens=cap)
    return [SequenceRequest(f"att_{i:024x}", f"coll_{i:024x}", tuple(p), sp, standard or cap, seed0 + i)
            for i, p in enumerate(prompts)]


@dataclass
class CaptureRun:
    session: object
    observer: object
    outcomes: list
    summary: object
    error: Optional[BaseException] = None

    def outcome(self, i: int):
        return self.outcomes[i]


def run_session(model, tok, reqs, *, observer=None, eos: Optional[Sequence[int]] = None, catch: bool = False):
    """One decoding session like the executor runs it: run, fail on error, always close."""
    from ..generation.engine import DecodingSession

    s = DecodingSession(model, reqs, eos_token_ids=eos or [tok.eos_token_id], pad_token_id=tok.pad_token_id,
                        observer=observer)
    err = None
    try:
        s.run()
    except Exception as exc:  # noqa: BLE001 - mirrors TransformersExecutor.execute
        if not catch:
            s.close()
            raise
        err = exc
        s.fail(exc)
    summary = s.close()
    return CaptureRun(s, observer, s.outcomes(), summary, err)


def run_capture(model, tok, reqs, *, policy=None, config=None, sink=None, eos=None, catch: bool = False):
    from ..activations.capture import CaptureConfig, OriginalActivationCapture
    from .generation_fixtures import capture_policy

    cfg = config or CaptureConfig(policy=policy or capture_policy())
    obs = OriginalActivationCapture(cfg, sink=sink)
    return run_session(model, tok, reqs, observer=obs, eos=eos, catch=catch)


def manifest_for(outcome, *, model_id: str = "tiny_llama_4l"):
    from ..activations.capture import build_capture_manifest

    return build_capture_manifest(outcome.capture, attempt_id=outcome.sequence_id, model_id=model_id,
                                  model_revision=None, tokenizer_revision=None,
                                  prompt_token_count=len(outcome.prompt_token_ids),
                                  emitted=outcome.emitted_generated_tokens,
                                  processed=outcome.processed_generated_tokens, views=outcome.views,
                                  provenance=RecordProvenance(**TEST_PROVENANCE))


class IndependentDecoderRecorder:
    """Test-owned forward hooks on every decoder block, recording a clone of each block output per forward. The
    forward index is read from the capture observer's open transaction (test-only access)."""

    def __init__(self, model, observer):
        self.model, self.observer = model, observer
        self.outputs: dict[tuple[int, int], object] = {}     # (forward_index, layer) -> (batch, cols, hidden)
        self._handles = []

    def __enter__(self):
        for L, block in enumerate(self.model.model.layers):
            self._handles.append(block.register_forward_hook(self._make(L)))
        return self

    def _make(self, layer):
        def hook(module, args, output):
            txn = self.observer._txn
            self.outputs[(txn.ctx.forward_index if txn else -1, layer)] = output.detach().clone()
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def recompute_hidden_states(model, outcome):
    """Cache-free reference forward of the processed tokens (prompt + generated[:processed])."""
    import torch

    ids = list(outcome.prompt_token_ids) + list(outcome.generated_token_ids[:outcome.processed_generated_tokens])
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([ids]), output_hidden_states=True, use_cache=False)
    return [h[0] for h in out.hidden_states]


def decoder_hook_count(model) -> int:
    return sum(len(b._forward_hooks) for b in model.model.layers)
