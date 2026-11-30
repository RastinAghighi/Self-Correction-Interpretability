"""Seam for future interventions during generation (nothing here steers; Stage 7 implements interventions).

The HF backend wraps every ``model.generate`` call in ``intervention(model, layout)``, a context manager that may
register PyTorch forward hooks on ``decoder_layers(model)[L]`` (the ``resid_post`` site, D-022) and remove them on
exit. ``BatchLayout`` gives what per-example and per-token interventions need: which request each batch row is
(rows are never reordered silently; reference fix: Self-Correction-Steering ``row_order``), the left-padding offset
of each row, and the padded prompt length, so generated token t of row r sits at absolute position
``padded_prompt_length + t``.

Planned uses: residual-stream hooks, layer-specific and per-token interventions, per-example masks, continuous and
conditional steering, SAE feature interventions, activation replay and patching (teacher-forced replay of
``GenerationTrace.full_token_ids`` with hooks, no sampling).

Backend limitations:
* **HF Transformers:** hooks run in-process on every forward (prefill and each decode step). Supported.
* **vLLM:** the model runs in engine worker processes with CUDA graphs / torch.compile and paged KV cache. Ordinary
  ``register_forward_hook`` on an HF module does not reach it, and the batch composition changes every step.
  Interventions are **not supported** on the vLLM backend; ``VLLMBackend`` refuses an intervention. Steering
  experiments use the HF backend (or a future vLLM-specific mechanism that must be validated separately).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ContextManager, Iterator, Protocol


@dataclass(frozen=True)
class BatchLayout:
    request_ids: tuple[str, ...]      # batch row -> request id (trace id)
    prompt_lengths: tuple[int, ...]   # unpadded prompt length per row
    pad_offsets: tuple[int, ...]      # left padding per row
    padded_prompt_length: int

    def generated_position(self, row: int, t: int) -> int:
        """Absolute sequence position of generated token ``t`` (0-based) in batch row ``row``."""
        return self.padded_prompt_length + t


class Intervention(Protocol):
    def __call__(self, model: Any, layout: BatchLayout) -> ContextManager[None]: ...


@contextmanager
def no_intervention(model: Any, layout: BatchLayout) -> Iterator[None]:
    yield
