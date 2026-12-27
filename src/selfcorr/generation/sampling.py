"""Per-question sampling state for natural generation (M3; D-003, D-092, D-141, D-160, D-189).

Two things are kept apart:

* **Seed identity** (:class:`SeedPolicy`) - a versioned, deterministic derivation of one 63-bit seed per collection
  assignment (and, depending on the declared retry mode, per attempt) from stable identities only: SHA-256 over the
  policy, the protocol and the assignment id. Python's process-randomized ``hash()`` is never used; nothing depends on
  batch composition, batch order, experiment keys or dataset names. The *scientific* retry RNG policy is OPEN
  (D-160): the mode must be chosen explicitly by the protocol; offline fixtures use a ``status: test`` policy.
* **Sampling state** (:class:`RowSampler`) - one ``torch.Generator`` per sequence, consumed only by that sequence's
  own draws. The logits pipeline reuses the installed Transformers warpers in the order ``generate()`` applies them
  for the approved configuration (temperature, then top-k when non-zero, then top-p when < 1; no min-p, typical-p or
  repetition penalty), followed by ``softmax`` and ``torch.multinomial(..., generator=...)``. For a single sequence
  this consumes the generator exactly as ``generate()`` consumes the global RNG after ``torch.manual_seed(seed)``
  (verified token-for-token against the HF reference on the tiny model, ``tests/unit/test_m3_engine.py``).

Independent RNG streams make *sampling* independent of batch neighbours for identical logits. They do not make
logits identical across batch compositions, devices or kernels; numerical logit differences can still change a
sampled token (documented in the M3 report, §8).
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import Field

from ..contracts.base import ContractModel
from ..contracts.common import SamplingParams

SEED_BITS = 63
SEED_DERIVATION = "selfcorr-sampling-seed-v1"


class SeedPolicy(ContractModel):
    """Versioned seed derivation. ``retry_mode`` decides whether a technical retry reuses the assignment's seed or
    derives a new one from the attempt number; no default is provided because the scientific choice is OPEN."""

    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    retry_mode: Literal["reuse_assignment_seed", "attempt_derived"]
    status: Literal["test", "provisional", "approved"]

    def seed_for(self, *, protocol_id: str, assignment_id: str, attempt_number: int) -> int:
        parts = [SEED_DERIVATION, self.policy_id, self.policy_version, self.retry_mode, protocol_id, assignment_id]
        if self.retry_mode == "attempt_derived":
            parts.append(str(int(attempt_number)))
        digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << SEED_BITS) - 1)

    def stream_id(self, *, protocol_id: str, assignment_id: str, attempt_number: int) -> str:
        seed = self.seed_for(protocol_id=protocol_id, assignment_id=assignment_id, attempt_number=attempt_number)
        return f"{self.policy_id}/{self.policy_version}:{seed:016x}"


def build_warpers(sampling: SamplingParams) -> list[Any]:
    """The Transformers warpers ``generate()`` would apply for these approved settings, in the same order."""
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    if sampling.temperature == 0:
        return []
    out: list[Any] = []
    if sampling.temperature != 1.0:
        out.append(TemperatureLogitsWarper(float(sampling.temperature)))
    if sampling.top_k != 0:
        out.append(TopKLogitsWarper(top_k=int(sampling.top_k), min_tokens_to_keep=1))
    if sampling.top_p < 1.0:
        out.append(TopPLogitsWarper(top_p=float(sampling.top_p), min_tokens_to_keep=1))
    return out


class RowSampler:
    """Sampling state of one sequence: its warpers and its own generator. ``draws`` counts generator uses."""

    def __init__(self, sampling: SamplingParams, seed: int, *, device: str = "cpu"):
        import torch

        if not 0 <= int(seed) < (1 << 64):
            raise ValueError("seed must fit a torch generator (unsigned 64-bit)")
        self.sampling, self.seed = sampling, int(seed)
        self.greedy = sampling.temperature == 0
        self.warpers = build_warpers(sampling)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(self.seed)
        self.draws = 0

    def scores(self, logits_row):
        """Processed scores for one row of float32 logits (shape ``[vocab]``)."""
        import torch

        scores = logits_row.to(dtype=torch.float32).reshape(1, -1)
        for w in self.warpers:
            scores = w(None, scores)
        return scores

    def sample(self, logits_row) -> int:
        import torch

        scores = self.scores(logits_row)
        if self.greedy:
            return int(torch.argmax(scores, dim=-1)[0])
        probs = torch.nn.functional.softmax(scores, dim=-1)
        token = torch.multinomial(probs, num_samples=1, generator=self.generator)
        self.draws += 1
        return int(token[0, 0])

    def state_digest(self) -> str:
        """Digest of the generator state (provenance of continuation points; the state itself stays in memory)."""
        return hashlib.sha256(bytes(self.generator.get_state().tolist())).hexdigest()
