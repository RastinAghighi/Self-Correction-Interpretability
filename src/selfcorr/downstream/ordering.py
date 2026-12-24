"""Scientific observation ORDER, declared independently of physical storage layout (M7-D3; D-289).

Kinds are kept distinct (they have different statistical guarantees):

``sequential``        canonical frozen order (trace id, then generated position) - the reference order;
``hash_permutation``  a deterministic FULL permutation of the frozen membership: references sorted by
                      ``sha256(seed | population | algorithm | reference id)``. It depends only on the membership and
                      the seed (never on input order, batch size or storage layout). It is a pseudo-random
                      permutation under the usual hash assumption; no stronger uniformity claim is made;
``block_shuffle``, ``buffer_shuffle``, ``with_replacement``
                      named so they are never confused with a permutation, and REFUSED in Version 0: a bounded
                      shuffle buffer is not a uniform permutation, and sampling with replacement changes statistical
                      influence (it needs an explicit, approved weighting composition, D-291).
"""

from __future__ import annotations

import hashlib
from typing import Literal, Optional, Sequence

from pydantic import model_validator

from ..contracts.base import ContractModel
from ..errors import ConfigError

HASH_PERMUTATION_ALGORITHM = "sha256-key-sort/1"


class UnsupportedOrdering(ConfigError):
    pass


class OrderingSpec(ContractModel):
    kind: Literal["sequential", "hash_permutation", "block_shuffle", "buffer_shuffle", "with_replacement"]
    seed: Optional[int] = None
    algorithm_version: str = "sequential/1"

    @model_validator(mode="after")
    def _check(self) -> "OrderingSpec":
        if self.kind == "hash_permutation":
            if self.seed is None or self.algorithm_version != HASH_PERMUTATION_ALGORITHM:
                raise ValueError(f"a hash permutation records its seed and algorithm {HASH_PERMUTATION_ALGORITHM}")
        elif self.kind == "sequential" and self.seed is not None:
            raise ValueError("sequential traversal has no seed")
        return self


SEQUENTIAL = OrderingSpec(kind="sequential")


def permutation(seed: int) -> OrderingSpec:
    return OrderingSpec(kind="hash_permutation", seed=int(seed), algorithm_version=HASH_PERMUTATION_ALGORITHM)


def order_ids(ids: Sequence[str], spec: OrderingSpec, *, population_id: str) -> list[str]:
    """The declared logical order of the frozen reference ids (``ids`` in canonical order, unique)."""
    if len(set(ids)) != len(ids):
        raise ConfigError("duplicate references in a frozen membership")
    if spec.kind == "sequential":
        return list(ids)
    if spec.kind == "hash_permutation":
        def key(i: str) -> str:
            return hashlib.sha256(f"{spec.seed}\x1f{population_id}\x1f{spec.algorithm_version}\x1f{i}".encode()
                                  ).hexdigest()
        return sorted(ids, key=lambda i: (key(i), i))
    raise UnsupportedOrdering(f"{spec.kind}: not implemented in Version 0 (a bounded or block shuffle is not a uniform "
                              "permutation; sampling with replacement changes statistical influence and needs an "
                              "approved weighting composition)")
