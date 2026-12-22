"""Activation representation identity (M7-D1, M7-D4; D-287, D-290).

A representation names WHICH original activation tensor features are delivered for a scientific observation: model
(and revision), the explicitly ordered decoder layers, the capture state (natural original generation at
``resid_post`` = decoder block output before the final norm, D-218), feature dimension, the stored source dtype and
the declared computation dtype. It never names a population, label or weight (those belong to observations and
dataset views), so one original activation serves every compatible observation without being copied.

Version 0 primary representation: ONE decoder layer (independent single-layer probing; D-150 keeps 32 layers x 5
tasks = 160 base classifiers for the pinned model - nothing here creates or trains a classifier). The ordered stack
``[batch, ordered_layers, hidden]`` and its deterministic concatenation are future-compatibility layouts; no
combined-layer experiment, averaging or learned combination is implemented (deferred, D-159).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from ..contracts.base import ContractModel
from ..contracts.common import NonNegStrictInt, PosStrictInt
from ..errors import ConfigError
from ..storage.ids import artifact_id

SOURCE_DTYPES = ("float32", "float16", "bfloat16")
ComputationDtype = Literal["native", "float32", "float64"]


class RepresentationSpec(ContractModel):
    model_id: str = Field(min_length=1)
    model_revision: Optional[str] = None
    num_layers: PosStrictInt
    hidden_size: PosStrictInt
    layers: tuple[NonNegStrictInt, ...] = Field(min_length=1)       # explicit order (never re-sorted silently)
    combination: Literal["single_layer", "ordered_stack"] = "single_layer"
    activation_origin: Literal["original_generation"] = "original_generation"
    capture_point: Literal["natural"] = "natural"
    hook_site: Literal["resid_post"] = "resid_post"
    source_dtype: Literal["float32", "float16", "bfloat16"]
    computation_dtype: ComputationDtype = "native"
    transformation: Literal["identity"] = "identity"                # preprocessing is a separate artifact (D-292)

    @model_validator(mode="after")
    def _check(self) -> "RepresentationSpec":
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("duplicate layers make the feature order ambiguous")
        if any(L >= self.num_layers for L in self.layers):
            raise ValueError(f"layers {list(self.layers)} outside the model's {self.num_layers} decoder layers")
        if self.combination == "single_layer" and len(self.layers) != 1:
            raise ValueError("a single-layer representation names exactly one layer")
        return self

    @property
    def representation_id(self) -> str:
        return artifact_id("activation_representation", self.model_dump(mode="json"))

    @property
    def feature_dim(self) -> int:
        return len(self.layers) * self.hidden_size

    def feature_slices(self) -> dict[int, tuple[int, int]]:
        """Concatenation layout: layer -> [start, end) feature offsets in the declared layer order."""
        return {L: (i * self.hidden_size, (i + 1) * self.hidden_size) for i, L in enumerate(self.layers)}

    def torch_dtype(self):
        import torch

        name = self.source_dtype if self.computation_dtype == "native" else self.computation_dtype
        return getattr(torch, name)


def representation_from_capture(manifest, record, layers, *, combination: Optional[str] = None,
                                computation_dtype: ComputationDtype = "native") -> RepresentationSpec:
    """A representation over the original capture of ``manifest`` / ``record`` (model, layer count, hidden size and
    stored dtype come from the evidence, never from a hardcoded architecture)."""
    if record.encoding is None:
        raise ConfigError(f"{record.capture_manifest_id}: nothing is stored (no dtype, no representation)")
    if manifest.hidden_size != record.hidden_size:
        raise ConfigError("capture manifest and storage record disagree on hidden_size")
    layers = tuple(int(x) for x in layers)
    return RepresentationSpec(model_id=manifest.model_id, model_revision=manifest.model_revision,
                              num_layers=manifest.num_layers, hidden_size=record.hidden_size, layers=layers,
                              combination=combination or ("single_layer" if len(layers) == 1 else "ordered_stack"),
                              source_dtype=record.encoding.logical_dtype, computation_dtype=computation_dtype)


def single_layer_views(rep: RepresentationSpec) -> list[RepresentationSpec]:
    """The independent single-layer representations of each layer of ``rep`` (same model, dtype, order)."""
    return [rep.model_copy(update={"layers": (L,), "combination": "single_layer"}) for L in rep.layers]


def concatenate(x, rep: RepresentationSpec):
    """``[batch, ordered_layers, hidden]`` -> ``[batch, ordered_layers * hidden]`` with the declared feature offsets."""
    if x.dim() != 3 or tuple(x.shape[1:]) != (len(rep.layers), rep.hidden_size):
        raise ConfigError(f"expected [batch, {len(rep.layers)}, {rep.hidden_size}], got {list(x.shape)}")
    return x.reshape(x.shape[0], rep.feature_dim)


def split_concatenated(vector, rep: RepresentationSpec) -> dict[int, object]:
    """Layer-specific slices of a combined-layer feature vector (never one single-layer vector)."""
    if vector.dim() != 1 or vector.shape[0] != rep.feature_dim:
        raise ConfigError(f"expected a {rep.feature_dim}-dimensional combined feature vector")
    return {L: vector[a:b] for L, (a, b) in rep.feature_slices().items()}
