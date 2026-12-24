"""Shared field types and nested objects used by several record types."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Optional

from pydantic import Field, Strict, StringConstraints, field_validator, model_validator

from ..errors import ArtifactPathError
from ..storage.ids import id_pattern
from ..storage.paths import to_artifact_relpath
from .base import ContractModel

Hex40 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
DatasetId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
ProblemId = Annotated[str, StringConstraints(pattern=id_pattern("problem"))]
TraceId = Annotated[str, StringConstraints(pattern=id_pattern("trace"))]
AnnotationId = Annotated[str, StringConstraints(pattern=id_pattern("annotation"))]
ActivationId = Annotated[str, StringConstraints(pattern=id_pattern("activation"))]
ProbeId = Annotated[str, StringConstraints(pattern=id_pattern("probe"))]
DirectionId = Annotated[str, StringConstraints(pattern=id_pattern("direction"))]
EvaluationId = Annotated[str, StringConstraints(pattern=id_pattern("evaluation"))]
RunId = Annotated[str, StringConstraints(pattern=r"^run_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}_[0-9a-f]{6}$")]

StrictInt = Annotated[int, Strict()]
NonNegStrictInt = Annotated[int, Strict(), Field(ge=0)]
PosStrictInt = Annotated[int, Strict(), Field(gt=0)]
StrictBool = Annotated[bool, Strict()]
TokenId = NonNegStrictInt

# "technical" (TV-I2.1): real executions made to validate the pipeline. As strict as "scientific", never eligible as it.
Namespace = Literal["test", "scientific", "technical"]
Precision = Literal["bf16", "fp16", "fp32"]
HookSite = Literal["resid_post"]
"""Only resid_post (output of decoder layer L, zero-based, before the final norm for the last layer) is defined.
Adding another hook site requires documenting its semantics in docs/ARCHITECTURE.md first (D-022)."""


class RecordProvenance(ContractModel):
    run_id: RunId
    code_commit: Optional[Hex40]
    code_dirty: Optional[StrictBool]
    package_version: str = Field(min_length=1)
    config_digest: Optional[Sha256Hex]
    created_at: datetime
    namespace: Namespace
    synthetic: StrictBool

    @field_validator("created_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _synthetic_is_test_only(self) -> "RecordProvenance":
        if self.synthetic and self.namespace != "test":
            raise ValueError("synthetic records may only exist in the 'test' namespace")
        if self.namespace != "test":
            if self.code_commit is None or self.code_dirty is not False or self.config_digest is None:
                raise ValueError(
                    f"{self.namespace} records require a clean committed code state (code_commit, code_dirty=false) "
                    "and a config_digest"
                )
        return self


class SamplingParams(ContractModel):
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    top_k: NonNegStrictInt = 0
    max_new_tokens: PosStrictInt


class StorageRef(ContractModel):
    backend: Literal["zarr", "npy_memmap", "safetensors", "jsonl", "inline_test"]
    relpath: str
    key: Optional[str] = None
    offset: Optional[NonNegStrictInt] = None
    sha256: Optional[Sha256Hex] = None

    @field_validator("relpath")
    @classmethod
    def _portable(cls, value: str) -> str:
        return portable_relpath(value)


def portable_relpath(value: str) -> str:
    """Validator helper: pydantic only wraps ValueError, so translate ArtifactPathError."""
    try:
        return str(to_artifact_relpath(value))
    except ArtifactPathError as exc:
        raise ValueError(str(exc)) from None


def ensure_scientific_model_pins(namespace: str, **revisions: Optional[str]) -> None:
    """Scientific and technical records must name immutable 40-hex revisions for every model/tokenizer they depend on."""
    if namespace == "test":
        return
    import re

    bad = [name for name, value in revisions.items() if value is None or not re.fullmatch(r"[0-9a-f]{40}", value)]
    if bad:
        raise ValueError(f"{namespace} records require pinned 40-hex revisions for {bad}")
