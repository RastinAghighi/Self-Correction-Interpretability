"""The frozen technical-validation fixture (TV-D3 C1-C7, C14; TV-D4 N12, N13).

A manifest holds RAW question text and planned settings. It never holds token ids or measured token lengths: those need
the pinned tokenizer files and stay ``unverified`` (a file that claims otherwise is refused here). Content is frozen by
its digest; seeds are derived with the existing per-assignment policy (:class:`~selfcorr.generation.sampling.SeedPolicy`).
"""

from __future__ import annotations

import copy
import hashlib
from collections import Counter
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional

from pydantic import Field, model_validator

from ...config.loader import find_config_dir
from ...contracts.base import ContractModel
from ...contracts.common import PosStrictInt, SamplingParams, Sha256Hex
from ...errors import SafetyGateError, SchemaError
from ...generation.sampling import SeedPolicy
from ...storage.ids import content_digest

MANIFEST_NAME = "tv_technical_fixture_v1.yaml"
CATEGORIES = ("arithmetic", "algebra", "number_theory", "combinatorics", "geometry", "probability",
              "tokenizer_formatting", "long_context")
APPROVED_CAPS = {32: 4, 128: 8, 512: 8, 2048: 6, 8192: 4, 16384: 1, 32768: 1}
APPROVED_CAPPED_EMISSIONS = 99_456
Partition = Literal["calibration", "qualification"]


class NumberedLines(ContractModel):
    """Compact construction of a long input: ``count`` lines whose value is ``(multiplier*i + offset) % modulus + 1``."""

    kind: Literal["numbered_lines/1"]
    intro: str = Field(min_length=1)
    line: str = Field(min_length=1)
    count: PosStrictInt
    multiplier: PosStrictInt
    offset: PosStrictInt
    modulus: PosStrictInt
    question: str = Field(min_length=1)

    def expand(self) -> str:
        body = "".join(self.line.replace("{i}", str(i)).replace(
            "{v}", str((self.multiplier * i + self.offset) % self.modulus + 1)) for i in range(1, self.count + 1))
        return self.intro + body + self.question


class FixturePrompt(ContractModel):
    id: str = Field(pattern=r"^[a-z0-9]+-[a-z]{3}-[0-9]+$")
    category: Literal[CATEGORIES]                                      # type: ignore[valid-type]
    partition: Partition
    cap: PosStrictInt
    length: Literal["short", "medium", "long"]
    text: Optional[str] = Field(default=None, min_length=1)
    construction: Optional[NumberedLines] = None
    target_prompt_tokens: Optional[PosStrictInt] = None                # intention only; never a measured length

    @model_validator(mode="after")
    def _one_source(self) -> "FixturePrompt":
        if (self.text is None) == (self.construction is None):
            raise ValueError(f"{self.id}: exactly one of text and construction")
        if (self.length == "long") != (self.target_prompt_tokens is not None):
            raise ValueError(f"{self.id}: a long input, and only a long input, states its target length")
        return self

    @property
    def raw_text(self) -> str:
        return self.text if self.text is not None else self.construction.expand()   # type: ignore[union-attr]

    @property
    def raw_sha256(self) -> str:
        return hashlib.sha256(self.raw_text.encode("utf-8")).hexdigest()


class Unverified(ContractModel):
    """Facts that only the pinned files can establish. No other value is accepted in an offline manifest."""

    prompt_token_lengths: Literal["unverified"]
    rendered_prompt_ids: Literal["unverified"]
    model_file_sha256: Literal["unverified"]


class FixtureManifest(ContractModel):
    schema_version: Literal[1]
    fixture_id: str = Field(min_length=1)
    fixture_version: str = Field(min_length=1)
    purpose: Literal["technical_validation_only"]
    scientific_eligibility: Literal["never"]
    subject_model: str
    prompt_template: str
    max_prompt_tokens: PosStrictInt
    max_total_context: PosStrictInt
    checkpoint_seed: PosStrictInt
    seed_policy: SeedPolicy
    sampling: dict[str, float]
    manifest_sha256: Sha256Hex
    unverified: Unverified
    prompts: list[FixturePrompt] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "FixtureManifest":
        ids = [p.id for p in self.prompts]
        if len(set(ids)) != len(ids):
            raise ValueError("a prompt id is listed twice (partitions must be disjoint)")
        if len({p.raw_sha256 for p in self.prompts}) != len(ids):
            raise ValueError("the same question text is listed twice (partitions must be disjoint)")
        for p in self.prompts:
            if p.target_prompt_tokens and (p.target_prompt_tokens > self.max_prompt_tokens or
                                           p.target_prompt_tokens + p.cap > self.max_total_context):
                raise ValueError(f"{p.id}: the target exceeds the candidate context")
        if manifest_digest(self) != self.manifest_sha256:
            raise ValueError(f"fixture content does not match its frozen digest (content {manifest_digest(self)}); a "
                             "changed fixture needs a new version")
        return self

    # -- access --------------------------------------------------------------------------------------------------
    def partition(self, name: Partition) -> list[FixturePrompt]:
        return [p for p in self.prompts if p.partition == name]

    def prompt(self, prompt_id: str) -> FixturePrompt:
        return next(p for p in self.prompts if p.id == prompt_id)

    @property
    def protocol_id(self) -> str:
        return f"{self.fixture_id}/{self.fixture_version}"

    def seed(self, assignment_id: str) -> int:
        """Assignment seed. A repetition reuses it: a measured repetition is the same execution, not a new sample."""
        return self.seed_policy.seed_for(protocol_id=self.protocol_id, assignment_id=assignment_id, attempt_number=1)

    def sampling_params(self, cap: int) -> SamplingParams:
        s = self.sampling
        return SamplingParams(temperature=s["temperature"], top_p=s["top_p"], top_k=int(s["top_k"]),
                              max_new_tokens=cap)

    @property
    def capped_emissions(self) -> int:
        return sum(p.cap for p in self.prompts)


def manifest_digest(m: Any) -> str:
    """Digest of the complete content, with the EXPANDED text of every prompt (so construction code is covered too)."""
    data = m.model_dump(mode="json", exclude={"manifest_sha256"})
    for row, p in zip(data["prompts"], m.prompts):
        row["raw_sha256"] = p.raw_sha256
    return content_digest(data)


def check_approved_design(m: FixtureManifest) -> None:
    """The approved composition of the 32-prompt suite (miniature test fixtures are not subject to it)."""
    problems = []
    per = Counter(p.category for p in m.prompts)
    if per != {c: 4 for c in CATEGORIES}:
        problems.append(f"categories {dict(per)}")
    if Counter(p.cap for p in m.prompts) != APPROVED_CAPS or m.capped_emissions != APPROVED_CAPPED_EMISSIONS:
        problems.append(f"caps {dict(Counter(p.cap for p in m.prompts))}, {m.capped_emissions} capped emissions")
    cal = m.partition("calibration")
    if Counter(p.category for p in cal) != {c: 1 for c in CATEGORIES} or len(m.partition("qualification")) != 24:
        problems.append("one calibration prompt per category and 24 qualification prompts")
    longest = max(p.cap for p in cal)
    if any(p.partition != "qualification" for p in m.prompts if p.cap >= 8192) or longest >= 8192:
        problems.append("the longest cases belong to qualification")
    if problems:
        raise SchemaError("the fixture departs from the approved design: " + "; ".join(problems))


def load_manifest(path: Optional[Path] = None, *, approved: bool = True) -> FixtureManifest:
    from ...config.loader import parse_config

    m = parse_config(Path(path) if path else find_config_dir() / "validation" / MANIFEST_NAME, FixtureManifest)
    if approved:
        check_approved_design(m)
    return m


class PartitionedOutcomes:
    """Offline mechanics of the calibration/qualification separation: results are filed by prompt, calibration code
    sees calibration results only, and qualification results open only after that, under the criteria frozen beforehand.

    Results are copied when they are recorded and copied again when they are read, so no caller holds a reference to a
    stored one. After a legitimate opening, qualification may be read any number of times: every read needs the same
    criteria and returns the same content. Partitions and criteria are fixed at construction.

    It holds SYNTHETIC results only. A real qualification additionally needs the owner's review after calibration and
    a verified authorization, neither of which this class can represent."""

    def __init__(self, manifest: FixtureManifest, frozen_criteria_sha256: str):
        self._partition: Mapping[str, str] = MappingProxyType({p.id: p.partition for p in manifest.prompts})
        self._criteria = frozen_criteria_sha256
        self._results: dict[str, Any] = {}
        self._calibration_closed = False

    @property
    def frozen_criteria_sha256(self) -> str:
        return self._criteria

    @property
    def partitions(self) -> Mapping[str, str]:
        """Prompt id -> partition; read-only."""
        return self._partition

    def _read(self, partition: str) -> dict[str, Any]:
        return copy.deepcopy({k: v for k, v in self._results.items() if self._partition[k] == partition})

    def record(self, prompt_id: str, result: Any) -> None:
        if prompt_id not in self._partition:
            raise SchemaError(f"{prompt_id} is not part of the frozen fixture")
        if prompt_id in self._results:
            raise SchemaError(f"{prompt_id}: a recorded result is never replaced")
        if self._calibration_closed and self._partition[prompt_id] == "calibration":
            raise SafetyGateError("calibration is closed")
        self._results[prompt_id] = copy.deepcopy(result)

    def calibration(self) -> dict[str, Any]:
        return self._read("calibration")

    def close_calibration(self) -> None:
        missing = [k for k, v in self._partition.items() if v == "calibration" and k not in self._results]
        if missing:
            raise SafetyGateError(f"calibration is incomplete: {missing}")
        self._calibration_closed = True

    def qualification(self, criteria_sha256: str) -> dict[str, Any]:
        if not self._calibration_closed:
            raise SafetyGateError("qualification results stay sealed until calibration is closed")
        if criteria_sha256 != self._criteria:
            raise SafetyGateError("the criteria changed after they were frozen: qualification results stay sealed (a "
                                  "relaxation needs owner review and independent evidence)")
        return self._read("qualification")
