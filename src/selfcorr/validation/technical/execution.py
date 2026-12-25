"""What one technical execution is, and what is still unresolved about it (TV-I2.1; TV-I2.2).

:class:`PretrainedExecutionPlan` is a PLANNING document. A part that nobody established is ``None`` and is listed by
``unresolved``; a filled-in digest is a declaration, not a verification. What an environment really is comes from an
:class:`ObservedEnvironment`, which :mod:`.preflight` fills from its own inspection, and :func:`execution_problems`
compares the two. Even a match authorizes nothing: :func:`require_executable` also needs a
:class:`~selfcorr.generation.authority.TechnicalAuthority` whose owner-signed plan names exactly this document. The
offline model authorization and the offline workload limits are separate and unchanged.

:class:`SyntheticExecutionPlan` is the same document for an offline test of the same code. It has another version, so
its digest never equals one of a pretrained plan, and only a synthetic authority accepts it.

``execution_mode`` (TV-1-P3) says that a document is executed under a researcher's launch instead of a signature. It is part
of the digest, so a document prepared for one mode is stale in the other. Managed documents do not have the field."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, ClassVar, Literal, Mapping, Optional

from pydantic import Field, model_serializer, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import Hex40, NonNegStrictInt, PosStrictInt, Sha256Hex, TokenId, portable_relpath
from ...contracts.execution_plan import ExecutionMode
from ...contracts.operation_readiness import InfrastructureTrack
from ...contracts.purpose import ExecutionIdentity
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .plan import CONTEXT_LIMIT, GENERATION_LIMIT, NATURAL_PROMPT_LIMIT


class FileEntry(ContractModel):
    path: str
    size_bytes: NonNegStrictInt
    sha256: Sha256Hex


class FileInventory(ContractModel):
    """A declared inventory. :func:`inventory_problems` compares it with files that are actually there."""

    files: tuple[FileEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "FileInventory":
        paths = [f.path for f in self.files]
        if paths != sorted(set(paths)) or any(portable_relpath(p) != p for p in paths):
            raise ValueError("an inventory lists portable relative paths once, in order")
        return self

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def inventory_problems(inventory: FileInventory, root: Path) -> list[str]:
    """Hashes the local files below ``root``; missing, additional and changed ones are reported. Loads nothing."""
    root, out = Path(root), []
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    out += [f"{p}: not listed" for p in sorted(present - {f.path for f in inventory.files})]
    for f in inventory.files:
        if f.path not in present:
            out.append(f"{f.path}: missing")
            continue
        h, size = hashlib.sha256(), 0
        with open(root / f.path, "rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
                size += len(chunk)
        if (size, h.hexdigest()) != (f.size_bytes, f.sha256):
            out.append(f"{f.path}: content differs")
    return out


class SpecialTokens(ContractModel):
    """Taken from a verified tokenizer configuration, never from convention. ``bos_id`` is one exact id (F1)."""

    bos_id: TokenId
    eos_ids: tuple[TokenId, ...] = Field(min_length=1)
    all_special_ids: tuple[TokenId, ...]

    @model_validator(mode="after")
    def _check(self) -> "SpecialTokens":
        for ids in (self.eos_ids, self.all_special_ids):
            if list(ids) != sorted(set(ids)):
                raise ValueError("special ids are listed once, in order")
        if not {self.bos_id, *self.eos_ids} <= set(self.all_special_ids):
            raise ValueError("BOS and every end-of-sequence id are special ids")
        return self


class Workload(ContractModel):
    """Limits of one physical execution. The future technical envelope is wider than what may run offline, and naming
    a value here permits nothing. ``allocated_context`` is what the device cache really reserves."""

    natural_prompt_tokens: NonNegStrictInt
    controlled_context_tokens: NonNegStrictInt = 0
    generated_positions: PosStrictInt
    allocated_context: Optional[PosStrictInt] = None
    batch_rows: PosStrictInt = 1

    @model_validator(mode="after")
    def _check(self) -> "Workload":
        if self.natural_prompt_tokens > NATURAL_PROMPT_LIMIT or self.generated_positions > GENERATION_LIMIT:
            raise ValueError(f"beyond the technical envelope of {NATURAL_PROMPT_LIMIT} prompt tokens and "
                             f"{GENERATION_LIMIT} generated positions")
        if self.natural_prompt_tokens + self.controlled_context_tokens == 0:
            raise ValueError("an execution starts from at least one token")
        if self.context > CONTEXT_LIMIT or (self.allocated_context or 0) > CONTEXT_LIMIT:
            raise ValueError(f"beyond the technical context of {CONTEXT_LIMIT}")
        if self.allocated_context is not None and self.allocated_context < self.context:
            raise ValueError("the allocated context does not hold the workload")
        return self

    @property
    def context(self) -> int:
        return self.natural_prompt_tokens + self.controlled_context_tokens + self.generated_positions

    def offline_problems(self) -> list[str]:
        """Against the engine's own offline limits, which this contract reads and never changes."""
        from ...generation.engine import OFFLINE_WORKLOAD_LIMITS as limit

        return [f"{k}: {got} exceeds the offline limit {limit[k]}" for k, got in (
            ("max_prompt_tokens", self.natural_prompt_tokens + self.controlled_context_tokens),
            ("max_new_tokens", self.generated_positions), ("max_batch_rows", self.batch_rows)) if got > limit[k]]


class EnvironmentIdentity(ContractModel):
    """Everything a run depends on outside its workload. ``None``: not established."""

    model_files_sha256: Optional[Sha256Hex] = None
    tokenizer_files_sha256: Optional[Sha256Hex] = None
    special_tokens: Optional[SpecialTokens] = None
    prompt_template_sha256: Optional[Sha256Hex] = None
    implementation_commit: Optional[Hex40] = None
    software_sha256: Optional[Sha256Hex] = None        # locked packages, driver and kernel versions
    device: Optional[str] = Field(default=None, min_length=1)
    device_memory_bytes: Optional[PosStrictInt] = None
    attention_backend: Optional[str] = Field(default=None, min_length=1)


class ObservedEnvironment(EnvironmentIdentity):
    """What a runner found by inspecting the files and the process it runs in. Only a runner can produce a true one;
    the contract cannot tell, which is why a match alone never permits an execution."""

    observed_by: str = Field(min_length=1)


class PretrainedExecutionPlan(ContractModel):
    PURPOSE: ClassVar[str] = "technical_validation"

    version: Literal["tv-execution/1"] = "tv-execution/1"
    execution: ExecutionIdentity
    operation: Literal["bounded_pretrained_generation_validation", "bounded_pretrained_validation",
                       "original_activation_capture", "execution_configuration_validation"]
    infrastructure_track: InfrastructureTrack = "target_shared_pool"
    technical_plan_sha256: Sha256Hex
    case_ids: tuple[str, ...] = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_revision: Hex40
    tokenizer_revision: Hex40
    architecture_sha256: Sha256Hex
    precision: Literal["bf16"] = "bf16"
    kv_cache: Literal["transformers DynamicCache"] = "transformers DynamicCache"
    devices: Literal[1] = 1
    generation_config_sha256: Sha256Hex
    capture_config_sha256: Sha256Hex
    numerical_policy_sha256: Sha256Hex
    reference_policy_sha256: Sha256Hex
    workload: Workload
    environment: EnvironmentIdentity = EnvironmentIdentity()
    resource_allocation_sha256: Optional[Sha256Hex] = None
    authorization_plan_id: Optional[str] = Field(default=None, pattern=r"^xplan_[0-9a-f]{24}$")
    execution_mode: Optional[ExecutionMode] = None

    @model_serializer(mode="wrap")
    def _omit(self, handler) -> dict[str, Any]:
        data = handler(self)
        if data.get("execution_mode", 0) is None:
            del data["execution_mode"]
        return data

    @model_validator(mode="after")
    def _check(self) -> "PretrainedExecutionPlan":
        if self.execution.purpose != self.PURPOSE:
            raise ValueError("this contract describes technical validation only")
        if list(self.case_ids) != sorted(set(self.case_ids)):
            raise ValueError("cases are listed once, in order")
        fed = self.execution.input_origin in ("controlled_incremental_feed", "controlled_prefilled_context")
        if self.execution.input_origin == "natural_sampled" and self.workload.controlled_context_tokens:
            raise ValueError("a naturally sampled execution has no controlled context")
        if fed and self.workload.natural_prompt_tokens:
            raise ValueError("a controlled execution starts from controlled context, not from a natural prompt")
        return self

    @property
    def sha256(self) -> str:
        """Covers purpose, origin and every dependency; what was bound to another value is stale."""
        return content_digest(self.model_dump(mode="json"))

    @property
    def binding_sha256(self) -> str:
        """What the owner signs: everything except the id of the signed plan, which exists only afterwards."""
        return content_digest(self.model_dump(mode="json", exclude={"authorization_plan_id"}))

    def policies(self, **more: str) -> dict[str, str]:
        """The entries an owner-signed plan needs to authorize this document."""
        return {"technical_execution_sha256": self.binding_sha256, "technical_plan_sha256": self.technical_plan_sha256,
                **more}

    @property
    def unresolved(self) -> list[str]:
        out = [f"environment.{k}" for k, v in self.environment if v is None]
        out += [k for k in ("resource_allocation_sha256", "authorization_plan_id") if getattr(self, k) is None]
        return out + (["workload.allocated_context"] if self.workload.allocated_context is None else [])


class SyntheticExecutionPlan(PretrainedExecutionPlan):
    """An offline test of the execution path on a random-weight fixture. It describes no pretrained execution."""

    PURPOSE: ClassVar[str] = "synthetic_test"

    version: Literal["tv-execution-synthetic/1"] = "tv-execution-synthetic/1"               # type: ignore[assignment]
    precision: Literal["fp32", "bf16"] = "bf16"                                             # type: ignore[assignment]


def execution_problems(plan: PretrainedExecutionPlan, observed: Optional[ObservedEnvironment]) -> list[str]:
    """Unresolved parts and differences between the plan and an observation. Both are validated again from content."""
    try:
        kind = SyntheticExecutionPlan if type(plan) is SyntheticExecutionPlan else PretrainedExecutionPlan
        plan = kind.model_validate(plan.model_dump(mode="json"))
        observed = observed if observed is None else ObservedEnvironment.model_validate(observed.model_dump(mode="json"))
    except (ValueError, AttributeError) as exc:
        raise SchemaError(f"not a valid execution plan or observation: {exc}") from None
    out = [f"unresolved: {k}" for k in plan.unresolved]
    if observed is None:
        return out + ["nothing was observed: the plan is a declaration"]
    for k, want in plan.environment:
        got = getattr(observed, k)
        if want is not None and got != want:
            out.append(f"{k}: planned {want!r}, observed {got!r}")
    return out


def authority_problems(plan: PretrainedExecutionPlan, authority) -> list[str]:
    """Why ``authority`` does not cover this document now. The signed plan is verified again."""
    from ...generation.authority import TechnicalAuthority

    if type(authority) is not TechnicalAuthority:
        return ["no technical authorization can be verified"]
    if authority.synthetic != (type(plan) is SyntheticExecutionPlan):
        return ["a synthetic identity executes synthetic plans, and nothing else does"]
    if authority.mode != plan.execution_mode:
        return [f"the document is for {plan.execution_mode or 'managed'} execution, the authority for {authority.mode or 'managed'} "
                "execution: another mode needs its own preparation"]
    problems = authority.problems()
    if problems:
        return [f"no technical authorization: {p}" for p in problems]
    signed, want = authority.approval.plan, plan.policies()
    out = [f"the signed plan names another {k}" for k, v in want.items() if signed.policies.get(k) != v]
    if plan.authorization_plan_id != signed.plan_id:
        out.append("the document names another signed plan")
    bound: Mapping[str, object] = {"operation": signed.operation, "model_id": signed.bound.model_id,
                                   "model_revision": signed.bound.model_revision,
                                   "tokenizer_revision": signed.bound.tokenizer_revision,
                                   "infrastructure_track": signed.infrastructure_track}
    return out + [f"the signed plan covers {k} {v!r}, not {getattr(plan, k)!r}" for k, v in bound.items()
                  if v != getattr(plan, k)]


def require_executable(plan: PretrainedExecutionPlan, observed: Optional[ObservedEnvironment] = None,
                       authority=None) -> None:
    """Raises with everything that is missing. Only the runner's own observation belongs here: an observation somebody
    else wrote down is a declaration (:func:`~.preflight.observe`)."""
    problems = execution_problems(plan, observed) + authority_problems(plan, authority)
    if problems:
        raise SafetyGateError("pretrained execution refused: " + "; ".join(problems))
