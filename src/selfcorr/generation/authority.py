"""Permission to execute one verified model for technical validation, checked again before every use (TV-I2.2; G2).

Until now one kind of model could run: a random-weight fixture of this process
(:func:`~.models.authorize_offline_model`). :func:`authorize_model` adds exactly one other kind, a model that
:func:`~selfcorr.validation.technical.preflight.load_verified_model` read from verified local files under a
:class:`TechnicalAuthority`. The decoding engine, the capture observer and the reference forwards all ask the same
question of the same model object; no caller hands them a flag, a callback or a purpose.

A :class:`TechnicalAuthority` holds an owner-signed ``technical_validation`` plan and re-establishes it at every check:
the content of the plan, the trusted identity, the period of validity, revocation and the exact execution context. Only
the signature arithmetic of an unchanged text is not repeated. There are two identities and nothing in between:

* production: the fixed trust directory of the machine. None is enrolled, so this path refuses;
* synthetic test: a disposable identity. It verifies ``synthetic_test`` plans only and can execute nothing except an
  unchanged random-weight fixture, on the CPU, within the offline limits.

A third way to hold one exists since TV-1-P3: ``workspace``, the directory of a researcher who launched exactly this plan
(:mod:`selfcorr.authorization.researcher`). It needs no signature and no machine-wide identity; the period, the withdrawal,
the context and every later check are the same. Whether it is synthetic follows from the workspace itself, never from an
argument, and a workspace never verifies a signed plan nor a trust directory a launch.

This constrains the supported interfaces. Code with unrestricted access to the process can bypass any check inside it."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from ..authorization.researcher import ResearcherWorkspace, load_workspace
from ..authorization.trust import TrustConfiguration, TrustRefused, load_production_trust, load_synthetic_trust
from ..authorization.verify import AuthorizationRefused, context_problems, validity_problems, verify_approval
from ..contracts.execution_plan import RESEARCHER, ExecutionPlan, ResearcherLaunch, SignedApproval, signing_text
from ..contracts.operation_readiness import OperationContext
from ..errors import SafetyGateError
from .models import authorize_offline_model

TECHNICAL_PURPOSE = "technical_validation"
# The approved technical envelope. A controlled context may fill what a natural prompt may not; both share the total.
TECHNICAL_WORKLOAD_LIMITS = {"max_batch_rows": 32, "max_new_tokens": 32768, "max_prompt_tokens": 4096,
                             "max_context_tokens": 36864}


class TechnicalAuthority:
    """``synthetic_trust`` names a disposable test identity; without it only the production identity counts.
    ``workspace`` names the directory of researcher-controlled execution instead; both together are refused.
    ``clock`` is a test seam that every real execution ignores. ``accounting_only`` identifies an execution whose
    approval has ended, so that finished work can still be accounted for; it permits nothing."""

    def __init__(self, approval: Union[SignedApproval, ResearcherLaunch], context: OperationContext, *,
                 synthetic_trust: Optional[Path] = None, clock: Optional[Callable[[], datetime]] = None,
                 accounting_only: bool = False, workspace: Optional[Path] = None):
        if synthetic_trust is not None and workspace is not None:
            raise AuthorizationRefused(["one execution has one governance: a trust directory or a researcher workspace"])
        self._approval, self._directory, self._clock, self._workspace = approval, synthetic_trust, clock, workspace
        self._synthetic = synthetic_trust is not None if workspace is None else \
            load_workspace(workspace).purpose == "synthetic_test"
        self._context = context.model_dump_json() if isinstance(context, OperationContext) else None
        self._verified: Optional[str] = None
        self._accounting_only = bool(accounting_only)
        if self._accounting_only:
            verify_approval(approval, self.trust(), now=self.now(), completed_work_only=True,
                            production_purpose=TECHNICAL_PURPOSE)
        else:
            self.check()

    @property
    def accounting_only(self) -> bool:
        return self._accounting_only

    @property
    def synthetic(self) -> bool:
        return self._synthetic

    @property
    def mode(self) -> Optional[str]:
        """``researcher_controlled``, or ``None`` for the managed identities. Plans and documents state the same."""
        return None if self._workspace is None else RESEARCHER

    @property
    def approval(self) -> Union[SignedApproval, ResearcherLaunch]:
        return self._approval

    @property
    def context(self) -> OperationContext:
        return OperationContext.model_validate_json(self._context or "null")

    def trust(self) -> Union[TrustConfiguration, ResearcherWorkspace]:
        """Read again from its directory: a replaced identity does not inherit an earlier verification."""
        if self._workspace is not None:
            found = load_workspace(self._workspace)
            if (found.purpose == "synthetic_test") != self._synthetic:
                raise TrustRefused("the researcher workspace changed its purpose")
            return found
        return load_production_trust() if self._directory is None else load_synthetic_trust(self._directory)

    def now(self) -> Optional[datetime]:
        return self._clock() if self._clock and self.synthetic else None

    def check(self) -> ExecutionPlan:
        """The plan, if it is authentic, in force and about this execution at this moment. Raises otherwise."""
        if self._accounting_only:
            raise AuthorizationRefused(["this authority only accounts for finished work; it starts nothing"])
        if self._context is None:
            raise AuthorizationRefused(["no operation context: what would run is not stated"])
        trust, approval = self.trust(), self._approval
        key = None
        if isinstance(approval, SignedApproval) and isinstance(trust, TrustConfiguration):
            key = hashlib.sha256("\x1f".join((signing_text(approval.plan), approval.signature, trust.identity,
                                              trust.allowed_signers, trust.purpose)).encode("utf-8")).hexdigest()
        if key is None or key != self._verified:
            plan = verify_approval(approval, trust, now=self.now(), production_purpose=TECHNICAL_PURPOSE)
            self._verified = key
        else:
            plan = ExecutionPlan.model_validate(approval.plan.model_dump(mode="json"))
            late = validity_problems(plan, trust, now=self.now())
            if late:
                raise AuthorizationRefused(late)
        other = context_problems(plan, self.context)
        if other:
            raise AuthorizationRefused([f"the approved plan does not cover this execution: {x}" for x in other])
        return plan

    def problems(self) -> list[str]:
        try:
            self.check()
        except AuthorizationRefused as exc:
            return list(exc.problems)
        except SafetyGateError as exc:                 # e.g. no enrolled identity, or an unreadable revocation list
            return [str(exc)]
        return []


# -- verified models ----------------------------------------------------------------------------------------------------


def _structure(model) -> tuple:
    """Identity of every weight without reading it: place, shape, dtype, device and the in-place version counter."""
    return tuple((n, t.data_ptr(), tuple(t.shape), str(t.dtype), str(t.device), t._version)
                 for n, t in model.state_dict(keep_vars=True).items())


@dataclass(frozen=True)
class VerifiedModel:
    """What is known about one loaded model. Only the gated loader registers one."""

    authority: TechnicalAuthority
    model_files_sha256: str
    weights_sha256: str                                # content digest after loading
    structure: tuple
    attention: str

    def limits(self) -> dict[str, int]:
        from .engine import OFFLINE_WORKLOAD_LIMITS

        if not self.authority.synthetic:
            return dict(TECHNICAL_WORKLOAD_LIMITS)
        return {k: min(v, OFFLINE_WORKLOAD_LIMITS.get(k, v)) for k, v in TECHNICAL_WORKLOAD_LIMITS.items()}


_VERIFIED: Any = None


def _registry():
    global _VERIFIED
    if _VERIFIED is None:
        import weakref

        _VERIFIED = weakref.WeakKeyDictionary()
    return _VERIFIED


def _register_verified(model, authority: TechnicalAuthority, *, model_files_sha256: str) -> VerifiedModel:
    """For :func:`~selfcorr.validation.technical.preflight.load_verified_model` only."""
    from .models import _weights_fingerprint

    if type(authority) is not TechnicalAuthority:
        raise SafetyGateError("a verified model belongs to a technical authority")
    authority.check()
    if authority.synthetic:
        authorize_offline_model(model)
    record = VerifiedModel(authority, model_files_sha256, _weights_fingerprint(model), _structure(model),
                           str(getattr(model.config, "_attn_implementation", None)))
    _registry()[model] = record
    return record


def verified_model(model) -> Optional[VerifiedModel]:
    try:
        return _registry().get(model)
    except TypeError:
        return None


def authorize_model(model):
    """Fail closed unless ``model`` may run NOW: an unchanged offline fixture, or a model from verified files whose
    authority still holds. The returned record is the same object as long as the permission is the same."""
    record = verified_model(model)
    if record is None:
        return authorize_offline_model(model)
    record.authority.check()
    if record.authority.synthetic:
        authorize_offline_model(model)                 # a test identity never reaches anything but a fixture
    elif _structure(model) != record.structure:
        raise SafetyGateError("model execution refused: the weights or their placement changed after loading")
    if str(getattr(model.config, "_attn_implementation", None)) != record.attention:
        raise SafetyGateError("model execution refused: another attention implementation than the verified one")
    return record


def verify_weights(model) -> None:
    """The complete content digest against the one taken after loading. It reads every weight, so an execution does it
    at its boundaries and not per forward; :func:`authorize_model` does the cheap part every time."""
    from .models import _weights_fingerprint

    record = verified_model(model)
    if record is None:
        raise SafetyGateError("not a model from verified files")
    if _weights_fingerprint(model) != record.weights_sha256:
        raise SafetyGateError("the weights in memory are not the ones that were loaded")


def workload_problems(record: Any, model, requests: Sequence[Any]) -> list[str]:
    """Why this batch exceeds what a verified model may be given. A batch is left-padded to its longest prompt, so the
    cache really allocates that width for every row."""
    if not isinstance(record, VerifiedModel):
        raise SafetyGateError("not a model from verified files")
    lim, out = record.limits(), []
    if len(requests) > lim["max_batch_rows"]:
        out.append(f"{len(requests)} rows, at most {lim['max_batch_rows']}")
    for r in requests:
        n, cap = len(r.prompt_token_ids), r.sampling.max_new_tokens
        if r.generation_kind == "natural" and n > lim["max_prompt_tokens"]:
            out.append(f"{r.sequence_id}: a natural prompt of {n} tokens, at most {lim['max_prompt_tokens']}")
        if cap > lim["max_new_tokens"]:
            out.append(f"{r.sequence_id}: a cap of {cap}, at most {lim['max_new_tokens']}")
    width = max(len(r.prompt_token_ids) for r in requests)
    context = width + max(r.sampling.max_new_tokens for r in requests)
    positions = getattr(model.config, "max_position_embeddings", None)
    if context > lim["max_context_tokens"]:
        out.append(f"{context} allocated context columns, at most {lim['max_context_tokens']}")
    if not isinstance(positions, int) or context - 1 > positions:
        out.append(f"{context - 1} processed positions, the model configuration allows {positions}")
    return out
