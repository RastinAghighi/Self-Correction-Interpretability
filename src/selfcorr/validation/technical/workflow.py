"""Researcher-controlled execution of one phase: inspect, prepare, run, analyze (TV-1-P3).

The researcher prepares, reads what would run, starts it on purpose and analyzes it. Every part that decides existed before:
the plan and its cases, the documents, the preflight, the ledger with its limits, the runner, the derivation of evidence and
incidents. This module puts them in order and holds no numerical rule, no limit and no accounting of its own.

Four steps stay apart, and none of them starts the next:

* **inspect** (inside ``prepare``) - :func:`~.preflight.inspect_environment`: facts of an environment that already exists.
  It needs no authorization, because it loads nothing, and grants none;
* :func:`prepare` - a :class:`RunManifest` with everything that identifies the execution. What nobody established is
  listed as unresolved, and an unresolved manifest is never executed;
* :func:`run` - only with ``execute=True``. It builds the manifest AGAIN from the actual files, sources and machine and refuses
  any difference; then admission; then one recorded launch for each execution document, in the order that the plan and its
  dependencies give (:func:`schedule`) and no file; then the existing runner, which observes and checks everything once
  more. What the provider reports is written down first of all, so that no refusal forgets what a machine has cost;
* :func:`analyze` - reads durable evidence, recomputes the comparisons and derives the incidents. It generates nothing.

Whether something is synthetic follows from the workspace and the execution documents. No argument says it, and nothing here
switches a check off."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Mapping, Optional, Sequence, Union

from pydantic import Field, model_validator

from ...authorization import researcher as W
from ...authorization.liabilities import NO_ACCELERATOR, NOT_ACCELERATED, UNCONFIRMED, VOLUME, Liabilities, whole_seconds
from ...authorization.trust import TrustRefused
from ...contracts.base import ContractModel
from ...contracts.common import PosStrictInt, RecordProvenance, Sha256Hex
from ...contracts.execution_plan import RESEARCHER, ResearcherDecision, ResearcherLaunch, build_plan
from ...contracts.operation_readiness import EvidenceBinding, OperationContext
from ...errors import SafetyGateError, SchemaError, SelfCorrError
from ...storage.ids import content_digest
from . import BANNER
from . import numerics as N
from .artifacts import ArtifactManifest, load_artifacts
from . import qualification as Q
from .assignments import TechnicalAssignments
from .calibration import EquivalenceCalibration
from .campaign import CampaignConfiguration, approved_campaign
from .campaign_ledger import CampaignLedger
from .execution import EnvironmentIdentity, FileInventory, PretrainedExecutionPlan, SyntheticExecutionPlan
from .environment import EnvironmentSpec, environment_problems, load_environment
from .fixture import FixtureManifest
from .inspection import SMOKE, smoke_documents
from .monitor import HostMonitor, Observation, Readings, missing_safeguards, observe as look
from .plan import PlannedCase, TechnicalPlan
from .preflight import DeviceFacts, Inspection, implementation_commit, inspect_environment
from .resources import (AllocationQuote, PriceQuote, ResourcePolicy, SupervisedPolicy, SupervisedQuote, accounting_of, allocation_problems,
                        approved_resources, exposure_of, exposure_problems, loading_problems, longest_guarantee, machine_terms, observed_rate, quote_problems,
                        shared_allowance, shutdown_problems, terms_of, volume_terms)
from .provider import ProviderUnavailable, ProvisioningEvidence, RunpodMonitor, WrongAnswer, load_binding
from .storage_check import check_storage, filesystem_identity
from .supplement import LongDecodeSupplement
from .work import PlannedWork

PHASES = (SMOKE,)                                      # the phases with approved limits; another one needs its own increment
LAUNCH_HOURS = 4                                       # how long one launch stays in force; the limits end it much earlier
CAMPAIGN = "tvc-technical-validation"
NO_BOUNDARY = "none applies to this phase"
SYNTHETIC, REAL = "synthetic testing (researcher-controlled workflow)", "researcher-controlled"


class NotRequested(SafetyGateError):
    """Nothing was started, because nobody asked for it."""


class WorkflowRefused(SafetyGateError):
    def __init__(self, what: str, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__(f"{what}:\n  - " + "\n  - ".join(self.problems))


@dataclass
class PhaseInputs:
    """What a phase consists of, and where its files are. The frozen parts come from the repository; ``None`` means that a part
    does not exist yet. ``clock`` and ``synthetic_commit`` are refused or ignored by every real workspace."""

    phase: str
    manifest: FixtureManifest
    plan: TechnicalPlan
    supplement: Optional[LongDecodeSupplement]
    calibration: Optional[EquivalenceCalibration]
    work: PlannedWork
    configuration: CampaignConfiguration
    policy: ResourcePolicy
    documents: dict[str, PretrainedExecutionPlan]      # without an environment; their order means nothing
    storage_config: Any
    architecture: Mapping[str, Any]
    model_config: Any
    monitor: Any
    campaign_id: str = CAMPAIGN
    planned_prompt_tokens: Optional[Mapping[str, int]] = None
    workspace: Optional[Path] = None
    output: Optional[Path] = None                      # activation store and results, outside the repository
    model_dir: Optional[Path] = None
    tokenizer_dir: Optional[Path] = None
    quote: Optional[PriceQuote] = None
    artifacts: Optional[ArtifactManifest] = None       # the published files of the model; a real phase always has them
    provisioned: Optional[ProvisioningEvidence] = None      # what a person saw about this allocation
    environment: Optional[EnvironmentSpec] = None      # what the software and the accelerator have to be; a real phase always has one
    standard_storage_boundary: Optional[str] = None    # a decision of the researcher, stated and never assumed
    device: Optional[Callable[[], DeviceFacts]] = None  # asks an already provisioned machine; passed on purpose
    clock: Optional[Callable[[], datetime]] = None
    synthetic_commit: Optional[str] = None
    fault: Optional[Callable[[str], None]] = None      # test seam of the runner and the ledger
    cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def cases(self) -> dict[str, PlannedCase]:
        return {c.case_id: c for c in self.plan.cases if c.phase == self.phase}


def tv1_inputs(*, workspace: Optional[Path] = None, output: Optional[Path] = None, model_dir: Optional[Path] = None,
               tokenizer_dir: Optional[Path] = None, quote: Optional[PriceQuote] = None, standard_storage_boundary: Optional[str] = None,
               device: Optional[Callable[[], DeviceFacts]] = None, pod: Optional[str] = None,
               provisioned: Optional[ProvisioningEvidence] = None) -> PhaseInputs:
    """The real TV-1 from the frozen files of this repository. It takes no other plan, limit, monitor or clock. ``pod`` names the
    rented Pod on which this process runs; it is asked only through the reviewed binding."""
    from ...activations.store.sink import CaptureStorageConfig
    from ...config.registry import Registry
    from .fixture import load_manifest
    from .plan import build_plan as technical_plan
    from .reference import HYBRID
    from .supplement import load_supplement

    home = output if output is not None and output.is_dir() else Path(".")
    binding = None if pod is None else load_binding()
    if pod is not None and binding is None:
        raise SafetyGateError("no reviewed binding says how the provider's answers are read (configs/validation/tv_provider_binding.yaml); "
                              "the Pod is not asked")
    m = load_manifest()
    plan, s = technical_plan(m, reference_policy=HYBRID), load_supplement(m)
    configuration, calibration = approved_campaign(m, plan, s)
    model = Registry.load().model(m.subject_model)
    documents = {k: PretrainedExecutionPlan.model_validate({**d.model_dump(mode="json"), "execution_mode": RESEARCHER})
                 for k, d in smoke_documents(m, plan).items()}
    return PhaseInputs(
        phase=SMOKE, manifest=m, plan=plan, supplement=s, calibration=calibration,
        work=PlannedWork(plan, s, calibration, checkpoint_seed=m.checkpoint_seed), configuration=configuration,
        policy=approved_resources(m, plan, configuration), documents=documents, storage_config=CaptureStorageConfig.provisional_offline(),
        architecture=model.architecture.model_dump(mode="json"), model_config=model,                  # type: ignore[union-attr]
        monitor=HostMonitor(home) if binding is None else RunpodMonitor(home, binding, str(pod), provisioned=provisioned),
        environment=load_environment(), artifacts=load_artifacts(), provisioned=provisioned,
        planned_prompt_tokens={c.case_id.removeprefix("natural-"): c.natural_prompt_tokens for c in plan.cases
                               if c.phase == SMOKE and c.group == "natural"},
        workspace=workspace, output=output, model_dir=model_dir, tokenizer_dir=tokenizer_dir, quote=quote,
        standard_storage_boundary=standard_storage_boundary, device=device)


# -- the manifest ---------------------------------------------------------------------------------------------------------------


NEW_IN_3 = ("artifact_manifest_sha256", "provisioning", "storage")


class RunManifest(ContractModel):
    """One frozen, reproducible execution of one phase. It is *planned* and, where files or a machine were looked at,
    *observed*. It is verified only when :func:`run` finds the same again, authorized only by a recorded launch, and
    nothing in it is an empirical result."""

    # 2 (TV-1-P4): the accounting of a rented machine and the environment. 3 (TV-1-P5): the published files, the evidence of the allocation
    # and the filesystems. The second one can still be read, with the digest that it had; nothing is prepared, started or continued with it
    version: Literal["tv-run-manifest/2", "tv-run-manifest/3"] = "tv-run-manifest/3"
    phase: str = Field(min_length=1)
    execution_mode: Literal["researcher_controlled"] = "researcher_controlled"
    synthetic: bool
    campaign_id: str
    accounting_id: Optional[str]                       # the cumulative history that it is charged to
    fixture_sha256: Sha256Hex
    technical_plan_sha256: Sha256Hex
    supplement_sha256: Optional[Sha256Hex]
    calibration_sha256: Optional[Sha256Hex]
    numerical_policy_sha256: Sha256Hex
    reference_policy_sha256: Sha256Hex
    procedure_sha256: Sha256Hex
    campaign_configuration_sha256: Sha256Hex
    resource_policy_sha256: Sha256Hex
    storage_config_sha256: Sha256Hex
    engine: str
    quote: Optional[Annotated[Union[SupervisedQuote, AllocationQuote, PriceQuote], Field(discriminator="version")]]
    provider_accounting_sha256: Optional[Sha256Hex]    # with the quotation of one allocation; no automatic retry then
    environment_spec_sha256: Optional[Sha256Hex]
    artifact_manifest_sha256: Optional[Sha256Hex] = None
    provisioning: Optional[ProvisioningEvidence] = None
    storage: Optional[dict[str, dict[str, Optional[str]]]] = None    # place -> the filesystem it was prepared on; none stands for another
    standard_storage_boundary: Optional[Literal["none applies to this phase"]]
    criteria_decision: Optional[str]                   # recorded before the first observation (D-349)
    model_files: Optional[FileInventory]
    tokenizer_files: Optional[FileInventory]
    software: Optional[dict[str, str]]
    prompt_tokens: dict[str, PosStrictInt]
    prompt_ids_sha256: Optional[Sha256Hex]
    documents: dict[str, Annotated[Union[PretrainedExecutionPlan, SyntheticExecutionPlan], Field(discriminator="version")]]

    @model_validator(mode="after")
    def _check(self) -> "RunManifest":
        if not self.documents:
            raise ValueError("a manifest names what it executes")
        if self.version == "tv-run-manifest/2" and any(getattr(self, k) is not None for k in NEW_IN_3):
            raise ValueError("a manifest of the second version does not have these fields")
        if isinstance(self.quote, AllocationQuote) != (self.provider_accounting_sha256 is not None):
            raise ValueError("the quotation of one allocation and its accounting belong together")
        for k, d in self.documents.items():
            if (type(d) is SyntheticExecutionPlan) != self.synthetic or d.execution_mode != RESEARCHER:
                raise ValueError(f"{k}: a document of another mode")
            if d.authorization_plan_id is not None:
                raise ValueError(f"{k}: a manifest is prepared before anything is authorized")
        return self

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json", exclude=set(NEW_IN_3) if self.version == "tv-run-manifest/2" else None))

    @property
    def unresolved(self) -> list[str]:
        """What is missing for an execution. Only the launch itself may be."""
        out = [k for k in ("accounting_id", "quote", "standard_storage_boundary", "criteria_decision", "model_files", "tokenizer_files",
                           "software", "prompt_ids_sha256") if getattr(self, k) is None]
        return out + [f"{k}: {x}" for k, d in self.documents.items() for x in d.unresolved if x != "authorization_plan_id"]


def _workspace(inputs: PhaseInputs) -> tuple[Optional[W.ResearcherWorkspace], Optional[str]]:
    """(the workspace, why there is no usable accounting history)."""
    if inputs.workspace is None:
        return None, "no researcher workspace was named"
    try:
        ws = W.load_workspace(inputs.workspace)
        ws.accounting_root                             # noqa: B018 - asks the reviewed anchor
    except TrustRefused as exc:
        return None, str(exc)
    kinds = {type(d) for d in inputs.documents.values()}
    if kinds != {SyntheticExecutionPlan if ws.purpose == "synthetic_test" else PretrainedExecutionPlan}:
        return None, f"a {ws.purpose} workspace does not execute these documents"
    return ws, None


def _now(inputs: PhaseInputs, ws: Optional[W.ResearcherWorkspace]) -> datetime:
    if ws is not None and ws.purpose == "synthetic_test" and inputs.clock is not None:
        return inputs.clock()
    return datetime.now(timezone.utc)


def _synthetic(inputs: PhaseInputs) -> bool:
    return all(type(d) is SyntheticExecutionPlan for d in inputs.documents.values())


def _criteria(inputs: PhaseInputs, ws: Optional[W.ResearcherWorkspace]) -> tuple[Optional[str], list[str]]:
    """(the recorded approval of exactly the current criteria, why there is none)."""
    from ...authorization.verify import verified_decisions

    if ws is None:
        return None, ["the approval of the criteria is recorded in the researcher workspace"]
    want = Q.criteria_subject(inputs.plan, supplement=inputs.supplement, calibration=inputs.calibration, miniature=_synthetic(inputs))
    found, refused = verified_decisions(ws.decisions(), ws, now=_now(inputs, ws))
    mine = [d for d in found.values() if d.kind == "approve_criteria" and d.subject is not None and d.subject.subject_id == want.subject_id]
    if any(d.subject.outcome == "rejected" for d in mine):                                          # type: ignore[union-attr]
        return None, ["the current criteria were rejected"]
    good = sorted((d for d in mine if not Q.subject_problems(d, want)), key=lambda d: (d.decided_at, d.reconciliation_id))
    return (good[0].reconciliation_id, []) if good else (None, ["no recorded decision approves exactly the current criteria", *refused])


def _inspect(inputs: PhaseInputs) -> Inspection:
    commit = (lambda: str(inputs.synthetic_commit)) if _synthetic(inputs) and inputs.synthetic_commit else implementation_commit
    first = next(iter(inputs.documents.values()))
    return inspect_environment(
        inputs.manifest, inputs.model_config, architecture=inputs.architecture, precision=first.precision, prompt_ids=[
            c.case_id.removeprefix("natural-") for c in inputs.cases.values() if c.group == "natural"],
        planned=inputs.planned_prompt_tokens, model_dir=inputs.model_dir, tokenizer_dir=inputs.tokenizer_dir, artifacts=inputs.artifacts, commit=commit, device=inputs.device)


def _mount_problem(mount: Path) -> Optional[str]:
    """Why ``mount`` is not shown to be a place where something is mounted. ``Path.is_mount`` does not exist on Windows before
    Python 3.12, and ``os.path.ismount`` calls the root of an absent drive a mount, so the place is asked for first. Whatever
    cannot be established refuses. ``None`` says that something is mounted there, never which volume."""
    try:
        os.listdir(mount)                              # absent, inaccessible or no directory
        mounted = os.path.ismount(mount)
    except (OSError, ValueError, NotImplementedError) as exc:
        return f"it cannot be established that the volume is mounted where the evidence says ({type(exc).__name__})"
    return None if mounted else "nothing is mounted where the evidence says that the volume lies"


def _lies_on(place: Path, mount: Path) -> bool:
    """Below ``mount`` with every link resolved and, once it exists, on the same filesystem. What cannot be established does not."""
    try:
        return place.resolve().is_relative_to(mount.resolve()) and (not place.exists() or place.stat().st_dev == mount.stat().st_dev)
    except (OSError, ValueError, RuntimeError):        # RuntimeError: a loop of links
        return False


def _provisioning_problems(inputs: PhaseInputs) -> list[str]:
    """What a person has to have stated about a rented allocation, and whether it fits quotation and locations (PB11, PB13, MA26). Whether
    it fits the Pod itself is a question of the monitor, at every look."""
    q, e = inputs.quote, inputs.provisioned
    if not isinstance(q, AllocationQuote):
        return [] if _synthetic(inputs) else ["no quotation of one rented allocation, and so no evidence about it"]
    if e is None:
        return ["no evidence of how this allocation was provisioned (on demand, image, volume, mount)"] if (
            isinstance(q, SupervisedQuote) or not _synthetic(inputs)) else []
    out = [] if e.simulated == _synthetic(inputs) else ["simulated evidence and a real allocation do not belong together, nor the reverse"]
    if q.allocation_id != e.allocation_id:
        out.append("evidence and quotation are about different allocations")
    if q.volume is None or q.volume.volume_id != e.volume_id:
        out.append("evidence and quotation name different volumes")
    mount = Path(e.mount)
    if not _synthetic(inputs):
        out += [x for x in (_mount_problem(mount),) if x]
    for name, place in (("output", inputs.output), ("workspace", inputs.workspace)):
        if place is not None and not _lies_on(place, mount):
            out.append(f"the {name} does not lie on the volume of the evidence")
    return out


def _filesystems(inputs: PhaseInputs) -> Optional[dict[str, dict[str, Optional[str]]]]:
    """What the workspace and the output lie on now. A check of another filesystem says nothing about these."""
    out = {}
    for name, place in (("output", inputs.output), ("workspace", inputs.workspace)):
        if place is None or not place.is_dir():
            return None
        x = filesystem_identity(place)
        out[name] = {"type": x["type"], "source_sha256": x["source_sha256"]}
    return out


def _build(inputs: PhaseInputs) -> tuple[RunManifest, Inspection, dict[str, str]]:
    """The manifest as the files, sources and machine are NOW, and why something in it is missing."""
    from ...generation.engine import ENGINE

    if inputs.phase not in PHASES or inputs.policy.phase.name != inputs.phase:
        raise WorkflowRefused("no such phase", [f"{inputs.phase!r} has no approved limits and no workflow; {', '.join(PHASES)} has"])
    ws, why = _workspace(inputs)
    seen, missing = _inspect(inputs), {}
    missing |= seen.missing
    if why:
        missing["accounting history"] = why
    decision, reasons = _criteria(inputs, ws)
    if decision is None:
        missing["approval of the criteria"] = "; ".join(reasons)
    if inputs.quote is None:
        missing["price quotation"] = "no quotation in which every charge is known"
    if inputs.standard_storage_boundary is None:
        missing["standard storage boundary"] = f"the researcher has not stated that {NO_BOUNDARY}"
    if inputs.environment is not None:
        wrong = environment_problems(inputs.environment, seen.software, seen.facts)
        if wrong:
            missing["environment"] = "; ".join(wrong)
    if not _synthetic(inputs):                         # known to be open before anything is acquired or rented
        if load_binding() is None:
            missing["provider binding"] = "nobody has reviewed how the provider answers (configs/validation/tv_provider_binding.yaml)"
        unknown = [] if inputs.artifacts is None else [str(f.name or f.role) for f in inputs.artifacts.files if not f.expected]
        if unknown:
            missing["published digests"] = f"not recorded for {', '.join(unknown)} (configs/validation/tv_model_artifacts_v1.yaml)"
    places = _filesystems(inputs)
    if places is None:
        missing["storage"] = "workspace and output have to exist, because the manifest names the filesystems on which they lie"
    wrong = _provisioning_problems(inputs)
    if wrong:
        missing["provisioning evidence"] = "; ".join(wrong)
    accounting = accounting_of(inputs.quote)
    documents: dict[str, Any] = {}
    for k, d in inputs.documents.items():
        limit = d.workload.natural_prompt_tokens
        over = [f"{p}: {len(x.token_ids)} tokens, the document allows {limit}" for p, x in seen.prompts.items()
                if len(x.token_ids) > limit and f"natural-{p}" in d.case_ids]
        if over:
            missing["prompt lengths"] = "; ".join(over)
        documents[k] = type(d).model_validate({
            **d.model_dump(mode="json"), "resource_allocation_sha256": inputs.policy.bind(inputs.policy.profile.limits),
            "environment": EnvironmentIdentity(**seen.facts, attention_backend=d.environment.attention_backend).model_dump(mode="json")})
    measured = "prompt lengths" not in missing and bool(seen.prompts)
    return RunManifest(
        phase=inputs.phase, synthetic=_synthetic(inputs), campaign_id=inputs.campaign_id, accounting_id=None if ws is None else ws.accounting_id,
        fixture_sha256=inputs.manifest.manifest_sha256, technical_plan_sha256=inputs.plan.plan_sha256,
        supplement_sha256=inputs.supplement and inputs.supplement.supplement_sha256, calibration_sha256=inputs.calibration and inputs.calibration.sha256,
        numerical_policy_sha256=N.LIMITS.sha256, reference_policy_sha256=inputs.plan.checkpoint_policy_sha256, procedure_sha256=Q.PROCEDURE_SHA256,
        campaign_configuration_sha256=inputs.configuration.sha256, resource_policy_sha256=inputs.policy.sha256,
        storage_config_sha256=inputs.storage_config.digest(), engine=ENGINE, quote=inputs.quote,
        provider_accounting_sha256=None if accounting is None else accounting.sha256,
        environment_spec_sha256=None if inputs.environment is None else inputs.environment.sha256,
        artifact_manifest_sha256=None if inputs.artifacts is None else inputs.artifacts.sha256, provisioning=inputs.provisioned,
        storage=places,
        standard_storage_boundary=inputs.standard_storage_boundary, criteria_decision=decision, model_files=seen.model,   # type: ignore[arg-type]
        tokenizer_files=None if seen.tokenizer is None else seen.tokenizer.inventory, software=seen.software,
        prompt_tokens={k: len(v.token_ids) for k, v in seen.prompts.items()} if measured else {}, prompt_ids_sha256=content_digest(
            {k: list(v.token_ids) for k, v in seen.prompts.items()}) if measured else None, documents=documents), seen, missing


def _differences(a: RunManifest, b: RunManifest) -> list[str]:
    x, y = a.model_dump(mode="json"), b.model_dump(mode="json")
    out = [k for k in x if k != "documents" and x[k] != y[k]]
    for k in sorted(set(x["documents"]) | set(y["documents"])):
        p, q = x["documents"].get(k), y["documents"].get(k)
        if p is None or q is None:
            out.append(f"document {k}")
            continue
        for f in p.keys() | q.keys():
            if p.get(f) != q.get(f):
                out += [f"document {k}: environment.{e}" for e in p[f] if p[f][e] != q[f][e]] if f == "environment" else [f"document {k}: {f}"]
    return sorted(out)


def _requirements(inputs: PhaseInputs) -> dict[str, Any]:
    """The approved limits and what the plan needs at most. Read from the policy and the plan, computed nowhere else."""
    p, x = inputs.policy.phase, inputs.policy.profile
    counted = [c for c in inputs.cases.values() if c.counted and c.operation and c.evidence != "verification"]
    pool = {k: {**v.amounts.model_dump(mode="json"), "reference_forwards": v.reference_forwards, "reference_tokens": v.reference_tokens,
                "metadata_bytes": v.metadata_bytes} for k, v in (("primary", p.primary), ("retry_reserve", p.retry_reserve))}
    return {"cases": len(inputs.cases), "required": sum(c.requirement == "required" for c in inputs.cases.values()),
            "target": sum(c.requirement == "target" for c in inputs.cases.values()), "operations": len(counted),
            "sampled_tokens": sum(c.sampled_tokens * c.runs for c in counted), "documents": len(inputs.documents), "limits": pool,
            "currency": inputs.configuration.allocation.currency, "maximum_price_per_hour_minor_units": x.limits.money_minor_units_per_hour,
            "device_free_before_loading_bytes": x.device_free_before_loading_bytes, "host_free_before_loading_bytes": x.host_free_before_loading_bytes,
            "workspace_free_bytes": x.workspace_free_before_execution_bytes, "session_seconds": x.limits.session_seconds,
            "shutdown_margin_seconds": x.shutdown_margin_seconds, "poll_seconds": x.poll_seconds,
            "kept_for_the_shutdown_seconds": p.protected_seconds, "shared_infrastructure_minor_units": shared_allowance(inputs.policy)}


# FR17: what each open entry of ``missing`` waits for. A new entry that nobody classified counts as a blocker of the implementation.
READINESS = ("resolved specification", "procedure prepared, never tried on a real machine", "missing external artifact", "missing observation", "missing real approval",
             "missing provider evidence", "blocker of the implementation")
WAITS_FOR = {
    "model files": READINESS[2], "tokenizer files": READINESS[2], "prompt lengths": READINESS[3], "machine": READINESS[3], "environment": READINESS[3],
    "storage": READINESS[3], "accounting history": READINESS[4], "approval of the criteria": READINESS[4], "implementation commit": READINESS[4],
    "standard storage boundary": READINESS[4], "price quotation": READINESS[5], "provider binding": READINESS[5], "provisioning evidence": READINESS[5],
    "published digests": READINESS[6]}
PROCEDURES = ("acquisition on a CPU Pod or by a local transfer", "preparation of the environment on the H200", "look at the provider's answer",
              "persistence of the volume over a replaced machine", "supervised shutdown and release")


def readiness(inputs: PhaseInputs, missing: Mapping[str, str]) -> dict[str, list[str]]:
    """The open entries by what they wait for. It repeats ``missing`` in order and decides nothing."""
    out: dict[str, list[str]] = {k: [] for k in READINESS}
    out[READINESS[0]] = ["frozen plan, limits and criteria"] + [k for k, known in (
        ("published identities of the seven model files", inputs.artifacts is not None and all(f.expected for f in inputs.artifacts.files)),
        ("software and accelerator", inputs.environment is not None),
        (f"standard storage boundary: {inputs.standard_storage_boundary}", inputs.standard_storage_boundary is not None)) if known]
    out[READINESS[1]] = list(PROCEDURES)
    for k in missing:
        out[WAITS_FOR.get(k, READINESS[6])].append(k)
    return out


@dataclass(frozen=True)
class Preparation:
    manifest: RunManifest
    report: dict[str, Any]

    @property
    def complete(self) -> bool:
        return not self.manifest.unresolved and not self.report["missing"]


def prepare(inputs: PhaseInputs) -> Preparation:
    """Everything that is known, everything that is missing, and what stands against an execution now. It authorizes nothing."""
    manifest, seen, missing = _build(inputs)
    ws, _ = _workspace(inputs)
    return Preparation(manifest, {
        "document": "tv-preparation/1", "banner": BANNER if manifest.synthetic else None, "phase": manifest.phase,
        "mode": SYNTHETIC if manifest.synthetic else REAL, "manifest_sha256": manifest.sha256, "complete": not manifest.unresolved and not missing,
        "requirements": _requirements(inputs), "cases": [{"case_id": c.case_id, "requirement": c.requirement, "operation": c.operation,
                                                          "depends_on": list(c.depends_on)} for c in inputs.cases.values()],
        "documents": {k: {"cases": len(d.case_ids), "attention": d.environment.attention_backend, "binding_sha256": d.binding_sha256,
                          "unresolved": [x for x in d.unresolved if x != "authorization_plan_id"]} for k, d in manifest.documents.items()},
        "found": {k: v if isinstance(v, (str, int)) else v.model_dump(mode="json") for k, v in seen.facts.items()},
        "missing": missing, "readiness": readiness(inputs, missing), "admission_now": admission_problems(inputs, manifest, ws),
        "permits": [], "note": "a preparation authorizes nothing: no acquisition, provisioning, spending or execution"})


# -- execution --------------------------------------------------------------------------------------------------------------------


def _needs(inputs: PhaseInputs, case_id: str) -> set[str]:
    """The executed cases that ``case_id`` needs directly. A verification is no execution; what it needs itself remains."""
    plan, out, todo, met = {c.case_id: c for c in inputs.plan.cases}, set(), list(inputs.cases[case_id].depends_on), set()
    while todo:
        d = todo.pop()
        if d not in met:
            met.add(d)
            if plan[d].evidence in ("verification", "owner_checkpoint"):
                todo += plan[d].depends_on
            else:
                out.add(d)
    return out


def schedule(inputs: PhaseInputs, manifest: RunManifest, completed: frozenset[str] | set[str] = frozenset(),
             successful: Optional[set[str]] = None) -> list[tuple[str, list[str]]]:
    """(document, its cases) for every session that is still needed, in the order of the approved plan and its dependencies. The
    order of the documents in a manifest or in its file means nothing. Among the documents that can begin, one that can finish
    comes first, because another session is paid again; then the one whose first case the plan names first. A case whose need
    is met neither by a successful result nor by this schedule refuses all of it, before a session is paid for."""
    place = {c: i for i, c in enumerate(inputs.cases)}
    left = {k: [c for c in inputs.cases if c in d.case_ids and c not in completed] for k, d in manifest.documents.items()}
    twice = sorted(c for c in inputs.cases if sum(c in d.case_ids for d in manifest.documents.values()) > 1)
    if twice:
        raise WorkflowRefused("the execution has no unambiguous order", [f"{c} is in more than one document" for c in twice])
    met, out = set(completed if successful is None else successful), []
    while left := {k: v for k, v in left.items() if v}:
        ready = {}
        for k, v in left.items():
            mine: list[str] = []
            for c in v:                                # the plan names every need before the case that has it
                if _needs(inputs, c) <= met | set(mine):
                    mine.append(c)
            if mine:
                ready[k] = mine
        if not ready:
            raise WorkflowRefused("the prerequisites of the requested cases cannot be met; no session was started", [
                f"{c}: no successful result of {', '.join(sorted(_needs(inputs, c) - met))}" for v in left.values() for c in v if _needs(inputs, c) - met])
        name = min(ready, key=lambda k: (len(ready[k]) < len(left[k]), place[ready[k][0]]))
        out.append((name, ready[name]))
        met |= set(ready[name])
        left[name] = [c for c in left[name] if c not in ready[name]]
    return out


def _keeper(inputs: PhaseInputs) -> Optional[Path]:
    """The researcher workspace in which the cost of a machine can be written down, also while its history is not usable: damaged, or
    not named by the reviewed sources yet. ``None``: there is none, or it is known to be one that never counts for this work, such as
    a copy, whose records the original would never see."""
    if inputs.workspace is None or not (inputs.workspace / "workspace.json").is_file() or inputs.workspace.resolve().is_relative_to(
            W.T._source_checkout()):
        return None
    try:
        stated = W.T._json(inputs.workspace / "workspace.json")
        if (stated.get("purpose") == "synthetic_test") != _synthetic(inputs):
            return None
        history = W.T._json(inputs.workspace / "accounting" / "identity.json")
        if (history.get("accounting_id"), history.get("directory")) != (stated.get("accounting_id"), W._place(inputs.workspace)):
            return None
        ws = W.load_workspace(inputs.workspace)
        if ws.purpose != "synthetic_test" and W.accounting_anchor() not in (None, ws.accounting_id):
            return None
    except TrustRefused:                               # unusable now; a review may restore it, and then it has to know
        pass
    return inputs.workspace.resolve()


def _ask_and_record(inputs: PhaseInputs, manifest: Optional[RunManifest]) -> tuple[Observation, list[str]]:
    """(the one look at the machine that this request decides on, why it could not be accounted for). What is known about a known machine is
    durable before anything is decided, so neither a refusal nor the end of this process loses it (R4, TV-1-P3.1). Without a
    place for it the provider is not asked, and the request is refused."""
    home, q = _keeper(inputs), inputs.quote
    if home is None:
        why = "the provider was not asked, because no accounting history of this campaign could hold its answer; what this machine cost is unresolved"
        return Observation(Readings(*[None] * len(Readings._fields)), None, (why,)), [why]
    seen, at = look(inputs.monitor), inputs.clock() if _synthetic(inputs) and inputs.clock else datetime.now(timezone.utc)
    # a record is for good, so charges of a quotation count only from the acceptable one that was prepared and reviewed
    agreed = q is not None and manifest is not None and manifest.quote == q and not quote_problems(
        q, inputs.policy.profile.limits, inputs.policy.phase, synthetic=_synthetic(inputs), currency=inputs.configuration.allocation.currency)
    unsettled: list[str] = []

    def write(name: str, told: str, figures: dict[str, Optional[int]], **more: Any) -> None:
        try:
            W.record_consumption(home, plan_sha256=inputs.configuration.plan_sha256, allocation_id=name, figures=figures, at=at,
                                 campaign_id=inputs.campaign_id, phase=inputs.phase, synthetic=_synthetic(inputs), **more)
        except Exception as exc:  # noqa: BLE001 - whatever prevents it, nothing may start and nobody may overlook it
            unsettled.append(f"unresolved consumption: {told} could not be written down ({type(exc).__name__}: {exc})")
            return
        why = _workspace(inputs)[1]
        if why:                                        # the damaged original, or a part of a copy: nobody can tell from here
            unsettled.append(f"unresolved consumption: {told} is written down in {home} only, and it counts nowhere until that history is usable: {why}")

    volume = volume_terms(q) if agreed else None
    if volume is not None:                             # it costs money whichever machine answers, or none (TV-1-P4)
        write(volume[0], f"the price of {volume[0]}", dict.fromkeys(W.FIGURES), volume=volume[1])
    ours = not isinstance(q, AllocationQuote) or q.allocation_id == seen.allocation                      # the fixed charges are those of one machine
    figures = {k: seen.known(k) for k in ("allocated_seconds", "billed_minor_units")} | {"fixed_minor_units": q.surcharge if agreed and ours else None}  # type: ignore[union-attr]
    told = f"{figures['allocated_seconds']} s and {figures['billed_minor_units']} minor units on allocation {seen.allocation}"
    if seen.price is not None:                         # what an hour costs is known, and not since when: it counts for every life of this Pod (FO10)
        write(seen.price[0], f"the price of {seen.price[1]} minor units an hour of {seen.price[0]}", dict.fromkeys(W.FIGURES), price={
            "scope": seen.price[0], "observed_minor_units_per_hour": seen.price[1]})
    if not seen.allocation:
        r = seen.readings
        # the bill is that of the Pod whose id the answer gave, also where its beginning is missing (FO13)
        pod, mine = getattr(inputs.monitor, "pod", None), getattr(q, "allocation_id", None) if agreed else None
        if r.billed_minor_units and pod is not None and mine is not None and str(mine).split("@")[0] == pod:
            write(str(mine), f"a bill of {r.billed_minor_units} minor units for {pod}", dict.fromkeys(W.FIGURES) | {"billed_minor_units": r.billed_minor_units})
            return seen, unsettled
        return seen, unsettled + ([f"{r.allocated_seconds} s and {r.billed_minor_units} minor units of an unidentified machine are charged to nothing"] if (
            r.allocated_seconds or r.billed_minor_units) else [])
    if not (agreed and ours) and q is not None and not q.unknown and q.surcharge:
        unsettled.append(f"unresolved consumption: fixed charges of {q.surcharge} minor units of a quotation that is not the prepared one are not written down")
    machine = machine_terms(q if agreed else None, inputs.policy.phase, seen)
    if any(figures.values()) or machine is not None:
        write(seen.allocation, told, figures, **({} if machine is None else {"machine": machine}))
    return seen, unsettled


def admission_problems(inputs: PhaseInputs, manifest: RunManifest, ws: Optional[W.ResearcherWorkspace],
                       seen: Optional[Observation] = None) -> list[str]:
    """What stands against starting this manifest at this moment, apart from the manifest itself. ``seen``: the look that the
    caller already took and accounted for; nothing is read again."""
    limits, phase = inputs.policy.profile.limits, inputs.policy.phase
    seen = seen or look(inputs.monitor)
    out = [f"unresolved: {x}" for x in manifest.unresolved]
    out += missing_safeguards(inputs.monitor, synthetic=manifest.synthetic, seen=seen, terms=terms_of(inputs.quote))
    out += quote_problems(inputs.quote, limits, phase, synthetic=manifest.synthetic, currency=inputs.configuration.allocation.currency)
    if isinstance(inputs.quote, SupervisedQuote) and not isinstance(inputs.policy, SupervisedPolicy):
        out.append("a supervised shutdown needs the limits that were approved for it")
    out += shutdown_problems(inputs.quote, phase) + allocation_problems(inputs.quote, seen, inputs.monitor.now())
    out += exposure_problems(inputs.quote, limits, phase, seen)
    out += loading_problems(inputs.policy.profile, seen.readings)
    until = seen.known("seconds_until_shutdown")
    if until is not None and until < limits.session_seconds + inputs.policy.profile.shutdown_margin_seconds:
        out.append(f"{until} s until the external shutdown; a session and the time to publish need more")
    if isinstance(inputs.quote, AllocationQuote) and until is not None and inputs.quote.valid_until <= inputs.monitor.now() + timedelta(
            seconds=limits.session_seconds):
        out.append("the quotation expires before one session can end")
    if ws is not None and seen.allocation is not None and Liabilities(ws.consumption(inputs.configuration.plan_sha256)).without_accelerator(seen.allocation):
        out.append(NOT_ACCELERATED)
    if inputs.output is None:
        out.append("no output location was named")
    elif inputs.output.resolve().is_relative_to(W.T._source_checkout()):
        out.append("the output lies inside the source checkout")
    elif ws is not None and inputs.output.resolve().is_relative_to(ws.directory):
        out.append("the output lies inside the researcher workspace")
    return list(dict.fromkeys(out))


def launch_summary(inputs: PhaseInputs, manifest: RunManifest, problems: Sequence[str]) -> str:
    """What the researcher reads before anything starts."""
    d, r = next(iter(manifest.documents.values())), _requirements(inputs)
    p, q = r["limits"]["primary"], r["limits"]["retry_reserve"]
    unit = r["currency"] or ""
    return "\n".join([
        *([BANNER] if manifest.synthetic else []), f"phase:           {manifest.phase}", f"mode:            {SYNTHETIC if manifest.synthetic else REAL}",
        f"manifest:        {manifest.sha256}", f"model:           {d.model_id} @ {d.model_revision}",
        f"cases:           {r['cases']} ({r['required']} required, {r['target']} target), {r['operations']} operations, {len(manifest.documents)} sessions at least",
        f"sampled tokens:  at most {p['generated_tokens']}, with retries {p['generated_tokens'] + q['generated_tokens']}",
        f"reference work:  at most {p['reference_forwards']} forwards over {p['reference_tokens']} tokens, with retries twice that"
        if (p["reference_forwards"], p["reference_tokens"]) == (q["reference_forwards"], q["reference_tokens"]) else
        f"reference work:  at most {p['reference_forwards']} forwards over {p['reference_tokens']} tokens, retries "
        f"{q['reference_forwards']} over {q['reference_tokens']}",
        f"expenditure:     at most {p['money_minor_units'] / 100:.2f} {unit}, retries {q['money_minor_units'] / 100:.2f} {unit}; "
        f"{r['maximum_price_per_hour_minor_units'] / 100:.2f} {unit} per hour at most",
        f"machine time:    at most {p['gpu_seconds']} s, retries {q['gpu_seconds']} s",
        f"hardware:        {d.environment.device or 'not observed'}, {d.environment.device_memory_bytes or 'unknown'} bytes",
        *(["accounting:      by the calculated price where no bill is available; automatic retries are disabled"] if manifest.provider_accounting_sha256 else []),
        *([f"shutdown:        scheduled by the provider and SUPERVISED BY YOU; {manifest.quote.shutdown_planning_seconds} s are planned for it and guaranteed "
           "by nobody. A running or hung kernel is not interrupted. The machine costs money until you have confirmed that it is released"]
          if isinstance(manifest.quote, SupervisedQuote) else []),
        f"output:          {inputs.output or 'not named'}", f"history:         {manifest.accounting_id or 'not established'}",
        f"admission:       {'REFUSED' if problems else 'ADMITTED; every operation is admitted again by the ledger'}", *(f"  - {x}" for x in problems)])


def _launches(inputs: PhaseInputs, ws: W.ResearcherWorkspace) -> list[ResearcherLaunch]:
    """Launches of this campaign that reached the ledger. One that never did used nothing."""
    return [x for x in ws.launches() if x.plan.policies.get("campaign_id") == inputs.campaign_id and
            (ws.accounting_root / x.plan.execution_id / "registration.json").is_file()]


def _interrupted(ws: W.ResearcherWorkspace, launch: ResearcherLaunch) -> bool:
    home = ws.accounting_root / "technical" / launch.plan.execution_id
    opened = sorted(p.stem for p in home.glob("session-*.open"))
    return bool(opened) and not (home / f"{opened[-1]}.closed").exists()


def _keep_manifest(ws: W.ResearcherWorkspace, manifest: RunManifest) -> None:
    W._write(ws.directory / "launches" / f"manifest-{manifest.sha256}.json", manifest.model_dump(mode="json"))


def _manifest_of(ws: W.ResearcherWorkspace, launch: ResearcherLaunch) -> RunManifest:
    m = RunManifest.model_validate(W.T._json(ws.directory / "launches" / f"manifest-{launch.manifest_sha256}.json"))
    if m.sha256 != launch.manifest_sha256:
        raise SchemaError("the manifest of a launch was changed after it")
    return m


def _document_of(manifest: RunManifest, launch: ResearcherLaunch) -> PretrainedExecutionPlan:
    d = next((d for d in manifest.documents.values() if d.binding_sha256 == launch.plan.policies.get("technical_execution_sha256")), None)
    if d is None:
        raise SchemaError("a launch names a document that is not in its manifest")
    return type(d).model_validate({**d.model_dump(mode="json"), "authorization_plan_id": launch.plan.plan_id})


def _context(inputs: PhaseInputs, manifest: RunManifest, d: PretrainedExecutionPlan) -> OperationContext:
    return OperationContext(
        operation=d.operation, infrastructure_track=d.infrastructure_track, implementation_version=d.environment.implementation_commit,
        execution_scope=f"{manifest.campaign_id}: {manifest.phase}: {d.operation} / {d.environment.attention_backend}", bound=EvidenceBinding(
            config_sha256=manifest.campaign_configuration_sha256, model_id=d.model_id, model_revision=d.model_revision,
            tokenizer_revision=d.tokenizer_revision), dependencies={"precision": d.precision, "backend": "hf_transformers"})


def _launch(inputs: PhaseInputs, ws: W.ResearcherWorkspace, manifest: RunManifest, name: str) -> ResearcherLaunch:
    """Record that the researcher starts one document of this manifest. Written after admission and before anything loads."""
    d, at, phase = manifest.documents[name], _now(inputs, ws), inputs.policy.phase
    earlier = [x for x in ws.launches() if x.manifest_sha256 == manifest.sha256]
    amounts = [p.amounts.model_dump(mode="json", exclude={"schema_version"}) for p in (phase.primary, phase.retry_reserve)]
    context = _context(inputs, manifest, d)
    plan = build_plan(
        purpose=d.PURPOSE, title=f"{manifest.phase}: {name}", execution_id=f"exec-{manifest.phase.lower()}-{manifest.sha256[:10]}-{len(earlier) + 1}",
        operation=d.operation, infrastructure_track=d.infrastructure_track, scope=context.execution_scope,
        scientific_scope="technical validation only; it supports no scientific claim and enters no scientific population",
        implementation_version=context.implementation_version, bound=context.bound.model_dump(), dependencies=dict(context.dependencies),
        limits={**{k: amounts[0][k] + amounts[1][k] for k in amounts[0]}, "currency": inputs.configuration.allocation.currency},
        resume_policy="same_execution_within_remaining_budget", valid_from=at, expires_at=at + timedelta(hours=LAUNCH_HOURS), proposed_at=at,
        execution_mode=RESEARCHER, policies=d.policies(
            campaign_id=manifest.campaign_id, campaign_configuration_sha256=manifest.campaign_configuration_sha256,
            resource_policy_sha256=manifest.resource_policy_sha256, campaign_phase=manifest.phase, price_quote_sha256=manifest.quote.sha256,  # type: ignore[union-attr]
            criteria_decision=str(manifest.criteria_decision), manifest_sha256=manifest.sha256, **(
                {} if manifest.provider_accounting_sha256 is None else {
                    "provider_accounting_sha256": manifest.provider_accounting_sha256, "automatic_retries": "disabled"})))
    _keep_manifest(ws, manifest)
    return W.record_launch(ws, plan, manifest.sha256)


def _authority(inputs: PhaseInputs, launch: ResearcherLaunch, manifest: RunManifest, *, accounting_only: bool = False):
    from ...generation.authority import TechnicalAuthority

    return TechnicalAuthority(launch, _context(inputs, manifest, _document_of(manifest, launch)), workspace=inputs.workspace, clock=inputs.clock,
                              accounting_only=accounting_only)


def _ledger(inputs: PhaseInputs, manifest: RunManifest, authority, *, take_over: Optional[str] = None) -> CampaignLedger:
    from .monitor import session_name

    out = CampaignLedger(authority, inputs.configuration, inputs.work, monitor=inputs.monitor, policy=inputs.policy, quote=manifest.quote,
                         fault=inputs.fault if authority.synthetic else None)
    out.open(take_over=take_over)
    if authority.synthetic and hasattr(inputs.monitor, "running"):
        inputs.monitor.running = session_name(authority.approval.plan.execution_id, out.session)   # what a simulated provider can know
    return out


def _store(inputs: PhaseInputs, manifest: RunManifest):
    from ...activations.store import LocalActivationStore

    root = Path(inputs.output) / "store"                                                             # type: ignore[arg-type]
    return LocalActivationStore(root, create=not (root / "store.json").exists(), namespace="test" if manifest.synthetic else "technical")


def _provenance(manifest: RunManifest, launches: Sequence[ResearcherLaunch]) -> RecordProvenance:
    """The same for every session of one manifest: the time of its first launch, and the identities it was frozen with."""
    from ... import __version__

    at = min(x.launched_at for x in launches if x.manifest_sha256 == manifest.sha256)
    commit = next(iter(manifest.documents.values())).environment.implementation_commit
    s = manifest.synthetic
    return RecordProvenance(
        run_id=f"run_{at.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}_{manifest.sha256[:8]}_{manifest.sha256[8:14]}", code_commit=None if s else commit,
        code_dirty=None if s else False, package_version=__version__, config_digest=None if s else manifest.sha256, created_at=at,
        namespace="test" if s else "technical", synthetic=s)


def _assignments(inputs: PhaseInputs, manifest: RunManifest, seen: Inspection, launches: Sequence[ResearcherLaunch]
                 ) -> Callable[[PretrainedExecutionPlan], TechnicalAssignments]:
    made = _provenance(manifest, launches)
    return lambda document: TechnicalAssignments(
        document, inputs.manifest, inputs.plan, seen.prompts, campaign_id=manifest.campaign_id, provenance=made,
        storage_config_sha256=manifest.storage_config_sha256, supplement=inputs.supplement, engine=manifest.engine,
        template_sha256=seen.tokenizer.template_sha256)                                              # type: ignore[union-attr]


def _finish(inputs: PhaseInputs, ws: W.ResearcherWorkspace, launch: ResearcherLaunch, take_over: str) -> dict[str, str]:
    """Account for an ended process: committed results are kept, everything else stays charged. It permits no new work."""
    from .results import ResultStore
    from .runner import finish_interrupted

    m = _manifest_of(ws, launch)
    with _ledger(inputs, m, _authority(inputs, launch, m, accounting_only=True), take_over=take_over) as ledger:
        return finish_interrupted(ledger, _store(inputs, m), ResultStore(Path(inputs.output) / "results" / "operations"),  # type: ignore[arg-type]
                                  _document_of(m, launch))


def run(inputs: PhaseInputs, manifest: Optional[RunManifest], *, execute: bool = False, take_over: Optional[str] = None,
        say: Callable[[str], None] = lambda _: None) -> dict[str, Any]:
    """Execute a prepared manifest under the supervision of the researcher. ``execute`` is the explicit start; without it, and
    after any difference between the manifest and what is there now, nothing is launched or loaded. A request without a
    manifest is refused like the others. Only with ``execute`` is what the provider reports accounted for, whatever follows."""
    from .runner import OperationFailed, TechnicalRunner

    machine, unaccounted = _ask_and_record(inputs, manifest) if execute is True else (None, [])
    current, seen, missing = _build(inputs)
    ws, _ = _workspace(inputs)
    changed = ["a prepared and reviewed manifest is named explicitly (--manifest)"] if manifest is None else [
        f"not what was prepared: {x}" for x in _differences(RunManifest.model_validate(manifest.model_dump(mode="json")), current)]
    manifest = manifest or current
    problems = [*changed, *unaccounted, *(f"{k}: {v}" for k, v in missing.items()), *admission_problems(inputs, current, ws, machine)]
    if execute is True:                                # now and here, so no earlier report can stand for another filesystem (ES12, PI11)
        for name, place in (("output", inputs.output), ("workspace", None if ws is None else ws.directory)):
            if place is not None:
                problems += [f"storage of the {name}: {x}" for x in check_storage(
                    place, thorough=not _synthetic(inputs), lasting=not _synthetic(inputs)).problems]
    interrupted = [] if ws is None else [x for x in _launches(inputs, ws) if _interrupted(ws, x)]
    if interrupted and not take_over:
        problems.append(f"{interrupted[0].plan.execution_id} has an open session: it is running or was interrupted. State how it is known to have ended")
    open_ = [] if problems or ws is None or interrupted else _open_findings(inputs, ws)
    problems += [f"open incident: {x}" for x in open_]
    say(launch_summary(inputs, manifest, problems))
    exposed = None if machine is None else exposure_of(inputs.quote, machine)
    if exposed is not None:
        rate = None if machine is None else observed_rate(inputs.quote, machine)
        say(f"exposure:        up to {inputs.policy.profile.limits.money(exposed.seconds, rate)} minor units more if this process dies now: {exposed.seconds} s until the "
            "external shutdown " + ("is planned to have taken effect" if isinstance(inputs.quote, SupervisedQuote) else "has taken effect") + "; it has to fit into what is left of the limits")
    if execute is not True:
        raise NotRequested("nothing was started: an execution is requested explicitly (--execute)")
    if problems or ws is None:
        raise WorkflowRefused("the execution was refused before anything was loaded", problems)
    finished = {x.plan.execution_id: _finish(inputs, ws, x, take_over or "") for x in interrupted}
    if interrupted:                                    # what the ended process left is judged like everything else
        open_ = _open_findings(inputs, ws)
        if open_:
            raise WorkflowRefused("the interrupted work was accounted for and leaves open incidents", open_)
    done, good = _done(inputs, ws)
    out: dict[str, Any] = {"manifest_sha256": manifest.sha256, "finished_after_interruption": finished, "launches": [], "cases": {}, "stopped": None}
    for name, todo in schedule(inputs, manifest, done, good):
        unmet = sorted({n for c in todo for n in _needs(inputs, c)} - good - set(todo))
        if unmet:                                      # known since an earlier session: another one could not use it
            out["stopped"] = f"{name} was not started: no successful result of {', '.join(unmet)}"
            break
        launch = _launch(inputs, ws, manifest, name)
        out["launches"].append(launch.plan.execution_id)
        runner = _open_runner(inputs, ws, manifest, launch, seen, TechnicalRunner)
        try:
            for c in todo:
                if _completed(runner, inputs.cases[c]):    # one operation can hold the references of two cases
                    out["cases"][c] = _outcome(runner, c)
                    good |= {c} if out["cases"][c] == "completed" else set()
                    continue
                unmet = sorted(_needs(inputs, c) - good)
                if unmet:
                    out["stopped"] = f"{c} was not started: no successful result of {', '.join(unmet)}"
                    break
                try:
                    runner.run_case(c)
                except OperationFailed as exc:
                    out["cases"][c], out["stopped"] = f"failed: {exc.failure}", str(exc)
                    break
                out["cases"][c] = _outcome(runner, c)
                good |= {c} if out["cases"][c] == "completed" else set()
                worst = min((f.incident.severity for f in runner.findings() if f.incident.blocks), default=3)
                if worst < 2:                          # severity 0 and 1: stop, or reject the configuration
                    out["stopped"] = f"{c}: a finding of severity {worst} stops the phase"
                    break
        finally:
            runner.close()
        if out["stopped"]:
            break
    return out


def _completed(reader, c: PlannedCase) -> bool:
    """Whether every sequence of the case has a completed attempt. Finished work is never repeated, whatever it showed."""
    done = {u["unit"]["slot"]["sequence_index"] for _, d in reader.settled(c.case_id) for u in d["units"]
            if u["unit"]["slot"]["case_id"] == c.case_id and u["state"] == "completed"}
    return len(done) >= (c.sequences or c.reference_sequences or 1)


def _outcome(reader, case_id: str) -> str:
    return "completed" if reader.successful(case_id) else "completed with an open finding"


def _open_runner(inputs: PhaseInputs, ws: W.ResearcherWorkspace, manifest: RunManifest, launch: ResearcherLaunch, seen: Inspection, runner):
    """The existing order: authority, a new observation under it, ledger, runner. The runner loads the model itself."""
    from .preflight import observe

    authority, document = _authority(inputs, launch, manifest), _document_of(manifest, launch)
    observed = observe(authority, inputs.model_dir, seen.tokenizer, attention=document.environment.attention_backend or "",
                       synthetic_commit=inputs.synthetic_commit)
    ledger = _ledger(inputs, manifest, authority)
    try:
        return runner(
            authority=authority, document=document, observed=observed, manifest=inputs.manifest, plan=inputs.plan, work=inputs.work, ledger=ledger,
            model_dir=inputs.model_dir, architecture=inputs.architecture, parameters=inputs.model_config.parameters,
            tokenizer=seen.tokenizer.tokenizer, assignments=_assignments(inputs, manifest, seen, ws.launches())(document),    # type: ignore[union-attr]
            limits=inputs.policy.profile.limits, storage_config=inputs.storage_config, store=_store(inputs, manifest),
            results=Path(inputs.output) / "results", monitor=inputs.monitor, supplement=inputs.supplement, calibration=inputs.calibration,  # type: ignore[arg-type]
            decisions=ws.decisions(), fault=inputs.fault if manifest.synthetic else None)
    except Exception:
        ledger.close()
        raise


# -- analysis ----------------------------------------------------------------------------------------------------------------------


class _Reading:
    """The durable evidence of the campaign through an authority that only reads the accounting."""

    def __init__(self, inputs: PhaseInputs, ws: W.ResearcherWorkspace):
        launches = _launches(inputs, ws)
        if not launches:
            raise WorkflowRefused("there is no evidence", ["nothing of this phase was launched under this accounting history"])
        live = [x.plan.execution_id for x in launches if _interrupted(ws, x)]
        if live:
            raise WorkflowRefused("the evidence is incomplete", [f"{live[0]} was interrupted or is running; its accounting is finished by "
                                                                 "`run --execute --take-over REASON`"])
        self.launches, self.manifests = launches, {x.manifest_sha256: _manifest_of(ws, x) for x in launches}
        if not (Path(inputs.output) / "store" / "store.json").is_file():                             # type: ignore[arg-type]
            raise WorkflowRefused("the evidence cannot be read", ["the output location does not hold the store of this campaign"])
        seen = _inspect(inputs)
        if seen.tokenizer is None:
            raise WorkflowRefused("the evidence cannot be read", [seen.missing["tokenizer files"]])
        for m in self.manifests.values():
            if m.prompt_ids_sha256 != content_digest({k: list(v.token_ids) for k, v in seen.prompts.items()}):
                raise WorkflowRefused("the evidence cannot be read", ["the prompts are not those of the executed manifest"])
        by_document = {d.binding_sha256: (d, m) for m in self.manifests.values() for d in m.documents.values()}
        used = {x.plan.policies["technical_execution_sha256"] for x in launches}
        last = launches[-1]
        frozen = self.manifests[last.manifest_sha256]
        self.ledger = _ledger(inputs, frozen, _authority(inputs, last, frozen, accounting_only=True))
        self.source = Q.QualificationSource(
            ledger=self.ledger, documents=tuple(d for k, (d, _) in by_document.items() if k in used),
            assignments=lambda d: _assignments(inputs, by_document[d.binding_sha256][1], seen, launches)(d),
            results=Path(inputs.output) / "results", store=_store(inputs, frozen), manifest=inputs.manifest,  # type: ignore[arg-type]
            plan=inputs.plan, architecture=inputs.architecture, supplement=inputs.supplement, calibration=inputs.calibration)

    def damage(self) -> list[str]:
        """Stored activations that are not what the committed results are about. Every committed capture is read again block
        by block, and the whole store has to be consistent. The results check their own digests wherever they are read."""
        from ...activations.store.reader import ActivationReader
        from ...activations.store.recovery import check_recovery_clean
        from ...activations.store.streaming_verify import stream_verify_record
        from ...contracts.capture import CaptureManifest

        out = check_recovery_clean(self.source.store, verify_payload=True)
        reader, seen = Q.EvidenceReader(self.source, self.source.documents[0]), set()
        for e in self.ledger.history():                # every settled operation of the campaign, whichever case it belongs to
            made = self.ledger.evidence_of(e["detail"].get("result_sha256")) if e["kind"] == "settle" and "units" in e["detail"] else None
            if made is None or made["key"] != e["key"]:
                continue
            reader.results.check_payloads(e["key"], made["payloads"])
            for row in reader.results.require(e["key"], e["detail"]["result_sha256"]).content["sequences"]:
                if "capture" not in row:
                    continue
                m = CaptureManifest.from_dict(row["capture"])
                if m.capture_manifest_id in seen:
                    continue
                seen.add(m.capture_manifest_id)
                try:
                    ActivationReader._check_manifest(stream_verify_record(self.source.store, m.capture_manifest_id)["record"], m)
                except SelfCorrError as exc:
                    out.append(str(exc))
        return out

    def __enter__(self) -> "_Reading":
        return self

    def __exit__(self, *_) -> None:
        self.ledger.close()


def _states(inputs: PhaseInputs, ws: W.ResearcherWorkspace, r: _Reading):
    from .reconciliation import evidence_of, open_incidents

    e = evidence_of(r.source)
    return e, open_incidents(r.source, e, ws.decisions(), ws, now=_now(inputs, ws))


def _open_findings(inputs: PhaseInputs, ws: W.ResearcherWorkspace) -> list[str]:
    """Incidents that stand against further work. An attributed interruption whose one retry is still possible is no reason
    to refuse exactly that retry; its incident stays open until the retry completed and a decision about it was recorded."""
    if not _launches(inputs, ws):
        return []
    with _Reading(inputs, ws) as r:
        damage = r.damage()
        if damage:
            raise WorkflowRefused("the stored evidence is damaged", damage)
        steps = {a.unit.unit_id: r.ledger.next_step(a.unit) for a in r.ledger.attempts}
        return [f"{s.incident.incident_id} ({s.case_id}): {s.incident.summary}" for s in _states(inputs, ws, r)[1] if s.blocks and not (
            s.incident.category == "F9" and steps.get(str(s.incident.unit_id)) in ("automatic retry", "refused: complete"))]


def _done(inputs: PhaseInputs, ws: W.ResearcherWorkspace) -> tuple[set[str], set[str]]:
    """(cases that are never repeated, those of them on which others may build)."""
    if not _launches(inputs, ws):
        return set(), set()
    with _Reading(inputs, ws) as r:
        reader = Q.EvidenceReader(r.source, r.source.documents[0])
        done = {k for k, c in inputs.cases.items() if _completed(reader, c)}
        return done, {k for k in done if reader.successful(k)}


def analyze(inputs: PhaseInputs) -> dict[str, Any]:
    """What the durable evidence of the phase shows now. Missing evidence gives ``incomplete`` or ``blocked``, never success."""
    ws, why = _workspace(inputs)
    base = {"document": "tv-analysis/1", "phase": inputs.phase, "mode": SYNTHETIC if _synthetic(inputs) else REAL,
            "banner": BANNER if _synthetic(inputs) else None}

    def nothing(state: str, reasons: Sequence[str], step: str) -> dict[str, Any]:
        return {**base, "state": state, "reasons": list(reasons), "next_step": step, "cases": {}, "incidents": [], "permits": []}

    if ws is None:
        return nothing("blocked", [str(why)], "name the workspace of the campaign")
    if not _launches(inputs, ws):
        return nothing("incomplete", ["nothing of this phase was launched under this accounting history"], "prepare the phase")
    if inputs.output is None:
        return nothing("blocked", ["the output location with the evidence of this campaign was not named"], "name the output location")
    try:
        with _Reading(inputs, ws) as r:
            damage = r.damage()
            if damage:
                return nothing("blocked", damage, "the stored activations are damaged; review them before anything continues")
            return {**base, **_judged(inputs, ws, r)}
    except WorkflowRefused as exc:
        return nothing("incomplete", exc.problems, "finish or supply what is missing")
    except SelfCorrError as exc:                       # damaged, exchanged or contradictory records
        return nothing("blocked", [f"{type(exc).__name__}: {exc}"], "review the evidence and the accounting; nothing continues meanwhile")


def _judged(inputs: PhaseInputs, ws: W.ResearcherWorkspace, r: _Reading) -> dict[str, Any]:
    e, states = _states(inputs, ws, r)
    reader = next(iter(e.readers.values()))
    cases = {}
    for k, c in inputs.cases.items():
        if k not in e.found:
            continue
        status, detail = e.status([k])
        waived = {w[:4] for s in states for w in s.waived}
        if status == "pass" and not reader.successful(k):
            status, detail = "incomplete", "no complete successful result"
        cases[k] = {"requirement": c.requirement, "status": status, "detail": detail, "decided": any(k == w[0] for w in waived),
                    "observations": [{x: o.record()[x] for x in ("run_index", "sequence_index", "kind", "status", "detail", "results")} for o in e.found[k]]}
    q = Q.qualify(r.source, decisions=ws.decisions(), trust=ws, now=_now(inputs, ws))
    open_ = [s.record() for s in states if s.blocks]
    required = {k: v["status"] for k, v in cases.items() if v["requirement"] == "required" and inputs.cases[k].evidence != "verification"}
    bad = {k: v for k, v in required.items() if v != "pass"}
    if e.problems or any(v == "fail" for v in required.values()):
        state = "failed"
    elif open_ or any(v in ("investigate", "undefined") for v in bad.values()):
        state = "investigation open"
    else:
        state = "incomplete" if bad else "complete"
    step = {"failed": "review the failed evidence; only a corrected implementation with evidence of its own answers a failure",
            "investigation open": "investigate the open incidents and record an evidence-bound decision about each",
            "incomplete": "run the same manifest again for the missing cases, within what is left of the limits",
            "complete": "review the phase. The next phase needs its own preparation and its own explicit start"}[state]
    return {
        "state": state, "campaign_id": inputs.campaign_id, "accounting_id": ws.accounting_id,
        "executions": [{"execution_id": x.plan.execution_id, "manifest_sha256": x.manifest_sha256, "researcher": x.researcher,
                        "launched_at": x.launched_at.isoformat()} for x in r.launches],
        "cases": cases, "contradictions": list(e.problems), "incidents": [s.record() for s in states], "open_incidents": len(open_),
        "resources": r.ledger.report(), "separately": _separately(r.ledger.report(), required, bool(e.problems) or bool(open_)), "reasons": [f"{k}: {v}" for k, v in bad.items()], "next_step": step, "permits": [],
        "decisions": [{"id": d.decision.reconciliation_id, "kind": d.decision.kind, "researcher": d.researcher, "at": d.decision.decided_at.isoformat(),
                       "cryptographically_verified": False} for d in ws.decisions()],
        "qualification": {"label": q.label, "verdict": q.verdict.verdict, "reasons": list(q.verdict.reasons)[:8], "sha256": q.sha256,
                          "meaning": "one phase qualifies nothing by itself"}, "scientific_execution": "NO-GO"}


def _separately(report: dict[str, Any], required: dict[str, str], doubted: bool) -> dict[str, str]:
    """Four questions with an answer of their own each (TV-1-P5, FO17). None of them waits for another."""
    scopes = report.get("expenditure", {}).get("scopes", {})
    machines = {k: x for k, x in scopes.items() if not k.startswith("volume:")}
    return {"execution": "complete" if required and not {"incomplete", "not_run", "blocked"} & set(required.values()) else "incomplete",
            "evidence": "valid" if not doubted and all(v == "pass" for v in required.values()) else "not established",
            "compute_release": "no rented machine is recorded" if not machines else "confirmed" if not any(
                m["not_released"] for m in machines.values()) else "not confirmed: it counts as costing money",
            "financial_finality": "no rented machine is recorded" if not scopes else "final" if not any(x["lacks"] for x in scopes.values()) else
            "pending: a later bill can still raise it"}


# -- decisions -------------------------------------------------------------------------------------------------------------------------


def approve_criteria(inputs: PhaseInputs, *, explanation: str, report_ref: str, outcome: str = "approved", supersedes: Sequence[str] = ()
                     ) -> ResearcherDecision:
    """Record the approval (or rejection) of exactly the frozen criteria, before the first observation."""
    ws = _usable(inputs)
    if _launches(inputs, ws):
        raise WorkflowRefused("the criteria are decided before the first observation", ["this campaign already has executions"])
    subject = Q.criteria_subject(inputs.plan, supplement=inputs.supplement, calibration=inputs.calibration, miniature=_synthetic(inputs), outcome=outcome)
    return W.record_decision(ws, kind="approve_criteria", operation=next(iter(inputs.documents.values())).operation, explanation=explanation,
                             report_ref=report_ref, subject=subject, supersedes=supersedes, now=_now(inputs, ws))


def decide_incident(inputs: PhaseInputs, incident_id: str, route: str, *, explanation: str, report_ref: str, outcome: str = "approved",
                    supersedes: Sequence[str] = ()) -> ResearcherDecision:
    """Record a decision about one incident, if the evidence supports its route now. The subject is derived, never typed in."""
    from .reconciliation import proposal_for

    ws = _usable(inputs)
    with _Reading(inputs, ws) as r:
        p = proposal_for(r.source, incident_id, route, outcome=outcome)
    if p["problems"]:
        raise WorkflowRefused("the evidence does not support this decision", p["problems"])
    more = {"failed_evidence_id": p["failed"].evidence_id, "relied_on_evidence_id": p["relied_on"].evidence_id} if p["kind"] == "resolve_failure" else {
        "subject": p["subject"], "from_implementation": p["from_implementation"], "to_implementation": p["to_implementation"]}
    return W.record_decision(ws, kind=p["kind"], operation=p["operation"], explanation=explanation, report_ref=report_ref, supersedes=supersedes,
                             now=_now(inputs, ws), **more)


def open_account(inputs: PhaseInputs, name: str, *, report_ref: str, hourly_minor_units: Optional[int] = None) -> dict[str, Any]:
    """Begin the account of something that cost money before any execution was requested (TV-1-P6, FR9): the persistent volume, with the terms
    of a quotation, or a Pod WITHOUT an accelerator that prepared the files. What a person saw is stated once, from its real beginning, also
    where that lies before the accounting history; :func:`reconcile` completes it later. Nothing here is a bill, nothing is moved
    between budgets: the Pod is paid from the money of the phase, and the volume by whoever its quotation names."""
    ws, now, plan = _usable(inputs), inputs.monitor.now(), inputs.configuration.plan_sha256
    known = Liabilities(ws.consumption(plan))
    if not report_ref.strip():
        raise WorkflowRefused("no reference", ["what the account relies on is named"])
    if name in known.volumes or name in known.machines:
        raise WorkflowRefused("this account is open already", ["reconcile completes it; its beginning and its terms were stated once"])
    figures: dict[str, Optional[int]] = dict.fromkeys(W.FIGURES)
    if name.startswith(VOLUME):
        terms = volume_terms(inputs.quote)
        if hourly_minor_units is not None or terms is None or terms[0] != name:
            raise WorkflowRefused("no complete terms", [f"a quotation names {name}, its monthly price and its creation; it has no hourly price"])
        begun, more = datetime.fromisoformat(terms[1]["since"]), {"volume": terms[1]}
    else:
        pod, _, start = name.partition("@")
        try:
            begun = datetime.strptime(start, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
        except ValueError:
            raise WorkflowRefused("no such account", ["a Pod is named as POD@YYYYMMDDTHHMMSS.ffffffZ, with the beginning of this life in UTC"]) from None
        if type(hourly_minor_units) is not int or hourly_minor_units < 1 or not pod:
            raise WorkflowRefused("no price", ["the hourly price of the Pod is stated in whole minor units, rounded up"])
        if known.seen_without_a_statement(pod) and not known.without_accelerator(name):
            raise WorkflowRefused("other hardware", [f"{pod} is recorded as a machine with an accelerator and stays one"])
        figures["fixed_minor_units"] = 0               # nothing beside its hours was stated; a higher bill counts
        more = {"machine": {"scope": pod, "started_at": begun.isoformat(), "bounded_until": None, "ended_at": None, "released_at": None,
                            "stopped_minor_units_per_hour": None, "observed_minor_units_per_hour": hourly_minor_units, NO_ACCELERATOR: True}}
    if begun > now:
        raise WorkflowRefused("this account is not possible", ["it begins in the future"])
    W.record_consumption(ws.directory, plan_sha256=plan, allocation_id=name, figures=figures, at=now, campaign_id=inputs.campaign_id, phase=inputs.phase,
                         synthetic=_synthetic(inputs), opened_with=report_ref, **more)
    after = Liabilities(ws.consumption(plan))
    return {"document": "tv-account/1", "banner": BANNER if _synthetic(inputs) else None, "account": name, "since": begun.isoformat(),
            "paid_by": more["volume"].get("used_by") or inputs.phase if "volume" in more else inputs.phase, "outstanding": after.outstanding(after.scope(name)),
            "permits": [], "note": "nothing was rented, paid or started; until its end is stated it counts as costing money"}


def _volume_of(known: Liabilities, name: str, released_at: Optional[str] = None) -> dict[str, Any]:
    v = known.volumes[name]
    return {"since": v.since.isoformat(), "minor_units_per_month": v.per_month, "released_at": released_at or (v.released_at and v.released_at.isoformat()),
            **({} if v.used_by is None else {"used_by": v.used_by})}


def _bound_of(state: Any, now: datetime, known: Liabilities, inputs: PhaseInputs) -> Optional[str]:
    """Until when a machine that was seen running can run now. Only a delay that was guaranteed before bounds it, with the most that any
    guarantee may be; a lock, a restart policy, or a shutdown that is gone or has passed takes the earlier bound away."""
    old = known.machines.get(state.allocation)
    armed = state.shutdown_at is not None and state.shutdown_at > now and state.statements["unlocked"] and state.statements["never_restarts"]
    return (state.shutdown_at + timedelta(seconds=longest_guarantee(inputs.policy.phase))).isoformat() if armed and old is not None and old.bounded_until else None


def reconcile(inputs: PhaseInputs, name: str, *, report_ref: str, ended_at: Optional[datetime] = None, released_at: Optional[datetime] = None,
              billed_minor_units: Optional[int] = None, stopped_minor_units_per_hour: Optional[int] = None, final: bool = False) -> dict[str, Any]:
    """Complete the account of one machine or volume after it was used (PM9): its end, its release and its bill, from the provider where
    a monitor can ask it and from the researcher where only a person saw it. It starts nothing and permits nothing. A lower bill
    lowers no charge; an established end replaces the time until which the machine had to be counted as running.

    What was observed and what is stated are kept apart (TV-1-P4.1, R2). A valid bill and the time for which the machine was seen
    running are written down first, by themselves. Only then the statements about its end, its release and its finality are judged; one
    that is refused leaves that consumption where it is and becomes no evidence."""
    ws, monitor = _usable(inputs), inputs.monitor
    now, plan = monitor.now(), inputs.configuration.plan_sha256
    known, asked = Liabilities(ws.consumption(plan)), {}
    pod = known.machines.get(name)
    if pod is None and name not in known.volumes:
        raise WorkflowRefused("nothing to reconcile", [f"no record of a machine or volume {name!r}; known: {sorted({*known.machines, *known.volumes})}"])
    if any(x is not None and (type(x) is not int or x < 0) for x in (billed_minor_units, stopped_minor_units_per_hour)):
        raise WorkflowRefused("no amount", ["a bill or price is a whole number of minor units"])
    if pod is None and stopped_minor_units_per_hour is not None:
        raise WorkflowRefused("no amount", ["a volume has the price of its quotation"])
    if not report_ref.strip():
        raise WorkflowRefused("no reference", ["what the account relies on is named"])
    problems: list[str] = []
    wrong: list[str] = []
    bills = [billed_minor_units]
    state = None

    def ask(what: str, source: Callable[[str], Any]) -> Any:
        """One that fails takes nothing of the other with it."""
        try:
            return source(pod.scope)                                                                 # type: ignore[union-attr]
        except ProviderUnavailable as exc:
            asked[what] = str(exc)
            wrong.extend([str(exc)] if isinstance(exc, WrongAnswer) else [])
        except Exception as exc:  # noqa: BLE001 - its text can hold what the provider said
            asked[what] = f"the answer could not be read ({type(exc).__name__})"
            wrong.append(asked[what])

    def priced(allocation: str) -> dict[str, int]:
        """The price in this answer if it is about this life, with what the quotation of this machine is known to add to it."""
        old, told = known.machines.get(allocation), state is not None and state.allocation == allocation and state.hourly_minor_units is not None
        return {**({"observed_minor_units_per_hour": state.hourly_minor_units} if told else {}), **(
            {"beside_minor_units_per_hour": old.beside} if old is not None and old.beside else {}), **(
                {"extra_seconds": old.extra, "quoted_minor_units_per_hour": old.quoted} if old is not None and old.extra else {})}

    if pod is not None and hasattr(monitor, "state"):
        state = ask("state", monitor.state)
        bills.append(ask("bill", monitor.bill))
        if state is not None:
            asked["running"] = state.statements["running"]
    same = state is not None and state.allocation == name
    running = state is not None and not state.stale and state.statements["running"]
    bill = max((b for b in bills if b is not None), default=None)
    about = dict(plan_sha256=plan, at=now, campaign_id=inputs.campaign_id, synthetic=_synthetic(inputs), reconciled_with=report_ref)

    def write(told: str, name: str, **figures: Any) -> None:
        more = {k: figures.pop(k) for k in ("machine", "volume", "final_reference", "price") if k in figures}
        try:
            W.record_consumption(ws.directory, allocation_id=name, figures=dict.fromkeys(W.FIGURES) | figures, **about, **more)      # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001 - nobody may overlook that it is missing
            raise WorkflowRefused("unresolved consumption", [f"{told} could not be written down ({type(exc).__name__}: {exc})"]) from exc

    # first the consumption, whatever becomes of the statements
    if bill is not None:
        write(f"a bill of {bill} minor units for {name}", name, billed_minor_units=bill, **({} if pod is not None else {"volume": _volume_of(known, name)}))
    if running and state.started_at is not None and state.started_at <= now:                         # this life, or another one of the same Pod
        write(f"that {state.allocation} is running", state.allocation, allocated_seconds=whole_seconds(state.started_at, now), machine={
            "scope": pod.scope, "started_at": state.started_at.isoformat(), "bounded_until": _bound_of(state, now, known, inputs),   # type: ignore[union-attr]
            "ended_at": None, "released_at": None, "stopped_minor_units_per_hour": pod.stopped_rate, **priced(state.allocation)})   # type: ignore[union-attr]
    elif state is not None and state.hourly_minor_units is not None:                                 # a price that is seen only now (TV-1-P5.1)
        if same and state.hourly_minor_units <= (pod.observed_rate or 0):                              # type: ignore[union-attr]
            pass                                       # it is written down already
        elif same:
            write(f"the price of {name}", name, machine={
                "scope": pod.scope, "started_at": pod.started_at.isoformat(), "bounded_until": pod.bounded_until and pod.bounded_until.isoformat(),      # type: ignore[union-attr]
                "ended_at": None, "released_at": None, "stopped_minor_units_per_hour": pod.stopped_rate, **priced(name)})            # type: ignore[union-attr]
        else:                                          # of an unknown or an unrecorded life: it counts for every one of this Pod
            write(f"the price of {pod.scope}", pod.scope, price={"scope": pod.scope, "observed_minor_units_per_hour": state.hourly_minor_units})         # type: ignore[union-attr]
    known = Liabilities(ws.consumption(plan))
    pod = known.machines.get(name)

    # then what is stated about the machine or the volume
    if state is not None and state.stale:
        wrong.append("the answer about its state is stale")
    elif running and (released_at or final or (ended_at and same)):
        problems.append("the provider says that this machine is running")
    elif state is not None and state.ended and same and ended_at is None and not running:
        ended_at = now                                 # it was seen to have ended; when exactly, nobody knows
    if final and wrong:                                # silence can be answered by a person; a contradiction is cleared up first
        problems += [f"nothing is final while the provider contradicts it: {x}" for x in wrong]
    begun = pod.started_at + timedelta(seconds=max(pod.observed_seconds - 1, 0)) if pod is not None else known.volumes[name].since
    for what, t in (("end", ended_at), ("release", released_at)):
        if t is not None and not (t.tzinfo is not None and begun <= t <= now):
            problems.append(f"its {what} lies before the last observation or in the future")
    if pod is None and ended_at is not None:
        problems.append("a volume is released, it does not end")
    if problems:
        raise WorkflowRefused("this account is not possible" + ("" if bill is None else "; the bill is recorded and stays charged"), problems)
    text = {k: None if t is None else t.astimezone(timezone.utc).isoformat() for k, t in (("ended_at", ended_at), ("released_at", released_at))}
    if pod is not None:
        more: dict[str, Any] = {"machine": {
            "scope": pod.scope, "started_at": pod.started_at.isoformat(), "bounded_until": pod.bounded_until and pod.bounded_until.isoformat(), **text,
            "stopped_minor_units_per_hour": pod.stopped_rate if stopped_minor_units_per_hour is None else stopped_minor_units_per_hour, **priced(name)}}
    else:
        more = {"volume": _volume_of(known, name, text["released_at"])}
    if any(text.values()) or stopped_minor_units_per_hour is not None:
        write(f"the end or release of {name}", name, **more)
    if final:                                          # what was found is kept, also where it is not enough
        lacks = [x for x in Liabilities(ws.consumption(plan)).outstanding(known.scope(name)) if x != UNCONFIRMED]
        if lacks:
            raise WorkflowRefused("this account is not complete; what was found is recorded, and it stays outstanding", [f"it lacks {x}" for x in lacks])
        write(f"that the bill of {name} is final", name, billed_minor_units=bill, **more, final_reference=report_ref)
    after = Liabilities(ws.consumption(plan))
    scopes = sorted({m.scope for m in after.machines.values()} | set(after.volumes))
    return {"document": "tv-reconciliation/1", "banner": BANNER if _synthetic(inputs) else None, "account": known.scope(name), "observed_minor_units": bill,
            "not_answered": asked, "outstanding": {k: x for k in scopes if (x := after.outstanding(k))}, "permits": [],
            "note": "nothing was started and no charge was lowered"}


def _usable(inputs: PhaseInputs) -> W.ResearcherWorkspace:
    ws, why = _workspace(inputs)
    if ws is None:
        raise WorkflowRefused("no usable accounting history", [str(why)])
    return ws
