"""A complete synthetic campaign for the bounded technical runner (TV-I2.2).

Everything that decides is the production code: the authority, the signed plan, the loader, the ledger, the engine, the
capture, the store, the references. SIMULATED are the signer (a disposable key), the provider of the machine
(:class:`SimulatedProvider`), the clock and the model: a tiny random-weight fixture exported to local files by this
process. The frozen plan and the frozen questions are the real ones, read with a byte-level test tokenizer."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ..contracts.common import RecordProvenance
from ..contracts.operation_readiness import EvidenceBinding, OperationContext
from ..contracts.purpose import ExecutionIdentity
from ..generation.authority import TechnicalAuthority
from ..storage.ids import content_digest
from ..validation.technical import numerics as N
from ..validation.technical import plan as P
from ..validation.technical import preflight as F
from ..validation.technical.assignments import TechnicalAssignments
from ..validation.technical.calibration import build_calibration
from ..validation.technical.budget import Amounts
from ..validation.technical.campaign import configure
from ..validation.technical.campaign_ledger import CampaignLedger
from ..validation.technical.execution import EnvironmentIdentity, SyntheticExecutionPlan, Workload
from ..validation.technical.fixture import load_manifest
from ..validation.technical.monitor import InfrastructureEvent, Readings, session_name
from ..validation.technical.reference import ReferenceWork
from ..validation.technical.resources import (METADATA_METHOD, METADATA_PRIMARY, METADATA_RETRY, OperationLimits, OperationProfile,
                                              PhaseAllocation, Pool, PriceQuote, ResourcePolicy, ScopeBinding,
                                              SupervisedPolicy)
from ..validation.technical.runner import TechnicalRunner, dense_policy
from ..validation.technical.work import PlannedWork
from .m8_authorization import T0, DisposableSigner, plan_for
from .tv_reference_fixtures import MINI_HYBRID, mini_supplement, model_of, token_streams

MODEL, REVISION, COMMIT = "tiny_llama_4l", "a" * 40, "b" * 40
GIB = 1 << 30
LIMITS = OperationLimits(
    session_seconds=300, base_seconds=60, decode_steps_per_second_floor=10, context_tokens_per_second_floor=100, money_minor_units_per_hour=100,
    metadata_bytes_per_sequence=3 << 20, validator_host_bytes=64 << 20, reference_host_bytes=64 << 20,
    temporary_disk_bytes=64 << 20, host_memory_bytes=8 << 20, device_memory_bytes=1 << 20)


QUOTE = PriceQuote(simulated=True, provider="simulated provider", currency="USD", hourly_minor_units=100, storage_minor_units_per_hour=0,
                   billing_increment_seconds=1, minimum_seconds=0, startup_minor_units=0, transfer_minor_units=0,
                   shutdown_minor_units=0, commitment_minor_units=0)


class SimulatedProvider:
    """The provider of a rented machine, for tests. ``tick`` seconds pass whenever the clock is read."""

    simulated = True

    def __init__(self, tick: float = 0.0):
        self.seconds, self.tick, self.notices = 0.0, tick, []                                         # type: float, float, list
        self.storage, self.host, self.device = 900 * GIB, 64 * GIB, 141 * GIB
        self.shutdown_after: Optional[float] = 24 * 3600.0
        self.armed: Optional[bool] = True
        self.on_clock: Optional[Callable[["SimulatedProvider"], None]] = None
        self.billed: Optional[int] = None              # a bill that does not follow the clock
        self.machine: Optional[str] = "sim-allocation-1"
        self.running: Optional[str] = None             # the session whose process runs on it

    def clock(self) -> float:
        self.seconds += self.tick
        if self.on_clock:
            self.on_clock(self)
        return self.seconds

    def now(self) -> datetime:
        return T0 + timedelta(days=1, seconds=self.seconds)

    def read(self) -> Readings:
        left = None if self.shutdown_after is None else int(self.shutdown_after - self.seconds)
        billed = int(self.seconds * 100 / 3600) if self.billed is None else self.billed
        return Readings(int(self.seconds), billed, self.storage, self.host, self.device, self.armed, left)

    def allocation(self) -> Optional[str]:
        return self.machine

    def events(self):
        return self.notices

    def report(self, kind: str = "process_interrupted", event_id: Optional[str] = None, **over) -> None:
        """A notice about the machine and the process that runs on it, unless ``over`` says otherwise."""
        self.notices = [*(self.notices or ()), InfrastructureEvent(**{
            "kind": kind, "event_id": event_id or f"sim-{len(self.notices or ()) + 1}", "source": "simulated provider", "at": self.now(),
            "detail": "simulated interruption notice", "allocation_id": self.machine,
            "affected": (self.running,) if self.running else (), **over})]


class Killed(BaseException):
    """The process ends here. No handler of the code under test catches it."""


class SyntheticCampaign:
    """One campaign with as many signed executions as a test opens."""

    def __init__(self, root: Path, *, dtype: str = "bfloat16", block_rows: int = 4, limits: OperationLimits = LIMITS,
                 campaign_id: str = "tvc-synthetic", provider: Optional[SimulatedProvider] = None,
                 reopen: bool = False, resources: Optional[Callable[["SyntheticCampaign"], ResourcePolicy]] = None):
        from ..activations.store import CaptureStorageConfig, LocalActivationStore
        from ..config.registry import Registry
        from ..generation.prompts import load_generation_config

        self.root, self.dtype, self.limits, self.campaign_id = Path(root), dtype, limits, campaign_id
        self.precision = {"bfloat16": "bf16", "float32": "fp32"}[dtype]
        self.provider = provider or SimulatedProvider()
        self.signer = DisposableSigner(self.root / "key", reopen=reopen)
        self.trust = self.signer.trust_directory(self.root / "trust")
        self.manifest, self.commit, self.decisions = load_manifest(), COMMIT, ()
        self._frozen()
        self.storage_config = CaptureStorageConfig(block_rows=block_rows, shard_max_bytes=64 << 10)
        self.store = LocalActivationStore(self.root / "store", create=not reopen)
        # a fixture counts only in the process that exported it: a second process exports the same files again
        self.model_dir, self.tokenizer_dir = (self.root / f"{k}{'-again' if reopen else ''}" for k in ("model", "tokenizer"))
        model, tok = model_of(dtype)
        F.export_offline_fixture(model, tok, self.model_dir, self.tokenizer_dir)
        self.model_config = Registry.load().model(MODEL)
        self.tokenizer = F.inspect_tokenizer(self.tokenizer_dir, self.model_config, self.manifest.prompt_template)
        self.architecture = F._json_file(self.model_dir / "config.json")
        self.prompts, self.prompt_problems = F.measure_prompts(
            self.manifest, self.tokenizer.tokenizer, planned={c.case_id.removeprefix("natural-"): c.natural_prompt_tokens
                                                              for c in self.plan.cases if c.group == "natural"})
        self.generation_config = load_generation_config()[1]
        self.streams = token_streams(self.supplement, self.tokenizer.tokenizer) if self.supplement else ()
        self.quote: Optional[PriceQuote] = None if resources is None else QUOTE
        self.resources: Optional[ResourcePolicy] = None if resources is None else resources(self)

    def _frozen(self) -> None:
        """The plan and everything that belongs to it."""
        self.plan = P.build_plan(self.manifest, reference_policy=MINI_HYBRID)
        self.supplement = mini_supplement(self.dtype)
        self.calibration = build_calibration(self.plan)
        self.work = PlannedWork(self.plan, self.supplement, self.calibration, supplement_policy=MINI_HYBRID,
                                checkpoint_seed=self.manifest.checkpoint_seed)
        self.configuration = configure(self.plan, self.supplement, self.calibration, ReferenceWork(40_000, 90_000_000),
                                       supplement_policy=MINI_HYBRID)

    def fresh(self, root: Path) -> "SyntheticCampaign":
        """The same frozen content and model files with an owner directory, provider, store and results of its own."""
        from ..activations.store import LocalActivationStore

        out = copy.copy(self)
        out.root, out.provider = Path(root), SimulatedProvider()
        out.trust = out.signer.trust_directory(out.root / "trust")
        out.store = LocalActivationStore(out.root / "store", create=True)
        return out

    def killed(self, case_id: str, point: str, scope: Sequence[str], *, name: str = "main",
               before: Optional[Callable[[], None]] = None, first: Sequence[str] = (), **kw) -> TechnicalRunner:
        """One session whose process ends at ``point`` of ``case_id``, a fault point of the runner or of the ledger."""
        armed = [False]

        def fault(at: str) -> None:
            if armed[0] and at == point:
                if before is not None:
                    before()
                raise Killed

        r = self.execution(name, scope, fault=fault, ledger_fault=fault, **kw)
        r.recover()
        for c in first:
            r.run_case(c)
        armed[0] = True
        try:
            r.run_case(case_id)
        except Killed:
            r.ledger._session = None                   # what the end of the process does
            return r
        raise AssertionError(f"{point} was never reached")

    def cases(self, operation: str, attention: str = "sdpa") -> list[str]:
        """The counted smoke cases of one operation, in dependency order, that one environment can execute."""
        return [c.case_id for c in self.plan.cases if c.phase == "TV-1" and c.counted and c.operation == operation and
                c.evidence != "verification" and c.settings.get("attention", "sdpa") == attention]

    def signed(self, name: str, case_ids: Sequence[str], *, operation: str = "bounded_pretrained_validation",
               origin: str = "natural_sampled", attention: str = "sdpa", workload: Optional[Workload] = None,
               over: Optional[dict[str, Any]] = None, policies: Optional[dict[str, str]] = None, accounting_only: bool = False
               ) -> tuple[SyntheticExecutionPlan, TechnicalAuthority]:
        """The execution document and its signed authority."""
        natural = origin == "natural_sampled"
        env = EnvironmentIdentity(
            model_files_sha256=F.take_inventory(self.model_dir).sha256, tokenizer_files_sha256=self.tokenizer.inventory.sha256,
            special_tokens=self.tokenizer.special, prompt_template_sha256=self.tokenizer.template_sha256,
            implementation_commit=self.commit, software_sha256=content_digest(F.software_identity("none")), device="cpu",
            device_memory_bytes=F.host_memory_bytes(), attention_backend=attention)
        document = SyntheticExecutionPlan(
            execution=ExecutionIdentity(purpose="synthetic_test", input_origin=origin), operation=operation,           # type: ignore[arg-type]
            technical_plan_sha256=self.plan.plan_sha256, case_ids=tuple(sorted(case_ids)), model_id=MODEL,
            model_revision=REVISION, tokenizer_revision=REVISION, architecture_sha256=F.architecture_digest(self.architecture),
            precision=self.precision, generation_config_sha256=self.generation_config,                          # type: ignore[arg-type]
            capture_config_sha256=content_digest(dense_policy().model_dump(mode="json")),
            numerical_policy_sha256=N.LIMITS.sha256, reference_policy_sha256=self.plan.checkpoint_policy_sha256,
            workload=workload or Workload(natural_prompt_tokens=300 if natural else 0,
                                          controlled_context_tokens=0 if natural else 300, generated_positions=128,
                                          allocated_context=428, batch_rows=8),
            environment=env, resource_allocation_sha256=self.limits.bind(self.configuration) if self.resources is None else
            self.resources.bind(self.limits))
        context = OperationContext(
            operation=operation, infrastructure_track="target_shared_pool", implementation_version=self.commit,             # type: ignore[arg-type]
            execution_scope=f"{self.campaign_id}: {name}", bound=EvidenceBinding(
                config_sha256=self.configuration.sha256, model_id=MODEL, model_revision=REVISION, tokenizer_revision=REVISION),
            dependencies={"precision": self.precision, "backend": "hf_transformers"})
        plan = plan_for(context, execution_id=f"exec-{name}", limits=dict(
            questions=32, generation_attempts=1336, generated_tokens=1_000_000, storage_bytes=500 * GIB, gpu_seconds=72_000,
            external_calls=0, money_minor_units=15_000, currency="USD"), policies={**document.policies(
                campaign_id=self.campaign_id, campaign_configuration_sha256=self.configuration.sha256), **self._resource_policies(), **(policies or {})},
            **(over or {}))
        document = document.model_copy(update={"authorization_plan_id": plan.plan_id})
        return document, TechnicalAuthority(self.signer.approve(plan), context, synthetic_trust=self.trust,
                                            clock=self.provider.now, accounting_only=accounting_only)

    def _resource_policies(self) -> dict[str, str]:
        if self.resources is None:
            return {}
        return {"resource_policy_sha256": self.resources.sha256, "campaign_phase": self.resources.phase.name,
                **({} if self.quote is None else {"price_quote_sha256": self.quote.sha256})}

    def observe(self, authority: TechnicalAuthority, attention: str = "sdpa"):
        return F.observe(authority, self.model_dir, self.tokenizer, attention=attention, synthetic_commit=self.commit)

    def ledger(self, authority: TechnicalAuthority, *, take_over: Optional[str] = None, **kw) -> CampaignLedger:
        out = CampaignLedger(authority, self.configuration, self.work, monitor=self.provider, **{
            "policy": self.resources, "quote": self.quote if self.resources else None, **kw})
        out.open(take_over=take_over)
        self.provider.running = session_name(authority.approval.plan.execution_id, out.session)
        return out

    def assignments(self, document: SyntheticExecutionPlan) -> TechnicalAssignments:
        from ..generation.engine import ENGINE
        from .builders import provenance

        return TechnicalAssignments(
            document, self.manifest, self.plan, self.prompts, campaign_id=self.campaign_id,
            provenance=RecordProvenance(**provenance()), storage_config_sha256=self.storage_config.digest(),
            supplement=self.supplement, engine=ENGINE, template_sha256=self.tokenizer.template_sha256)

    def execution(self, name: str, case_ids: Sequence[str], *, fault: Optional[Callable[[str], None]] = None,
                  take_over: Optional[str] = None, ledger_fault: Optional[Callable[[str], None]] = None, **kw
                  ) -> TechnicalRunner:
        """Everything one owner-signed execution needs, in the order a real one has: document, signature, observation,
        loading, ledger, assignments, runner."""
        document, authority = self.signed(name, case_ids, **kw)
        observed = self.observe(authority, document.environment.attention_backend or "")
        ledger = self.ledger(authority, take_over=take_over, fault=ledger_fault)
        return TechnicalRunner(
            authority=authority, document=document, observed=observed, manifest=self.manifest, plan=self.plan, work=self.work,
            ledger=ledger, model_dir=self.model_dir, architecture=self.architecture, tokenizer=self.tokenizer.tokenizer, assignments=self.assignments(document), limits=self.limits,
            storage_config=self.storage_config, store=self.store, results=self.root / "results", monitor=self.provider,
            supplement=self.supplement, calibration=self.calibration, fault=fault, decisions=self.decisions)

    def run_smoke(self) -> list:
        """All counted smoke cases in their planned order, over the three executions they need. Returns the runners."""
        out = []
        for name, operation, attention in (("smoke", "bounded_pretrained_validation", "sdpa"),
                                           ("smoke-controls", "bounded_pretrained_generation_validation", "sdpa")):
            ids = self.cases(operation, attention)
            r = self.execution(name, ids, operation=operation, attention=attention)
            for c in ids:
                if self.plan_case(c).settings.get("reference_method") != "complete_causal":            # done with the isolated ones
                    r.run_case(c)
            r.close()
            out.append(r)
        return out

    def plan_case(self, case_id: str) -> P.PlannedCase:
        return next(c for c in self.plan.cases if c.case_id == case_id)


def mini_resources(w: SyntheticCampaign, *, primary: Optional[dict[str, int]] = None, retry: Optional[dict[str, int]] = None,
                   administrative: int = 4 << 20, protected: int = 120, limits: Optional[OperationLimits] = None,
                   shared: Optional[int] = None, **pools: Any) -> ResourcePolicy:
    """A resource policy for the miniature smoke. SYNTHETIC figures of its own, not the approved ones: these fixtures have
    other lengths, dimensions and rates. ``primary`` and ``retry`` replace amounts, ``pools`` such as
    ``primary_metadata`` or ``retry_reference_forwards`` the rest. ``shared``: the second version, with that much money for shared
    infrastructure (TV-1-P5)."""
    cases = tuple(c.case_id for c in w.plan.cases if c.phase == "TV-1")
    env = dict(external_calls=0)

    def pool(name: str, amounts: dict[str, int], over: Optional[dict[str, int]]) -> Pool:
        g = {k: pools.get(f"{name}_{k}", v) for k, v in (("reference_forwards", 400), ("reference_tokens", 100_000), ("metadata_bytes", GIB))}
        return Pool(amounts=Amounts(**{**env, **amounts, **(over or {})}), **g)

    kind, more = (ResourcePolicy, {}) if shared is None else (SupervisedPolicy, {"infrastructure": {"money_minor_units": shared}})
    return kind(
        **more, predecessor_sha256=w.configuration.sha256, metadata_primary_bytes=pools.get("campaign_primary_metadata", METADATA_PRIMARY),
        metadata_retry_bytes=pools.get("campaign_retry_metadata", METADATA_RETRY), phase=PhaseAllocation(
            name="TV-1", case_ids=cases, administrative_bytes=administrative, protected_seconds=protected,
            primary=pool("primary", dict(questions=4, generation_attempts=22, generated_tokens=580, storage_bytes=6 * GIB,
                                         gpu_seconds=6000, money_minor_units=1000), primary),
            retry_reserve=pool("retry", dict(questions=0, generation_attempts=22, generated_tokens=580, storage_bytes=2 * GIB,
                                             gpu_seconds=3000, money_minor_units=500), retry)),
        profile=OperationProfile(limits=limits or w.limits, host_free_before_loading_bytes=48 << 20,
                                 device_free_before_loading_bytes=2 << 20, workspace_free_before_execution_bytes=GIB,
                                 preferred_host_memory_bytes=64 << 20),
        scope=ScopeBinding(
            fixture_sha256=w.manifest.manifest_sha256, technical_plan_sha256=w.plan.plan_sha256, numerical_policy_sha256=N.LIMITS.sha256,
            reference_policy_sha256=w.plan.checkpoint_policy_sha256, model_id=MODEL, model_revision=REVISION, tokenizer_revision=REVISION,
            architecture_sha256=F.architecture_digest(w.architecture), precision=w.precision, attention_backends=("eager", "sdpa"),  # type: ignore[arg-type]
            capture_config_sha256=content_digest(dense_policy().model_dump(mode="json")), storage_config_sha256=w.storage_config.digest(),
            metadata_method=METADATA_METHOD, max_prompt_tokens=300, max_generated_positions=128, max_batch_rows=8))
