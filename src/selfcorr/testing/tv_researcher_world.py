"""The researcher-controlled workflow on a synthetic campaign (TV-1-P3). OFFLINE / SYNTHETIC.

The workflow, the ledger, the runner, the store, the references and the analysis are the production code. SIMULATED are the
model (random weights, exported by this process), its tokenizer, the provider with its clock, bill, notices and shutdown,
the implementation commit and the figures of the resource policy, which are those of the miniature and not the approved
ones. The workspace says ``synthetic_test``: it can never execute a pretrained document."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ..authorization.researcher import initialize_workspace, load_workspace, record_launch
from ..contracts.execution_plan import RESEARCHER, build_plan
from ..generation.authority import TechnicalAuthority
from ..storage.ids import content_digest
from ..validation.technical import runner as R
from ..validation.technical import workflow as WF
from ..validation.technical.execution import SyntheticExecutionPlan
from ..validation.technical.preflight import cpu_facts
from .tv_execution_world import QUOTE, SyntheticCampaign, mini_resources

RESEARCHER_NAME = "synthetic researcher"
VALIDATION, GENERATION = "bounded_pretrained_validation", "bounded_pretrained_generation_validation"


def unused(root: Path, name: str) -> Path:
    """``root/name``, or with a number where an earlier process used it."""
    return next(p for p in (root / f"{name}{n or ''}" for n in range(1000)) if not p.exists())


class ResearcherWorld:
    """One synthetic campaign seen through :mod:`~selfcorr.validation.technical.workflow`. Below a ``root`` that was used before
    it goes on with the workspace and the output that are there, as a later process does."""

    def __init__(self, base: SyntheticCampaign, root: Path, *, criteria: bool = True, eager: bool = True, rate: Optional[int] = None, **limits: Any):
        self.w = w = base.fresh(unused(root, "world"))
        w.quote = QUOTE
        if rate is not None:
            w.quote, w.limits = (x.model_copy(update={k: rate}) for x, k in ((QUOTE, "hourly_minor_units"), (w.limits, "money_minor_units_per_hour")))
        w.resources = mini_resources(w, **{"administrative": 8 << 20, **limits})
        self.workspace = root / "workspace"
        if self.workspace.exists():
            criteria = False
        else:
            initialize_workspace(self.workspace, RESEARCHER_NAME, purpose="synthetic_test")
        self.output = root / "output"
        self.output.mkdir(parents=True, exist_ok=True)
        self.eager = eager
        self.inputs = self.make()
        if criteria:
            self.approve()

    def approve(self, **kw: Any):
        return WF.approve_criteria(self.inputs, **{"explanation": "synthetic approval of the frozen criteria", "report_ref": "offline test", **kw})

    def documents(self) -> dict[str, SyntheticExecutionPlan]:
        """The three documents of the smoke with the lengths of the miniature tokenizer."""
        out = {}
        for operation, attention in ((VALIDATION, "sdpa"), (GENERATION, "sdpa"), *([(GENERATION, "eager")] if self.eager else [])):
            d, _ = self.w.signed("template", self.w.cases(operation, attention), operation=operation, attention=attention)
            data = d.model_dump(mode="json", exclude={"environment", "authorization_plan_id", "resource_allocation_sha256"})
            out[f"{operation} / {attention}"] = SyntheticExecutionPlan.model_validate({
                **data, "execution_mode": RESEARCHER, "environment": {"attention_backend": attention}})
        return out

    def make(self, **over: Any) -> WF.PhaseInputs:
        w = self.w
        return WF.PhaseInputs(**{**dict(
            phase="TV-1", manifest=w.manifest, plan=w.plan, supplement=w.supplement, calibration=w.calibration, work=w.work,
            configuration=w.configuration, policy=w.resources, documents=self.documents(), storage_config=w.storage_config,
            architecture=w.architecture, model_config=w.model_config, monitor=w.provider, campaign_id="tvc-synthetic",
            workspace=self.workspace, output=self.output, model_dir=w.model_dir, tokenizer_dir=w.tokenizer_dir, quote=w.quote,
            standard_storage_boundary=WF.NO_BOUNDARY, device=cpu_facts, clock=w.provider.now, synthetic_commit=w.commit), **over})

    def prepare(self) -> WF.Preparation:
        return WF.prepare(self.inputs)

    def run(self, manifest: Optional[WF.RunManifest] = None, **kw: Any) -> dict[str, Any]:
        return WF.run(self.inputs, manifest or self.prepare().manifest, **{"execute": True, **kw})

    def analyze(self) -> dict[str, Any]:
        return WF.analyze(self.inputs)


def with_defect(monkeypatch_setattr: Callable[..., None], defect: Callable[[Any], None], *, sessions: Sequence[int] = (0,)) -> None:
    """Change the model AFTER it was loaded and verified, in these sessions. The production code has no such seam: the caller
    replaces the loader of the runner for the time of a test or demonstration."""
    real, seen = R.TechnicalRunner._load, [0]

    def load(self, *a: Any, **kw: Any):
        model = real(self, *a, **kw)
        if seen[0] in sessions:
            defect(model)
        seen[0] += 1
        return model

    monkeypatch_setattr(R.TechnicalRunner, "_load", load)


class ResearcherCampaign(SyntheticCampaign):
    """A :class:`SyntheticCampaign` whose executions are launched by a researcher instead of signed by an owner. Everything
    after the authority is the same code, so the accepted resource scenarios run through it unchanged."""

    def signed(self, name: str, case_ids: Sequence[str], *, accounting_only: bool = False, **kw: Any):
        document, managed = super().signed(name, case_ids, **kw)
        place = self.root / "researcher"
        if not place.exists():
            initialize_workspace(place, RESEARCHER_NAME, purpose="synthetic_test")
        workspace = load_workspace(place)
        document = type(document).model_validate({**document.model_dump(mode="json"), "authorization_plan_id": None, "execution_mode": RESEARCHER})
        data = managed.approval.plan.model_dump(mode="json", exclude={"plan_id"})
        manifest = content_digest({"scenario": name, "document": document.binding_sha256})
        plan = build_plan(**{**data, "execution_mode": RESEARCHER, "policies": {
            **data["policies"], "technical_execution_sha256": document.binding_sha256, "manifest_sha256": manifest}})
        known = {x.plan.plan_id: x for x in workspace.launches()}
        launch = known.get(plan.plan_id) or record_launch(workspace, plan, manifest)
        return document.model_copy(update={"authorization_plan_id": plan.plan_id}), TechnicalAuthority(
            launch, managed.context, workspace=place, clock=self.provider.now, accounting_only=accounting_only)
