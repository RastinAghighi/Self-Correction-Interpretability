"""A miniature campaign that runs from approved criteria to a derived verdict (TV-I2.3; IV8). SYNTHETIC.

The frozen plan needs hundreds of executions, long contexts and storage phases that no CPU fixture stands for. This one
takes 16 cases of it, scales their lengths down, and gives them cell names that say so (contexts of 24 and 48 columns).
It is another plan with another digest: :data:`~selfcorr.validation.technical.qualification.MINIATURE`. The code that
runs, stores, compares, decides and judges is the production code; signer, provider, clock and model are simulated."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ..contracts.execution_plan import SignedReconciliation, build_decision
from ..generation.authority import TechnicalAuthority
from ..validation.technical import numerics as N
from ..validation.technical import plan as P
from ..validation.technical import qualification as Q
from ..validation.technical import reconciliation as RC
from ..validation.technical.budget import Amounts, CampaignAllocation
from ..validation.technical.campaign import configure
from ..validation.technical.reference import ReferenceWork
from ..validation.technical.runner import OperationFailed
from ..validation.technical.work import PlannedWork
from .m8_authorization import T0
from .tv_execution_world import GIB, SyntheticCampaign

FEED, NATURAL = "controlled_incremental_feed", "natural_sampled"
VALIDATION, QUALIFICATION = "bounded_pretrained_validation", "execution_configuration_validation"
# real case -> (tokens of its prefix, fed steps) of one sequence; natural cases keep their question and get a short cap
SCALED = {"512": (24, 16, 8), "2048": (48, 40, 8)}
CASES = ("verify-environment", "verify-model-and-tokenizer", "natural-tv1-ari-1", "cache-free-tv1-ari-1", "smoke-complete",
         "batch-cal-512-b1", "cache-free-batch-cal-512", "owner-review-after-calibration", "natural-tv1-ari-2",
         "cache-free-tv1-ari-2", "batch-qual-512-b1", "cache-free-batch-qual-512", "solo-batch-qual-512-rows2to2",
         "cache-free-batch-qual-512-rows2to2", "batch-qual-512-b2", "batch-qual-2048-b1", "cache-free-batch-qual-2048")
CAP, B2 = 16, "batch-qual-24-b2"


def _named(text: str) -> str:
    for old, (new, _, _) in SCALED.items():
        text = text.replace(f"-{old}", f"-{new}").replace(f":{old}x", f":{new}x")
    return text


def miniature_plan(manifest, *, target_b2: bool = False) -> P.TechnicalPlan:
    """The scaled selection. Dependencies on cases that are not selected are dropped with them."""
    real, out = {c.case_id: c for c in P.build_plan(manifest).cases}, []
    done: dict[str, P.PlannedCase] = {}
    for k in CASES:
        c = real[k]
        size = next((v for old, v in SCALED.items() if f"-{old}" in k), None)
        over: dict[str, Any] = {"case_id": _named(k), "covers": tuple(_named(x) for x in c.covers), "warmups": 0, "repetitions": 1,
                                **{f: tuple(_named(d) for d in getattr(c, f) if d in CASES) for f in ("depends_on", "compare_with")},
                                "fallback_from": ()}
        n = c.sequences
        if c.evidence == "controlled_feed" and size:
            over |= {"controlled_prefix_tokens": size[1] * n, "fed_decode_tokens": size[2] * n,
                     "settings": {**c.settings, "context": size[0]}, "stored_positions": size[2] * n if c.stored_positions else 0}
        elif c.group == "natural":
            over |= {"sampled_tokens": CAP, "stored_positions": CAP - 1, "settings": {**c.settings, "cap": CAP}}
        elif c.group == "cache_free":
            s = done[_named(c.compare_with[0])]
            steps = (s.fed_decode_tokens or s.sampled_tokens) // s.sequences
            length = (s.controlled_prefix_tokens or s.natural_prompt_tokens) // s.sequences + steps
            over |= {"reference_forwards": s.sequences * steps, "reference_tokens": s.sequences * steps * length}
        if target_b2 and k == "batch-qual-512-b2":
            over["requirement"] = "target"
        done[over["case_id"]] = made = type(c).model_validate({**c.model_dump(mode="json"), **over})
        out.append(made)
    return P.TechnicalPlan(fixture_sha256=manifest.manifest_sha256, limits_sha256=N.LIMITS.sha256, cases=out,
                           plan_sha256=P._digest(manifest.manifest_sha256, N.LIMITS.sha256, out))


class MiniatureCampaign(SyntheticCampaign):
    """``commit``: the implementation that this campaign claims to run. ``target_b2``: the batch of two is a target."""

    def __init__(self, root: Path, *, dtype: str = "float32", target_b2: bool = False, **kw):
        self.target_b2 = target_b2
        self.members: list = []                        # (execution document, its authority), in the order of their signature
        self._reading = None                           # the ledger of the last evaluation
        self.predecessors: tuple = ()
        self.log: list[SignedReconciliation] = []
        super().__init__(root, dtype=dtype, **kw)

    def _frozen(self) -> None:
        self.plan = miniature_plan(self.manifest, target_b2=self.target_b2)
        self.supplement = self.calibration = None
        self.work = PlannedWork(self.plan, checkpoint_seed=self.manifest.checkpoint_seed)
        n = self.work.counts()
        allocation = CampaignAllocation(
            primary=Amounts(questions=n.questions, generation_attempts=n.generation_attempts, generated_tokens=900_000,
                            storage_bytes=450 * GIB, gpu_seconds=18 * 3600, external_calls=0, money_minor_units=13_500),
            retry_reserve=Amounts(questions=0, generation_attempts=n.retry_attempts, generated_tokens=100_000, storage_bytes=50 * GIB,
                                  gpu_seconds=2 * 3600, external_calls=0, money_minor_units=1_500), currency="USD")
        self.configuration = configure(self.plan, None, None, ReferenceWork(5_000, 5_000_000), allocation=allocation)

    def fresh(self, root: Path) -> "MiniatureCampaign":
        out = super().fresh(root)
        out.members, out.log, out.decisions, out.predecessors, out._reading = [], [], (), (), None
        out.criteria = out.review = None
        return out

    def successor(self, root: Path, *, commit: Optional[str] = None, name: str = "tvc-synthetic-2") -> "MiniatureCampaign":
        """Another campaign of the same owner that answers for this one, perhaps with a corrected implementation."""
        out = self.fresh(root)
        out.commit, out.campaign_id, out.predecessors = commit or self.commit, name, (self.source(),)
        return out

    # -- decisions of the disposable owner
    def decide(self, kind: str, subject=None, *, at: Optional[datetime] = None, operation: str = QUALIFICATION, sign: bool = True, **over):
        data = dict(purpose="synthetic_test", kind=kind, operation=operation, explanation="synthetic decision of the disposable test owner",
                    report_ref="offline demonstration", decided_at=at or self.provider.now(), subject=subject)
        d = self.signer.decide(build_decision(**{**data, **over}))
        if sign:
            self.log.append(d)
            self.decisions = tuple(self.log)
        return d

    def approve_criteria(self, *, at: Optional[datetime] = None, **over):
        subject = Q.criteria_subject(self.plan, miniature=True)
        if over:
            subject = subject.model_copy(update=over)
        self.criteria = self.decide("approve_criteria", subject, at=at or T0 + timedelta(hours=1), operation=VALIDATION)
        return self.criteria

    def signed(self, name, case_ids, *, policies=None, **kw):
        policies = dict(policies or {})
        if getattr(self, "criteria", None) is not None:
            policies.setdefault("criteria_decision", self.criteria.decision.reconciliation_id)
        if getattr(self, "review", None) is not None and kw.get("operation") == QUALIFICATION:
            policies.setdefault("calibration_review", self.review.decision.reconciliation_id)
        document, authority = super().signed(name, case_ids, policies=policies, **kw)
        self.members.append((document, authority))
        return document, authority

    # -- execution
    def stage(self, name: str, ids: Sequence[str], *, defect: Optional[Callable[[Any], None]] = None, expect: Sequence[str] = (),
              **kw) -> None:
        """Run these cases in order under one signature. ``defect`` changes the loaded model; ``expect``: cases that fail."""
        r = self.execution(name, ids, **kw)
        try:
            if defect is not None:
                defect(r.model)
            for c in ids:
                try:
                    r.run_case(c)
                except OperationFailed:
                    if c not in expect:
                        raise
        finally:
            r.close()

    def calibrate(self, **kw) -> None:
        self.stage("smoke", ["natural-tv1-ari-1", "cache-free-tv1-ari-1"], operation=VALIDATION, origin=NATURAL, **kw)
        self.stage("calibration", ["batch-cal-24-b1", "cache-free-batch-cal-24"], operation=VALIDATION, origin=FEED, **kw)

    def approve_calibration(self, **over):
        s = self.source()
        subject = Q.calibration_subject(Q.EvidenceReader(s, s.documents[0]))
        if over:
            subject = subject.model_copy(update=over)
        self.review = self.decide("review_calibration", subject, operation=VALIDATION)
        return self.review

    def natural_qualification(self) -> None:
        self.stage("qualification-natural", ["natural-tv1-ari-2", "cache-free-tv1-ari-2"], operation=QUALIFICATION, origin=NATURAL)

    def batch_qualification(self, *, skip: Sequence[str] = (), defect=None, expect: Sequence[str] = (), **kw) -> None:
        """The two contexts of batch one and their references, then the batch of two (perhaps with ``defect``)."""
        ids = ["batch-qual-24-b1", "cache-free-batch-qual-24", "solo-batch-qual-24-rows2to2", "cache-free-batch-qual-24-rows2to2",
               "batch-qual-48-b1", "cache-free-batch-qual-48"]
        self.stage("qualification-batch", [c for c in ids if c not in skip], operation=QUALIFICATION, origin=FEED)
        if B2 not in skip:
            self.stage("qualification-b2", [B2], operation=QUALIFICATION, origin=FEED, defect=defect, expect=expect, **kw)

    def complete(self, **kw) -> "MiniatureCampaign":
        """Everything in its order: criteria, calibration, review, independent qualification."""
        self.approve_criteria()
        self.calibrate()
        self.approve_calibration()
        self.natural_qualification()
        self.batch_qualification(**kw)
        return self

    # -- evaluation
    def source(self) -> Q.QualificationSource:
        """The campaign through an authority that only reads accounting. No model is involved."""
        if self._reading is not None and self._reading.session is not None:
            self._reading.close()
        signed = self.members[-1][1]
        self._reading = self.ledger(TechnicalAuthority(signed.approval, signed.context, synthetic_trust=self.trust,
                                                       clock=self.provider.now, accounting_only=True))
        return Q.QualificationSource(
            ledger=self._reading, documents=tuple(d for d, _ in self.members), assignments=self.assignments, results=self.root / "results",
            store=self.store, manifest=self.manifest, plan=self.plan, architecture=self.architecture,
            predecessors=self.predecessors)

    def qualify(self, *, decisions: Optional[Sequence[SignedReconciliation]] = None, claimed_cells=None, source=None) -> Q.Qualification:
        from ..authorization.trust import load_synthetic_trust

        return Q.qualify(source or self.source(), decisions=self.log if decisions is None else decisions,
                         trust=load_synthetic_trust(self.trust), now=self.provider.now(), claimed_cells=claimed_cells)

    def dispose(self, incident_id: str, route: str, *, outcome: str = "approved", **over):
        """Sign what the evidence supports for this incident; refuses where it supports nothing."""
        p = RC.proposal_for(self.source(), incident_id, route, outcome=outcome)
        if p["problems"]:
            raise AssertionError(p["problems"])
        if route == "resolve_failure":
            from .m8_authorization import failure_decision

            d = self.signer.decide(failure_decision(p["failed"], p["relied_on"], decided_at=self.provider.now()))
            self.log.append(d)
            self.decisions = tuple(self.log)
            return d
        subject = p["subject"].model_copy(update=over) if over else p["subject"]
        return self.decide("dispose_finding", subject, operation=p["operation"], from_implementation=p["from_implementation"],
                           to_implementation=p["to_implementation"])


def numerical_defect(size: float, *, rows: int = 2, layer: int = 1) -> Callable[[Any], None]:
    """A synthetic error in the ORIGINAL execution: the output of one layer is scaled whenever ``rows`` rows decode
    together. Observer and store see the same wrong states, so only the independent references can find it."""
    def install(model) -> None:
        def scale(_, __, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[0] != rows or h.shape[1] != 1:
                return output
            h = h * (1.0 + size)
            return (h, *output[1:]) if isinstance(output, tuple) else h

        model.model.layers[layer].register_forward_hook(scale)
    return install
