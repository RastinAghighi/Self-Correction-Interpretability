"""Multi-metric qualification derived from committed evidence (TV-I2.3; D5 Option C, Q1-Q24).

:func:`qualify` takes a :class:`QualificationSource` - the campaign ledger, the signed execution documents and the places
where their results lie - and derives everything else: which checks the plan implies, what each planned case really
showed, which incidents are open, which decisions fit them, and the verdict of :func:`~.evidence.judge`. No success flag,
status or summary is accepted. Nothing is judged by a number that stands here: the limits are :data:`~.numerics.LIMITS`.

A verdict is a VALUE. Whoever needs one derives it again: :func:`gate_problems`, which the readiness evaluation calls for
every multi-metric record, repeats :func:`qualify` on the live source and compares. A stored or rebuilt verdict therefore
establishes nothing.

A source is SYNTHETIC if its signed documents are. Its verdict says so, comes from a plan of its own
(:data:`MINIATURE`), and no gate accepts it. A real source is judged only for the frozen plan."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, NamedTuple, Optional, Sequence

from ...contracts.base import ContractModel
from ...contracts.common import Sha256Hex
from ...contracts.execution_plan import DecisionSubject, EvidenceDecision, SignedReconciliation
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import canonical_json, content_digest
from . import numerics as N
from .calibration import EquivalenceCalibration
from .campaign_ledger import CampaignLedger
from .compare import PATHS, Distribution, sequence_outcomes
from .evidence import (ACCEPTANCE, BATCH_MATRIX, EVIDENCE, Check, CheckSpec, QualificationVerdict, judge,
                       qualification_scope)
from .execution import PretrainedExecutionPlan
from .fixture import FixtureManifest
from .plan import PlannedCase, TechnicalPlan, check_plan
from .preflight import architecture_digest
from .reader import CampaignReader
from .reference import METHODS, CacheFreeState
from .results import ReferenceStore, Result, ResultStore
from .supplement import LongDecodeSupplement

MINIATURE = "SYNTHETIC MINIATURE PLAN - tests the control flow and qualifies nothing real"
REAL = "TECHNICAL EVIDENCE - permits no scientific operation"
CALIBRATION, INDEPENDENT = ("TV-1", "TV-2", "TV-3"), ("TV-4", "TV-5")
# How observations are made and combined. What is compared with which limit belongs to the numerical policy, not here.
PROCEDURE: dict[str, Any] = {
    "version": "tv-multi-metric/1", "order": "exact integrity in the native type first, then FP64 metrics",
    "paths": [list(p) for p in PATHS], "methods": list(METHODS),
    "activation_metrics": list(N.ACTIVATION_METRICS), "distributions": ["raw_tv", "transformed_tv"],
    "combination": "every applicable metric at every required coordinate by itself; the worst outcome governs",
    "diagnostic_only": ["max_abs", "rmse", "norm_drift", "js_divergence_bits", "logit_max_abs", "top_overlap"],
    "batch_rows": "against the isolated references of the solo sequence with the same ids",
    "investigation": "blocks until a verified decision whose route the evidence supports"}
PROCEDURE_SHA256 = content_digest(PROCEDURE)
# worst first: how the outcomes of several observations combine
ORDER = ("fail", "undefined", "investigate", "blocked", "incomplete", "not_run", "inapplicable", "pass")


def worst_status(found: Sequence[str]) -> str:
    return min(found, key=ORDER.index, default="not_run")


class QualificationSource(NamedTuple):
    """Where the evidence is. ``ledger`` is open; :class:`~selfcorr.generation.authority.TechnicalAuthority` in its
    accounting-only mode is enough. ``documents`` are believed only as far as the signed members of the campaign name
    them. ``predecessors`` are earlier campaigns of the same validation, whose open incidents continue here."""

    ledger: CampaignLedger
    documents: tuple[PretrainedExecutionPlan, ...]
    assignments: Callable[[PretrainedExecutionPlan], Any]
    results: Path
    store: Any
    manifest: FixtureManifest
    plan: TechnicalPlan
    architecture: Mapping[str, Any]
    supplement: Optional[LongDecodeSupplement] = None
    calibration: Optional[EquivalenceCalibration] = None
    predecessors: tuple["QualificationSource", ...] = ()

    @property
    def synthetic(self) -> bool:
        return self.ledger.authority.synthetic or any(d.PURPOSE != "technical_validation" for d in self.documents)


class EvidenceReader(CampaignReader):
    """The campaign as one of its execution documents describes it. No model, no operation, no write."""

    def __init__(self, source: QualificationSource, document: PretrainedExecutionPlan):
        s = source
        self.plan, self.manifest, self.work, self.ledger, self.document = s.plan, s.manifest, s.ledger.work, s.ledger, document
        self.supplement, self.calibration, self.store = s.supplement, s.calibration, s.store
        self.assignments = a = s.assignments(document)
        frozen = s.ledger.configuration                # signed with every execution; what the caller hands over has to be it
        given = {"plan": s.plan.plan_sha256, "supplement": s.supplement and s.supplement.supplement_sha256,
                 "calibration": s.calibration and s.calibration.sha256}
        wrong = [k for k, v in given.items() if v != getattr(frozen, f"{k}_sha256")]
        wrong += ["fixture"] if s.manifest.manifest_sha256 != s.plan.fixture_sha256 else []
        wrong += ["architecture"] if architecture_digest(s.architecture) != document.architecture_sha256 else []
        wrong += ["assignments"] if (a.document, a.plan.plan_sha256, a.manifest.manifest_sha256, a.campaign_id) != (
            document, s.plan.plan_sha256, s.manifest.manifest_sha256, s.ledger.campaign_id) else []
        if wrong:
            raise SafetyGateError(f"the source hands over another {', '.join(wrong)} than the campaign was signed for")
        self.results = ResultStore(Path(s.results) / "operations")
        self.references = ReferenceStore(Path(s.results) / "references", complete=self._never, completed=s.ledger.reference)
        self.cases = {c.case_id: c for c in s.plan.cases}
        self.layers = int(s.architecture["num_hidden_layers"])
        self.dtype = {"bf16": "bfloat16", "fp32": "float32"}[document.precision]
        self.transform = Distribution(s.manifest.sampling["temperature"], s.manifest.sampling["top_p"])
        self._twins: dict[tuple, dict[str, Any]] = {}

    def twin_comparison(self, case_id: str, index: int, run: int = 0) -> dict[str, Any]:
        key = (case_id, index, run)
        if key not in self._twins:
            self._twins[key] = super().twin_comparison(*key)
        return self._twins[key]

    def rows_against_twins(self, content: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        """The comparisons that the plan asks for about the rows of one generation result."""
        if content["kind"] != "generation" or not content["verification"]["durable"] or not content["verification"]["observed"]:
            return
        for x, s in zip(content["sequences"], content["settlement"]):
            if s["state"] == "completed" and x["case_id"] in self.cases and self.twin(x["case_id"], x["sequence_index"]):
                try:
                    yield self.twin_comparison(x["case_id"], x["sequence_index"], x["run_index"])
                except SafetyGateError:                # no reference yet: reported as an incomplete observation
                    continue

    @staticmethod
    def _never(*_: Any) -> None:
        raise SafetyGateError("an evaluation completes no reference")


# -- identities --------------------------------------------------------------------------------------------------------------------


def configuration_identity(document: PretrainedExecutionPlan, storage_sha256: str) -> str:
    """Everything outside the workload that a qualified cell belongs to (Q18). Another file, device, driver, precision,
    attention backend, capture, storage or commit is another configuration."""
    return content_digest({
        "model": [document.model_id, document.model_revision, document.tokenizer_revision, document.architecture_sha256],
        "environment": document.environment.model_dump(mode="json"), "precision": document.precision, "cache": document.kv_cache,
        "devices": document.devices, "generation": document.generation_config_sha256,
        "capture": document.capture_config_sha256, "storage": storage_sha256})


def criteria(plan: TechnicalPlan, *, supplement=None, calibration=None, miniature: bool = False) -> dict[str, Any]:
    """What has to be approved before the first observation (Q4, Q21; D-349)."""
    return {"technical_plan_sha256": plan.plan_sha256, "numerical_policy_sha256": N.LIMITS.sha256,
            "reference_policy_sha256": plan.checkpoint_policy_sha256, "procedure_sha256": PROCEDURE_SHA256,
            "scope_sha256": content_digest([s.model_dump(mode="json") for s in qualification_scope(
                plan, miniature=miniature).values()]),
            "supplement_sha256": supplement.supplement_sha256 if supplement else None,
            "calibration_sha256": calibration.sha256 if calibration else None}


def cells_of(plan: TechnicalPlan) -> list[str]:
    return sorted({x.removeprefix("batch:") for c in plan.cases for x in c.covers if x.startswith("batch:")})


def criteria_subject(plan: TechnicalPlan, *, supplement=None, calibration=None, miniature: bool = False,
                     outcome: str = "approved") -> DecisionSubject:
    c = criteria(plan, supplement=supplement, calibration=calibration, miniature=miniature)
    return DecisionSubject(subject_id=content_digest(c), outcome=outcome, technical_plan_sha256=plan.plan_sha256,
                           numerical_policy_sha256=c["numerical_policy_sha256"],
                           reference_policy_sha256=c["reference_policy_sha256"], procedure_sha256=PROCEDURE_SHA256,
                           scope=tuple(cells_of(plan)) or ("shared",))


def subject_problems(d: EvidenceDecision, want: DecisionSubject) -> list[str]:
    """Which parts of a decision are not about ``want``. The outcome is compared as well: a rejection approves nothing."""
    got = d.subject
    if got is None:
        return ["it names no subject"]
    a, b = got.model_dump(mode="json"), want.model_dump(mode="json")
    return [f"another {k.removesuffix('_sha256').replace('_', ' ')}" for k in a if a[k] != b[k]]


def _decided(kind: str, decisions: Sequence[SignedReconciliation], trust, now) -> tuple[dict[str, EvidenceDecision], list[str]]:
    from ...authorization.verify import verified_decisions

    found, refused = verified_decisions(decisions, trust, now=now)
    return {k: d for k, d in found.items() if d.kind == kind}, refused


def calibration_subject(reader: CampaignReader, *, outcome: str = "approved") -> DecisionSubject:
    """The review of the calibration: every committed result of its phases, successful or not."""
    phases = {c.case_id for c in reader.plan.cases if c.phase in CALIBRATION}
    for x in (reader.supplement, reader.calibration):
        if x is not None:
            phases.add(getattr(x, "supplement_id", None) or x.calibration_id)                         # type: ignore[union-attr]
    found = set()
    for e in reader.ledger.history():
        d = e["detail"]
        if e["kind"] == "settle" and "units" in d and d.get("result_sha256") and \
                {u["unit"]["slot"]["case_id"] for u in d["units"]} & phases:
            found.add(d["result_sha256"])
    if not found:
        raise SafetyGateError("there is no calibration evidence to review")
    return DecisionSubject(
        subject_id=content_digest(sorted(found)), outcome=outcome, campaign_id=reader.ledger.campaign_id,
        technical_plan_sha256=reader.plan.plan_sha256, numerical_policy_sha256=reader.document.numerical_policy_sha256,
        configuration_sha256=configuration_identity(reader.document, reader.assignments.storage),
        reference_policy_sha256=reader.document.reference_policy_sha256, procedure_sha256=PROCEDURE_SHA256,
        scope=tuple(cells_of(reader.plan)) or ("shared",), evidence=tuple(sorted(found)))


def review_problems(reader: CampaignReader, decisions: Sequence[SignedReconciliation], trust, *, now=None) -> list[str]:
    """Why independent qualification may not start (Q21, TV-R). The signed plan of the execution names the review, so it
    existed before the owner signed; the review names exactly the calibration evidence that the campaign holds."""
    name = reader.ledger.plan.policies.get("calibration_review")
    if name is None:
        return ["needs the owner's review of the calibration; the signed plan names none"]
    reviews, refused = _decided("review_calibration", decisions, trust, now)
    d = reviews.get(name)
    if d is None:
        return [f"the owner's review {name} is not verified" + "".join(f"; {x}" for x in refused if x.startswith(name))]
    try:
        return [f"the owner's review {name} is about {p}" for p in subject_problems(d, calibration_subject(reader))]
    except SafetyGateError as exc:
        return [f"the owner's review {name}: {exc}"]


# -- what the cases showed ---------------------------------------------------------------------------------------------------------------


class Observation(NamedTuple):
    """One judged comparison or exact check of one sequence, as it was found."""

    case_id: str
    run_index: int
    sequence_index: int
    kind: Literal["integrity", "numerical", "behaviour", "execution"]
    status: str
    detail: str
    results: tuple[str, ...]                           # digests of the committed results it comes from
    report: Optional[Mapping[str, Any]] = None         # zones, worst values and every coordinate that is not green

    def record(self) -> dict[str, Any]:
        return {**self._asdict(), "results": list(self.results)}


ZONE_STATUS = {"green": "pass", "investigate": "investigate", "undefined": "undefined", "fail": "fail"}


def _numbers(comparisons: Mapping[str, Mapping[str, Any]]) -> tuple[str, str]:
    """(status, detail) from the counted zones themselves, never from a stated summary (Q12)."""
    zones: dict[str, int] = {}
    for t in comparisons.values():
        for z, n in t["zones"].items():
            zones[z] = zones.get(z, 0) + n
        if t["comparisons"] != sum(t["zones"].values()):
            return "fail", "the summary contradicts its own counts"
    status = worst_status([ZONE_STATUS[z] for z, n in zones.items() if n])
    return status, ", ".join(f"{n} {z}" for z, n in zones.items() if n) or "nothing was compared"


def _part(o: Observation, what: Optional[str]) -> str:
    """The status of one part of a numerical observation, from its listed coordinates; all of it where the list is cut."""
    if what is None or o.status == "pass" or not o.report or not all(t["not_green_listed_completely"] for t in o.report.values()):
        return o.status
    return worst_status([ZONE_STATUS[x["zone"]] for t in o.report.values() for x in t["not_green"] if x["what"] == what] or ["pass"])


class CaseEvidence:
    """Observations of every counted case of the plan, read once."""

    def __init__(self, source: QualificationSource, readers: Mapping[str, EvidenceReader]):
        self.source, self.readers, self.found = source, readers, {}                                  # type: ignore[var-annotated]
        self.problems: list[str] = []                  # contradictions; they block everything
        for c in source.plan.cases:
            if c.counted and c.evidence not in ("verification", "owner_checkpoint"):
                self.found[c.case_id] = list(self._case(c))

    def reader(self, r: Result) -> EvidenceReader:
        return self.readers[r.content["execution_sha256"]]

    def _case(self, c: PlannedCase) -> Iterator[Observation]:
        any_reader = next(iter(self.readers.values()), None)
        for run in range(c.runs):
            seen: set[int] = set()
            held = [] if any_reader is None else any_reader.settled(c.case_id, run)
            for key, d in held:
                failed = [u for u in d["units"] if u["state"] == "failed" and u["unit"]["slot"]["case_id"] == c.case_id]
                seen |= {u["unit"]["slot"]["sequence_index"] for u in failed}
                for u in failed:
                    yield Observation(c.case_id, run, u["unit"]["slot"]["sequence_index"], "execution", "fail" if u["failure"]
                                      not in ("hardware_fault", "process_interrupted", "infrastructure_timeout") else "incomplete",
                                      str(u["failure"]), (d["result_sha256"],) if d.get("result_sha256") else ())
            for _, r in [] if any_reader is None else any_reader._evidence(c.case_id, run):
                if r.content["execution_sha256"] not in self.readers:
                    self.problems.append(f"{c.case_id}: a result of an execution document that was not supplied")
                    continue
                for o in self._result(c, run, r):
                    seen.add(o.sequence_index)
                    yield o
            missing = set(range(c.sequences or c.reference_sequences or 1)) - seen
            if missing and not held:
                yield Observation(c.case_id, run, min(missing), "execution", "not_run", "no committed result", ())
            elif missing:
                yield Observation(c.case_id, run, min(missing), "execution", "incomplete", f"no completed sequence {sorted(missing)}", ())

    def _result(self, c: PlannedCase, run: int, r: Result) -> Iterator[Observation]:
        content, reader = r.content, self.reader(r)
        if c.case_id not in reader.document.case_ids:
            self.problems.append(f"{c.case_id}: executed outside the scope of its signed document")
        rows = [(i, x) for i, x in enumerate(content["sequences"]) if x["case_id"] == c.case_id and x["run_index"] == run]
        if content["kind"] == "generation":
            for pos, x in rows:
                if content["settlement"][pos]["state"] == "completed":
                    yield from self._generated(c, run, r, pos, x)
            return
        for _, x in rows:
            at = (c.case_id, run, x["sequence_index"])
            if content["kind"] == "references":
                yield from self._referenced(c, at, r)
                continue
            ok, control = not content.get("blockers"), content.get("control")
            if control is not None:
                ok = control["same_ids"]
            yield Observation(*at, "behaviour" if control is not None else "integrity", "pass" if ok else "fail",
                              "the independent generate call gives the same ids" if ok and control else
                              "; ".join(content.get("blockers") or ()) or "as required", (r.sha256,))

    def _generated(self, c: PlannedCase, run: int, r: Result, pos: int, x: Mapping[str, Any]) -> Iterator[Observation]:
        content, reader, i = r.content, self.reader(r), x["sequence_index"]
        at, v, done = (c.case_id, run, i), content["verification"], (r.sha256,)
        facts = content["facts"][pos]
        try:                                           # the input again from the plan, the fixture and the measured ids
            planned = next(a for a in ([a for b in reader.assignments.controlled(c.case_id, run) for a in b] if
                                       c.evidence == "controlled_feed" else reader.assignments.natural(c.case_id, run))
                           if a.unit.slot.sequence_index == i)
            same = planned.binding.model_dump(mode="json") == x["binding"] and list(planned.prompt) == facts["prompt"] and (
                planned.fed is None or list(planned.fed) == facts["emitted"])
        except (StopIteration, SchemaError, SafetyGateError):
            same = False
        yield Observation(*at, "integrity", "pass" if same else "fail", "the input is the planned one" if same else
                          "the recorded input or identity is not the planned one", done)
        yield Observation(*at, "execution", "pass", "completed, committed and settled", done)
        if v["observed"]:
            bad = v["execution"]
            yield Observation(*at, "behaviour", "fail" if bad else "pass", "; ".join(map(str, bad)) or
                              "masks, positions, cache rows, draws and termination as recomputed by the validator", done)
        if v["durable"] and v["observed"]:
            s, e = v["store"], x.get("exact") or {}
            prompt = str(x["capture"]["policy"]["scope"]).startswith("prompt")
            # the inventory again from the committed ids: one row per layer and processed position, the last id has none
            want = reader.layers * sum(len(f["emitted"]) - 1 + (len(f["prompt"]) if prompt else 0) for f in content["facts"]
                                       if not f["failed"] and f["emitted"])
            ok = e.get("status") == s["status"] and s["status"] == ("pass" if want else "not_applicable") and \
                s["expected"] == s["verified"] == s["declared"] == want and not s["problem_count"]
            yield Observation(*at, "integrity", "pass" if ok else "fail", f"{s['verified']} of {want} rows are stored once and "
                              "are bitwise the observed ones" if ok else f"{want} rows are expected, {s['verified']} of {s['declared']} "
                              f"stored ones are the observed ones: {s['problems'][:3] or e.get('bad') or s['status']}", done)
        control = content.get("control")
        if control is not None:
            ok = control["same_ids"] or not control["binding"]
            yield Observation(*at, "behaviour", "pass" if ok else "fail", ("the same ids as " if control["same_ids"] else
                              "other ids than ") + control["source"] + ("" if control["binding"] else " (diagnostic)"), done)
        if v["durable"] and v["observed"] and reader.twin(c.case_id, i) is not None:
            try:
                t = reader.twin_comparison(c.case_id, i, run)
            except SafetyGateError as exc:             # the solo sequence or its references are not there
                yield Observation(*at, "numerical", "incomplete", f"not compared: {exc}", done)
                return
            exact = [b for b in t["blockers"] if b.split()[0] in ("same_forward", "storage")]
            yield Observation(*at, "integrity", "fail" if exact else "pass", "; ".join(exact) or
                              "the compared originals are the observed ones", tuple(t["sources"]))
            status, detail = _numbers(t["comparisons"])
            if any(b.endswith(": missing") for b in t["blockers"]) and status in ("pass", "not_run"):
                status, detail = "incomplete", "; ".join(b for b in t["blockers"] if b.endswith(": missing"))
            yield Observation(*at, "numerical", status, detail, tuple(t["sources"]), t["comparisons"])

    def _referenced(self, c: PlannedCase, at, r: Result) -> Iterator[Observation]:
        """The judgement recorded with a reference, and its A-B part computed again from the stored states."""
        content, reader = r.content, self.reader(r)
        exact = [b for b in content["blockers"] if b.split()[0] in ("same_forward", "storage")]
        yield Observation(*at, "integrity", "fail" if exact else "pass", "; ".join(exact) or
                          "original states are the observed and the stored ones", (r.sha256,))
        mine = content["comparisons"]
        if self.source.plan.reference_policy is None and set(mine) != {"A-B"} or (
                self.source.plan.reference_policy is not None and "A-C" not in mine):
            self.problems.append(f"{c.case_id}: comparisons {sorted(mine)} are not those of its reference method")
        status, detail = _numbers(mine)
        open_ = [b for b in content["blockers"] if b not in exact]
        if open_ and status == "pass":
            status, detail = "incomplete", "; ".join(open_[:5])
        again = self.repeated(c, at[2])
        if again is not None and again != {k: mine["A-B"][k] for k in again}:
            yield Observation(*at, "numerical", "fail", "the comparison computed again from the stored states differs from the "
                              f"recorded one: {again['zones']}", (r.sha256,))
            yield Observation(*at, "numerical", _numbers({"A-B": again})[0], "computed again from the stored states", (r.sha256,),
                              {"A-B": again})
        yield Observation(*at, "numerical", status, detail, (r.sha256,), mine)

    def repeated(self, c: PlannedCase, index: int) -> Optional[dict[str, Any]]:
        """A-B of one sequence from the store, the validator's record and the finished isolated prefixes."""
        source = c.compare_with[0]
        reader = next(iter(self.readers.values()))
        for _, r in reader._evidence(source, 0):
            reader = self.reader(r)
        e = reader.establish(source, index)
        main = reader.reference_cases(source)["isolated_prefix"]
        real, p = reader.realized(e, main.case_id), len(e.facts.prompt_ids)
        at = sorted(real.coordinates(self.source.plan.reference_policy))
        isolated: dict[int, CacheFreeState] = {}
        for i in at:
            s = reader.references.state(reader.identity(e.facts.logical_ids[:p + i + 1], "isolated_prefix",
                                                        f"{e.case_id}#{e.index}"), p + i)
            if s is None:
                raise SchemaError(f"{c.case_id}: the isolated prefix at {i} is not there")
            isolated[i] = s
        states, exact = reader.original_states(e, at)
        _, _, tally = sequence_outcomes({"cached": states, "isolated_prefix": isolated}, {"required": [
            {"index": i, "methods": ["same_forward", "storage", "isolated_prefix"]} for i in at]}, exact, e.sampling)
        full = tally["A-B"].report()
        return {k: full[k] for k in ("comparisons", "zones", "worst", "not_green", "not_green_listed_completely")}

    def status(self, cases: Sequence[str], kinds: Sequence[str] = (), *, what: Optional[str] = None,
               waived: frozenset = frozenset()) -> tuple[str, str]:
        """(worst status, why) over these cases. ``waived``: observations that a verified decision replaced. ``what``:
        only the activation or only the distribution part of the numerical ones."""
        rows = [o for k in cases for o in self.found[k] if (not kinds or o.kind in (*kinds, "execution")) and
                (o.case_id, o.run_index, o.sequence_index, o.kind, o.status) not in waived]
        if what is not None:                           # an execution alone shows nothing numerical
            rows = [o for o in rows if o.kind == "numerical" or o.status != "pass"]
        found = [(o, _part(o, what)) for o in rows]
        status = worst_status([s for _, s in found]) if rows else "not_run"
        why = [f"{o.case_id}: {o.detail}" for o, s in found if s != "pass"]
        return status, "; ".join(dict.fromkeys(why))[:500] or ("" if rows else "nothing was observed")


# -- the derived result ---------------------------------------------------------------------------------------------------------------


class Qualification(ContractModel):
    """What :func:`qualify` derived, for reports and comparison. Rebuilding one proves nothing (Q3)."""

    label: Literal[(MINIATURE, REAL)]                                                                # type: ignore[valid-type]
    synthetic: bool
    campaign_id: str
    predecessors: tuple[str, ...]
    identities: dict[str, Any]                         # policies, procedure, plan, fixture, configuration, documents
    verdict: QualificationVerdict
    checks: tuple[Check, ...]
    requirements: dict[str, str]                       # check id -> required | target | optional
    observations: tuple[dict[str, Any], ...]
    incidents: tuple[dict[str, Any], ...]
    decisions: tuple[dict[str, Any], ...]
    refusals: tuple[str, ...]                          # decisions without effect, and why
    results: tuple[Sha256Hex, ...]                     # every committed result it was derived from
    accounting: dict[str, Any]
    uncovered_areas: tuple[str, ...]                   # acceptance areas that a miniature plan never touches
    scientific_execution: Literal["NO-GO"] = "NO-GO"

    @property
    def sha256(self) -> str:
        """Of what the evidence and the decisions say. Later accounting and decisions without effect change no verdict."""
        return content_digest(self.model_dump(mode="json", exclude={"accounting", "refusals"}))

    @property
    def supported(self) -> bool:
        return self.verdict.verdict != "none"

    def machine(self) -> str:
        return canonical_json({**self.model_dump(mode="json"), "verdict_sha256": self.sha256}) + "\n"

    def markdown(self) -> str:
        v, ids = self.verdict, self.identities
        out = [f"# {self.label}", "", f"Derived verdict: **{v.verdict}**. Supported cells: "
               f"{', '.join(v.supported_cells) or 'none'}. It permits nothing scientific: {self.scientific_execution}.", ""]
        out += ["Why nothing is supported:", "", *(f"- {x}" for x in v.reasons), ""] if v.reasons else []
        if v.unsupported_cells:
            out += ["| Excluded cell | Reasons |", "|---|---|", *(f"| {k} | {'; '.join(x)} |" for k, x in v.unsupported_cells.items()), ""]
        out += [f"- diagnostic: {x}" for x in v.diagnostics]
        out += ["", "## Identities", "", "| Identity | Value |", "|---|---|", *(
            f"| {k.removesuffix('_sha256').replace('_', ' ')} | {x if not isinstance(x, (dict, list)) else canonical_json(x)} |"
            for k, x in ids.items()), "", "## Checks", "", "| Check | Requirement | Status | Detail |", "|---|---|---|---|"]
        out += [f"| {c.check_id} | {self.requirements.get(c.check_id, 'not planned')} | {c.status} | {c.detail} |" for c in self.checks]
        out += ["", "## Observations", "", "| Sequence | Kind | Status | Detail | Worst values |", "|---|---|---|---|---|"]
        for o in self.observations:
            worst = "; ".join(f"{p}: " + ", ".join(f"{k} {x:.3g}" for k, x in t["worst"].items()) for p, t in (o["report"] or {}).items())
            out.append(f"| {o['case_id']} run {o['run_index']} #{o['sequence_index']} | {o['kind']} | {o['status']} | {o['detail']} | {worst} |")
        rows = [(o, p, x) for o in self.observations for p, t in (o["report"] or {}).items() for x in t["not_green"]]
        if rows:
            out += ["", "Every comparison that is not green, at its coordinate:", "", *(
                f"- {o['case_id']} run {o['run_index']} #{o['sequence_index']} {p} index {x.get('index')} layer {x['layer']}: {x['zone']}"
                for o, p, x in rows)]
        out += ["", "## Incidents", ""]
        for i in self.incidents:
            out.append(f"- `{i['incident_id']}` {i['category']} severity {i['severity']} {i['disposition']}: {i['summary']}. Affects "
                       f"{', '.join(i['cells']) or 'everything'}. State: {i['state']}" + (f" by `{i['decision_id']}` ({i['route']})" if
                                                                                          i["decision_id"] else "") +
                       "".join(f"; {x}" for x in i["reasons"]))
        out += [] if self.incidents else ["None."]
        out += ["", "## Decisions", "", *(f"- `{d['decision_id']}` {d['kind']} of {d['decided_at']}: {d['explanation']}" for d in self.decisions),
                *(f"- without effect: {x}" for x in self.refusals), *([] if self.decisions or self.refusals else ["None."])]
        out += ["", "## Accounting", "", *(f"- {k}: {canonical_json(x)}" for k, x in self.accounting.items())]
        if self.uncovered_areas:
            out += ["", "Acceptance areas outside this miniature plan: " + ", ".join(
                f"{a} {ACCEPTANCE[a]}" for a in self.uncovered_areas) + "."]
        return "\n".join(out) + f"\n\nVerdict digest: {self.sha256}\n"


def _documents(source: QualificationSource) -> tuple[dict[str, PretrainedExecutionPlan], list[str]]:
    """The execution documents that signed members of the campaign name. A result of any other is refused."""
    signed = {k: d["approval"]["plan"] for k, d in source.ledger._members().items()}
    named = {p["policies"].get("technical_execution_sha256"): p for p in signed.values()}
    out, problems = {}, []
    for d in source.documents:
        d = type(d).model_validate(d.model_dump(mode="json"))
        p = named.get(d.binding_sha256)
        if p is None:
            problems.append(f"the execution document {d.binding_sha256[:12]} belongs to no signed execution of this campaign")
        elif d.authorization_plan_id not in (None, p["plan_id"]):
            problems.append(f"the execution document {d.binding_sha256[:12]} names another approval")
        else:
            out[d.binding_sha256] = d
    used = {u["execution_plan_sha256"] for e in source.ledger.history() if "units" in e["detail"] for u in e["detail"]["units"]}
    if used - set(out):
        problems.append(f"{len(used - set(out))} execution(s) of this campaign without their document; their evidence cannot be read")
    return out, problems


def _criteria_problems(source: QualificationSource, decisions, trust, now) -> tuple[list[str], Optional[EvidenceDecision]]:
    """The criteria were approved before the observations: every signed plan names the same verified decision, so it
    existed when the owner signed, and its time precedes the first reservation (Q4, Q21; D-349)."""
    want = criteria_subject(source.plan, supplement=source.supplement, calibration=source.calibration, miniature=source.synthetic)
    names = {k: d["approval"]["plan"]["policies"].get("criteria_decision") for k, d in source.ledger._members().items()}
    if None in names.values():
        return [f"the signed plan of {sorted(k for k, v in names.items() if v is None)[0]} names no approval of the criteria"], None
    found, refused = _decided("approve_criteria", decisions, trust, now)
    out: list[str] = []
    first = min((datetime.fromisoformat(e["detail"]["at"]) for e in source.ledger.history() if "at" in e["detail"]), default=None)
    chosen = None
    for name in sorted(set(names.values())):
        d = found.get(name)
        if d is None:
            out += [f"the approval of the criteria {name} is not verified", *(x for x in refused if x.startswith(str(name)))]
            continue
        out += [f"the approval of the criteria is about {p}" for p in subject_problems(d, want)]
        if first is not None and d.decided_at > first:
            out.append(f"the criteria were approved at {d.decided_at.isoformat()}, after the first observation")
        chosen = d
    return out, chosen


def method_problems(source: QualificationSource, documents, decisions, trust, now) -> list[str]:
    """Why the hybrid reference is no qualified method (Q15): real RP11 evidence for every calibration sequence and an
    explicit owner decision about exactly it. A synthetic campaign can never supply either."""
    policy = source.plan.reference_policy
    if policy is None:
        return []
    out = [f"the reference method {policy.version} is an {policy.status}"]
    if source.synthetic:
        return [*out, "synthetic RP11 evidence and synthetic decisions qualify no reference method"]
    reader = EvidenceReader(source, next(iter(documents.values()))) if documents else None
    cal = source.calibration
    done = [] if reader is None or cal is None else reader.successful(cal.calibration_id)
    if not done:
        return [*out, "RP11 is not complete"]
    found, refused = _decided("approve_reference_method", decisions, trust, now)
    shas = tuple(sorted(r.sha256 for r in done))
    for d in found.values():
        s = d.subject
        if s is not None and (s.subject_id, s.outcome, s.evidence, s.numerical_policy_sha256, s.procedure_sha256) == (
                policy.sha256, "approved", shas, N.LIMITS.sha256, PROCEDURE_SHA256):
            return []
    return [*out, "no verified owner decision approves it for exactly this RP11 evidence", *refused]


def _shared(source: QualificationSource, documents: Mapping[str, PretrainedExecutionPlan], e: CaseEvidence) -> dict[str, tuple[str, str]]:
    """Checks that no case has by itself."""
    main = [d for d in documents.values() if not _diagnostic(source.plan, d)]
    out: dict[str, tuple[str, str]] = {}
    ids = {configuration_identity(d, e.readers[k].assignments.storage) for k, d in documents.items() if d in main}
    unknown = sorted({x for d in main for x in d.unresolved})
    out["environment"] = ("not_run", "no execution") if not main else ("fail", f"evidence of {len(ids)} configurations") if \
        len(ids) != 1 else ("incomplete", f"unresolved: {unknown}") if unknown else ("pass", "one signed configuration")
    # the loader verifies the files against the signed document before anything runs, so a committed result proves it
    loaded = any(o.results for rows in e.found.values() for o in rows)
    files = ("pass", "every execution loaded exactly the signed files") if main and loaded else ("not_run", "nothing was loaded")
    out["model_files"] = out["tokenizer"] = files
    measured, long = {}, []
    for r in e.readers.values():
        measured.update(r.assignments.prompts)
    planned = {c.case_id.removeprefix("natural-"): c.natural_prompt_tokens for c in source.plan.cases if c.group == "natural" and c.counted}
    long = [p for p, n in planned.items() if p in measured and len(measured[p].token_ids) > n]
    lacking = sorted(set(planned) - set(measured))
    out["prompt_lengths"] = ("incomplete", f"not measured: {lacking}") if lacking else ("fail", f"longer than planned: {long}") if \
        long else ("pass", f"{len(planned)} prompts within their planned bound")
    return out


def _diagnostic(plan: TechnicalPlan, d: PretrainedExecutionPlan) -> bool:
    """An execution whose cases all ask for another attention backend describes no qualified configuration."""
    by = {c.case_id: c for c in plan.cases}
    return all(k in by and by[k].settings.get("attention", "sdpa") != "sdpa" for k in d.case_ids)


KINDS = {"execution_and_termination": ("behaviour",), "sampler_replay": ("behaviour",), "same_forward_bits": ("integrity",),
         "coordinate_inventory": ("integrity",), "activation_numerics": ("numerical",), "distribution_numerics": ("numerical",),
         "natural_suite": (), "coverage": (), "device_memory": ("execution",)}


PART = {"activation_numerics": "activation", "distribution_numerics": "distribution"}


def _checks(source: QualificationSource, scope: Mapping[str, CheckSpec], e: CaseEvidence, shared, waived) -> list[Check]:
    """One :class:`Check` per planned check, from the observations alone."""
    cases = [c for c in source.plan.cases if c.case_id in e.found]
    out = []
    for k, spec in scope.items():
        name = k.partition(":")[2].partition("@")[0]
        if spec.inapplicable:
            status, detail = "inapplicable", spec.inapplicable
        elif not spec.cell and name in shared:
            status, detail = shared[name]
        elif spec.cell:
            mine = [c.case_id for c in cases if f"batch:{spec.cell}" in c.covers]
            mine += [c.case_id for c in cases if c.group == "cache_free" and c.compare_with[0] in mine]
            status, detail = e.status(mine, KINDS[name], what=PART.get(name), waived=waived)
            if name == "device_memory" and status == "pass":
                status, detail = _memory(e, mine)
        elif name in KINDS:
            required = [c for c in cases if c.requirement == "required" and not any(x.startswith("batch:") for x in c.covers)]
            mine = [c.case_id for c in required if name != "sampler_replay" or c.evidence == "natural_generation"]
            if name == "natural_suite":
                mine = [c.case_id for c in required if c.group == "natural"]
            status, detail = e.status(mine, KINDS[name], what=PART.get(name), waived=waived)
        elif name == "owner_review_after_calibration":
            status, detail = shared["review"]
        else:
            tier = [c for c in cases if name in c.covers and c.requirement == spec.requirement]
            own = [c.case_id for c in tier if not any(x.startswith("batch:") for x in c.covers)]
            in_cells = [e.status([c.case_id], (), waived=waived) for c in tier if c.case_id not in own]
            status, detail = e.status(own, (), waived=waived)
            if not own or status == "pass":            # a shortfall of a batch cell is charged to that cell, not to the label
                if any(x[0] == "pass" for x in in_cells) or (own and not in_cells):
                    status, detail = "pass", ""
                elif in_cells:
                    status, detail = min(in_cells, key=lambda x: ORDER.index(x[0]))
        out.append(Check(check=k.partition(":")[2].partition("@")[0], area=spec.area, status=status, cell=spec.cell,       # type: ignore[arg-type]
                         detail=detail, synthetic=source.synthetic))
    return out


def _memory(e: CaseEvidence, cases: Sequence[str]) -> tuple[str, str]:
    """The highest allocation of the accelerator. A CPU has none of its own: there the guard of every operation held."""
    peaks, cpu = [], True
    for k in cases:
        for reader in e.readers.values():
            for run in range(reader.cases[k].runs):
                for _, r in reader._evidence(k, run):
                    device = e.reader(r).document.environment.device or ""
                    cpu &= device.startswith("cpu")
                    peaks.append(r.content["accounting"].get("device_peak_bytes"))
    if cpu and peaks:
        return "pass", "a CPU fixture: the memory guard of every operation held; no statement about an accelerator"
    known = [p for p in peaks if p is not None]
    return ("pass", f"peak {max(known)} bytes") if known and len(known) == len(peaks) else ("incomplete", "no peak was recorded")


def qualify(source: QualificationSource, *, decisions: Sequence[SignedReconciliation] = (), trust=None, now: Optional[datetime] = None,
            claimed_cells: Optional[Sequence[str]] = None) -> Qualification:
    """Derive the verdict. ``trust`` is the trust of the receiver, not of the source."""
    from .reconciliation import open_incidents

    synthetic, plan = source.synthetic, type(source.plan).model_validate(source.plan.model_dump(mode="json"))
    reasons: list[str] = []
    if not synthetic:
        check_plan(plan, source.manifest)              # a real source is judged for the frozen plan and nothing else
    if trust is None or trust.fingerprint != source.ledger.trust.fingerprint or trust.purpose != source.ledger.trust.purpose:
        reasons.append("the campaign was not approved under the trust configuration of this evaluation")
    documents, problems = _documents(source)
    reasons += problems
    earlier = _earlier(source)
    for p in earlier:                                  # without its documents its incidents could not be derived
        reasons += [f"the earlier campaign {p.ledger.campaign_id}: {x}" for x in _documents(p)[1]]
    for d in documents.values():
        for name, got, want in (("numerical policy", d.numerical_policy_sha256, N.LIMITS.sha256),
                                ("reference policy", d.reference_policy_sha256, plan.checkpoint_policy_sha256),
                                ("technical plan", d.technical_plan_sha256, plan.plan_sha256)):
            if got != want:
                reasons.append(f"an execution was judged under another {name}")
    problems, approval = _criteria_problems(source, decisions, trust, now)
    reasons += problems + method_problems(source, documents, decisions, trust, now)
    readers = {k: EvidenceReader(source, d) for k, d in documents.items()}
    e = CaseEvidence(source, readers)
    shared = _shared(source, documents, e)
    shared["review"] = _review(source, readers, decisions, trust, now)
    states = open_incidents(source, e, decisions, trust, now=now)
    waived = frozenset(x for s in states for x in s.waived)
    scope = qualification_scope(plan, miniature=synthetic)
    checks = _checks(source, scope, e, shared, waived)
    needed = {f"{c}x{b}" for c, tiers in BATCH_MATRIX.items() for sizes in tiers[:2] for b in sizes} if not synthetic else {
        x.removeprefix("batch:") for c in plan.cases if c.requirement in ("required", "target") for x in c.covers if x.startswith("batch:")}
    others = _undeclared(source)
    if others:
        reasons.append(f"other campaigns are recorded here and were not supplied: {others}")
    reasons += [*dict.fromkeys(e.problems)]
    blocking = [s.incident_for_judge() for s in states if s.blocks]
    verdict = judge(plan, scope, checks, needed=needed, reasons=list(dict.fromkeys(reasons)), incidents=blocking, claimed_cells=claimed_cells)
    results = sorted({r for rows in e.found.values() for o in rows for r in o.results})
    main = [k for k, d in documents.items() if not _diagnostic(plan, d)]
    d0 = documents[main[0]] if main else None
    used = {i for s in states if s.decision_id for i in [s.decision_id]} | ({approval.reconciliation_id} if approval else set())
    used |= {str(m["approval"]["plan"]["policies"].get("calibration_review")) for m in source.ledger._members().values()}
    listed, refused = _all_decisions(decisions, trust, now)
    return Qualification(
        label=MINIATURE if synthetic else REAL, synthetic=synthetic, campaign_id=source.ledger.campaign_id,
        predecessors=tuple(sorted({p.ledger.campaign_id for p in earlier})), verdict=verdict, checks=tuple(checks),
        requirements={k: s.requirement for k, s in scope.items()}, identities={
            "technical_plan_sha256": plan.plan_sha256, "fixture_sha256": plan.fixture_sha256, "numerical_policy_sha256": N.LIMITS.sha256,
            "reference_policy_sha256": plan.checkpoint_policy_sha256, "reference_method": "isolated prefixes" if plan.reference_policy is None
            else f"{plan.reference_policy.version} ({plan.reference_policy.status})", "procedure": PROCEDURE["version"],
            "procedure_sha256": PROCEDURE_SHA256, "campaign_configuration_sha256": source.ledger.configuration.sha256,
            "configuration_sha256": configuration_identity(d0, readers[main[0]].assignments.storage) if d0 else None,
            "implementation_commit": d0.environment.implementation_commit if d0 else None, "model": d0.model_id if d0 else None,
            "model_revision": d0.model_revision if d0 else None, "tokenizer_revision": d0.tokenizer_revision if d0 else None,
            "device": d0.environment.device if d0 else None, "precision": d0.precision if d0 else None,
            "attention": d0.environment.attention_backend if d0 else None,
            "capture_sha256": d0.capture_config_sha256 if d0 else None, "evidence_categories": EVIDENCE,
            "execution_documents": sorted(documents)},
        observations=tuple(o.record() for rows in e.found.values() for o in rows),
        incidents=tuple(s.record() for s in states), refusals=tuple(refused), results=tuple(results),
        decisions=tuple({"decision_id": d.reconciliation_id, "kind": d.kind, "decided_at": d.decided_at.isoformat(),
                         "explanation": d.explanation, "report_ref": d.report_ref} for k, d in sorted(listed.items()) if k in used),
        accounting=source.ledger.report(),
        uncovered_areas=tuple(sorted(set(ACCEPTANCE) - {s.area for s in scope.values()})))


def _all_decisions(decisions, trust, now):
    from ...authorization.verify import verified_decisions

    found, refused = verified_decisions(decisions, trust, now=now)
    return {**found, **{x.decision.reconciliation_id: x.decision for x in decisions if x.decision.kind == "resolve_failure"}}, refused


def _earlier(source: QualificationSource) -> list[QualificationSource]:
    """Every campaign before this one, also those that an earlier one names."""
    out: list[QualificationSource] = []
    todo = list(source.predecessors)
    while todo:
        p = todo.pop(0)
        if all(p is not x for x in (source, *out)):
            out.append(p)
            todo += p.predecessors
    return out


def _undeclared(source: QualificationSource) -> list[str]:
    """Campaigns in the same accounting whose own ledger was not handed over: their incidents would be lost silently."""
    known = {Path(p.ledger.campaign_root).resolve() for p in (source, *_earlier(source))}
    root = source.ledger.trust.accounting_root
    return sorted(p.name.removeprefix("campaign-") for p in root.glob("campaign-*") if p.is_dir() and p.resolve() not in known)


def _review(source, readers: Mapping[str, EvidenceReader], decisions, trust, now) -> tuple[str, str]:
    """TV-R as the evaluation sees it: each signed plan with independent cases named a verified review of the
    calibration evidence that existed then."""
    late = {c.case_id for c in source.plan.cases if c.phase in INDEPENDENT}
    members = {m["approval"]["plan"]["policies"].get("technical_execution_sha256"): m["approval"]["plan"]["policies"]
               for m in source.ledger._members().values()}
    mine = {k: r for k, r in readers.items() if late & set(r.document.case_ids)}
    if not mine:
        return "not_run", "no independent qualification was executed"
    found, refused = _decided("review_calibration", decisions, trust, now)
    for k, r in mine.items():
        name = members[k].get("calibration_review")
        d = found.get(name)                                                                          # type: ignore[arg-type]
        if d is None:
            return "blocked", f"no verified review of the calibration precedes the independent work ({name})" + "".join(
                f"; {x}" for x in refused if x.startswith(str(name)))
        try:
            problems = subject_problems(d, calibration_subject(r))
        except SafetyGateError as exc:
            problems = [str(exc)]
        if problems:
            return "blocked", f"the review {name} is about {', '.join(problems)}"
    return "pass", "the owner reviewed exactly this calibration evidence before the independent work"


# -- readiness ---------------------------------------------------------------------------------------------------------------------------


def acceptance_subject(q: Qualification, *, outcome: str = "approved") -> DecisionSubject:
    """What the owner accepts: this verdict, derived from these results. It approves no execution."""
    i = q.identities
    return DecisionSubject(subject_id=q.sha256, outcome=outcome, campaign_id=q.campaign_id, technical_plan_sha256=i["technical_plan_sha256"],
                           configuration_sha256=i["configuration_sha256"], numerical_policy_sha256=i["numerical_policy_sha256"],
                           reference_policy_sha256=i["reference_policy_sha256"], procedure_sha256=i["procedure_sha256"],
                           scope=tuple(sorted(q.verdict.supported_cells)) or ("none",), evidence=q.results)


def dependencies_of(q: Qualification) -> dict[str, str]:
    """The component identities that a readiness record of this verdict states."""
    i = q.identities
    return {"capture_implementation": str(i["capture_sha256"]), "precision": str(i["precision"]), "backend": "hf_transformers",
            "numerical_policy": i["numerical_policy_sha256"], "reference_policy": i["reference_policy_sha256"],
            "measurement_procedure": i["procedure_sha256"], "execution_environment": str(i["configuration_sha256"]),
            "qualified_scope": ",".join(sorted(q.verdict.supported_cells))}


def accepted_by(q: Qualification, decisions, trust, now) -> tuple[Optional[str], list[str]]:
    """(the verified decision that accepts exactly this verdict, refused decisions). A rejection of it prevails."""
    found, refused = _decided("accept_qualification", decisions, trust, now)
    mine = [d for d in found.values() if d.subject is not None and d.subject.subject_id == q.sha256]
    if any(d.subject.outcome == "rejected" for d in mine):                                          # type: ignore[union-attr]
        return None, ["the owner rejected this verdict", *refused]
    return next((d.reconciliation_id for d in mine if not subject_problems(d, acceptance_subject(q))), None), refused


def gate_problems(ev, sources: Sequence[QualificationSource], decisions: Sequence[SignedReconciliation], trust, *,
                  now: Optional[datetime] = None) -> list[str]:
    """Why a multi-metric readiness record is not supported (empty: it is). Called by the readiness evaluation."""
    stated = ev.details.get("dependencies") or {}
    if ev.requirement_id == "multi_metric_criteria":
        c = ev.details.get("criteria")
        if not isinstance(c, dict):
            return ["it does not state the approved criteria"]
        want = {"numerical_policy": N.LIMITS.sha256, "measurement_procedure": PROCEDURE_SHA256,
                "reference_policy": c.get("reference_policy_sha256")}
        if any(stated.get(k) != v for k, v in want.items()) or c.get("numerical_policy_sha256") != N.LIMITS.sha256 or \
                c.get("procedure_sha256") != PROCEDURE_SHA256:
            return ["it was approved for another policy or procedure than the current one"]
        found, refused = _decided("approve_criteria", decisions, trust, now)
        d = found.get(str(ev.details.get("decision_id")))
        s = None if d is None else d.subject
        if s is None:
            return ["no verified owner decision approves these criteria", *refused]
        out = [] if (s.subject_id, s.outcome) == (content_digest(c), "approved") else ["the decision is about other criteria"]
        return out + ([] if trust.purpose == "production" else [
            "a decision under synthetic test trust settles no real requirement" if trust.purpose == "synthetic_test" else
            "a researcher-controlled decision closes no gate requirement: gates open towards scientific consumers, which this mode "
            "does not serve"])
    why = ["no live evidence was supplied from which its verdict could be derived again"]
    for source in sources:
        try:
            q = qualify(source, decisions=decisions, trust=trust, now=now, claimed_cells=ev.details.get("claimed_cells"))
        except (SchemaError, SafetyGateError) as exc:
            why.append(f"the evidence cannot be read: {exc}")
            continue
        if q.sha256 != ev.details.get("verdict_sha256"):
            why.append(f"the evidence now gives the verdict {q.sha256[:12]} ({q.verdict.verdict}), not the recorded one")
            continue
        out = [] if q.supported else [f"the derived verdict is none: {q.verdict.reasons[:3]}"]
        out += ["synthetic evidence qualifies nothing"] if q.synthetic else []
        out += ["it states other identities than its evidence"] if dict(stated) != dependencies_of(q) else []
        out += [f"it is bound to another {k.replace('_', ' ')} than its evidence" for k, got, have in (
            ("implementation_commit", ev.implementation_version, "implementation_commit"), ("model", ev.bound.model_id, "model"),
            ("model_revision", ev.bound.model_revision, "model_revision"),
            ("tokenizer_revision", ev.bound.tokenizer_revision, "tokenizer_revision")) if got != q.identities[have]]
        if not q.synthetic and trust is not None and trust.purpose != "production":
            out.append("a researcher-controlled acceptance closes no gate requirement: gates open towards scientific consumers, "
                       "which this mode does not serve")
        accepted, refused = accepted_by(q, decisions, trust, now)
        return out + ([] if accepted else ["no verified owner decision accepts exactly this verdict", *refused])
    return why
