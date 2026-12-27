"""Which logical work a frozen plan contains (TV-I2.1 correction; RT5, RT6, RCX19).

A :class:`WorkSlot` is a place in the planned work of one campaign: case, planned run, sequence number, method and, for a
reference, the planned coordinate or regime. It contains no plan digest, input, seed, configuration, assignment or
process, so none of them can turn attempted work into new work. :class:`LogicalUnit` adds that provenance.

A slot is only a claim until :class:`PlannedWork` finds it in the plan. Sequences are numbered, not named, so a
renamed or subdivided sequence, a run beyond the planned repetitions and a coordinate without an obligation have no
slot. Isolated prefixes follow from the REALIZED length and storage boundaries, which a :class:`RealizedSequence` states;
a later runner has to take them from verified records. Nothing here runs or authorizes anything."""

from __future__ import annotations

from typing import Collection, Iterable, Literal, Mapping, NamedTuple, Optional, Sequence

from pydantic import Field, StrictInt, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...contracts.purpose import ExecutionIdentity
from ...errors import SchemaError
from ...storage.ids import content_digest
from .calibration import EquivalenceCalibration
from .plan import PlannedCase, TechnicalPlan
from .reference import CHECKPOINTS, HYBRID, STORAGE_EVENTS, HybridReferencePolicy, select_checkpoints
from .supplement import LongDecodeSupplement

GENERATING = ("generation", "controlled_feed")         # a sequence attempt; reference and storage work is none
Method = Literal["generation", "controlled_feed", "isolated_prefix", "complete_causal", "changed_suffix",
                 "hidden_states", "storage"]
_ORIGIN = {"generation": "natural_sampled", "controlled_feed": "controlled_incremental_feed",
           "isolated_prefix": "reference_computation", "complete_causal": "reference_computation",
           "changed_suffix": "reference_computation", "hidden_states": "reference_computation"}


class WorkSlot(ContractModel):
    campaign_id: str = Field(min_length=1)             # named by the owner's authorization of the campaign
    case_id: str = Field(min_length=1)
    run_index: NonNegStrictInt                         # a planned warm-up or repetition is another slot, not a retry
    sequence_index: NonNegStrictInt                    # its number within the planned case
    method: Method
    coordinate: Optional[NonNegStrictInt] = None       # generated index an isolated prefix ends at
    regime: Optional[PosStrictInt] = None              # assigned cap of a complete forward of the supplement

    @model_validator(mode="after")
    def _check(self) -> "WorkSlot":
        if (self.method == "isolated_prefix") != (self.coordinate is not None):
            raise ValueError("an isolated prefix, and only that, names its planned coordinate")
        if self.regime is not None and self.method not in ("complete_causal", "changed_suffix"):
            raise ValueError("only a complete forward has a regime")
        return self


class LogicalUnit(ContractModel):
    """One slot with what is computed there. ``unit_id`` identifies the work for retries and comes from the slot alone;
    ``provenance_sha256`` covers everything and must not change between an attempt and its retry."""

    schema_version: Literal[2] = 2                     # 1 had the plan and the input in its identity and no coordinate
    slot: WorkSlot
    execution: ExecutionIdentity
    planned_by_sha256: Sha256Hex                       # the technical plan or the supplement that defines the case
    question_id: Optional[str] = Field(default=None, min_length=1)
    assignment_id: Optional[str] = None
    seed: Optional[NonNegStrictInt] = None
    input_sha256: Sha256Hex
    configuration_sha256: Sha256Hex

    @model_validator(mode="after")
    def _check(self) -> "LogicalUnit":
        if self.execution.purpose == "scientific_collection":
            raise ValueError("a technical campaign contains no scientific collection")
        want = _ORIGIN.get(self.slot.method)
        if self.execution.purpose == "technical_validation" and want and self.execution.input_origin != want:
            raise ValueError(f"{self.slot.method} has the input origin {want}")
        if (self.slot.method == "generation") != (self.question_id is not None):
            raise ValueError("a natural generation, and only that, names its question")
        return self

    @property
    def unit_id(self) -> str:
        return "tunit_" + content_digest(self.slot.model_dump(mode="json"))[:24]

    @property
    def provenance_sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    @property
    def generation_attempts(self) -> int:
        """What one physical attempt of this unit counts as; nobody states it."""
        return int(self.slot.method in GENERATING)


class RealizedSequence(ContractModel):
    """What a verified execution established about the sequence that a reference case recomputes."""

    case_id: str = Field(min_length=1)                 # of the reference case, or the supplement
    sequence_index: NonNegStrictInt
    sequence_id: str = Field(min_length=1)             # as the selection rule ranks it
    seed: StrictInt
    cap: PosStrictInt
    processed: NonNegStrictInt
    boundaries: tuple[tuple[str, tuple[StrictInt, ...]], ...]
    events: tuple[tuple[str, tuple[StrictInt, ...]], ...] = ()

    def coordinates(self, hybrid: Optional[HybridReferencePolicy]) -> set[int]:
        """The isolated prefixes the frozen rule asks for; ``None`` is the isolated policy."""
        opened, events = dict(self.boundaries), dict(self.events)
        if set(opened) != set(STORAGE_EVENTS):
            raise SchemaError(f"{self.case_id}: every kind of storage boundary is reported, an absent one as empty")
        kw = dict(cap=self.cap, seed=self.seed, sequence_id=self.sequence_id)
        if hybrid is not None:
            got = hybrid.select(self.processed, boundaries=opened, events=events, **kw)                # type: ignore[arg-type]
        else:
            both = {k: [i for b in v for i in (b - 1, b)] for k, v in opened.items()}
            got = select_checkpoints(self.processed, events={**events, **both}, policy=CHECKPOINTS, **kw)  # type: ignore[arg-type]
        return {c["index"] for c in got["selected"]}


class _Entry(NamedTuple):
    planned_by: str
    counted: bool                                      # required or target
    runs: int
    sequences: int
    method: str
    questions: tuple[str, ...] = ()
    seed: Optional[int] = None
    hybrid: Optional[HybridReferencePolicy] = None
    cap: Optional[int] = None                          # assigned cap of a natural source
    longest: Optional[int] = None                      # fed steps of a controlled source
    source: Optional[str] = None                       # the case whose sequences a reference reads


class WorkCounts(NamedTuple):
    questions: int                                     # distinct
    generation_attempts: int                           # first attempts
    retry_attempts: int                                # upper bound; the shared reserve decides


def _natural_question(c: PlannedCase, by: Mapping[str, PlannedCase]) -> tuple[str, ...]:
    """The questions a natural case samples from, in the order of its sequences: its own, or those of the suite cases
    it repeats."""
    source = [c.case_id] if c.group == "natural" else [
        d for d in (c.compare_with or c.depends_on) if by[d].group == "natural"]
    if len(source) != c.sequences:
        raise SchemaError(f"{c.case_id}: {len(source)} questions for {c.sequences} sequences")
    return tuple(s.removeprefix("natural-") for s in source)


class PlannedWork:
    """The slots of one frozen plan and, if they are selected, of the long-decode supplement and of the equivalence
    calibration (RP11), whose references read sequences the plan generates anyway. ``supplement_policy`` is the policy
    the supplement is bound to by digest.

    ``checkpoint_seed`` is the seed that the fixture fixes for the seeded checkpoints (TV-I2.2). With it, a realized
    sequence has to be ranked by exactly this seed and by its planned name (:meth:`ranked_as`). The campaign ledger
    requires it. Without it the earlier contract check remains, which compared a natural source with its SAMPLER seed."""

    def __init__(self, plan: TechnicalPlan, supplement: Optional[LongDecodeSupplement] = None,
                 calibration: Optional[EquivalenceCalibration] = None, *,
                 supplement_policy: HybridReferencePolicy = HYBRID, checkpoint_seed: Optional[int] = None) -> None:
        self.checkpoint_seed = checkpoint_seed
        plan = TechnicalPlan.model_validate(plan.model_dump(mode="json"))        # a copied plan is checked again
        by, entries = {c.case_id: c for c in plan.cases}, {}
        for c in plan.cases:
            base = dict(planned_by=plan.plan_sha256, counted=c.counted, runs=c.runs)
            if c.sequences and c.evidence == "controlled_feed":
                entries[c.case_id] = _Entry(**base, sequences=c.sequences, method="controlled_feed")
            elif c.sequences:
                seed = c.settings.get("seed")
                entries[c.case_id] = _Entry(**base, sequences=c.sequences, method="generation",
                                            questions=_natural_question(c, by), seed=None if seed is None else int(seed))  # type: ignore[arg-type]
            elif c.reference_sequences:
                s, named = by[c.compare_with[0]], c.settings.get("reference_method")
                entries[c.case_id] = _Entry(
                    **base, sequences=c.reference_sequences, hybrid=plan.reference_policy if named else None,
                    method="hidden_states" if c.group == "hidden_states" else str(named or "isolated_prefix"),
                    seed=int(s.settings["seed"]) if "seed" in s.settings else None,                    # type: ignore[arg-type]
                    cap=s.sampled_tokens // s.sequences or None, longest=s.fed_decode_tokens // s.sequences or None,
                    source=s.case_id)
            elif c.evidence == "storage_technical_payload":
                entries[c.case_id] = _Entry(**base, sequences=1, method="storage")
        self.sources = {plan.plan_sha256}
        self._cases, self._supplement = entries, None
        if supplement is not None:
            s = self._supplement = LongDecodeSupplement.model_validate(supplement.model_dump(mode="json"))
            if s.supplement_id in entries or s.fixture_sha256 != plan.fixture_sha256:
                raise SchemaError("the supplement does not belong beside this plan")
            if s.hybrid_policy_sha256 != supplement_policy.sha256:
                raise SchemaError("the supplement is bound to another reference policy")
            self.sources.add(s.supplement_sha256)
        self.supplement_policy = supplement_policy
        self._calibration = None
        if calibration is not None:
            c = self._calibration = EquivalenceCalibration.model_validate(calibration.model_dump(mode="json"))
            if c.plan_sha256 != plan.plan_sha256 or c.calibration_id in entries:
                raise SchemaError("the equivalence calibration does not belong beside this plan")
            self.sources.add(c.sha256)

    @staticmethod
    def ranked_as(source_case: str, sequence_index: int) -> str:
        """The name by which the checkpoint rule ranks the indices of one sequence: the fixture prompt, or the place of a
        controlled sequence in the plan."""
        return source_case.removeprefix("natural-") if source_case.startswith("natural-") else \
            f"{source_case}#{sequence_index}"

    def source_of(self, case_id: str) -> Optional[tuple[str, tuple[int, ...]]]:
        """(the planned case whose first run a reference case recomputes, regimes that cut it short). ``None``: the case
        recomputes nothing."""
        s, entry = self._supplement, self._cases.get(case_id)
        if s is not None and case_id == s.supplement_id:
            return case_id, tuple(s.assigned_caps)
        return None if entry is None or entry.source is None else (entry.source, ())

    @staticmethod
    def _calibration_problems(c: EquivalenceCalibration, slot: WorkSlot) -> list[str]:
        out = [] if slot.method in ("complete_causal", "changed_suffix") else [f"the calibration plans no {slot.method}"]
        if slot.run_index or slot.sequence_index >= len(c.sequences) or slot.regime is not None:
            out.append("no such planned run, sequence or regime")
        return out

    def _supplement_problems(self, s: LongDecodeSupplement, slot: WorkSlot) -> list[str]:
        feed = slot.method == "controlled_feed"
        if slot.method not in ("controlled_feed", "isolated_prefix", "complete_causal", "changed_suffix"):
            return [f"the supplement plans no {slot.method}"]
        out = []
        if slot.run_index >= (s.warmups + s.repetitions if feed else s.reference_repetitions) or slot.sequence_index:
            out.append("no such planned run or sequence")
        if slot.method in ("complete_causal", "changed_suffix") and slot.regime not in s.assigned_caps:
            out.append(f"{slot.regime} is no regime of the supplement")
        return out

    def problems(self, unit: LogicalUnit, realized: Sequence[RealizedSequence] = ()) -> list[str]:
        """Why ``unit`` is no planned work of this plan."""
        slot, s = unit.slot, self._supplement
        at = f"{slot.case_id} run {slot.run_index} sequence {slot.sequence_index}: "
        extra = s is not None and slot.case_id == s.supplement_id
        c = self._calibration if self._calibration and slot.case_id == self._calibration.calibration_id else None
        entry = self._cases.get(slot.case_id)
        if unit.planned_by_sha256 not in self.sources:
            return [at + "planned by another revision; no approved mapping between plans can be verified, so its "
                         "continuity is ambiguous (RT10)"]
        if entry is None and not extra and c is None:
            return [at + "no executable case of the plan"]
        if c is not None:
            out, source, seed = self._calibration_problems(c, slot), c.sha256, None
        elif extra:
            out = self._supplement_problems(s, slot)                                                   # type: ignore[arg-type]
            source, seed = s.supplement_sha256, None                                                   # type: ignore[union-attr]
        else:
            assert entry is not None
            source, seed = entry.planned_by, entry.seed if entry.method == "generation" else None
            out = [] if slot.method == entry.method else [f"the case plans {entry.method}, not {slot.method}"]
            if slot.run_index >= entry.runs or slot.sequence_index >= entry.sequences:
                out.append(f"{entry.runs} runs of {entry.sequences} sequences are planned")
            elif entry.questions and unit.question_id != entry.questions[slot.sequence_index]:
                out.append("another question than the plan names")
            if slot.regime is not None:
                out.append("only the supplement has regimes")
            if not entry.counted:
                out.append("optional or separately scoped work needs its own authorization")
        if unit.planned_by_sha256 != source:
            out.append("the case is defined by another planning artifact")
        if seed is not None and unit.seed != seed:
            out.append("another seed than the plan assigns")
        if not out and slot.method == "isolated_prefix":
            out += self._coordinate_problems(slot, entry, realized)
        return [at + x for x in out]

    def _coordinate_problems(self, slot: WorkSlot, entry: Optional[_Entry], realized: Sequence[RealizedSequence]
                             ) -> list[str]:
        known = [RealizedSequence.model_validate(r.model_dump(mode="json")) for r in realized
                 if (r.case_id, r.sequence_index) == (slot.case_id, slot.sequence_index)]
        if not known:
            return ["no realized sequence establishes its coordinates"]
        if len({r.cap for r in known}) != len(known):
            return ["the sequence was realized twice"]
        allowed: set[int] = set()
        for r in known:
            if entry is None:
                s = self._supplement
                assert s is not None
                fits = r.cap in s.assigned_caps and r.processed == s.processed(r.cap) and (
                    r.seed, r.sequence_id) == (s.checkpoint_seed, s.sequence_id)
            elif entry.cap is not None:
                fits = len(known) == 1 and r.cap == entry.cap and (self.checkpoint_seed is not None or
                                                                   r.seed == entry.seed)
            else:
                fits = len(known) == 1 and entry.longest is not None and r.cap <= entry.longest + 1
            if entry is not None and self.checkpoint_seed is not None:
                fits &= (r.seed, r.sequence_id) == (self.checkpoint_seed, self.ranked_as(
                    entry.source or "", slot.sequence_index))
            if not fits:
                return ["the realized sequence does not fit the plan"]
            allowed |= r.coordinates(self.supplement_policy if entry is None else entry.hybrid)
        return [] if slot.coordinate in allowed else [f"no obligation asks for a prefix at index {slot.coordinate}"]

    def counts(self) -> WorkCounts:
        """Required and target generation work, derived from the plan. Repeating a question adds no question, and a
        retry adds none either; reference and storage work is no generation attempt."""
        use = [e for e in self._cases.values() if e.counted and e.method in GENERATING]
        s = self._supplement
        n = sum(e.runs * e.sequences for e in use) + (s.warmups + s.repetitions if s else 0)
        return WorkCounts(len({q for e in use for q in e.questions}), n, n)


def distinct_questions(units: Iterable[LogicalUnit], known: Collection[str] = ()) -> int:
    return len({u.question_id for u in units if u.question_id is not None} - set(known))
