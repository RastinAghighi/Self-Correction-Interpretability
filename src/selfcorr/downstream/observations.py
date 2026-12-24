"""Downstream scientific observations, audit metadata, matched layer coverage and dataset views (M7-D1, M7-D4;
D-287, D-290).

Three identities are kept apart:

1. **Scientific observation** (:class:`ScientificObservation`, ``obsv_``): the scientific question (task, horizon) at
   one original reasoning coordinate of one accepted trace, with its definite approved label and lightweight
   references to the authoritative M6 evidence (eligibility, annotation selection and version, anchor set,
   population) and to the trace-level original activation evidence (capture manifest, storage record, verification
   checkpoint). It names NO layer, dtype or transformation.
2. **Representation** (:class:`~selfcorr.downstream.representation.RepresentationSpec`, ``drep_``): which tensor
   features are delivered.
3. **Dataset view** (:class:`DatasetView`, ``dview_``): frozen observation membership x representation x weighting
   x normalization x ordering.

Observations are DERIVED, never relabelled: an observation exists exactly for each anchor that the authoritative
:class:`~selfcorr.contracts.research.TaskEligibilityRecord` places in the ``positive`` or ``negative`` state of the
population's task/horizon cell (which already intersects verified availability in every required layer). Every other
anchor state (censored, ineligible, uncertain, unresolved, activation_unavailable) is counted as an exclusion, never
converted. Labels and audit metadata are separate from features: feature access (retrieval) exposes only the declared
activation representation; :class:`AuditMetadata` keeps confounding covariates with their availability at the anchor
(``prefix``) or only retrospectively (``retrospective``) or ``unavailable`` - nothing is manufactured.

Matched comparisons (:func:`common_layer_coverage`) never change a frozen population silently: they produce an
explicitly identified :class:`ComparisonView` with the intended membership, the common verified membership and every
exclusion with its missing layers and affected traces / questions / leakage groups.

M7.1 (C1, D-304): every field that decides scientific use is protected. The observation-set id covers the
population identity and kind, the complete observation CONTENT (``observations_sha256``: a substituted record with an
unchanged observation id changes it) and the audit metadata; a dataset-view id covers its purpose, population kind,
task, horizon, research roles and observation content, and ``purpose`` must equal the purpose of the population kind
(a final-evaluation view relabelled ``training`` fails validation). Research roles must be roles of the population
kind (:data:`~selfcorr.contracts.research.POPULATION_ROLE`). Consumers re-validate records they receive
(``model_copy`` skips validation) and check that the observations they are given are EXACTLY the frozen view
membership (:func:`check_view_members`), whatever order they come in.

Scale note: an :class:`ObservationSet` lists its observations (a few hundred bytes each) in memory; this metadata grows
linearly with the number of observations of ONE task/horizon view (activation payloads are never held). A corpus-scale
deployment would page these references from the indexed evidence store (M8 review item).
"""

from __future__ import annotations

from typing import Literal, Mapping, Optional, Sequence

from pydantic import Field, JsonValue, model_validator

from ..contracts.base import ContractModel, Record, register_record
from ..contracts.common import NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex
from ..contracts.purpose import require_population_scope
from ..contracts.research import POPULATION_ROLE, PolicyRef
from ..errors import ConfigError, SafetyGateError
from ..storage.ids import artifact_id, content_digest
from .ordering import OrderingSpec
from .readiness import M7_AUTHORIZATION, Authorization, require_m7_operation
from .representation import RepresentationSpec


class ObservationRefused(SafetyGateError):
    """Inconsistent or non-authoritative evidence: no observation set is produced."""


TRAINING_KINDS = frozenset({"natural_training", "trace_balanced_training"})
DEVELOPMENT_KINDS = frozenset({"development_validation"})
CALIBRATION_KINDS = frozenset({"natural_calibration"})
FINAL_EVALUATION_KINDS = frozenset({"natural_final_evaluation", "balanced_final_evaluation"})
CONSUMABLE_KINDS = TRAINING_KINDS | DEVELOPMENT_KINDS | CALIBRATION_KINDS | FINAL_EVALUATION_KINDS
TRAINING_ROLES = ("training", "natural_training_reservoir")


def purpose_of(kind: str) -> str:
    if kind in TRAINING_KINDS:
        return "training"
    if kind in DEVELOPMENT_KINDS:
        return "development"
    if kind in CALIBRATION_KINDS:
        return "calibration"
    if kind in FINAL_EVALUATION_KINDS:
        return "final_evaluation"
    raise ObservationRefused(f"population kind {kind!r} is not consumable downstream (oversampled training has no "
                             "approved policy)")


class ScientificObservation(ContractModel):
    observation_id: str = Field(pattern=r"^obsv_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    trace_sha256: Sha256Hex
    attempt_id: str = Field(min_length=1)
    canonical_question_id: str = Field(min_length=1)
    leakage_group_id: str = Field(min_length=1)
    research_role: str = Field(min_length=1)
    population_id: str = Field(pattern=r"^rpop_[0-9a-f]{24}$")
    eligibility_id: str = Field(pattern=r"^telig_[0-9a-f]{24}$")
    annotation_selection_id: str = Field(pattern=r"^annsel_[0-9a-f]{24}$")
    annotation_version_id: str = Field(min_length=1)
    annotation_sha256: Sha256Hex
    task: Literal["P1", "P2", "P3", "P4", "P5"]
    horizon_tokens: Optional[PosStrictInt] = None
    anchor_set_id: str = Field(pattern=r"^anchset_[0-9a-f]{24}$")
    anchor_selector: str = Field(min_length=1)            # kind/selector_id/version of the anchor selection policy
    termination_convention: str = Field(min_length=1)
    # zero-based original coordinates (D-218): full_sequence_position = prompt_token_count + generated_position
    generated_position: NonNegStrictInt
    prompt_token_count: PosStrictInt
    full_sequence_position: NonNegStrictInt
    processed_generated_tokens: PosStrictInt
    label: Literal[0, 1]
    label_state: Literal["positive", "negative"]
    window_status: Optional[str] = None
    target_event_ids: list[str] = []
    target_onset_token: Optional[NonNegStrictInt] = None
    label_subtype: dict[str, JsonValue] = {}
    label_reason: str = ""
    # trace-level original activation evidence (references, not copies)
    capture_manifest_id: str = Field(pattern=r"^cap_[0-9a-f]{24}$")
    storage_record_id: str = Field(pattern=r"^astor_[0-9a-f]{24}$")
    verification_id: str = Field(pattern=r"^cverif_[0-9a-f]{24}$")
    logical_content_sha256: Sha256Hex
    availability_basis: Literal["verified_current", "retained_subset", "synthetic_fixture"]

    @model_validator(mode="after")
    def _check(self) -> "ScientificObservation":
        if self.full_sequence_position != self.prompt_token_count + self.generated_position:
            raise ValueError("full_sequence_position must equal prompt_token_count + generated_position")
        if self.generated_position >= self.processed_generated_tokens:
            raise ValueError("an observation needs an original activation: p < processed generated tokens (D-146)")
        if (self.label == 1) != (self.label_state == "positive"):
            raise ValueError("label and label_state disagree")
        if self.observation_id != observation_id(self):
            raise ValueError("observation_id is derived from the scientific identity")
        return self


def observation_id(o) -> str:
    get = o.get if isinstance(o, dict) else (lambda k: getattr(o, k))
    return artifact_id("scientific_observation", {k: get(k) for k in (
        "trace_sha256", "population_id", "eligibility_id", "task", "horizon_tokens", "anchor_set_id",
        "generated_position", "label")})


class Covariate(ContractModel):
    name: str = Field(min_length=1)
    value: JsonValue = None
    availability: Literal["prefix", "retrospective", "unavailable"]
    source: str = ""

    @model_validator(mode="after")
    def _check(self) -> "Covariate":
        if (self.availability == "unavailable") != (self.value is None):
            raise ValueError("an unavailable covariate has no value (never manufactured); available ones have one")
        return self


class AuditMetadata(ContractModel):
    """Confounding-analysis metadata of ONE observation. Never a model input."""

    observation_id: str = Field(pattern=r"^obsv_[0-9a-f]{24}$")
    covariates: list[Covariate]

    def get(self, name: str) -> Optional[Covariate]:
        return next((c for c in self.covariates if c.name == name), None)


def membership_digest(ids: Sequence[str]) -> str:
    return content_digest(list(ids))


@register_record
class ObservationSet(Record):
    schema_name: Literal["observation_set"] = "observation_set"
    schema_version: Literal[1] = 1

    observation_set_id: str = Field(pattern=r"^dobs_[0-9a-f]{24}$")
    population_id: str = Field(pattern=r"^rpop_[0-9a-f]{24}$")
    population_kind: str
    population_membership_sha256: Sha256Hex
    role_manifest_id: str
    annotation_selection_id: str
    task: Literal["P1", "P2", "P3", "P4", "P5"]
    horizon_tokens: Optional[PosStrictInt] = None
    termination_convention: str
    observations: list[ScientificObservation]            # canonical order: (trace_id, generated_position)
    membership_sha256: Sha256Hex
    observations_sha256: Sha256Hex                        # M7.1: complete observation CONTENT (not only ids)
    metadata: list[AuditMetadata]
    counts: dict[str, NonNegStrictInt]
    exclusions: dict[str, NonNegStrictInt]                # anchor state -> count (never converted to a label)
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ObservationSet":
        keys = [(o.trace_id, o.generated_position) for o in self.observations]
        if keys != sorted(set(keys)):
            raise ValueError("observations are unique and in canonical (trace, position) order")
        if any(o.task != self.task or o.horizon_tokens != self.horizon_tokens or o.population_id != self.population_id
               for o in self.observations):
            raise ValueError("every observation belongs to this population, task and horizon")
        if self.membership_sha256 != membership_digest([o.observation_id for o in self.observations]):
            raise ValueError("membership_sha256 does not match the observations")
        if self.observations_sha256 != observations_digest(self.observations):
            raise ValueError("observations_sha256 does not match the observation content")
        if [m.observation_id for m in self.metadata] != [o.observation_id for o in self.observations]:
            raise ValueError("one audit-metadata entry per observation, in observation order")
        purpose_of(self.population_kind)
        roles = POPULATION_ROLE.get(self.population_kind, ())
        bad = sorted({o.research_role for o in self.observations} - set(roles))
        if bad:
            raise ValueError(f"research roles {bad} are not roles of a {self.population_kind} population")
        if any(o.annotation_selection_id != self.annotation_selection_id for o in self.observations):
            raise ValueError("every observation uses the set's annotation selection")
        if self.observation_set_id != observation_set_id_of(self):
            raise ValueError("observation_set_id is derived from the population identity, kind, observation "
                             "content and metadata")
        return self

    def by_id(self) -> dict[str, ScientificObservation]:
        return {o.observation_id: o for o in self.observations}


def observations_digest(observations: Sequence) -> str:
    """Digest of the complete CONTENT of ``observations`` in the given order."""
    return content_digest([o.model_dump(mode="json") for o in observations])


def observation_set_id_of(s) -> str:
    get = s.get if isinstance(s, dict) else (lambda k: getattr(s, k))
    meta = get("metadata")
    return artifact_id("observation_set", {
        "population": get("population_id"), "kind": get("population_kind"),
        "population_members": get("population_membership_sha256"), "role_manifest": get("role_manifest_id"),
        "selection": get("annotation_selection_id"), "task": get("task"), "h": get("horizon_tokens"),
        "termination": get("termination_convention"), "members": get("membership_sha256"),
        "observations": get("observations_sha256"), "exclusions": dict(get("exclusions")),
        "metadata": content_digest([m.model_dump(mode="json") if hasattr(m, "model_dump") else m for m in meta])})


def revalidated(record):
    """Re-validate a record received by a consequential entry point (``model_copy(update=...)`` skips validation)."""
    return type(record).model_validate(record.model_dump())


def _selector_key(anchor_set) -> str:
    s = anchor_set.selector
    return f"{s.kind}/{s.selector_id}/{s.selector_version}"


def _metadata(obs: ScientificObservation, ev, subject, anchor_set, eligibility, origins, difficulty) -> AuditMetadata:
    p = obs.generated_position
    anchors = anchor_set.anchors.positions()
    cq = obs.canonical_question_id
    origin = (origins or {}).get(cq)
    diff = (difficulty or {}).get(cq)
    n = subject.generation_length
    cov = [
        Covariate(name="dataset_origin", value=origin, availability="prefix" if origin is not None else "unavailable",
                  source="caller-supplied question origin" if origin is not None else "not supplied"),
        Covariate(name="canonical_question_id", value=cq, availability="prefix", source="accepted trace binding"),
        Covariate(name="leakage_group_id", value=obs.leakage_group_id, availability="prefix",
                  source="accepted trace binding"),
        Covariate(name="difficulty", value=None if diff is None else diff[0],
                  availability="unavailable" if diff is None else "prefix",
                  source="not supplied" if diff is None else f"difficulty provenance: {diff[1]}"),
        Covariate(name="prefix_position", value=p, availability="prefix", source="generated-only anchor position"),
        Covariate(name="causal_progress_anchor_ordinal", value=anchors.index(p) + 1, availability="prefix",
                  source=f"ordinal among prefix-only anchors ({obs.anchor_selector})"),
        Covariate(name="trajectory_length", value=n, availability="retrospective",
                  source="emitted generated tokens of the complete trace (audit only)"),
        Covariate(name="fraction_of_trajectory", value=(p + 1) / n if n else None,
                  availability="retrospective" if n else "unavailable", source="(p+1) / final length (audit only)"),
        Covariate(name="termination", value=subject.termination, availability="retrospective",
                  source="final trace termination (audit only)"),
        Covariate(name="window_status", value=ev.window_status, availability="retrospective" if ev.window_status
                  is not None else "unavailable", source="label window (uses future tokens)"),
        Covariate(name="label_subtype", value=dict(ev.subtype) or None,
                  availability="retrospective" if ev.subtype else "unavailable", source="label derivation subtype"),
        Covariate(name="target_events", value=len(ev.target_event_ids), availability="retrospective",
                  source="linked target events (future evidence)"),
        Covariate(name="quota_class", value=eligibility.quota_class,
                  availability="retrospective" if eligibility.quota_class is not None else "unavailable",
                  source="annotation-derived trace class"),
    ]
    # M7.1 (C7): each label-subtype field is its own READABLE covariate (e.g. P2 active error categories); a missing
    # field stays missing (unknown), an empty list is an explicit "no category" value - nothing is inferred.
    for k, v in sorted(ev.subtype.items()):
        cov.append(Covariate(name=f"subtype:{k}", value=v, availability="retrospective" if v is not None else
                             "unavailable", source="authoritative label-derivation subtype (annotation evidence; "
                                                   "audit only)"))
    return AuditMetadata(observation_id=obs.observation_id, covariates=cov)


def build_observation_set(population, eligibilities, *, anchor_sets: Mapping[str, object],
                          subjects: Mapping[str, object], provenance: RecordProvenance,
                          origins: Optional[Mapping[str, str]] = None,
                          difficulty: Optional[Mapping[str, tuple]] = None) -> ObservationSet:
    """Observations of ONE frozen task-specific :class:`ResearchPopulationRecord` (see the module docstring).

    ``eligibilities`` are the authoritative records (any iterable; looked up by the members' eligibility ids),
    ``anchor_sets`` / ``subjects`` map trace id -> :class:`AnchorSetRecord` / accepted trace subject. ``origins`` and
    ``difficulty`` (question -> (value, provenance)) are optional; when absent they are recorded as unavailable."""
    require_m7_operation("offline_downstream_consumption", provenance=provenance)
    require_m7_operation("offline_downstream_consumption", provenance=population.provenance)
    if population.task is None:
        raise ObservationRefused("downstream observations are task-specific: the population names no task")
    purpose_of(population.kind)
    by_id = {e.eligibility_id: e for e in eligibilities}
    require_population_scope([by_id[m.eligibility_id] for m in population.members if m.eligibility_id in by_id],
                             provenance, what="eligibility")
    scopes = tuple(population.policy.params.get("scopes", ("primary",)))
    obs, meta, excl = [], [], {}
    for m in population.members:
        e = by_id.get(m.eligibility_id)
        if e is None:
            raise ObservationRefused(f"{m.trace_id}: the population's eligibility record {m.eligibility_id} was not "
                                     "supplied (members are never dropped)")
        if (e.trace_id, e.canonical_question_id, e.leakage_group_id) != (m.trace_id, m.canonical_question_id,
                                                                         m.leakage_group_id):
            raise ObservationRefused(f"{m.trace_id}: eligibility record disagrees with the population member")
        if e.annotation_selection_id != population.annotation_selection_id:
            raise ObservationRefused(f"{m.trace_id}: eligibility uses another annotation selection")
        if e.scope not in scopes:
            raise ObservationRefused(f"{m.trace_id}: eligibility scope {e.scope} is outside the population's scopes")
        if e.availability_basis not in ("verified_current", "retained_subset", "synthetic_fixture") or \
                e.verification_id is None:
            raise ObservationRefused(f"{m.trace_id}: no verification checkpoint behind the eligibility")
        cell = e.cell(population.task, population.horizon_tokens)
        if cell is None:
            raise ObservationRefused(f"{m.trace_id}: no {population.task}/{population.horizon_tokens} cell")
        a = anchor_sets.get(m.trace_id)
        s = subjects.get(m.trace_id)
        if a is None or s is None:
            raise ObservationRefused(f"{m.trace_id}: anchor set and accepted subject are required")
        if a.anchor_set_id != e.anchor_set_id or a.trace_sha256 != e.trace_sha256 or a.trace_id != e.trace_id:
            raise ObservationRefused(f"{m.trace_id}: the anchor set is not the one the eligibility bound")
        rs = s.revised_subject
        if s.trace_id != e.trace_id or rs.trace_sha256 != e.trace_sha256:
            raise ObservationRefused(f"{m.trace_id}: the accepted subject is another trace version")
        P = len(s.prompt_token_ids)
        if a.prompt_token_count != P or a.processed_generated_tokens != s.processed_generated_tokens:
            raise ObservationRefused(f"{m.trace_id}: shifted coordinates (anchor set vs accepted trace accounting)")
        for st in ("censored", "ineligible", "uncertain", "unresolved", "activation_unavailable"):
            if cell.count(st):
                excl[st] = excl.get(st, 0) + cell.count(st)
        for k, v in cell.unavailable_by_state.items():
            excl[f"activation_unavailable:{k}"] = excl.get(f"activation_unavailable:{k}", 0) + v.count
        made = 0
        for ev in cell.evidence:
            if not ev.available or ev.convention_state not in ("positive", "negative"):
                continue
            state = ev.convention_state
            if ev.position not in getattr(cell, state) or ev.position not in a.anchors:
                raise ObservationRefused(f"{m.trace_id}: evidence of position {ev.position} disagrees with its cell")
            data = dict(trace_id=e.trace_id, trace_sha256=e.trace_sha256, attempt_id=rs.attempt_id,
                        canonical_question_id=e.canonical_question_id, leakage_group_id=e.leakage_group_id,
                        research_role=e.research_role, population_id=population.population_id,
                        eligibility_id=e.eligibility_id, annotation_selection_id=e.annotation_selection_id,
                        annotation_version_id=e.annotation_version_id, annotation_sha256=e.annotation_sha256,
                        task=population.task, horizon_tokens=population.horizon_tokens,
                        anchor_set_id=a.anchor_set_id, anchor_selector=_selector_key(a),
                        termination_convention=e.termination_convention.key, generated_position=ev.position,
                        prompt_token_count=P, full_sequence_position=P + ev.position,
                        processed_generated_tokens=s.processed_generated_tokens, label=int(state == "positive"),
                        label_state=state, window_status=ev.window_status, target_event_ids=list(ev.target_event_ids),
                        target_onset_token=ev.target_onset_token, label_subtype=dict(ev.subtype),
                        label_reason=ev.reason, capture_manifest_id=e.capture_manifest_id,
                        storage_record_id=e.storage_record_id, verification_id=e.verification_id,
                        logical_content_sha256=e.logical_content_sha256, availability_basis=e.availability_basis)
            o = ScientificObservation(observation_id=observation_id(data), **data)
            obs.append(o)
            meta.append(_metadata(o, ev, s, a, e, origins, difficulty))
            made += 1
        n_def = cell.positive.count + cell.negative.count
        if made != n_def:
            raise ObservationRefused(f"{m.trace_id}: {n_def} definite labels but {made} observations (evidence is "
                                     "incomplete; nothing is inferred)")
        if made == 0:
            raise ObservationRefused(f"{m.trace_id}: a population member without definite labels for "
                                     f"{population.task}/{population.horizon_tokens}")
    order = sorted(range(len(obs)), key=lambda i: (obs[i].trace_id, obs[i].generated_position))
    obs = [obs[i] for i in order]
    meta = [meta[i] for i in order]
    mem = membership_digest([o.observation_id for o in obs])
    osha = observations_digest(obs)
    counts = {"observations": len(obs), "positives": sum(o.label for o in obs),
              "negatives": sum(1 - o.label for o in obs), "traces": len({o.trace_id for o in obs}),
              "questions": len({o.canonical_question_id for o in obs}),
              "leakage_groups": len({o.leakage_group_id for o in obs}), "population_members": len(population.members)}
    data = dict(population_id=population.population_id, population_kind=population.kind,
                population_membership_sha256=population.membership_sha256,
                role_manifest_id=population.role_manifest_id,
                annotation_selection_id=population.annotation_selection_id, task=population.task,
                horizon_tokens=population.horizon_tokens,
                termination_convention=obs[0].termination_convention if obs else "none", observations=obs,
                membership_sha256=mem, observations_sha256=osha, metadata=meta, counts=counts,
                exclusions=dict(sorted(excl.items())))
    return ObservationSet(observation_set_id=observation_set_id_of(data), provenance=provenance, **data)


# ------------------------------------------------------------------------------------------------ matched coverage


class LayerExclusion(ContractModel):
    observation_id: str
    trace_id: str
    missing_layers: list[NonNegStrictInt]
    reason: str


@register_record
class ComparisonView(Record):
    """Common verified membership of one observation set across a declared comparison layer set (D-290)."""

    schema_name: Literal["comparison_view"] = "comparison_view"
    schema_version: Literal[1] = 1

    comparison_id: str = Field(pattern=r"^dcmp_[0-9a-f]{24}$")
    observation_set_id: str = Field(pattern=r"^dobs_[0-9a-f]{24}$")
    layers: list[NonNegStrictInt] = Field(min_length=1)
    intended_count: NonNegStrictInt
    intended_membership_sha256: Sha256Hex
    common_ids: list[str]
    common_membership_sha256: Sha256Hex
    excluded: list[LayerExclusion]
    missing_by_layer: dict[str, NonNegStrictInt]
    affected: dict[str, JsonValue]
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ComparisonView":
        if self.layers != sorted(set(self.layers)):
            raise ValueError("comparison layers are unique and sorted")
        if len(self.common_ids) + len(self.excluded) != self.intended_count:
            raise ValueError("every intended observation is either common or an explicit exclusion")
        if self.common_membership_sha256 != membership_digest(self.common_ids):
            raise ValueError("common membership digest mismatch")
        if self.comparison_id != artifact_id("comparison_view", {
                "set": self.observation_set_id, "layers": self.layers, "common": self.common_membership_sha256}):
            raise ValueError("comparison_id is derived from the set, the layers and the common membership")
        return self


def common_layer_coverage(obs_set: ObservationSet, verifications: Mapping[str, object], layers: Sequence[int], *,
                          provenance: RecordProvenance) -> ComparisonView:
    """Observations of ``obs_set`` whose original activation is verified in EVERY comparison layer by the SAME
    verification checkpoint the observation is bound to. A different checkpoint is refused (re-derive eligibility
    instead); a missing one excludes the trace's observations explicitly."""
    require_m7_operation("offline_downstream_consumption", provenance=provenance)
    Ls = sorted({int(x) for x in layers})
    if not Ls:
        raise ConfigError("comparison layers must be given explicitly")
    common, excluded, missing = [], [], {str(L): 0 for L in Ls}
    for o in obs_set.observations:
        v = verifications.get(o.trace_id)
        if v is None:
            miss, why = Ls, "no verification checkpoint supplied for the trace"
        else:
            if v.verification_id != o.verification_id:
                raise ObservationRefused(f"{o.trace_id}: verification {v.verification_id} is not the checkpoint the "
                                         f"observation is bound to ({o.verification_id})")
            miss = [L for L in Ls if o.full_sequence_position not in v.stored_positions(L)]
            why = "original activation not verified in the comparison layer(s)" if miss else ""
        if miss:
            excluded.append(LayerExclusion(observation_id=o.observation_id, trace_id=o.trace_id, missing_layers=miss,
                                           reason=why))
            for L in miss:
                missing[str(L)] += 1
        else:
            common.append(o.observation_id)
    by = obs_set.by_id()
    ex = [by[x.observation_id] for x in excluded]
    affected = {"traces": sorted({o.trace_id for o in ex}), "questions": sorted({o.canonical_question_id for o in ex}),
                "leakage_groups": sorted({o.leakage_group_id for o in ex}),
                "positives_excluded": sum(o.label for o in ex), "negatives_excluded": sum(1 - o.label for o in ex)}
    affected.update({"trace_count": len(affected["traces"]), "question_count": len(affected["questions"]),
                     "leakage_group_count": len(affected["leakage_groups"])})
    csha = membership_digest(common)
    return ComparisonView(comparison_id=artifact_id("comparison_view", {"set": obs_set.observation_set_id,
                                                                        "layers": Ls, "common": csha}),
                          observation_set_id=obs_set.observation_set_id, layers=Ls,
                          intended_count=len(obs_set.observations),
                          intended_membership_sha256=obs_set.membership_sha256, common_ids=common,
                          common_membership_sha256=csha, excluded=excluded, missing_by_layer=missing,
                          affected=affected, provenance=provenance)


# ------------------------------------------------------------------------------------------------ dataset views


@register_record
class DatasetView(Record):
    schema_name: Literal["dataset_view"] = "dataset_view"
    schema_version: Literal[1] = 1

    view_id: str = Field(pattern=r"^dview_[0-9a-f]{24}$")
    observation_set_id: str = Field(pattern=r"^dobs_[0-9a-f]{24}$")
    population_id: str
    population_kind: str
    purpose: Literal["training", "development", "calibration", "final_evaluation"]
    task: Literal["P1", "P2", "P3", "P4", "P5"]
    horizon_tokens: Optional[PosStrictInt] = None
    research_roles: list[str]                            # sorted roles of the members
    comparison_id: Optional[str] = None
    membership_sha256: Sha256Hex
    observations_sha256: Sha256Hex                       # complete content of the member observations
    count: NonNegStrictInt
    representation: RepresentationSpec
    representation_id: str = Field(pattern=r"^drep_[0-9a-f]{24}$")
    weighting: PolicyRef
    normalization_id: Optional[str] = Field(default=None, pattern=r"^dnorm_[0-9a-f]{24}$")
    ordering: OrderingSpec
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "DatasetView":
        if self.representation_id != self.representation.representation_id:
            raise ValueError("representation_id mismatch")
        if self.purpose != purpose_of(self.population_kind):
            raise ValueError(f"purpose {self.purpose!r} is not the purpose of a {self.population_kind} population")
        bad = sorted(set(self.research_roles) - set(POPULATION_ROLE.get(self.population_kind, ())))
        if bad or self.research_roles != sorted(set(self.research_roles)):
            raise ValueError(f"research roles {bad or self.research_roles} are inconsistent with the population kind")
        if self.view_id != view_id_of(self):
            raise ValueError("view_id is derived from its purpose, population, task, horizon, roles, membership and "
                             "content, representation, weighting, normalization and order")
        return self


def view_id_of(v) -> str:
    get = v.get if isinstance(v, dict) else (lambda k: getattr(v, k))
    w, o = get("weighting"), get("ordering")
    return artifact_id("dataset_view", {
        "set": get("observation_set_id"), "population": get("population_id"), "kind": get("population_kind"),
        "purpose": get("purpose"), "task": get("task"), "h": get("horizon_tokens"),
        "roles": list(get("research_roles")), "comparison": get("comparison_id"), "members": get("membership_sha256"),
        "observations": get("observations_sha256"), "count": get("count"), "rep": get("representation_id"),
        "weighting": w.model_dump(mode="json"), "normalization": get("normalization_id"),
        "ordering": o.model_dump(mode="json")})


def dataset_view(obs_set: ObservationSet, representation: RepresentationSpec, *, weighting: PolicyRef,
                 ordering: OrderingSpec, provenance: RecordProvenance, comparison: Optional[ComparisonView] = None,
                 normalization=None) -> DatasetView:
    """A frozen dataset view. With a comparison view the COMMON membership is used and the representation's layers
    must lie inside the comparison layers (a smaller representation keeps the comparison membership); without one,
    the full observation set is used and strict retrieval must succeed for every observation."""
    from .weighting import check_weighting

    require_m7_operation("offline_downstream_consumption", provenance=provenance)
    check_weighting(weighting)
    obs_set = revalidated(obs_set)
    if comparison is not None:
        comparison = revalidated(comparison)
        _check_comparison(comparison, obs_set)
        if not set(representation.layers) <= set(comparison.layers):
            raise ObservationRefused(f"representation layers {list(representation.layers)} are not inside the "
                                     f"comparison layers {comparison.layers}")
        ids = list(comparison.common_ids)
    else:
        ids = [o.observation_id for o in obs_set.observations]
    if normalization is not None:
        check_normalization_compatible(normalization, representation_id=representation.representation_id,
                                       task=obs_set.task, horizon_tokens=obs_set.horizon_tokens)
    by = obs_set.by_id()
    members = [by[i] for i in ids]
    data = dict(observation_set_id=obs_set.observation_set_id, population_id=obs_set.population_id,
                population_kind=obs_set.population_kind, purpose=purpose_of(obs_set.population_kind),
                task=obs_set.task, horizon_tokens=obs_set.horizon_tokens,
                research_roles=sorted({o.research_role for o in members}),
                comparison_id=comparison.comparison_id if comparison is not None else None,
                membership_sha256=membership_digest(ids), observations_sha256=observations_digest(members),
                count=len(ids), representation=representation,
                representation_id=representation.representation_id, weighting=weighting,
                normalization_id=getattr(normalization, "normalization_id", None), ordering=ordering)
    return DatasetView(view_id=view_id_of(data), provenance=provenance, **data)


def _check_comparison(comparison: ComparisonView, obs_set: ObservationSet) -> None:
    if comparison.observation_set_id != obs_set.observation_set_id or \
            comparison.intended_membership_sha256 != obs_set.membership_sha256 or \
            comparison.intended_count != len(obs_set.observations):
        raise ObservationRefused("the comparison view belongs to another observation set (or another membership)")
    known = set(obs_set.by_id())
    if not set(comparison.common_ids) <= known or not {x.observation_id for x in comparison.excluded} <= known:
        raise ObservationRefused("the comparison membership names observations outside its observation set")


def check_normalization_compatible(normalization, *, representation_id: str, task: str,
                                   horizon_tokens: Optional[int]) -> None:
    """A frozen training normalization applies only to its representation, task and horizon (M7.1 C2.3); held-out
    populations never need the training membership."""
    normalization = revalidated(normalization)
    if normalization.representation_id != representation_id:
        raise ObservationRefused("the normalization artifact was fitted on another representation")
    if (normalization.task, normalization.horizon_tokens) != (task, horizon_tokens):
        raise ObservationRefused(f"the normalization artifact was fitted for {normalization.task}/"
                                 f"{normalization.horizon_tokens}, not {task}/{horizon_tokens}")
    if normalization.population_kind not in TRAINING_KINDS:
        raise ObservationRefused("normalization statistics come from a training population only")


def view_observations(view: DatasetView, obs_set: ObservationSet,
                      comparison: Optional[ComparisonView] = None) -> list[ScientificObservation]:
    """The frozen membership of ``view`` in canonical order (digest re-checked; nothing silently added or dropped)."""
    view = revalidated(view)
    if view.observation_set_id != obs_set.observation_set_id:
        raise ObservationRefused("the view belongs to another observation set")
    obs_set = revalidated(obs_set)
    if (view.population_id, view.population_kind, view.task, view.horizon_tokens) != (
            obs_set.population_id, obs_set.population_kind, obs_set.task, obs_set.horizon_tokens):
        raise ObservationRefused("the view's population, kind, task or horizon differs from its observation set")
    if (comparison is None) != (view.comparison_id is None) or (
            comparison is not None and comparison.comparison_id != view.comparison_id):
        raise ObservationRefused("the view's comparison view was not supplied (or another was)")
    if comparison is not None:
        comparison = revalidated(comparison)
        _check_comparison(comparison, obs_set)
    by = obs_set.by_id()
    ids = comparison.common_ids if comparison is not None else [o.observation_id for o in obs_set.observations]
    if membership_digest(ids) != view.membership_sha256 or len(ids) != view.count:
        raise ObservationRefused("view membership differs from the frozen membership")
    members = [by[i] for i in ids]
    if observations_digest(members) != view.observations_sha256:
        raise ObservationRefused("view observation content differs from the frozen content")
    return members


def check_view_members(view: DatasetView, observations: Sequence) -> list:
    """The supplied ``observations`` must be EXACTLY the frozen membership of ``view`` (same records, content and
    count; any order). Missing, duplicate, additional, foreign and substituted observations are refused. Returns them
    in the view's canonical order."""
    view = revalidated(view)
    obs = list(observations)
    ids = [o.observation_id for o in obs]
    if len(set(ids)) != len(ids):
        raise ObservationRefused("duplicate observations")
    if len(obs) != view.count:
        raise ObservationRefused(f"{len(obs)} observations supplied for a view of {view.count} (missing or additional "
                                 "observations)")
    canon = sorted(obs, key=lambda o: (o.trace_id, o.generated_position))
    if membership_digest([o.observation_id for o in canon]) != view.membership_sha256:
        raise ObservationRefused("the observations are not the view's frozen membership (foreign or substituted)")
    if observations_digest(canon) != view.observations_sha256:
        raise ObservationRefused("observation records differ from the view's frozen content (substituted evidence)")
    roles = set(POPULATION_ROLE.get(view.population_kind, ()))
    if any((o.population_id, o.task, o.horizon_tokens) != (view.population_id, view.task, view.horizon_tokens)
           or o.research_role not in roles for o in canon):
        raise ObservationRefused("an observation belongs to another population, task, horizon or research role")
    return canon


def require_training(view: DatasetView, obs_set: ObservationSet) -> DatasetView:
    """Independent training-eligibility check of a consequential statistical entry point (M7.1 C1)."""
    view = revalidated(view)
    if view.purpose != "training" or view.population_kind not in TRAINING_KINDS:
        raise ObservationRefused(f"statistics are fitted on training views only, not on a {view.population_kind} view "
                                 f"({view.purpose}); evaluation consumers apply frozen training statistics and never "
                                 "update them (D-018)")
    if view.observation_set_id != obs_set.observation_set_id or obs_set.population_kind not in TRAINING_KINDS:
        raise ObservationRefused("the view belongs to another (or a non-training) observation set")
    bad = sorted(set(view.research_roles) - set(TRAINING_ROLES))
    if bad:
        raise ObservationRefused(f"members of research roles {bad} can never contribute training statistics")
    return view
