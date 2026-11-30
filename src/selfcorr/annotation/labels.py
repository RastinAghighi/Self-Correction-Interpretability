"""Deterministic derivation of trace populations and P1-P5 candidate probe labels (``probe-label-derivation-v2``).

Inputs are validated :class:`TraceAnnotation` records; outputs are :class:`ProbeLabelSet` records. Nothing here
extracts activations or trains probes. Definitions: docs/ANNOTATION_METHODOLOGY.md §5 (parameters pilot-dependent).

Causal convention
-----------------
An **activation position** ``p`` (generated-token coordinates) is a token whose activation has processed tokens
``0..p`` (including ``p``). Prefix-observed means "inside ``ids[:p + 1]``". For a target event with onset interval
``[a, b)`` (earliest plausible onset ``a``, latest ``b - 1``) and observation boundary ``o``:

* ``b - 1 <= p`` - the target has certainly begun: history if fully observed (``o <= p + 1``), otherwise the
  activation has processed target evidence -> **ineligible** (this includes extraction exactly at the onset token);
* ``a <= p < b - 1`` - the activation lies inside the uncertain onset interval -> **uncertain** (abstain);
* ``p < a`` and ``b - 1 <= p + h`` -> **positive**; ``a <= p + h < b - 1`` -> **uncertain** (straddles horizon).

Abstention outranks positives (an overlapping target could already have begun). Without a positive, the horizon's
last position ``p + h`` decides: inside the generation -> ``fully_observed`` (negative); beyond it after natural
termination -> ``closed_by_natural_termination`` (negative, recorded so analyses can exclude it); beyond it in a
truncated or failed trace -> ``truncated_before_horizon`` (**censored**).

Anchors come only from event-independent policies (segment ends, token stride, explicit positions); future-event-
relative positions are a separate descriptive output (:func:`event_aligned_positions`).

Mathematical state
------------------
A committed error is **active** at ``p`` once fully observed and until one of *its own* successful outcomes is
fully observed; a repair of one error does not resolve errors that depend on it unless the annotation links the
recovery to them (``outcome_of``). Repaired errors are **historical** (kept for supplementary analysis). P2's
target is active invalidity; P3 and P5 are conditional on an active error.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional, Sequence

from pydantic import Field, ValidationError, model_validator

from ..contracts.base import ContractModel
from ..contracts.common import NonNegStrictInt, PosStrictInt, RecordProvenance
from ..contracts.probe_labels import PROSPECTIVE_TASKS, ProbeLabelCandidate, ProbeLabelSet, ProbeTask, TracePopulation
from ..contracts.trace_annotation import ERROR_KINDS, SUCCESS_KINDS, Event, TraceAnnotation
from ..errors import ConfigError
from ..storage.ids import artifact_id, content_digest

DERIVATION_VERSION = "probe-label-derivation-v2"
POPULATION_POLICY_ID = "trace-population-v2-provisional"


class LabelDerivationError(ConfigError):
    pass


class AnchorPolicy(ContractModel):
    """Event-independent activation positions. ``segment_end``: the last token wholly inside each segment;
    ``token_stride``: ``s-1, 2s-1, ...``; ``explicit``: given activation positions."""

    kind: Literal["segment_end", "token_stride", "explicit"]
    stride_tokens: Optional[PosStrictInt] = None
    positions: Optional[list[NonNegStrictInt]] = None

    @model_validator(mode="after")
    def _check(self) -> "AnchorPolicy":
        if (self.kind == "token_stride") != (self.stride_tokens is not None):
            raise ValueError("stride_tokens is given exactly for kind 'token_stride'")
        if (self.kind == "explicit") != (self.positions is not None):
            raise ValueError("positions are given exactly for kind 'explicit'")
        return self


class TaskSpec(ContractModel):
    task: ProbeTask
    horizons_tokens: list[PosStrictInt] = []
    include_suspicion: Optional[bool] = None

    @model_validator(mode="after")
    def _check(self) -> "TaskSpec":
        if self.task in PROSPECTIVE_TASKS and not self.horizons_tokens:
            raise ValueError(f"{self.task} needs explicit horizons (D-023 is OPEN; no default)")
        if self.task == "P2" and self.horizons_tokens:
            raise ValueError("P2 is concurrent and takes no horizon")
        if (self.task == "P3") != (self.include_suspicion is not None):
            raise ValueError("include_suspicion must be set explicitly for P3 (and only for P3)")
        return self


class LabelDerivationConfig(ContractModel):
    derivation_version: Literal["probe-label-derivation-v2"]
    anchors: AnchorPolicy
    tasks: list[TaskSpec] = Field(min_length=1)
    include_incomplete_traces: bool

    @model_validator(mode="after")
    def _check(self) -> "LabelDerivationConfig":
        names = [t.task for t in self.tasks]
        if len(names) != len(set(names)):
            raise ValueError("each task appears once")
        return self

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def load_label_config(data: dict) -> LabelDerivationConfig:
    """Unset (null) pilot-dependent parameters fail here instead of receiving invented defaults."""
    try:
        return LabelDerivationConfig.model_validate(data)
    except ValidationError as exc:
        raise LabelDerivationError(f"label derivation config is incomplete or invalid: {exc}") from exc


# ------------------------------------------------------------------------------------------------ helpers


def _confirmed(e: Event) -> bool:
    """Evidence fully resolved (offsets computed); for outcomes this is what 'confirmed' means here."""
    return bool(e.evidence) and e.timing is not None


def _timed(e: Event) -> bool:
    return e.timing is not None and e.timing.has_tokens


def _outcomes(ann: TraceAnnotation, error_id: str) -> list[Event]:
    return ann.related(error_id, "outcome_of", reverse=True)


def harmful_introduced(ann: TraceAnnotation) -> set[str]:
    return {r.target for r in ann.relations if r.kind == "introduces"}


# ------------------------------------------------------------------------------------------------ population


def error_resolutions(ann: TraceAnnotation) -> dict[str, str]:
    """Trace-final resolution of every committed error, from its own outcome events only.

    Unconfirmed (unresolved-evidence) successes, partials and failures are ``uncertain``; a ``censored`` or
    ``uncertain`` outcome outranks partial/failed outcomes, so those never become a definite negative."""
    out: dict[str, str] = {}
    for e in ann.events:
        if not e.is_committed_error:
            continue
        outs = _outcomes(ann, e.event_id)
        kinds = {o.kind for o in outs}
        confirmed = {o.kind for o in outs if _confirmed(o)}
        unconfirmed = {o.kind for o in outs if o.kind in SUCCESS_KINDS | {"partial_recovery", "failed_recovery"}
                       and not _confirmed(o)}
        if "successful_direct_repair" in confirmed:
            out[e.event_id] = "repaired_direct"
        elif "successful_alternative_recovery" in confirmed:
            out[e.event_id] = "repaired_alternative"
        elif unconfirmed or "uncertain" in kinds:
            out[e.event_id] = "uncertain"
        elif "censored" in kinds:
            out[e.event_id] = "censored"
        elif "partial_recovery" in confirmed:
            out[e.event_id] = "partially_repaired"
        elif "failed_recovery" in confirmed:
            out[e.event_id] = "failed_repair"
        elif "unresolved_error" in kinds:
            out[e.event_id] = "unresolved"
        else:  # pragma: no cover - the contract requires an outcome for every committed error
            out[e.event_id] = "uncertain"
    return out


def assign_population(ann: TraceAnnotation, *, include_incomplete: bool) -> TracePopulation:
    """Trace-level quota class (D-005 populations; policy ``trace-population-v2-provisional``, methodology §5.1)."""
    res = error_resolutions(ann) if ann.status == "annotated" else {}

    def pop(cls, reasons=(), subtypes=(), aux=()):
        return TracePopulation(quota_class=cls, positive_subtypes=sorted(set(subtypes)), auxiliary=list(aux),
                               error_resolution=res, policy_id=POPULATION_POLICY_ID, reasons=list(reasons))

    if ann.status != "annotated":
        return pop("not_derivable", [f"annotation status {ann.status}"])
    incomplete = ann.completion.state == "incomplete"
    if incomplete and not include_incomplete:
        return pop("excluded", ["incomplete trace; completed-only collection (provisional)"])
    aux = ["harmful_revision"] if any(e.kind == "harmful_revision" for e in ann.events) else []
    subtypes = [{"successful_direct_repair": "direct_repair"}.get(e.kind, "alternative_recovery")
                for e in ann.events if e.kind in SUCCESS_KINDS and _confirmed(e)]
    if subtypes:
        return pop("successful_correction", ["confirmed successful local recovery"], subtypes, aux)
    uncertain = [f"{e.event_id}: {e.kind}" for e in ann.events
                 if e.kind in ("uncertain_validity", "uncertain") or e.commitment == "uncertain"
                 or (e.evidence and e.timing is None)]
    uncertain += [f"{eid}: resolution uncertain" for eid, r in res.items() if r == "uncertain"]
    if uncertain:
        return pop("uncertain", uncertain, aux=aux)
    if incomplete or "censored" in res.values():
        return pop("censored", ["incomplete trace or censored error: negatives cannot be established"], aux=aux)
    introduced = harmful_introduced(ann)
    primary = [eid for eid in res if eid not in introduced]
    if not primary:
        if introduced:
            return pop("harmful_revision_auxiliary", ["only errors introduced by harmful revision"], aux=aux)
        if ann.final_answer.status == "correct":
            return pop("directly_correct", ["no committed error; verified-correct final answer"], aux=aux)
        return pop("uncertain", [f"no annotated error but final answer is {ann.final_answer.status}"], aux=aux)
    tried = [eid for eid in primary if res[eid] in ("partially_repaired", "failed_repair")]
    if tried:
        return pop("unsuccessful_correction", [f"confirmed unsuccessful repair of {tried}"], aux=aux)
    return pop("error_without_correction", ["committed error(s) without a repair attempt outcome"], aux=aux)


# ------------------------------------------------------------------------------------------------ anchors


def anchors_for(ann: TraceAnnotation, policy: AnchorPolicy) -> list[int]:
    """Activation positions; depend only on segmentation/length, never on annotated events."""
    n = ann.coordinates.generated_token_count
    if policy.kind == "token_stride":
        out = list(range(policy.stride_tokens - 1, n, policy.stride_tokens))  # type: ignore[operator]
    elif policy.kind == "explicit":
        out = [p for p in policy.positions or [] if p < n]
    else:
        segs = ann.segmentation.segments
        out = []
        for k, s in enumerate(segs):
            if s.token_end is None or s.token_start is None:
                raise LabelDerivationError("segment_end anchors need token-aligned segments")
            end = s.token_end
            if k + 1 < len(segs) and segs[k + 1].token_start is not None:
                end = min(end, segs[k + 1].token_start)  # a token shared with the next segment stays out
            if end - 1 >= s.token_start:
                out.append(end - 1)
    return sorted({p for p in out if 0 <= p < n})


# ------------------------------------------------------------------------------------------------ states


@dataclass
class ErrorState:
    active: list[Event] = field(default_factory=list)
    historical: list[Event] = field(default_factory=list)
    partially_repaired: list[str] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        if self.active:
            return "active"
        if self.unresolved:
            return "unresolved"
        if self.uncertain:
            return "uncertain"
        return "none"

    @property
    def reason(self) -> str:
        return "; ".join(self.unresolved or self.uncertain)


def error_state(ann: TraceAnnotation, p: int) -> ErrorState:
    """Active versus historical mathematical errors as observed by the activation at ``p``."""
    st, seen = ErrorState(), p + 1
    for e in ann.events:
        if e.kind not in ERROR_KINDS | {"uncertain_validity"} or e.commitment == "exploratory":
            continue
        if not _timed(e):
            st.unresolved.append(f"{e.event_id} has no token timing")
            continue
        tm = e.timing
        if tm.onset_token_start > p:  # type: ignore[operator]
            continue
        if tm.observation_token > seen:  # type: ignore[operator]
            st.uncertain.append(f"{e.event_id} is not yet fully observed")
            continue
        if e.kind == "uncertain_validity" or e.commitment == "uncertain":
            st.uncertain.append(f"{e.event_id} has uncertain validity")
            continue
        fixes = [o for o in _outcomes(ann, e.event_id) if o.kind in SUCCESS_KINDS]
        if any(not _timed(o) for o in fixes):
            st.unresolved.append(f"repair of {e.event_id} has no token timing")
            continue
        if any(o.timing.observation_token <= seen for o in fixes):  # type: ignore[union-attr,operator]
            st.historical.append(e)
            continue
        if any(o.timing.onset_token_start <= p for o in fixes):  # type: ignore[union-attr,operator]
            st.uncertain.append(f"repair of {e.event_id} is in progress")
            continue
        if any(o.kind == "partial_recovery" and _timed(o) and o.timing.observation_token <= seen  # type: ignore[union-attr,operator]
               for o in _outcomes(ann, e.event_id)):
            st.partially_repaired.append(e.event_id)
        st.active.append(e)
    return st


def window_state(ann: TraceAnnotation, p: int, h: int, targets: Sequence[Event]) -> dict:
    n, seen = ann.coordinates.generated_token_count, p + 1
    positives, overlap, horizon_straddle, unfinished, prior, untimed = [], [], [], [], [], []
    for e in targets:
        if not _timed(e):
            untimed.append(e)
            continue
        a, b, o = e.timing.onset_token_start, e.timing.onset_token_end, e.timing.observation_token  # type: ignore[union-attr]
        if b - 1 <= p:
            (prior if o <= seen else unfinished).append(e)
        elif a <= p:
            overlap.append(e)
        elif b - 1 <= p + h:
            positives.append(e)
        elif a <= p + h:
            horizon_straddle.append(e)
    if p + h <= n - 1:
        window = "fully_observed"
    elif ann.completion.state == "complete":
        window = "closed_by_natural_termination"
    else:
        window = "truncated_before_horizon"
    base = {"window_status": window, "prior_target_ids": [e.event_id for e in prior]}

    def onset(es):
        return min(e.timing.onset_token_start for e in es)  # type: ignore[union-attr]

    if unfinished:
        at_onset = any(e.timing.onset_token_start == p for e in unfinished)  # type: ignore[union-attr]
        why = "activation at the target onset" if at_onset else "activation has processed target evidence"
        return {**base, "state": "ineligible", "reason": why, "targets": [e.event_id for e in unfinished],
                "onset": onset(unfinished)}
    if overlap:
        return {**base, "state": "uncertain", "reason": "activation inside an uncertain target-onset interval",
                "targets": [e.event_id for e in overlap], "onset": onset(overlap)}
    if positives:
        return {**base, "state": "positive", "reason": "", "targets": [e.event_id for e in positives],
                "onset": onset(positives)}
    if untimed:
        return {**base, "state": "unresolved", "reason": "target event without token timing", "targets": [],
                "onset": None}
    if horizon_straddle:
        return {**base, "state": "uncertain", "reason": "target onset interval straddles the horizon",
                "targets": [e.event_id for e in horizon_straddle], "onset": onset(horizon_straddle)}
    if window == "truncated_before_horizon":
        return {**base, "state": "censored", "reason": "trace truncated before the horizon ended", "targets": [],
                "onset": None}
    return {**base, "state": "negative", "reason": "", "targets": [], "onset": None}


def _linked(ann: TraceAnnotation, events: Iterable[Event], kinds: set, relations: set, errors: list[Event]) -> list[Event]:
    ids = {e.event_id for e in errors}
    return [e for e in events if e.kind in kinds and any(
        r.source == e.event_id and r.kind in relations and r.target in ids for r in ann.relations)]


def _candidate(task, p, prompt, h, st, subtype) -> ProbeLabelCandidate:
    return ProbeLabelCandidate(task=task, analysis="prospective" if task in PROSPECTIVE_TASKS else "concurrent",
                               activation_token=p, full_activation_token=prompt + p, horizon_tokens=h,
                               window_status=st.get("window_status"), state=st["state"], reason=st["reason"],
                               target_event_ids=st["targets"], target_onset_token=st["onset"], subtype=subtype)


def derive_labels(ann: TraceAnnotation, config: LabelDerivationConfig, provenance: RecordProvenance, *,
                  group_id: Optional[str] = None, dataset_split: Optional[str] = None) -> ProbeLabelSet:
    """``group_id`` / ``dataset_split`` may be supplied (e.g. from the dedup release) when the trace lacks them;
    a value that conflicts with the annotation's is refused."""
    if not isinstance(ann, TraceAnnotation):
        raise LabelDerivationError("probe labels need a TraceAnnotation with original token coordinates; semantic "
                                   "(char-only) annotations are never activation-eligible (D-119)")
    for name, given, own in (("group_id", group_id, ann.group_id), ("dataset_split", dataset_split, ann.dataset_split)):
        if given is not None and own is not None and given != own:
            raise LabelDerivationError(f"{ann.trace_id}: supplied {name} {given!r} conflicts with {own!r}")
    group_id, dataset_split = ann.group_id or group_id, ann.dataset_split or dataset_split
    if not group_id:
        raise LabelDerivationError(f"{ann.trace_id}: problem-group identity (duplicate_group_id) is required")
    population = assign_population(ann, include_incomplete=config.include_incomplete_traces)
    digest = config.digest()
    base = {
        "label_set_id": artifact_id("label_set", {"annotation_id": ann.annotation_id, "config": digest}),
        "annotation_id": ann.annotation_id, "trace_id": ann.trace_id, "problem_id": ann.problem_id,
        "group_id": group_id, "dataset_split": dataset_split, "experiment_id": ann.experiment_id,
        "derivation_version": DERIVATION_VERSION, "config_digest": digest,
        "requires_review": ann.review_status in ("needs_review", "disputed"),
        "generated_token_count": ann.coordinates.generated_token_count,
        "prompt_token_count": ann.coordinates.prompt_token_count, "population": population,
        "provenance": provenance,
    }
    if ann.status != "annotated":
        return ProbeLabelSet(**base, derivation_status="not_derivable", status_reason=f"annotation is {ann.status}")
    if population.quota_class == "excluded":
        return ProbeLabelSet(**base, derivation_status="not_derivable", status_reason=population.reasons[0])
    if ann.coordinates.token_alignment_status != "verified":
        return ProbeLabelSet(**base, derivation_status="unresolved_alignment",
                             status_reason=f"token alignment {ann.coordinates.token_alignment_status}")

    prompt = ann.coordinates.prompt_token_count
    successes = [e for e in ann.events if e.kind in SUCCESS_KINDS]
    reconsiderations = [e for e in ann.events if e.kind == "reconsideration"]
    attempts = [e for e in ann.events if e.kind == "correction_attempt"]
    candidates: list[ProbeLabelCandidate] = []
    for p in anchors_for(ann, config.anchors):
        es = error_state(ann, p)
        prefix_state = {"active": "erroneous", "none": "valid"}.get(es.summary, es.summary)
        history = {"historical_error_ids": [e.event_id for e in es.historical]}
        for spec in config.tasks:
            if spec.task == "P2":
                st = {"active": "positive", "none": "negative"}.get(es.summary, es.summary)
                types = sorted({"original_with_dependencies" if e.kind == "original_error"
                                and ann.related(e.event_id, "depends_on") else e.kind.replace("_error", "")
                                for e in es.active})
                candidates.append(_candidate("P2", p, prompt, None, {
                    "state": st, "reason": es.reason if st in ("uncertain", "unresolved") else "",
                    "targets": [e.event_id for e in es.active], "onset": None},
                    {"active_error_types": types, "partially_repaired_ids": es.partially_repaired, **history}))
                continue
            for h in spec.horizons_tokens:
                sub: dict = {"prefix_state": prefix_state, "trace_quota_class": population.quota_class, **history}
                if spec.task == "P1":
                    st = window_state(ann, p, h, successes)
                    sub["control"] = population.quota_class == "directly_correct"
                elif spec.task == "P4":
                    st = window_state(ann, p, h, reconsiderations)
                else:
                    if es.summary != "active":
                        state = "ineligible" if es.summary == "none" else es.summary
                        reason = es.reason or "no active error at the activation position"
                        win = window_state(ann, p, h, [])["window_status"]
                        candidates.append(_candidate(spec.task, p, prompt, h, {
                            "state": state, "reason": reason, "targets": [], "onset": None, "window_status": win},
                            sub))
                        continue
                    if spec.task == "P3":
                        kinds = {"explicit_recognition", "implicit_recognition"} | (
                            {"error_suspicion"} if spec.include_suspicion else set())
                        targets = _linked(ann, ann.events, kinds, {"recognizes", "suspects"}, es.active)
                    else:
                        targets = _linked(ann, successes, set(SUCCESS_KINDS), {"outcome_of"}, es.active)
                        tried = _linked(ann, attempts, {"correction_attempt"}, {"attempts_repair"}, es.active)
                        sub["attempt_in_window"] = any(
                            _timed(a) and p < a.timing.onset_token_start <= p + h for a in tried)  # type: ignore[union-attr]
                        sub["attempt_before_activation"] = any(
                            _timed(a) and a.timing.onset_token_start <= p for a in tried)  # type: ignore[union-attr]
                    st = window_state(ann, p, h, targets)
                sub["prior_target_ids"] = st.pop("prior_target_ids")
                candidates.append(_candidate(spec.task, p, prompt, h, st, sub))
    return ProbeLabelSet(**base, derivation_status="derived", candidates=candidates)


# ------------------------------------------------------------------------------------------------ datasets


def trace_balanced_weights(label_sets: Sequence[ProbeLabelSet], task: str, horizon: Optional[int] = None, *,
                           window_statuses: Optional[set] = None) -> list[tuple[str, int, str, float]]:
    """(trace_id, activation, state, weight) for definite examples; each trace's examples sum to 1.
    ``window_statuses`` restricts prospective examples (e.g. ``{"fully_observed"}``) for comparable negatives."""
    out = []
    for ls in label_sets:
        rows = [c for c in ls.candidates if c.task == task and c.state in ("positive", "negative")
                and (horizon is None or c.horizon_tokens == horizon)
                and (window_statuses is None or c.window_status is None or c.window_status in window_statuses)]
        for c in rows:
            out.append((ls.trace_id, c.activation_token, c.state, 1.0 / len(rows)))
    return out


def check_group_isolation(label_sets: Sequence[ProbeLabelSet]) -> dict[str, str]:
    """Every problem group sits in exactly one split; returns group -> split."""
    splits: dict[str, set] = defaultdict(set)
    for ls in label_sets:
        if ls.dataset_split is None:
            raise LabelDerivationError(f"{ls.trace_id} has no research split")
        splits[ls.group_id].add(ls.dataset_split)
    leaked = {g: sorted(s) for g, s in splits.items() if len(s) > 1}
    if leaked:
        raise LabelDerivationError(f"problem groups span several splits: {leaked}")
    return {g: next(iter(s)) for g, s in splits.items()}


def event_aligned_positions(ann: TraceAnnotation, kinds: Iterable[str], offsets: Sequence[int]) -> list[dict]:
    """Descriptive event-aligned positions (onset + offset). Not prospective labels: they are selected relative to
    future events, may sit after the event, and must not be used as the predictive sampling policy."""
    n, out, kinds = ann.coordinates.generated_token_count, [], set(kinds)
    for e in ann.events:
        if e.kind in kinds and _timed(e):
            for off in offsets:
                pos = e.timing.onset_token_start + off  # type: ignore[union-attr,operator]
                if 0 <= pos < n:
                    out.append({"analysis": "descriptive_event_aligned", "event_id": e.event_id, "kind": e.kind,
                                "offset": off, "token": pos,
                                "full_token": ann.coordinates.prompt_token_count + pos})
    return out


__all__ = ["AnchorPolicy", "DERIVATION_VERSION", "ErrorState", "LabelDerivationConfig", "LabelDerivationError",
           "TaskSpec", "anchors_for", "assign_population", "check_group_isolation", "derive_labels", "error_state",
           "error_resolutions", "event_aligned_positions", "harmful_introduced", "load_label_config",
           "trace_balanced_weights", "window_state"]
