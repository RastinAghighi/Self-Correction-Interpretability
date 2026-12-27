"""Activation-level P1-P5 task eligibility of one accepted trace (M6-D4; D-249).

The label of a position comes ONLY from the authoritative (selected) annotation version through the validated
:func:`~selfcorr.annotation.labels.derive_labels` with the prospective causal anchors as explicit positions; its
activation availability comes ONLY from storage evidence (a fresh :class:`CopyVerificationRecord`, or the published
storage record) intersected across EVERY required layer. The two are never mixed:

* a defined label whose activation is missing in any required layer is ``activation_unavailable`` - never negative;
* a trace with no selected annotation is ``pending_annotation`` (if a request is outstanding) or ``not_annotated``;
  it contributes no negatives;
* annotations whose alignment is not verified are ``semantic_only``: usable for semantic research, never for
  activation-level labels;
* incomplete or partially stored captures place the trace in ``auxiliary_partial``: positions are listed by state,
  but the trace is not part of the primary complete-capture population (D-146).

The natural-termination convention is an explicit, recorded, PROVISIONAL policy (pending owner and pilot review):

* :data:`TERMINATION_CONVENTION_V1` (recommended, M6-D4): natural termination without a target is an eligible
  negative for the finite remaining natural trajectory (window status ``closed_by_natural_termination`` is kept);
  artificial truncation before the horizon is censored (the validated annotation contract);
* :data:`TERMINATION_FULL_HORIZON_ONLY`: the exposed alternative - a prospective negative needs a fully observed
  horizon; negatives whose window was closed by natural termination become ``censored`` in the eligibility cells.

Any other convention is refused rather than silently ignored.

M6.1 (D-265) - every consequential input is authoritative and bound:

* the annotation is the content of the EXACT version an annotation selection chose for this trace
  (``annotation_version`` and ``annotation_selection`` records; ids and digests are compared, not trusted);
* the anchor set's prompt length and processed-token accounting equal the accepted trace's;
* capture completeness comes from the capture evidence (``capture_evidence.capture_status`` and the per-layer
  captured coordinates), independently of storage completeness - a partial capture never enters ``primary`` even
  when everything captured was stored; a primary trace needs a storage record (capture evidence), every required
  layer captured over every processed generated position, and every anchor available;
* a verification must be of the same artifact (same storage record or a copy/subset of it, same capture manifest
  and logical content); ``availability_basis`` distinguishes a current verification, historical storage-record
  coverage and an intentional retained subset;
* semantic labels, window status, target events, subtypes and reasons are kept per anchor independently of
  availability; the eligibility id binds every input above.

M6.2 (D-272, D-273):

* ONLY a current verification checkpoint establishes activation availability: a
  :class:`~selfcorr.contracts.retention_obligations.CopyVerificationRecord` of the same artifact (fresh streaming
  verification of the original write, a verified copy or a source-linked verified subset) whose trace, capture
  manifest, storage/source record, logical content, representation and candidate layers are checked against the
  storage record. A historical storage record alone is provenance: its trace becomes ``activation_unverified``
  (semantic labels kept per anchor with ``availability="unverified"``, no activation-level positive or negative).
  The checkpoint is point-in-time (``verified_at``); corruption after it is not detected until the next checkpoint;
* the synthetic test stand-in (``method == SYNTHETIC_FIXTURE_METHOD``) is accepted only for synthetic records and is
  recorded as ``availability_basis="synthetic_fixture"``, never as a current verification;
* the annotation request state (``selected``, ``pending``, ``not_requested``, ``failed``, ``deferred``,
  ``abstained``, ``unresolved``) and its durable evidence ids, the selection's acceptance basis and the resulting
  scope are part of the eligibility id: a pending and a never-requested trace never share an identity.
"""

from __future__ import annotations

from typing import Optional, Sequence

from ..annotation.labels import AnchorPolicy, LabelDerivationConfig, derive_labels
from ..contracts.causal_positions import AnchorSetRecord
from ..contracts.common import RecordProvenance
from ..contracts.positions import PositionSet
from ..contracts.purpose import require_population_scope
from ..contracts.research import (CELL_STATES, ELIGIBILITY_INPUTS, PolicyRef, PositionEvidence, TaskCell,
                                  TaskEligibilityRecord, task_eligibility_id)
from ..contracts.trace_annotation import TraceAnnotation
from ..errors import ConfigError
from ..storage.ids import content_digest

SYNTHETIC_FIXTURE_METHOD = "synthetic-fixture-availability/1"
STREAMING_METHODS = ("fresh-streaming-block-verification/1",)
FULL_REPRESENTATIONS = ("original_write", "verified_copy", "repack")

TERMINATION_CONVENTION_V1 = PolicyRef(policy_id="natural-termination-convention", policy_version="v1-provisional",
                                      provisional=True,
                                      params={"complete": ["eos", "stop_sequence"], "incomplete": ["max_new_tokens"],
                                              "window_beyond_end_of_complete_trace": "closed_by_natural_termination",
                                              "window_beyond_end_of_incomplete_trace": "censored"})


TERMINATION_FULL_HORIZON_ONLY = PolicyRef(
    policy_id="natural-termination-convention", policy_version="v1-full-horizon-only-provisional", provisional=True,
    params={**TERMINATION_CONVENTION_V1.params, "window_beyond_end_of_complete_trace": "censored",
            "prospective_negative_requires": "fully_observed"})
CONVENTIONS = {c.policy_version: c for c in (TERMINATION_CONVENTION_V1, TERMINATION_FULL_HORIZON_ONLY)}


def available_generated_positions(source, prompt_token_count: int, layers: Sequence[int]) -> PositionSet:
    """Generated-only positions stored (and verified, for a verification record) in EVERY required layer."""
    out: Optional[PositionSet] = None
    for L in layers:
        if hasattr(source, "stored_positions"):
            full = source.stored_positions(L)
        else:
            x = next((y for y in source.layers if y.layer == L), None)
            full = x.stored if x is not None else PositionSet.empty()
        gen = PositionSet.from_ranges((max(a, prompt_token_count) - prompt_token_count, b - prompt_token_count)
                                      for a, b in full.ranges if b > prompt_token_count)
        out = gen if out is None else out.intersection(gen)
    return out if out is not None else PositionSet.empty()


def _check_annotation_binding(subject, annotation, version, selection, version_id, selection_id):
    from ..storage.ids import content_digest

    if version is None or selection is None:
        raise ConfigError("an annotation is used only with the selection that chose it and the selected version "
                          "record (annotation_selection, annotation_version)")
    entry = next((e for e in selection.entries if e.trace_id == subject.trace_id), None)
    if entry is None:
        raise ConfigError(f"selection {selection.selection_id} does not select a version for {subject.trace_id}")
    if entry.annotation_version_id != version.annotation_version_id or version.trace_id != subject.trace_id:
        raise ConfigError("the annotation version is not the one the selection chose for this trace")
    if version.subject != subject.revised_subject:
        raise ConfigError("the selected annotation version is bound to another trace version")
    sha = content_digest(version.annotation)
    if not (sha == version.annotation_sha256 == entry.annotation_sha256):
        raise ConfigError("the selected annotation version's content differs from the selection digest")
    if content_digest(annotation.to_dict()) != sha:
        raise ConfigError("the annotation content is not the content of the selected version")
    if version_id is not None and version_id != version.annotation_version_id:
        raise ConfigError("annotation_version_id disagrees with the selected version record")
    if selection_id is not None and selection_id != selection.selection_id:
        raise ConfigError("annotation_selection_id disagrees with the selection record")
    return version.annotation_version_id, selection.selection_id, sha


def _check_storage_identity(subject, storage_record, verification, provenance):
    """The availability basis of the supplied evidence, after checking that it is ONE artifact (M6.2, D-272)."""
    from ..contracts.retention_obligations import CopyVerificationRecord

    if storage_record is not None and storage_record.trace_id != subject.trace_id:
        raise ConfigError("the storage record belongs to another trace")
    if storage_record is not None and (
            storage_record.prompt_token_count != len(subject.prompt_token_ids)
            or storage_record.processed_generated_tokens != subject.processed_generated_tokens):
        raise ConfigError("shifted activation coordinates: the storage record's prompt length / processed-token "
                          "accounting differs from the accepted trace (positions would not denote the same tokens)")
    if verification is None:
        return "historical_storage_record" if storage_record is not None else "none"
    if not isinstance(verification, CopyVerificationRecord):
        raise ConfigError("availability is established only by a CopyVerificationRecord checkpoint (a storage "
                          "record or other object is not current verification evidence)")
    if verification.trace_id != subject.trace_id:
        raise ConfigError("the verification evidence belongs to another trace")
    if verification.method == SYNTHETIC_FIXTURE_METHOD:
        if not provenance.synthetic:
            raise ConfigError("synthetic fixture availability is refused outside synthetic test records")
        basis = "synthetic_fixture"
    elif verification.method in STREAMING_METHODS:
        basis = None
    else:
        raise ConfigError(f"verification method {verification.method!r} is not a supported current verification")
    subset = verification.representation == "verified_subset"
    if not subset and verification.representation not in FULL_REPRESENTATIONS:
        raise ConfigError(f"unknown verified representation {verification.representation!r}")
    if storage_record is None:
        raise ConfigError("a verification is applied through the storage record it verifies (prompt length, "
                          "processed coordinates and capture evidence come from it)")
    rid = storage_record.storage_record_id
    if verification.capture_manifest_id != storage_record.capture_manifest_id:
        raise ConfigError("the verification and the storage record disagree on capture_manifest_id")
    if subset:
        if verification.source_record_id != rid or not verification.compared_with_source_record:
            raise ConfigError("a retained subset establishes availability only with source-linked evidence that was "
                              "compared with this storage record")
    else:
        if rid not in (verification.storage_record_id, verification.source_record_id):
            raise ConfigError("the verification is of another storage artifact than the storage record")
        if verification.logical_content_sha256 != storage_record.logical_content_sha256:
            raise ConfigError("the verification is of different logical content than the storage record")
    if basis is None:
        basis = "retained_subset" if subset else "verified_current"
    return basis


def _capture_gaps(storage_record, layers, prompt_len, processed) -> list[str]:
    """Capture completeness from capture evidence, independently of storage completeness."""
    if storage_record is None:
        return ["capture completeness not established (no storage record with capture evidence)"]
    why = []
    ev = getattr(storage_record, "capture_evidence", None)
    status = getattr(ev, "capture_status", None)
    if status != "complete":
        why.append(f"capture {status or 'evidence missing'}")
    want = PositionSet.span(prompt_len, prompt_len + processed) if processed else PositionSet.empty()
    by_layer = {x.layer: x for x in getattr(storage_record, "layers", [])}
    for L in layers:
        x = by_layer.get(L)
        if x is None:
            why.append(f"required layer {L} was not captured")
        elif not want.issubset(x.captured):
            why.append(f"layer {L}: {want.difference(x.captured).count} processed position(s) not captured")
    return why


def task_eligibility(*, subject, anchor_set: AnchorSetRecord, label_config: LabelDerivationConfig,
                     provenance: RecordProvenance, annotation: Optional[TraceAnnotation] = None,
                     annotation_version=None, annotation_selection=None,
                     annotation_version_id: Optional[str] = None, annotation_selection_id: Optional[str] = None,
                     pending: bool = False, storage_record=None, verification=None,
                     required_layers: Sequence[int], annotation_state: Optional[str] = None,
                     annotation_evidence: Sequence[str] = (),
                     termination_convention: PolicyRef = TERMINATION_CONVENTION_V1) -> TaskEligibilityRecord:
    """See the module docstring. ``subject`` is a :class:`~selfcorr.annotation.revised.RevisedTraceSubject`;
    ``annotation_version`` / ``annotation_selection`` are the authoritative records (see
    :func:`~selfcorr.annotation.revised.selected_binding`)."""
    from .readiness import require_m6_operation

    require_m6_operation("offline_eligibility_and_populations", namespace=provenance.namespace,
                         synthetic=provenance.synthetic)
    known = CONVENTIONS.get(termination_convention.policy_version)
    if known is None or known != termination_convention:
        raise ConfigError(f"unknown natural-termination convention {termination_convention.key}; implemented: "
                          f"{sorted(c.key for c in CONVENTIONS.values())} (another convention is an owner decision)")
    execution = subject.execution                     # refuses a subject whose assignment is missing or another's
    for record in (subject.trace, subject):
        require_population_scope([record], provenance, what="trace")
    full_horizon = termination_convention == TERMINATION_FULL_HORIZON_ONLY
    if not required_layers:
        raise ConfigError("required_layers must be given explicitly (no default layer set)")
    s = subject.revised_subject
    P = len(subject.prompt_token_ids)
    if anchor_set.trace_id != subject.trace_id or anchor_set.trace_sha256 != s.trace_sha256:
        raise ConfigError("the anchor set belongs to another trace version")
    if anchor_set.prompt_token_count != P or (
            anchor_set.processed_generated_tokens is not None
            and anchor_set.processed_generated_tokens != subject.processed_generated_tokens):
        raise ConfigError("the anchor set's prompt length / processed-token accounting differs from the accepted "
                          "trace")
    basis = _check_storage_identity(subject, storage_record, verification, provenance)
    store_src = verification                       # only a checkpoint establishes current availability (D-272)
    sha = None
    if annotation is not None:
        if annotation.trace_id != subject.trace_id or annotation.revised_subject != s:
            raise ConfigError("the annotation is bound to another trace version")
        annotation_version_id, annotation_selection_id, sha = _check_annotation_binding(
            subject, annotation, annotation_version, annotation_selection, annotation_version_id,
            annotation_selection_id)
    elif annotation_version_id is not None:
        raise ConfigError("an annotation version id without its annotation content")
    from ..contracts.research import ANNOTATION_STATES

    if annotation is not None:
        if annotation_state not in (None, "selected"):
            raise ConfigError("a selected annotation has annotation_state 'selected'")
        ann_state = "selected"
    else:
        ann_state = annotation_state or ("pending" if pending else "not_requested")
        if ann_state not in ANNOTATION_STATES or ann_state == "selected":
            raise ConfigError(f"unknown annotation state {ann_state!r} for a trace without a selected annotation")
        if pending and ann_state != "pending":
            raise ConfigError("pending=True contradicts annotation_state")
    ev_ids = sorted(set(annotation_evidence))
    if ann_state == "pending" and not ev_ids and annotation_state is not None:
        raise ConfigError("an explicit pending state names its outstanding request evidence")
    cfg = label_config.model_copy(update={"anchors": AnchorPolicy(kind="explicit",
                                                                  positions=anchor_set.anchors.positions())})
    layers = sorted(set(int(x) for x in required_layers))
    cap_ev = getattr(storage_record, "capture_evidence", None)
    base = dict(trace_id=subject.trace_id, trace_sha256=s.trace_sha256, leakage_group_id=s.leakage_group_id,
                canonical_question_id=s.canonical_question_id, research_role=s.research_role,
                annotation_selection_id=annotation_selection_id, annotation_version_id=annotation_version_id,
                annotation_sha256=sha, anchor_set_id=anchor_set.anchor_set_id,
                label_config_digest=label_config.digest(), termination_convention=termination_convention,
                storage_record_id=getattr(storage_record, "storage_record_id", None) if verification is None
                else verification.storage_record_id,
                verification_id=getattr(verification, "verification_id", None), required_layers=layers,
                capture_manifest_id=getattr(store_src, "capture_manifest_id", None),
                capture_status=getattr(cap_ev, "capture_status", None),
                logical_content_sha256=getattr(store_src, "logical_content_sha256", None),
                availability_basis=basis, provenance=provenance,
                verified_at=getattr(verification, "verified_at", None), annotation_state=ann_state, execution=execution,
                annotation_evidence_sha256=content_digest(ev_ids) if ev_ids else None,
                annotation_acceptance_basis=getattr(annotation_selection, "acceptance_basis", None)
                if annotation is not None else None)

    def rec(scope, reason="", cells=(), **kw):
        from ..contracts.research import eligibility_inputs

        return TaskEligibilityRecord(eligibility_id=task_eligibility_id(subject.trace_id, eligibility_inputs(
            {**base, "scope": scope})), scope=scope, reason=reason, cells=list(cells), **base, **kw)

    if annotation is None:
        if ann_state == "pending":
            return rec("pending_annotation", "annotation requested, not yet available")
        return rec("not_annotated", "no selected annotation version" if ann_state == "not_requested"
                   else f"no selected annotation version (request state: {ann_state})")
    if anchor_set.status != "verified":
        return rec("not_eligible", f"anchor selection {anchor_set.status}: {anchor_set.detail}")
    ls = derive_labels(annotation, cfg, provenance, group_id=s.leakage_group_id)
    if ls.derivation_status == "unresolved_alignment":
        return rec("semantic_only", ls.status_reason or "token alignment not verified",
                   quota_class=ls.population.quota_class)
    if ls.derivation_status != "derived":
        return rec("not_eligible", ls.status_reason or "not derivable", quota_class=ls.population.quota_class)
    avail = available_generated_positions(store_src, P, layers) if store_src is not None else PositionSet.empty()
    historical = available_generated_positions(storage_record, P, layers) if (
        verification is None and storage_record is not None) else PositionSet.empty()
    groups: dict = {}
    for c in ls.candidates:
        st = c.state
        if full_horizon and st == "negative" and c.window_status == "closed_by_natural_termination":
            st = "censored"                                  # full-horizon-only alternative
        ok = c.activation_token in avail
        g = groups.setdefault((c.task, c.horizon_tokens), {"states": {k: [] for k in CELL_STATES},
                                                            "unavail": {}, "evidence": []})
        g["states"][st if ok else "activation_unavailable"].append(c.activation_token)
        if not ok:
            g["unavail"].setdefault(st, []).append(c.activation_token)
        g["evidence"].append(PositionEvidence(
            position=c.activation_token, semantic_state=c.state, convention_state=st, available=ok,
            availability="verified" if ok else ("unverified" if c.activation_token in historical else "unavailable"),
            window_status=c.window_status, target_event_ids=list(c.target_event_ids),
            target_onset_token=c.target_onset_token, subtype=dict(c.subtype), reason=c.reason))
    cells = [TaskCell(task=t, horizon_tokens=h, **{k: PositionSet.of(v) for k, v in d["states"].items()},
                      unavailable_by_state={k: PositionSet.of(v) for k, v in d["unavail"].items()},
                      evidence=sorted(d["evidence"], key=lambda e: e.position))
             for (t, h), d in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0))]
    if basis == "historical_storage_record":
        return rec("activation_unverified", "activation availability not currently verified: a historical storage "
                   "record alone never establishes current availability (verify the artifact first)", cells,
                   quota_class=ls.population.quota_class, requires_review=ls.requires_review)
    why = []
    if store_src is None:
        why.append("no storage evidence")
    elif not anchor_set.anchors.issubset(avail):
        why.append(f"{anchor_set.anchors.difference(avail).count} anchor(s) lack an original activation in a "
                   "required layer")
    if storage_record is not None and storage_record.storage_status != "complete":
        why.append(f"storage {storage_record.storage_status}")
    if store_src is not None:
        why.extend(_capture_gaps(storage_record, layers, P, subject.processed_generated_tokens))
        unverified = [L for L in layers if L not in {x.layer for x in verification.layers}]
        if unverified:
            why.append(f"required layer(s) {unverified} not covered by the verification")
    if annotation.completion.state != "complete":
        why.append("trace incomplete (max_new_tokens)")
    if why:
        return rec("auxiliary_partial", "; ".join(why), cells, quota_class=ls.population.quota_class,
                   requires_review=ls.requires_review)
    return rec("primary", "", cells, quota_class=ls.population.quota_class, requires_review=ls.requires_review)
