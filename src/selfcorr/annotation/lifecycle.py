"""Lifecycle roles, use gates and judge freezing (Stage 5C, D-120, D-123).

* :func:`build_partition` assigns items to roles by problem group. Group keys come from the global dedup release
  (``duplicate_group_id``) when available, otherwise from the exact-normalized problem hash (D-068 normalization);
  the partition records which, and stays ``pending_global_dedup`` until a final release is supplied, so
  near-duplicate protection remains a production blocker. Protected items are always ``excluded`` here.
* :func:`authorize_protected_diagnostic` is the only way to move protected-overlap items into the separately
  reported diagnostic: it needs a valid :class:`FreezeManifest`, an explicit authorizer and a note.
* :func:`require_use` gates every use (few-shot selection, prompt/judge development, selection, threshold tuning,
  acceptance, challenge evaluation, diagnostic) on the items' roles; acceptance and diagnostic additionally need
  an intact freeze manifest.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Mapping, Optional, Sequence

from ..contracts.annotation_lifecycle import EvaluationPartition, FreezeComponents, FreezeManifest
from ..contracts.common import RecordProvenance
from ..errors import LeakageError, SchemaError
from ..storage.ids import content_digest
from .external.common import problem_group_key
from .external.roles import RolePartition

USE_ROLES: dict[str, frozenset[str]] = {
    "human_calibration": frozenset({"calibration"}),
    "few_shot_selection": frozenset({"calibration", "prompt_development"}),
    "prompt_development": frozenset({"calibration", "prompt_development"}),
    "judge_development": frozenset({"calibration", "prompt_development", "judge_development"}),
    "judge_selection": frozenset({"judge_selection"}),
    "threshold_tuning": frozenset({"threshold_tuning"}),
    "independent_acceptance": frozenset({"independent_acceptance"}),
    "rare_event_challenge": frozenset({"rare_event_challenge"}),
    "protected_diagnostic": frozenset({"protected_diagnostic"}),
}
FROZEN_USES = frozenset({"independent_acceptance", "rare_event_challenge", "protected_diagnostic"})
EXTERNAL_ROLE_MAP = {"calibration": "calibration", "judge_development": "judge_development",
                     "independent_evaluation": "independent_acceptance", "excluded": "excluded"}


def group_key(problem_text: str, duplicate_group_id: Optional[str] = None) -> tuple[str, str]:
    """(group key, source): the global-dedup group when known, else ``exact:<normalized hash>``."""
    if duplicate_group_id:
        return f"dedup:{duplicate_group_id}", "global_dedup"
    return f"exact:{problem_group_key(problem_text)}", "exact_normalized"


def build_partition(items: Sequence[Mapping], roles: Mapping[str, str], *, provenance: RecordProvenance,
                    protected_group_keys: Iterable[str] = (), dedup_release_id: Optional[str] = None,
                    selection: Mapping[str, Sequence[Mapping]] = {}) -> EvaluationPartition:
    """``items``: dicts with ``item_id``, ``source_kind``, ``problem_text``, optional ``duplicate_group_id``,
    ``source_ids`` and ``protected_sources``. ``roles`` maps item_id -> intended role. Protected items (declared
    sources or matching ``protected_group_keys``) are excluded regardless of the intended role."""
    protected_keys = set(protected_group_keys)
    entries = []
    for it in items:
        key, src = group_key(it["problem_text"], it.get("duplicate_group_id"))
        exact = f"exact:{problem_group_key(it['problem_text'])}"
        protected = bool(it.get("protected_sources")) or key in protected_keys or exact in protected_keys
        role = roles[it["item_id"]]
        if role in ("protected_diagnostic",):
            raise LeakageError("protected diagnostic items are added only through authorize_protected_diagnostic")
        history = list(selection.get(it["item_id"], ()))
        if protected:
            history.append({"step": "role_assignment", "reference": "protected_overlap",
                            "detail": f"intended role {role!r} refused: protected benchmark overlap"})
            role = "excluded"
        entries.append({"item_id": it["item_id"], "source_kind": it["source_kind"],
                        "source_ids": dict(it.get("source_ids", {})), "problem_group": key, "group_key_source": src,
                        "duplicate_group_id": it.get("duplicate_group_id"), "role": role, "protected": protected,
                        "protected_sources": list(it.get("protected_sources", [])), "selection_history": history})
    payload = {"entries": entries, "dedup": dedup_release_id}
    try:
        return EvaluationPartition.model_validate({
            "partition_id": "part_" + content_digest(payload)[:24], "entries": entries,
            "near_duplicate_protection": "final_dedup_release" if dedup_release_id else "pending_global_dedup",
            "dedup_release_id": dedup_release_id, "provenance": provenance.model_dump(mode="json")})
    except Exception as exc:  # pydantic ValidationError -> LeakageError for group/role violations
        raise LeakageError(f"invalid evaluation partition: {exc}") from exc


def items_from_external(partition: RolePartition, records: Sequence) -> tuple[list[dict], dict[str, str]]:
    """Carry a Stage 5B external role partition into lifecycle items and intended roles."""
    by_id = {r.external_record_id: r for r in records}
    items, roles = [], {}
    for e in partition.entries:
        r = by_id[e.external_record_id]
        items.append({"item_id": r.external_record_id, "source_kind": "external", "problem_text": r.problem_text,
                      "source_ids": {"resource": r.source.resource, "source_record_id": r.source.source_record_id,
                                     "source_split": r.source.source_split},
                      "protected_sources": list(r.declared_protected_overlap)})
        roles[r.external_record_id] = EXTERNAL_ROLE_MAP[e.role]
    return items, roles


def authorize_protected_diagnostic(partition: EvaluationPartition, item_ids: Sequence[str], *,
                                   manifest: FreezeManifest, authorized_by: str, authorized_at: datetime,
                                   note: str) -> EvaluationPartition:
    verify_manifest(manifest)
    data = partition.to_dict()
    wanted = set(item_ids)
    for e in data["entries"]:
        if e["item_id"] in wanted:
            if not e["protected"]:
                raise LeakageError(f"{e['item_id']} is not a protected-overlap item")
            e["role"] = "protected_diagnostic"
            e["selection_history"].append({"step": "authorization", "reference": manifest.manifest_id,
                                           "detail": f"protected diagnostic authorized by {authorized_by}"})
    data["protected_diagnostic"] = {"authorized_by": authorized_by, "freeze_manifest_id": manifest.manifest_id,
                                    "authorized_at": authorized_at.isoformat(), "note": note}
    return EvaluationPartition.model_validate(data)


def verify_manifest(manifest: FreezeManifest, *, current: Optional[Mapping] = None) -> None:
    """Re-validate the manifest hash; with ``current`` (the live configuration components), refuse any change."""
    try:
        FreezeManifest.model_validate(manifest.to_dict())
    except Exception as exc:
        raise SchemaError(f"freeze manifest {manifest.manifest_id} is not intact: {exc}") from exc
    if current is not None:
        frozen = manifest.components.model_dump(mode="json")
        try:
            live = FreezeComponents.model_validate(dict(current)).model_dump(mode="json")
        except Exception as exc:
            raise SchemaError(f"the live configuration is not a valid freeze configuration: {exc}") from exc
        changed = sorted(k for k in set(frozen) | set(live) if frozen.get(k) != live.get(k))
        if changed:
            raise SchemaError(f"configuration changed since freeze {manifest.manifest_id}: {changed}")


def require_use(partition: EvaluationPartition, item_ids: Iterable[str], use: str, *,
                manifest: Optional[FreezeManifest] = None) -> None:
    if use not in USE_ROLES:
        raise SchemaError(f"unknown use {use!r}; known {sorted(USE_ROLES)}")
    allowed = USE_ROLES[use]
    bad = [(i, partition.role_of(i)) for i in item_ids if partition.role_of(i) not in allowed]
    if bad:
        raise LeakageError(f"{use} may only use roles {sorted(allowed)}; refused {bad[:3]}")
    if use in FROZEN_USES:
        if manifest is None:
            raise LeakageError(f"{use} requires a frozen judge configuration")
        verify_manifest(manifest)
    if use == "protected_diagnostic":
        auth = partition.protected_diagnostic
        if auth is None or auth.freeze_manifest_id != manifest.manifest_id:  # type: ignore[union-attr]
            raise LeakageError("the protected diagnostic is disabled unless authorized for this frozen manifest")


def build_freeze_manifest(components: Mapping, *, frozen_at: datetime, provenance: RecordProvenance) -> FreezeManifest:
    try:
        comps = FreezeComponents.model_validate(dict(components))
    except Exception as exc:
        raise SchemaError(f"invalid freeze components: {exc}") from exc
    return FreezeManifest.model_validate({"manifest_id": "frz_" + comps.digest()[:24],
                                         "components": comps.model_dump(mode="json"),
                                         "frozen_at": frozen_at.isoformat(), "provenance": provenance.model_dump(mode="json")})
