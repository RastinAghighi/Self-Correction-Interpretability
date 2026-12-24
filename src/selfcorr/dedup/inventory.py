"""Candidate dataset inventory and explicit admission (M2.1; D-133, D-135, D-160).

The master discovery pool admits sources explicitly. Being registered in ``configs/datasets/`` or having an
implemented adapter never admits a source; only an approved ``configs/pool/master_pool.yaml`` (or, for offline
fixtures, a ``test`` configuration confined to the test namespace) can say ``admitted``.

The inventory merges three local, already-recorded sources of facts and keeps their status apart:

* registry dataset configs (``configs/datasets/*.yaml``) - adapter, fields, pinned revision, historical row counts and
  licence claims as recorded by earlier stages (``revision_verified_on``, ``license.verified``);
* external annotation resources (``configs/annotation/external_resources.yaml``) - annotation corpora whose *questions*
  might be reused, recorded with their protected-overlap declarations and lifecycle restrictions;
* the master-pool admission states (``configs/pool/master_pool.yaml``).

Nothing here contacts an upstream service. Every upstream fact is reported as a historical repository claim with the
date it was recorded; the exact checks still needed before a production release are listed per resource
(``required_future_verification``). Annotation counts are never reported as unique discovery questions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from ..config.target_schema import ADMISSION_STATES, MasterPoolConfig, load_target_configs
from ..errors import ConfigError
from ..storage.ids import content_digest

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry

# Resources recorded elsewhere in the repository that are verifier/judge models, not question corpora. They are listed
# so the inventory is complete; none has a registered question corpus or adapter.
VERIFIER_RESOURCES = {
    "genprm": {"upstream": "https://github.com/RyanLiu112/GenPRM", "model": "GenPRM/GenPRM-7B",
               "note": "process verifier (D-124); its training data is not registered in this repository"},
    "thinkprm": {"upstream": "https://github.com/mukhal/thinkprm", "model": "launch/ThinkPRM-7B",
                 "note": "process verifier (D-124); its training data is not registered in this repository"},
}
UNIQUE_QUESTION_WARNING = ("annotation records are step/trace labels; their counts are not distinct discovery "
                           "questions")


@dataclass
class InventoryEntry:
    resource_id: str
    kind: str                                   # registered_dataset | external_annotation_resource | verifier_resource
    registered_role: Optional[str]
    upstream_repository: Optional[str]
    revision: Optional[str]
    revision_recorded_on: Optional[str]         # historical repository record, not re-verified in M2
    configurations: list[str] = field(default_factory=list)
    splits: list[str] = field(default_factory=list)
    historical_row_count: Optional[int] = None
    historical_rows_by_split: dict[str, int] = field(default_factory=dict)
    count_verification_status: str = "historical_repository_claim"
    unique_questions_claim: Optional[int] = None
    question_field: Optional[str] = None
    reference_answer_field: Optional[str] = None
    reference_solution_field: Optional[str] = None
    difficulty_field: Optional[str] = None
    domain_field: Optional[str] = None
    answer_kind: Optional[str] = None
    license: Optional[str] = None
    license_status: str = "unknown"
    redistribution: str = "unknown"
    adapter: Optional[str] = None
    adapter_status: str = "none"
    standardization_support: str = "none"
    math_verification_support: str = "none"
    protected: bool = False
    protected_splits: list[str] = field(default_factory=list)
    declared_protected_overlap: dict[str, list[str]] = field(default_factory=dict)
    lifecycle_restrictions: list[str] = field(default_factory=list)
    procedural: bool = False
    procedural_status: Optional[str] = None
    admission_state: str = "not_in_pool_inventory"
    admission_config_status: Optional[str] = None
    notes: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    required_future_verification: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_pool_config(registry: "Registry", path: Optional[Path] = None) -> MasterPoolConfig:
    if path is None:
        cfg = load_target_configs(registry.config_dir)["master_pool"]
        assert isinstance(cfg, MasterPoolConfig)
        return cfg
    from ..config.loader import parse_config

    return parse_config(Path(path), MasterPoolConfig)


def _dataset_entry(registry: "Registry", ds) -> InventoryEntry:
    from ..data.adapters import ADAPTERS

    fm = ds.field_map
    src = ds.source
    adapter = ADAPTERS.get(ds.adapter)
    e = InventoryEntry(resource_id=ds.id, kind="registered_dataset", registered_role=ds.role,
                       upstream_repository=getattr(src, "repo_id", None) or getattr(src, "code_repository", None),
                       revision=getattr(src, "revision", None) or getattr(src, "code_revision", None),
                       revision_recorded_on=str(src.revision_verified_on),
                       configurations=list(getattr(src, "configs", []) or []),
                       splits=list(getattr(src, "splits", []) or []),
                       historical_rows_by_split=dict(ds.size.published_rows),
                       historical_row_count=ds.size.total_rows if ds.size.published_rows else None,
                       unique_questions_claim=ds.size.unique_questions,
                       question_field=fm.question, reference_answer_field=fm.answer or fm.answer_extraction,
                       reference_solution_field=fm.solution, difficulty_field=fm.difficulty, domain_field=fm.topic,
                       answer_kind=fm.answer_kind, license=ds.license.spdx,
                       license_status="recorded_verified" if ds.license.verified else "unverified",
                       redistribution=("noncommercial" if ds.license.noncommercial else "recorded_license")
                       if ds.license.spdx else "unknown",
                       adapter=ds.adapter,
                       adapter_status="implemented" if adapter is not None and adapter.implemented else "missing",
                       standardization_support="problem_record_v2" if adapter is not None else "none",
                       math_verification_support={"math": "math_verify", "choice": "choice_letter",
                                                  "task_scorer": "task_scorer", "unit_tests": "unit_tests"
                                                  }.get(fm.answer_kind, "none"),
                       protected=ds.protected, protected_splits=list(ds.protected_splits),
                       procedural=ds.is_procedural)
    e.count_verification_status = "procedural_not_applicable" if ds.is_procedural else "historical_repository_claim"
    if ds.license.notes:
        e.notes.append(ds.license.notes)
    e.notes += [f"unresolved: {u}" for u in ds.unresolved]
    if ds.protected:
        e.lifecycle_restrictions.append("protected evaluation: never discovery, classifier training or "
                                        "hyperparameter selection (D-007, D-013)")
    if ds.is_procedural:
        gens = src.generators
        e.procedural_status = ("generation_specification_only" if gens else "no_research_generators_selected")
        e.notes.append("procedural source: a configuration is not a collected, verified or deduplicated question set "
                       f"({len(gens)} research generators, {len(src.validation_generators)} validation-only)")
        if not gens:
            e.missing_information.append("research generator selection, configurations and seeds (D-045 OPEN)")
        e.required_future_verification.append(
            f"install {src.package}=={src.package_version} on a supported platform (pycosat is not buildable on "
            "stock Windows), generate instances, record template/derivation groups and deduplicate them")
    if e.unique_questions_claim is None and not ds.is_procedural:
        e.missing_information.append("unique-question count (row counts may include repeated questions)")
    if not ds.license.verified:
        e.missing_information.append("verified licence")
    if not ds.protected:
        e.required_future_verification.append(
            f"re-verify upstream revision {e.revision} (recorded {e.revision_recorded_on}), licence and row counts "
            "against the live source before production admission (not re-checked in M2: no network)")
    else:
        e.required_future_verification.append(
            f"re-verify protected source revision {e.revision} and its protected splits before a production release")
    return e


def _external_entry(rid: str, res: dict) -> InventoryEntry:
    data = res.get("data") or {}
    files = data.get("files") or {}
    adapter = res.get("adapter") or {}
    e = InventoryEntry(resource_id=rid, kind="external_annotation_resource", registered_role=res.get("role"),
                       upstream_repository=data.get("repo") or res.get("repo"),
                       revision=data.get("revision") or res.get("revision"), revision_recorded_on=None,
                       splits=sorted(files), license=data.get("license"),
                       license_status="recorded_claim" if data.get("license") else "unknown",
                       redistribution=str(data.get("redistribution") or "unknown"),
                       adapter=adapter.get("version"),
                       adapter_status=adapter.get("status") or "none",
                       standardization_support="annotation_adapter_only" if adapter.get("status") == "implemented"
                       else "none",
                       declared_protected_overlap={k: list(v) for k, v in (data.get("declared_protected_overlap")
                                                                             or {}).items()},
                       count_verification_status="not_counted_annotation_records")
    e.notes.append(UNIQUE_QUESTION_WARNING)
    e.lifecycle_restrictions.append(f"annotation lifecycle role {res.get('role')!r}: never counts toward natural "
                                    "collection (D-106/D-110); protected-derived splits never enter development "
                                    "(D-112); independent acceptance never in classifier/SAE training (D-161)")
    e.missing_information += ["distinct underlying question count", "question-level adapter into ProblemRecord",
                              "question-level protected-overlap screening against the master pool"]
    if not data.get("repo"):
        e.missing_information.append("no released annotation corpus")
    e.required_future_verification.append(
        "inventory, provenance, licence, lifecycle and protected-overlap review before any discovery admission "
        "(D-133); question reuse needs a recorded decision")
    return e


def _verifier_entry(rid: str, info: dict) -> InventoryEntry:
    e = InventoryEntry(resource_id=rid, kind="verifier_resource", registered_role="judge_catalogue",
                       upstream_repository=info["upstream"], revision=None, revision_recorded_on=None,
                       count_verification_status="not_applicable", notes=[info["note"], UNIQUE_QUESTION_WARNING])
    e.missing_information += ["no question corpus registered", "licence of any training data"]
    e.required_future_verification.append("identify and review any question corpus before considering admission")
    return e


def build_inventory(registry: "Registry", pool: Optional[MasterPoolConfig] = None,
                    external: Optional[dict[str, dict]] = None) -> list[InventoryEntry]:
    """Every registered dataset, every recorded external annotation resource and the recorded verifier resources,
    with the master-pool admission state of each. Pure local inspection."""
    from ..annotation.external.common import load_resources

    pool = pool or load_pool_config(registry)
    external = external if external is not None else load_resources(registry.config_dir / "annotation" /
                                                                     "external_resources.yaml")
    entries: dict[str, InventoryEntry] = {}
    for ds in sorted(registry.datasets.values(), key=lambda d: d.id):
        entries[ds.id] = _dataset_entry(registry, ds)
    for rid, res in sorted(external.items()):
        entries[rid] = _external_entry(rid, res)
    for rid, info in sorted(VERIFIER_RESOURCES.items()):
        entries.setdefault(rid, _verifier_entry(rid, info))
    for src in pool.sources:
        e = entries.get(src.dataset_id)
        if e is None:
            raise ConfigError(f"master pool lists unknown resource {src.dataset_id!r}")
        e.admission_state = src.admission
        e.admission_config_status = pool.config_status
        if src.note:
            e.notes.append(src.note)
    for e in entries.values():
        if e.protected:
            e.admission_state = "protected_evaluation"
    return list(entries.values())


def inventory_digest(entries: list[InventoryEntry]) -> str:
    """Identity of an inventory (bound into dedup run identities and readiness evidence)."""
    return content_digest({"entries": sorted((e.to_dict() for e in entries), key=lambda d: d["resource_id"])})


def validate_admission(registry: "Registry", pool: MasterPoolConfig, *, namespace: str) -> list[str]:
    """Structural admission problems (empty = consistent). An admitted source must be a registered, unprotected
    dataset with an implemented adapter, a pinned revision and (in an approved configuration) a verified licence;
    procedural sources also need selected generators. External annotation resources and verifier resources are never
    admitted by this checkpoint."""
    from ..data.adapters import ADAPTERS

    problems: list[str] = []
    for src in pool.sources:
        if src.admission not in ADMISSION_STATES:  # pragma: no cover - schema guards this
            problems.append(f"{src.dataset_id}: unknown admission state {src.admission!r}")
        ds = registry.datasets.get(src.dataset_id)
        if src.admission != "admitted":
            continue
        if ds is None:
            problems.append(f"{src.dataset_id}: only registered datasets can be admitted (annotation and verifier "
                            "resources need a recorded decision and a question-level adapter)")
            continue
        if ds.protected:
            problems.append(f"{src.dataset_id}: a protected evaluation dataset can never be a discovery source")
        adapter = ADAPTERS.get(ds.adapter)
        if adapter is None or not adapter.implemented:
            problems.append(f"{src.dataset_id}: adapter {ds.adapter!r} is not implemented")
        if pool.config_status == "approved" and not ds.license.verified:
            problems.append(f"{src.dataset_id}: licence is not verified")
        if ds.is_procedural and not ds.source.generators:
            problems.append(f"{src.dataset_id}: procedural source without selected research generators (D-045)")
    if pool.config_status == "test" and namespace != "test":
        problems.append("a test master-pool configuration (synthetic admission) is confined to the test namespace")
    for ds in registry.datasets.values():
        if ds.protected and any(s.dataset_id == ds.id for s in pool.sources):
            problems.append(f"{ds.id}: protected evaluation datasets are screened, never listed as pool sources")
    return problems


def admitted_sources(pool: MasterPoolConfig) -> list[str]:
    return sorted(s.dataset_id for s in pool.sources if s.admission == "admitted")


def collection_scope(registry: "Registry", pool: MasterPoolConfig) -> tuple[list[str], list[str]]:
    """(discovery candidates to collect, protected datasets). Registered datasets listed in the pool inventory and not
    excluded/quarantined/rejected are collected for deduplication; collection never admits them. Every protected
    evaluation dataset is mandatory (D-013)."""
    skip = {"excluded", "quarantined", "rejected"}
    discovery = sorted(s.dataset_id for s in pool.sources
                       if s.admission not in skip and s.dataset_id in registry.datasets
                       and not registry.datasets[s.dataset_id].protected)
    return discovery, sorted(registry.protected_evaluation_datasets)


def admission_by_dataset(registry: "Registry") -> dict[str, Optional[str]]:
    """Admission state per registered dataset for CLI listings (``protected_evaluation`` for protected sets)."""
    try:
        pool = load_pool_config(registry)
    except ConfigError:
        pool = None
    states: dict[str, Optional[str]] = {}
    listed = {s.dataset_id: s.admission for s in pool.sources} if pool else {}
    for ds in registry.datasets.values():
        states[ds.id] = "protected_evaluation" if ds.protected else listed.get(ds.id, "not_in_pool_inventory")
    return states


def inventory_report(registry: "Registry", pool: Optional[MasterPoolConfig] = None) -> dict[str, Any]:
    pool = pool or load_pool_config(registry)
    entries = build_inventory(registry, pool)
    problems = validate_admission(registry, pool, namespace="test" if pool.config_status == "test" else "scientific")
    by_state: dict[str, int] = {}
    for e in entries:
        by_state[e.admission_state] = by_state.get(e.admission_state, 0) + 1
    return {
        "report": "master-pool-inventory-v1",
        "pool_config_status": pool.config_status, "pool_runtime_status": pool.runtime_status,
        "inventory_sha256": inventory_digest(entries),
        "admitted_discovery_sources": admitted_sources(pool),
        "admission_counts": dict(sorted(by_state.items())),
        "admission_problems": problems,
        "evidence_note": "repository records only; no upstream revision, licence, row count or availability was "
                         "re-verified in M2 (no network)",
        "entries": [e.to_dict() for e in entries],
    }
