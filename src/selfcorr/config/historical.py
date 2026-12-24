"""HISTORICAL slot architecture (superseded; read-only compatibility, M2).

The seven experiment slots (D-001), per-experiment candidate pools and quotas (D-004, D-005, D-066, D-067), the
80/10/10 split table (D-006 ratio clause) and the 224-classifier aggregate were superseded by the shared master
discovery pool (D-133), pooled planning targets (D-139) and 160 base pooled classifiers (D-150). M2 retired them from
the active registry atomically: ``Registry.load`` no longer reads them and no runtime path depends on them.

They stay readable here, unchanged, for reproducibility, regression tests and reading old records. Nothing returned
by this module is a revised scientific production default, and loading it never changes the active registry or its
configuration digest. The files live in ``configs/historical/slot_architecture/``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Mapping, Optional, Union

from pydantic import Field, NonNegativeInt, PositiveInt, StringConstraints, model_validator

from ..errors import ConfigError
from .loader import find_config_dir, parse_config
from .schema import Identifier, SplitName, StrictModel, TraceClassName

HISTORICAL_DIR = Path("historical") / "slot_architecture"
COLLECTION_TARGETS_FILE = "collection_targets.yaml"
# The historical selector of an alternative target set ("reduced", D-066). It is honoured only by this module; the
# active registry refuses it so that a historical set can never be selected silently.
COLLECTION_TARGETS_ENV = "SELFCORR_COLLECTION_TARGETS"


class ExperimentSlot(StrictModel):
    schema_version: Literal[1]
    id: Annotated[str, StringConstraints(pattern=r"^slot_[0-9]{2}$")]
    owner: str = Field(min_length=1)
    responsibilities: list[str] = Field(min_length=1)
    dataset: Optional[Identifier]
    assignment_status: Literal["open", "locked"]
    candidate_datasets: list[Identifier] = []
    candidate_note: str = ""

    @model_validator(mode="after")
    def _check_assignment(self) -> "ExperimentSlot":
        if (self.dataset is None) != (self.assignment_status == "open"):
            raise ValueError("dataset must be null exactly when assignment_status is 'open'")
        if len(set(self.candidate_datasets)) != len(self.candidate_datasets):
            raise ValueError("candidate_datasets must be unique")
        if self.dataset is not None and self.candidate_datasets and self.dataset not in self.candidate_datasets:
            raise ValueError(f"dataset {self.dataset!r} is not among candidate_datasets {self.candidate_datasets}")
        return self


class ExpectedAggregate(StrictModel):
    candidate_questions: NonNegativeInt
    positive_traces: NonNegativeInt
    negative_traces: NonNegativeInt
    labelled_traces: NonNegativeInt
    train_traces: NonNegativeInt
    validation_traces: NonNegativeInt
    test_traces: NonNegativeInt
    layer_classifiers_per_extraction_position: NonNegativeInt


class CollectionTargets(StrictModel):
    schema_version: Literal[1]
    status: Literal["locked"]          # historical status (D-004/D-005 were LOCKED before M1 superseded them)
    num_discovery_experiments: PositiveInt
    initial_candidate_pool: PositiveInt
    candidate_pool_expandable: bool
    positive_classes: list[TraceClassName] = Field(min_length=1)
    class_targets: dict[TraceClassName, PositiveInt]
    split_ratios: dict[SplitName, float]
    split_allocations: dict[TraceClassName, dict[SplitName, NonNegativeInt]]
    split_grouping: Literal["duplicate_group"]
    expected_aggregate: ExpectedAggregate
    learning_curve_train_sizes: list[PositiveInt] = Field(min_length=1)
    preserve_all_traces: Literal[True]
    protected_evaluation_datasets: list[Identifier] = Field(min_length=1)


@dataclass(frozen=True)
class HistoricalSlotArchitecture:
    """The superseded configuration as it was, plus its recomputed quota arithmetic. Never authoritative."""

    experiments: Mapping[str, ExperimentSlot]
    collection: CollectionTargets
    quota_report: "object"                       # selfcorr.data.quotas.QuotaReport
    variant: str
    file_digests: Mapping[str, str] = field(default_factory=dict)
    status: str = "historical_superseded"
    superseded_by: tuple[str, ...] = ("D-133", "D-139", "D-150")
    scientifically_authoritative: bool = False

    def experiment_for_dataset(self, dataset_id: str) -> Optional[ExperimentSlot]:
        return next((s for s in self.experiments.values() if s.dataset == dataset_id), None)


def load_historical_slot_architecture(config_dir: Optional[Union[str, Path]] = None,
                                      variant: Optional[str] = None) -> HistoricalSlotArchitecture:
    """Parse the historical slot files and recompute their quota arithmetic exactly as before M2.

    ``variant`` (or $SELFCORR_COLLECTION_TARGETS) selects a historical alternative target set (``reduced``). The
    cross-validation that the active registry used to apply (slot count, distinct owners, active discovery datasets,
    one slot per dataset) is preserved here so the historical record stays internally consistent."""
    import hashlib

    from ..data.quotas import validate_collection_targets
    from .registry import Registry

    root = find_config_dir(config_dir)
    hdir = root / HISTORICAL_DIR
    if not hdir.is_dir():
        raise ConfigError(f"missing historical slot configuration {hdir}")
    digests: dict[str, str] = {}
    experiments: dict[str, ExperimentSlot] = {}
    for path in sorted(hdir.glob("slot_*.yaml")):
        cfg = parse_config(path, ExperimentSlot)
        if cfg.id != path.stem:
            raise ConfigError(f"{path}: id {cfg.id!r} must match the file name {path.stem!r}")
        experiments[cfg.id] = cfg
        digests[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    chosen = variant or os.environ.get(COLLECTION_TARGETS_ENV) or "default"
    if chosen == "default":
        targets_path = hdir / COLLECTION_TARGETS_FILE
    else:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", chosen):
            raise ConfigError(f"invalid collection target set name {chosen!r}")
        targets_path = hdir / "targets" / f"{chosen}.yaml"
    if not targets_path.is_file():
        raise ConfigError(f"missing {targets_path}")
    collection = parse_config(targets_path, CollectionTargets)
    digests[targets_path.relative_to(root).as_posix()] = hashlib.sha256(targets_path.read_bytes()).hexdigest()

    saved = os.environ.pop(COLLECTION_TARGETS_ENV, None)   # the active registry refuses the historical selector
    try:
        active = Registry.load(root)
    finally:
        if saved is not None:
            os.environ[COLLECTION_TARGETS_ENV] = saved
    errors = _cross_validate_slots(active, experiments, collection)
    if errors:
        raise ConfigError("historical slot configuration is inconsistent:\n  - " + "\n  - ".join(errors))
    reference = active.models[active.profiles["full"].subject_model]
    assert reference.num_layers is not None
    report = validate_collection_targets(collection, reference.num_layers)
    return HistoricalSlotArchitecture(experiments=experiments, collection=collection, quota_report=report,
                                      variant=chosen, file_digests=dict(sorted(digests.items())))


def _cross_validate_slots(active, experiments: Mapping[str, ExperimentSlot], collection: CollectionTargets) -> list[str]:
    errors: list[str] = []
    if len(experiments) != collection.num_discovery_experiments:
        errors.append(f"{len(experiments)} experiment slots configured, collection targets require "
                      f"{collection.num_discovery_experiments}")
    owners = [slot.owner for slot in experiments.values()]
    if len(owners) != len(set(owners)):
        errors.append("each experiment slot must have a distinct owner")
    assigned: dict[str, str] = {}
    for slot in experiments.values():
        for ds_id in [*slot.candidate_datasets, *([slot.dataset] if slot.dataset else [])]:
            ds = active.datasets.get(ds_id)
            if ds is None:
                errors.append(f"experiment {slot.id!r}: unknown dataset {ds_id!r}")
            elif ds.role != "discovery":
                errors.append(f"experiment {slot.id!r}: dataset {ds_id!r} has role {ds.role!r}; experiments may only "
                              "use active discovery datasets")
        if slot.dataset:
            if slot.dataset in assigned:
                errors.append(f"dataset {slot.dataset!r} is assigned to both {assigned[slot.dataset]!r} and {slot.id!r}")
            assigned[slot.dataset] = slot.id
    if set(collection.protected_evaluation_datasets) != set(active.protected_evaluation_datasets):
        errors.append("the historical protected list differs from the active locked list "
                      "(configs/pool/protected_evaluation.yaml)")
    return errors
