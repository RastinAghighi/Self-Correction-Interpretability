"""The configuration registry: every dataset, model, profile and experiment config, cross-validated together."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Union

from ..data.quotas import QuotaReport, validate_collection_targets
from ..errors import ConfigError
from ..storage.ids import canonical_json
from .loader import find_config_dir, parse_config
from .schema import (
    CollectionTargets,
    DatasetConfig,
    ExperimentSlot,
    ModelConfig,
    ProfileConfig,
)

REQUIRED_PROFILES = ("test", "pilot", "full")
COLLECTION_TARGETS_FILE = "collection_targets.yaml"
# Supported alternative target sets live in configs/experiments/targets/<name>.yaml (e.g. "reduced", D-066).
COLLECTION_TARGETS_ENV = "SELFCORR_COLLECTION_TARGETS"


def normalize_key(key: str) -> str:
    """'DeepMath-103K' -> 'deepmath_103k'; 'NuminaMath-1.5' -> 'numinamath_1_5'."""
    return key.strip().lower().replace("-", "_").replace(".", "_").replace(" ", "_")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_dir(root: Path, sub: str, model: type, digests: dict[str, str], pattern: str = "*.yaml") -> dict:
    directory = root / sub
    stray_yml = sorted(p.name for p in directory.glob("*.yml"))
    if stray_yml:
        raise ConfigError(f"{directory}: use the .yaml extension (found {stray_yml})")
    out: dict = {}
    for path in sorted(directory.glob(pattern)):
        cfg = parse_config(path, model)
        if cfg.id != path.stem:
            raise ConfigError(f"{path}: id {cfg.id!r} must match the file name {path.stem!r}")
        out[cfg.id] = cfg
        digests[path.relative_to(root).as_posix()] = _sha256_file(path)
    if not out:
        raise ConfigError(f"no {sub} configurations found in {directory}")
    return out


@dataclass(frozen=True)
class Registry:
    config_dir: Path
    datasets: Mapping[str, DatasetConfig]
    models: Mapping[str, ModelConfig]
    profiles: Mapping[str, ProfileConfig]
    experiments: Mapping[str, ExperimentSlot]
    collection: CollectionTargets
    quota_report: QuotaReport
    file_digests: Mapping[str, str] = field(default_factory=dict)
    collection_targets_variant: str = "default"

    # -- loading ------------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, config_dir: Optional[Union[str, Path]] = None,
             collection_targets: Optional[str] = None) -> "Registry":
        """``collection_targets`` (or $SELFCORR_COLLECTION_TARGETS) selects an alternative target set by name;
        unset or "default" uses the active ``experiments/collection_targets.yaml``."""
        root = find_config_dir(config_dir)
        digests: dict[str, str] = {}
        datasets = _load_dir(root, "datasets", DatasetConfig, digests)
        models = _load_dir(root, "models", ModelConfig, digests)
        profiles = _load_dir(root, "profiles", ProfileConfig, digests)
        experiments = _load_dir(root, "experiments", ExperimentSlot, digests, pattern="slot_*.yaml")

        exp_dir = root / "experiments"
        unexpected = sorted(
            p.name for p in exp_dir.glob("*.yaml") if p.name != COLLECTION_TARGETS_FILE and not p.name.startswith("slot_")
        )
        if unexpected:
            raise ConfigError(f"{exp_dir}: unexpected files {unexpected} (expected slot_NN.yaml and {COLLECTION_TARGETS_FILE})")
        variant = collection_targets or os.environ.get(COLLECTION_TARGETS_ENV) or "default"
        if variant == "default":
            targets_path = exp_dir / COLLECTION_TARGETS_FILE
        else:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", variant):
                raise ConfigError(f"invalid collection target set name {variant!r}")
            targets_path = exp_dir / "targets" / f"{variant}.yaml"
        if not targets_path.is_file():
            raise ConfigError(f"missing {targets_path}")
        collection = parse_config(targets_path, CollectionTargets)
        digests[targets_path.relative_to(root).as_posix()] = _sha256_file(targets_path)

        errors = _cross_validate(datasets, models, profiles, experiments, collection)
        if errors:
            raise ConfigError("configuration is inconsistent:\n  - " + "\n  - ".join(errors))

        reference_model = models[profiles["full"].subject_model]
        assert reference_model.num_layers is not None  # guaranteed: subject architecture is required
        quota_report = validate_collection_targets(collection, reference_model.num_layers)
        return cls(
            config_dir=root,
            datasets=datasets,
            models=models,
            profiles=profiles,
            experiments=experiments,
            collection=collection,
            quota_report=quota_report,
            file_digests=dict(sorted(digests.items())),
            collection_targets_variant=variant,
        )

    # -- lookups ------------------------------------------------------------------------------------------------

    def dataset(self, key: str) -> DatasetConfig:
        wanted = normalize_key(key)
        for ds in self.datasets.values():
            if wanted in ds.lookup_keys:
                return ds
        known = ", ".join(sorted(k for ds in self.datasets.values() for k in ds.lookup_keys))
        raise ConfigError(f"unknown dataset {key!r}; known ids and aliases: {known}")

    def model(self, model_id: str) -> ModelConfig:
        try:
            return self.models[model_id]
        except KeyError:
            raise ConfigError(f"unknown model {model_id!r}; known: {sorted(self.models)}") from None

    def profile(self, profile_id: str) -> ProfileConfig:
        try:
            return self.profiles[profile_id]
        except KeyError:
            raise ConfigError(f"unknown profile {profile_id!r}; known: {sorted(self.profiles)}") from None

    def experiment(self, experiment_id: str) -> ExperimentSlot:
        try:
            return self.experiments[experiment_id]
        except KeyError:
            raise ConfigError(f"unknown experiment {experiment_id!r}; known: {sorted(self.experiments)}") from None

    def experiment_for_dataset(self, dataset_id: str) -> Optional[ExperimentSlot]:
        for slot in self.experiments.values():
            if slot.dataset == dataset_id:
                return slot
        return None

    def datasets_by_role(self, role: str) -> list[DatasetConfig]:
        return [ds for ds in self.datasets.values() if ds.role == role]

    @property
    def config_digest(self) -> str:
        """SHA-256 over every configuration file's digest (order-independent, path-sensitive)."""
        return hashlib.sha256(canonical_json(dict(self.file_digests)).encode("utf-8")).hexdigest()


def _cross_validate(
    datasets: Mapping[str, DatasetConfig],
    models: Mapping[str, ModelConfig],
    profiles: Mapping[str, ProfileConfig],
    experiments: Mapping[str, ExperimentSlot],
    collection: CollectionTargets,
) -> list[str]:
    from ..data.adapters import ADAPTERS  # local import: data.adapters -> contracts -> config would be circular

    errors: list[str] = []

    # Dataset ids and aliases must be globally unique.
    seen: dict[str, str] = {}
    for ds in datasets.values():
        for key in ds.lookup_keys:
            if key in seen and seen[key] != ds.id:
                errors.append(f"dataset key {key!r} is used by both {seen[key]!r} and {ds.id!r}")
            seen[key] = ds.id
        adapter = ADAPTERS.get(ds.adapter)
        if adapter is None:
            errors.append(f"dataset {ds.id!r}: unknown adapter {ds.adapter!r} (registered: {sorted(ADAPTERS)})")
        elif adapter.source_kind != ds.source.kind:
            errors.append(f"dataset {ds.id!r}: adapter {ds.adapter!r} expects a {adapter.source_kind} source")

    # Protected evaluation datasets: the locked list and the per-dataset flags must agree in both directions.
    locked = set(collection.protected_evaluation_datasets)
    flagged = {ds.id for ds in datasets.values() if ds.protected}
    for ds_id in sorted(locked - set(datasets)):
        errors.append(f"protected_evaluation_datasets lists unknown dataset {ds_id!r}")
    for ds_id in sorted((locked & set(datasets)) - flagged):
        errors.append(f"dataset {ds_id!r} is in the locked protected_evaluation_datasets list but is not protected "
                      "(demoting an evaluation set requires a recorded decision and editing collection_targets.yaml)")
    for ds_id in sorted(flagged - locked):
        errors.append(f"dataset {ds_id!r} is protected but missing from protected_evaluation_datasets")

    # Profiles: the three modes exist and reference compatible models.
    missing_profiles = [p for p in REQUIRED_PROFILES if p not in profiles]
    if missing_profiles:
        errors.append(f"missing runtime profiles {missing_profiles}")
    for prof in profiles.values():
        subject = models.get(prof.subject_model)
        annotator = models.get(prof.annotator_model) if prof.annotator_model else None
        if subject is None:
            errors.append(f"profile {prof.id!r}: unknown subject_model {prof.subject_model!r}")
        if prof.annotator_model and annotator is None:
            errors.append(f"profile {prof.id!r}: unknown annotator_model {prof.annotator_model!r}")
        if prof.mode == "test":
            for m in (subject, annotator):
                if m is not None and m.is_research_weights:
                    errors.append(f"profile 'test' must not reference research model {m.id!r} (role {m.role})")
        else:
            if subject is not None and subject.role != "subject":
                errors.append(f"profile {prof.id!r}: subject_model {subject.id!r} has role {subject.role!r}")
            if annotator is not None and annotator.role != "annotator":
                errors.append(f"profile {prof.id!r}: annotator_model {annotator.id!r} has role {annotator.role!r}")
        if subject is not None and subject.architecture is not None:
            limit = subject.architecture.max_position_embeddings
            total = prof.resource_limits.max_new_tokens + (prof.resource_limits.max_prompt_tokens or 1)
            if limit is not None and total > limit:
                errors.append(f"profile {prof.id!r}: max_prompt_tokens + max_new_tokens = {total} exceeds the subject "
                              f"model's position limit {limit}")

    # Experiments: slot count, unique owners, datasets exist and are active discovery datasets.
    if len(experiments) != collection.num_discovery_experiments:
        errors.append(
            f"{len(experiments)} experiment slots configured, collection targets require "
            f"{collection.num_discovery_experiments}"
        )
    owners = [slot.owner for slot in experiments.values()]
    if len(owners) != len(set(owners)):
        errors.append("each experiment slot must have a distinct owner")
    assigned: dict[str, str] = {}
    for slot in experiments.values():
        for ds_id in [*slot.candidate_datasets, *([slot.dataset] if slot.dataset else [])]:
            ds = datasets.get(ds_id)
            if ds is None:
                errors.append(f"experiment {slot.id!r}: unknown dataset {ds_id!r}")
            elif ds.role != "discovery":
                errors.append(
                    f"experiment {slot.id!r}: dataset {ds_id!r} has role {ds.role!r}; experiments may only use "
                    "active discovery datasets"
                )
        if slot.dataset:
            if slot.dataset in assigned:
                errors.append(f"dataset {slot.dataset!r} is assigned to both {assigned[slot.dataset]!r} and {slot.id!r}")
            assigned[slot.dataset] = slot.id
    return errors
