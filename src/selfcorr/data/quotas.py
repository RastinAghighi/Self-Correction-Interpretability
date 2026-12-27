"""HISTORICAL collection-target arithmetic of the superseded slot architecture (D-004/D-005/D-006, superseded by
D-139/D-150 in M1; retired from the active registry in M2).

Kept unchanged for reproducibility and regression tests: the exact rational arithmetic guard is still a useful
pattern, but nothing in the active pipeline calls it. The historical targets
(configs/historical/slot_architecture/collection_targets.yaml) state class quotas, split ratios, an explicit
per-class split table and cross-experiment totals. This module recomputes everything from the class quotas and
ratios with exact rational arithmetic and rejects any disagreement, so a typo in one number cannot silently
change the design.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from ..config.historical import CollectionTargets
from ..config.schema import SPLITS
from ..errors import ConfigError


@dataclass(frozen=True)
class QuotaReport:
    per_experiment_total: int
    per_experiment_positive: int
    per_experiment_negative: int
    allocations: dict[str, dict[str, int]]
    split_totals: dict[str, int]
    aggregate: dict[str, int]


def ratio_fractions(ratios: Mapping[str, float]) -> dict[str, Fraction]:
    if set(ratios) != set(SPLITS):
        raise ConfigError(f"split ratios must define exactly {list(SPLITS)}, got {sorted(ratios)}")
    fractions = {split: Fraction(str(ratios[split])) for split in SPLITS}
    if any(value <= 0 for value in fractions.values()):
        raise ConfigError(f"split ratios must be positive, got {dict(ratios)}")
    total = sum(fractions.values(), Fraction(0))
    if total != 1:
        raise ConfigError(f"split ratios must sum to exactly 1, got {float(total)} ({dict(ratios)})")
    return fractions


def compute_allocations(class_targets: Mapping[str, int], ratios: Mapping[str, float]) -> dict[str, dict[str, int]]:
    fractions = ratio_fractions(ratios)
    allocations: dict[str, dict[str, int]] = {}
    for cls, target in class_targets.items():
        row: dict[str, int] = {}
        for split, fraction in fractions.items():
            value = target * fraction
            if value.denominator != 1:
                raise ConfigError(
                    f"{cls}: {target} x {split} ratio {fraction} = {float(value)} is not a whole number of traces"
                )
            row[split] = int(value)
        allocations[cls] = row
    return allocations


def validate_collection_targets(targets: CollectionTargets, num_layers: int) -> QuotaReport:
    """Recompute allocations and aggregates; raise ConfigError listing every mismatch."""
    if num_layers <= 0:
        raise ConfigError("num_layers must be positive")
    errors: list[str] = []
    allocations = compute_allocations(targets.class_targets, targets.split_ratios)

    declared = {cls: dict(row) for cls, row in targets.split_allocations.items()}
    if set(declared) != set(allocations):
        errors.append(f"split_allocations classes {sorted(declared)} != class_targets classes {sorted(allocations)}")
    for cls, expected_row in allocations.items():
        row = declared.get(cls)
        if row is not None and row != expected_row:
            errors.append(f"split_allocations.{cls} = {row}, but targets x ratios = {expected_row}")
        if sum(expected_row.values()) != targets.class_targets[cls]:  # pragma: no cover - guaranteed by sum(ratios)==1
            errors.append(f"{cls}: split allocation does not sum to the class target")

    unknown_positive = sorted(set(targets.positive_classes) - set(targets.class_targets))
    if unknown_positive:
        errors.append(f"positive_classes {unknown_positive} have no class target")

    per_total = sum(targets.class_targets.values())
    per_positive = sum(targets.class_targets[c] for c in targets.positive_classes if c in targets.class_targets)
    per_negative = per_total - per_positive
    n = targets.num_discovery_experiments
    split_totals = {split: sum(row[split] for row in allocations.values()) for split in SPLITS}
    aggregate = {
        "candidate_questions": n * targets.initial_candidate_pool,
        "positive_traces": n * per_positive,
        "negative_traces": n * per_negative,
        "labelled_traces": n * per_total,
        **{f"{split}_traces": n * split_totals[split] for split in SPLITS},
        "layer_classifiers_per_extraction_position": n * num_layers,
    }
    sizes = targets.learning_curve_train_sizes
    if sizes != sorted(set(sizes)):
        errors.append(f"learning_curve_train_sizes {sizes} must be strictly increasing")
    if sizes and sizes[-1] > split_totals["train"]:
        errors.append(
            f"learning_curve_train_sizes max {sizes[-1]} exceeds the per-experiment train split {split_totals['train']}"
        )
    for key, value in targets.expected_aggregate.model_dump().items():
        if aggregate[key] != value:
            errors.append(f"expected_aggregate.{key} = {value}, but the targets imply {aggregate[key]}")

    if errors:
        raise ConfigError("collection targets are inconsistent: " + "; ".join(errors))
    return QuotaReport(
        per_experiment_total=per_total,
        per_experiment_positive=per_positive,
        per_experiment_negative=per_negative,
        allocations=allocations,
        split_totals=split_totals,
        aggregate=aggregate,
    )
