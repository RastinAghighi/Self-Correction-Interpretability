"""Configuration models, YAML loading and the cross-validated registry.

The retired slot-architecture models (``ExperimentSlot``, ``CollectionTargets``) are historical and live in
:mod:`selfcorr.config.historical` (M2, D-133); they are not exported here.
"""

from .registry import Registry
from .schema import DatasetConfig, ModelConfig, ProfileConfig, ProtectedEvaluationList

__all__ = ["DatasetConfig", "ModelConfig", "ProfileConfig", "ProtectedEvaluationList", "Registry"]
