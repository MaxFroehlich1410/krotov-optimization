"""Krotov optimizer wrappers and scaling exports.

Contents
--------
- Public imports for online, batch, minibatch, and hybrid Krotov training.
- Public imports for Krotov scaling strategy classes and factory helpers.
"""

from ._classification_impl import (
    train_krotov_batch,
    train_krotov_hybrid,
    train_krotov_minibatch,
    train_krotov_online,
)
from ._krotov_scaling import (
    AdaptiveClipScaling,
    AdaptiveSmoothScaling,
    GroupwiseAdaptiveScaling,
    GroupwiseScaling,
    KrotovScalingStrategy,
    LayerwiseScaling,
    NoScaling,
    SCALING_APPLY_PHASES,
    build_scaling_strategy,
    get_gate_metadata,
)
__all__ = [
    "AdaptiveClipScaling",
    "AdaptiveSmoothScaling",
    "GroupwiseAdaptiveScaling",
    "GroupwiseScaling",
    "KrotovScalingStrategy",
    "LayerwiseScaling",
    "NoScaling",
    "SCALING_APPLY_PHASES",
    "build_scaling_strategy",
    "get_gate_metadata",
    "train_krotov_online",
    "train_krotov_batch",
    "train_krotov_minibatch",
    "train_krotov_hybrid",
]
