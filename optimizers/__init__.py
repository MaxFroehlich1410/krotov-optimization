"""Public optimizer exports for the paper QML benchmarks.

Contents
--------
- Classification optimizer entry points for Krotov variants and native L-BFGS-B.
- Krotov scaling strategy exports used by sweep configuration.
- Shared dispatcher import for experiment scripts.
"""

from .krotov import (
    AdaptiveClipScaling,
    AdaptiveSmoothScaling,
    GroupwiseAdaptiveScaling,
    GroupwiseScaling,
    KrotovScalingStrategy,
    LayerwiseScaling,
    NoScaling,
    build_scaling_strategy,
    get_gate_metadata,
    train_krotov_batch,
    train_krotov_hybrid,
    train_krotov_minibatch,
    train_krotov_online,
)
from .lbfgs import train_lbfgs
from .runner import run_optimizer

__all__ = [
    "AdaptiveClipScaling",
    "AdaptiveSmoothScaling",
    "GroupwiseAdaptiveScaling",
    "GroupwiseScaling",
    "KrotovScalingStrategy",
    "LayerwiseScaling",
    "NoScaling",
    "build_scaling_strategy",
    "get_gate_metadata",
    "run_optimizer",
    "train_krotov_batch",
    "train_krotov_hybrid",
    "train_krotov_minibatch",
    "train_krotov_online",
    "train_lbfgs",
]
