"""Shared configuration object for paper experiment runners.

Contents
--------
- Minimal ``RunnerConfig`` dataclass consumed by the optimizer dispatcher.
- Defaults for Krotov, L-BFGS-B, early stopping, and output paths.
- Compatibility fields retained from the larger pre-publication runner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class RunnerConfig:
    n_samples: int = 600
    test_fraction: float = 0.3
    model_architecture: str = "perez_salinas"
    n_qubits: int = 4
    n_layers: int = 8
    observable: str = "Z0"

    max_iterations: int = 20

    lbfgs_maxiter: int = 20
    lbfgs_maxcor: int = 20
    lbfgs_gtol: float = 1e-7

    early_stopping_enabled: bool = False
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    early_stopping_warmup: int = 0

    krotov_step_size: float = 0.3
    krotov_lr_schedule: str = "constant"
    krotov_decay: float = 0.05
    krotov_batch_size: Optional[int] = None
    krotov_online_step_size: float = 0.3
    krotov_online_schedule: str = "constant"
    krotov_online_decay: float = 0.05
    krotov_batch_step_size: float = 1.0
    krotov_batch_schedule: str = "constant"
    krotov_batch_decay: float = 0.05

    hybrid_switch_iteration: int = 10
    hybrid_online_step_size: float = 0.3
    hybrid_batch_step_size: float = 1.0
    hybrid_online_schedule: str = "constant"
    hybrid_batch_schedule: str = "constant"
    hybrid_online_decay: float = 0.05
    hybrid_batch_decay: float = 0.05
    hybrid_scaling_mode: str = "none"
    hybrid_scaling_apply_phase: str = "both"
    hybrid_scaling_config: Optional[dict] = None

    optimizers: list[str] = field(default_factory=lambda: ["krotov_hybrid"])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    results_dir: str = "results"
    plots_dir: str = "plots"
