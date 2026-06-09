"""Benchmark model implementations for the paper experiments.

Contents
--------
- Native parity classifier for Figure 1.
- Native Perez-Salinas re-uploading classifier for Figure 2.
- PennyLane Perez model available by direct module import for baselines.
"""

from .parity_rot_classifier import ParityRotClassifierModel
from .perez_salinas_reuploading import PerezSalinasReuploadingModel
from .h2_quantum_autoencoder import H2QuantumAutoencoderModel

__all__ = [
    "H2QuantumAutoencoderModel",
    "ParityRotClassifierModel",
    "PerezSalinasReuploadingModel",
]
