"""L-BFGS-B optimizer wrapper for classification benchmarks.

Contents
--------
- Public import of the shared SciPy L-BFGS-B training implementation.
- Keeps optimizer import paths stable for experiment runners.
"""

from ._classification_impl import train_lbfgs

__all__ = ["train_lbfgs"]
