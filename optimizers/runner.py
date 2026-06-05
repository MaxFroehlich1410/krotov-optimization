"""Shared optimizer dispatcher for paper classification benchmarks.

Contents
--------
- Public ``run_optimizer`` import used by experiment runners.
- Stable compatibility layer around the private classification implementation.
"""

from __future__ import annotations

from ._classification_impl import run_optimizer as run_optimizer

__all__ = ["run_optimizer"]
