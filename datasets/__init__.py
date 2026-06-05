"""Dataset exports for the paper reproduction code.

Contents
--------
- Parity truth-table split helpers for Figure 1.
- Perez-Salinas synthetic dataset helpers for Figure 2.
- Public imports used by experiment runners.
"""

from .parity import generate_parity_4bit, generate_parity_4bit_unique_split
from .perez_salinas import (
    PROBLEM_DEFAULT_SAMPLES,
    available_perez_salinas_problems,
    generate_perez_salinas_dataset,
    perez_salinas_4q8l_preset,
    perez_salinas_benchmark_preset,
    perez_salinas_problem_num_classes,
)

__all__ = [
    "PROBLEM_DEFAULT_SAMPLES",
    "available_perez_salinas_problems",
    "generate_parity_4bit",
    "generate_parity_4bit_unique_split",
    "generate_perez_salinas_dataset",
    "perez_salinas_4q8l_preset",
    "perez_salinas_benchmark_preset",
    "perez_salinas_problem_num_classes",
]
