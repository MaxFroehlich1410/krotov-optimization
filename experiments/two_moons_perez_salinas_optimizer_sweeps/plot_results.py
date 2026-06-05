#!/usr/bin/env python3
"""Plot Perez-Salinas optimizer candidates from sweep raw results.

Contents
--------
- Loads one or more sharded ``raw_results.json`` files.
- Selects the best hyperparameter configuration per optimizer family.
- Writes Figure 2-style linear and log-scale training-loss plots.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
MPLCONFIGDIR = os.path.join(REPO_ROOT, ".mplconfig")

os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)
os.makedirs(MPLCONFIGDIR, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.two_moons_perez_salinas_optimizer_sweeps.run import (
    OPTIMIZER_LABELS,
    OPTIMIZER_ORDER,
)


OPTIMIZER_COLORS = {
    "lbfgs_native": "#111827",
    "krotov_hybrid": "#b91c1c",
    "pennylane_adagrad": "#1d4ed8",
    "pennylane_rmsprop": "#0f766e",
    "pennylane_adam": "#2563eb",
    "pennylane_momentum": "#7c3aed",
    "pennylane_nesterov": "#a21caf",
    "pennylane_gradient_descent": "#475569",
    "pennylane_spsa": "#b45309",
}


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _parse_args():
    """Parse command-line arguments for this script.

    arg:
    - None.

    out:
    - Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more raw_results.json files from completed sweep shards.",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _load_rows(paths):
    """Load raw result rows from one or more JSON files.

    arg:
    - ``paths``: input value for this function.

    out:
    - Computed value.
    """
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            rows.extend(json.load(handle))
    return rows


def _best_hp_key_per_optimizer(rows):
    """Select the best hyperparameter key for each optimizer family.

    arg:
    - ``rows``: result row collection.

    out:
    - Computed value.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["optimizer"]][row["hp_key"]].append(row)

    best = {}
    for optimizer, hp_groups in grouped.items():
        best_hp_key = None
        best_score = None
        for hp_key, runs in hp_groups.items():
            score = (
                -np.mean([run["final_test_acc"] for run in runs]),
                np.mean([run["final_loss"] for run in runs]),
                np.mean([run["wall_time_total"] for run in runs]),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_hp_key = hp_key
        best[optimizer] = best_hp_key
    return best


def _initial_loss_by_seed(rows):
    """Map each seed to its available initial loss value.

    arg:
    - ``rows``: result row collection.

    out:
    - Computed value.
    """
    mapping = {}
    for row in rows:
        if row["optimizer"] != "krotov_hybrid":
            continue
        steps = list(np.asarray(row["trace"]["step"], dtype=float))
        losses = list(np.asarray(row["trace"]["loss"], dtype=float))
        if steps and steps[0] == 0.0:
            mapping[int(row["seed"])] = float(losses[0])
    return mapping


def _prepend_initial_point_if_missing(row, initial_loss_map):
    """Add an initial loss point to a trace when it is absent.

    arg:
    - ``row``: input value for this function.
    - ``initial_loss_map``: input value for this function.

    out:
    - Computed value.
    """
    steps = list(np.asarray(row["trace"]["step"], dtype=float))
    losses = list(np.asarray(row["trace"]["loss"], dtype=float))
    if steps and steps[0] == 0.0:
        return row

    initial_loss = initial_loss_map.get(int(row["seed"]))
    if initial_loss is None:
        return row

    updated = dict(row)
    updated_trace = dict(row["trace"])
    updated_trace["step"] = [0.0] + steps
    updated_trace["loss"] = [float(initial_loss)] + losses
    updated["trace"] = updated_trace
    return updated


def _interpolate_traces(x_traces, y_traces, n_points=250):
    """Interpolate multiple traces onto a common x-grid.

    arg:
    - ``x_traces``: input value for this function.
    - ``y_traces``: input value for this function.
    - ``n_points``: input value for this function.

    out:
    - Computed value.
    """
    x_min = max(trace[0] for trace in x_traces)
    x_max = min(trace[-1] for trace in x_traces)
    if x_max <= x_min:
        return np.asarray(x_traces[0], dtype=float), np.asarray(y_traces, dtype=float)
    x_grid = np.linspace(x_min, x_max, n_points)
    y_interp = np.array([np.interp(x_grid, tx, ty) for tx, ty in zip(x_traces, y_traces)])
    return x_grid, y_interp


def _positive_floor(values):
    """Return a positive plotting floor for log-scale axes.

    arg:
    - ``values``: numeric values.

    out:
    - Computed value.
    """
    arr = np.asarray(values, dtype=float)
    positive = arr[arr > 0.0]
    if positive.size == 0:
        return 1e-12
    return max(float(np.min(positive)) * 0.5, 1e-12)


def _plot_mean_band(ax, x_grid, y_interp, optimizer_name, log_y=False):
    """Plot the mean trace and one-standard-deviation band.

    arg:
    - ``ax``: Matplotlib axes object.
    - ``x_grid``: input value for this function.
    - ``y_interp``: input value for this function.
    - ``optimizer_name``: optimizer identifier.
    - ``log_y``: input value for this function.

    out:
    - Computed value.
    """
    mean = np.mean(y_interp, axis=0)
    std = np.std(y_interp, axis=0)
    if log_y:
        floor = _positive_floor(y_interp)
        y_line = np.maximum(mean, floor)
        y_low = np.maximum(mean - std, floor)
        y_high = np.maximum(mean + std, floor)
    else:
        y_line = mean
        y_low = mean - std
        y_high = mean + std

    ax.plot(
        x_grid,
        y_line,
        color=OPTIMIZER_COLORS.get(optimizer_name, "#334155"),
        lw=2.2,
        label=OPTIMIZER_LABELS[optimizer_name].replace("PennyLane ", ""),
    )
    ax.fill_between(
        x_grid,
        y_low,
        y_high,
        color=OPTIMIZER_COLORS.get(optimizer_name, "#334155"),
        alpha=0.16,
    )


def _plot_candidates(rows, best_hp, output_dir, log_y=False):
    """Plot selected optimizer candidates to disk.

    arg:
    - ``rows``: result row collection.
    - ``best_hp``: input value for this function.
    - ``output_dir``: directory for generated outputs.
    - ``log_y``: input value for this function.

    out:
    - Computed value.
    """
    initial_loss_map = _initial_loss_by_seed(rows)
    fig, ax = plt.subplots(figsize=(6.55, 4.05))

    for optimizer_name in OPTIMIZER_ORDER:
        hp_key = best_hp.get(optimizer_name)
        if hp_key is None:
            continue
        runs = [
            row
            for row in rows
            if row["optimizer"] == optimizer_name and row["hp_key"] == hp_key
        ]
        runs = [_prepend_initial_point_if_missing(run, initial_loss_map) for run in runs]
        xs = [np.asarray(run["trace"]["step"], dtype=float) for run in runs if run["trace"]["step"]]
        ys = [np.asarray(run["trace"]["loss"], dtype=float) for run in runs if run["trace"]["loss"]]
        if not xs:
            continue
        x_grid, y_interp = _interpolate_traces(xs, ys)
        _plot_mean_band(ax, x_grid, y_interp, optimizer_name, log_y=log_y)

    ax.set_xlabel(r"Iteration $k$")
    ax.set_ylabel(r"Training loss $\mathcal{L}_{\mathrm{WF}}(\theta_k)$")
    ax.set_title(
        r"Perez--Salinas benchmark: log-scale training loss"
        if log_y
        else r"Perez--Salinas benchmark: training loss"
    )
    if log_y:
        ax.set_yscale("log")
        ax.minorticks_on()
    ax.grid(True, which="major", color="#d4d4d8", lw=0.55, alpha=0.75)
    if log_y:
        ax.grid(True, which="minor", color="#e5e7eb", lw=0.35, alpha=0.45)
    ax.legend(
        frameon=False,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        columnspacing=0.75,
        handlelength=1.45,
        handletextpad=0.35,
        fontsize=7.2,
    )
    fig.tight_layout(pad=0.7)

    suffix = "_log" if log_y else ""
    fig.savefig(os.path.join(output_dir, f"best_candidates_loss_vs_iteration{suffix}.pdf"))
    fig.savefig(os.path.join(output_dir, f"best_candidates_loss_vs_iteration{suffix}.png"), dpi=200)
    plt.close(fig)


def main():
    """Run the command-line entry point.

    arg:
    - None.

    out:
    - None.
    """
    args = _parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rows = _load_rows(args.inputs)
    best_hp = _best_hp_key_per_optimizer(rows)
    _plot_candidates(rows, best_hp, args.output_dir, log_y=False)
    _plot_candidates(rows, best_hp, args.output_dir, log_y=True)


if __name__ == "__main__":
    main()
