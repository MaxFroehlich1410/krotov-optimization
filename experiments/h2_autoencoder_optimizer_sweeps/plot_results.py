#!/usr/bin/env python3
"""Merge and plot H2 quantum-autoencoder sweep results."""

from __future__ import annotations

import argparse
import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
MPLCONFIGDIR = os.path.join(REPO_ROOT, ".mplconfig")
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)
os.makedirs(MPLCONFIGDIR, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.h2_autoencoder_optimizer_sweeps.run import OPTIMIZER_LABELS, OPTIMIZER_ORDER, summarize_results


COLORS = {
    "baseline_no_encoder": "#16a34a",
    "baseline_zero_params": "#94a3b8",
    "baseline_random_init": "#64748b",
    "baseline_n_layers1_zero": "#65a30d",
    "lbfgs_native": "#111827",
    "krotov_online": "#dc2626",
    "krotov_batch": "#f97316",
    "krotov_hybrid": "#7f1d1d",
    "samplewise_sgd": "#475569",
    "pennylane_adam": "#2563eb",
    "pennylane_adagrad": "#1d4ed8",
    "pennylane_gradient_descent": "#64748b",
    "pennylane_momentum": "#7c3aed",
    "pennylane_nesterov": "#a21caf",
    "pennylane_rmsprop": "#0f766e",
    "pennylane_spsa": "#b45309",
}
PLOT_FLOOR = 1e-12


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _load_rows(paths):
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            rows.extend(json.load(handle))
    return rows


def _best_hp_key_per_optimizer(rows):
    optimizers = [name for name in OPTIMIZER_ORDER if any(row["optimizer"] == name for row in rows)]
    summaries = summarize_results(rows, optimizers)
    return {
        name: summaries[name]["best"]["hp_key"]
        for name in optimizers
        if summaries[name]["best"] is not None
    }


def _interpolate(xs, ys, n_points=250):
    if len(xs) == 1:
        return xs[0], np.asarray([ys[0]], dtype=float)
    x_min = max(float(x[0]) for x in xs)
    x_max = min(float(x[-1]) for x in xs)
    if x_max <= x_min:
        return xs[0], np.asarray(ys, dtype=float)
    grid = np.linspace(x_min, x_max, n_points)
    interp = np.asarray([np.interp(grid, x, y) for x, y in zip(xs, ys)], dtype=float)
    return grid, interp


def _plot_mean_band(ax, x, y, optimizer):
    mean = np.mean(y, axis=0)
    std = np.std(y, axis=0)
    line = np.maximum(mean, PLOT_FLOOR)
    low = np.maximum(mean - std, PLOT_FLOOR)
    high = np.maximum(mean + std, PLOT_FLOOR)
    ax.plot(x, line, color=COLORS.get(optimizer, "#334155"), lw=2.0, label=OPTIMIZER_LABELS[optimizer].replace("PennyLane ", "PL "))
    ax.fill_between(x, low, high, color=COLORS.get(optimizer, "#334155"), alpha=0.16)


def _plot(rows, best_hp, output_dir, x_field, y_field, filename, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for optimizer in OPTIMIZER_ORDER:
        hp_key = best_hp.get(optimizer)
        if hp_key is None:
            continue
        runs = [row for row in rows if row["optimizer"] == optimizer and row["hp_key"] == hp_key]
        xs = [np.asarray(run["trace"][x_field], dtype=float) for run in runs if run["trace"].get(x_field)]
        if y_field == "test_trash_infidelity":
            ys = [1.0 - np.asarray(run["trace"]["test_trash_fidelity"], dtype=float) for run in runs]
        elif y_field == "test_reconstruction_infidelity":
            ys = [1.0 - np.asarray(run["trace"]["test_reconstruction_fidelity"], dtype=float) for run in runs]
        else:
            ys = [np.asarray(run["trace"][y_field], dtype=float) for run in runs if run["trace"].get(y_field)]
        if not xs or not ys:
            continue
        x_grid, y_interp = _interpolate(xs, ys)
        _plot_mean_band(ax, x_grid, y_interp, optimizer)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    ax.grid(True, which="major", color="#d4d4d8", lw=0.55, alpha=0.8)
    ax.grid(True, which="minor", color="#e5e7eb", lw=0.35, alpha=0.5)
    ax.legend(frameon=False, ncol=3, fontsize=7.2)
    fig.tight_layout(pad=0.7)
    fig.savefig(os.path.join(output_dir, f"{filename}.pdf"))
    fig.savefig(os.path.join(output_dir, f"{filename}.png"), dpi=200)
    plt.close(fig)


def main():
    args = _parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rows = _load_rows(args.inputs)
    best_hp = _best_hp_key_per_optimizer(rows)
    _plot(
        rows,
        best_hp,
        args.output_dir,
        "step",
        "loss",
        "best_candidates_train_loss_vs_iteration_log",
        "Iteration",
        "Training trash infidelity loss",
    )
    _plot(
        rows,
        best_hp,
        args.output_dir,
        "step",
        "test_trash_infidelity",
        "best_candidates_test_trash_infidelity_vs_iteration_log",
        "Iteration",
        "Test trash infidelity",
    )
    _plot(
        rows,
        best_hp,
        args.output_dir,
        "step",
        "test_reconstruction_infidelity",
        "best_candidates_test_reconstruction_infidelity_vs_iteration_log",
        "Iteration",
        "Test reconstruction infidelity",
    )
    _plot(
        rows,
        best_hp,
        args.output_dir,
        "wall_time",
        "loss",
        "best_candidates_train_loss_vs_wall_time_log",
        "Wall time (s)",
        "Training trash infidelity loss",
    )
    native_rows = [
        row
        for row in rows
        if row["optimizer"] in {"lbfgs_native", "krotov_online", "krotov_batch", "krotov_hybrid", "samplewise_sgd"}
    ]
    _plot(
        native_rows,
        best_hp,
        args.output_dir,
        "cost_units",
        "loss",
        "best_candidates_native_loss_vs_cost_units_log",
        "Cost units",
        "Training trash infidelity loss",
    )
    _plot(
        native_rows,
        best_hp,
        args.output_dir,
        "cost_units",
        "test_trash_infidelity",
        "best_candidates_native_test_trash_infidelity_vs_cost_units_log",
        "Cost units",
        "Test trash infidelity",
    )
    _plot(
        native_rows,
        best_hp,
        args.output_dir,
        "cost_units",
        "test_reconstruction_infidelity",
        "best_candidates_native_test_reconstruction_infidelity_vs_cost_units_log",
        "Cost units",
        "Test reconstruction infidelity",
    )
    with open(os.path.join(args.output_dir, "best_hyperparameters.json"), "w", encoding="utf-8") as handle:
        json.dump(best_hp, handle, indent=2)


if __name__ == "__main__":
    main()
