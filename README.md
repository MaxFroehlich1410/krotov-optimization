# krotov-optimization

This repository contains the reproduction code for the paper
**"Hybrid Krotov gradient descent Optimization for Quantum Machine Learning"**.
It is intentionally scoped to the experiments and implementations used in the
paper: the Hybrid Krotov optimizer, the two quantum machine learning
benchmarks, the tuned optimizer baselines, and the two final plot PDFs used as
Figures 1 and 2.

The repository does not contain manuscript LaTeX source, compiled manuscript
PDFs, or earlier paper drafts. The only paper artifacts kept in git are:

- `paper_figures/parity_loss_vs_iteration_log.pdf`
- `paper_figures/perez_salinas_loss_vs_iteration_log.pdf`

## Paper Mapping

The code is organized around the numerical experiments in the paper.

- **Section "From continuous-time Krotov to gate-local QML updates"**:
  implemented by the native gate-local state-vector optimizer code in
  `optimizers/_classification_impl.py`, with public wrappers in
  `optimizers/krotov.py`, `optimizers/lbfgs.py`, and `optimizers/runner.py`.
- **Section "Leakage-safe parity benchmark" / Figure 1**:
  implemented by `datasets/parity.py`,
  `qml_models/variants/parity_rot_classifier.py`, and
  `experiments/parity_optimizer_sweeps/`.
- **Section "Pérez-Salinas data re-uploading benchmark" / Figure 2**:
  implemented by `datasets/perez_salinas.py`,
  `qml_models/variants/perez_salinas_reuploading.py`,
  `qml_models/variants/pennylane_perez_salinas_reuploading.py`, and
  `experiments/two_moons_perez_salinas_optimizer_sweeps/`.
- **Optimizer comparisons**:
  native Hybrid Krotov and native L-BFGS-B live in `optimizers/`; PennyLane
  baselines are run directly inside the experiment scripts.

## Repository Layout

- `datasets/`: deterministic data generation for the parity truth table and
  Pérez-Salinas `crown` problem.
- `qml_models/`: shared state-vector utilities, loss functions, and the native
  and PennyLane model definitions used by the two benchmarks.
- `optimizers/`: native Hybrid Krotov variants and native L-BFGS-B for the
  paper models.
- `experiments/paper_config.py`: shared sweep defaults, including the paper
  seed set `0 1 2`.
- `experiments/parity_optimizer_sweeps/`: Figure 1 sweep, native L-BFGS-B run,
  and merge script.
- `experiments/two_moons_perez_salinas_optimizer_sweeps/`: Figure 2 sweep and
  plotting script. The directory name is historical; the experiment is the
  Pérez-Salinas `crown` benchmark from the paper.
- `paper_figures/`: final plot PDFs included in the manuscript.
- `PUBLICATION_TODO.md`: cleanup checklist used to prepare this paper
  repository.

Generated experiment outputs are written under each experiment's `results/`
directory and are ignored by git.

## Install

Use a fresh Python environment and install the pinned dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The experiment scripts create a local matplotlib cache directory when needed.

## Reproduce Figure 1: Parity

Run the four parity sweep shards:

```bash
python3 -m experiments.parity_optimizer_sweeps.run --num-shards 4 --shard-index 0 --run-name parity_sweep_shard0
python3 -m experiments.parity_optimizer_sweeps.run --num-shards 4 --shard-index 1 --run-name parity_sweep_shard1
python3 -m experiments.parity_optimizer_sweeps.run --num-shards 4 --shard-index 2 --run-name parity_sweep_shard2
python3 -m experiments.parity_optimizer_sweeps.run --num-shards 4 --shard-index 3 --run-name parity_sweep_shard3
```

Run the native L-BFGS-B parity sweep:

```bash
python3 -m experiments.parity_optimizer_sweeps.run_native_lbfgs --run-name native_lbfgs_parity
```

Merge the five generated result directories:

```bash
python3 -m experiments.parity_optimizer_sweeps.merge_results \
  --inputs experiments/parity_optimizer_sweeps/results/<parity_shard0> \
           experiments/parity_optimizer_sweeps/results/<parity_shard1> \
           experiments/parity_optimizer_sweeps/results/<parity_shard2> \
           experiments/parity_optimizer_sweeps/results/<parity_shard3> \
           experiments/parity_optimizer_sweeps/results/<native_lbfgs>
```

The merge output contains `best_candidates_loss_vs_iteration_log.pdf`, which
corresponds to `paper_figures/parity_loss_vs_iteration_log.pdf`.

## Reproduce Figure 2: Pérez-Salinas

Run the four Pérez-Salinas sweep shards:

```bash
python3 -m experiments.two_moons_perez_salinas_optimizer_sweeps.run --num-shards 4 --shard-index 0 --run-name perez_sweep_shard0
python3 -m experiments.two_moons_perez_salinas_optimizer_sweeps.run --num-shards 4 --shard-index 1 --run-name perez_sweep_shard1
python3 -m experiments.two_moons_perez_salinas_optimizer_sweeps.run --num-shards 4 --shard-index 2 --run-name perez_sweep_shard2
python3 -m experiments.two_moons_perez_salinas_optimizer_sweeps.run --num-shards 4 --shard-index 3 --run-name perez_sweep_shard3
```

Each optimizer family, including native L-BFGS-B, uses the default seed set
`0 1 2`.

Regenerate the plot from the four generated `raw_results.json` files:

```bash
python3 -m experiments.two_moons_perez_salinas_optimizer_sweeps.plot_results \
  --inputs experiments/two_moons_perez_salinas_optimizer_sweeps/results/<perez_shard0>/raw_results.json \
           experiments/two_moons_perez_salinas_optimizer_sweeps/results/<perez_shard1>/raw_results.json \
           experiments/two_moons_perez_salinas_optimizer_sweeps/results/<perez_shard2>/raw_results.json \
           experiments/two_moons_perez_salinas_optimizer_sweeps/results/<perez_shard3>/raw_results.json \
  --output-dir experiments/two_moons_perez_salinas_optimizer_sweeps/results/merged_summary
```

The plotting output contains `best_candidates_loss_vs_iteration_log.pdf`, which
corresponds to `paper_figures/perez_salinas_loss_vs_iteration_log.pdf`.

## Optimizer Notes

Hybrid Krotov has an online phase followed by a batch phase. The unscaled batch
phase matches the exact full-batch gradient direction from the paper theory.
Optional Krotov scaling modes in `optimizers/_krotov_scaling.py` are heuristic
preconditioners and are not part of the exact-gradient theorem.

QNG is excluded from the final Pérez-Salinas sweep because it is too slow for
this model in the full-metric setting and the four-wire PennyLane reference is
not compatible with the required auxiliary-wire construction.

Rotosolve is included in the parity benchmark. It is omitted for the
Pérez-Salinas benchmark because the sample-dependent data re-uploading
frequencies do not give reliable exact frequency metadata for a faithful
Rotosolve baseline.

## Runtime

The parity sweep is small and can be run on a laptop. The Pérez-Salinas sweep
is substantially heavier because it uses an entangling four-qubit, eight-layer
model and many PennyLane optimizer evaluations; expect multi-hour runtime on a
typical workstation, depending on hardware and parallelism.
