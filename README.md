# Hybrid Krotov QML Paper Reproduction

This repository contains the code needed to reproduce the numerical
experiments used in the Hybrid Krotov paper:

- leakage-safe four-bit parity optimizer sweep
- Perez-Salinas data re-uploading `crown` optimizer sweep

The repository intentionally does not contain the manuscript LaTeX source or
paper draft PDFs. The only paper artifacts kept here are the two final plot
PDFs in `paper_figures/`:

- `parity_loss_vs_iteration_log.pdf`
- `perez_salinas_loss_vs_iteration_log.pdf`

## Install

Use a fresh Python environment and install the pinned dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The experiment scripts create their own local matplotlib cache directory when
needed.

## Repository Layout

- `datasets/`: parity and Perez-Salinas synthetic data generators.
- `qml_models/`: native state-vector and PennyLane model implementations for
  the two paper benchmarks.
- `optimizers/`: native Hybrid Krotov and L-BFGS-B classification optimizer
  implementations.
- `experiments/parity_optimizer_sweeps/`: parity benchmark sweep and merge
  tools.
- `experiments/two_moons_perez_salinas_optimizer_sweeps/`: Perez-Salinas
  benchmark sweep and plotting tools.
- `paper_figures/`: final plot PDFs used by the paper.

Generated results are written under each experiment's `results/` directory and
are ignored by git.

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

## Reproduce Figure 2: Perez-Salinas

Run the four Perez-Salinas sweep shards:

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

QNG is excluded from the final Perez-Salinas sweep because it is too slow for
this model in the full-metric setting and the four-wire PennyLane reference is
not compatible with the required auxiliary-wire construction.

Rotosolve is included in the parity benchmark. It is omitted for the
Perez-Salinas benchmark because the sample-dependent data re-uploading
frequencies do not give reliable exact frequency metadata for a faithful
Rotosolve baseline.

## Runtime

The parity sweep is small and can be run on a laptop. The Perez-Salinas sweep
is substantially heavier because it uses an entangling four-qubit, eight-layer
model and many PennyLane optimizer evaluations; expect multi-hour runtime on a
typical workstation, depending on hardware and parallelism.
