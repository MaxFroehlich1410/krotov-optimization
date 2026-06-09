# H2 Quantum Autoencoder Optimizer Sweeps

This package runs a Romero-style unsupervised quantum-autoencoder benchmark for
four-qubit H2 ground states.  The encoder keeps qubits `[0, 1]` as latent qubits
and drives trash qubits `[2, 3]` toward `|00>`.

The original experiment used STO-6G.  This repository uses a reproducible
STO-3G adaptation supported by the existing PennyLane differentiable
Hartree-Fock setup, so this is not a bit-for-bit reproduction.
The sweep includes explicit no-encoder, zero-parameter, random-initialization,
and one-layer zero-parameter baselines so optimizer runs can be judged against
the structure already present in the STO-3G data.

Citation: Jonathan Romero, Jonathan P. Olson, and Alan Aspuru-Guzik,
"Quantum autoencoders for efficient compression of quantum data," Quantum
Science and Technology 2, 045001 (2017), arXiv:1612.02806.

Quick smoke run:

```bash
python3 -m experiments.h2_autoencoder_optimizer_sweeps.run \
  --quick \
  --optimizers baseline_no_encoder baseline_zero_params baseline_random_init baseline_n_layers1_zero \
               krotov_online krotov_batch krotov_hybrid samplewise_sgd lbfgs_native pennylane_adam \
  --seeds 0 \
  --run-name h2_qae_smoke
```

Full sharded run:

```bash
python3 -m experiments.h2_autoencoder_optimizer_sweeps.run --num-shards 4 --shard-index 0 --run-name h2_qae_shard0
python3 -m experiments.h2_autoencoder_optimizer_sweeps.run --num-shards 4 --shard-index 1 --run-name h2_qae_shard1
python3 -m experiments.h2_autoencoder_optimizer_sweeps.run --num-shards 4 --shard-index 2 --run-name h2_qae_shard2
python3 -m experiments.h2_autoencoder_optimizer_sweeps.run --num-shards 4 --shard-index 3 --run-name h2_qae_shard3
```

Merge and plot:

```bash
python3 -m experiments.h2_autoencoder_optimizer_sweeps.plot_results \
  --inputs experiments/h2_autoencoder_optimizer_sweeps/results/<shard0>/raw_results.json \
           experiments/h2_autoencoder_optimizer_sweeps/results/<shard1>/raw_results.json \
           experiments/h2_autoencoder_optimizer_sweeps/results/<shard2>/raw_results.json \
           experiments/h2_autoencoder_optimizer_sweeps/results/<shard3>/raw_results.json \
  --output-dir experiments/h2_autoencoder_optimizer_sweeps/results/merged_summary
```

The plotting output includes:

- `best_candidates_train_loss_vs_iteration_log.pdf`
- `best_candidates_test_trash_infidelity_vs_iteration_log.pdf`
- `best_candidates_test_reconstruction_infidelity_vs_iteration_log.pdf`
- `best_candidates_train_loss_vs_wall_time_log.pdf`
- `best_candidates_native_loss_vs_cost_units_log.pdf`
- `best_candidates_native_test_trash_infidelity_vs_cost_units_log.pdf`
- `best_candidates_native_test_reconstruction_infidelity_vs_cost_units_log.pdf`
