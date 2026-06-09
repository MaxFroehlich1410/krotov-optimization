import numpy as np

from datasets.h2_autoencoder import generate_h2_autoencoder_dataset
from experiments.h2_autoencoder_optimizer_sweeps.run import _run_single, summarize_results


class _Args:
    n_layers = 4


def _mock_hamiltonian_builder(bond_length, basis_name):
    del basis_name
    hamiltonian = np.eye(16, dtype=complex)
    sector = [idx for idx in range(16) if int(idx).bit_count() == 2]
    for offset, idx in enumerate(sector):
        hamiltonian[idx, idx] = float(bond_length) + 0.01 * offset
    return hamiltonian, 4


def test_no_encoder_baseline_is_serialized_like_sweep_result():
    dataset = generate_h2_autoencoder_dataset(
        bond_min=0.5,
        bond_max=1.1,
        n_geometries=8,
        n_train=2,
        hamiltonian_builder=_mock_hamiltonian_builder,
    )
    row = _run_single(
        {"optimizer": "baseline_no_encoder", "hp": {}, "seed": 0},
        _Args(),
        dataset,
    )

    assert row["baseline"] is True
    assert row["n_layers"] == 0
    assert row["hp_key"] == ""
    assert row["trace"]["phase"] == ["no_encoder"]
    assert row["trace"]["cost_units"] == [0.0]
    assert 0.0 <= row["final_test_reconstruction_fidelity"] <= 1.0

    summary = summarize_results([row], ["baseline_no_encoder"])
    best = summary["baseline_no_encoder"]["best"]
    assert best["cost_units_final_mean"] == 0.0
    assert best["test_decoded_energy_error_mean"] == row["mean_test_decoded_energy_error"]
