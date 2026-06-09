import numpy as np

from datasets.h2_autoencoder import generate_h2_autoencoder_dataset


def _mock_hamiltonian_builder(bond_length, basis_name):
    del basis_name
    h = np.eye(16, dtype=complex)
    sector = [idx for idx in range(16) if int(idx).bit_count() == 2]
    for offset, idx in enumerate(sector):
        h[idx, idx] = float(bond_length) + 0.01 * offset
    return h, 4


def test_h2_dataset_split_validation_and_cache_round_trip(tmp_path):
    cache = tmp_path / "h2_mock.npz"
    dataset = generate_h2_autoencoder_dataset(
        bond_min=0.5,
        bond_max=1.1,
        n_geometries=8,
        n_train=2,
        cache_path=cache,
        hamiltonian_builder=_mock_hamiltonian_builder,
    )
    cached = generate_h2_autoencoder_dataset(
        bond_min=0.5,
        bond_max=1.1,
        n_geometries=8,
        n_train=2,
        cache_path=cache,
        hamiltonian_builder=_mock_hamiltonian_builder,
    )

    assert dataset.train_states.shape == (2, 16)
    assert dataset.validation_states.shape == (3, 16)
    assert dataset.test_states.shape == (3, 16)
    assert np.allclose(dataset.train_states, cached.train_states)
    assert np.allclose(dataset.validation_bond_lengths, cached.validation_bond_lengths)

    train = set(np.round(dataset.train_bond_lengths, 12))
    validation = set(np.round(dataset.validation_bond_lengths, 12))
    test = set(np.round(dataset.test_bond_lengths, 12))
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)

    sector = np.array([idx for idx in range(16) if int(idx).bit_count() == 2])
    mask = np.ones(16, dtype=bool)
    mask[sector] = False
    all_states = np.vstack([dataset.train_states, dataset.validation_states, dataset.test_states])
    assert np.allclose(np.linalg.norm(all_states, axis=1), 1.0)
    assert np.allclose(all_states[:, mask], 0.0, atol=1e-12)
    assert np.all(np.isfinite(np.r_[dataset.train_energies, dataset.validation_energies, dataset.test_energies]))


def test_h2_dataset_generation_is_deterministic_without_cache():
    kwargs = dict(
        bond_min=0.5,
        bond_max=1.0,
        n_geometries=6,
        n_train=2,
        hamiltonian_builder=_mock_hamiltonian_builder,
    )
    first = generate_h2_autoencoder_dataset(**kwargs)
    second = generate_h2_autoencoder_dataset(**kwargs)
    assert np.allclose(first.train_states, second.train_states)
    assert np.allclose(first.validation_bond_lengths, second.validation_bond_lengths)
    assert np.allclose(first.test_bond_lengths, second.test_bond_lengths)
