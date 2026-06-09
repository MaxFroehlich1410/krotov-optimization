"""Romero-style H2 quantum-autoencoder dataset generation.

The original quantum-autoencoder paper used STO-6G.  This module deliberately
uses a reproducible STO-3G adaptation by default, matching the PennyLane setup
available in this repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class H2AutoencoderDataset:
    train_states: np.ndarray
    validation_states: np.ndarray
    test_states: np.ndarray
    train_bond_lengths: np.ndarray
    validation_bond_lengths: np.ndarray
    test_bond_lengths: np.ndarray
    train_energies: np.ndarray
    validation_energies: np.ndarray
    test_energies: np.ndarray
    train_hamiltonians: np.ndarray
    validation_hamiltonians: np.ndarray
    test_hamiltonians: np.ndarray
    metadata: dict


def _two_electron_indices(n_qubits: int = 4) -> np.ndarray:
    return np.asarray(
        [idx for idx in range(2**n_qubits) if int(idx).bit_count() == 2],
        dtype=int,
    )


def _fix_global_phase(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=complex).copy()
    pivot = int(np.argmax(np.abs(state)))
    if np.abs(state[pivot]) > 0.0:
        state *= np.exp(-1j * np.angle(state[pivot]))
    state[pivot] = np.real(state[pivot]) + 0.0j
    return state


def _validate_state(state: np.ndarray, energy: float, two_electron_indices: np.ndarray) -> None:
    if state.shape != (16,):
        raise ValueError(f"Expected four-qubit state shape (16,), got {state.shape}.")
    if not np.isclose(np.linalg.norm(state), 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("Generated H2 state is not normalized.")
    outside = np.ones(16, dtype=bool)
    outside[two_electron_indices] = False
    if np.linalg.norm(state[outside]) > 1e-10:
        raise ValueError("Generated H2 state has support outside the two-electron sector.")
    if not np.isfinite(float(energy)):
        raise ValueError("Generated H2 energy is not finite.")


def _default_hamiltonian_builder(
    bond_length: float,
    basis_name: str,
) -> tuple[np.ndarray, float]:
    import pennylane as qml

    symbols = ["H", "H"]
    coordinates = np.asarray(
        [
            [0.0, 0.0, -0.5 * float(bond_length)],
            [0.0, 0.0, 0.5 * float(bond_length)],
        ],
        dtype=float,
    )
    molecule = qml.qchem.Molecule(
        symbols,
        coordinates,
        charge=0,
        mult=1,
        basis_name=basis_name,
    )
    hamiltonian, n_qubits = qml.qchem.molecular_hamiltonian(
        molecule,
        method="dhf",
        mapping="jordan_wigner",
    )
    if int(n_qubits) != 4:
        raise ValueError(f"Expected four qubits for H2, got {n_qubits}.")
    matrix = np.asarray(qml.matrix(hamiltonian, wire_order=range(4)), dtype=complex)
    if matrix.shape != (16, 16):
        raise ValueError(f"Expected dense Hamiltonian shape (16, 16), got {matrix.shape}.")
    return matrix, float(n_qubits)


def _ground_state_in_two_electron_sector(hamiltonian: np.ndarray) -> tuple[np.ndarray, float]:
    sector = _two_electron_indices(4)
    restricted = np.asarray(hamiltonian, dtype=complex)[np.ix_(sector, sector)]
    energies, vectors = np.linalg.eigh(restricted)
    state = np.zeros(16, dtype=complex)
    state[sector] = vectors[:, int(np.argmin(energies))]
    state /= np.linalg.norm(state)
    state = _fix_global_phase(state)
    return state, float(np.min(energies))


def _split_indices(n_geometries: int, n_train: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_train <= 0 or n_train >= n_geometries:
        raise ValueError("n_train must be positive and smaller than n_geometries.")
    train_idx = np.rint(np.linspace(0, n_geometries - 1, n_train)).astype(int)
    train_idx = np.unique(train_idx)
    if len(train_idx) != n_train:
        raise ValueError("n_train does not produce unique evenly spaced geometries.")
    heldout = np.asarray([idx for idx in range(n_geometries) if idx not in set(train_idx)], dtype=int)
    validation_idx = heldout[::2]
    test_idx = heldout[1::2]
    return train_idx, validation_idx, test_idx


def _pack_dataset(
    states: np.ndarray,
    bond_lengths: np.ndarray,
    energies: np.ndarray,
    hamiltonians: np.ndarray,
    train_idx: np.ndarray,
    validation_idx: np.ndarray,
    test_idx: np.ndarray,
    metadata: dict,
) -> H2AutoencoderDataset:
    return H2AutoencoderDataset(
        train_states=states[train_idx],
        validation_states=states[validation_idx],
        test_states=states[test_idx],
        train_bond_lengths=bond_lengths[train_idx],
        validation_bond_lengths=bond_lengths[validation_idx],
        test_bond_lengths=bond_lengths[test_idx],
        train_energies=energies[train_idx],
        validation_energies=energies[validation_idx],
        test_energies=energies[test_idx],
        train_hamiltonians=hamiltonians[train_idx],
        validation_hamiltonians=hamiltonians[validation_idx],
        test_hamiltonians=hamiltonians[test_idx],
        metadata=dict(metadata),
    )


def _cache_payload(dataset: H2AutoencoderDataset) -> dict:
    return {
        "train_states": dataset.train_states,
        "validation_states": dataset.validation_states,
        "test_states": dataset.test_states,
        "train_bond_lengths": dataset.train_bond_lengths,
        "validation_bond_lengths": dataset.validation_bond_lengths,
        "test_bond_lengths": dataset.test_bond_lengths,
        "train_energies": dataset.train_energies,
        "validation_energies": dataset.validation_energies,
        "test_energies": dataset.test_energies,
        "train_hamiltonians": dataset.train_hamiltonians,
        "validation_hamiltonians": dataset.validation_hamiltonians,
        "test_hamiltonians": dataset.test_hamiltonians,
        "metadata": np.asarray(dataset.metadata, dtype=object),
    }


def _load_cache(path: Path) -> H2AutoencoderDataset:
    with np.load(path, allow_pickle=True) as data:
        metadata = dict(data["metadata"].item())
        return H2AutoencoderDataset(
            train_states=data["train_states"],
            validation_states=data["validation_states"],
            test_states=data["test_states"],
            train_bond_lengths=data["train_bond_lengths"],
            validation_bond_lengths=data["validation_bond_lengths"],
            test_bond_lengths=data["test_bond_lengths"],
            train_energies=data["train_energies"],
            validation_energies=data["validation_energies"],
            test_energies=data["test_energies"],
            train_hamiltonians=data["train_hamiltonians"],
            validation_hamiltonians=data["validation_hamiltonians"],
            test_hamiltonians=data["test_hamiltonians"],
            metadata=metadata,
        )


def generate_h2_autoencoder_dataset(
    bond_min=0.5,
    bond_max=2.5,
    n_geometries=50,
    n_train=6,
    basis_name="sto-3g",
    cache_path=None,
    force_regenerate=False,
    hamiltonian_builder: Callable[[float, str], tuple[np.ndarray, float]] | None = None,
) -> H2AutoencoderDataset:
    """Generate or load the deterministic four-qubit H2 autoencoder dataset."""
    cache = Path(cache_path) if cache_path is not None else None
    metadata = {
        "system": "H2",
        "benchmark": "Romero-style quantum autoencoder",
        "original_basis_note": "Romero-Olson-Aspuru-Guzik used STO-6G; this repository uses STO-3G by default.",
        "basis_name": str(basis_name),
        "mapping": "jordan_wigner",
        "method": "dhf",
        "n_qubits": 4,
        "n_electrons": 2,
        "latent_qubits": [0, 1],
        "trash_qubits": [2, 3],
        "bond_min": float(bond_min),
        "bond_max": float(bond_max),
        "n_geometries": int(n_geometries),
        "n_train": int(n_train),
    }
    train_idx, validation_idx, test_idx = _split_indices(int(n_geometries), int(n_train))
    metadata = {
        **metadata,
        "train_indices": train_idx.tolist(),
        "validation_indices": validation_idx.tolist(),
        "test_indices": test_idx.tolist(),
    }
    if cache is not None and cache.exists() and not force_regenerate:
        cached = _load_cache(cache)
        if cached.metadata == metadata:
            return cached

    builder = hamiltonian_builder or _default_hamiltonian_builder
    bond_lengths = np.linspace(float(bond_min), float(bond_max), int(n_geometries))
    states = np.zeros((len(bond_lengths), 16), dtype=complex)
    hamiltonians = np.zeros((len(bond_lengths), 16, 16), dtype=complex)
    energies = np.zeros(len(bond_lengths), dtype=float)
    sector = _two_electron_indices(4)

    for idx, bond_length in enumerate(bond_lengths):
        hamiltonian, n_qubits = builder(float(bond_length), str(basis_name))
        if int(n_qubits) != 4:
            raise ValueError(f"Expected four qubits for H2, got {n_qubits}.")
        state, energy = _ground_state_in_two_electron_sector(hamiltonian)
        _validate_state(state, energy, sector)
        states[idx] = state
        hamiltonians[idx] = hamiltonian
        energies[idx] = energy

    dataset = _pack_dataset(
        states,
        bond_lengths,
        energies,
        hamiltonians,
        train_idx,
        validation_idx,
        test_idx,
        metadata,
    )

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **_cache_payload(dataset))
    return dataset
