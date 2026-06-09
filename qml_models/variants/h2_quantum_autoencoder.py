"""Native dense-state four-qubit H2 quantum autoencoder."""

from __future__ import annotations

import numpy as np

from ..common import BaseQMLModel, I2, Y_PAULI, Z_PAULI, cnot, kron_n, ry, rz, single_qubit_gate


class H2QuantumAutoencoderModel(BaseQMLModel):
    """Romero-style four-qubit encoder with two latent and two trash qubits."""

    component_labels = ("phi", "theta", "omega")
    component_axes = ("rz", "ry", "rz")

    def __init__(self, n_qubits=4, n_layers=4, latent_qubits=(0, 1), trash_qubits=(2, 3)):
        if int(n_qubits) != 4:
            raise ValueError("H2QuantumAutoencoderModel currently supports exactly four qubits.")
        if int(n_layers) <= 0:
            raise ValueError("H2QuantumAutoencoderModel requires at least one layer.")
        self.n_qubits = 4
        self.dim = 16
        self.n_layers = int(n_layers)
        self.latent_qubits = tuple(latent_qubits)
        self.trash_qubits = tuple(trash_qubits)
        if self.latent_qubits != (0, 1) or self.trash_qubits != (2, 3):
            raise ValueError("This dense implementation expects latent=(0,1) and trash=(2,3).")
        self.weights_shape = (self.n_layers, self.n_qubits, 3)
        self.n_quantum_params = int(np.prod(self.weights_shape))
        self.n_params = self.n_quantum_params
        self.entanglers = (
            cnot(0, 1, self.n_qubits),
            cnot(1, 2, self.n_qubits),
            cnot(2, 3, self.n_qubits),
            cnot(3, 0, self.n_qubits),
        )
        trash_good = np.zeros((4, 4), dtype=complex)
        trash_good[0, 0] = 1.0
        self.trash_projector = kron_n([I2, I2, trash_good])
        self._metadata = self._build_parameter_metadata()

    def _param_info(self, param_idx):
        if not 0 <= int(param_idx) < self.n_quantum_params:
            raise ValueError(f"Parameter {param_idx} is not a gate parameter.")
        layer, qubit, component = tuple(np.unravel_index(int(param_idx), self.weights_shape))
        return {
            "layer": int(layer),
            "qubit": int(qubit),
            "component": int(component),
            "component_label": self.component_labels[component],
            "axis": self.component_axes[component],
        }

    def _rotation_gate(self, axis, angle, qubit):
        gate_2x2 = rz(angle) if axis == "rz" else ry(angle)
        return single_qubit_gate(gate_2x2, qubit, self.n_qubits)

    def _validate_state(self, input_state):
        state = np.asarray(input_state, dtype=complex)
        if state.shape != (self.dim,):
            raise ValueError(f"Expected state shape ({self.dim},), got {state.shape}.")
        norm = np.linalg.norm(state)
        if not np.isclose(norm, 1.0, atol=1e-8, rtol=1e-8):
            raise ValueError("Input state must be normalized.")
        return state

    def init_params(self, seed=0):
        rng = np.random.RandomState(seed)
        return rng.normal(scale=0.01, size=self.n_params).astype(float)

    def parameter_metadata(self):
        return list(self._metadata)

    def gate_parameter_indices(self):
        return list(range(self.n_quantum_params))

    def nongate_parameter_indices(self):
        return []

    def rebuild_param_gate(self, param_idx, params, input_state=None):
        del input_state
        info = self._param_info(param_idx)
        angle = float(np.asarray(params, dtype=float)[int(param_idx)])
        return self._rotation_gate(info["axis"], angle, info["qubit"])

    def gate_derivative_generator(self, param_idx, input_state=None):
        del input_state
        info = self._param_info(param_idx)
        pauli = Z_PAULI if info["axis"] == "rz" else Y_PAULI
        return -1j * 0.5 * single_qubit_gate(pauli, info["qubit"], self.n_qubits)

    def get_gate_sequence_and_states(self, params, input_state):
        params_arr = np.asarray(params, dtype=float)
        gates = []
        for layer in range(self.n_layers):
            for qubit in range(self.n_qubits):
                for component in range(3):
                    pidx = np.ravel_multi_index((layer, qubit, component), self.weights_shape)
                    gates.append((self.rebuild_param_gate(pidx, params_arr), int(pidx)))
            for entangler in self.entanglers:
                gates.append((entangler, None))

        state = self._validate_state(input_state).copy()
        states = [state.copy()]
        for gate, _ in gates:
            state = gate @ state
            states.append(state.copy())
        return gates, states

    def _encoder_unitary(self, params):
        gates, _ = self.get_gate_sequence_and_states(params, np.eye(1, self.dim, 0, dtype=complex).ravel())
        unitary = np.eye(self.dim, dtype=complex)
        for gate, _ in gates:
            unitary = gate @ unitary
        return unitary

    def encode(self, params, input_state):
        return self.get_gate_sequence_and_states(params, input_state)[1][-1]

    def trash_fidelity(self, params, input_state):
        state = self.encode(params, input_state)
        fidelity = np.real(state.conj() @ self.trash_projector @ state)
        return float(np.clip(fidelity, 0.0, 1.0))

    def sample_loss(self, params, input_state):
        return float(1.0 - self.trash_fidelity(params, input_state))

    def loss(self, params, states, y=None):
        del y
        states_arr = np.asarray(states, dtype=complex)
        return float(np.mean([self.sample_loss(params, state) for state in states_arr]))

    def terminal_costate(self, params, input_state, target=None, final_state=None):
        del params, input_state, target
        if final_state is None:
            raise ValueError("terminal_costate requires final_state.")
        return -(self.trash_projector @ np.asarray(final_state, dtype=complex))

    def sample_loss_gradient(self, params, input_state):
        params_arr = np.asarray(params, dtype=float)
        gates, states = self.get_gate_sequence_and_states(params_arr, input_state)
        chi_states = [None] * len(states)
        chi_states[-1] = self.terminal_costate(params_arr, input_state, final_state=states[-1])
        for gate_idx in range(len(gates) - 1, -1, -1):
            chi_states[gate_idx] = gates[gate_idx][0].conj().T @ chi_states[gate_idx + 1]

        grad = np.zeros_like(params_arr)
        for gate_idx, (_, pidx) in enumerate(gates):
            if pidx is None:
                continue
            gen = self.gate_derivative_generator(pidx, input_state)
            grad_vec = gen @ states[gate_idx + 1]
            grad[pidx] = 2.0 * np.real(chi_states[gate_idx + 1].conj() @ grad_vec)
        return grad

    def loss_gradient(self, params, states):
        states_arr = np.asarray(states, dtype=complex)
        grad = np.zeros_like(np.asarray(params, dtype=float))
        for state in states_arr:
            grad += self.sample_loss_gradient(params, state)
        grad /= len(states_arr)
        return grad, {
            "sample_forward_passes": len(states_arr),
            "sample_backward_passes": len(states_arr),
            "full_loss_evaluations": 0,
        }

    def _latent_density(self, encoded_state):
        tensor = np.asarray(encoded_state, dtype=complex).reshape(2, 2, 2, 2)
        rho = np.tensordot(tensor, tensor.conj(), axes=([2, 3], [2, 3]))
        return rho.reshape(4, 4)

    def reconstruct_density_matrix(self, params, input_state):
        encoded = self.encode(params, input_state)
        latent_rho = self._latent_density(encoded)
        trash_zero = np.zeros((4, 4), dtype=complex)
        trash_zero[0, 0] = 1.0
        encoded_reset_rho = np.kron(latent_rho, trash_zero)
        unitary = self._encoder_unitary(params)
        rho_rec = unitary.conj().T @ encoded_reset_rho @ unitary
        return 0.5 * (rho_rec + rho_rec.conj().T)

    def reconstruction_fidelity(self, params, input_state):
        state = self._validate_state(input_state)
        rho_rec = self.reconstruct_density_matrix(params, state)
        fidelity = np.real(state.conj() @ rho_rec @ state)
        return float(np.clip(fidelity, 0.0, 1.0))

    def mean_trash_fidelity(self, params, states):
        states_arr = np.asarray(states, dtype=complex)
        return float(np.mean([self.trash_fidelity(params, state) for state in states_arr]))

    def mean_reconstruction_fidelity(self, params, states):
        states_arr = np.asarray(states, dtype=complex)
        return float(np.mean([self.reconstruction_fidelity(params, state) for state in states_arr]))

    def decoded_energy_error(self, params, input_state, hamiltonian, ground_energy):
        rho_rec = self.reconstruct_density_matrix(params, input_state)
        energy = np.real(np.trace(np.asarray(hamiltonian, dtype=complex) @ rho_rec))
        return float(abs(energy - float(ground_energy)))

    def mean_decoded_energy_error(self, params, states, hamiltonians, ground_energies):
        errors = [
            self.decoded_energy_error(params, state, hamiltonian, energy)
            for state, hamiltonian, energy in zip(states, hamiltonians, ground_energies)
        ]
        return float(np.mean(errors)), float(np.max(errors))

    def _build_parameter_metadata(self):
        metadata = []
        for pidx in range(self.n_quantum_params):
            info = self._param_info(pidx)
            metadata.append(
                {
                    "index": int(pidx),
                    "name": f"weights[{info['layer']},{info['qubit']},{info['component']}]",
                    "group": "quantum_rotations",
                    "kind": "quantum",
                    "supports_gate_derivative": True,
                    "layer": info["layer"],
                    "qubit": info["qubit"],
                    "axis": info["axis"],
                    "component": info["component_label"],
                }
            )
        return metadata
