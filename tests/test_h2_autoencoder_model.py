import numpy as np

from experiments.h2_autoencoder_optimizer_sweeps.run import PennyLaneH2AutoencoderModel
from qml_models.variants.h2_quantum_autoencoder import H2QuantumAutoencoderModel


def _random_two_electron_states(n_states=3, seed=123):
    rng = np.random.RandomState(seed)
    sector = np.array([idx for idx in range(16) if int(idx).bit_count() == 2])
    states = []
    for _ in range(n_states):
        coeffs = rng.normal(size=len(sector)) + 1j * rng.normal(size=len(sector))
        coeffs /= np.linalg.norm(coeffs)
        state = np.zeros(16, dtype=complex)
        state[sector] = coeffs
        states.append(state)
    return np.asarray(states)


def test_trash_projector_is_hermitian_and_idempotent():
    model = H2QuantumAutoencoderModel(n_layers=1)
    projector = model.trash_projector
    assert np.allclose(projector, projector.conj().T, atol=1e-12)
    assert np.allclose(projector @ projector, projector, atol=1e-12)


def test_losses_and_reconstruction_fidelities_are_probabilities():
    model = H2QuantumAutoencoderModel(n_layers=1)
    params = model.init_params(seed=0)
    states = _random_two_electron_states()
    losses = [model.sample_loss(params, state) for state in states]
    rec_fids = [model.reconstruction_fidelity(params, state) for state in states]
    assert np.all(np.asarray(losses) >= -1e-10)
    assert np.all(np.asarray(losses) <= 1.0 + 1e-10)
    assert np.all(np.asarray(rec_fids) >= -1e-10)
    assert np.all(np.asarray(rec_fids) <= 1.0 + 1e-10)


def test_native_and_pennylane_losses_agree():
    states = _random_two_electron_states(n_states=2)
    native = H2QuantumAutoencoderModel(n_layers=1)
    pennylane = PennyLaneH2AutoencoderModel(n_layers=1)
    params = native.init_params(seed=4)
    assert np.allclose(native.loss(params, states), float(pennylane.loss(params, states)), atol=1e-8, rtol=1e-8)


def test_exact_gradient_agrees_with_central_finite_differences():
    model = H2QuantumAutoencoderModel(n_layers=1)
    states = _random_two_electron_states(n_states=2)
    params = model.init_params(seed=2)
    grad, _ = model.loss_gradient(params, states)
    eps = 1e-6
    indices = [0, 3, 7, len(params) - 1]
    for idx in indices:
        plus = params.copy()
        minus = params.copy()
        plus[idx] += eps
        minus[idx] -= eps
        finite_diff = (model.loss(plus, states) - model.loss(minus, states)) / (2.0 * eps)
        assert np.allclose(grad[idx], finite_diff, atol=2e-6, rtol=1e-5)


def test_terminal_costate_first_variation_convention():
    model = H2QuantumAutoencoderModel(n_layers=1)
    params = model.init_params(seed=1)
    state = _random_two_electron_states(n_states=1)[0]
    final_state = model.encode(params, state)
    rng = np.random.RandomState(8)
    direction = rng.normal(size=16) + 1j * rng.normal(size=16)
    direction /= np.linalg.norm(direction)
    chi = model.terminal_costate(params, state, final_state=final_state)
    eps = 1e-7

    def terminal_loss(psi):
        return float(1.0 - np.real(psi.conj() @ model.trash_projector @ psi))

    finite_diff = (terminal_loss(final_state + eps * direction) - terminal_loss(final_state - eps * direction)) / (2.0 * eps)
    predicted = 2.0 * np.real(chi.conj() @ direction)
    assert np.allclose(predicted, finite_diff, atol=1e-7, rtol=1e-6)
