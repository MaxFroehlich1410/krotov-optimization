import numpy as np

from optimizers._autoencoder_impl import (
    TRACE_FIELDS,
    _krotov_contribution_batch,
    _krotov_single_sample_update,
    _run_samplewise_sgd_epoch,
    train_autoencoder_krotov_online,
)
from qml_models.variants.h2_quantum_autoencoder import H2QuantumAutoencoderModel


def _states(n_states=3, seed=44):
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


def test_batch_krotov_contribution_equals_exact_empirical_gradient():
    model = H2QuantumAutoencoderModel(n_layers=1)
    params = model.init_params(seed=0)
    states = _states(n_states=3)
    contribution, _, _ = _krotov_contribution_batch(model, params, states)
    grad, _ = model.loss_gradient(params, states)
    assert np.allclose(contribution, grad, atol=1e-8, rtol=1e-6)


def test_online_first_gate_has_no_stale_adjoint_discrepancy():
    model = H2QuantumAutoencoderModel(n_layers=1)
    params = model.init_params(seed=1)
    state = _states(n_states=1)[0]
    _, _, _, diagnostics = _krotov_single_sample_update(
        model,
        params,
        state,
        step_size=0.1,
        return_diagnostics=True,
    )
    assert diagnostics["stale_discrepancies"][0] == 0.0


def test_online_uses_stale_costates_and_refreshed_forward_states():
    model = H2QuantumAutoencoderModel(n_layers=1)
    params = model.init_params(seed=2)
    state = _states(n_states=1)[0]
    _, _, _, diagnostics = _krotov_single_sample_update(
        model,
        params,
        state,
        step_size=0.5,
        return_diagnostics=True,
    )
    assert max(diagnostics["refreshed_forward_deltas"][1:]) > 1e-10
    assert max(diagnostics["stale_discrepancies"][1:]) > 1e-12


def test_samplewise_sgd_is_simultaneous_full_vector_update_for_one_sample():
    model = H2QuantumAutoencoderModel(n_layers=1)
    params = model.init_params(seed=3)
    state = _states(n_states=1)[0]
    step_size = 0.07
    grad = model.sample_loss_gradient(params, state)
    updated, diagnostics, counters = _run_samplewise_sgd_epoch(
        model,
        params,
        np.asarray([state]),
        step_size=step_size,
        iteration_seed=1,
    )
    assert np.allclose(updated, params - step_size * grad, atol=1e-12)
    assert diagnostics["phase"] == "samplewise_sgd"
    assert counters["sample_forward_passes"] == 1
    assert counters["sample_backward_passes"] == 1


def test_two_iteration_smoke_run_returns_finite_complete_trace():
    model = H2QuantumAutoencoderModel(n_layers=1)
    params = model.init_params(seed=4)
    states = _states(n_states=5)
    final_params, trace = train_autoencoder_krotov_online(
        model,
        params,
        states[:2],
        states[2:4],
        states[4:],
        max_iterations=2,
        step_size=0.05,
    )
    assert np.all(np.isfinite(final_params))
    assert set(trace.keys()) == set(TRACE_FIELDS)
    assert all(len(values) == 3 for values in trace.values())
    for key, values in trace.items():
        if key == "phase":
            continue
        assert np.all(np.isfinite(np.asarray(values, dtype=float)))
