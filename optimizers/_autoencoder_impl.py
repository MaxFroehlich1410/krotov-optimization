"""Optimizers for unsupervised quantum-autoencoder benchmarks."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize


TRACE_FIELDS = (
    "loss",
    "train_trash_fidelity",
    "validation_trash_fidelity",
    "test_trash_fidelity",
    "train_reconstruction_fidelity",
    "validation_reconstruction_fidelity",
    "test_reconstruction_fidelity",
    "step",
    "phase",
    "wall_time",
    "func_evals",
    "grad_evals",
    "sample_forward_passes",
    "sample_backward_passes",
    "full_loss_evaluations",
    "gradient_evaluations",
    "cost_units",
    "step_size",
    "update_norm",
    "gradient_norm",
    "contribution_variance",
)


def _init_trace():
    return {key: [] for key in TRACE_FIELDS}


def _init_counters():
    return {
        "sample_forward_passes": 0,
        "sample_backward_passes": 0,
        "full_loss_evaluations": 0,
        "gradient_evaluations": 0,
    }


def _apply_counter_delta(counters, delta):
    for key in counters:
        counters[key] += int(delta.get(key, 0))


def _current_cost_units(counters):
    return counters["sample_forward_passes"] + counters["sample_backward_passes"]


def _build_costates(gates, chi_terminal):
    chi_states = [None] * (len(gates) + 1)
    chi_states[-1] = chi_terminal
    for k in range(len(gates) - 1, -1, -1):
        chi_states[k] = gates[k][0].conj().T @ chi_states[k + 1]
    return chi_states


def _compute_metrics(model, params, train_states, validation_states, test_states, counters):
    loss = model.loss(params, train_states)
    _apply_counter_delta(
        counters,
        {"sample_forward_passes": len(train_states), "full_loss_evaluations": 1},
    )
    metrics = {
        "loss": float(loss),
        "train_trash_fidelity": model.mean_trash_fidelity(params, train_states),
        "validation_trash_fidelity": model.mean_trash_fidelity(params, validation_states),
        "test_trash_fidelity": model.mean_trash_fidelity(params, test_states),
        "train_reconstruction_fidelity": model.mean_reconstruction_fidelity(params, train_states),
        "validation_reconstruction_fidelity": model.mean_reconstruction_fidelity(params, validation_states),
        "test_reconstruction_fidelity": model.mean_reconstruction_fidelity(params, test_states),
    }
    _apply_counter_delta(
        counters,
        {
            "sample_forward_passes": len(train_states) + len(validation_states) + len(test_states),
        },
    )
    return metrics


def _append_trace(
    trace,
    counters,
    step,
    phase,
    wall_time,
    metrics,
    step_size=np.nan,
    update_norm=np.nan,
    gradient_norm=np.nan,
    contribution_variance=np.nan,
):
    for key in (
        "loss",
        "train_trash_fidelity",
        "validation_trash_fidelity",
        "test_trash_fidelity",
        "train_reconstruction_fidelity",
        "validation_reconstruction_fidelity",
        "test_reconstruction_fidelity",
    ):
        trace[key].append(float(metrics[key]))
    trace["step"].append(int(step))
    trace["phase"].append(str(phase))
    trace["wall_time"].append(float(wall_time))
    trace["sample_forward_passes"].append(int(counters["sample_forward_passes"]))
    trace["sample_backward_passes"].append(int(counters["sample_backward_passes"]))
    trace["full_loss_evaluations"].append(int(counters["full_loss_evaluations"]))
    trace["gradient_evaluations"].append(int(counters["gradient_evaluations"]))
    trace["cost_units"].append(int(_current_cost_units(counters)))
    trace["func_evals"].append(int(_current_cost_units(counters)))
    trace["grad_evals"].append(int(counters["gradient_evaluations"]))
    trace["step_size"].append(float(step_size))
    trace["update_norm"].append(float(update_norm))
    trace["gradient_norm"].append(float(gradient_norm))
    trace["contribution_variance"].append(float(contribution_variance))


def _sample_krotov_contribution(model, params, state):
    gates, fwd_states = model.get_gate_sequence_and_states(params, state)
    chi_terminal = model.terminal_costate(params, state, None, fwd_states[-1])
    chi_states = _build_costates(gates, chi_terminal)
    contribution = np.zeros_like(np.asarray(params, dtype=float))
    for k, (gate_mat, pidx) in enumerate(gates):
        del gate_mat
        if pidx is None:
            continue
        gen = model.gate_derivative_generator(pidx, state)
        grad_vec = gen @ fwd_states[k + 1]
        contribution[pidx] = 2.0 * np.real(chi_states[k + 1].conj() @ grad_vec)
    return contribution


def _krotov_contribution_batch(model, params, states):
    contributions = np.zeros((len(states), len(params)), dtype=float)
    for idx, state in enumerate(states):
        contributions[idx] = _sample_krotov_contribution(model, params, state)
    mean_contribution = np.mean(contributions, axis=0)
    exact_grad, _ = model.loss_gradient(params, states)
    if not np.allclose(mean_contribution, exact_grad, atol=1e-8, rtol=1e-6):
        raise RuntimeError("Batch Krotov contribution does not match exact loss gradient.")
    variance = 0.0 if len(states) <= 1 else float(np.mean(np.var(contributions, axis=0)))
    return mean_contribution, variance, {
        "sample_forward_passes": len(states),
        "sample_backward_passes": len(states),
        "full_loss_evaluations": 0,
        "gradient_evaluations": 1,
    }


def _krotov_single_sample_update(model, params, state, step_size, return_diagnostics=False):
    gates, fwd_states = model.get_gate_sequence_and_states(params, state)
    chi_terminal = model.terminal_costate(params, state, None, fwd_states[-1])
    chi_states = _build_costates(gates, chi_terminal)
    new_params = np.asarray(params, dtype=float).copy()
    current_fwd = fwd_states[0].copy()
    sample_contribution = np.zeros_like(new_params)
    stale_discrepancies = []
    refreshed_forward_deltas = []

    for k, (gate_mat, pidx) in enumerate(gates):
        if pidx is not None:
            gen = model.gate_derivative_generator(pidx, state)
            gate_output = gate_mat @ current_fwd
            grad_vec = gen @ gate_output
            gradient = 2.0 * np.real(chi_states[k + 1].conj() @ grad_vec)
            sample_contribution[pidx] = gradient
            stale_reference = 2.0 * np.real(
                chi_states[k + 1].conj() @ (gen @ fwd_states[k + 1])
            )
            stale_discrepancies.append(float(abs(gradient - stale_reference)))
            refreshed_forward_deltas.append(float(np.linalg.norm(current_fwd - fwd_states[k])))
            new_params[pidx] -= float(step_size) * gradient
            gate_mat = model.rebuild_param_gate(pidx, new_params, state)
        current_fwd = gate_mat @ current_fwd

    stats = {
        "sample_forward_passes": 1,
        "sample_backward_passes": 1,
        "full_loss_evaluations": 0,
        "gradient_evaluations": 1,
    }
    if return_diagnostics:
        return new_params, sample_contribution, stats, {
            "stale_discrepancies": stale_discrepancies,
            "refreshed_forward_deltas": refreshed_forward_deltas,
        }
    return new_params, sample_contribution, stats


def _run_online_epoch(model, params, train_states, step_size, iteration_seed):
    params_before = np.asarray(params, dtype=float).copy()
    rng = np.random.RandomState(iteration_seed)
    perm = rng.permutation(len(train_states))
    contributions = []
    counter_delta = _init_counters()
    for idx in perm:
        result = _krotov_single_sample_update(
            model, params, train_states[idx], step_size
        )
        params, contribution, stats = result[:3]
        _apply_counter_delta(counter_delta, stats)
        contributions.append(contribution)
    contributions = np.asarray(contributions)
    mean_contribution = np.mean(contributions, axis=0)
    return params, {
        "phase": "online",
        "step_size": float(step_size),
        "update_norm": float(np.linalg.norm(params - params_before)),
        "gradient_norm": float(np.linalg.norm(mean_contribution)),
        "contribution_variance": float(np.mean(np.var(contributions, axis=0))),
    }, counter_delta


def _run_batch_epoch(model, params, train_states, step_size):
    contribution, variance, counter_delta = _krotov_contribution_batch(model, params, train_states)
    update = float(step_size) * contribution
    new_params = np.asarray(params, dtype=float) - update
    return new_params, {
        "phase": "batch",
        "step_size": float(step_size),
        "update_norm": float(np.linalg.norm(update)),
        "gradient_norm": float(np.linalg.norm(contribution)),
        "contribution_variance": float(variance),
    }, counter_delta


def _run_samplewise_sgd_epoch(model, params, train_states, step_size, iteration_seed):
    params_before = np.asarray(params, dtype=float).copy()
    rng = np.random.RandomState(iteration_seed)
    perm = rng.permutation(len(train_states))
    grads = []
    counter_delta = _init_counters()
    params = params_before.copy()
    for idx in perm:
        grad = model.sample_loss_gradient(params, train_states[idx])
        params = params - float(step_size) * grad
        grads.append(grad)
        _apply_counter_delta(
            counter_delta,
            {
                "sample_forward_passes": 1,
                "sample_backward_passes": 1,
                "full_loss_evaluations": 0,
                "gradient_evaluations": 1,
            },
        )
    grads = np.asarray(grads)
    return params, {
        "phase": "samplewise_sgd",
        "step_size": float(step_size),
        "update_norm": float(np.linalg.norm(params - params_before)),
        "gradient_norm": float(np.mean(np.linalg.norm(grads, axis=1))),
        "contribution_variance": float(np.mean(np.var(grads, axis=0))),
    }, counter_delta


def _train_loop(
    model,
    params,
    train_states,
    validation_states,
    test_states,
    max_iterations,
    epoch_fn,
):
    trace = _init_trace()
    counters = _init_counters()
    t0 = time.time()
    metrics = _compute_metrics(model, params, train_states, validation_states, test_states, counters)
    _append_trace(trace, counters, 0, "init", 0.0, metrics, 0.0, 0.0, 0.0, 0.0)
    for it in range(1, int(max_iterations) + 1):
        params, diagnostics, delta = epoch_fn(params, it)
        _apply_counter_delta(counters, delta)
        metrics = _compute_metrics(model, params, train_states, validation_states, test_states, counters)
        _append_trace(
            trace,
            counters,
            it,
            diagnostics["phase"],
            time.time() - t0,
            metrics,
            diagnostics["step_size"],
            diagnostics["update_norm"],
            diagnostics["gradient_norm"],
            diagnostics["contribution_variance"],
        )
    return params, trace


def train_autoencoder_krotov_online(
    model,
    params,
    train_states,
    validation_states,
    test_states,
    max_iterations=20,
    step_size=0.1,
):
    return _train_loop(
        model,
        np.asarray(params, dtype=float).copy(),
        np.asarray(train_states, dtype=complex),
        np.asarray(validation_states, dtype=complex),
        np.asarray(test_states, dtype=complex),
        max_iterations,
        lambda p, it: _run_online_epoch(model, p, train_states, step_size, it),
    )


def train_autoencoder_krotov_batch(
    model,
    params,
    train_states,
    validation_states,
    test_states,
    max_iterations=20,
    step_size=0.3,
):
    return _train_loop(
        model,
        np.asarray(params, dtype=float).copy(),
        np.asarray(train_states, dtype=complex),
        np.asarray(validation_states, dtype=complex),
        np.asarray(test_states, dtype=complex),
        max_iterations,
        lambda p, it: _run_batch_epoch(model, p, train_states, step_size),
    )


def train_autoencoder_krotov_hybrid(
    model,
    params,
    train_states,
    validation_states,
    test_states,
    max_iterations=20,
    switch_iteration=10,
    online_step_size=0.1,
    batch_step_size=0.3,
):
    def epoch_fn(p, it):
        if it <= int(switch_iteration):
            return _run_online_epoch(model, p, train_states, online_step_size, it)
        return _run_batch_epoch(model, p, train_states, batch_step_size)

    return _train_loop(
        model,
        np.asarray(params, dtype=float).copy(),
        np.asarray(train_states, dtype=complex),
        np.asarray(validation_states, dtype=complex),
        np.asarray(test_states, dtype=complex),
        max_iterations,
        epoch_fn,
    )


def train_autoencoder_samplewise_sgd(
    model,
    params,
    train_states,
    validation_states,
    test_states,
    max_iterations=20,
    step_size=0.03,
):
    return _train_loop(
        model,
        np.asarray(params, dtype=float).copy(),
        np.asarray(train_states, dtype=complex),
        np.asarray(validation_states, dtype=complex),
        np.asarray(test_states, dtype=complex),
        max_iterations,
        lambda p, it: _run_samplewise_sgd_epoch(model, p, train_states, step_size, it),
    )


def train_autoencoder_lbfgs(
    model,
    params,
    train_states,
    validation_states,
    test_states,
    max_iterations=20,
    maxcor=20,
    gtol=1e-7,
):
    params = np.asarray(params, dtype=float).copy()
    trace = _init_trace()
    counters = _init_counters()
    step_counter = [0]
    previous_point = [params.copy()]
    latest_grad_norm = [0.0]
    t0 = time.time()
    metrics = _compute_metrics(model, params, train_states, validation_states, test_states, counters)
    _append_trace(trace, counters, 0, "init", 0.0, metrics, 0.0, 0.0, 0.0, np.nan)

    def objective_and_grad(p):
        loss = model.loss(p, train_states)
        _apply_counter_delta(
            counters,
            {"sample_forward_passes": len(train_states), "full_loss_evaluations": 1},
        )
        grad, grad_stats = model.loss_gradient(p, train_states)
        _apply_counter_delta(counters, grad_stats)
        counters["gradient_evaluations"] += 1
        latest_grad_norm[0] = float(np.linalg.norm(grad))
        return float(loss), grad

    def callback(xk):
        step_counter[0] += 1
        metrics = _compute_metrics(model, xk, train_states, validation_states, test_states, counters)
        update_norm = float(np.linalg.norm(xk - previous_point[0]))
        previous_point[0] = np.asarray(xk, dtype=float).copy()
        _append_trace(
            trace,
            counters,
            step_counter[0],
            "lbfgs",
            time.time() - t0,
            metrics,
            np.nan,
            update_norm,
            latest_grad_norm[0],
            np.nan,
        )

    result = minimize(
        objective_and_grad,
        params,
        method="L-BFGS-B",
        jac=True,
        callback=callback,
        options={
            "maxiter": int(max_iterations),
            "maxfun": int(max_iterations) * 20,
            "maxls": 40,
            "maxcor": int(maxcor),
            "gtol": float(gtol),
            "ftol": 1e-12,
        },
    )
    return result.x, trace


def run_autoencoder_optimizer(
    name,
    model,
    params,
    train_states,
    validation_states,
    test_states,
    config,
):
    if name == "krotov_online":
        return train_autoencoder_krotov_online(
            model,
            params,
            train_states,
            validation_states,
            test_states,
            max_iterations=config.max_iterations,
            step_size=getattr(config, "krotov_online_step_size", getattr(config, "step_size", 0.1)),
        )
    if name == "krotov_batch":
        return train_autoencoder_krotov_batch(
            model,
            params,
            train_states,
            validation_states,
            test_states,
            max_iterations=config.max_iterations,
            step_size=getattr(config, "krotov_batch_step_size", getattr(config, "step_size", 0.3)),
        )
    if name == "krotov_hybrid":
        return train_autoencoder_krotov_hybrid(
            model,
            params,
            train_states,
            validation_states,
            test_states,
            max_iterations=config.max_iterations,
            switch_iteration=getattr(config, "hybrid_switch_iteration", 10),
            online_step_size=getattr(config, "hybrid_online_step_size", 0.1),
            batch_step_size=getattr(config, "hybrid_batch_step_size", 0.3),
        )
    if name == "samplewise_sgd":
        return train_autoencoder_samplewise_sgd(
            model,
            params,
            train_states,
            validation_states,
            test_states,
            max_iterations=config.max_iterations,
            step_size=getattr(config, "samplewise_sgd_step_size", getattr(config, "step_size", 0.03)),
        )
    if name == "lbfgs_native":
        return train_autoencoder_lbfgs(
            model,
            params,
            train_states,
            validation_states,
            test_states,
            max_iterations=getattr(config, "lbfgs_maxiter", config.max_iterations),
            maxcor=getattr(config, "lbfgs_maxcor", 20),
            gtol=getattr(config, "lbfgs_gtol", 1e-7),
        )
    raise ValueError(f"Unknown autoencoder optimizer: {name}")
