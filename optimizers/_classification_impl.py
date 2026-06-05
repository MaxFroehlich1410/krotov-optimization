"""Optimizers for the paper classification benchmarks.

Implemented optimizers
----------------------
- ``krotov_online``: single-sample sequential stale-adjoint update baseline.
- ``krotov_batch``: full-batch Krotov-inspired update equal to the empirical gradient.
- ``krotov_minibatch``: optional mini-batch variant of the batch update.
- ``krotov_hybrid``: online-to-batch schedule used in the paper figures.
- ``lbfgs``: SciPy L-BFGS-B with exact gate-state backpropagation gradients.

Accounting convention
---------------------
Every trace logs cumulative forward, backward, loss, gradient, and cost-unit counters.
``cost_units`` equals ``sample_forward_passes + sample_backward_passes`` and is retained
as ``func_evals`` for compatibility with older plotting code.
"""

import time
import numpy as np
from scipy.optimize import minimize

from qml_models.losses import EPS
from ._krotov_scaling import build_scaling_strategy, get_gate_metadata, SCALING_APPLY_PHASES


TRACE_FIELDS = (
    "loss",
    "train_acc",
    "test_acc",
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
    """Create an empty optimizer trace dictionary.

    arg:
    - None.

    out:
    - Empty trace dictionary.
    """
    return {key: [] for key in TRACE_FIELDS}


def _init_counters():
    """Create zeroed optimizer accounting counters.

    arg:
    - None.

    out:
    - Zeroed counter dictionary.
    """
    return {
        "sample_forward_passes": 0,
        "sample_backward_passes": 0,
        "full_loss_evaluations": 0,
        "gradient_evaluations": 0,
    }


def _apply_counter_delta(counters, delta):
    """Add one counter delta dictionary into cumulative counters.

    arg:
    - ``counters``: optimizer accounting counters.
    - ``delta``: counter increments.

    out:
    - None; mutates ``counters`` in place.
    """
    for key in counters:
        counters[key] += int(delta.get(key, 0))


def _current_cost_units(counters):
    """Return the current cumulative simulation cost units.

    arg:
    - ``counters``: optimizer accounting counters.

    out:
    - Integer cumulative cost-unit count.
    """
    return counters["sample_forward_passes"] + counters["sample_backward_passes"]


def _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters):
    """Compute train and test metrics while updating accounting counters.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``X_test``: test inputs.
    - ``y_test``: test labels.
    - ``counters``: optimizer accounting counters.

    out:
    - Tuple containing train loss, train accuracy, and test accuracy.
    """
    train_loss = model.loss(params, X_train, y_train)
    _apply_counter_delta(
        counters,
        {
            "sample_forward_passes": len(X_train),
            "full_loss_evaluations": 1,
        },
    )

    train_acc = model.accuracy(params, X_train, y_train)
    _apply_counter_delta(counters, {"sample_forward_passes": len(X_train)})

    test_acc = model.accuracy(params, X_test, y_test)
    _apply_counter_delta(counters, {"sample_forward_passes": len(X_test)})

    return train_loss, train_acc, test_acc


def _append_trace(
    trace,
    counters,
    step,
    phase,
    wall_time,
    train_loss,
    train_acc,
    test_acc,
    step_size=np.nan,
    update_norm=np.nan,
    gradient_norm=np.nan,
    contribution_variance=np.nan,
):
    """Append one optimizer checkpoint to a trace dictionary.

    arg:
    - ``trace``: optimizer trace dictionary.
    - ``counters``: optimizer accounting counters.
    - ``step``: input value for this function.
    - ``phase``: input value for this function.
    - ``wall_time``: input value for this function.
    - ``train_loss``: input value for this function.
    - ``train_acc``: input value for this function.
    - ``test_acc``: input value for this function.
    - ``step_size``: input value for this function.
    - ``update_norm``: input value for this function.
    - ``gradient_norm``: input value for this function.
    - ``contribution_variance``: input value for this function.

    out:
    - None; mutates ``trace`` in place.
    """
    trace["loss"].append(float(train_loss))
    trace["train_acc"].append(float(train_acc))
    trace["test_acc"].append(float(test_acc))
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


def _krotov_step_size(base_step_size, iteration, schedule="constant", decay=0.0):
    """Compute the scheduled Krotov step size.

    arg:
    - ``base_step_size``: input value for this function.
    - ``iteration``: input value for this function.
    - ``schedule``: input value for this function.
    - ``decay``: input value for this function.

    out:
    - Computed value.
    """
    exponent = max(iteration - 1, 0)
    if schedule == "constant":
        return base_step_size
    if schedule == "inverse":
        return base_step_size / (1.0 + decay * exponent)
    if schedule == "exp":
        return base_step_size * np.exp(-decay * exponent)
    raise ValueError(f"Unknown Krotov learning-rate schedule: {schedule}")


def _select_training_batch(
    X_train,
    y_train,
    iteration,
    phase_name,
    batch_size=None,
    switch_iteration=0,
):
    """Select the active training subset for one iteration.

    arg:
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``iteration``: input value for this function.
    - ``phase_name``: input value for this function.
    - ``batch_size``: input value for this function.
    - ``switch_iteration``: input value for this function.

    out:
    - Computed helper value.
    """
    if batch_size is None:
        return X_train, y_train, phase_name

    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError("Mini-batch size must be positive.")

    if switch_iteration <= 0 or iteration > switch_iteration or batch_size >= len(X_train):
        return X_train, y_train, phase_name

    rng = np.random.RandomState(iteration)
    batch_idx = rng.permutation(len(X_train))[:batch_size]
    return X_train[batch_idx], y_train[batch_idx], f"{phase_name}_minibatch"


def _should_early_stop(trace, patience, min_delta, warmup):
    """Decide whether recent losses satisfy early stopping.

    arg:
    - ``trace``: optimizer trace dictionary.
    - ``patience``: input value for this function.
    - ``min_delta``: input value for this function.
    - ``warmup``: input value for this function.

    out:
    - Computed value.
    """
    if patience <= 0 or len(trace["step"]) <= 1:
        return False

    current_step = trace["step"][-1]
    if current_step < warmup:
        return False

    best_loss = trace["loss"][0]
    best_step = trace["step"][0]
    for step, loss in zip(trace["step"], trace["loss"]):
        if best_loss - loss > min_delta:
            best_loss = loss
            best_step = step
    return (current_step - best_step) >= patience


def _krotov_terminal_costate(model, final_state, y, params=None, x=None):
    """Compute a terminal costate using the model-specific rule when available.

    arg:
    - ``model``: model instance.
    - ``final_state``: final statevector.
    - ``y``: target labels or one target label.
    - ``params``: model parameter vector.
    - ``x``: single input sample.

    out:
    - Computed value.
    """
    if hasattr(model, "terminal_costate"):
        if params is None or x is None:
            raise ValueError("Model-specific terminal_costate requires params and x.")
        return model.terminal_costate(params, x, y, final_state)

    z = np.real(final_state.conj() @ model.obs @ final_state)
    p = np.clip((z + 1.0) / 2.0, EPS, 1.0 - EPS)
    dloss_dp = -y / p + (1.0 - y) / (1.0 - p)
    chi_terminal = 0.5 * dloss_dp * (model.obs @ final_state)
    return chi_terminal


def _build_costates(gates, chi_terminal):
    """Backward-propagate a terminal costate through a gate sequence.

    arg:
    - ``gates``: input value for this function.
    - ``chi_terminal``: input value for this function.

    out:
    - Computed helper value.
    """
    n_gates = len(gates)
    chi_states = [None] * (n_gates + 1)
    chi_states[n_gates] = chi_terminal
    for k in range(n_gates - 1, -1, -1):
        gate_mat = gates[k][0]
        chi_states[k] = gate_mat.conj().T @ chi_states[k + 1]
    return chi_states


def _sample_krotov_contribution(model, params, x, y):
    """Compute one sample gate-wise Krotov contribution.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``x``: single input sample.
    - ``y``: target labels or one target label.

    out:
    - Computed value.
    """
    gates, fwd_states = model.get_gate_sequence_and_states(params, x)
    chi_states = _build_costates(
        gates, _krotov_terminal_costate(model, fwd_states[-1], y, params=params, x=x)
    )

    contribution = np.zeros_like(params)
    for k, (gate_mat, pidx) in enumerate(gates):
        if pidx is None:
            continue
        gen = model.gate_derivative_generator(pidx, x)
        grad_vec = gen @ fwd_states[k + 1]
        contribution[pidx] = 2.0 * np.real(chi_states[k + 1].conj() @ grad_vec)

    return contribution


def _krotov_contribution_batch(model, params, X, y):
    """Average Krotov contributions over a batch.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X``: input batch.
    - ``y``: target labels or one target label.

    out:
    - Computed value.
    """
    contributions = np.zeros((len(X), len(params)), dtype=float)
    for idx, (x_i, y_i) in enumerate(zip(X, y)):
        contributions[idx] = _sample_krotov_contribution(model, params, x_i, y_i)

    mean_contribution = np.mean(contributions, axis=0)
    variance = 0.0 if len(X) <= 1 else float(np.mean(np.var(contributions, axis=0)))
    stats = {
        "sample_forward_passes": len(X),
        "sample_backward_passes": len(X),
        "full_loss_evaluations": 0,
        "gradient_evaluations": 1,
    }
    return mean_contribution, variance, stats


def _krotov_single_sample_update(model, params, x, y, step_size,
                                   scaling_strategy=None, gate_meta_lookup=None):
    """Apply one stale-adjoint single-sample Krotov update.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``x``: single input sample.
    - ``y``: target labels or one target label.
    - ``step_size``: input value for this function.
    - ``scaling_strategy``: input value for this function.
    - ``gate_meta_lookup``: input value for this function.

    out:
    - Computed value.
    """
    gates, fwd_states = model.get_gate_sequence_and_states(params, x)
    chi_states = _build_costates(
        gates, _krotov_terminal_costate(model, fwd_states[-1], y, params=params, x=x)
    )

    new_params = params.copy()
    current_fwd = fwd_states[0].copy()
    sample_contribution = np.zeros_like(params)

    for k, (gate_mat, pidx) in enumerate(gates):
        if pidx is not None:
            gen = model.gate_derivative_generator(pidx, x)
            gate_output = gate_mat @ current_fwd
            grad_vec = gen @ gate_output
            gradient = 2.0 * np.real(chi_states[k + 1].conj() @ grad_vec)
            sample_contribution[pidx] = gradient

            effective_gradient = gradient
            if scaling_strategy is not None:
                meta_entry = gate_meta_lookup.get(pidx) if gate_meta_lookup else None
                meta_list = [meta_entry] if meta_entry is not None else None
                factor = scaling_strategy.compute_scaling_factors(
                    np.array([gradient]), np.array([pidx]), model, meta_list
                )
                effective_gradient = gradient * factor[0]

            new_params[pidx] -= step_size * effective_gradient
            gate_mat = model.rebuild_param_gate(pidx, new_params, x)

        current_fwd = gate_mat @ current_fwd

    stats = {
        "sample_forward_passes": 1,
        "sample_backward_passes": 1,
        "full_loss_evaluations": 0,
        "gradient_evaluations": 1,
    }
    return new_params, sample_contribution, stats


def _print_progress(name, step, loss, train_acc, test_acc, step_size, cost_units):
    """Print a compact optimizer progress line.

    arg:
    - ``name``: name string.
    - ``step``: input value for this function.
    - ``loss``: input value for this function.
    - ``train_acc``: input value for this function.
    - ``test_acc``: input value for this function.
    - ``step_size``: input value for this function.
    - ``cost_units``: input value for this function.

    out:
    - Computed value.
    """
    print(
        f"  {name} step {step:3d}: loss={loss:.4f} acc={train_acc:.3f} "
        f"test_acc={test_acc:.3f} step_size={step_size:.4f} cost={cost_units}"
    )


def _resolve_krotov_settings(config, mode):
    """Resolve Krotov phase settings from runner configuration.

    arg:
    - ``config``: runner configuration.
    - ``mode``: input value for this function.

    out:
    - Computed helper value.
    """
    if mode == "online":
        return (
            getattr(config, "krotov_online_step_size", config.krotov_step_size),
            getattr(config, "krotov_online_schedule", config.krotov_lr_schedule),
            getattr(config, "krotov_online_decay", config.krotov_decay),
        )
    if mode == "batch":
        return (
            getattr(config, "krotov_batch_step_size", config.krotov_step_size),
            getattr(config, "krotov_batch_schedule", config.krotov_lr_schedule),
            getattr(config, "krotov_batch_decay", config.krotov_decay),
        )
    if mode == "hybrid_online":
        return (
            getattr(config, "hybrid_online_step_size", config.krotov_step_size),
            getattr(config, "hybrid_online_schedule", config.krotov_lr_schedule),
            getattr(config, "hybrid_online_decay", config.krotov_decay),
        )
    if mode == "hybrid_batch":
        return (
            getattr(config, "hybrid_batch_step_size", config.krotov_step_size),
            getattr(config, "hybrid_batch_schedule", config.krotov_lr_schedule),
            getattr(config, "hybrid_batch_decay", config.krotov_decay),
        )
    raise ValueError(f"Unknown Krotov settings mode: {mode}")


def _run_krotov_online_epoch(model, params, X_train, y_train, step_size, iteration_seed,
                              scaling_strategy=None, gate_meta_lookup=None):
    """Apply one online Krotov pass over the training set.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``step_size``: input value for this function.
    - ``iteration_seed``: input value for this function.
    - ``scaling_strategy``: input value for this function.
    - ``gate_meta_lookup``: input value for this function.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    params_before = params.copy()
    rng = np.random.RandomState(iteration_seed)
    perm = rng.permutation(len(X_train))
    sample_contributions = []
    counter_delta = _init_counters()

    for idx in perm:
        params, contribution, stats = _krotov_single_sample_update(
            model, params, X_train[idx], y_train[idx], step_size,
            scaling_strategy=scaling_strategy,
            gate_meta_lookup=gate_meta_lookup,
        )
        _apply_counter_delta(counter_delta, stats)
        sample_contributions.append(contribution)

    sample_contributions = np.asarray(sample_contributions)
    mean_contribution = np.mean(sample_contributions, axis=0)
    classical_grad = np.zeros_like(params)
    nongate_indices = (
        np.asarray(model.nongate_parameter_indices(), dtype=int)
        if hasattr(model, "nongate_parameter_indices")
        else np.array([], dtype=int)
    )
    if len(nongate_indices) > 0:
        if hasattr(model, "nongate_loss_gradient"):
            classical_grad, classical_stats = model.nongate_loss_gradient(params, X_train, y_train)
        else:
            classical_grad, classical_stats = model.loss_gradient(params, X_train, y_train)
            mask = np.ones_like(classical_grad, dtype=bool)
            mask[nongate_indices] = False
            classical_grad[mask] = 0.0
        _apply_counter_delta(counter_delta, classical_stats)
        counter_delta["gradient_evaluations"] += 1
        params = params - step_size * classical_grad

    combined_grad = mean_contribution + classical_grad
    diagnostics = {
        "phase": "online",
        "step_size": float(step_size),
        "update_norm": float(np.linalg.norm(params - params_before)),
        "gradient_norm": float(np.linalg.norm(combined_grad)),
        "contribution_variance": float(np.mean(np.var(sample_contributions, axis=0))),
    }
    return params, diagnostics, counter_delta


def _run_krotov_batch_epoch(model, params, X_train, y_train, step_size,
                             scaling_strategy=None, gate_indices=None, gate_metadata=None):
    """Apply one full-batch Krotov update.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``step_size``: input value for this function.
    - ``scaling_strategy``: input value for this function.
    - ``gate_indices``: indices of gate-supported parameters.
    - ``gate_metadata``: input value for this function.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    mean_contribution, contribution_variance, counter_delta = _krotov_contribution_batch(
        model, params, X_train, y_train
    )
    if scaling_strategy is not None and gate_indices is not None and len(gate_indices) > 0:
        gate_update = mean_contribution[gate_indices]
        factors = scaling_strategy.compute_scaling_factors(
            gate_update, gate_indices, model, gate_metadata
        )
        mean_contribution[gate_indices] *= factors
    classical_grad = np.zeros_like(params)
    nongate_indices = (
        np.asarray(model.nongate_parameter_indices(), dtype=int)
        if hasattr(model, "nongate_parameter_indices")
        else np.array([], dtype=int)
    )
    if len(nongate_indices) > 0:
        if hasattr(model, "nongate_loss_gradient"):
            classical_grad, classical_stats = model.nongate_loss_gradient(params, X_train, y_train)
        else:
            classical_grad, classical_stats = model.loss_gradient(params, X_train, y_train)
            mask = np.ones_like(classical_grad, dtype=bool)
            mask[nongate_indices] = False
            classical_grad[mask] = 0.0
        _apply_counter_delta(counter_delta, classical_stats)
        counter_delta["gradient_evaluations"] += 1

    combined_grad = mean_contribution + classical_grad
    update = step_size * combined_grad
    params = params - update
    diagnostics = {
        "phase": "batch",
        "step_size": float(step_size),
        "update_norm": float(np.linalg.norm(update)),
        "gradient_norm": float(np.linalg.norm(combined_grad)),
        "contribution_variance": float(contribution_variance),
    }
    return params, diagnostics, counter_delta


def train_krotov_online(
    model,
    params,
    X_train,
    y_train,
    X_test,
    y_test,
    max_iterations=200,
    step_size=0.1,
    lr_schedule="constant",
    decay=0.0,
    early_stopping=False,
    early_stopping_patience=0,
    early_stopping_min_delta=0.0,
    early_stopping_warmup=0,
):
    """Train with the original online stale-adjoint Krotov update.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``X_test``: test inputs.
    - ``y_test``: test labels.
    - ``max_iterations``: input value for this function.
    - ``step_size``: input value for this function.
    - ``lr_schedule``: input value for this function.
    - ``decay``: input value for this function.
    - ``early_stopping``: input value for this function.
    - ``early_stopping_patience``: input value for this function.
    - ``early_stopping_min_delta``: input value for this function.
    - ``early_stopping_warmup``: input value for this function.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    trace = _init_trace()
    counters = _init_counters()
    t0 = time.time()

    tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
    _append_trace(
        trace,
        counters,
        0,
        "init",
        0.0,
        tl,
        ta,
        tea,
        step_size=0.0,
        update_norm=0.0,
        gradient_norm=0.0,
        contribution_variance=0.0,
    )

    for it in range(1, max_iterations + 1):
        current_step = _krotov_step_size(step_size, it, lr_schedule, decay)
        params, diagnostics, counter_delta = _run_krotov_online_epoch(
            model, params, X_train, y_train, current_step, it
        )
        _apply_counter_delta(counters, counter_delta)

        tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
        _append_trace(
            trace,
            counters,
            it,
            diagnostics["phase"],
            time.time() - t0,
            tl,
            ta,
            tea,
            step_size=diagnostics["step_size"],
            update_norm=diagnostics["update_norm"],
            gradient_norm=diagnostics["gradient_norm"],
            contribution_variance=diagnostics["contribution_variance"],
        )

        if it % 20 == 0 or it == 1:
            _print_progress("Krotov-online", it, tl, ta, tea, current_step, trace["cost_units"][-1])

        if early_stopping and _should_early_stop(
            trace,
            early_stopping_patience,
            early_stopping_min_delta,
            early_stopping_warmup,
        ):
            print(f"  Krotov-online early stop at step {it}: loss plateau")
            break

    return params, trace


def train_krotov_batch(
    model,
    params,
    X_train,
    y_train,
    X_test,
    y_test,
    max_iterations=200,
    step_size=0.1,
    lr_schedule="constant",
    decay=0.0,
    early_stopping=False,
    early_stopping_patience=0,
    early_stopping_min_delta=0.0,
    early_stopping_warmup=0,
):
    """Train with a full-batch Krotov-inspired update.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``X_test``: test inputs.
    - ``y_test``: test labels.
    - ``max_iterations``: input value for this function.
    - ``step_size``: input value for this function.
    - ``lr_schedule``: input value for this function.
    - ``decay``: input value for this function.
    - ``early_stopping``: input value for this function.
    - ``early_stopping_patience``: input value for this function.
    - ``early_stopping_min_delta``: input value for this function.
    - ``early_stopping_warmup``: input value for this function.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    trace = _init_trace()
    counters = _init_counters()
    t0 = time.time()

    tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
    _append_trace(
        trace,
        counters,
        0,
        "init",
        0.0,
        tl,
        ta,
        tea,
        step_size=0.0,
        update_norm=0.0,
        gradient_norm=0.0,
        contribution_variance=0.0,
    )

    for it in range(1, max_iterations + 1):
        current_step = _krotov_step_size(step_size, it, lr_schedule, decay)
        params, diagnostics, counter_delta = _run_krotov_batch_epoch(
            model, params, X_train, y_train, current_step
        )
        _apply_counter_delta(counters, counter_delta)

        tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
        _append_trace(
            trace,
            counters,
            it,
            diagnostics["phase"],
            time.time() - t0,
            tl,
            ta,
            tea,
            step_size=diagnostics["step_size"],
            update_norm=diagnostics["update_norm"],
            gradient_norm=diagnostics["gradient_norm"],
            contribution_variance=diagnostics["contribution_variance"],
        )

        if it % 20 == 0 or it == 1:
            _print_progress("Krotov-batch", it, tl, ta, tea, current_step, trace["cost_units"][-1])

        if early_stopping and _should_early_stop(
            trace,
            early_stopping_patience,
            early_stopping_min_delta,
            early_stopping_warmup,
        ):
            print(f"  Krotov-batch early stop at step {it}: loss plateau")
            break

    return params, trace


def train_krotov_minibatch(
    model,
    params,
    X_train,
    y_train,
    X_test,
    y_test,
    max_iterations=200,
    step_size=0.1,
    batch_size=32,
    lr_schedule="constant",
    decay=0.0,
    early_stopping=False,
    early_stopping_patience=0,
    early_stopping_min_delta=0.0,
    early_stopping_warmup=0,
):
    """Train with a mini-batch Krotov-inspired update.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``X_test``: test inputs.
    - ``y_test``: test labels.
    - ``max_iterations``: input value for this function.
    - ``step_size``: input value for this function.
    - ``batch_size``: input value for this function.
    - ``lr_schedule``: input value for this function.
    - ``decay``: input value for this function.
    - ``early_stopping``: input value for this function.
    - ``early_stopping_patience``: input value for this function.
    - ``early_stopping_min_delta``: input value for this function.
    - ``early_stopping_warmup``: input value for this function.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    trace = _init_trace()
    counters = _init_counters()
    t0 = time.time()

    tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
    _append_trace(
        trace,
        counters,
        0,
        "init",
        0.0,
        tl,
        ta,
        tea,
        step_size=0.0,
        update_norm=0.0,
        gradient_norm=0.0,
        contribution_variance=0.0,
    )

    batch_size = min(batch_size, len(X_train))

    for it in range(1, max_iterations + 1):
        current_step = _krotov_step_size(step_size, it, lr_schedule, decay)
        params_before = params.copy()

        rng = np.random.RandomState(it)
        perm = rng.permutation(len(X_train))
        gradient_norms = []
        variances = []

        for start in range(0, len(X_train), batch_size):
            batch_idx = perm[start:start + batch_size]
            mean_contribution, variance, stats = _krotov_contribution_batch(
                model, params, X_train[batch_idx], y_train[batch_idx]
            )
            _apply_counter_delta(counters, stats)
            params = params - current_step * mean_contribution
            gradient_norms.append(np.linalg.norm(mean_contribution))
            variances.append(variance)

        tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
        _append_trace(
            trace,
            counters,
            it,
            "minibatch",
            time.time() - t0,
            tl,
            ta,
            tea,
            step_size=current_step,
            update_norm=float(np.linalg.norm(params - params_before)),
            gradient_norm=float(np.mean(gradient_norms)),
            contribution_variance=float(np.mean(variances)),
        )

        if it % 20 == 0 or it == 1:
            _print_progress("Krotov-minibatch", it, tl, ta, tea, current_step, trace["cost_units"][-1])

        if early_stopping and _should_early_stop(
            trace,
            early_stopping_patience,
            early_stopping_min_delta,
            early_stopping_warmup,
        ):
            print(f"  Krotov-minibatch early stop at step {it}: loss plateau")
            break

    return params, trace


def train_lbfgs(model, params, X_train, y_train, X_test, y_test, max_iterations=200,
                maxcor=20, gtol=1e-7):
    """Train using L-BFGS-B with exact full-batch model gradients.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``X_test``: test inputs.
    - ``y_test``: test labels.
    - ``max_iterations``: input value for this function.
    - ``maxcor``: input value for this function.
    - ``gtol``: input value for this function.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    trace = _init_trace()
    counters = _init_counters()
    step_counter = [0]
    previous_point = [params.copy()]
    latest_grad_norm = [0.0]
    t0 = time.time()

    tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
    _append_trace(
        trace,
        counters,
        0,
        "init",
        0.0,
        tl,
        ta,
        tea,
        step_size=0.0,
        update_norm=0.0,
        gradient_norm=0.0,
        contribution_variance=np.nan,
    )

    def objective_and_grad(p):
        """Evaluate the L-BFGS-B objective and gradient.

        arg:
        - ``p``: input value for this function.

        out:
        - Computed value.
        """
        loss = model.loss(p, X_train, y_train)
        _apply_counter_delta(
            counters,
            {
                "sample_forward_passes": len(X_train),
                "full_loss_evaluations": 1,
            },
        )

        grad, grad_stats = model.loss_gradient(p, X_train, y_train)
        _apply_counter_delta(counters, grad_stats)
        counters["gradient_evaluations"] += 1
        latest_grad_norm[0] = float(np.linalg.norm(grad))

        return loss, grad

    def callback(xk):
        """Record one accepted L-BFGS-B iteration.

        arg:
        - ``xk``: input value for this function.

        out:
        - Computed value.
        """
        step_counter[0] += 1
        tl, ta, tea = _compute_metrics(model, xk, X_train, y_train, X_test, y_test, counters)
        update_norm = float(np.linalg.norm(xk - previous_point[0]))
        previous_point[0] = xk.copy()
        _append_trace(
            trace,
            counters,
            step_counter[0],
            "lbfgs",
            time.time() - t0,
            tl,
            ta,
            tea,
            step_size=np.nan,
            update_norm=update_norm,
            gradient_norm=latest_grad_norm[0],
            contribution_variance=np.nan,
        )

        if step_counter[0] % 20 == 0 or step_counter[0] == 1:
            _print_progress("L-BFGS-B", step_counter[0], tl, ta, tea, np.nan, trace["cost_units"][-1])

    result = minimize(
        objective_and_grad,
        params,
        method="L-BFGS-B",
        jac=True,
        callback=callback,
        options={
            "maxiter": max_iterations,
            "maxfun": max_iterations * 20,
            "maxls": 40,
            "maxcor": maxcor,
            "gtol": gtol,
            "ftol": 1e-12,
        },
    )

    return result.x, trace


def train_krotov_hybrid(
    model,
    params,
    X_train,
    y_train,
    X_test,
    y_test,
    max_iterations=200,
    switch_iteration=20,
    online_step_size=0.3,
    batch_step_size=1.0,
    online_schedule="constant",
    batch_schedule="constant",
    online_decay=0.0,
    batch_decay=0.0,
    early_stopping=False,
    early_stopping_patience=0,
    early_stopping_min_delta=0.0,
    early_stopping_warmup=0,
    scaling_mode="none",
    scaling_apply_phase="both",
    scaling_config=None,
):
    """Train with an online-then-batch Krotov schedule.

    arg:
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``X_test``: test inputs.
    - ``y_test``: test labels.
    - ``max_iterations``: input value for this function.
    - ``switch_iteration``: input value for this function.
    - ``online_step_size``: input value for this function.
    - ``batch_step_size``: input value for this function.
    - ``online_schedule``: input value for this function.
    - ``batch_schedule``: input value for this function.
    - ``online_decay``: input value for this function.
    - ``batch_decay``: input value for this function.
    - ``early_stopping``: input value for this function.
    - ``early_stopping_patience``: input value for this function.
    - ``early_stopping_min_delta``: input value for this function.
    - ``early_stopping_warmup``: input value for this function.
    - ``scaling_mode``: input value for this function.
    - ``scaling_apply_phase``: input value for this function.
    - ``scaling_config``: input value for this function.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    if scaling_apply_phase not in SCALING_APPLY_PHASES:
        raise ValueError(
            f"Invalid scaling_apply_phase '{scaling_apply_phase}'. "
            f"Valid: {sorted(SCALING_APPLY_PHASES)}."
        )
    strategy = build_scaling_strategy(scaling_mode, scaling_config)

    if hasattr(model, "gate_parameter_indices"):
        gate_indices = np.asarray(model.gate_parameter_indices(), dtype=int)
    else:
        gate_indices = np.arange(len(params), dtype=int)
    gate_metadata = get_gate_metadata(model, gate_indices)
    strategy.validate(gate_indices, model, gate_metadata)

    gate_meta_lookup = None
    if gate_metadata is not None:
        gate_meta_lookup = {
            int(idx): meta
            for idx, meta in zip(gate_indices, gate_metadata)
            if meta is not None
        }

    is_active = scaling_mode != "none"
    apply_online = is_active and scaling_apply_phase in ("online", "both")
    apply_batch = is_active and scaling_apply_phase in ("batch", "both")
    online_strategy = strategy if apply_online else None
    online_meta_lookup = gate_meta_lookup if apply_online else None
    batch_strategy = strategy if apply_batch else None
    batch_gate_indices = gate_indices if apply_batch else None
    batch_gate_metadata = gate_metadata if apply_batch else None

    trace = _init_trace()
    counters = _init_counters()
    t0 = time.time()

    tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
    _append_trace(
        trace,
        counters,
        0,
        "init",
        0.0,
        tl,
        ta,
        tea,
        step_size=0.0,
        update_norm=0.0,
        gradient_norm=0.0,
        contribution_variance=0.0,
    )

    for it in range(1, max_iterations + 1):
        if it <= switch_iteration:
            phase_iteration = it
            current_step = _krotov_step_size(
                online_step_size, phase_iteration, online_schedule, online_decay
            )
            params, diagnostics, counter_delta = _run_krotov_online_epoch(
                model, params, X_train, y_train, current_step, it,
                scaling_strategy=online_strategy,
                gate_meta_lookup=online_meta_lookup,
            )
        else:
            phase_iteration = it - switch_iteration
            current_step = _krotov_step_size(
                batch_step_size, phase_iteration, batch_schedule, batch_decay
            )
            params, diagnostics, counter_delta = _run_krotov_batch_epoch(
                model, params, X_train, y_train, current_step,
                scaling_strategy=batch_strategy,
                gate_indices=batch_gate_indices,
                gate_metadata=batch_gate_metadata,
            )

        _apply_counter_delta(counters, counter_delta)
        tl, ta, tea = _compute_metrics(model, params, X_train, y_train, X_test, y_test, counters)
        _append_trace(
            trace,
            counters,
            it,
            diagnostics["phase"],
            time.time() - t0,
            tl,
            ta,
            tea,
            step_size=diagnostics["step_size"],
            update_norm=diagnostics["update_norm"],
            gradient_norm=diagnostics["gradient_norm"],
            contribution_variance=diagnostics["contribution_variance"],
        )

        if it % 20 == 0 or it == 1 or it == switch_iteration or it == switch_iteration + 1:
            _print_progress(
                "Krotov-hybrid",
                it,
                tl,
                ta,
                tea,
                current_step,
                trace["cost_units"][-1],
            )

        if early_stopping and _should_early_stop(
            trace,
            early_stopping_patience,
            early_stopping_min_delta,
            early_stopping_warmup,
        ):
            print(f"  Krotov-hybrid early stop at step {it}: loss plateau")
            break

    return params, trace


def run_optimizer(name, model, params, X_train, y_train, X_test, y_test, config):
    """Dispatch to one named optimizer implementation.

    arg:
    - ``name``: name string.
    - ``model``: model instance.
    - ``params``: model parameter vector.
    - ``X_train``: training inputs.
    - ``y_train``: training labels.
    - ``X_test``: test inputs.
    - ``y_test``: test labels.
    - ``config``: runner configuration.

    out:
    - Optimizer result, trace, or result dictionary.
    """
    if name == "krotov_online":
        step_size, lr_schedule, decay = _resolve_krotov_settings(config, "online")
        return train_krotov_online(
            model,
            params,
            X_train,
            y_train,
            X_test,
            y_test,
            max_iterations=config.max_iterations,
            step_size=step_size,
            lr_schedule=lr_schedule,
            decay=decay,
            early_stopping=getattr(config, "early_stopping_enabled", False),
            early_stopping_patience=getattr(config, "early_stopping_patience", 0),
            early_stopping_min_delta=getattr(config, "early_stopping_min_delta", 0.0),
            early_stopping_warmup=getattr(config, "early_stopping_warmup", 0),
        )

    if name == "krotov_batch":
        step_size, lr_schedule, decay = _resolve_krotov_settings(config, "batch")
        return train_krotov_batch(
            model,
            params,
            X_train,
            y_train,
            X_test,
            y_test,
            max_iterations=config.max_iterations,
            step_size=step_size,
            lr_schedule=lr_schedule,
            decay=decay,
            early_stopping=getattr(config, "early_stopping_enabled", False),
            early_stopping_patience=getattr(config, "early_stopping_patience", 0),
            early_stopping_min_delta=getattr(config, "early_stopping_min_delta", 0.0),
            early_stopping_warmup=getattr(config, "early_stopping_warmup", 0),
        )

    if name == "krotov_minibatch":
        if config.krotov_batch_size is None:
            raise ValueError("krotov_minibatch requires config.krotov_batch_size")
        return train_krotov_minibatch(
            model,
            params,
            X_train,
            y_train,
            X_test,
            y_test,
            max_iterations=config.max_iterations,
            step_size=config.krotov_step_size,
            batch_size=config.krotov_batch_size,
            lr_schedule=config.krotov_lr_schedule,
            decay=config.krotov_decay,
            early_stopping=getattr(config, "early_stopping_enabled", False),
            early_stopping_patience=getattr(config, "early_stopping_patience", 0),
            early_stopping_min_delta=getattr(config, "early_stopping_min_delta", 0.0),
            early_stopping_warmup=getattr(config, "early_stopping_warmup", 0),
        )

    if name == "krotov_hybrid":
        online_step_size, online_schedule, online_decay = _resolve_krotov_settings(
            config, "hybrid_online"
        )
        batch_step_size, batch_schedule, batch_decay = _resolve_krotov_settings(
            config, "hybrid_batch"
        )
        return train_krotov_hybrid(
            model,
            params,
            X_train,
            y_train,
            X_test,
            y_test,
            max_iterations=config.max_iterations,
            switch_iteration=config.hybrid_switch_iteration,
            online_step_size=online_step_size,
            batch_step_size=batch_step_size,
            online_schedule=online_schedule,
            batch_schedule=batch_schedule,
            online_decay=online_decay,
            batch_decay=batch_decay,
            early_stopping=getattr(config, "early_stopping_enabled", False),
            early_stopping_patience=getattr(config, "early_stopping_patience", 0),
            early_stopping_min_delta=getattr(config, "early_stopping_min_delta", 0.0),
            early_stopping_warmup=getattr(config, "early_stopping_warmup", 0),
            scaling_mode=getattr(config, "hybrid_scaling_mode", "none"),
            scaling_apply_phase=getattr(config, "hybrid_scaling_apply_phase", "both"),
            scaling_config=getattr(config, "hybrid_scaling_config", None),
        )

    if name == "lbfgs":
        return train_lbfgs(
            model,
            params,
            X_train,
            y_train,
            X_test,
            y_test,
            max_iterations=config.lbfgs_maxiter,
            maxcor=getattr(config, "lbfgs_maxcor", 20),
            gtol=getattr(config, "lbfgs_gtol", 1e-7),
        )

    raise ValueError(f"Unknown optimizer: {name}")
