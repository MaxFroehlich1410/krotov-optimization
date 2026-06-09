#!/usr/bin/env python3
"""Optimizer sweeps for a Romero-style H2 quantum autoencoder."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
MPLCONFIGDIR = os.path.join(REPO_ROOT, ".mplconfig")
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)
os.makedirs(MPLCONFIGDIR, exist_ok=True)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from datasets import generate_h2_autoencoder_dataset
from optimizers.autoencoder import TRACE_FIELDS, run_autoencoder_optimizer
from qml_models.variants.h2_quantum_autoencoder import H2QuantumAutoencoderModel


RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results")
DEFAULT_CACHE = os.path.join(SCRIPT_DIR, ".cache", "h2_autoencoder_sto3g_50.npz")
OPTIMIZER_ORDER = (
    "baseline_no_encoder",
    "baseline_zero_params",
    "baseline_random_init",
    "baseline_n_layers1_zero",
    "lbfgs_native",
    "krotov_online",
    "krotov_batch",
    "krotov_hybrid",
    "samplewise_sgd",
    "pennylane_adam",
    "pennylane_adagrad",
    "pennylane_gradient_descent",
    "pennylane_momentum",
    "pennylane_nesterov",
    "pennylane_rmsprop",
    "pennylane_spsa",
)
OPTIMIZER_LABELS = {
    "baseline_no_encoder": "No Encoder Baseline",
    "baseline_zero_params": "Zero-Parameter Baseline",
    "baseline_random_init": "Random-Init Baseline",
    "baseline_n_layers1_zero": "1-Layer Zero Baseline",
    "lbfgs_native": "Native L-BFGS-B",
    "krotov_online": "Online Krotov",
    "krotov_batch": "Batch Krotov",
    "krotov_hybrid": "Hybrid Krotov",
    "samplewise_sgd": "Sample-wise SGD",
    "pennylane_adam": "PennyLane Adam",
    "pennylane_adagrad": "PennyLane Adagrad",
    "pennylane_gradient_descent": "PennyLane Gradient Descent",
    "pennylane_momentum": "PennyLane Momentum",
    "pennylane_nesterov": "PennyLane Nesterov",
    "pennylane_rmsprop": "PennyLane RMSProp",
    "pennylane_spsa": "PennyLane SPSA",
}
BASELINE_OPTIMIZERS = {
    "baseline_no_encoder",
    "baseline_zero_params",
    "baseline_random_init",
    "baseline_n_layers1_zero",
}
SWEEP_GRIDS = {
    "baseline_no_encoder": OrderedDict(),
    "baseline_zero_params": OrderedDict(),
    "baseline_random_init": OrderedDict(),
    "baseline_n_layers1_zero": OrderedDict(),
    "krotov_online": OrderedDict([("step_size", [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])]),
    "krotov_batch": OrderedDict([("step_size", [0.1, 0.3, 0.5, 1.0, 2.0, 3.0])]),
    "krotov_hybrid": OrderedDict(
        [
            ("switch_iteration", [5, 10, 15]),
            ("online_step_size", [0.1, 0.3, 0.5]),
            ("batch_step_size", [0.5, 1.0, 2.0]),
        ]
    ),
    "samplewise_sgd": OrderedDict([("step_size", [0.01, 0.03, 0.1, 0.2, 0.3, 0.5])]),
    "lbfgs_native": OrderedDict([("maxcor", [10, 20]), ("gtol", [1e-6, 1e-7])]),
    "pennylane_adam": OrderedDict([("learning_rate", [0.01, 0.03, 0.1])]),
    "pennylane_adagrad": OrderedDict([("learning_rate", [0.03, 0.1, 0.3])]),
    "pennylane_gradient_descent": OrderedDict([("learning_rate", [0.01, 0.03, 0.1, 0.3])]),
    "pennylane_momentum": OrderedDict([("learning_rate", [0.01, 0.03, 0.1]), ("momentum", [0.8, 0.9])]),
    "pennylane_nesterov": OrderedDict([("learning_rate", [0.01, 0.03, 0.1]), ("momentum", [0.8, 0.9])]),
    "pennylane_rmsprop": OrderedDict([("learning_rate", [0.01, 0.03, 0.1]), ("decay", [0.9, 0.99])]),
    "pennylane_spsa": OrderedDict([("c", [0.05, 0.1, 0.2]), ("a", [0.02, 0.05, 0.1]), ("alpha", [0.602, 1.0])]),
}
QUICK_SWEEP_GRIDS = {
    "krotov_online": OrderedDict([("step_size", [0.3])]),
    "krotov_batch": OrderedDict([("step_size", [1.0])]),
    "krotov_hybrid": OrderedDict(
        [
            ("switch_iteration", [1]),
            ("online_step_size", [0.3]),
            ("batch_step_size", [1.0]),
        ]
    ),
    "samplewise_sgd": OrderedDict([("step_size", [0.3])]),
    "lbfgs_native": OrderedDict([("maxcor", [10]), ("gtol", [1e-6])]),
    "pennylane_adam": OrderedDict([("learning_rate", [0.1])]),
    "pennylane_adagrad": OrderedDict([("learning_rate", [0.3])]),
    "pennylane_gradient_descent": OrderedDict([("learning_rate", [0.3])]),
    "pennylane_momentum": OrderedDict([("learning_rate", [0.1]), ("momentum", [0.9])]),
    "pennylane_nesterov": OrderedDict([("learning_rate", [0.1]), ("momentum", [0.9])]),
    "pennylane_rmsprop": OrderedDict([("learning_rate", [0.1]), ("decay", [0.9])]),
    "pennylane_spsa": OrderedDict([("c", [0.1]), ("a", [0.1]), ("alpha", [0.602])]),
}


@dataclass(frozen=True)
class AutoencoderOptimizerConfig:
    max_iterations: int = 20
    krotov_online_step_size: float = 0.1
    krotov_batch_step_size: float = 0.3
    hybrid_switch_iteration: int = 10
    hybrid_online_step_size: float = 0.1
    hybrid_batch_step_size: float = 0.3
    samplewise_sgd_step_size: float = 0.03
    lbfgs_maxiter: int = 20
    lbfgs_maxcor: int = 20
    lbfgs_gtol: float = 1e-7


@dataclass(frozen=True)
class SweepConfig:
    optimizers: list[str]
    seeds: list[int]
    n_qubits: int
    n_layers: int
    n_geometries: int
    n_train: int
    n_validation: int
    n_test: int
    bond_min: float
    bond_max: float
    basis_name: str
    max_iterations: int
    num_shards: int
    shard_index: int
    results_root: str


class PennyLaneH2AutoencoderModel:
    """PennyLane mirror of the native H2 autoencoder circuit."""

    def __init__(self, n_layers=4, interface="autograd"):
        import pennylane as qml

        self.native_reference = H2QuantumAutoencoderModel(n_layers=n_layers)
        self.n_qubits = 4
        self.n_layers = int(n_layers)
        self.n_params = self.native_reference.n_params
        self.weights_shape = self.native_reference.weights_shape
        self.dev = qml.device("default.qubit", wires=self.n_qubits)

        @qml.qnode(self.dev, interface=interface)
        def circuit(input_state, params):
            weights = qml.math.reshape(params, self.weights_shape)
            qml.StatePrep(input_state, wires=range(4))
            for layer in range(self.n_layers):
                for qubit in range(4):
                    qml.RZ(weights[layer, qubit, 0], wires=qubit)
                    qml.RY(weights[layer, qubit, 1], wires=qubit)
                    qml.RZ(weights[layer, qubit, 2], wires=qubit)
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[1, 2])
                qml.CNOT(wires=[2, 3])
                qml.CNOT(wires=[3, 0])
            return qml.expval(qml.Projector([0, 0], wires=[2, 3]))

        self.circuit = circuit

    def init_params(self, seed=0):
        return self.native_reference.init_params(seed=seed)

    def trash_fidelity(self, params, input_state):
        from pennylane import numpy as pnp

        return self.circuit(
            pnp.array(input_state, dtype=complex, requires_grad=False),
            pnp.array(params, dtype=float, requires_grad=getattr(params, "requires_grad", False)),
        )

    def loss(self, params, states):
        import pennylane as qml

        losses = [
            1.0 - self.trash_fidelity(params, state)
            for state in np.asarray(states, dtype=complex)
        ]
        return qml.math.mean(qml.math.stack(losses))


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizers", nargs="+", choices=OPTIMIZER_ORDER, default=list(OPTIMIZER_ORDER))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--bond-min", type=float, default=0.5)
    parser.add_argument("--bond-max", type=float, default=2.5)
    parser.add_argument("--n-geometries", type=int, default=50)
    parser.add_argument("--n-train", type=int, default=6)
    parser.add_argument("--basis-name", default="sto-3g")
    parser.add_argument("--cache-path", default=DEFAULT_CACHE)
    parser.add_argument("--force-regenerate-data", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--results-root", default=RESULTS_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        if "--seeds" not in sys.argv and args.seeds == [0, 1, 2]:
            args.seeds = [0]
        if "--max-iterations" not in sys.argv:
            args.max_iterations = min(args.max_iterations, 2)
    return args


def _timestamped_dir(results_root, run_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = run_name or "h2_autoencoder_optimizer_sweeps"
    path = os.path.join(results_root, f"{timestamp}_{suffix}")
    os.makedirs(path, exist_ok=False)
    return path


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, complex):
        return [float(value.real), float(value.imag)]
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _save_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _serialize_trace(trace):
    return {
        key: [str(v) if key == "phase" else float(v) for v in values]
        for key, values in trace.items()
    }


def _single_point_trace(metrics, phase, wall_time=0.0, cost_units=0):
    trace = {key: [] for key in TRACE_FIELDS}
    trace["loss"].append(float(metrics["final_loss"]))
    trace["train_trash_fidelity"].append(float(metrics["final_train_trash_fidelity"]))
    trace["validation_trash_fidelity"].append(float(metrics["final_validation_trash_fidelity"]))
    trace["test_trash_fidelity"].append(float(metrics["final_test_trash_fidelity"]))
    trace["train_reconstruction_fidelity"].append(float(metrics["final_train_reconstruction_fidelity"]))
    trace["validation_reconstruction_fidelity"].append(float(metrics["final_validation_reconstruction_fidelity"]))
    trace["test_reconstruction_fidelity"].append(float(metrics["final_test_reconstruction_fidelity"]))
    trace["step"].append(0)
    trace["phase"].append(str(phase))
    trace["wall_time"].append(float(wall_time))
    trace["func_evals"].append(int(cost_units))
    trace["grad_evals"].append(0)
    trace["sample_forward_passes"].append(0)
    trace["sample_backward_passes"].append(0)
    trace["full_loss_evaluations"].append(0)
    trace["gradient_evaluations"].append(0)
    trace["cost_units"].append(int(cost_units))
    trace["step_size"].append(0.0)
    trace["update_norm"].append(0.0)
    trace["gradient_norm"].append(0.0)
    trace["contribution_variance"].append(0.0)
    return trace


def _expand_grid(grid):
    if not grid:
        return [{}]
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[key] for key in keys))]


def _build_jobs(args):
    jobs = []
    for optimizer in args.optimizers:
        grid = QUICK_SWEEP_GRIDS.get(optimizer, SWEEP_GRIDS[optimizer]) if args.quick else SWEEP_GRIDS[optimizer]
        for hp in _expand_grid(grid):
            for seed in args.seeds:
                jobs.append({"optimizer": optimizer, "hp": hp, "seed": int(seed)})
    return jobs


def _hp_key(hp):
    parts = []
    for key, value in hp.items():
        parts.append(f"{key}={value:.12g}" if isinstance(value, float) else f"{key}={value}")
    return "|".join(parts)


def _hp_label(hp):
    return ", ".join(f"{key}={value}" for key, value in hp.items()) or "default"


def _native_config(optimizer, hp, args):
    kwargs = {"max_iterations": args.max_iterations, "lbfgs_maxiter": args.max_iterations}
    if optimizer == "krotov_online":
        kwargs["krotov_online_step_size"] = float(hp["step_size"])
    elif optimizer == "krotov_batch":
        kwargs["krotov_batch_step_size"] = float(hp["step_size"])
    elif optimizer == "krotov_hybrid":
        kwargs.update(
            hybrid_switch_iteration=int(hp["switch_iteration"]),
            hybrid_online_step_size=float(hp["online_step_size"]),
            hybrid_batch_step_size=float(hp["batch_step_size"]),
        )
    elif optimizer == "samplewise_sgd":
        kwargs["samplewise_sgd_step_size"] = float(hp["step_size"])
    elif optimizer == "lbfgs_native":
        kwargs.update(lbfgs_maxcor=int(hp["maxcor"]), lbfgs_gtol=float(hp["gtol"]))
    return AutoencoderOptimizerConfig(**kwargs)


def _final_metrics(model, params, dataset):
    test_mean_energy_error, test_max_energy_error = model.mean_decoded_energy_error(
        params,
        dataset.test_states,
        dataset.test_hamiltonians,
        dataset.test_energies,
    )
    return {
        "final_loss": model.loss(params, dataset.train_states),
        "final_train_trash_fidelity": model.mean_trash_fidelity(params, dataset.train_states),
        "final_validation_trash_fidelity": model.mean_trash_fidelity(params, dataset.validation_states),
        "final_test_trash_fidelity": model.mean_trash_fidelity(params, dataset.test_states),
        "final_train_reconstruction_fidelity": model.mean_reconstruction_fidelity(params, dataset.train_states),
        "final_validation_reconstruction_fidelity": model.mean_reconstruction_fidelity(params, dataset.validation_states),
        "final_test_reconstruction_fidelity": model.mean_reconstruction_fidelity(params, dataset.test_states),
        "mean_test_decoded_energy_error": test_mean_energy_error,
        "max_test_decoded_energy_error": test_max_energy_error,
    }


def _identity_reset_density(input_state):
    tensor = np.asarray(input_state, dtype=complex).reshape(2, 2, 2, 2)
    latent_rho = np.tensordot(tensor, tensor.conj(), axes=([2, 3], [2, 3])).reshape(4, 4)
    trash_zero = np.zeros((4, 4), dtype=complex)
    trash_zero[0, 0] = 1.0
    return np.kron(latent_rho, trash_zero)


def _mean_identity_trash_fidelity(model, states):
    states_arr = np.asarray(states, dtype=complex)
    return float(np.mean([np.real(state.conj() @ model.trash_projector @ state) for state in states_arr]))


def _mean_identity_reconstruction_fidelity(states):
    states_arr = np.asarray(states, dtype=complex)
    fids = []
    for state in states_arr:
        rho_rec = _identity_reset_density(state)
        fids.append(float(np.clip(np.real(state.conj() @ rho_rec @ state), 0.0, 1.0)))
    return float(np.mean(fids))


def _identity_energy_errors(states, hamiltonians, ground_energies):
    errors = []
    for state, hamiltonian, energy in zip(states, hamiltonians, ground_energies):
        rho_rec = _identity_reset_density(state)
        decoded_energy = np.real(np.trace(np.asarray(hamiltonian, dtype=complex) @ rho_rec))
        errors.append(float(abs(decoded_energy - float(energy))))
    return float(np.mean(errors)), float(np.max(errors))


def _no_encoder_metrics(dataset):
    model = H2QuantumAutoencoderModel(n_layers=1)
    test_mean_energy_error, test_max_energy_error = _identity_energy_errors(
        dataset.test_states,
        dataset.test_hamiltonians,
        dataset.test_energies,
    )
    train_trash_fidelity = _mean_identity_trash_fidelity(model, dataset.train_states)
    return {
        "final_loss": float(1.0 - train_trash_fidelity),
        "final_train_trash_fidelity": train_trash_fidelity,
        "final_validation_trash_fidelity": _mean_identity_trash_fidelity(model, dataset.validation_states),
        "final_test_trash_fidelity": _mean_identity_trash_fidelity(model, dataset.test_states),
        "final_train_reconstruction_fidelity": _mean_identity_reconstruction_fidelity(dataset.train_states),
        "final_validation_reconstruction_fidelity": _mean_identity_reconstruction_fidelity(dataset.validation_states),
        "final_test_reconstruction_fidelity": _mean_identity_reconstruction_fidelity(dataset.test_states),
        "mean_test_decoded_energy_error": test_mean_energy_error,
        "max_test_decoded_energy_error": test_max_energy_error,
    }


def _run_baseline(optimizer, seed, args, dataset):
    start = time.time()
    if optimizer == "baseline_no_encoder":
        metrics = _no_encoder_metrics(dataset)
        initial_params = []
        final_params = []
        n_layers = 0
        phase = "no_encoder"
    elif optimizer == "baseline_zero_params":
        model = H2QuantumAutoencoderModel(n_layers=args.n_layers)
        params = np.zeros(model.n_params, dtype=float)
        metrics = _final_metrics(model, params, dataset)
        initial_params = params.tolist()
        final_params = params.tolist()
        n_layers = int(args.n_layers)
        phase = "zero_params"
    elif optimizer == "baseline_random_init":
        model = H2QuantumAutoencoderModel(n_layers=args.n_layers)
        params = model.init_params(seed=seed)
        metrics = _final_metrics(model, params, dataset)
        initial_params = params.tolist()
        final_params = params.tolist()
        n_layers = int(args.n_layers)
        phase = "random_init"
    elif optimizer == "baseline_n_layers1_zero":
        model = H2QuantumAutoencoderModel(n_layers=1)
        params = np.zeros(model.n_params, dtype=float)
        metrics = _final_metrics(model, params, dataset)
        initial_params = params.tolist()
        final_params = params.tolist()
        n_layers = 1
        phase = "n_layers1_zero"
    else:
        raise ValueError(f"Unknown baseline optimizer: {optimizer}")

    wall = time.time() - start
    result = {
        "optimizer": optimizer,
        "seed": int(seed),
        "wall_time_total": float(wall),
        "initial_params": initial_params,
        "final_params": final_params,
        "trace": _serialize_trace(_single_point_trace(metrics, phase, wall_time=wall, cost_units=0)),
        "baseline": True,
        "effective_n_layers": int(n_layers),
    }
    result.update(metrics)
    return result


def _run_native(optimizer, seed, hp, args, dataset):
    model = H2QuantumAutoencoderModel(n_layers=args.n_layers)
    init_params = model.init_params(seed=seed)
    config = _native_config(optimizer, hp, args)
    start = time.time()
    final_params, trace = run_autoencoder_optimizer(
        optimizer,
        model,
        init_params.copy(),
        dataset.train_states,
        dataset.validation_states,
        dataset.test_states,
        config,
    )
    wall = time.time() - start
    result = {
        "optimizer": optimizer,
        "seed": int(seed),
        "wall_time_total": float(wall),
        "initial_params": init_params.tolist(),
        "final_params": np.asarray(final_params, dtype=float).tolist(),
        "trace": _serialize_trace(trace),
    }
    result.update(_final_metrics(model, final_params, dataset))
    return result


def _pennylane_optimizer(optimizer_name, hp, max_iterations):
    import pennylane as qml

    if optimizer_name == "pennylane_adam":
        return qml.AdamOptimizer(stepsize=float(hp["learning_rate"]))
    if optimizer_name == "pennylane_adagrad":
        return qml.AdagradOptimizer(stepsize=float(hp["learning_rate"]))
    if optimizer_name == "pennylane_gradient_descent":
        return qml.GradientDescentOptimizer(stepsize=float(hp["learning_rate"]))
    if optimizer_name == "pennylane_momentum":
        return qml.MomentumOptimizer(stepsize=float(hp["learning_rate"]), momentum=float(hp["momentum"]))
    if optimizer_name == "pennylane_nesterov":
        return qml.NesterovMomentumOptimizer(stepsize=float(hp["learning_rate"]), momentum=float(hp["momentum"]))
    if optimizer_name == "pennylane_rmsprop":
        return qml.RMSPropOptimizer(stepsize=float(hp["learning_rate"]), decay=float(hp["decay"]))
    if optimizer_name == "pennylane_spsa":
        return qml.SPSAOptimizer(
            maxiter=int(max_iterations),
            c=float(hp["c"]),
            a=float(hp["a"]),
            alpha=float(hp["alpha"]),
        )
    raise ValueError(f"Unknown PennyLane optimizer: {optimizer_name}")


def _run_pennylane(optimizer, seed, hp, args, dataset):
    import pennylane as qml
    from pennylane import numpy as pnp

    native = H2QuantumAutoencoderModel(n_layers=args.n_layers)
    model = PennyLaneH2AutoencoderModel(n_layers=args.n_layers)
    init_params = native.init_params(seed=seed)
    native_loss = native.loss(init_params, dataset.train_states)
    pl_loss = float(model.loss(pnp.array(init_params, requires_grad=True), dataset.train_states))
    if not np.allclose(native_loss, pl_loss, atol=1e-8, rtol=1e-8):
        raise RuntimeError(f"Native/PennyLane initial loss mismatch: {native_loss} vs {pl_loss}")

    params = pnp.array(init_params, dtype=float, requires_grad=True)
    opt = _pennylane_optimizer(optimizer, hp, args.max_iterations)
    cost_fn = lambda p: model.loss(p, dataset.train_states)
    grad_fn = qml.grad(cost_fn)
    trace = {key: [] for key in TRACE_FIELDS}
    start = time.time()

    def append(step, phase, step_size=np.nan, update_norm=np.nan, gradient_norm=np.nan):
        native_params = np.asarray(params, dtype=float)
        metrics = _final_metrics(native, native_params, dataset)
        trace["loss"].append(float(metrics["final_loss"]))
        trace["train_trash_fidelity"].append(float(metrics["final_train_trash_fidelity"]))
        trace["validation_trash_fidelity"].append(float(metrics["final_validation_trash_fidelity"]))
        trace["test_trash_fidelity"].append(float(metrics["final_test_trash_fidelity"]))
        trace["train_reconstruction_fidelity"].append(float(metrics["final_train_reconstruction_fidelity"]))
        trace["validation_reconstruction_fidelity"].append(float(metrics["final_validation_reconstruction_fidelity"]))
        trace["test_reconstruction_fidelity"].append(float(metrics["final_test_reconstruction_fidelity"]))
        trace["step"].append(float(step))
        trace["phase"].append(str(phase))
        trace["wall_time"].append(float(time.time() - start))
        cost_units = int(2 * len(dataset.train_states) * max(step, 0))
        trace["sample_forward_passes"].append(cost_units // 2)
        trace["sample_backward_passes"].append(cost_units // 2)
        trace["full_loss_evaluations"].append(int(max(step, 0)))
        trace["gradient_evaluations"].append(int(max(step, 0)))
        trace["cost_units"].append(cost_units)
        trace["func_evals"].append(cost_units)
        trace["grad_evals"].append(int(max(step, 0)))
        trace["step_size"].append(float(step_size))
        trace["update_norm"].append(float(update_norm))
        trace["gradient_norm"].append(float(gradient_norm))
        trace["contribution_variance"].append(float(np.nan))

    append(0, "init", 0.0, 0.0, 0.0)
    for step in range(1, args.max_iterations + 1):
        previous = np.asarray(params, dtype=float).copy()
        if optimizer == "pennylane_spsa":
            params, _ = opt.step_and_cost(cost_fn, params)
            grad_norm = np.nan
        else:
            grad = grad_fn(params)
            params, _ = opt.step_and_cost(cost_fn, params, grad_fn=grad_fn)
            grad_norm = float(np.linalg.norm(np.asarray(grad, dtype=float)))
        append(
            step,
            optimizer.replace("pennylane_", ""),
            hp.get("learning_rate", hp.get("a", np.nan)),
            float(np.linalg.norm(np.asarray(params, dtype=float) - previous)),
            grad_norm,
        )

    final_params = np.asarray(params, dtype=float)
    result = {
        "optimizer": optimizer,
        "seed": int(seed),
        "wall_time_total": float(time.time() - start),
        "initial_params": init_params.tolist(),
        "final_params": final_params.tolist(),
        "trace": _serialize_trace(trace),
    }
    result.update(_final_metrics(native, final_params, dataset))
    return result


def _run_single(job, args, dataset):
    optimizer = job["optimizer"]
    seed = job["seed"]
    hp = job["hp"]
    if optimizer in BASELINE_OPTIMIZERS:
        result = _run_baseline(optimizer, seed, args, dataset)
    elif optimizer in {"lbfgs_native", "krotov_online", "krotov_batch", "krotov_hybrid", "samplewise_sgd"}:
        result = _run_native(optimizer, seed, hp, args, dataset)
    else:
        result = _run_pennylane(optimizer, seed, hp, args, dataset)
    result.update(
        {
            "hp": dict(hp),
            "hp_key": _hp_key(hp),
            "hp_label": _hp_label(hp),
            "n_layers": int(result.get("effective_n_layers", args.n_layers)),
            "dataset_metadata": dict(dataset.metadata),
            "train_bond_lengths": dataset.train_bond_lengths.tolist(),
            "validation_bond_lengths": dataset.validation_bond_lengths.tolist(),
            "test_bond_lengths": dataset.test_bond_lengths.tolist(),
        }
    )
    return result


def _best_score(runs):
    return (
        np.mean([1.0 - row["final_validation_trash_fidelity"] for row in runs]),
        np.mean([1.0 - row["final_validation_reconstruction_fidelity"] for row in runs]),
        np.mean([row["wall_time_total"] for row in runs]),
    )


def _final_trace_value(row, field, default=np.nan):
    values = row.get("trace", {}).get(field, [])
    if not values:
        return default
    return values[-1]


def _summary_stats(values):
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
    }


def summarize_results(results, optimizers):
    summaries = OrderedDict()
    for optimizer in optimizers:
        grouped = OrderedDict()
        for row in results:
            if row["optimizer"] == optimizer:
                grouped.setdefault(row["hp_key"], []).append(row)
        rows = []
        for hp_key, runs in grouped.items():
            score = _best_score(runs)
            validation_trash = [1.0 - r["final_validation_trash_fidelity"] for r in runs]
            validation_reconstruction = [1.0 - r["final_validation_reconstruction_fidelity"] for r in runs]
            test_trash = [1.0 - r["final_test_trash_fidelity"] for r in runs]
            test_reconstruction = [1.0 - r["final_test_reconstruction_fidelity"] for r in runs]
            test_energy_error = [r["mean_test_decoded_energy_error"] for r in runs]
            cost_units = [_final_trace_value(r, "cost_units", 0.0) for r in runs]
            rows.append(
                {
                    "hp_key": hp_key,
                    "hp": dict(runs[0]["hp"]),
                    "n_runs": len(runs),
                    "validation_trash_infidelity_mean": float(score[0]),
                    "validation_trash_infidelity_median": _summary_stats(validation_trash)["median"],
                    "validation_trash_infidelity_q25": _summary_stats(validation_trash)["q25"],
                    "validation_trash_infidelity_q75": _summary_stats(validation_trash)["q75"],
                    "validation_reconstruction_infidelity_mean": float(score[1]),
                    "validation_reconstruction_infidelity_median": _summary_stats(validation_reconstruction)["median"],
                    "validation_reconstruction_infidelity_q25": _summary_stats(validation_reconstruction)["q25"],
                    "validation_reconstruction_infidelity_q75": _summary_stats(validation_reconstruction)["q75"],
                    "wall_time_mean": float(score[2]),
                    "cost_units_final_mean": _summary_stats(cost_units)["mean"],
                    "cost_units_final_median": _summary_stats(cost_units)["median"],
                    "test_trash_infidelity_mean": _summary_stats(test_trash)["mean"],
                    "test_trash_infidelity_median": _summary_stats(test_trash)["median"],
                    "test_trash_infidelity_q25": _summary_stats(test_trash)["q25"],
                    "test_trash_infidelity_q75": _summary_stats(test_trash)["q75"],
                    "test_reconstruction_infidelity_mean": _summary_stats(test_reconstruction)["mean"],
                    "test_reconstruction_infidelity_median": _summary_stats(test_reconstruction)["median"],
                    "test_reconstruction_infidelity_q25": _summary_stats(test_reconstruction)["q25"],
                    "test_reconstruction_infidelity_q75": _summary_stats(test_reconstruction)["q75"],
                    "test_decoded_energy_error_mean": _summary_stats(test_energy_error)["mean"],
                    "test_decoded_energy_error_median": _summary_stats(test_energy_error)["median"],
                    "test_decoded_energy_error_q25": _summary_stats(test_energy_error)["q25"],
                    "test_decoded_energy_error_q75": _summary_stats(test_energy_error)["q75"],
                }
            )
        rows.sort(key=lambda row: (row["validation_trash_infidelity_mean"], row["validation_reconstruction_infidelity_mean"], row["wall_time_mean"]))
        summaries[optimizer] = {
            "optimizer": optimizer,
            "label": OPTIMIZER_LABELS[optimizer],
            "n_configs": len(rows),
            "best": rows[0] if rows else None,
            "all_configs": rows,
        }
    return summaries


def _write_report(path, config, summaries):
    lines = [
        "# H2 Quantum Autoencoder Optimizer Sweep",
        "",
        "Romero-style unsupervised autoencoder benchmark. The original Romero-Olson-Aspuru-Guzik experiment used STO-6G; this repository uses a reproducible STO-3G adaptation supported by the current PennyLane setup.",
        "",
        "Hyperparameters are selected by validation trash infidelity, then validation reconstruction infidelity, then wall time. Final test metrics are reported only after selection.",
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(asdict(config), indent=2),
        "```",
        "",
        "## Best Configurations",
        "",
        "| Optimizer | Validation trash infidelity | Validation reconstruction infidelity | Test trash infidelity | Test reconstruction infidelity | Test energy error | Cost units | Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for optimizer in config.optimizers:
        best = summaries[optimizer]["best"]
        if best is None:
            continue
        lines.append(
            f"| {OPTIMIZER_LABELS[optimizer]} | {best['validation_trash_infidelity_mean']:.6g} | "
            f"{best['validation_reconstruction_infidelity_mean']:.6g} | "
            f"{best['test_trash_infidelity_mean']:.6g} | {best['test_reconstruction_infidelity_mean']:.6g} | "
            f"{best['test_decoded_energy_error_mean']:.6g} | {best['cost_units_final_mean']:.6g} | "
            f"{best['wall_time_mean']:.3f} |"
        )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _checkpoint(results_dir, config, results, completed_jobs, total_jobs):
    summaries = summarize_results(results, config.optimizers)
    _save_json(os.path.join(results_dir, "raw_results.json"), results)
    _save_json(
        os.path.join(results_dir, "summary.json"),
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "config": asdict(config),
            "progress": {"completed_jobs": completed_jobs, "total_jobs": total_jobs},
            "sweep_grids": {key: {k: list(v) for k, v in SWEEP_GRIDS[key].items()} for key in config.optimizers},
            "summaries": summaries,
        },
    )
    _write_report(os.path.join(results_dir, "experiment.md"), config, summaries)


def main():
    args = _parse_args()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive.")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards.")
    os.makedirs(args.results_root, exist_ok=True)
    results_dir = _timestamped_dir(args.results_root, args.run_name)
    dataset = generate_h2_autoencoder_dataset(
        bond_min=args.bond_min,
        bond_max=args.bond_max,
        n_geometries=args.n_geometries,
        n_train=args.n_train,
        basis_name=args.basis_name,
        cache_path=args.cache_path,
        force_regenerate=args.force_regenerate_data,
    )
    config = SweepConfig(
        optimizers=list(args.optimizers),
        seeds=list(args.seeds),
        n_qubits=4,
        n_layers=args.n_layers,
        n_geometries=args.n_geometries,
        n_train=len(dataset.train_states),
        n_validation=len(dataset.validation_states),
        n_test=len(dataset.test_states),
        bond_min=args.bond_min,
        bond_max=args.bond_max,
        basis_name=args.basis_name,
        max_iterations=args.max_iterations,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        results_root=args.results_root,
    )
    all_jobs = _build_jobs(args)
    shard_jobs = [job for idx, job in enumerate(all_jobs) if idx % args.num_shards == args.shard_index]
    print(
        f"H2 autoencoder sweep | geometries={args.n_geometries} train={len(dataset.train_states)} "
        f"validation={len(dataset.validation_states)} test={len(dataset.test_states)} "
        f"shard={args.shard_index + 1}/{args.num_shards} jobs={len(shard_jobs)}"
    )
    results = []
    _checkpoint(results_dir, config, results, 0, len(shard_jobs))
    for completed, job in enumerate(shard_jobs, start=1):
        print(f"  [{completed}/{len(shard_jobs)}] {OPTIMIZER_LABELS[job['optimizer']]} | {_hp_label(job['hp'])} | seed={job['seed']}", flush=True)
        result = _run_single(job, args, dataset)
        results.append(result)
        print(
            f"       loss={result['final_loss']:.6f} "
            f"val_trash_inf={1.0 - result['final_validation_trash_fidelity']:.3e} "
            f"test_rec_inf={1.0 - result['final_test_reconstruction_fidelity']:.3e} "
            f"wall={result['wall_time_total']:.2f}s",
            flush=True,
        )
        _checkpoint(results_dir, config, results, completed, len(shard_jobs))
    print(f"Saved H2 autoencoder sweep shard to {results_dir}/")


if __name__ == "__main__":
    main()
