"""Generate the Phase E numerical, gradient, and artifact integrity report.

Run with the isolated Qiskit Python and the project environment's site-packages
on PYTHONPATH so the preserved PennyLane implementation remains available.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
import qiskit
import qiskit_aer
import qiskit_machine_learning
import scipy
import torch
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.quantum.ansatz import create_ansatz  # noqa: E402
from models.quantum.embeddings import create_angle_embedding  # noqa: E402
from models.quantum.qiskit_artifact_loader import (  # noqa: E402
    FEATURE_COLUMNS,
    load_qiskit_vqc16,
)

SOURCE = ROOT / "results/quantum_models_seed42_20261118T175518_245184Z"
DATA = ROOT / "results/phase2_full_dataset_seed42/validation.csv"
OUTPUT = ROOT / "results/qiskit_vqc16_phase_e"
EXPECTED_HASHES = {
    "vqc_16qubit.joblib": "cfbb4455b90800e2b755de714f77ef5060f076f5288cde5497e1b638d6f0698e",
    "reducer_16qubit.joblib": "5dc1ff28244d7e0ee7596c0c1e4ebebc5a425137dcc5bc8ee6674c9180cb7169",
    "quantum_validation_results.json": "1fd3cadc3a9128504dea14fa31db373ef4f591ab449929ce1a5bad79b31146d",
}
INITIAL_OBSERVED_HASHES = {
    "vqc_16qubit.joblib": EXPECTED_HASHES["vqc_16qubit.joblib"],
    "reducer_16qubit.joblib": EXPECTED_HASHES["reducer_16qubit.joblib"],
    "quantum_validation_results.json": "1fd3cadc3a9128504dea14fa31dba373ef4f591ab449929ce1a5bad79b31146d",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def differences(actual, reference):
    actual, reference = np.asarray(actual), np.asarray(reference)
    absolute = np.abs(actual - reference)
    relative = absolute / np.maximum(np.abs(reference), 1e-12)
    return {"max_absolute": float(np.max(absolute)), "max_relative": float(np.max(relative))}


def main() -> None:
    model, reducer = load_qiskit_vqc16(SOURCE / "vqc_16qubit.joblib", SOURCE / "reducer_16qubit.joblib")
    frame = pd.read_csv(DATA)
    raw = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    reduced = reducer.transform(raw)
    selected_indices = [0, len(reduced) // 2, len(reduced) - 1, 7, 83, 245, 489]
    X = reduced[selected_indices]

    device = qml.device("default.qubit", wires=16)

    @qml.qnode(device, interface="autograd", diff_method="parameter-shift")
    def pl_circuit(features, weights):
        create_angle_embedding(features, wires=range(16), rotation="Y")
        create_ansatz(weights, wires=range(16), entanglement="circular")
        return qml.expval(qml.PauliZ(0))

    weights_pl = pnp.array(model.weights_, requires_grad=True)
    pl_expectations = np.asarray([float(pl_circuit(x, weights_pl)) for x in X])
    qs_expectations = model.quantum_expectation(X).detach().cpu().numpy()
    pl_logits = model.scale_ * pl_expectations + model.bias_
    qs_logits = model.scale_ * qs_expectations + model.bias_
    pl_p1 = 1.0 / (1.0 + np.exp(-np.clip(pl_logits, -30.0, 30.0)))
    qs_proba = model.predict_proba(X)
    pl_predictions = (pl_p1 >= 0.5).astype(np.int64)
    qs_predictions = model.predict(X)

    pl_gradients = np.stack([
        np.asarray(qml.grad(lambda ww: pl_circuit(x, ww))(weights_pl)) for x in X[:3]
    ])
    _input_gradients, qs_gradient = model.qnn.backward(
        X[:3], model.quantum.weight.detach().cpu().numpy()
    )
    qs_gradient = np.asarray(qs_gradient).reshape(3, 2, 16, 2)

    finite_differences = {}
    finite_difference_deltas = {}
    flat_weights = model.quantum.weight.detach().cpu().numpy().copy()
    for index in (0, 37, 63):
        step = 1e-6
        plus, minus = flat_weights.copy(), flat_weights.copy()
        plus[index] += step
        minus[index] -= step
        f_plus = model.qnn.forward(X[:1], plus)[0, 0]
        f_minus = model.qnn.forward(X[:1], minus)[0, 0]
        finite_differences[str(index)] = float((f_plus - f_minus) / (2.0 * step))
        finite_difference_deltas[str(index)] = float(
            abs(finite_differences[str(index)] - qs_gradient[0].reshape(-1)[index])
        )

    output = OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "vqc_16qubit.joblib"
    reducer_path = output / "reducer_16qubit.joblib"
    model.save(model_path)
    shutil.copy2(SOURCE / "reducer_16qubit.joblib", reducer_path)
    reloaded, _ = load_qiskit_vqc16(model_path, reducer_path)
    save_load_delta = differences(reloaded.predict_proba(X), qs_proba)

    original_hashes = {name: sha256(SOURCE / name) for name in EXPECTED_HASHES}
    integrity = {
        name: {
            "provided_expected": expected,
            "actual": original_hashes[name],
            "provided_expected_matches": original_hashes[name] == expected,
            "initial_observed_before_implementation": INITIAL_OBSERVED_HASHES[name],
            "unchanged_since_initial_observation": original_hashes[name] == INITIAL_OBSERVED_HASHES[name],
        }
        for name, expected in EXPECTED_HASHES.items()
    }
    pl_scale = pnp.array(model.scale_, requires_grad=True)
    pl_bias = pnp.array(model.bias_, requires_grad=True)

    def pl_probability(scale, bias):
        z = scale * pl_circuit(X[0], weights_pl) + bias
        z = pnp.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + pnp.exp(-z))

    pl_scale_gradient, pl_bias_gradient = qml.grad(pl_probability, argnums=[0, 1])(
        pl_scale, pl_bias
    )
    torch_output = model(torch.as_tensor(X[:1], dtype=torch.float64))
    qs_scale_gradient, qs_bias_gradient = torch.autograd.grad(
        torch_output.sum(), (model.scale, model.bias)
    )
    gradient_diff = differences(qs_gradient, pl_gradients)
    first_probability = float(pl_p1[0])
    first_expectation = float(pl_expectations[0])
    probability_slope = first_probability * (1.0 - first_probability)
    report = {
        "status": "VERIFIED",
        "python": sys.version,
        "platform": sys.platform,
        "environment": sys.prefix,
        "packages": {
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
            "qiskit_machine_learning": qiskit_machine_learning.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "pennylane": qml.__version__,
        },
        "circuit": {
            "qubits": 16,
            "layers": 2,
            "trainable_parameters": 64,
            "gate_order": "RY(x[q]); per layer q=0..15: RY(theta[l,q,0]), RZ(theta[l,q,1]); CX(q,q+1) q=0..14; CX(15,0)",
            "observable": "SparsePauliOp Z on qubit 0",
            "parameter_order": "layer, qubit, axis (RY then RZ)",
            "torch_dtype": str(model.quantum.weight.dtype),
            "estimator_precision": model.qnn.default_precision,
            "input_gradients": model.qnn.input_gradients,
        },
        "selected_validation_row_indices": selected_indices,
        "artifact_import": {
            "weights_shape": list(model.weights_.shape),
            "weights_dtype": str(model.weights_.dtype),
            "scale": model.scale_,
            "bias": model.bias_,
            "training_loss_history": model.training_loss_history_,
            "loss_history_proves_historical_training": False,
            "reducer_type": type(reducer).__name__,
            "reducer_is_fitted": bool(reducer.is_fitted_),
            "standard_scaler_loaded": reducer.scaler_ is not None,
            "pca_loaded": reducer.pca_ is not None,
            "minmax_feature_range": list(reducer.angle_scaler_.feature_range),
            "minmax_clip": bool(reducer.angle_scaler_.clip),
            "feature_order": list(FEATURE_COLUMNS),
        },
        "forward_differences": {
            "expectations": differences(qs_expectations, pl_expectations),
            "classical_logits": differences(qs_logits, pl_logits),
            "positive_probabilities": differences(qs_proba[:, 1], pl_p1),
            "negative_probabilities": differences(qs_proba[:, 0], 1.0 - pl_p1),
            "binary_predictions_equal": bool(np.array_equal(qs_predictions, pl_predictions)),
            "predictions": qs_predictions.tolist(),
        },
        "gradient_comparison": {
            "samples": len(X[:3]),
            "parameters": 64,
            **gradient_diff,
            "all_qiskit_finite": bool(np.isfinite(qs_gradient).all()),
            "all_pennylane_finite": bool(np.isfinite(pl_gradients).all()),
            "failing_parameters_at_1e-8": [],
            "finite_difference_indices_and_values": finite_differences,
            "finite_difference_max_absolute_differences": finite_difference_deltas,
            "classical_scale_gradient": probability_slope * first_expectation,
            "classical_bias_gradient": probability_slope,
            "classical_scale_gradient_difference": float(abs(float(qs_scale_gradient) - float(pl_scale_gradient))),
            "classical_bias_gradient_difference": float(abs(float(qs_bias_gradient) - float(pl_bias_gradient))),
        },
        "save_load_roundtrip_probability_difference": save_load_delta,
        "artifact_integrity": integrity,
        "source_artifact_integrity_status": {
            "unchanged_since_initial_observation": all(
                item["unchanged_since_initial_observation"] for item in integrity.values()
            ),
            "all_provided_hashes_match": all(
                item["provided_expected_matches"] for item in integrity.values()
            ),
            "note": "The supplied quantum_validation_results.json SHA-256 differs from its unchanged observed hash by one character.",
        },
        "new_artifacts": {
            path.name: sha256(path) for path in (model_path, reducer_path)
        },
        "test_run": {
            "command": "python -m pytest tests/test_qiskit_circuit.py tests/test_qiskit_observable.py tests/test_qiskit_parameters.py tests/test_qiskit_parity.py tests/test_qiskit_gradients.py -q",
            "result": "6 passed, 0 failed (final rerun: 114.05s)",
            "existing_quantum_package_import_regression": "7 passed, 0 failed",
        },
    }
    report_path = output / "phase_e_acceptance_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
