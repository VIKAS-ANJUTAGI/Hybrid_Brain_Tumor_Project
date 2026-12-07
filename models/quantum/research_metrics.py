"""Quantum architecture extraction and inference benchmarking for the dashboard."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit.primitives import StatevectorEstimator

from backend.dataset_builder import feature_columns
from models.quantum.qiskit_artifact_loader import load_frozen_qiskit_vqc16
from models.quantum.qiskit_vqc import load_qiskit_vqc_with_reducer


ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_RESULTS = ROOT / "results" / "phase_k1_quantum_execution_benchmark.json"
MODEL_IDS = ("vqc_2", "vqc_4", "vqc_8", "qiskit_vqc_16")
MODEL_LABELS = {
    "vqc_2": "Qiskit VQC-2",
    "vqc_4": "Qiskit VQC-4",
    "vqc_8": "Qiskit VQC-8",
    "qiskit_vqc_16": "Qiskit VQC-16",
}


def _saved_pair(root: Path, model_id: str):
    if model_id == "qiskit_vqc_16":
        model_path = (
            root
            / "results"
            / "phase_f_qiskit_vqc16"
            / "phase_f2_final_test_evaluation"
            / "frozen_candidate"
            / "qiskit_vqc16.joblib"
        )
        reducer_path = model_path.with_name("reducer_16qubit.joblib")
        return load_frozen_qiskit_vqc16(model_path, reducer_path)

    qubits = int(model_id.removeprefix("vqc_"))
    directory = root / "results" / "phase_j_qiskit_migration_20261127"
    return load_qiskit_vqc_with_reducer(
        directory / f"vqc_{qubits}qubit.joblib",
        directory / f"reducer_{qubits}qubit.joblib",
    )


def _training_metadata(root: Path, model_id: str, model) -> dict:
    if model_id == "qiskit_vqc_16":
        config_path = (
            root
            / "results"
            / "phase_f_qiskit_vqc16"
            / "experiment_a_restart_20261126T184522_618066Z"
            / "training_config.json"
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        duration = config["runtime"]["training_seconds"]
        samples = config["sample_limit"]
    else:
        manifest_path = (
            root
            / "results"
            / "phase_j_qiskit_migration_20261127"
            / "phase_j_manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        samples = manifest["source_artifact_configurations"][model_id]["training_samples"]
        duration = None
    return {
        "training_duration_seconds": duration,
        "training_duration_source": (
            "Phase F.2 saved training_config.json runtime.training_seconds"
            if duration is not None
            else None
        ),
        "training_samples": int(samples),
        "batch_size": int(model.batch_size),
        "epochs": int(model.max_epochs),
    }


def _reduction_description(reducer) -> str:
    stages = []
    if reducer.scaler_ is not None:
        stages.append("StandardScaler")
    if reducer.pca_ is not None:
        stages.append(f"PCA({int(reducer.pca_.n_components_)})")
    else:
        stages.append("no dimensionality reduction")
    if reducer.angle_scaler_ is not None:
        low, high = reducer.angle_scaler_.feature_range
        stages.append(f"clipped MinMaxScaler [{low:.3g}, {high:.3g}]")
    return " → ".join(stages)


def _feature_encoding(model) -> str:
    input_parameters = set(model.qnn.input_params)
    input_gates = {
        instruction.operation.name
        for instruction in model.qnn.circuit.data
        if any(parameter in input_parameters for parameter in instruction.operation.params)
    }
    if input_gates != {"ry"}:
        raise ValueError(f"Unexpected Qiskit feature-encoding gates: {sorted(input_gates)}")
    return f"RY angle encoding ({len(input_parameters)} input angles)"


def _validate_exact_execution(model) -> dict:
    estimator = model.qnn.estimator
    if not isinstance(estimator, StatevectorEstimator):
        raise ValueError(
            f"Expected StatevectorEstimator, got {type(estimator).__name__}"
        )
    precision = float(estimator.default_precision)
    if precision != 0.0:
        raise ValueError(
            f"Expected exact StatevectorEstimator precision 0.0, got {precision}"
        )
    if model.weights_.dtype != np.float64:
        raise ValueError("Quantum model weights must use float64 precision")
    return {
        "backend": type(estimator).__name__,
        "precision": precision,
        "shots": None,
    }


def architecture_metrics(root: Path = ROOT) -> dict[str, dict]:
    """Extract architecture values from the saved model/reducer pair and circuit."""
    models = {}
    for model_id in MODEL_IDS:
        model, reducer = _saved_pair(root, model_id)
        _validate_exact_execution(model)
        transpiled_circuit = transpile(
            model.qnn.circuit,
            basis_gates=["u", "cx"],
            optimization_level=0,
            seed_transpiler=0,
        )
        operations = transpiled_circuit.count_ops()
        input_angle_count = len(model.qnn.input_params)
        quantum_parameters = int(model.weights_.size)
        head_parameters = int(model.scale.requires_grad) + int(model.bias.requires_grad)
        batch_size = int(model.batch_size)
        training = _training_metadata(root, model_id, model)
        gradient_parameters_per_sample = input_angle_count + quantum_parameters
        gradient_evaluations = 2 * gradient_parameters_per_sample * batch_size
        final_batch_size = training["training_samples"] % batch_size
        models[model_id] = {
            "label": MODEL_LABELS[model_id],
            "qubit_count": int(model.n_qubits),
            "trainable_parameter_count": quantum_parameters + head_parameters,
            "quantum_trainable_parameter_count": quantum_parameters,
            "classical_head_trainable_parameter_count": head_parameters,
            "ansatz_layers": int(model.n_layers),
            "transpiled_circuit_depth": int(transpiled_circuit.depth()),
            "transpiled_basis": ["u", "cx"],
            "transpiled_optimization_level": 0,
            "entangling_gate_count": int(operations.get("cx", 0)),
            "feature_encoding_strategy": _feature_encoding(model),
            "feature_reduction_method": _reduction_description(reducer),
            "circuit_evaluations_per_prediction": 1,
            "gradient_evaluations_per_optimization_step": gradient_evaluations,
            "gradient_evaluation_details": {
                "batch_size": batch_size,
                "full_batch_evaluations": gradient_evaluations,
                "final_partial_batch_evaluations": (
                    2 * gradient_parameters_per_sample * final_batch_size
                    if final_batch_size
                    else None
                ),
                "parameter_shift_evaluations_per_parameter": 2,
                "includes_input_gradients": True,
                "excludes_classical_head_gradients": True,
            },
            "simulator_execution_method": "Exact StatevectorEstimator expectation",
            "precision": "float64",
            "shots": None,
            "training_duration_seconds": training["training_duration_seconds"],
            "training_duration_source": training["training_duration_source"],
            "training_samples": training["training_samples"],
            "training_batch_size": training["batch_size"],
            "training_epochs": training["epochs"],
        }
    return models


def _load_test_features(root: Path) -> np.ndarray:
    frame = pd.read_csv(
        root / "results" / "phase2_full_dataset_seed42" / "test.csv",
        usecols=feature_columns(),
        dtype=np.float64,
    )
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Held-out feature workload must be non-empty and finite")
    return frame.to_numpy(dtype=np.float64, copy=True)


def benchmark_quantum_models(root: Path = ROOT) -> dict:
    """Measure per-row preprocessing plus exact classifier inference without saving scores."""
    features = _load_test_features(root)
    if len(features) != 465:
        raise ValueError(f"Expected the frozen 465-row test workload, got {len(features)} rows")

    models = {}
    execution_config = None
    for model_id in MODEL_IDS:
        model, reducer = _saved_pair(root, model_id)
        current_execution_config = _validate_exact_execution(model)
        if execution_config is not None and current_execution_config != execution_config:
            raise ValueError("Quantum models do not share the same exact execution settings")
        execution_config = current_execution_config

        # Warm the exact same per-row path before timing; output is discarded.
        warmup = reducer.transform(features[:1])
        model.predict_proba(warmup)

        timings_ms = []
        for row in features:
            started = time.perf_counter()
            reduced = reducer.transform(row.reshape(1, -1))
            model.predict_proba(reduced)
            timings_ms.append((time.perf_counter() - started) * 1000.0)

        values = np.asarray(timings_ms, dtype=np.float64)
        models[model_id] = {
            "median_inference_latency_ms": float(np.median(values)),
            "p95_inference_latency_ms": float(np.percentile(values, 95)),
            "measured_predictions": int(len(values)),
        }

    qiskit_version = importlib.metadata.version("qiskit")
    qiskit_ml_version = importlib.metadata.version("qiskit-machine-learning")
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "runtime": {
            "python": platform.python_version(),
            "qiskit": qiskit_version,
            "qiskit_machine_learning": qiskit_ml_version,
            "backend": f"Qiskit {execution_config['backend']}",
            "execution": "Exact expectation evaluation; no finite shots",
            "precision": "float64",
            "shots": execution_config["shots"],
        },
        "workload": {
            "source": "results/phase2_full_dataset_seed42/test.csv",
            "input_rows": int(len(features)),
            "feature_columns": feature_columns(),
            "labels_read_or_used": False,
            "measured_predictions_per_model": int(len(features)),
            "warmup_predictions_per_model": 1,
            "latency_scope": (
                "One saved reducer transform plus one classifier probability inference; "
                "MRI feature extraction and model loading excluded."
            ),
        },
        "models": models,
    }


def save_benchmark(root: Path = ROOT) -> Path:
    """Run and persist the timing-only benchmark, leaving prediction artifacts untouched."""
    result = benchmark_quantum_models(root)
    path = root / "results" / BENCHMARK_RESULTS.name
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
