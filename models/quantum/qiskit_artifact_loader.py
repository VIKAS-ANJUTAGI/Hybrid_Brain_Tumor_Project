"""Strict importer for the existing VQC-16 model and paired fitted reducer."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from backend.dataset_builder import feature_columns
from models.quantum.dim_reduction import QuantumDimensionalityReducer
from models.quantum.qiskit_vqc_model import QiskitVQC16


FEATURE_COLUMNS = (
    "t1c_mean", "t1c_std", "t1c_median", "t1c_iqr",
    "t1n_mean", "t1n_std", "t1n_median", "t1n_iqr",
    "t2w_mean", "t2w_std", "t2w_median", "t2w_iqr",
    "t2f_mean", "t2f_std", "t2f_median", "t2f_iqr",
)
FROZEN_MODEL_SHA256 = "4e2d51632eae4402c0b3686cdb936dbede162c8e60617737213b3a8a3788408e"
FROZEN_REDUCER_SHA256 = "5dc1ff28244d7e0ee7596c0c1e4ebebc5a425137dcc5bc8ee6674c9180cb7169"
FROZEN_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "phase_f_qiskit_vqc16"
    / "phase_f2_final_test_evaluation"
    / "frozen_candidate"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_frozen_hash(path: Path, expected: str, kind: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(
            f"Frozen Qiskit VQC-16 {kind} SHA-256 mismatch: "
            f"expected {expected}, got {actual}"
        )


def _validate_feature_order(columns: Sequence[str]) -> None:
    if tuple(columns) != FEATURE_COLUMNS:
        raise ValueError(
            "Qiskit VQC-16 input feature order mismatch; expected "
            f"{FEATURE_COLUMNS}, got {tuple(columns)}"
        )
    application_columns = tuple(feature_columns())
    if application_columns != FEATURE_COLUMNS:
        raise ValueError(
            "Application feature extraction order does not match the frozen "
            f"VQC-16 reducer: {application_columns}"
        )


def _validate_model_artifact(data: object) -> dict:
    if not isinstance(data, dict):
        raise TypeError("Expected the serialized VQC model to be a dictionary")
    if (data.get("n_qubits"), data.get("n_layers")) != (16, 2):
        raise ValueError("Artifact is not a two-layer, 16-qubit VQC")
    if not np.isfinite(float(data.get("learning_rate", np.nan))) or float(data["learning_rate"]) <= 0:
        raise ValueError("Qiskit VQC-16 learning_rate must be positive and finite")
    for key in ("max_epochs", "batch_size"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"Qiskit VQC-16 {key} must be a positive integer")
    if data.get("class_weight") not in (None, "balanced"):
        raise ValueError("Qiskit VQC-16 class_weight must be None or 'balanced'")
    seed = data.get("random_state")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("Qiskit VQC-16 random_state must be an integer")
    weights = np.asarray(data.get("weights"))
    if weights.dtype != np.float64 or weights.shape != (2, 16, 2):
        raise ValueError("Expected float64 weights with shape (2, 16, 2)")
    if not np.isfinite(weights).all():
        raise ValueError("Quantum weights must all be finite")
    for key in ("scale", "bias"):
        if key not in data or not np.isfinite(float(data[key])):
            raise ValueError(f"Frozen Qiskit VQC-16 {key} must be finite")
    return data


def _validate_frozen_model_configuration(data: dict) -> None:
    """Enforce the approved Phase F.2 training configuration for frozen artifacts."""
    expected_configuration = {
        "learning_rate": 0.05,
        "max_epochs": 3,
        "batch_size": 16,
        "class_weight": "balanced",
        "random_state": 42,
    }
    for key, expected in expected_configuration.items():
        if data.get(key) != expected:
            raise ValueError(
                f"Frozen Qiskit VQC-16 configuration mismatch for {key}: "
                f"expected {expected!r}, got {data.get(key)!r}"
            )


def _restore_model(data: dict) -> QiskitVQC16:
    return QiskitVQC16(
        weights=data["weights"],
        scale=data["scale"],
        bias=data["bias"],
        learning_rate=data["learning_rate"],
        max_epochs=data["max_epochs"],
        batch_size=data["batch_size"],
        class_weight=data["class_weight"],
        random_state=data["random_state"],
        training_loss_history=data.get("training_loss_history", []),
    )


def load_serialized_qiskit_vqc16(model_path: str | Path) -> QiskitVQC16:
    """Restore one generic serialized model without requiring its reducer."""
    return _restore_model(_validate_model_artifact(joblib.load(model_path)))


def _validate_reducer(reducer: object) -> QuantumDimensionalityReducer:
    if not isinstance(reducer, QuantumDimensionalityReducer):
        raise TypeError("Paired reducer artifact has an unexpected type")
    if reducer.n_qubits != 16 or reducer.is_fitted_ is not True:
        raise ValueError("Paired reducer must be a fitted 16-feature reducer")
    if reducer.random_state != 42 or tuple(reducer.angle_range) != (-np.pi, np.pi):
        raise ValueError("Paired reducer training configuration is unexpected")
    if reducer.pca_ is not None:
        raise ValueError("VQC-16 reducer must not contain PCA")
    if not isinstance(reducer.scaler_, StandardScaler):
        raise ValueError("Paired reducer must contain its fitted StandardScaler")
    if not isinstance(reducer.angle_scaler_, MinMaxScaler):
        raise ValueError("Paired reducer must contain its fitted MinMaxScaler")
    if reducer.scaler_.n_features_in_ != 16 or reducer.angle_scaler_.n_features_in_ != 16:
        raise ValueError("Paired reducer must preserve all 16 ordered input features")
    if tuple(reducer.angle_scaler_.feature_range) != (-np.pi, np.pi):
        raise ValueError("Paired reducer angle range is not [-pi, pi]")
    if not bool(reducer.angle_scaler_.clip):
        raise ValueError("Paired reducer must have clipping enabled")
    for values in (
        reducer.scaler_.mean_,
        reducer.scaler_.scale_,
        reducer.angle_scaler_.data_min_,
        reducer.angle_scaler_.data_max_,
    ):
        if np.asarray(values).shape != (16,) or not np.isfinite(values).all():
            raise ValueError("Paired reducer contains invalid fitted preprocessing state")
    return reducer


def load_qiskit_vqc16(
    model_path: str | Path,
    reducer_path: str | Path | None = None,
    *,
    expected_feature_columns: Sequence[str] = FEATURE_COLUMNS,
):
    """Load a paired 16-qubit model and validate its architecture and reducer."""
    model_path = Path(model_path)
    if reducer_path is None:
        reducer_path = model_path.with_name("reducer_16qubit.joblib")
    reducer_path = Path(reducer_path)
    _validate_feature_order(expected_feature_columns)
    data = _validate_model_artifact(joblib.load(model_path))
    reducer = _validate_reducer(joblib.load(reducer_path))

    model = _restore_model(data)
    return model, reducer


def load_frozen_qiskit_vqc16(
    model_path: str | Path | None = None,
    reducer_path: str | Path | None = None,
):
    """Load only the hash-pinned Phase F.2 model and matching reducer."""
    model_path = Path(model_path) if model_path is not None else FROZEN_ARTIFACT_DIR / "qiskit_vqc16.joblib"
    reducer_path = (
        Path(reducer_path)
        if reducer_path is not None
        else FROZEN_ARTIFACT_DIR / "reducer_16qubit.joblib"
    )
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing frozen Qiskit VQC-16 model artifact: {model_path}")
    if not reducer_path.is_file():
        raise FileNotFoundError(f"Missing frozen Qiskit VQC-16 reducer artifact: {reducer_path}")
    _validate_frozen_hash(model_path, FROZEN_MODEL_SHA256, "model")
    _validate_frozen_hash(reducer_path, FROZEN_REDUCER_SHA256, "reducer")
    _validate_frozen_model_configuration(_validate_model_artifact(joblib.load(model_path)))
    return load_qiskit_vqc16(model_path, reducer_path)
