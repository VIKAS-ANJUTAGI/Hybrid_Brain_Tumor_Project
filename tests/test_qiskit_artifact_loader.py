"""Integration checks for the hash-pinned Phase F.2 Qiskit artifacts."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from models.quantum.qiskit_artifact_loader import (
    FEATURE_COLUMNS,
    FROZEN_ARTIFACT_DIR,
    FROZEN_MODEL_SHA256,
    FROZEN_REDUCER_SHA256,
    load_frozen_qiskit_vqc16,
    load_qiskit_vqc16,
)
from models.integration import (
    DetectionModel,
    HybridInferencePipeline,
    ModelArtifactError,
    clear_model_cache,
)


MODEL_PATH = FROZEN_ARTIFACT_DIR / "qiskit_vqc16.joblib"
REDUCER_PATH = FROZEN_ARTIFACT_DIR / "reducer_16qubit.joblib"


def test_frozen_pair_validates_features_reducer_and_probability_contract():
    model, reducer = load_frozen_qiskit_vqc16()

    assert tuple(FEATURE_COLUMNS) == (
        "t1c_mean", "t1c_std", "t1c_median", "t1c_iqr",
        "t1n_mean", "t1n_std", "t1n_median", "t1n_iqr",
        "t2w_mean", "t2w_std", "t2w_median", "t2w_iqr",
        "t2f_mean", "t2f_std", "t2f_median", "t2f_iqr",
    )
    assert model.n_qubits == 16
    assert model.n_layers == 2
    assert model.weights_.shape == (2, 16, 2)
    assert model.weights_.size == 64
    assert reducer.n_qubits == 16
    assert reducer.pca_ is None

    raw_features = np.linspace(-2.0, 3.0, 16, dtype=np.float64).reshape(1, 16)
    angles = reducer.transform(raw_features)
    probabilities = model.predict_proba(angles)
    assert angles.shape == (1, 16)
    assert probabilities.shape == (1, 2)
    assert model.classes_.tolist() == [0, 1]
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)


def test_frozen_loader_rejects_missing_or_mismatched_artifacts():
    with pytest.raises(FileNotFoundError, match="Missing frozen Qiskit VQC-16 model"):
        load_frozen_qiskit_vqc16(MODEL_PATH.with_name("missing-model.joblib"), REDUCER_PATH)
    with pytest.raises(FileNotFoundError, match="Missing frozen Qiskit VQC-16 reducer"):
        load_frozen_qiskit_vqc16(MODEL_PATH, REDUCER_PATH.with_name("missing-reducer.joblib"))

    with tempfile.TemporaryDirectory() as temporary:
        altered_model = Path(temporary) / "qiskit_vqc16.joblib"
        shutil.copy2(MODEL_PATH, altered_model)
        altered_model.write_bytes(altered_model.read_bytes() + b"mismatch")
        with pytest.raises(ValueError, match=FROZEN_MODEL_SHA256):
            load_frozen_qiskit_vqc16(altered_model, REDUCER_PATH)

        altered_reducer = Path(temporary) / "reducer_16qubit.joblib"
        shutil.copy2(REDUCER_PATH, altered_reducer)
        altered_reducer.write_bytes(altered_reducer.read_bytes() + b"mismatch")
        with pytest.raises(ValueError, match=FROZEN_REDUCER_SHA256):
            load_frozen_qiskit_vqc16(MODEL_PATH, altered_reducer)

        pipeline = HybridInferencePipeline(
            qiskit_vqc16_model_path=altered_model,
            qiskit_vqc16_reducer_path=REDUCER_PATH,
        )
        with pytest.raises(ModelArtifactError, match="SHA-256 mismatch"):
            pipeline._load_detector(DetectionModel.QISKIT_VQC_16)


def test_feature_order_mismatch_is_rejected():
    with pytest.raises(ValueError, match="feature order mismatch"):
        load_qiskit_vqc16(
            MODEL_PATH,
            REDUCER_PATH,
            expected_feature_columns=tuple(reversed(FEATURE_COLUMNS)),
        )


def test_serialized_frozen_model_reload_preserves_live_probabilities():
    model, reducer = load_frozen_qiskit_vqc16()
    raw_features = np.linspace(-1.5, 2.5, 32, dtype=np.float64).reshape(2, 16)
    angles = reducer.transform(raw_features)
    expected = model.predict_proba(angles)

    with tempfile.TemporaryDirectory() as temporary:
        temporary_path = Path(temporary)
        saved_model = temporary_path / "qiskit_vqc16.joblib"
        saved_reducer = temporary_path / "reducer_16qubit.joblib"
        model.save(saved_model)
        shutil.copy2(REDUCER_PATH, saved_reducer)
        reloaded, reloaded_reducer = load_qiskit_vqc16(saved_model, saved_reducer)
        actual = reloaded.predict_proba(reloaded_reducer.transform(raw_features))

    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)


def test_hybrid_pipeline_loads_frozen_qiskit_model_once_from_shared_cache():
    clear_model_cache()
    first = HybridInferencePipeline()
    second = HybridInferencePipeline()

    first_pair, first_version = first._load_detector(DetectionModel.QISKIT_VQC_16)
    second_pair, second_version = second._load_detector(DetectionModel.QISKIT_VQC_16)

    assert first_pair[0] is second_pair[0]
    assert first_pair[1] is second_pair[1]
    assert first_version == second_version
    result = first.detect_slice(
        "validation-patient",
        DetectionModel.QISKIT_VQC_16,
        0,
        np.linspace(-1.0, 1.0, 16, dtype=np.float64),
    )
    assert result.model_name == DetectionModel.QISKIT_VQC_16
    assert 0.0 <= result.probability <= 1.0
    assert result.predicted_class == int(result.probability >= 0.5)
