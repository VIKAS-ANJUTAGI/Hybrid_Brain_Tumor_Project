"""Generic Qiskit VQC inference and serialization contract tests."""

import numpy as np

from models.quantum.qiskit_vqc import QiskitVQC


def test_all_model_sizes_keep_float64_parameters_and_roundtrip(tmp_path):
    rng = np.random.RandomState(42)
    for n_qubits in (2, 4, 8, 16):
        weights = rng.uniform(-np.pi, np.pi, (2, n_qubits, 2)).astype(np.float64)
        model = QiskitVQC(n_qubits, 2, weights, 1.1, -0.1)
        X = np.zeros((3, n_qubits), dtype=np.float64)
        before = model.predict_proba(X)
        path = tmp_path / f"vqc_{n_qubits}.joblib"
        model.save(path)
        restored = QiskitVQC.load(path)
        assert restored.weights_.dtype == np.float64
        assert restored.weights_.shape == (2, n_qubits, 2)
        np.testing.assert_array_equal(restored.weights_, weights)
        np.testing.assert_allclose(restored.predict_proba(X), before, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(restored.predict(X), (before[:, 1] >= 0.5).astype(int))
