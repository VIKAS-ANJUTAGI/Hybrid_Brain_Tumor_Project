"""Regression checks for imported small-model parameters and their inference."""

from pathlib import Path

import numpy as np
import pandas as pd

from models.quantum.qiskit_vqc import load_qiskit_vqc_with_reducer


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "results/phase_j_qiskit_migration_20261127"
CONFIG = {
    2: "quantum_models_seed42_20261118T170214_243106Z",
    4: "quantum_models_seed42_20261118T170214_243106Z",
    8: "quantum_models_seed42_20261118T171424_499965Z",
}


def test_migrated_artifacts_load_and_predict_on_frozen_validation_samples():
    frame = pd.read_csv(ROOT / "results/phase2_full_dataset_seed42/validation.csv")
    features = [c for c in frame.columns if c not in ("patient_id", "slice_index", "target")]
    raw = frame[features].to_numpy(dtype=np.float64)
    for n_qubits in (2, 4, 8):
        model, reducer = load_qiskit_vqc_with_reducer(
            ARTIFACTS / f"vqc_{n_qubits}qubit.joblib",
            ARTIFACTS / f"reducer_{n_qubits}qubit.joblib",
        )
        assert model.n_qubits == reducer.n_qubits == n_qubits
        angles = reducer.transform(raw[[0, 7, 83, len(raw) // 2, -1]])
        probabilities = model.predict_proba(angles)
        assert probabilities.shape == (5, 2)
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(model.predict(angles), (probabilities[:, 1] >= 0.5).astype(int))
