from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from models.quantum.ansatz import create_ansatz
from models.quantum.embeddings import create_angle_embedding
from models.quantum.qiskit_artifact_loader import FEATURE_COLUMNS, load_qiskit_vqc16


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "results/quantum_models_seed42_20261118T175518_245184Z"


def _validation_angles(reducer):
    frame = pd.read_csv(ROOT / "results/phase2_full_dataset_seed42/validation.csv")
    raw = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    angle_matrix = reducer.transform(raw)
    selected = np.array([0, len(angle_matrix) // 2, len(angle_matrix) - 1, 7, 83, 245, 489])
    return angle_matrix[selected]


def test_original_artifact_import_and_forward_parity():
    model, reducer = load_qiskit_vqc16(ARTIFACTS / "vqc_16qubit.joblib", ARTIFACTS / "reducer_16qubit.joblib")
    assert model.weights_.dtype == np.float64
    assert model.weights_.shape == (2, 16, 2)
    X = _validation_angles(reducer)
    dev = qml.device("default.qubit", wires=16)

    @qml.qnode(dev, interface="autograd", diff_method="parameter-shift")
    def pennylane_circuit(features, weights):
        create_angle_embedding(features, wires=range(16), rotation="Y")
        create_ansatz(weights, wires=range(16), entanglement="circular")
        return qml.expval(qml.PauliZ(0))

    pl_exp = np.array([float(pennylane_circuit(x, model.weights_)) for x in X])
    qs_exp = model.quantum_expectation(X).detach().numpy()
    np.testing.assert_allclose(qs_exp, pl_exp, atol=1e-8, rtol=1e-8)

    pl_p1 = 1.0 / (1.0 + np.exp(-np.clip(model.scale_ * pl_exp + model.bias_, -30.0, 30.0)))
    qs_proba = model.predict_proba(X)
    np.testing.assert_allclose(qs_proba[:, 1], pl_p1, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(qs_proba[:, 0], 1.0 - pl_p1, atol=1e-8, rtol=1e-8)
    np.testing.assert_array_equal(model.predict(X), (pl_p1 >= 0.5).astype(np.int64))

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "vqc_16qubit.joblib"
        shutil.copy2(ARTIFACTS / "reducer_16qubit.joblib", Path(temp_dir) / "reducer_16qubit.joblib")
        model.save(model_path)
        reloaded = type(model).load(model_path)
        np.testing.assert_allclose(reloaded.predict_proba(X), qs_proba, atol=1e-8, rtol=1e-8)
