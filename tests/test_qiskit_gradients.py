from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import torch

from models.quantum.ansatz import create_ansatz
from models.quantum.embeddings import create_angle_embedding
from models.quantum.qiskit_artifact_loader import load_qiskit_vqc16
from models.quantum.qiskit_artifact_loader import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "results/quantum_models_seed42_20261118T175518_245184Z"


def _validation_angles(reducer):
    import pandas as pd

    frame = pd.read_csv(ROOT / "results/phase2_full_dataset_seed42/validation.csv")
    raw = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    angles = reducer.transform(raw)
    selected = np.array([0, len(angles) // 2, len(angles) - 1, 7, 83, 245, 489])
    return angles[selected]


def test_all_quantum_and_classical_gradients_match_and_are_finite():
    model, reducer = load_qiskit_vqc16(ARTIFACTS / "vqc_16qubit.joblib", ARTIFACTS / "reducer_16qubit.joblib")
    X = _validation_angles(reducer)[:3]
    w = pnp.array(model.weights_, requires_grad=True)
    dev = qml.device("default.qubit", wires=16)

    @qml.qnode(dev, interface="autograd", diff_method="parameter-shift")
    def circuit(features, weights):
        create_angle_embedding(features, wires=range(16), rotation="Y")
        create_ansatz(weights, wires=range(16), entanglement="circular")
        return qml.expval(qml.PauliZ(0))

    pl_grads = np.stack([np.asarray(qml.grad(lambda ww: circuit(x, ww))(w)) for x in X])
    _input_grads, qiskit_grad = model.qnn.backward(X, model.quantum.weight.detach().numpy())
    qiskit_grad = np.asarray(qiskit_grad).reshape(len(X), 64).reshape(3, 2, 16, 2)
    difference = np.abs(qiskit_grad - pl_grads)
    assert np.isfinite(qiskit_grad).all() and np.isfinite(pl_grads).all()
    np.testing.assert_allclose(qiskit_grad, pl_grads, atol=1e-8, rtol=1e-8)

    x0 = torch.tensor(X[:1], dtype=torch.float64)
    output = model(x0)
    scale_grad, bias_grad, weight_torch_grad = torch.autograd.grad(
        output.sum(), (model.scale, model.bias, model.quantum.weight)
    )
    weight_torch_grad = weight_torch_grad.detach().numpy()
    exp = float(model.quantum_expectation(X[:1]).detach()[0])
    p1 = float(output.detach()[0])
    assert np.isfinite(float(scale_grad)) and np.isfinite(float(bias_grad))
    np.testing.assert_allclose(float(scale_grad), p1 * (1.0 - p1) * exp, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(float(bias_grad), p1 * (1.0 - p1), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        weight_torch_grad,
        p1 * (1.0 - p1) * model.scale_ * qiskit_grad[0].reshape(-1),
        atol=1e-8, rtol=1e-8,
    )

    # Independent central finite differences for two circuit parameters.
    base = model.quantum.weight.detach().numpy().copy()
    for index in (0, 37, 63):
        step = 1e-6
        plus, minus = base.copy(), base.copy()
        plus[index] += step
        minus[index] -= step
        fd = (float(model.qnn.forward(X[:1], plus)[0, 0]) - float(model.qnn.forward(X[:1], minus)[0, 0])) / (2 * step)
        np.testing.assert_allclose(fd, qiskit_grad[0].reshape(-1)[index], atol=2e-6, rtol=2e-6)
