"""Parameter-shift and classical-chain-rule checks for Qiskit VQCs."""

import numpy as np
import torch

from models.quantum.qiskit_vqc import QiskitVQC


def test_quantum_parameter_gradients_and_classical_chain_rule():
    rng = np.random.RandomState(17)
    for n_qubits in (2, 4, 8, 16):
        weights = rng.uniform(-0.4, 0.4, (2, n_qubits, 2)).astype(np.float64)
        X = rng.uniform(-0.8, 0.8, (2, n_qubits)).astype(np.float64)
        model = QiskitVQC(n_qubits, 2, weights, 1.3, -0.2)
        _, gradients = model.qnn.backward(X, model.quantum.weight.detach().numpy())
        gradients = np.asarray(gradients).reshape(2, 1, 2 * n_qubits * 2)
        assert np.isfinite(gradients).all()

        output = model(torch.tensor(X[:1], dtype=torch.float64))
        scale_grad, bias_grad, weights_grad = torch.autograd.grad(
            output.sum(), (model.scale, model.bias, model.quantum.weight)
        )
        probability = float(output.detach()[0])
        expectation = float(model.quantum_expectation(X[:1]).detach()[0])
        np.testing.assert_allclose(float(scale_grad), probability * (1 - probability) * expectation, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(float(bias_grad), probability * (1 - probability), atol=1e-12, rtol=1e-12)
        expected = probability * (1 - probability) * model.scale_ * gradients[0, 0]
        np.testing.assert_allclose(weights_grad.detach().numpy(), expected, atol=1e-8, rtol=1e-8)
