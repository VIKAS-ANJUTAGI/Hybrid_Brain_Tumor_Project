"""Inference wrapper for the imported Qiskit VQC-16 parameters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient
from qiskit_machine_learning.neural_networks import EstimatorQNN
from torch import nn

from models.quantum.qiskit_circuit import N_LAYERS, N_QUBITS, build_vqc16_circuit


class _Float64QNNFunction(torch.autograd.Function):
    """Torch bridge that preserves double precision around EstimatorQNN."""

    @staticmethod
    def forward(ctx, inputs, weights, neural_network):
        ctx.neural_network = neural_network
        ctx.save_for_backward(inputs, weights)
        result = neural_network.forward(
            inputs.detach().cpu().numpy(), weights.detach().cpu().numpy()
        )
        return torch.as_tensor(result, dtype=inputs.dtype, device=inputs.device)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, weights = ctx.saved_tensors
        input_grad, weight_grad = ctx.neural_network.backward(
            inputs.detach().cpu().numpy(), weights.detach().cpu().numpy()
        )
        if input_grad is None:
            grad_inputs = None
        else:
            input_grad = torch.as_tensor(input_grad, dtype=inputs.dtype, device=inputs.device)
            grad_inputs = torch.einsum("bo,boi->bi", grad_output, input_grad)
        weight_grad = torch.as_tensor(weight_grad, dtype=weights.dtype, device=weights.device)
        grad_weights = torch.einsum("bo,bow->w", grad_output, weight_grad)
        return grad_inputs, grad_weights, None


class Float64TorchConnector(TorchConnector):
    """TorchConnector interface with float64 output and parameter-shift gradients."""

    def forward(self, inputs):
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        return _Float64QNNFunction.apply(inputs, self.weight, self.neural_network)


class QiskitVQC16(nn.Module):
    """Qiskit EstimatorQNN and TorchConnector with the legacy prediction API."""

    def __init__(
        self,
        weights: np.ndarray,
        scale: float,
        bias: float,
        *,
        learning_rate: float = 0.05,
        max_epochs: int = 3,
        batch_size: int = 16,
        class_weight: str | None = "balanced",
        random_state: int = 42,
        training_loss_history: list[float] | None = None,
        estimator=None,
    ) -> None:
        super().__init__()
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (N_LAYERS, N_QUBITS, 2):
            raise ValueError(f"Expected weights shape (2, 16, 2), got {weights.shape}")
        if not np.isfinite(weights).all():
            raise ValueError("Quantum weights must all be finite")

        self.n_qubits = N_QUBITS
        self.n_layers = N_LAYERS
        self.learning_rate = float(learning_rate)
        self.max_epochs = int(max_epochs)
        self.batch_size = int(batch_size)
        self.class_weight = class_weight
        self.random_state = int(random_state)
        self.training_loss_history_ = list(training_loss_history or [])
        self.classes_ = np.array([0, 1], dtype=np.int64)

        spec = build_vqc16_circuit()
        self.estimator = estimator or StatevectorEstimator(default_precision=0.0)
        gradient = ParamShiftEstimatorGradient(self.estimator)
        self.qnn = EstimatorQNN(
            circuit=spec.circuit,
            estimator=self.estimator,
            observables=spec.observable,
            input_params=spec.input_params,
            weight_params=spec.weight_params,
            gradient=gradient,
            input_gradients=True,
            default_precision=0.0,
        )
        initial = torch.as_tensor(weights.reshape(-1), dtype=torch.float64)
        self.quantum = Float64TorchConnector(
            self.qnn, initial_weights=initial.detach().cpu().numpy()
        ).to(dtype=torch.float64)
        # TorchConnector constructs its parameter using torch.float by default.
        # Restore the source float64 values after converting the connector so no
        # imported angle is rounded during construction.
        with torch.no_grad():
            self.quantum.weight.copy_(initial)
        self.scale = nn.Parameter(torch.tensor(float(scale), dtype=torch.float64))
        self.bias = nn.Parameter(torch.tensor(float(bias), dtype=torch.float64))

    @property
    def weights_(self) -> np.ndarray:
        return self.quantum.weight.detach().cpu().numpy().reshape(N_LAYERS, N_QUBITS, 2).copy()

    @property
    def scale_(self) -> float:
        return float(self.scale.detach().cpu())

    @property
    def bias_(self) -> float:
        return float(self.bias.detach().cpu())

    def _inputs(self, X: Any) -> torch.Tensor:
        inputs = torch.as_tensor(X, dtype=torch.float64)
        if inputs.ndim != 2 or inputs.shape[1] != N_QUBITS:
            raise ValueError(f"Expected features shape (N, 16), got {tuple(inputs.shape)}")
        return inputs

    def quantum_expectation(self, X: Any) -> torch.Tensor:
        return self.quantum(self._inputs(X)).reshape(-1)

    def forward(self, X: Any) -> torch.Tensor:
        expectation = self.quantum_expectation(X)
        logits = self.scale * expectation + self.bias
        return torch.sigmoid(torch.clamp(logits, -30.0, 30.0))

    def predict_proba(self, X: Any) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            p1 = self.forward(X).cpu().numpy().astype(np.float64, copy=False)
        return np.column_stack((1.0 - p1, p1))

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)

    def save(self, filepath: str | Path) -> None:
        """Write a legacy-compatible parameter dictionary to a separate artifact."""
        joblib.dump(
            {
                "n_qubits": self.n_qubits,
                "n_layers": self.n_layers,
                "learning_rate": self.learning_rate,
                "max_epochs": self.max_epochs,
                "batch_size": self.batch_size,
                "class_weight": self.class_weight,
                "random_state": self.random_state,
                "weights": self.weights_,
                "scale": self.scale_,
                "bias": self.bias_,
                "training_loss_history": list(self.training_loss_history_),
            },
            filepath,
        )

    @classmethod
    def load(cls, filepath: str | Path) -> "QiskitVQC16":
        from models.quantum.qiskit_artifact_loader import load_serialized_qiskit_vqc16

        return load_serialized_qiskit_vqc16(filepath)
