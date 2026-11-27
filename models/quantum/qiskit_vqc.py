"""Generic Qiskit implementation of the project's historical VQC ansatz."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient
from qiskit_machine_learning.neural_networks import EstimatorQNN
from torch import nn

from models.quantum.dim_reduction import SUPPORTED_QUBIT_COUNTS


@dataclass(frozen=True)
class VQCCircuit:
    circuit: QuantumCircuit
    input_params: tuple
    weight_params: tuple
    observable: SparsePauliOp


def build_vqc_circuit(n_qubits: int, n_layers: int = 2) -> VQCCircuit:
    """Reproduce the legacy Y embedding and Ry/Rz + circular-CNOT ansatz."""
    if n_qubits not in SUPPORTED_QUBIT_COUNTS:
        raise ValueError(f"Unsupported qubit count {n_qubits}; expected {SUPPORTED_QUBIT_COUNTS}")
    if n_layers < 1:
        raise ValueError("n_layers must be positive")
    circuit = QuantumCircuit(n_qubits, name=f"VQC{n_qubits}")
    inputs = ParameterVector("x", n_qubits)
    weights = ParameterVector("theta", n_layers * n_qubits * 2)
    for q in range(n_qubits):
        circuit.ry(inputs[q], q)
    for layer in range(n_layers):
        for q in range(n_qubits):
            offset = (layer * n_qubits + q) * 2
            circuit.ry(weights[offset], q)
            circuit.rz(weights[offset + 1], q)
        for q in range(n_qubits - 1):
            circuit.cx(q, q + 1)
        if n_qubits > 2:
            circuit.cx(n_qubits - 1, 0)
    observable = SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], num_qubits=n_qubits)
    return VQCCircuit(circuit, tuple(inputs), tuple(weights), observable)


class _Float64QNNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights, neural_network):
        ctx.neural_network = neural_network
        ctx.save_for_backward(inputs, weights)
        result = neural_network.forward(inputs.detach().cpu().numpy(), weights.detach().cpu().numpy())
        return torch.as_tensor(result, dtype=inputs.dtype, device=inputs.device)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, weights = ctx.saved_tensors
        input_grad, weight_grad = ctx.neural_network.backward(
            inputs.detach().cpu().numpy(), weights.detach().cpu().numpy()
        )
        grad_inputs = None
        if input_grad is not None:
            input_grad = torch.as_tensor(input_grad, dtype=inputs.dtype, device=inputs.device)
            grad_inputs = torch.einsum("bo,boi->bi", grad_output, input_grad)
        weight_grad = torch.as_tensor(weight_grad, dtype=weights.dtype, device=weights.device)
        grad_weights = torch.einsum("bo,bow->w", grad_output, weight_grad)
        return grad_inputs, grad_weights, None


class Float64TorchConnector(TorchConnector):
    def forward(self, inputs):
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        return _Float64QNNFunction.apply(inputs, self.weight, self.neural_network)


class QiskitVQC(nn.Module):
    """Qiskit EstimatorQNN classifier preserving the historical VQC API."""

    def __init__(self, n_qubits: int, n_layers: int, weights, scale: float, bias: float,
                 *, learning_rate=0.05, max_epochs=3, batch_size=16,
                 class_weight="balanced", random_state=42, training_loss_history=None,
                 estimator=None):
        super().__init__()
        weights = np.asarray(weights, dtype=np.float64)
        expected = (n_layers, n_qubits, 2)
        if weights.shape != expected or not np.isfinite(weights).all():
            raise ValueError(f"Expected finite float64 weights with shape {expected}, got {weights.shape}")
        self.n_qubits, self.n_layers = n_qubits, n_layers
        self.learning_rate, self.max_epochs = float(learning_rate), int(max_epochs)
        self.batch_size, self.class_weight = int(batch_size), class_weight
        self.random_state = int(random_state)
        self.training_loss_history_ = list(training_loss_history or [])
        self.classes_ = np.array([0, 1], dtype=np.int64)
        spec = build_vqc_circuit(n_qubits, n_layers)
        self.estimator = estimator or StatevectorEstimator(default_precision=0.0)
        self.qnn = EstimatorQNN(
            circuit=spec.circuit, estimator=self.estimator, observables=spec.observable,
            input_params=spec.input_params, weight_params=spec.weight_params,
            gradient=ParamShiftEstimatorGradient(self.estimator), input_gradients=True,
            default_precision=0.0,
        )
        initial = torch.as_tensor(weights.reshape(-1), dtype=torch.float64)
        self.quantum = Float64TorchConnector(
            self.qnn, initial_weights=initial.detach().cpu().numpy()
        ).to(dtype=torch.float64)
        with torch.no_grad():
            self.quantum.weight.copy_(initial)
        self.scale = nn.Parameter(torch.tensor(float(scale), dtype=torch.float64))
        self.bias = nn.Parameter(torch.tensor(float(bias), dtype=torch.float64))

    @property
    def weights_(self):
        return self.quantum.weight.detach().cpu().numpy().reshape(
            self.n_layers, self.n_qubits, 2
        ).copy()

    @property
    def scale_(self):
        return float(self.scale.detach().cpu())

    @property
    def bias_(self):
        return float(self.bias.detach().cpu())

    def quantum_expectation(self, X):
        inputs = torch.as_tensor(X, dtype=torch.float64)
        if inputs.ndim != 2 or inputs.shape[1] != self.n_qubits:
            raise ValueError(f"Expected features shape (N, {self.n_qubits}), got {tuple(inputs.shape)}")
        return self.quantum(inputs).reshape(-1)

    def forward(self, X):
        logits = self.scale * self.quantum_expectation(X) + self.bias
        return torch.sigmoid(torch.clamp(logits, -30.0, 30.0))

    def predict_proba(self, X):
        self.eval()
        with torch.no_grad():
            p1 = self.forward(X).cpu().numpy().astype(np.float64, copy=False)
        return np.column_stack((1.0 - p1, p1))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)

    def save(self, filepath):
        joblib.dump({
            "n_qubits": self.n_qubits, "n_layers": self.n_layers,
            "learning_rate": self.learning_rate, "max_epochs": self.max_epochs,
            "batch_size": self.batch_size, "class_weight": self.class_weight,
            "random_state": self.random_state, "weights": self.weights_,
            "scale": self.scale_, "bias": self.bias_,
            "training_loss_history": list(self.training_loss_history_),
            "framework": "qiskit",
        }, filepath)

    @classmethod
    def load(cls, filepath):
        return load_qiskit_vqc(filepath)


def load_qiskit_vqc(filepath):
    """Generic model deserialization; reducer pairing is validated separately."""
    data = joblib.load(filepath)
    if not isinstance(data, dict):
        raise TypeError("Expected serialized Qiskit VQC parameter dictionary")
    n_qubits, n_layers = data.get("n_qubits"), data.get("n_layers")
    if n_qubits not in SUPPORTED_QUBIT_COUNTS or not isinstance(n_layers, int) or n_layers < 1:
        raise ValueError("Invalid Qiskit VQC architecture metadata")
    weights = np.asarray(data.get("weights"))
    if weights.dtype != np.float64 or weights.shape != (n_layers, n_qubits, 2):
        raise ValueError("Invalid Qiskit VQC trainable weight array")
    if not np.isfinite(weights).all() or not np.isfinite(float(data.get("scale", np.nan))) or not np.isfinite(float(data.get("bias", np.nan))):
        raise ValueError("Qiskit VQC parameters must be finite")
    return QiskitVQC(
        n_qubits, n_layers, weights, data["scale"], data["bias"],
        learning_rate=data.get("learning_rate", 0.05), max_epochs=data.get("max_epochs", 3),
        batch_size=data.get("batch_size", 16), class_weight=data.get("class_weight"),
        random_state=data.get("random_state", 42),
        training_loss_history=data.get("training_loss_history", []),
    )


def load_qiskit_vqc_with_reducer(model_path, reducer_path):
    """Load generic model and its matching fitted reducer with strict pairing checks."""
    from models.quantum.dim_reduction import QuantumDimensionalityReducer
    model = load_qiskit_vqc(model_path)
    reducer = QuantumDimensionalityReducer.load(reducer_path)
    if reducer.n_qubits != model.n_qubits or reducer.is_fitted_ is not True:
        raise ValueError("Qiskit VQC model and fitted reducer qubit counts do not match")
    return model, reducer
