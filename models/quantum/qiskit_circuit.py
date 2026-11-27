"""Exact Qiskit circuit definition for the 16-qubit VQC architecture."""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp


N_QUBITS = 16
N_LAYERS = 2
N_WEIGHTS = N_LAYERS * N_QUBITS * 2


@dataclass(frozen=True)
class VQC16Circuit:
    circuit: QuantumCircuit
    input_params: tuple
    weight_params: tuple
    observable: SparsePauliOp


def build_vqc16_circuit() -> VQC16Circuit:
    """Build feature RY encoding, two exact rotation/entangler layers, and Z0."""
    circuit = QuantumCircuit(N_QUBITS, name="VQC16")
    inputs = ParameterVector("x", N_QUBITS)
    weights = ParameterVector("theta", N_WEIGHTS)

    for q in range(N_QUBITS):
        circuit.ry(inputs[q], q)

    for layer in range(N_LAYERS):
        for q in range(N_QUBITS):
            offset = (layer * N_QUBITS + q) * 2
            circuit.ry(weights[offset], q)
            circuit.rz(weights[offset + 1], q)
        for q in range(N_QUBITS - 1):
            circuit.cx(q, q + 1)
        circuit.cx(N_QUBITS - 1, 0)

    observable = SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], num_qubits=N_QUBITS)
    return VQC16Circuit(
        circuit=circuit,
        input_params=tuple(inputs),
        weight_params=tuple(weights),
        observable=observable,
    )


def bind_vqc16_parameters(features, weights):
    """Return a fully bound circuit, preserving layer/qubit/axis weight order."""
    import numpy as np

    feature_values = np.asarray(features, dtype=np.float64)
    weight_values = np.asarray(weights, dtype=np.float64)
    if feature_values.shape != (N_QUBITS,):
        raise ValueError(f"Expected 16 feature angles, got {feature_values.shape}")
    if weight_values.shape != (N_LAYERS, N_QUBITS, 2):
        raise ValueError(f"Expected weights shape (2, 16, 2), got {weight_values.shape}")

    spec = build_vqc16_circuit()
    values = dict(zip(spec.input_params, feature_values, strict=True))
    values.update(zip(spec.weight_params, weight_values.reshape(-1), strict=True))
    return spec.circuit.assign_parameters(values, inplace=False)
