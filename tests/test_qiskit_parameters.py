import numpy as np

from models.quantum.qiskit_circuit import bind_vqc16_parameters


def test_weight_axis_map_is_direct_without_transpose():
    weights = np.arange(64, dtype=np.float64).reshape(2, 16, 2)
    circuit = bind_vqc16_parameters(np.zeros(16), weights)
    expected = weights.reshape(-1).tolist()
    observed = [op.operation.params[0] for op in circuit.data if op.operation.name in ("ry", "rz")][16:]
    assert observed == expected
