import numpy as np

from models.quantum.qiskit_circuit import build_vqc16_circuit


def test_vqc16_gate_sequence_and_parameters():
    spec = build_vqc16_circuit()
    ops = list(spec.circuit.data)
    assert len(spec.input_params) == 16
    assert len(spec.weight_params) == 64
    assert spec.circuit.num_qubits == 16
    expected = []
    for q in range(16):
        expected.append(("ry", (q,), spec.input_params[q]))
    for layer in range(2):
        for q in range(16):
            i = layer * 32 + q * 2
            expected.extend([
                ("ry", (q,), spec.weight_params[i]),
                ("rz", (q,), spec.weight_params[i + 1]),
            ])
        expected.extend(("cx", (q, q + 1), None) for q in range(15))
        expected.append(("cx", (15, 0), None))
    actual = [(item.operation.name, tuple(spec.circuit.find_bit(q).index for q in item.qubits),
               item.operation.params[0] if item.operation.params else None) for item in ops]
    assert actual == expected


def test_all_64_parameters_bind_in_layer_qubit_axis_order():
    from models.quantum.qiskit_circuit import bind_vqc16_parameters

    weights = np.arange(64, dtype=np.float64).reshape(2, 16, 2)
    bound = bind_vqc16_parameters(np.arange(16, dtype=np.float64), weights)
    assert not bound.parameters
    bound_rotations = [item.operation.params[0] for item in bound.data if item.operation.name in ("ry", "rz")]
    assert bound_rotations[:16] == list(np.arange(16, dtype=np.float64))
    assert bound_rotations[16:] == list(weights.reshape(-1))
