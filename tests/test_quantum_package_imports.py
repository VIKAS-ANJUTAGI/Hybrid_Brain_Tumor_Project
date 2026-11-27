"""Public Qiskit quantum package exports."""


def test_qiskit_quantum_exports():
    from models.quantum import QiskitVQC, QuantumDimensionalityReducer, build_vqc_circuit

    assert callable(QiskitVQC)
    assert callable(QuantumDimensionalityReducer)
    assert callable(build_vqc_circuit)
