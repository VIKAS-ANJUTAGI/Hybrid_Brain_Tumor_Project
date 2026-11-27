from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator

from models.quantum.qiskit_circuit import build_vqc16_circuit


def test_z0_observable_on_computational_basis_states():
    spec = build_vqc16_circuit()
    estimator = StatevectorEstimator(default_precision=0.0)
    for flipped, expected in ((None, 1.0), (0, -1.0), (1, 1.0)):
        circuit = QuantumCircuit(16)
        if flipped is not None:
            circuit.x(flipped)
        result = estimator.run([(circuit, spec.observable)]).result()[0].data.evs
        assert abs(float(result) - expected) < 1e-12
