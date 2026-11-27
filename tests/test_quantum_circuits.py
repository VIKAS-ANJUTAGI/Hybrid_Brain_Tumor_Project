"""Architecture checks for all supported Qiskit VQC sizes."""

import numpy as np
from qiskit.primitives import StatevectorEstimator

from models.quantum.qiskit_vqc import build_vqc_circuit


def test_architecture_and_zero_angle_expectation_for_all_models():
    estimator = StatevectorEstimator(default_precision=0.0)
    for n_qubits in (2, 4, 8, 16):
        spec = build_vqc_circuit(n_qubits, 2)
        assert len(spec.input_params) == n_qubits
        assert len(spec.weight_params) == 4 * n_qubits
        assert spec.observable.num_qubits == n_qubits
        assert spec.circuit.count_ops().get("ry") == 3 * n_qubits
        assert spec.circuit.count_ops().get("rz") == 2 * n_qubits
        expected_cx_per_layer = n_qubits - 1 + int(n_qubits > 2)
        assert spec.circuit.count_ops().get("cx") == 2 * expected_cx_per_layer
        values = {p: 0.0 for p in (*spec.input_params, *spec.weight_params)}
        bound = spec.circuit.assign_parameters(values)
        result = estimator.run([(bound, spec.observable)]).result()[0].data.evs
        np.testing.assert_allclose(result, 1.0, atol=1e-15, rtol=0)
