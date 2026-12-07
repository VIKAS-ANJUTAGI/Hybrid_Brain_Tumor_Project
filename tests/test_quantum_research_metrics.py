from models.quantum.research_metrics import architecture_metrics


def test_architecture_metrics_come_from_all_four_saved_qiskit_models():
    metrics = architecture_metrics()

    assert tuple(metrics) == ("vqc_2", "vqc_4", "vqc_8", "qiskit_vqc_16")
    assert [metrics[key]["qubit_count"] for key in metrics] == [2, 4, 8, 16]
    assert [metrics[key]["ansatz_layers"] for key in metrics] == [2, 2, 2, 2]
    assert [metrics[key]["trainable_parameter_count"] for key in metrics] == [
        10, 18, 34, 66,
    ]
    assert [metrics[key]["transpiled_circuit_depth"] for key in metrics] == [
        7, 13, 21, 37,
    ]
    assert [metrics[key]["entangling_gate_count"] for key in metrics] == [
        2, 8, 16, 32,
    ]
    assert all(
        metrics[key]["simulator_execution_method"]
        == "Exact StatevectorEstimator expectation"
        for key in metrics
    )
    assert all(metrics[key]["shots"] is None for key in metrics)


def test_gradient_and_duration_fields_preserve_saved_configuration_scope():
    metrics = architecture_metrics()

    assert [
        metrics[key]["gradient_evaluations_per_optimization_step"]
        for key in metrics
    ] == [320, 640, 1280, 2560]
    assert [
        metrics[key]["gradient_evaluation_details"]["final_partial_batch_evaluations"]
        for key in metrics
    ] == [160, 320, 640, 1280]
    assert all(metrics[key]["training_duration_seconds"] is None for key in (
        "vqc_2", "vqc_4", "vqc_8",
    ))
    assert metrics["qiskit_vqc_16"]["training_duration_seconds"] > 0
