# Phase D — PennyLane to Qiskit Migration Design

## Scope and status

This is a read-only migration design. No source files or artifacts were changed; no packages were installed or removed; no model was trained or evaluated; and dashboard status was not changed. The report separates source-verified findings from proposed design choices. Numerical equivalence has **not** been executed or established.

## 1. Existing PennyLane architecture

**Verified in source:** `VariationalQuantumClassifier` builds a PennyLane `default.qubit` QNode with `diff_method="parameter-shift"`. VQC-16 accepts 16 input angles and trainable weights shaped `(2, 16, 2)`. The circuit returns the expectation of `PauliZ(0)`. The classifier computes `sigmoid(scale * expectation + bias)`, clipping logits to `[-30, 30]`, and trains with class-weighted binary cross-entropy, mini-batches, and PennyLane Adam.

`predict_proba` returns an `(N, 2)` array ordered as negative then positive probabilities. `predict` thresholds the positive probability at 0.5. The model's save/load implementation persists weights, bias, scale, hyperparameters, and training loss history.

## 2. Exact circuit gate sequence

**Verified in source:**

1. For each wire 0 through 15, apply `RY(features[wire])`.
2. For each of two ansatz layers, in layer order:
   - For each wire 0 through 15, apply `RY(weights[layer, wire, 0])`, then `RZ(weights[layer, wire, 1])`.
   - Apply CNOTs in this order: `(0→1), (1→2), …, (14→15), (15→0)`.
3. Measure the expectation of Pauli-Z on wire 0.

The entangler ordering and direction come directly from `models/quantum/ansatz.py`.

**Qiskit indexing requirement:** Qiskit Pauli labels conventionally display the highest-index qubit on the left, so a manually composed label can select the wrong qubit. Prefer `SparsePauliOp.from_sparse_list([("Z", [0], 1)], num_qubits=16)` where supported, and verify observable behavior against basis states or an equivalent explicit test. Do not rely on string intuition alone.

## 3. Exact preprocessing transformation

**Verified in source:** the VQC-16 reducer performs:

`16 raw features → fitted StandardScaler → no PCA → fitted MinMaxScaler(feature_range=(-π, π), clip=True)`

The scalers are fitted on the supplied training features; `transform` applies stored statistics. Output is `float64`. Reuse the exact fitted reducer artifact; do not refit either stage during migration.

## 4. Saved model artifact details

**Verified by artifact inventory:** the repository contains:

- `results/quantum_models_seed42_20261118T175518_245184Z/vqc_16qubit.joblib`
- `results/quantum_models_seed42_20261118T175518_245184Z/reducer_16qubit.joblib`

A second 16-qubit reducer exists in another run directory. Pair artifacts using their run directory and training records, not by selecting the newest reducer.

**Not verified by reading serialized contents:** actual numeric weights, saved scale and bias, loss history, optimizer state, reducer fitted values, and corresponding VQC-16 training configuration/history. Source save/load indicates that artifacts created by the current implementation contain `weights`, `bias`, `scale`, and `training_loss_history`; optimizer state is not saved. Confirm the actual artifact fields and pairing before implementation.

## 5. PennyLane-to-Qiskit parameter mapping

Assuming the saved weights use the standard `(2, 16, 2)` layout, map values directly without transposition:

| PennyLane weight index | Qiskit circuit parameter |
|---|---|
| `weights[l, q, 0]` | `θ_ry_l_q`, angle of `RY` on qubit `q`, layer `l` |
| `weights[l, q, 1]` | `θ_rz_l_q`, angle of `RZ` on qubit `q`, layer `l` |

Use deterministic parameter ordering (layer → qubit → axis). Keep feature parameters separate from trainable ansatz parameters.

**Recommendation:** first import the existing weights, scale, and bias into a Qiskit inference model and check semantic parity. After parity passes, train a separate Qiskit model from documented initialization on the same training split and seed when comparing training outcomes. Treat fine-tuning from imported PennyLane weights as a distinct experiment. Exact Adam continuation is unavailable because optimizer state is not stored by the source serialization implementation.

## 6. Proposed Qiskit architecture

Construct the circuit explicitly with `QuantumCircuit(16)` and named feature and ansatz parameters. Preserve the gate sequence above; do not replace it with an unrelated high-level VQC classifier or generic ansatz.

Evaluate `EstimatorQNN` with `TorchConnector` as the primary quantum component. Keep `scale` and `bias` as ordinary trainable PyTorch parameters, followed by the existing sigmoid behavior. Verify connector parameter ordering and gradient semantics on small circuits before importing the 16-qubit artifact.

A custom Qiskit parameter-shift loop is a viable alternative if it provides clearer batching, gradient, or parity control. PyTorch can still own scale/bias, loss, and Adam optimization. Preserve the existing `fit`, `predict_proba`, and `predict` interface.

## 7. Gradient and optimizer strategy

Use existing learning rate, epochs, batch size, class weighting, random seed, and loss definition after confirming exact values from the artifact or run records. Preserve the `1e-7` loss epsilon and clipped sigmoid semantics for training reproduction.

There are 64 trainable circuit angles. A standard two-shift parameter-shift rule requires 2 expectation evaluations per trainable angle per sample: **128 shifted expectation evaluations per sample**, plus forward expectation evaluations. For batch size `B`, a straightforward gradient step therefore requires `128B` shifted evaluations plus forward evaluations. Batching can reduce execution overhead, not the fundamental number of shifts. Scale and bias gradients are classical and do not add quantum evaluations.

Confirm that the pinned QNN/connector/backend combination supports exact expectations and the intended parameter-shift gradients. Otherwise implement explicit shifts and aggregate circuit evaluations in bounded batches. These are design expectations, not measured benchmarks.

## 8. Simulator configuration

Use an ideal CPU statevector simulator for initial parity and exact expectation values. A 16-qubit complex-double statevector requires approximately 1 MiB for amplitudes alone (`2^16 × 16 bytes`); backend and batch overhead increase memory use. Bound circuit batching and benchmark it on the target CPU.

Record seeds for data shuffling, initialization, and simulator execution. Seeds should not affect noiseless exact expectations but help reproduce shot-based experiments. Keep optional finite-shot evaluation separate and label the shot count and seed. Do not provide training-time estimates before benchmarking. Record wall time, peak memory, batch size, and simulator/backend versions.

## 9. Dependency compatibility matrix

The project virtual environment uses Python 3.11.9; a Python 3.11 interpreter is also installed. Existing `requirements.txt` lists PennyLane but no Qiskit packages. Installed package versions were not enumerated.

| Package | Proposed role | Compatibility notes |
|---|---|---|
| `qiskit` | Circuits, parameters, observables, primitives | Required; pin with compatible QML and Aer versions |
| `qiskit-aer` | Local CPU simulation | Required for Aer; verify Windows/Python 3.11 wheel and primitive integration |
| `qiskit-machine-learning` | `EstimatorQNN`, `TorchConnector` | Optional with a custom loop; current PyPI metadata lists Python ≥3.10 |
| `torch` | Hybrid optimization and connector support | Already a project dependency; retain a compatible installed version |

Current package metadata consulted: [Qiskit Machine Learning on PyPI](https://pypi.org/project/qiskit-machine-learning/), [Qiskit Aer on PyPI](https://pypi.org/project/qiskit-aer/), and [Qiskit Aer 0.18.2 metadata](https://pypi.org/project/qiskit-aer/0.18.2/). This does not establish a mutually resolved Windows environment. Exact versions and wheel availability must be checked together before implementation; no packages were installed.

## 10. Numerical equivalence test plan

This is a proposed plan; equivalence has not been executed or claimed.

- Load the paired PennyLane model and reducer; feed identical already-preprocessed samples and identical weights, scale, and bias to each framework.
- Compare quantum expectation values first, then probabilities and predicted labels.
- Cover multiple representative samples and preprocessing clipping cases. Explicitly prove the Qiskit observable measures qubit 0.
- Initially target `atol=1e-8` and `rtol=1e-8` for expectations and probabilities in float64 ideal simulation. Record any relaxation and its numerical justification.
- Compare parameter-shift gradients on deterministic samples; cross-check selected entries with centered finite differences at multiple step sizes. Check all 64 weight gradients and scale/bias gradients for finiteness.
- If results differ, inspect Pauli ordering, parameter binding order, CNOT control/target order, statevector endianness, and simulator precision.

## 11. Training and evaluation strategy

1. Perform an import/parity check using identical preprocessed validation samples.
2. Keep the imported checkpoint as a reference; write any Qiskit artifact to a new path with framework/version metadata.
3. After parity passes, train a separate Qiskit experiment with the same split and documented initialization/seed; compare validation metrics to PennyLane. Do not use test data for model selection.
4. Label fine-tuning from imported weights as a separate experiment.
5. Preserve and identify preprocessing artifacts using paths and hashes so model/reducer pairing remains auditable.

## 12. Integration files requiring future modifications

- `models/quantum/`: add the Qiskit implementation and compatible artifact loader; retain PennyLane paths for VQC-2/4/8 until separately migrated.
- `models/quantum/train_quantum.py` and `models/quantum/evaluate_comparison.py`: select backend/model explicitly and write new-run artifacts without replacing PennyLane artifacts.
- `models/integration/hybrid_pipeline.py`: current supported detector set excludes VQC-16; add it only after parity and integration checks, using its paired reducer.
- Quantum tests and `tests/test_hybrid_pipeline.py`: add tests for gate order/direction, observable index, parameter mapping, artifact loading, parity, gradients, and prediction interface.
- Dashboard prediction/status code: do not change status as part of the migration design. Any future VQC-16 availability should follow the existing explicit status mechanism.

## 13. Risks and unresolved questions

- Serialized VQC-16 and reducer contents, fitted parameters, run pairing, and training records have not been inspected. Confirm before implementation.
- The results inventory did not reveal an obvious VQC-16 training history/config file; determine whether it is embedded in validation JSON or unavailable.
- Exact Qiskit compatibility and wheel availability for the project's Windows/Python 3.11 environment remain to be resolved.
- Primitive API changes can affect `EstimatorQNN` and `TorchConnector`; pin versions and run a smoke check.
- Matching forward outputs does not establish matching gradients or training trajectories.
- Optimizer state is not stored by the current model serialization, preventing exact Adam continuation.

## 14. Recommended implementation sequence

1. Inspect serialized model and reducer fields; identify the exact training run/config/history and record artifact hashes without modifying source artifacts.
2. Resolve and pin compatible Qiskit, Aer, and QML versions for Python 3.11 and Windows.
3. Implement the explicit circuit and verify gate order, CNOT direction, parameter order, and qubit-0 observable.
4. Add artifact import and parity/gradient tests while retaining PennyLane paths.
5. Run parity on identical preprocessed samples and resolve mismatches before training.
6. Train and evaluate a separate Qiskit run; compare validation results.
7. Integrate VQC-16 into the hybrid pipeline only after checks pass; leave dashboard status unchanged until separately approved.

**Approval boundary:** this document records Phase D design only. Implementation and artifact changes require subsequent approval.
