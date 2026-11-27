# Phase J - Qiskit-only VQC migration

## Outcome

VQC-2, VQC-4, and VQC-8 were migrated by importing their saved weights, scale, and bias. Their already fitted reducers were copied byte-for-byte. VQC-16 remains the existing frozen Qiskit implementation and artifact. No retraining or reducer fitting was performed.

## Architecture and provenance

All four circuits use Y angle encoding, two layers of per-qubit Ry then Rz rotations, the original ordered linear CNOT chain with ring closure only for n>2, and Z measurement on qubit 0. The classical head remains sigmoid(scale * expectation + bias), with logits clipped to [-30,30] and class threshold 0.5. Smaller models used PCA(n_components=n) between their fitted StandardScaler and clipped MinMaxScaler; their reducers were trained on the full training split, while their model training used a 200-row subset.

Training config: learning rate 0.05, 3 epochs, batch size 16, balanced class weights, seed 42. Validation metrics came from validation.csv; test data were not used until the separate inference-only evaluation. Target: 1 when a slice has any nonzero segmentation-mask voxel.

## SHA-256 hashes

### Original PennyLane models and matching reducers

| Artifact | SHA-256 |
|---|---|
| vqc_2 | `5fae20a7df243b3fd6d740efbe8faecd019507a8231f09b31bc74eee3b8c1af3` |
| vqc_2_reducer | `334879736dfacedab184b66cb60224bfb12386145f35ed9ffd1a1a135826955e` |
| vqc_4 | `939865b0c03dc1f45a98a58b38ce79c8c78e189459a2e53f19874216bd632c86` |
| vqc_4_reducer | `c17e327f40cf1a725ab2ea5f7759bea4c6c4d037dc47cb288117bf7a9ce19385` |
| vqc_8 | `9ee220d69c19d1cd739520447a3ed6af954cdb4994513404be5113a4f761edac` |
| vqc_8_reducer | `0390139a8a14f9400e1df9b8847e3d03ffedc9a80562308e4548a2ccd0cf45d5` |

### Frozen Qiskit VQC-16 artifacts

| Artifact | SHA-256 |
|---|---|
| qiskit_vqc16_model | `4e2d51632eae4402c0b3686cdb936dbede162c8e60617737213b3a8a3788408e` |
| qiskit_vqc16_reducer | `5dc1ff28244d7e0ee7596c0c1e4ebebc5a425137dcc5bc8ee6674c9180cb7169` |

### New migration artifacts

| Artifact | SHA-256 |
|---|---|
| reducer_2qubit.joblib | `334879736dfacedab184b66cb60224bfb12386145f35ed9ffd1a1a135826955e` |
| reducer_4qubit.joblib | `c17e327f40cf1a725ab2ea5f7759bea4c6c4d037dc47cb288117bf7a9ce19385` |
| reducer_8qubit.joblib | `0390139a8a14f9400e1df9b8847e3d03ffedc9a80562308e4548a2ccd0cf45d5` |
| vqc_2qubit.joblib | `05e31f96cca8a2a4e237579cbe389eb7818a3f46d8f8f81a8039d55f37aab922` |
| vqc_4qubit.joblib | `a98e7b29ee78c40efa966967d40d7e10ffb9bd73f17227901c79f558faa168d1` |
| vqc_8qubit.joblib | `56bce8930771b6ee8438f15163e9edcde251dbdcc2f3f8cf257bf79bf56053f1` |

Original model/reducer hashes remained unchanged. The migrated reducers have the same hashes as their original counterparts.

## Numerical equivalence

Float64 ideal simulation; `atol=1e-8`, `rtol=1e-8`. Five deterministic validation samples were used for expectation/probability/prediction checks; two samples were used for all quantum weight gradients.

| Model | Max expectation difference | Max probability difference | Max gradient difference | Predictions |
|---|---:|---:|---:|---|
| VQC-2 | 1.11e-16 | 0 | 2.22e-16 | Equal |
| VQC-4 | 2.22e-16 | 2.22e-16 | 1.67e-16 | Equal |
| VQC-8 | 5.55e-16 | 1.11e-16 | 4.44e-16 | Equal |

## Frozen test inference results

Same 465-row test.csv and target definition as the saved historical evaluation. No training, threshold tuning, or test-based selection was performed. Every migrated prediction matched its historical PennyLane counterpart; probability differences were at most `3.34e-16`, and each saved historical metric difference was zero.

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Qiskit VQC-2 | 0.3398 | 0.3398 | 1.0000 | 0.0000 | 0.5072 | 0.5546 |
| Qiskit VQC-4 | 0.7527 | 0.5947 | 0.8544 | 0.7003 | 0.7013 | 0.7709 |
| Qiskit VQC-8 | 0.7462 | 0.5901 | 0.8291 | 0.7036 | 0.6895 | 0.7618 |

Prediction CSVs and exact metrics are in this directory. Detector-gated hybrid Dice was not recalculated for these inference-only runs. Qiskit VQC-16 model, reducer, test_metrics.json, test_predictions.csv, and model_comparison.csv hashes remain unchanged from Phase F.2; those test results were not modified. Their result-file SHA-256 values are: test_metrics.json `54f4f3f05c27e4a92f42e30404d0025ea8b969ada6d44314a821205d5d084986`, test_predictions.csv `f9f2728859240bafc15dc8f062b65ce4f00f4604572532506ce14d20ed531fce`, model_comparison.csv `14f4f2ace75ae2a9f8ade8542efa3d383a4a809f5cdbbd21c2fd66df9886299b`.

## Integration and dependencies

The pipeline loads each VQC with its matching reducer. Dashboard names and engine labels identify all four as Qiskit. The generic circuit and artifacts are separate from the strict VQC-16 hash validator. PennyLane was removed from active requirements and its original source was moved under `archive/pennylane_source/`.

## Verification

- Numerical expectation, probability, prediction, and gradient equivalence passed for VQC-2/4/8.
- Full regression suite: 109 passed and 30 subtests passed with PennyLane uninstalled (Qiskit 2.6.1).
- Qiskit VQC-16 model and reducer hashes match the frozen Phase F.2 manifest.
- No quantum advantage is claimed. Results remain limited by 200 quantum training samples and a three-patient test cohort.
