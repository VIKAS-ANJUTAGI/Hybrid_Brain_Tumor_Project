# Phase G — Qiskit VQC-16 Integration Report

## Outcome

Integrated the Phase F.2 frozen Qiskit VQC-16 as `qiskit_vqc_16` in the slice-level hybrid pipeline and dashboard. The model loads with its paired reducer through the shared cache; loading verifies the pinned SHA-256 values, architecture, input order, model configuration, and fitted preprocessing state. Missing artifacts and hash/configuration mismatches fail explicitly. No PennyLane fallback, retraining, reducer refit, or held-out test reevaluation was used.

The detector keeps class order `[0, 1]`, returns positive-class probabilities, and uses the existing 0.5 slice threshold. The original conditional PyTorch U-Net remains unchanged. API responses identify the selected detector and live inference source.

The dashboard selector separates classical, PennyLane, and Qiskit models. Qiskit VQC-16 metrics come from `test_metrics.json`; the test-predictions CSV is not used for inference. Its row is not highlighted as a best-performing model. Status is **Trained and Evaluated — Experimental**; it is not described as production-ready or clinically validated.

## Frozen artifact and regression checks

- Frozen model SHA-256: `4e2d51632eae4402c0b3686cdb936dbede162c8e60617737213b3a8a3788408e`
- Frozen reducer SHA-256: `5dc1ff28244d7e0ee7596c0c1e4ebebc5a425137dcc5bc8ee6674c9180cb7169`
- The model has 16 inputs, 16 qubits, two layers, and 64 trainable quantum parameters.
- Reducer validation confirms the original fitted 16-feature StandardScaler and clipped MinMax angle scaling to [-pi, pi], without PCA.
- Eleven frozen/classical/PennyLane/U-Net model artifacts matched the hashes recorded by the Phase F.2 manifest.
- Saved Phase F.2 test results were not written or re-evaluated. Current read-only file hashes: `test_metrics.json` `54f4f3f05c27e4a92f42e30404d0025ea8b969ada6d44314a821205d5d084986`; `test_predictions.csv` `f9f2728859240bafc15dc8f062b65ce4f00f4604572532506ce14d20ed531fce`.

## Verification

| Check | Result |
|---|---|
| Qiskit artifact loader, circuit, parameters, observable, parity, and gradient tests (isolated Qiskit environment) | 11 passed |
| Hybrid pipeline detector tests, including saved classical/PennyLane predictions, class ordering, threshold, and missing artifact | 14 passed |
| Dashboard tests, including model/status API, image views, live-source metadata, and missing-artifact response | 12 passed |
| Classical baseline tests | 2 passed |
| U-Net segmentation tests | 19 passed |
| Data-loading tests | 8 passed |
| JavaScript syntax, Python compilation, and `git diff --check` | Passed |

An HTTP smoke test on an allowed BraTS validation patient analyzed all 155 slices with live Qiskit inference: 103 positive and 52 negative. Conditional U-Net inference completed on 109 selected slices and produced 84 nonempty predicted masks. The API reported 0.5 classification and segmentation thresholds, and the detector/source fields identified Qiskit live inference. Existing Logistic Regression, Random Forest, and PennyLane VQC-2/4/8 models also returned valid probabilities on a BraTS validation slice.

An initial JavaScript syntax check during implementation caught a missing parenthesis; it was corrected before the final passing syntax check. No browser screenshots were captured.

## Outstanding input

The separate no-tumor dataset was requested at the first position in the patient selector, but its source path and layout have not been supplied yet (“i provide later”). That item remains blocked; no path or data format was guessed, and no separate dataset was loaded. The current dashboard remains bounded to its existing validation cohort. Provide the dataset location and layout to complete that portion.

## Files changed for Phase G

- `models/quantum/qiskit_artifact_loader.py`
- `models/integration/hybrid_pipeline.py`
- `dashboard/app.py`
- `dashboard/static/dashboard.js`
- `dashboard/static/index.html`
- `docs/architecture.md`
- `docs/installation_and_execution.md`
- `tests/test_hybrid_pipeline.py`
- `tests/test_dashboard.py`
- `tests/test_qiskit_artifact_loader.py` (new)
- `docs/phase_g_qiskit_vqc16_integration_report.md` (this report)

No saved model, reducer, test metric, or prediction artifact was modified.
