# Phase H.2 Verification Report

## Qiskit loader fix

Generic `QiskitVQC16.load()` now restores a serialized model directly, without requiring the frozen candidate's exact training configuration or a paired reducer file. Generic validation checks the supported 16-qubit/two-layer shape and valid saved settings. The frozen candidate loader separately enforces its approved configuration, reducer contract, and both pinned SHA-256 hashes.

The regression that failed for `batch_size=1` now passes; the training test also asserts that `batch_size`, `learning_rate`, and `max_epochs` survive serialization.

## Regression suites

| Suite | Result |
| --- | ---: |
| Qiskit | 13 passed |
| Hybrid pipeline | 14 passed, 5 subtests passed |
| Dashboard | 12 passed |
| Classical models | 2 passed |
| Segmentation | 19 passed |
| Data loading, dataset building, normalization, slice features | 36 passed, 12 subtests passed |
| PennyLane regressions | 31 passed, 25 subtests passed |

Totals: **127 tests passed, 0 failed; 42 subtests passed.** The Qiskit serialization regression was rerun separately after adding its configuration restoration assertions: **1 passed**.

## Frozen artifacts

- Qiskit model SHA-256: `4e2d51632eae4402c0b3686cdb936dbede162c8e60617737213b3a8a3788408e` — matches the pinned digest.
- Paired reducer SHA-256: `5dc1ff28244d7e0ee7596c0c1e4ebebc5a425137dcc5bc8ee6674c9180cb7169` — matches the pinned digest.
- Qiskit status remained **Trained and Evaluated — Experimental**. No model, reducer, MRI, mask, or metric artifact was modified.

## Desktop browser verification

Chrome at **1440×1000** verified dashboard startup, the no-tumor example, original and enhanced MRI images, patient navigation, Qiskit VQC-16 selection and live Qiskit predictions, held-out metrics displayed to two decimal places, scientific disclosure, ground-truth mask rendering, U-Net panel, and slice navigation. Browser JavaScript errors: **0**. All observed API requests returned HTTP 200.

Fresh screenshots are in `screenshots/`:

- `01_dashboard_desktop.png`
- `02_original_enhanced_mri.png`
- `03_qiskit_live_metrics_desktop.png`
- `04_unet_and_ground_truth.png`
- `05_live_slice_prediction.png`
- `06_no_tumor_slice_example.png`

Machine-readable browser results: `desktop_verification.json`.

## Remaining issues

No in-scope issues found. Mobile responsiveness and the reported mobile overflow were excluded from this phase.
