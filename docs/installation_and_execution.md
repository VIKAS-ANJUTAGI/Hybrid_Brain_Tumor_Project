# Installation and execution guide

## Environment

The repository's README setup targets Python 3.11. From PowerShell at the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the Python launcher is unavailable, use the installed Python 3.11 executable to create the environment. The requirements include NumPy, NiBabel, pandas, scikit-learn, joblib, matplotlib, OpenCV, Synapse client, Qiskit, and PyTorch.

## Dataset location and preparation

MRI data are not bundled. Obtain authorized BraTS-GLI data, then extract each patient's five NIfTI volumes under one root with folders named `BraTS-GLI-<patient-id>`. Each folder must include suffixes `t1c`, `t1n`, `t2w`, `t2f`, and `seg` (the loader resolves `.nii.gz` or `.nii`). Do not commit data or credentials.

`config/settings.py` selects `data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData` if it exists; otherwise it uses the configured external Windows path. Edit `_LOCAL_EXTRACTED` / `_EXTERNAL_EXTRACTED` for the machine in use. The archive setting is similarly local/external. `scripts/download_dataset.py` is a Synapse-authenticated helper with fixed paths in the script and no command-line arguments; inspect/configure it before use.

The frozen experiment already has a patient-level dataset manifest and CSV files at `results/phase2_full_dataset_seed42/`. If creating a fresh dataset from configured MRI volumes, choose a new output directory because the builder requires that it not exist:

```powershell
python -m backend.dataset_builder results\phase2_full_dataset_seed42_reproduction --seed 42
```

This writes `train.csv`, `validation.csv`, `test.csv`, and `manifest.json`; it reads configured patient data. Never use a test cohort for training or dashboard demonstration. The current frozen split is 13 train, 4 validation, and 3 test patients.

## Classical model training

The following supported command fits Logistic Regression and Random Forest using the generated CSVs, evaluates on validation, and writes a new timestamped result directory. It does not load `test.csv`:

```powershell
python -m models.classical.train_baselines `
  --dataset-dir results\phase2_full_dataset_seed42_reproduction `
  --results-root results `
  --seed 42
```

This is the reproducible training workflow, not a required setup step for opening the dashboard when the saved artifacts already exist.

## Quantum model inference

Phase J uses direct parameter migration and does not retrain VQC-2/4/8. The historical PennyLane training source and original artifacts are retained for provenance; the active application does not import PennyLane. Migrated Qiskit model and reducer files are stored separately in `results/phase_j_qiskit_migration_20261127/`.

```powershell
The generic circuit and inference model support 2, 4, 8, and 16 qubits. The imported weight tensors retain shape `(2, n_qubits, 2)`, and inference uses the experiment's frozen scale and bias.

### Frozen Qiskit VQC-16 inference

The dashboard's Qiskit VQC-16 option uses only the Phase F.2 frozen model and paired reducer under `results/phase_f_qiskit_vqc16/phase_f2_final_test_evaluation/frozen_candidate/`. The loader checks both pinned SHA-256 digests and the 16-feature/two-layer/64-parameter model configuration; it does not train or refit preprocessing. The full `requirements.txt` installs the active Qiskit and U-Net dependencies.

## U-Net training

The repository's actual U-Net training entry point is `scripts/train_unet.py`, with `--manifest` and `--dataset-root` arguments. It trains a new CPU run (five epochs, batch size two, seed 42 as configured in the script) and writes a timestamped checkpoint, metrics, history, and validation PNGs under `results/segmentation_runs/`:

```powershell
python scripts/train_unet.py `
  --manifest results\phase2_full_dataset_seed42\manifest.json `
  --dataset-root data\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
```

Training is not necessary for the dashboard when its saved checkpoint is present. The current frozen U-Net checkpoint is at `results/segmentation_runs/unet_baseline_20261120T173712Z/best_checkpoint.pt`.

## Loading existing artifacts and starting the dashboard

The dashboard loads these existing artifacts by default:

| Model | Required files |
|---|---|
| Logistic Regression | `results/classical_baselines_seed42_20261118T170148_799890Z/logistic_regression.joblib` |
| Random Forest | `results/classical_baselines_seed42_20261118T170148_799890Z/random_forest.joblib` |
| Qiskit VQC-2 | `results/phase_j_qiskit_migration_20261127/vqc_2qubit.joblib` and `reducer_2qubit.joblib` in the same directory |
| Qiskit VQC-4 | `results/phase_j_qiskit_migration_20261127/vqc_4qubit.joblib` and `reducer_4qubit.joblib` in the same directory |
| Qiskit VQC-8 | `results/phase_j_qiskit_migration_20261127/vqc_8qubit.joblib` and `reducer_8qubit.joblib` in the same directory |
| Qiskit VQC-16 | `results/phase_f_qiskit_vqc16/phase_f2_final_test_evaluation/frozen_candidate/qiskit_vqc16.joblib` and `reducer_16qubit.joblib` in the same directory |
| U-Net | `results/segmentation_runs/unet_baseline_20261120T173712Z/best_checkpoint.pt` |

The dashboard also needs `results/phase2_full_dataset_seed42/validation.csv`, the segmentation checkpoint's validation-patient metadata, and accessible MRI volumes for permitted validation patients. Saved comparison displays use recorded validation reports and the separate Phase J inference-only test metrics for VQC-2/4/8; the Phase F.2 VQC-16 metrics remain unchanged. If required artifacts or validation data are missing, the dashboard reports an unavailable-artifact or validation-data error; it does not train replacement models. It intersects validation CSV patients with checkpoint validation IDs and keeps the held-out test cohort out of the interactive selector.

The `/api/health` route reports service/artifact presence, and `/api/models` lists detector families and availability. Qiskit metrics shown in the held-out comparison come from the frozen `test_metrics.json`; dashboard predictions are computed live and never read from `test_predictions.csv`.

Start from the repository root:

```powershell
python -m dashboard.app
```

Open <http://127.0.0.1:8000>. Stop the local server with Ctrl+C.

## Verification commands

Run the project's regression suite and source checks from the root:

```powershell
python -m pytest -q
python -m compileall -q backend config dashboard feature_extraction models preprocessing scripts tests
node --check dashboard/static/dashboard.js
git diff --check
```

These commands do not train models. Dashboard demonstrations should select a validation patient only. The final test evaluation script is not part of setup and must not be rerun for this frozen submission.
