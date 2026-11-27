"""Freeze and evaluate the completed Phase F VQC-16 on the untouched test split."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.quantum.qiskit_artifact_loader import FEATURE_COLUMNS, load_qiskit_vqc16


DATA = ROOT / "results/phase2_full_dataset_seed42"
PHASE_F = ROOT / "results/phase_f_qiskit_vqc16"
RUN = PHASE_F / "experiment_a_restart_20261126T184522_618066Z"
BASELINE = ROOT / "results/final_test_evaluation_20261120T190221Z"
OUTPUT = PHASE_F / "phase_f2_final_test_evaluation"
THRESHOLD = 0.5
EXPECTED_TEST_COUNTS = {"slices": 465, "positive": 158, "negative": 307}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def metrics_for(y_true: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    predicted = (probability >= THRESHOLD).astype(np.int64)
    matrix = confusion_matrix(y_true, predicted, labels=(0, 1))
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "n_slices": int(len(y_true)),
        "class_distribution": {
            "0": int(np.count_nonzero(y_true == 0)),
            "1": int(np.count_nonzero(y_true == 1)),
        },
        "prediction_distribution": {
            "0": int(np.count_nonzero(predicted == 0)),
            "1": int(np.count_nonzero(predicted == 1)),
        },
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1_score": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability))
        if len(np.unique(y_true)) == 2
        else None,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": [0, 1],
        "threshold": THRESHOLD,
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def verify_training_artifact() -> tuple[dict[str, Any], dict[str, str]]:
    training_config = read_json(RUN / "training_config.json")
    run_manifest = read_json(RUN / "experiment_manifest.json")
    checkpoint_metadata = read_json(RUN / "final_training_checkpoint_metadata.json")
    serialization = read_json(RUN / "serialization_verification.json")
    validation = read_json(RUN / "validation_metrics.json")
    files = run_manifest["files"]

    for name in ("qiskit_vqc16.joblib", "reducer_16qubit.joblib", "training_checkpoint.pt"):
        actual = sha256(RUN / name)
        if actual != files[name]:
            raise RuntimeError(f"Experiment A artifact hash mismatch: {name}")
    if not checkpoint_metadata.get("completed") or checkpoint_metadata.get("optimizer_updates") != 39:
        raise RuntimeError("Experiment A checkpoint does not verify all 39 optimizer updates")
    runtime = training_config.get("runtime", {})
    if runtime.get("status") != "COMPLETED" or runtime.get("optimizer_updates") != 39:
        raise RuntimeError("Experiment A training configuration is not complete")
    if (training_config.get("sample_limit"), training_config.get("epochs"),
            training_config.get("batch_size"), training_config.get("learning_rate"),
            training_config.get("random_seed")) != (200, 3, 16, 0.05, 42):
        raise RuntimeError("Experiment A training configuration differs from the frozen protocol")
    if serialization.get("passed") is not True or serialization.get(
        "max_absolute_probability_difference"
    ) != 0.0:
        raise RuntimeError("Saved model serialization consistency check did not pass")
    if validation.get("n_slices") != 620:
        raise RuntimeError("Saved validation metrics do not cover the expected validation split")
    expected_validation = {
        "accuracy": 0.6129032258064516,
        "precision": 0.4945945945945946,
        "recall": 0.7754237288135594,
        "specificity": 0.5130208333333334,
        "f1_score": 0.6039603960396039,
        "roc_auc": 0.7163885946327684,
    }
    if any(not np.isclose(validation.get(key), value, atol=1e-12) for key, value in expected_validation.items()):
        raise RuntimeError("Saved validation metrics differ from the reported Experiment A results")

    original_model_hash = sha256(RUN / "qiskit_vqc16.joblib")
    original_reducer_hash = sha256(RUN / "reducer_16qubit.joblib")
    phase_e_reducer_hash = sha256(ROOT / "results/qiskit_vqc16_phase_e/reducer_16qubit.joblib")
    if original_reducer_hash != phase_e_reducer_hash:
        raise RuntimeError("Experiment A reducer differs from the source fitted reducer")

    frozen_dir = OUTPUT / "frozen_candidate"
    frozen_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(RUN / "qiskit_vqc16.joblib", frozen_dir / "qiskit_vqc16.joblib")
    shutil.copy2(RUN / "reducer_16qubit.joblib", frozen_dir / "reducer_16qubit.joblib")
    frozen_hashes = {
        "model": sha256(frozen_dir / "qiskit_vqc16.joblib"),
        "reducer": sha256(frozen_dir / "reducer_16qubit.joblib"),
    }
    if frozen_hashes != {"model": original_model_hash, "reducer": original_reducer_hash}:
        raise RuntimeError("Frozen candidate is not byte-identical to the completed Experiment A artifacts")

    model, reducer = load_qiskit_vqc16(
        frozen_dir / "qiskit_vqc16.joblib", frozen_dir / "reducer_16qubit.joblib"
    )
    if (model.n_qubits, model.n_layers, model.learning_rate, model.max_epochs,
            model.batch_size, model.random_state) != (16, 2, 0.05, 3, 16, 42):
        raise RuntimeError("Frozen candidate model configuration does not match Experiment A")
    if reducer.n_qubits != 16 or reducer.is_fitted_ is not True:
        raise RuntimeError("Frozen candidate does not include its fitted 16-qubit reducer")

    # Validate that the copied candidate preserves predictions using validation data only.
    validation_rows = read_csv(DATA / "validation.csv")[:8]
    validation_x = np.asarray(
        [[float(row[column]) for column in FEATURE_COLUMNS] for row in validation_rows],
        dtype=np.float64,
    )
    validation_angles = reducer.transform(validation_x)
    candidate_probabilities = model.predict_proba(validation_angles)[:, 1]
    source_model, source_reducer = load_qiskit_vqc16(
        RUN / "qiskit_vqc16.joblib", RUN / "reducer_16qubit.joblib"
    )
    source_probabilities = source_model.predict_proba(source_reducer.transform(validation_x))[:, 1]
    max_difference = float(np.max(np.abs(candidate_probabilities - source_probabilities)))
    if max_difference != 0.0:
        raise RuntimeError("Frozen candidate predictions differ from the completed source model")

    provenance = {
        "source_model_sha256": original_model_hash,
        "source_reducer_sha256": original_reducer_hash,
        "frozen_model_sha256": frozen_hashes["model"],
        "frozen_reducer_sha256": frozen_hashes["reducer"],
        "source_and_frozen_files_identical": True,
        "saved_full_validation_serialization_check": serialization,
        "candidate_prediction_check": {
            "data_split": "validation",
            "rows_compared": len(validation_rows),
            "max_absolute_probability_difference": max_difference,
            "passed": True,
        },
        "model_configuration": {
            "qubits": model.n_qubits,
            "features": len(FEATURE_COLUMNS),
            "trainable_quantum_parameters": int(model.weights_.size),
            "layers": model.n_layers,
            "epochs": model.max_epochs,
            "batch_size": model.batch_size,
            "learning_rate": model.learning_rate,
            "random_seed": model.random_state,
            "training_samples": training_config["sample_limit"],
            "optimizer_updates": checkpoint_metadata["optimizer_updates"],
        },
    }
    write_json(frozen_dir / "freeze_verification.json", provenance)
    return provenance, frozen_hashes


def baseline_artifact_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    hashes = {}
    for name, artifact in manifest["model_artifacts"].items():
        path = ROOT / artifact["path"]
        actual = sha256(path)
        if actual != artifact["sha256"]:
            raise RuntimeError(f"Existing baseline artifact hash mismatch: {name}")
        hashes[name] = actual
    return hashes


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(
            f"One-shot Phase F.2 output already exists; refusing a second test evaluation: {OUTPUT}"
        )

    dataset_manifest_path = DATA / "manifest.json"
    dataset_manifest = read_json(dataset_manifest_path)
    baseline_manifest = read_json(BASELINE / "experiment_manifest.json")
    baseline_metrics = read_json(BASELINE / "detection_test_metrics.json")
    baseline_hashes_before = baseline_artifact_hashes(baseline_manifest)
    test_rows = read_csv(DATA / "test.csv")
    expected_columns = list(FEATURE_COLUMNS)
    if dataset_manifest.get("feature_columns") != expected_columns:
        raise RuntimeError("Test dataset feature order differs from the fitted reducer contract")

    test_ids = list(dataset_manifest["patient_assignments"]["test"])
    baseline_ids = baseline_manifest["test_patients"]
    if set(test_ids) != set(baseline_ids) or len(test_ids) != 3:
        raise RuntimeError("Existing baseline evaluation does not use the same three test patients")
    if sha256(dataset_manifest_path) != baseline_manifest["dataset_manifest_sha256"]:
        raise RuntimeError("Existing baseline evaluation used a different dataset manifest")
    if (baseline_manifest.get("detection_threshold") != THRESHOLD
            or baseline_manifest.get("classical_training_rows") != 2015
            or baseline_manifest.get("quantum_training_sample_limit") != 200):
        raise RuntimeError("Existing baseline metric threshold or training sample counts differ")
    test_patient_ids = {row["patient_id"] for row in test_rows}
    if test_patient_ids != set(test_ids) or len(test_rows) != EXPECTED_TEST_COUNTS["slices"]:
        raise RuntimeError("Test CSV patient cohort or slice count is not the expected held-out split")

    slice_keys = set()
    class_by_patient: dict[str, dict[str, int]] = {}
    for row in test_rows:
        patient_id = row["patient_id"]
        slice_index = int(row["slice_index"])
        target = int(row["target"])
        if target not in (0, 1):
            raise RuntimeError("Test labels must be binary")
        key = (patient_id, slice_index)
        if key in slice_keys:
            raise RuntimeError(f"Duplicate held-out slice row: {key}")
        slice_keys.add(key)
        counts = class_by_patient.setdefault(patient_id, {"0": 0, "1": 0})
        counts[str(target)] += 1
    slices_by_patient = {
        patient_id: sum(1 for row in test_rows if row["patient_id"] == patient_id)
        for patient_id in test_ids
    }
    if any(count != 155 for count in slices_by_patient.values()):
        raise RuntimeError(f"Unexpected per-patient test slice counts: {slices_by_patient}")
    actual_positive = sum(int(row["target"]) for row in test_rows)
    if (len(test_rows), actual_positive, len(test_rows) - actual_positive) != (
        EXPECTED_TEST_COUNTS["slices"],
        EXPECTED_TEST_COUNTS["positive"],
        EXPECTED_TEST_COUNTS["negative"],
    ):
        raise RuntimeError("Held-out class counts differ from the frozen cohort")
    if set(baseline_metrics["models"]) != {
        "logistic_regression", "random_forest", "vqc_2", "vqc_4", "vqc_8"
    }:
        raise RuntimeError("Existing final-test comparison is missing expected baseline models")
    for model_name, patient_metrics in baseline_metrics["models"].items():
        for patient_id in test_ids:
            previous = patient_metrics["patient_metrics"][patient_id]
            previous_matrix = previous["confusion_matrix"]
            previous_class_counts = {
                "0": sum(previous_matrix[0]),
                "1": sum(previous_matrix[1]),
            }
            if (previous["n_slices"] != slices_by_patient[patient_id]
                    or previous_class_counts != class_by_patient[patient_id]):
                raise RuntimeError(
                    f"Existing {model_name} metrics do not match test labels for {patient_id}"
                )

    OUTPUT.mkdir(parents=True, exist_ok=False)
    freeze_provenance, frozen_hashes = verify_training_artifact()
    write_json(OUTPUT / "test_cohort_preflight.json", {
        "status": "VERIFIED",
        "patients": test_ids,
        "slices_by_patient": slices_by_patient,
        "class_counts_by_patient": class_by_patient,
        "total_slices": len(test_rows),
        "positive_slices": actual_positive,
        "negative_slices": len(test_rows) - actual_positive,
        "dataset_manifest_sha256": sha256(dataset_manifest_path),
        "same_dataset_manifest_as_existing_baselines": True,
        "baseline_patient_class_counts_match_test_csv": True,
    })

    x_test = np.asarray(
        [[float(row[column]) for column in FEATURE_COLUMNS] for row in test_rows],
        dtype=np.float64,
    )
    y_test = np.asarray([int(row["target"]) for row in test_rows], dtype=np.int64)
    if not np.isfinite(x_test).all():
        raise RuntimeError("Test features contain non-finite values")

    frozen_model_path = OUTPUT / "frozen_candidate" / "qiskit_vqc16.joblib"
    frozen_reducer_path = OUTPUT / "frozen_candidate" / "reducer_16qubit.joblib"
    model, reducer = load_qiskit_vqc16(frozen_model_path, frozen_reducer_path)
    test_angles = reducer.transform(x_test)
    if test_angles.shape != (len(test_rows), 16) or not np.isfinite(test_angles).all():
        raise RuntimeError("Frozen reducer produced invalid test angle inputs")

    # The sole held-out model prediction call in this workflow.
    probabilities = model.predict_proba(test_angles)[:, 1]
    if len(probabilities) != len(test_rows) or not np.isfinite(probabilities).all():
        raise RuntimeError("Frozen VQC-16 returned invalid held-out probabilities")
    predicted = (probabilities >= THRESHOLD).astype(np.int64)
    aggregate = metrics_for(y_test, probabilities)

    prediction_path = OUTPUT / "test_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "patient_id", "slice_index", "actual_label",
                "predicted_probability", "predicted_label",
            ),
        )
        writer.writeheader()
        for row, probability, label in zip(test_rows, probabilities, predicted, strict=True):
            writer.writerow({
                "patient_id": row["patient_id"],
                "slice_index": int(row["slice_index"]),
                "actual_label": int(row["target"]),
                "predicted_probability": f"{float(probability):.17g}",
                "predicted_label": int(label),
            })

    patient_metrics: dict[str, Any] = {}
    for patient_id in test_ids:
        indices = np.asarray(
            [index for index, row in enumerate(test_rows) if row["patient_id"] == patient_id],
            dtype=np.int64,
        )
        patient_metrics[patient_id] = metrics_for(y_test[indices], probabilities[indices])
    write_json(OUTPUT / "test_metrics.json", {
        "cohort": {
            "patients": test_ids,
            "slices": len(test_rows),
            "positive_slices": actual_positive,
            "negative_slices": len(test_rows) - actual_positive,
        },
        "model": "Qiskit VQC-16",
        "threshold": THRESHOLD,
        "aggregate": aggregate,
        "patient_metrics": patient_metrics,
    })
    write_json(OUTPUT / "confusion_matrix.json", {
        "labels": ["actual_negative", "actual_positive"],
        "predicted_labels": ["predicted_negative", "predicted_positive"],
        "matrix": aggregate["confusion_matrix"],
        "tn_fp_fn_tp": [
            int(aggregate["confusion_matrix"][0][0]),
            int(aggregate["confusion_matrix"][0][1]),
            int(aggregate["confusion_matrix"][1][0]),
            int(aggregate["confusion_matrix"][1][1]),
        ],
    })

    train_samples = {
        "logistic_regression": 2015,
        "random_forest": 2015,
        "vqc_2": 200,
        "vqc_4": 200,
        "vqc_8": 200,
        "qiskit_vqc16": 200,
    }
    comparison_rows = []
    for name, result in baseline_metrics["models"].items():
        metrics = result["aggregate"]
        comparison_rows.append({
            "model": name,
            "training_samples": train_samples[name],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "specificity": metrics["specificity"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "tn": metrics["confusion_matrix"][0][0],
            "fp": metrics["confusion_matrix"][0][1],
            "fn": metrics["confusion_matrix"][1][0],
            "tp": metrics["confusion_matrix"][1][1],
        })
    comparison_rows.append({
        "model": "qiskit_vqc16",
        "training_samples": 200,
        "accuracy": aggregate["accuracy"],
        "precision": aggregate["precision"],
        "recall": aggregate["recall"],
        "specificity": aggregate["specificity"],
        "f1_score": aggregate["f1_score"],
        "roc_auc": aggregate["roc_auc"],
        "tn": aggregate["confusion_matrix"][0][0],
        "fp": aggregate["confusion_matrix"][0][1],
        "fn": aggregate["confusion_matrix"][1][0],
        "tp": aggregate["confusion_matrix"][1][1],
    })
    with (OUTPUT / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    final_hashes = {
        "model": sha256(frozen_model_path),
        "reducer": sha256(frozen_reducer_path),
    }
    if final_hashes != frozen_hashes:
        raise RuntimeError("Frozen model or reducer changed during held-out evaluation")
    source_hashes_after = {
        "model": sha256(RUN / "qiskit_vqc16.joblib"),
        "reducer": sha256(RUN / "reducer_16qubit.joblib"),
    }
    if source_hashes_after != frozen_hashes:
        raise RuntimeError("Completed Experiment A model or reducer changed during evaluation")
    baseline_hashes_after = baseline_artifact_hashes(baseline_manifest)
    if baseline_hashes_after != baseline_hashes_before:
        raise RuntimeError("An existing baseline artifact changed during Phase F.2")

    timestamp = datetime.now(timezone.utc).isoformat()
    training_config = read_json(RUN / "training_config.json")
    baseline_training_note = baseline_manifest["training_budget_fairness"]
    manifest = {
        "phase": "F.2",
        "status": "COMPLETE",
        "vqc16_integration_status": "Pending until Phase G integration and runtime verification",
        "created_utc": timestamp,
        "test_evaluation_count": 1,
        "test_model_prediction_calls": 1,
        "test_results_used_for_training_or_model_selection": False,
        "dashboard_modified": False,
        "pennylane_artifacts_modified": False,
        "frozen_candidate": {
            "directory": str((OUTPUT / "frozen_candidate").relative_to(ROOT)),
            "model_path": str(frozen_model_path.relative_to(ROOT)),
            "reducer_path": str(frozen_reducer_path.relative_to(ROOT)),
            "model_sha256": final_hashes["model"],
            "reducer_sha256": final_hashes["reducer"],
            "freeze_verification": freeze_provenance,
            "weights_modified_after_freezing": False,
        },
        "training_configuration": {
            "samples": training_config["sample_limit"],
            "qubits": 16,
            "features": 16,
            "trainable_quantum_parameters": 64,
            "epochs": training_config["epochs"],
            "batch_size": training_config["batch_size"],
            "learning_rate": training_config["learning_rate"],
            "random_seed": training_config["random_seed"],
            "optimizer_updates": 39,
            "training_duration_seconds": training_config["runtime"]["training_seconds"],
        },
        "test_cohort": {
            "patient_ids": test_ids,
            "patients": len(test_ids),
            "slices": len(test_rows),
            "positive_slices": actual_positive,
            "negative_slices": len(test_rows) - actual_positive,
            "same_dataset_manifest_as_baselines": True,
            "dataset_manifest_path": str(dataset_manifest_path.relative_to(ROOT)),
            "dataset_manifest_sha256": sha256(dataset_manifest_path),
            "test_csv_sha256": sha256(DATA / "test.csv"),
        },
        "baseline_evaluation": {
            "path": str(BASELINE.relative_to(ROOT)),
            "manifest_sha256": sha256(BASELINE / "experiment_manifest.json"),
            "same_patient_cohort_and_class_counts_verified": True,
            "metric_compatibility": (
                "All metrics are per-slice binary classification; threshold 0.5; "
                "precision/recall/F1 use zero_division=0; specificity is TN/(TN+FP); "
                "ROC-AUC uses positive-class probabilities."
            ),
            "training_sample_counts": train_samples,
            "training_budget_disclosure": baseline_training_note,
            "pennylane_and_classical_artifact_hashes_before": baseline_hashes_before,
            "pennylane_and_classical_artifact_hashes_after": baseline_hashes_after,
            "existing_baseline_artifacts_unchanged": True,
        },
        "limitations": [
            "The VQC-16 was trained on a 200-sample subset of 2,015 available training slices.",
            "The held-out test cohort contains only three patients; slice-level metrics are not independent patient-level evidence.",
            "Training sample counts differ: classical baselines used 2,015 rows; VQC-2/4/8 and VQC-16 used 200 rows.",
            "No superiority, quantum advantage, or clinical diagnostic capability is established.",
        ],
        "artifacts": {
            "predictions": str(prediction_path.relative_to(ROOT)),
            "metrics": str((OUTPUT / "test_metrics.json").relative_to(ROOT)),
            "confusion_matrix": str((OUTPUT / "confusion_matrix.json").relative_to(ROOT)),
            "comparison_csv": str((OUTPUT / "model_comparison.csv").relative_to(ROOT)),
            "report": str((OUTPUT / "final_report.md").relative_to(ROOT)),
        },
        "model_hashes_unchanged_after_evaluation": True,
    }
    write_json(OUTPUT / "experiment_manifest.json", manifest)

    headers = [
        "| Model | Train samples | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        headers.append(
            "| {model} | {training_samples} | {accuracy:.4f} | {precision:.4f} | "
            "{recall:.4f} | {specificity:.4f} | {f1_score:.4f} | {roc_auc:.4f} | "
            "{tn} | {fp} | {fn} | {tp} |".format(**row)
        )
    tn, fp, fn, tp = aggregate["confusion_matrix"][0][0], aggregate["confusion_matrix"][0][1], aggregate["confusion_matrix"][1][0], aggregate["confusion_matrix"][1][1]
    lines = [
        "# Phase F.2 — Frozen Qiskit VQC-16 final test evaluation",
        "",
        f"Evaluation completed: {timestamp}. The VQC-16 frozen candidate was evaluated once on the pre-existing untouched test split.",
        "",
        "## Frozen model and integrity",
        "",
        f"- Model SHA-256: `{final_hashes['model']}`",
        f"- Matching reducer SHA-256: `{final_hashes['reducer']}`",
        "- Model and reducer are byte-identical copies of the verified Experiment A artifacts.",
        f"- Prediction consistency: {freeze_provenance['candidate_prediction_check']['rows_compared']} validation rows, maximum probability difference `{freeze_provenance['candidate_prediction_check']['max_absolute_probability_difference']:.1f}`.",
        "- No weights were changed after freezing; no test result was used for training or model selection.",
        "",
        "## Held-out cohort",
        "",
        f"{len(test_ids)} patients, {len(test_rows)} slices: {actual_positive} positive and {len(test_rows) - actual_positive} negative. The dataset manifest SHA-256 matches the existing baseline evaluation.",
        "",
        "## Qiskit VQC-16 metrics",
        "",
        f"- Accuracy: {aggregate['accuracy']:.6f}",
        f"- Precision: {aggregate['precision']:.6f}",
        f"- Recall: {aggregate['recall']:.6f}",
        f"- Specificity: {aggregate['specificity']:.6f}",
        f"- F1-score: {aggregate['f1_score']:.6f}",
        f"- ROC-AUC: {aggregate['roc_auc']:.6f}",
        f"- Confusion matrix (rows actual [0,1], columns predicted [0,1]): `[[{tn}, {fp}], [{fn}, {tp}]]`",
        "",
        "## Per-patient metrics",
        "",
        "| Patient | Slices | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for patient_id in test_ids:
        patient = patient_metrics[patient_id]
        lines.append(
            f"| {patient_id} | {patient['n_slices']} | {patient['accuracy']:.4f} | "
            f"{patient['precision']:.4f} | {patient['recall']:.4f} | "
            f"{patient['specificity']:.4f} | {patient['f1_score']:.4f} | "
            f"{patient['roc_auc']:.4f} |"
        )
    lines += [
        "",
        "## Comparison with existing final-test results",
        "",
        *headers,
        "",
        "All six models use the same three-patient, 465-slice test manifest and compatible per-slice metric definitions at threshold 0.5. Classical models used 2,015 training rows; each PennyLane VQC and Qiskit VQC-16 used 200. The unequal sample budgets and three-patient cohort limit interpretation. These results do not establish superiority or quantum advantage.",
        "",
        "## Experimental limitations and status",
        "",
        f"Experiment A retained its 200-sample, 16-qubit, 16-feature, 64-parameter, 3-epoch, batch-16, learning-rate-0.05, seed-42 configuration (39 optimizer updates; {training_config['runtime']['training_seconds']:.2f} seconds of optimizer training). The 200-sample training limit and three-patient held-out cohort are material limitations. Original PennyLane artifacts and the dashboard were not modified. VQC-16 remains **Pending** until Phase G integration and runtime verification.",
        "",
        "## Saved artifacts",
        "",
        "- `frozen_candidate/qiskit_vqc16.joblib` and `frozen_candidate/reducer_16qubit.joblib`",
        "- `test_predictions.csv` (patient ID, slice index, actual label, predicted probability, predicted label)",
        "- `test_metrics.json`, `confusion_matrix.json`, `model_comparison.csv`, `experiment_manifest.json`",
        "",
    ]
    (OUTPUT / "final_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "metrics": aggregate,
        "patient_metrics": patient_metrics,
        "model_hashes": final_hashes,
        "test_evaluation_count": 1,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
