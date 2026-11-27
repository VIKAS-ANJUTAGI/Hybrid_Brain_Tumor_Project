"""Phase F Qiskit VQC-16 reproduction, feasibility, and evaluation workflow.

Run only with the isolated qiskit-vqc16-env Python executable. CSV input is read
with the standard library so the Qiskit environment does not need pandas.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import threading
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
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
from models.quantum.qiskit_vqc_model import QiskitVQC16


DATA = ROOT / "results/phase2_full_dataset_seed42"
SOURCE = ROOT / "results/qiskit_vqc16_phase_e"
ORIGINAL = ROOT / "results/quantum_models_seed42_20261118T175518_245184Z"
OUTPUT_ROOT = ROOT / "results/phase_f_qiskit_vqc16"
SEED = 42
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.99  # PennyLane AdamOptimizer default, explicitly matched.
ADAM_EPS = 1e-8
LOSS_EPS = 1e-7
THRESHOLD = 0.5


class PeakRSS:
    def __init__(self) -> None:
        self.process = psutil.Process(os.getpid())
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_rows(rows: list[dict[str, str]], name: str) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        raise ValueError(f"{name} split is empty")
    features = np.asarray([[float(row[key]) for key in FEATURE_COLUMNS] for row in rows], dtype=np.float64)
    target_values = np.asarray([float(row["target"]) for row in rows], dtype=np.float64)
    if features.shape != (len(rows), 16) or not np.isfinite(features).all():
        raise ValueError(f"{name} feature values must be finite with exactly 16 columns")
    if not np.isfinite(target_values).all() or not np.isin(target_values, (0, 1)).all():
        raise ValueError(f"{name} targets must be finite binary values")
    targets = target_values.astype(np.int64)
    if set(np.unique(targets)) != {0, 1}:
        raise ValueError(f"{name} must represent both classes")
    return features, targets


def preflight() -> dict[str, Any]:
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_columns = list(FEATURE_COLUMNS)
    if manifest.get("feature_columns") != expected_columns:
        raise ValueError("Feature order differs from the saved manifest")
    if "any segmentation voxel" not in manifest.get("target_policy", ""):
        raise ValueError("Saved target policy is not slice-level mask presence")

    train_rows = read_csv(DATA / "train.csv")
    val_rows = read_csv(DATA / "validation.csv")
    test_rows = read_csv(DATA / "test.csv")
    split_rows = {"train": train_rows, "validation": val_rows, "test": test_rows}
    arrays = {name: validate_rows(rows, name) for name, rows in split_rows.items()}
    patient_sets = {
        name: {row["patient_id"] for row in rows}
        for name, rows in split_rows.items()
    }
    if any(patient_sets[a] & patient_sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Patient leakage across saved splits")
    if patient_sets != {name: set(manifest["patient_assignments"][name]) for name in split_rows}:
        raise ValueError("CSV patient assignments differ from the saved manifest")

    original_reducer = ORIGINAL / "reducer_16qubit.joblib"
    source_reducer = SOURCE / "reducer_16qubit.joblib"
    reducer_hash = sha256(original_reducer)
    if reducer_hash != sha256(source_reducer):
        raise ValueError("Phase E reducer is not byte-identical to the original reducer")
    model, reducer = load_qiskit_vqc16(SOURCE / "vqc_16qubit.joblib", source_reducer)
    if tuple(manifest["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("Feature names/order differ from the Qiskit artifact loader")
    if reducer.pca_ is not None or tuple(reducer.angle_scaler_.feature_range) != (-np.pi, np.pi) or not reducer.angle_scaler_.clip:
        raise ValueError("VQC-16 reducer policy verification failed")
    for name, (features, targets) in arrays.items():
        angles = reducer.transform(features)
        if not np.isfinite(angles).all() or angles.min() < -np.pi - 1e-12 or angles.max() > np.pi + 1e-12:
            raise ValueError(f"{name} angle values violate finite [-pi, pi] bounds")
        if set(np.unique(targets)) != {0, 1}:
            raise ValueError(f"{name} lacks both classes")
    test_positive = int(arrays["test"][1].sum())
    if (len(test_rows), test_positive, len(test_rows) - test_positive) != (465, 158, 307):
        raise ValueError("Held-out cohort counts differ from the expected frozen cohort")

    return {
        "status": "VERIFIED",
        "split_rows": {name: len(rows) for name, rows in split_rows.items()},
        "patient_counts": {name: len(ids) for name, ids in patient_sets.items()},
        "class_counts": {name: {str(c): int((targets == c).sum()) for c in (0, 1)} for name, (_, targets) in arrays.items()},
        "feature_columns": expected_columns,
        "patient_sets_disjoint": True,
        "reducer_sha256_original": reducer_hash,
        "reducer_sha256_phase_e": sha256(source_reducer),
        "reducer_byte_identical": True,
        "scaler_unchanged": True,
        "pca_absent": reducer.pca_ is None,
        "angle_range": list(reducer.angle_scaler_.feature_range),
        "angle_clipping": bool(reducer.angle_scaler_.clip),
        "test_counts_verified": {"slices": len(test_rows), "positive": test_positive, "negative": len(test_rows) - test_positive},
        "loaded_test_for_preflight_only": True,
        "test_labels_used_for_training_or_selection": False,
        "imported_source_model_scale": model.scale_,
    }


def weights_for(targets: np.ndarray) -> tuple[float, float]:
    count = len(targets)
    zeros = int((targets == 0).sum())
    ones = int((targets == 1).sum())
    if not zeros or not ones:
        raise ValueError("Balanced loss requires both classes")
    return count / (2.0 * zeros), count / (2.0 * ones)


def weighted_loss(probability: torch.Tensor, target: torch.Tensor, w0: float, w1: float) -> torch.Tensor:
    class_weights = torch.where(target == 1.0, torch.as_tensor(w1, dtype=target.dtype), torch.as_tensor(w0, dtype=target.dtype))
    point_loss = -(target * torch.log(probability + LOSS_EPS) + (1.0 - target) * torch.log(1.0 - probability + LOSS_EPS))
    return torch.mean(class_weights * point_loss)


def train_batch(
    model: QiskitVQC16,
    optimizer: torch.optim.Optimizer,
    angles: np.ndarray,
    targets: np.ndarray,
    class_weights: tuple[float, float],
) -> float:
    """Apply one checked update and return the loss measured on that batch."""
    optimizer.zero_grad(set_to_none=True)
    probability = model(torch.as_tensor(angles, dtype=torch.float64))
    loss = weighted_loss(probability, torch.as_tensor(targets, dtype=torch.float64), *class_weights)
    loss.backward()
    parameters = list(model.parameters())
    if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
        raise RuntimeError("Missing or non-finite trainable parameter gradient")
    before = [parameter.detach().clone() for parameter in parameters]
    optimizer.step()
    if not all(not torch.equal(old, parameter.detach()) for old, parameter in zip(before, parameters, strict=True)):
        raise RuntimeError("A trainable parameter did not update")
    return float(loss.detach())


def evaluate(model: QiskitVQC16, angles: np.ndarray, targets: np.ndarray, rows: list[dict[str, str]], class_weights: tuple[float, float]) -> tuple[dict[str, Any], np.ndarray]:
    probabilities = model.predict_proba(angles)[:, 1]
    predicted = (probabilities >= THRESHOLD).astype(np.int64)
    matrix = confusion_matrix(targets, predicted, labels=(0, 1))
    tn, fp, fn, tp = matrix.ravel()
    with torch.no_grad():
        probability_tensor = model(torch.as_tensor(angles, dtype=torch.float64))
        loss = float(weighted_loss(probability_tensor, torch.as_tensor(targets, dtype=torch.float64), *class_weights))
    metrics = {
        "n_slices": len(targets),
        "class_distribution": {"0": int((targets == 0).sum()), "1": int((targets == 1).sum())},
        "prediction_distribution": {"0": int((predicted == 0).sum()), "1": int((predicted == 1).sum())},
        "accuracy": float(accuracy_score(targets, predicted)),
        "precision": float(precision_score(targets, predicted, zero_division=0)),
        "recall": float(recall_score(targets, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1_score": float(f1_score(targets, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(targets, probabilities)) if len(np.unique(targets)) == 2 else None,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": [0, 1],
        "threshold": THRESHOLD,
        "weighted_binary_cross_entropy": loss,
    }
    if rows and "patient_id" in rows[0]:
        metrics["patient_metrics"] = {}
        for patient in sorted({row["patient_id"] for row in rows}):
            idx = np.asarray([i for i, row in enumerate(rows) if row["patient_id"] == patient])
            cm = confusion_matrix(targets[idx], predicted[idx], labels=(0, 1))
            ptn, pfp, pfn, ptp = cm.ravel()
            metrics["patient_metrics"][patient] = {
                "n_slices": int(len(idx)),
                "class_distribution": {"0": int((targets[idx] == 0).sum()), "1": int((targets[idx] == 1).sum())},
                "accuracy": float(accuracy_score(targets[idx], predicted[idx])),
                "precision": float(precision_score(targets[idx], predicted[idx], zero_division=0)),
                "recall": float(recall_score(targets[idx], predicted[idx], zero_division=0)),
                "specificity": float(ptn / (ptn + pfp)) if ptn + pfp else None,
                "f1_score": float(f1_score(targets[idx], predicted[idx], zero_division=0)),
                "roc_auc": float(roc_auc_score(targets[idx], probabilities[idx])) if len(np.unique(targets[idx])) == 2 else None,
                "confusion_matrix": cm.tolist(),
            }
    return metrics, probabilities


def reserve_output(label: str) -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = OUTPUT_ROOT / f"{label}_{stamp}"
    path.mkdir()
    return path


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def original_artifact_hashes() -> dict[str, dict[str, Any]]:
    manifest_path = ROOT / "results/final_test_evaluation_20261120T190221Z/experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts: dict[str, dict[str, Any]] = {}

    def add(name: str, relative_path: str, expected: str) -> None:
        path = ROOT / relative_path
        actual = sha256(path)
        artifacts[name] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": actual,
            "expected_sha256": expected,
            "matches_expected": actual == expected,
        }

    add("dataset_manifest", manifest["dataset_manifest_path"], manifest["dataset_manifest_sha256"])
    for name, record in manifest["model_artifacts"].items():
        add(name, record["path"], record["sha256"])
    add("integration_code", manifest["integration_code"]["path"], manifest["integration_code"]["sha256"])

    phase_e_report_path = SOURCE / "phase_e_acceptance_report.json"
    phase_e_report = json.loads(phase_e_report_path.read_text(encoding="utf-8"))
    source_artifacts = phase_e_report["artifact_integrity"]
    for name in ("vqc_16qubit.joblib", "reducer_16qubit.joblib"):
        expected = source_artifacts[name]["initial_observed_before_implementation"]
        add(f"original_{name}", str(ORIGINAL.relative_to(ROOT) / name), expected)
        phase_e_expected = phase_e_report["new_artifacts"][name]
        add(f"phase_e_{name}", str(SOURCE.relative_to(ROOT) / name), phase_e_expected)

    mismatches = [name for name, value in artifacts.items() if not value["matches_expected"]]
    if mismatches:
        raise RuntimeError(f"Original artifact hash verification failed: {', '.join(mismatches)}")
    return artifacts


def train_experiment_a(resume_checkpoint: Path | None = None) -> Path:
    pre = preflight()
    raw_train_rows = read_csv(DATA / "train.csv")
    raw_val_rows = read_csv(DATA / "validation.csv")
    x_train, y_train = validate_rows(raw_train_rows, "train")
    x_val, y_val = validate_rows(raw_val_rows, "validation")
    _, reducer = load_qiskit_vqc16(SOURCE / "vqc_16qubit.joblib")

    selection_rng = np.random.RandomState(SEED)
    expected_selected_indices = selection_rng.choice(len(x_train), size=200, replace=False)
    selected_indices = expected_selected_indices
    initial_artifact_hashes = original_artifact_hashes()
    data_manifest_hash = sha256(DATA / "manifest.json")
    source_reducer_hash = sha256(SOURCE / "reducer_16qubit.joblib")

    if resume_checkpoint is None:
        selected_indices = expected_selected_indices
        out = reserve_output("experiment_a_restart")
    else:
        resume_checkpoint = resume_checkpoint.resolve()
        out = resume_checkpoint.parent
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"Training checkpoint not found: {resume_checkpoint}")
        if resume_checkpoint.name != "training_checkpoint.pt":
            raise ValueError("Resume from a training_checkpoint.pt file")

    x_selected = reducer.transform(x_train[selected_indices])
    y_selected = y_train[selected_indices]
    w0, w1 = weights_for(y_selected)

    # Match PennyLane source: fresh RandomState(seed), U[-pi, pi] weights,
    # zero bias, unit scale; that RNG then supplies every epoch permutation.
    rng = np.random.RandomState(SEED)
    initial_weights = rng.uniform(-np.pi, np.pi, size=(2, 16, 2)).astype(np.float64)
    model = QiskitVQC16(initial_weights, 1.0, 0.0, learning_rate=0.05, max_epochs=3, batch_size=16,
                        class_weight="balanced", random_state=SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05, betas=(ADAM_BETA1, ADAM_BETA2), eps=ADAM_EPS)

    config: dict[str, Any] = {
        "experiment": "A_original_configuration_reproduction",
        "run_kind": "fresh_restart_after_unrecoverable_interruption" if resume_checkpoint is None else "resumed_restart",
        "continuation_of_interrupted_process": False,
        "random_seed": SEED,
        "python_random_seed": SEED,
        "numpy_seed": SEED,
        "torch_seed": SEED,
        "torch_deterministic_algorithms": True,
        "initialization": "RandomState(42).uniform(-pi, pi, (2,16,2)); scale=1; bias=0",
        "sample_selection": "RandomState(42).choice(2015, 200, replace=False), source order retained; indices are zero-based train.csv row positions",
        "sample_limit": 200,
        "selected_training_row_indices": selected_indices.tolist(),
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 0.05,
        "optimizer": "torch.optim.Adam; PennyLane AdamOptimizer defaults matched explicitly",
        "adam_betas": [ADAM_BETA1, ADAM_BETA2],
        "adam_epsilon": ADAM_EPS,
        "optimizer_semantics_note": "PennyLane 0.45.1 defaults are beta1=0.9, beta2=0.99, eps=1e-8. Its source applies eps to the uncorrected second moment before the bias-corrected step size; torch.optim.Adam applies eps after variance bias correction. Constants are explicit and matched, but update arithmetic is not bit-for-bit identical.",
        "class_weight_formula": "N/(2*n_c), calculated on selected 200-row training subset only",
        "class_weights": {"0": w0, "1": w1},
        "loss": "class-weighted binary cross entropy, eps=1e-7 in log terms; clipped-logit sigmoid [-30,30]",
        "quantum_simulator": "Qiskit StatevectorEstimator, exact default_precision=0.0, parameter-shift gradients",
        "precision": "float64",
        "threshold": THRESHOLD,
        "validation_selection": "all three epochs recorded; no test evaluation",
        "preflight": pre,
        "data_manifest_sha256": data_manifest_hash,
        "source_model_sha256": sha256(SOURCE / "vqc_16qubit.joblib"),
        "source_reducer_sha256": source_reducer_hash,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    (out / "reducer_16qubit.joblib").write_bytes((SOURCE / "reducer_16qubit.joblib").read_bytes())
    write_json(out / "selected_training_indices.json", {
        "seed": SEED,
        "source": "train.csv",
        "index_semantics": "zero-based row positions",
        "selected_training_row_indices": selected_indices.tolist(),
    })
    write_json(out / "original_artifact_hashes.json", {
        "before_training": initial_artifact_hashes,
        "after_training": None,
        "unchanged": None,
    })

    train_angles = x_selected
    val_angles = reducer.transform(x_val)
    process = psutil.Process(os.getpid())
    rss_start = process.memory_info().rss
    prior_state: dict[str, Any] | None = None
    if resume_checkpoint is None:
        state: dict[str, Any] = {
            "epoch": 0,
            "next_batch_index": 0,
            "epoch_indices": None,
            "batch_losses": [],
            "batch_records": [],
            "history": [],
            "optimizer_updates": 0,
            "rng_state": rng.get_state(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "run_started_utc": config["started_utc"],
            "training_seconds": 0.0,
            "validation_seconds": 0.0,
            "active_process_seconds": 0.0,
            "peak_rss_bytes": rss_start,
            "peak_tracemalloc_bytes": 0,
        }
    else:
        prior_state = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
        if prior_state["data_manifest_sha256"] != data_manifest_hash:
            raise ValueError("Training data manifest differs from the saved checkpoint")
        if prior_state["source_reducer_sha256"] != source_reducer_hash:
            raise ValueError("Source reducer differs from the saved checkpoint")
        if prior_state["selected_indices"] != expected_selected_indices.tolist():
            raise ValueError("Checkpoint sample selection differs from the configured seed")
        if not (out / "reducer_16qubit.joblib").is_file() or sha256(out / "reducer_16qubit.joblib") != source_reducer_hash:
            raise ValueError("Checkpoint directory does not contain its matching reducer")
        selected_indices = np.asarray(prior_state["selected_indices"], dtype=np.int64)
        x_selected = reducer.transform(x_train[selected_indices])
        y_selected = y_train[selected_indices]
        train_angles = x_selected
        model.load_state_dict(prior_state["model_state_dict"])
        optimizer.load_state_dict(prior_state["optimizer_state_dict"])
        state = {key: prior_state[key] for key in (
            "epoch", "next_batch_index", "epoch_indices", "batch_losses",
            "batch_records", "history", "optimizer_updates", "rng_state",
            "python_rng_state", "numpy_rng_state", "torch_rng_state",
            "run_started_utc", "training_seconds", "validation_seconds",
            "active_process_seconds", "peak_rss_bytes", "peak_tracemalloc_bytes",
        )}
        state["prior_active_process_seconds"] = prior_state["active_process_seconds"]
        rng.set_state(state["rng_state"])
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        model.training_loss_history_ = [item["training_loss"] for item in state["history"]]
        config["started_utc"] = state["run_started_utc"]
        config["run_kind"] = "resumed_restart"

    segment_started = time.perf_counter()

    def save_checkpoint(peak_rss_bytes: int, peak_tracemalloc_bytes: int) -> None:
        state["rng_state"] = rng.get_state()
        state["python_rng_state"] = random.getstate()
        state["numpy_rng_state"] = np.random.get_state()
        state["torch_rng_state"] = torch.get_rng_state()
        state["active_process_seconds"] = state.get("prior_active_process_seconds", 0.0) + (
            time.perf_counter() - segment_started
        )
        state["peak_rss_bytes"] = max(state["peak_rss_bytes"], peak_rss_bytes)
        state["peak_tracemalloc_bytes"] = max(state["peak_tracemalloc_bytes"], peak_tracemalloc_bytes)
        checkpoint = {
            **state,
            "selected_indices": selected_indices.tolist(),
            "data_manifest_sha256": data_manifest_hash,
            "source_reducer_sha256": source_reducer_hash,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        temporary = out / "training_checkpoint.pt.tmp"
        torch.save(checkpoint, temporary)
        os.replace(temporary, out / "training_checkpoint.pt")
        write_json(out / "batch_loss_history.json", state["batch_records"])
        write_json(out / "training_validation_history.json", state["history"])
        config["runtime"] = {
            "status": "IN_PROGRESS",
            "optimizer_updates": state["optimizer_updates"],
            "training_seconds": state["training_seconds"],
            "validation_seconds": state["validation_seconds"],
            "active_process_seconds": state["active_process_seconds"],
            "peak_rss_bytes": state["peak_rss_bytes"],
            "peak_tracemalloc_bytes": state["peak_tracemalloc_bytes"],
            "last_completed_epoch": len(state["history"]),
        }
        write_json(out / "training_config.json", config)

    if prior_state is None:
        save_checkpoint(rss_start, 0)

    tracemalloc.start()
    peak_rss = PeakRSS()
    peak_rss.__enter__()
    try:
        while state["epoch"] < 3:
            if state["epoch_indices"] is None:
                state["epoch_indices"] = rng.permutation(len(train_angles)).tolist()
                state["next_batch_index"] = 0
                state["batch_losses"] = []
                save_checkpoint(peak_rss.peak, 0)

            epoch_indices = np.asarray(state["epoch_indices"], dtype=np.int64)
            batch_count = math.ceil(len(epoch_indices) / 16)
            if state["next_batch_index"] < batch_count:
                batch_index = state["next_batch_index"]
                begin = batch_index * 16
                subset_positions = epoch_indices[begin:begin + 16]
                train_rows = selected_indices[subset_positions]
                train_started = time.perf_counter()
                batch_loss = train_batch(
                    model, optimizer, train_angles[subset_positions],
                    y_selected[subset_positions], (w0, w1),
                )
                state["training_seconds"] += time.perf_counter() - train_started
                state["optimizer_updates"] += 1
                state["batch_losses"].append(batch_loss)
                state["next_batch_index"] += 1
                state["batch_records"].append({
                    "epoch": state["epoch"] + 1,
                    "batch": batch_index + 1,
                    "optimizer_update": state["optimizer_updates"],
                    "sample_count": len(subset_positions),
                    "selected_subset_positions": subset_positions.tolist(),
                    "train_csv_row_indices": train_rows.tolist(),
                    "loss": batch_loss,
                })
                save_checkpoint(peak_rss.peak, tracemalloc.get_traced_memory()[1])
                print(
                    f"A epoch={state['epoch'] + 1}/3 batch={batch_index + 1}/{batch_count} "
                    f"loss={batch_loss:.10f} updates={state['optimizer_updates']}/39",
                    flush=True,
                )
                continue

            # Preserve the original convention: arithmetic mean of batch means,
            # including the final batch of eight samples.
            training_loss = float(np.mean(state["batch_losses"]))
            validation_started = time.perf_counter()
            val_prob = model.predict_proba(val_angles)[:, 1]
            val_pred = (val_prob >= THRESHOLD).astype(np.int64)
            val_cm = confusion_matrix(y_val, val_pred, labels=(0, 1))
            v0, v1 = weights_for(y_selected)
            with torch.no_grad():
                val_loss = float(weighted_loss(
                    model(torch.as_tensor(val_angles, dtype=torch.float64)),
                    torch.as_tensor(y_val, dtype=torch.float64), v0, v1,
                ))
            state["validation_seconds"] += time.perf_counter() - validation_started
            state["history"].append({
                "epoch": state["epoch"] + 1,
                "training_loss": training_loss,
                "batch_losses": list(state["batch_losses"]),
                "validation_loss": val_loss,
                "validation_accuracy": float(accuracy_score(y_val, val_pred)),
                "validation_precision": float(precision_score(y_val, val_pred, zero_division=0)),
                "validation_recall": float(recall_score(y_val, val_pred, zero_division=0)),
                "validation_specificity": float(val_cm[0, 0] / val_cm[0].sum()),
                "validation_f1": float(f1_score(y_val, val_pred, zero_division=0)),
                "validation_roc_auc": float(roc_auc_score(y_val, val_prob)),
                "validation_confusion_matrix": val_cm.tolist(),
                "validation_rows": len(y_val),
            })
            model.training_loss_history_.append(training_loss)
            state["epoch"] += 1
            state["next_batch_index"] = 0
            state["epoch_indices"] = None
            state["batch_losses"] = []
            save_checkpoint(peak_rss.peak, tracemalloc.get_traced_memory()[1])
            print(
                f"A completed epoch={state['epoch']} train_loss={training_loss:.10f} "
                f"val_loss={val_loss:.10f}",
                flush=True,
            )
    finally:
        peak_rss.__exit__()
        _, peak_traced = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    state["active_process_seconds"] = state.get("prior_active_process_seconds", 0.0) + (
        time.perf_counter() - segment_started
    )
    state["peak_rss_bytes"] = max(state["peak_rss_bytes"], peak_rss.peak)
    state["peak_tracemalloc_bytes"] = max(state["peak_tracemalloc_bytes"], peak_traced)
    if state["optimizer_updates"] != 39 or len(state["history"]) != 3:
        raise RuntimeError("Experiment A did not complete exactly 39 updates and 3 epochs")

    rss_end = process.memory_info().rss
    model.save(out / "qiskit_vqc16.joblib")
    metrics, original_probabilities = evaluate(model, val_angles, y_val, raw_val_rows, (w0, w1))
    reloaded_model = QiskitVQC16.load(out / "qiskit_vqc16.joblib")
    reloaded_probabilities = reloaded_model.predict_proba(val_angles)[:, 1]
    max_serialization_difference = float(np.max(np.abs(original_probabilities - reloaded_probabilities)))
    if not np.allclose(original_probabilities, reloaded_probabilities, rtol=0.0, atol=1e-12):
        raise RuntimeError("Saved model predictions differ from the in-memory model")

    after_artifact_hashes = original_artifact_hashes()
    unchanged = all(
        initial_artifact_hashes[name]["sha256"] == after_artifact_hashes[name]["sha256"]
        for name in initial_artifact_hashes
    )
    write_json(out / "original_artifact_hashes.json", {
        "before_training": initial_artifact_hashes,
        "after_training": after_artifact_hashes,
        "unchanged": unchanged,
    })
    if not unchanged:
        raise RuntimeError("One or more original artifacts changed during Experiment A")

    runtime = {
        "status": "COMPLETED",
        "training_seconds": state["training_seconds"],
        "validation_seconds": state["validation_seconds"],
        "active_process_seconds": state["active_process_seconds"],
        "elapsed_wall_seconds": (
            datetime.now(timezone.utc) - datetime.fromisoformat(state["run_started_utc"])
        ).total_seconds(),
        "rss_start_bytes": rss_start,
        "rss_end_bytes": rss_end,
        "peak_rss_bytes": state["peak_rss_bytes"],
        "peak_tracemalloc_bytes": state["peak_tracemalloc_bytes"],
        "optimizer_updates": state["optimizer_updates"],
    }
    config["runtime"] = runtime
    config["serialization_verification"] = {
        "predictions_compared": len(y_val),
        "max_absolute_probability_difference": max_serialization_difference,
        "passed": True,
    }
    write_json(out / "training_config.json", config)
    write_json(out / "training_validation_history.json", state["history"])
    write_json(out / "validation_metrics.json", metrics)
    write_json(out / "serialization_verification.json", config["serialization_verification"])

    historical = {"accuracy": 0.6129, "f1_score": 0.6040, "roc_auc": 0.7164}
    manifest = {
        "status": "VERIFIED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
        "source_reducer_sha256": sha256(SOURCE / "reducer_16qubit.joblib"),
        "reducer_copy_sha256": sha256(out / "reducer_16qubit.joblib"),
        "historical_pennylane_validation": historical,
        "new_qiskit_validation": {key: metrics[key] for key in historical},
        "qiskit_model": "qiskit_vqc16.joblib",
        "continuation_of_interrupted_process": False,
        "optimizer_updates": state["optimizer_updates"],
        "validation_rows": len(y_val),
        "test_evaluation_performed": False,
        "serialization_max_absolute_probability_difference": max_serialization_difference,
        "original_artifacts_unchanged": unchanged,
    }
    run_kind_detail = (
        "(checkpoint-restored model, optimizer, RNG states, and training progress; "
        "new process, not the original interrupted OS process)"
        if config["run_kind"] == "resumed_restart"
        else "(fresh initialization after an unrecoverable interruption; not a continuation)"
    )
    report_lines = [
        "# Phase F Experiment A report",
        "",
        f"- Run kind: **{config['run_kind']}** {run_kind_detail}",
        f"- Status: **{manifest['status']}**; optimizer updates: {state['optimizer_updates']}/39",
        "- Test evaluation: **not performed**",
        "- Dashboard VQC-16 status: **Pending**",
        "",
        "## Training",
        "",
        "| Epoch | Actual epoch training loss | Validation loss | Validation accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in state["history"]:
        report_lines.append(
            f"| {record['epoch']} | {record['training_loss']:.10f} | {record['validation_loss']:.10f} "
            f"| {record['validation_accuracy']:.6f} | {record['validation_precision']:.6f} "
            f"| {record['validation_recall']:.6f} | {record['validation_specificity']:.6f} "
            f"| {record['validation_f1']:.6f} | {record['validation_roc_auc']:.6f} |"
        )
    report_lines.extend([
        "",
        "## Actual loss for each optimizer update",
        "",
        "| Update | Epoch | Batch | Rows | Actual batch loss |",
        "|---:|---:|---:|---:|---:|",
    ])
    for record in state["batch_records"]:
        report_lines.append(
            f"| {record['optimizer_update']} | {record['epoch']} | {record['batch']} "
            f"| {record['sample_count']} | {record['loss']:.10f} |"
        )
    report_lines.extend([
        "",
        "## Final validation metrics (full 620-row split)",
        "",
        f"- Accuracy: {metrics['accuracy']:.6f}",
        f"- Precision: {metrics['precision']:.6f}",
        f"- Recall: {metrics['recall']:.6f}",
        f"- Specificity: {metrics['specificity']:.6f}",
        f"- F1: {metrics['f1_score']:.6f}",
        f"- ROC-AUC: {metrics['roc_auc']:.6f}",
        f"- Confusion matrix (labels `[0, 1]`): `{metrics['confusion_matrix']}`",
        "",
        "## Runtime and integrity",
        "",
        f"- Optimizer training time: {runtime['training_seconds']:.2f} seconds",
        f"- Total validation time: {runtime['validation_seconds']:.2f} seconds",
        f"- Peak RSS: {runtime['peak_rss_bytes']} bytes",
        f"- Saved-model prediction comparison on {len(y_val)} validation rows: maximum absolute difference "
        f"{max_serialization_difference:.3g} (tolerance `1e-12`; passed)",
        f"- Original artifact SHA-256 values unchanged: **{unchanged}**",
        "- Full loss history, selected row indices, configuration, optimizer checkpoint, and paired reducer are saved beside this report.",
        "",
    ])
    (out / "experiment_a_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    write_json(out / "final_training_checkpoint_metadata.json", {
        "completed": True,
        "optimizer_updates": state["optimizer_updates"],
        "selected_indices": selected_indices.tolist(),
        "optimizer_state_preserved": True,
    })

    for path in sorted(out.iterdir()):
        if path.is_file():
            manifest["files"][path.name] = sha256(path)
    write_json(out / "experiment_manifest.json", manifest)
    print(json.dumps({
        "output_dir": str(out),
        "training_seconds": runtime["training_seconds"],
        "validation_metrics": metrics,
        "serialization_max_absolute_probability_difference": max_serialization_difference,
        "original_artifacts_unchanged": unchanged,
    }, indent=2), flush=True)
    return out


def benchmark(batch_size: int = 16) -> dict[str, Any]:
    _, reducer = load_qiskit_vqc16(SOURCE / "vqc_16qubit.joblib")
    rows = read_csv(DATA / "train.csv")[:batch_size]
    raw = np.asarray([[float(row[name]) for name in FEATURE_COLUMNS] for row in rows], dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Benchmark rows contain non-finite features")
    angles = reducer.transform(raw)
    initial = np.random.RandomState(SEED).uniform(-np.pi, np.pi, (2, 16, 2))
    model = QiskitVQC16(initial, 1.0, 0.0)
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    peak_rss = PeakRSS()
    peak_rss.__enter__()
    started = time.perf_counter()
    pred = model(torch.as_tensor(angles, dtype=torch.float64))
    loss = pred.sum()
    loss.backward()
    elapsed = time.perf_counter() - started
    peak_rss.__exit__()
    report = {
        "status": "VERIFIED",
        "batch_size": batch_size,
        "forward_and_backward_seconds": elapsed,
        "rss_before_bytes": rss_before,
        "rss_after_bytes": process.memory_info().rss,
        "peak_rss_bytes": peak_rss.peak,
        "trainable_gradient_finite": all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()),
        "estimated_epoch_seconds_for_2015_rows": elapsed * math.ceil(2015 / batch_size),
        "estimated_three_epoch_seconds_for_2015_rows": elapsed * math.ceil(2015 / batch_size) * 3,
        "estimate_note": "Linear planning estimate from one measured batch; not represented as measured full-training runtime.",
        "environment": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__},
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "measured_batch_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--benchmark", type=int, metavar="BATCH_SIZE")
    parser.add_argument("--experiment-a", action="store_true")
    parser.add_argument("--resume", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if args.preflight:
        print(json.dumps(preflight(), indent=2))
    elif args.benchmark:
        print(json.dumps(benchmark(args.benchmark), indent=2))
    elif args.experiment_a:
        train_experiment_a()
    elif args.resume is not None:
        train_experiment_a(args.resume)
    else:
        parser.error("Choose --preflight, --benchmark BATCH_SIZE, or --experiment-a")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
