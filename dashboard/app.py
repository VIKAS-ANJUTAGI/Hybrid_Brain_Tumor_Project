"""Small standard-library HTTP dashboard backed by the existing ML pipeline."""

from __future__ import annotations

import csv
import io
import json
import mimetypes
import re
import sys
import tempfile
import uuid
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.data_loading import load_patient
from config import settings
from models.integration import DetectionModel, HybridInferencePipeline
from models.integration.hybrid_pipeline import DETECTION_THRESHOLD, QISKIT_VQC16_MODEL_PATH, QISKIT_VQC16_REDUCER_PATH
from models.segmentation.training import load_checkpoint

RESULTS = ROOT / "results"
DATASET_DIR = RESULTS / "phase2_full_dataset_seed42"
CLASSICAL_REPORT = RESULTS / "classical_baselines_seed42_20261118T170148_799890Z" / "validation_results.json"
QUANTUM_REPORTS = (
    RESULTS / "quantum_models_seed42_20261118T170214_243106Z" / "quantum_validation_results.json",
    RESULTS / "quantum_models_seed42_20261118T171424_499965Z" / "quantum_validation_results.json",
)
QISKIT_VQC16_VALIDATION_METRICS = (
    RESULTS
    / "phase_f_qiskit_vqc16"
    / "experiment_a_restart_20261126T184522_618066Z"
    / "validation_metrics.json"
)
QISKIT_VQC16_TRAINING_CONFIG = (
    RESULTS
    / "phase_f_qiskit_vqc16"
    / "experiment_a_restart_20261126T184522_618066Z"
    / "training_config.json"
)
SEGMENTATION_REPORT = RESULTS / "segmentation_runs/unet_baseline_20261120T173712Z/segmentation_metrics.json"
FINAL_RESULTS_DIR = RESULTS / "final_test_evaluation_20261120T190221Z"
DETECTION_TEST_METRICS = FINAL_RESULTS_DIR / "detection_test_metrics.json"
UNET_CHECKPOINT = RESULTS / "segmentation_runs/unet_baseline_20261120T173712Z/best_checkpoint.pt"
QISKIT_TEST_METRICS = (
    RESULTS
    / "phase_f_qiskit_vqc16"
    / "phase_f2_final_test_evaluation"
    / "test_metrics.json"
)
MIGRATED_QISKIT_TEST_METRICS = RESULTS / "phase_j_qiskit_migration_20261127" / "test_metrics.json"
MODEL_LABELS = {
    DetectionModel.LOGISTIC_REGRESSION: "Logistic Regression",
    DetectionModel.RANDOM_FOREST: "Random Forest",
    DetectionModel.VQC_2: "Qiskit VQC-2",
    DetectionModel.VQC_4: "Qiskit VQC-4",
    DetectionModel.VQC_8: "Qiskit VQC-8",
    DetectionModel.QISKIT_VQC_16: "Qiskit VQC-16",
}
MODEL_FAMILIES = {
    DetectionModel.LOGISTIC_REGRESSION: ("Classical", "scikit-learn"),
    DetectionModel.RANDOM_FOREST: ("Classical", "scikit-learn"),
    DetectionModel.VQC_2: ("Qiskit", "Qiskit"),
    DetectionModel.VQC_4: ("Qiskit", "Qiskit"),
    DetectionModel.VQC_8: ("Qiskit", "Qiskit"),
    DetectionModel.QISKIT_VQC_16: ("Qiskit", "Qiskit"),
}
QISKIT_VQC16_STATUS = "Trained and Evaluated — Experimental"
MODALITIES = {"t1c": "T1C", "t1n": "T1N", "t2w": "T2W", "t2f": "T2F"}


def validation_patients(dataset_dir: Path = DATASET_DIR, checkpoint: Path = UNET_CHECKPOINT) -> list[str]:
    """Use only validation.csv and the checkpoint's validation cohort as an allowlist."""
    validation_csv = dataset_dir / "validation.csv"
    if not validation_csv.is_file():
        raise FileNotFoundError("Validation patient list is unavailable")
    with validation_csv.open(newline="", encoding="utf-8") as stream:
        csv_patients = {row["patient_id"] for row in csv.DictReader(stream)}
    if not checkpoint.is_file():
        raise FileNotFoundError("Segmentation checkpoint is unavailable")
    saved = load_checkpoint(checkpoint)
    checkpoint_patients = set(saved.get("validation_patient_ids", ()))
    allowed = sorted(csv_patients & checkpoint_patients)
    if not allowed:
        raise RuntimeError("No patients are shared by the detection and segmentation validation cohorts")
    return allowed


def _json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def comparison_results() -> dict:
    """Return recorded validation values only; absent metrics remain null."""
    models: dict[str, dict] = {}
    classical = _json_file(CLASSICAL_REPORT).get("validation_metrics", {})
    for name in (DetectionModel.LOGISTIC_REGRESSION, DetectionModel.RANDOM_FOREST):
        metric = classical.get(name)
        models[name] = _standard_metrics(metric)
    training_sizes = {
        DetectionModel.LOGISTIC_REGRESSION: _json_file(CLASSICAL_REPORT).get("split_summaries", {}).get("train", {}).get("rows"),
        DetectionModel.RANDOM_FOREST: _json_file(CLASSICAL_REPORT).get("split_summaries", {}).get("train", {}).get("rows"),
    }
    for report_path in QUANTUM_REPORTS:
        report = _json_file(report_path)
        for key, metric in report.get("quantum_validation_metrics", {}).items():
            qubits = key.removeprefix("vqc_").removesuffix("qubit")
            name = f"vqc_{qubits}"
            models[name] = _standard_metrics(metric)
            training_sizes[name] = report.get("training_hyperparameters", {}).get("sample_limit") or report.get("split_summaries", {}).get("train", {}).get("rows")
    # Experiment A records Qiskit VQC-16 validation independently from the
    # held-out test report. Read the saved full-cohort validation artifact.
    qiskit_validation = _json_file(QISKIT_VQC16_VALIDATION_METRICS)
    if qiskit_validation:
        models[DetectionModel.QISKIT_VQC_16] = _standard_metrics(qiskit_validation)
        models[DetectionModel.QISKIT_VQC_16]["validation_slices"] = qiskit_validation.get("n_slices")
        models[DetectionModel.QISKIT_VQC_16]["validation_patients"] = len(qiskit_validation.get("patient_metrics", {}))
        training_sizes[DetectionModel.QISKIT_VQC_16] = _json_file(QISKIT_VQC16_TRAINING_CONFIG).get("sample_limit")
    counts = _json_file(CLASSICAL_REPORT).get("split_summaries", {})
    for name, result in models.items():
        result.setdefault("validation_slices", counts.get("validation", {}).get("rows"))
        result["training_slices"] = training_sizes.get(name)
        result["experiment"] = "preliminary"
    return {
        "models": models,
        "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"],
        "notes": ["Preliminary experiments; training sample sizes differ between model runs.", "All reported scores use validation.csv; no test split was read.", "Qiskit VQC-16 uses its saved Experiment A validation metrics (620 slices from four patients)."],
    }


def _standard_metrics(values: dict | None) -> dict:
    if not values:
        return {key: None for key in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")}
    return {
        "accuracy": values.get("accuracy"),
        "precision": values.get("precision"),
        "recall": values.get("recall"),
        "specificity": _specificity(values),
        "f1": values.get("f1_score"),
        "roc_auc": values.get("roc_auc"),
    }


def _specificity(values: dict) -> float | None:
    """Use recorded specificity or derive it from the saved confusion matrix."""
    specificity = values.get("specificity")
    if specificity is not None:
        return specificity
    matrix = values.get("confusion_matrix")
    labels = values.get("confusion_matrix_labels", (0, 1))
    try:
        negative_index = list(labels).index(0)
        positive_index = list(labels).index(1)
        true_negatives = float(matrix[negative_index][negative_index])
        false_positives = float(matrix[negative_index][positive_index])
        negative_count = true_negatives + false_positives
        return true_negatives / negative_count if negative_count else None
    except (IndexError, TypeError, ValueError):
        return None


def final_test_results() -> dict:
    """Return frozen held-out test metrics from saved tabular artifacts only."""
    rows: dict[str, dict] = {}
    detection_test_metrics = _json_file(DETECTION_TEST_METRICS).get("models", {})
    path = FINAL_RESULTS_DIR / "model_comparison.csv"
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                name = row["model"]
                rows[name] = {
                    "accuracy": float(row["detection_accuracy"]),
                    "precision": float(row["detection_precision"]),
                    "recall": float(row["detection_recall"]),
                    "specificity": (
                        float(row["detection_specificity"])
                        if row.get("detection_specificity")
                        else None
                    ),
                    "f1": float(row["detection_f1"]),
                    "roc_auc": float(row["detection_roc_auc"]),
                    "hybrid_dice": float(row["hybrid_global_dice"]),
                    "latency_ms": None,
                }
    # The frozen comparison CSV predates specificity. Fill that column from
    # the matching saved test report without recalculating or changing scores.
    for name, result in rows.items():
        if result.get("specificity") is None:
            aggregate = detection_test_metrics.get(name, {}).get("aggregate", {})
            result["specificity"] = _specificity(aggregate)
    manifest = _json_file(FINAL_RESULTS_DIR / "experiment_manifest.json")
    qiskit_metrics = _json_file(QISKIT_TEST_METRICS).get("aggregate", {})
    if qiskit_metrics:
        rows[DetectionModel.QISKIT_VQC_16] = {
            "accuracy": qiskit_metrics.get("accuracy"),
            "precision": qiskit_metrics.get("precision"),
            "recall": qiskit_metrics.get("recall"),
            "specificity": qiskit_metrics.get("specificity"),
            "f1": qiskit_metrics.get("f1_score"),
            "roc_auc": qiskit_metrics.get("roc_auc"),
            "hybrid_dice": None,
            "latency_ms": None,
        }
    migration_metrics = _json_file(MIGRATED_QISKIT_TEST_METRICS).get("models", {})
    for key in ("vqc_2", "vqc_4", "vqc_8"):
        if key in migration_metrics:
            rows[key] = {
                "accuracy": migration_metrics[key].get("accuracy"),
                "precision": migration_metrics[key].get("precision"),
                "recall": migration_metrics[key].get("recall"),
                "specificity": migration_metrics[key].get("specificity"),
                "f1": migration_metrics[key].get("f1_score"),
                "roc_auc": migration_metrics[key].get("roc_auc"),
                "hybrid_dice": None,
                "latency_ms": None,
            }
    return {
        "scope": "final_test",
        "patients": manifest.get("patient_split_counts", {}).get("test", 3),
        "slices": manifest.get("test_slice_count", 465),
        "classical_training_samples": 2015,
        "quantum_training_samples": 200,
        "models": rows,
        "pending_models": (
            [DetectionModel.QISKIT_VQC_16]
            if QISKIT_VQC16_STATUS == "Pending"
            else []
        ),
        "qiskit_status": QISKIT_VQC16_STATUS,
    }


def quantum_research_results() -> dict:
    """Combine saved architecture, timing, and frozen test-metric sources."""
    from models.quantum.research_metrics import (
        BENCHMARK_RESULTS,
        MODEL_IDS,
        architecture_metrics,
    )

    if not BENCHMARK_RESULTS.is_file():
        raise FileNotFoundError(
            "Quantum inference benchmark is unavailable; run "
            "scripts/benchmark_quantum_models.py."
        )
    benchmark = _json_file(BENCHMARK_RESULTS)
    if set(benchmark.get("models", {})) != set(MODEL_IDS):
        raise ValueError("Quantum inference benchmark is incomplete")

    frozen_models = final_test_results()["models"]
    architectures = architecture_metrics()
    models = {}
    for model_id in MODEL_IDS:
        if model_id not in frozen_models:
            raise ValueError(f"Frozen held-out metrics are unavailable for {model_id}")
        model = dict(architectures[model_id])
        model.update(benchmark["models"][model_id])
        model["performance"] = frozen_models[model_id]
        models[model_id] = model

    return {
        "models": models,
        "benchmark": {
            "recorded_at_utc": benchmark["recorded_at_utc"],
            "hardware": benchmark["hardware"],
            "runtime": benchmark["runtime"],
            "workload": benchmark["workload"],
        },
        "predictive_performance_source": {
            "vqc_2_vqc_4_vqc_8": (
                "results/phase_j_qiskit_migration_20261127/test_metrics.json"
            ),
            "qiskit_vqc_16": (
                "results/phase_f_qiskit_vqc16/phase_f2_final_test_evaluation/"
                "test_metrics.json"
            ),
        },
    }


def model_registry() -> dict:
    """Describe selectable detector families without loading model artifacts."""
    models = []
    for model_name in DetectionModel.SUPPORTED:
        family, engine = MODEL_FAMILIES[model_name]
        status = (
            QISKIT_VQC16_STATUS
            if model_name == DetectionModel.QISKIT_VQC_16
            else "Available"
        )
        models.append(
            {
                "id": model_name,
                "label": MODEL_LABELS[model_name],
                "family": family,
                "engine": engine,
                "status": status,
                "selectable": (
                    model_name != DetectionModel.QISKIT_VQC_16
                    or QISKIT_VQC16_STATUS != "Pending"
                ),
            }
        )
    return {"models": models}


def health_status() -> dict:
    """Return dashboard liveness and Qiskit frozen-artifact presence."""
    return {
        "status": "ok",
        "qiskit_vqc16": {
            "status": QISKIT_VQC16_STATUS,
            "artifacts_present": (
                QISKIT_VQC16_MODEL_PATH.is_file()
                and QISKIT_VQC16_REDUCER_PATH.is_file()
            ),
        },
    }


def segmentation_metrics() -> dict:
    data = _json_file(SEGMENTATION_REPORT)
    values = data.get("metrics", {})
    return {
        "scope": "validation",
        "aggregation": data.get("metric_aggregation"),
        "slices": data.get("validation_slice_count"),
        "metrics": {
            "dice": values.get("dice"),
            "tumor_positive_slice_dice": data.get("tumor_positive_slice_dice"),
            # The saved report does not contain a global pixel-wise Dice value.
            "global_dice": data.get("global_dice"),
            "iou": values.get("iou"),
            "pixel_precision": values.get("precision"),
            "pixel_recall": values.get("recall"),
        },
        "training": None,
        "final_test": None,
    }


def png_data(image: np.ndarray, mask: np.ndarray | None = None, *, gray: bool = True) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image = np.asarray(image)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    ax.imshow(image, cmap="gray" if gray else None)
    if mask is not None and np.any(mask):
        ax.imshow(np.ma.masked_where(~np.asarray(mask, dtype=bool), mask), cmap="autumn", alpha=0.58, vmin=0, vmax=1)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return buffer.getvalue()


class DashboardService:
    def __init__(self, pipeline: HybridInferencePipeline | None = None, patient_loader=load_patient):
        self.pipeline = pipeline or HybridInferencePipeline(unet_checkpoint=UNET_CHECKPOINT)
        self.patient_loader = patient_loader
        self.allowed_patients: list[str] | None = None
        self.patients: dict[str, object] = {}
        self.results: dict[tuple[str, str], object] = {}
        self.uploads: dict[str, dict] = {}

    def patient_ids(self) -> list[str]:
        if self.allowed_patients is None:
            self.allowed_patients = validation_patients()
        return self.allowed_patients

    def no_tumor_example(self) -> dict:
        """Verify complete masks from the permitted validation cohort only."""
        first_empty_slice = None
        for patient_id in self.patient_ids():
            patient = self.get_patient(patient_id)
            mask = np.asarray(patient.volumes["seg"])
            if not np.any(mask):
                return {"kind": "patient", "patient_id": patient_id}
            if first_empty_slice is None:
                empty = np.flatnonzero(~np.any(mask > 0, axis=(0, 1)))
                if empty.size:
                    first_empty_slice = {"kind": "slice", "patient_id": patient_id, "slice_index": int(empty[0])}
        return first_empty_slice or {"kind": "none"}

    def get_patient(self, patient_id: str):
        if patient_id not in self.patient_ids():
            raise ValueError("Patient is not in the permitted validation cohort")
        if patient_id not in self.patients:
            patient = self.patient_loader(patient_id)
            if not patient.dimensions_compatible or not patient.segmentation_labels_valid:
                raise ValueError("Patient MRI volumes or evaluation mask failed validation")
            self.patients[patient_id] = patient
        return self.patients[patient_id]

    def analyze(self, patient_id: str, model_name: str) -> dict:
        if model_name not in DetectionModel.SUPPORTED:
            raise ValueError("Choose a supported detection model")
        patient = self.get_patient(patient_id)
        key = (patient_id, model_name)
        if key not in self.results:
            modalities = {name: patient.volumes[name] for name in settings.MRI_MODALITIES}
            self.results[key] = self.pipeline.run_patient(patient_id, modalities, model_name)
        result = self.results[key]
        return self._format_result(result, patient_id, model_name, "Validation")

    def upload_patient(self, files: list[tuple[str, bytes]]) -> dict:
        """Load one uploaded four-modality MRI in memory for inference only."""
        try:
            import nibabel as nib
        except ImportError as exc:
            raise RuntimeError("MRI upload requires nibabel in this Python environment") from exc
        volumes: dict[str, np.ndarray] = {}
        for filename, content in files:
            base = Path(filename).name.lower()
            matches = [name for name in settings.MRI_MODALITIES if re.search(rf"[-_]{re.escape(name)}\.nii(?:\.gz)?$", base)]
            if len(matches) != 1:
                raise ValueError(f"Could not identify a supported MRI modality from {Path(filename).name}")
            modality = matches[0]
            if modality in volumes:
                raise ValueError(f"More than one {modality.upper()} file was uploaded")
            if not base.endswith((".nii", ".nii.gz")):
                raise ValueError("Upload NIfTI files ending in .nii or .nii.gz")
            try:
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_path = Path(temp_dir) / ("volume.nii.gz" if base.endswith(".nii.gz") else "volume.nii")
                    temp_path.write_bytes(content)
                    image = nib.load(str(temp_path))
                    volumes[modality] = np.asanyarray(image.dataobj)
            except Exception as exc:
                raise ValueError(f"Unable to read {modality.upper()} NIfTI volume") from exc
        missing = [name.upper() for name in settings.MRI_MODALITIES if name not in volumes]
        if missing:
            raise ValueError("Upload all four MRI modalities: " + ", ".join(missing))
        shape = volumes[settings.MRI_MODALITIES[0]].shape
        if len(shape) != 3 or shape[:2] != (240, 240) or any(value.shape != shape for value in volumes.values()):
            raise ValueError("All four MRI volumes must have identical native 240x240xZ shapes")
        for name, volume in volumes.items():
            if not np.issubdtype(volume.dtype, np.number) or np.iscomplexobj(volume) or not np.isfinite(volume).all():
                raise ValueError(f"{name.upper()} must contain finite real-valued MRI intensities")
        upload_id = uuid.uuid4().hex
        self.uploads.clear()
        self.results = {key: value for key, value in self.results.items() if not key[0].startswith("upload-")}
        self.uploads[upload_id] = {"volumes": volumes, "name": "Uploaded MRI"}
        return {"upload_id": upload_id, "slices": int(shape[2]), "modalities": list(settings.MRI_MODALITIES)}

    def analyze_upload(self, upload_id: str, model_name: str) -> dict:
        if model_name not in DetectionModel.SUPPORTED:
            raise ValueError("Choose a supported detection model")
        uploaded = self.uploads.get(upload_id)
        if uploaded is None:
            raise ValueError("Uploaded MRI session expired; upload the four files again")
        patient_id = f"upload-{upload_id}"
        key = (patient_id, model_name)
        if key not in self.results:
            self.results[key] = self.pipeline.run_patient(patient_id, uploaded["volumes"], model_name)
        return self._format_result(self.results[key], patient_id, model_name, "Uploaded MRI")

    def upload_image(self, upload_id: str, modality: str, index: int, enhanced: bool = False, intensity: float = 2.0) -> bytes:
        if modality not in MODALITIES:
            raise ValueError("Unknown MRI modality")
        uploaded = self.uploads.get(upload_id)
        if uploaded is None:
            raise ValueError("Uploaded MRI session expired; upload the four files again")
        volume = uploaded["volumes"][modality]
        if index < 0 or index >= volume.shape[2]:
            raise ValueError("Slice index is outside this MRI volume")
        image = volume[:, :, index]
        if enhanced:
            import cv2
            finite = np.nan_to_num(image.astype(np.float32))
            low, high = np.percentile(finite, (1, 99))
            scaled = np.clip((finite - low) / max(float(high - low), 1e-6) * 255, 0, 255).astype(np.uint8)
            image = cv2.createCLAHE(clipLimit=float(np.clip(intensity, 1, 4)), tileGridSize=(8, 8)).apply(scaled)
        return png_data(image)

    def upload_segmentation_image(self, upload_id: str, model_name: str, index: int, kind: str) -> bytes:
        uploaded = self.uploads.get(upload_id)
        if uploaded is None:
            raise ValueError("Uploaded MRI session expired; upload the four files again")
        self.analyze_upload(upload_id, model_name)
        result = self.results[(f"upload-{upload_id}", model_name)]
        segment = next((item for item in result.segmented_slices if item.slice_index == index), None)
        if segment is None:
            raise ValueError("This slice was not selected for segmentation")
        if kind == "prediction":
            return png_data(segment.binary_mask.astype(np.uint8))
        if kind == "probability":
            return png_data(segment.probability_map, gray=False)
        if kind == "overlay":
            return png_data(uploaded["volumes"]["t1c"][:, :, index], segment.binary_mask)
        raise ValueError("Uploaded MRI has no ground-truth mask")

    def _format_result(self, result, patient_id: str, model_name: str, split: str) -> dict:
        detections = [{"slice_index": d.slice_index, "probability": d.probability, "prediction": d.predicted_class} for d in result.detections]
        segments = {item.slice_index: item for item in result.segmented_slices}
        return {
            "patient_id": patient_id,
            "model": model_name,
            "model_label": MODEL_LABELS[model_name],
            "selected_detector": model_name,
            "prediction_source": {
                "kind": "live_inference",
                "engine": MODEL_FAMILIES[model_name][1],
                "artifact": (
                    "Phase F.2 frozen Qiskit model and paired reducer"
                    if model_name == DetectionModel.QISKIT_VQC_16
                    else "saved detector artifact"
                ),
            },
            "classification_scope": "slice-level tumor-mask presence",
            "split": split,
            "slice_count": len(detections),
            "detections": detections,
            "positive_slices": sum(d["prediction"] == 1 for d in detections),
            "negative_slices": sum(d["prediction"] == 0 for d in detections),
            "segmentation_status": result.segmentation_status,
            "selected_neighbor_slices": list(result.selected_neighbor_slices),
            "segmented_slices": [
                {
                    "slice_index": index,
                    "max_probability": float(np.max(segment.probability_map)),
                    "mask_nonempty": bool(np.any(segment.binary_mask)),
                    "selected_as_neighbor": not bool(next((d.predicted_class for d in result.detections if d.slice_index == index), 0)),
                }
                for index, segment in segments.items()
            ],
            "segmented_slice_indices": list(segments),
            "threshold": DETECTION_THRESHOLD,
            "segmentation_threshold": self.pipeline.threshold,
        }

    def image(self, patient_id: str, modality: str, index: int, enhanced: bool = False, intensity: float = 2.0) -> bytes:
        if modality not in MODALITIES:
            raise ValueError("Unknown MRI modality")
        patient = self.get_patient(patient_id)
        volume = patient.volumes[modality]
        if index < 0 or index >= volume.shape[2]:
            raise ValueError("Slice index is outside this MRI volume")
        image = volume[:, :, index]
        if enhanced:
            import cv2
            finite = np.nan_to_num(image.astype(np.float32))
            low, high = np.percentile(finite, (1, 99))
            scaled = np.clip((finite - low) / max(float(high - low), 1e-6) * 255, 0, 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=float(np.clip(intensity, 1, 4)), tileGridSize=(8, 8))
            image = clahe.apply(scaled)
        return png_data(image)

    def segmentation_image(self, patient_id: str, model_name: str, index: int, kind: str) -> bytes:
        patient = self.get_patient(patient_id)
        self.analyze(patient_id, model_name)
        result = self.results[(patient_id, model_name)]
        segment = next((s for s in result.segmented_slices if s.slice_index == index), None)
        if segment is None:
            raise ValueError("This slice was not selected for segmentation")
        if kind == "prediction":
            return png_data(segment.binary_mask.astype(np.uint8))
        if kind == "probability":
            return png_data(segment.probability_map, gray=False)
        if kind == "overlay":
            return png_data(patient.volumes["t1c"][:, :, index], segment.binary_mask)
        if kind == "ground_truth":
            return png_data(patient.volumes["t1c"][:, :, index], patient.volumes["seg"][:, :, index] > 0)
        if kind == "ground_truth_mask":
            return png_data((patient.volumes["seg"][:, :, index] > 0).astype(np.uint8))
        raise ValueError("Unknown segmentation image type")


service = DashboardService()


class Handler(BaseHTTPRequestHandler):
    server_version = "ResearchDashboard/1.0"

    def log_message(self, fmt, *args):
        # Suppress request URLs that can contain patient IDs from console logs.
        pass

    def _json(self, data: dict, status: int = 200):
        encoded = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _bytes(self, data: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "private, max-age=60")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        parts = [unquote(p) for p in parsed.path.strip("/").split("/") if p]
        try:
            if parsed.path == "/api/patients":
                self._json({"patients": self.server.service.patient_ids(), "split": "Validation", "no_tumor_example": self.server.service.no_tumor_example()})
            elif parsed.path == "/api/health":
                self._json(health_status())
            elif parsed.path == "/api/models":
                self._json(model_registry())
            elif parsed.path == "/api/comparison":
                self._json(comparison_results())
            elif parsed.path == "/api/final-test-results":
                self._json(final_test_results())
            elif parsed.path == "/api/quantum-research":
                self._json(quantum_research_results())
            elif parsed.path == "/api/segmentation-metrics":
                self._json(segmentation_metrics())
            elif len(parts) == 4 and parts[:2] == ["api", "analyze"]:
                self._json(self.server.service.analyze(parts[2], parts[3]))
            elif len(parts) == 5 and parts[:2] == ["api", "upload"] and parts[3] == "analyze":
                self._json(self.server.service.analyze_upload(parts[2], parts[4]))
            elif len(parts) == 6 and parts[:2] == ["api", "upload"] and parts[3] == "image":
                query = parse_qs(parsed.query)
                content = self.server.service.upload_image(parts[2], parts[4], int(parts[5]), query.get("view", ["original"])[0] == "enhanced", float(query.get("intensity", [2])[0]))
                self._bytes(content, "image/png")
            elif len(parts) == 7 and parts[:2] == ["api", "upload"] and parts[3] == "segment":
                content = self.server.service.upload_segmentation_image(parts[2], parts[4], int(parts[5]), parts[6])
                self._bytes(content, "image/png")
            elif len(parts) == 5 and parts[:2] == ["api", "image"]:
                query = parse_qs(parsed.query)
                content = self.server.service.image(parts[2], parts[3], int(parts[4]), query.get("view", ["original"])[0] == "enhanced", float(query.get("intensity", [2])[0]))
                self._bytes(content, "image/png")
            elif len(parts) == 6 and parts[:2] == ["api", "segment"]:
                kind = parse_qs(parsed.query).get("kind", ["overlay"])[0]
                content = self.server.service.segmentation_image(parts[2], parts[3], int(parts[4]), parts[5] if parts[5] else kind)
                self._bytes(content, "image/png")
            elif parsed.path == "/" or parsed.path == "/index.html":
                path = ROOT / "dashboard" / "static" / "index.html"
                self._bytes(path.read_bytes(), "text/html; charset=utf-8")
            elif parsed.path.startswith("/static/"):
                path = ROOT / "dashboard" / "static" / Path(*parts[1:])
                if not path.is_file() or ROOT / "dashboard" / "static" not in path.resolve().parents:
                    self._json({"error": "Not found"}, 404)
                else:
                    self._bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            else:
                self._json({"error": "Not found"}, 404)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except FileNotFoundError:
            self._json({"error": "Required validation data or model artifact is unavailable. Check the configured saved artifacts."}, 503)
        except Exception:
            self._json({"error": "Unable to complete this request. Check that the configured validation data and model artifacts are available."}, 500)

    def do_POST(self):
        if urlparse(self.path).path != "/api/upload":
            self._json({"error": "Not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 512 * 1024 * 1024:
                self._json({"error": "Upload must be between 1 byte and 512 MB"}, 413)
                return
            content_type = self.headers.get("Content-Type", "")
            if not content_type.lower().startswith("multipart/form-data;"):
                self._json({"error": "Upload the four NIfTI files using the MRI file picker"}, 400)
                return
            body = self.rfile.read(length)
            message = BytesParser(policy=default).parsebytes(
                f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
            )
            files = []
            for part in message.iter_parts():
                filename = part.get_filename()
                if filename:
                    payload = part.get_payload(decode=True)
                    if payload is not None:
                        files.append((filename, payload))
            if len(files) != len(settings.MRI_MODALITIES):
                raise ValueError("Select exactly four NIfTI files: T1C, T1N, T2W and T2F")
            self._json(self.server.service.upload_patient(files), 201)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception:
            self._json({"error": "Unable to load these MRI files. Check they are valid NIfTI volumes."}, 500)


def create_server(host: str = "127.0.0.1", port: int = 8000, dashboard_service: DashboardService | None = None):
    server = ThreadingHTTPServer((host, port), Handler)
    server.service = dashboard_service or service
    return server


def main():
    server = create_server()
    print("Research dashboard: http://127.0.0.1:8000")
    server.serve_forever()


if __name__ == "__main__":
    main()
