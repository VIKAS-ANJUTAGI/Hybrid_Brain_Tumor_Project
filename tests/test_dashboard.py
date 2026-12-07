"""Dashboard API and visualization checks using synthetic validation data."""

from __future__ import annotations

import csv
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from dashboard import app
from models.integration import DetectionModel
from models.integration.result_types import DetectionResult, HybridPatientResult, SegmentedSliceResult


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.patient_id = "validation-patient"
        shape = (240, 240, 3)
        volumes = {name: np.zeros(shape, dtype=np.float32) for name in ("t1c", "t1n", "t2w", "t2f")}
        volumes["seg"] = np.zeros(shape, dtype=np.uint8)
        volumes["seg"][100:110, 100:110, 1] = 1
        self.patient = SimpleNamespace(volumes=volumes, dimensions_compatible=True, segmentation_labels_valid=True)
        self.loader = Mock(return_value=self.patient)
        self.pipeline = Mock()
        self.service = app.DashboardService(self.pipeline, self.loader)
        self.service.allowed_patients = [self.patient_id]
        detections = tuple(DetectionResult(self.patient_id, DetectionModel.LOGISTIC_REGRESSION, i, 0.8 if i == 1 else 0.1, int(i == 1), 0) for i in range(3))
        probability = np.zeros((240, 240), dtype=np.float32)
        probability[101:106, 101:106] = .9
        segment = SegmentedSliceResult(1, probability, probability >= .5)
        self.result = HybridPatientResult(self.patient_id, DetectionModel.LOGISTIC_REGRESSION, detections, "completed", (segment,), (1,))
        self.pipeline.threshold = .5
        self.pipeline.run_patient.return_value = self.result

    def test_final_test_results_are_loaded_from_frozen_tabular_artifacts(self):
        data = app.final_test_results()
        self.assertEqual((data["patients"], data["slices"]), (3, 465))
        self.assertEqual(data["classical_training_samples"], 2015)
        self.assertEqual(data["quantum_training_samples"], 200)
        self.assertAlmostEqual(data["models"]["logistic_regression"]["accuracy"], 0.7247, places=4)
        self.assertIsNone(data["models"]["vqc_4"]["hybrid_dice"])
        self.assertIsNone(data["models"]["vqc_8"]["latency_ms"])
        qiskit = data["models"][DetectionModel.QISKIT_VQC_16]
        self.assertAlmostEqual(qiskit["accuracy"], 0.576344, places=6)
        self.assertAlmostEqual(qiskit["precision"], 0.430108, places=6)
        self.assertAlmostEqual(qiskit["recall"], 0.759494, places=6)
        self.assertAlmostEqual(qiskit["specificity"], 0.482085, places=6)
        self.assertAlmostEqual(qiskit["f1"], 0.549199, places=6)
        self.assertAlmostEqual(qiskit["roc_auc"], 0.725539, places=6)
        self.assertAlmostEqual(data["models"]["logistic_regression"]["specificity"], 0.700326, places=6)
        self.assertAlmostEqual(data["models"]["random_forest"]["specificity"], 0.687296, places=6)

    def test_qiskit_vqc16_validation_uses_experiment_a_saved_validation_metrics(self):
        data = app.comparison_results()
        qiskit = data["models"][DetectionModel.QISKIT_VQC_16]
        self.assertAlmostEqual(qiskit["accuracy"], 0.612903, places=6)
        self.assertAlmostEqual(qiskit["precision"], 0.494595, places=6)
        self.assertAlmostEqual(qiskit["recall"], 0.775424, places=6)
        self.assertAlmostEqual(qiskit["specificity"], 0.513021, places=6)
        self.assertAlmostEqual(qiskit["f1"], 0.603960, places=6)
        self.assertAlmostEqual(qiskit["roc_auc"], 0.716389, places=6)
        self.assertEqual(qiskit["validation_slices"], 620)
        self.assertEqual(qiskit["validation_patients"], 4)
        self.assertEqual(qiskit["training_slices"], 200)
        self.assertAlmostEqual(data["models"]["logistic_regression"]["specificity"], 0.705729, places=6)
        self.assertAlmostEqual(data["models"]["random_forest"]["specificity"], 0.726563, places=6)
        self.assertAlmostEqual(data["models"]["vqc_2"]["specificity"], 0.0, places=6)
        self.assertAlmostEqual(data["models"]["vqc_4"]["specificity"], 0.721354, places=6)
        self.assertAlmostEqual(data["models"]["vqc_8"]["specificity"], 0.713542, places=6)
        self.assertEqual(data["models"][DetectionModel.VQC_8]["accuracy"], 0.7645161290322581)
        self.assertAlmostEqual(app.final_test_results()["models"][DetectionModel.QISKIT_VQC_16]["accuracy"], 0.576344, places=6)

    def test_final_results_panel_and_metric_guide_are_in_dashboard(self):
        html = (Path(app.ROOT) / "dashboard/static/index.html").read_text(encoding="utf-8-sig")
        script = (Path(app.ROOT) / "dashboard/static/dashboard.js").read_text(encoding="utf-8")
        for label in (
            "Classical Model Performance",
            "Quantum architecture &amp; execution",
            "Metric Guide",
            "Dice coefficient",
            "Classical detection",
            "Qiskit quantum models",
            "Qiskit quantum models",
            "Qiskit VQC-16 · Trained and Evaluated — Experimental",
            "Experimental quantum slice classifier. Evaluated on 465 slices from three held-out patients. Performance does not establish clinical reliability or quantum advantage.",
            "Original MRI",
            "Enhanced MRI",
        ):
            self.assertIn(label, html)
        quantum_section = html.split('<section id="quantum"', 1)[1].split(
            '<section id="metric-guide"', 1
        )[0]
        for label in ("QISKIT VQC-2", "QISKIT VQC-4", "QISKIT VQC-8", "QISKIT VQC-16"):
            self.assertIn(label, quantum_section)
        self.assertNotIn("Logistic Regression", quantum_section)
        self.assertNotIn("Random Forest", quantum_section)
        self.assertNotIn("Per-Patient Accuracy", html)
        self.assertNotIn("Global Dice", html)
        self.assertIn("qiskit_vqc_16", script)
        self.assertNotIn("test_predictions.csv", script)
        self.assertIn("'N/A'", script)

    def test_quantum_research_api_keeps_frozen_metrics_separate(self):
        data = app.quantum_research_results()
        self.assertEqual(list(data["models"]), [
            "vqc_2", "vqc_4", "vqc_8", "qiskit_vqc_16",
        ])
        self.assertEqual(data["benchmark"]["workload"]["input_rows"], 465)
        self.assertFalse(data["benchmark"]["workload"]["labels_read_or_used"])
        self.assertEqual(
            data["models"]["vqc_4"]["performance"]["accuracy"],
            app.final_test_results()["models"]["vqc_4"]["accuracy"],
        )
        self.assertAlmostEqual(
            data["models"]["qiskit_vqc_16"]["performance"]["roc_auc"],
            0.725539,
            places=6,
        )

    def test_patient_allowlist_uses_only_validation_csv_checkpoint_intersection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "validation.csv").write_text("patient_id,slice_index\nval-a,0\nval-b,0\n", encoding="utf-8")
            (root / "test.csv").write_text("patient_id,slice_index\nsecret-test,0\n", encoding="utf-8")
            (root / "checkpoint.pt").touch()
            with patch.object(app, "load_checkpoint", return_value={"validation_patient_ids": ["val-b", "secret-test"]}):
                self.assertEqual(app.validation_patients(root, root / "checkpoint.pt"), ["val-b"])

    def test_model_selection_and_patient_loading(self):
        response = self.service.analyze(self.patient_id, DetectionModel.LOGISTIC_REGRESSION)
        self.assertEqual(response["model_label"], "Logistic Regression")
        self.assertEqual(response["selected_detector"], DetectionModel.LOGISTIC_REGRESSION)
        self.assertEqual(response["prediction_source"]["kind"], "live_inference")
        self.assertEqual(response["split"], "Validation")
        self.assertEqual((response["positive_slices"], response["negative_slices"]), (1, 2))
        self.pipeline.run_patient.assert_called_once()
        self.assertEqual(self.loader.call_args.args, (self.patient_id,))
        with self.assertRaisesRegex(ValueError, "supported detection model"):
            self.service.analyze(self.patient_id, "vqc_16")

    def test_qiskit_model_registry_and_live_prediction_metadata(self):
        response = self.service.analyze(self.patient_id, DetectionModel.QISKIT_VQC_16)
        self.assertEqual(response["model_label"], "Qiskit VQC-16")
        self.assertEqual(response["selected_detector"], DetectionModel.QISKIT_VQC_16)
        self.assertEqual(response["prediction_source"]["engine"], "Qiskit")
        self.assertEqual(response["prediction_source"]["kind"], "live_inference")
        registry = app.model_registry()
        qiskit = next(
            item for item in registry["models"]
            if item["id"] == DetectionModel.QISKIT_VQC_16
        )
        self.assertEqual(qiskit["family"], "Qiskit")
        self.assertEqual(qiskit["status"], app.QISKIT_VQC16_STATUS)
        self.assertTrue(qiskit["selectable"])

    def test_all_four_vqcs_are_advertised_as_qiskit(self):
        registry = app.model_registry()["models"]
        quantum = [item for item in registry if item["id"] in (
            DetectionModel.VQC_2, DetectionModel.VQC_4,
            DetectionModel.VQC_8, DetectionModel.QISKIT_VQC_16,
        )]
        self.assertEqual(len(quantum), 4)
        self.assertTrue(all(item["family"] == item["engine"] == "Qiskit" for item in quantum))
        self.assertEqual([item["label"] for item in quantum], [
            "Qiskit VQC-2", "Qiskit VQC-4", "Qiskit VQC-8", "Qiskit VQC-16",
        ])

    def test_slice_navigation_visualizes_modality_and_rejects_invalid_index(self):
        png = self.service.image(self.patient_id, "t2f", 2)
        self.assertTrue(png.startswith(b"\x89PNG"))
        enhanced = self.service.image(self.patient_id, "t2f", 2, enhanced=True)
        self.assertTrue(enhanced.startswith(b"\x89PNG"))
        with self.assertRaisesRegex(ValueError, "outside"):
            self.service.image(self.patient_id, "t1c", 3)
        with self.assertRaisesRegex(ValueError, "Unknown MRI modality"):
            self.service.image(self.patient_id, "flair", 0)

    def test_detection_prediction_and_conditional_segmentation_visualizations(self):
        response = self.service.analyze(self.patient_id, DetectionModel.LOGISTIC_REGRESSION)
        self.assertEqual(response["detections"][1]["prediction"], 1)
        for kind in ("overlay", "prediction", "probability", "ground_truth"):
            png = self.service.segmentation_image(self.patient_id, DetectionModel.LOGISTIC_REGRESSION, 1, kind)
            self.assertTrue(png.startswith(b"\x89PNG"), kind)
        with self.assertRaisesRegex(ValueError, "not selected"):
            self.service.segmentation_image(self.patient_id, DetectionModel.LOGISTIC_REGRESSION, 0, "prediction")

    def test_negative_detection_skips_segmentation(self):
        negative = HybridPatientResult(self.patient_id, DetectionModel.RANDOM_FOREST, tuple(DetectionResult(self.patient_id, DetectionModel.RANDOM_FOREST, i, .1, 0, 0) for i in range(3)), "skipped_no_positive_slice")
        self.pipeline.run_patient.return_value = negative
        response = self.service.analyze(self.patient_id, DetectionModel.RANDOM_FOREST)
        self.assertEqual(response["segmentation_status"], "skipped_no_positive_slice")
        self.assertEqual(response["segmented_slice_indices"], [])

    def test_invalid_patient_is_rejected_before_disk_loader(self):
        with self.assertRaisesRegex(ValueError, "permitted validation cohort"):
            self.service.analyze("test-patient", DetectionModel.LOGISTIC_REGRESSION)
        self.loader.assert_not_called()

    def test_missing_artifact_is_reported_without_absolute_path(self):
        with patch.object(app, "service", self.service):
            self.pipeline.run_patient.side_effect = FileNotFoundError("C:/private/checkpoint.pt")
            server = app.create_server(port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}/api/analyze/{self.patient_id}/logistic_regression"
                with self.assertRaises(HTTPError) as caught:
                    urlopen(url)
                body = caught.exception.read().decode()
                self.assertEqual(caught.exception.code, 503)
                self.assertIn("artifact is unavailable", body)
                self.assertNotIn("private", body)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_missing_qiskit_model_artifact_returns_service_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            pipeline = app.HybridInferencePipeline(
                qiskit_vqc16_model_path=Path(temporary) / "missing-qiskit-model.joblib"
            )
            service = app.DashboardService(pipeline, self.loader)
            service.allowed_patients = [self.patient_id]
            with patch.object(app, "service", service):
                server = app.create_server(port=0)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = (
                        f"http://127.0.0.1:{server.server_address[1]}/api/analyze/"
                        f"{self.patient_id}/qiskit_vqc_16"
                    )
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(url)
                    body = caught.exception.read().decode()
                    self.assertEqual(caught.exception.code, 503)
                    self.assertIn("artifact is unavailable", body)
                    self.assertNotIn(temporary, body)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()

    def test_dashboard_startup_and_static_entry_point(self):
        with patch.object(app, "service", self.service):
            server = app.create_server(port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urlopen(f"http://127.0.0.1:{server.server_address[1]}/") as response:
                    page = response.read().decode()
                    self.assertEqual(response.status, 200)
                    self.assertIn("Patient review", page)
                    self.assertIn("Qiskit VQC-16 · Trained and Evaluated — Experimental", page)
                with urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/patients") as response:
                    self.assertIn("validation-patient", response.read().decode())
                with urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/image/{self.patient_id}/t1c/0?view=original") as response:
                    self.assertTrue(response.read().startswith(b"\x89PNG"))
                with urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/image/{self.patient_id}/t1c/0?view=enhanced") as response:
                    self.assertTrue(response.read().startswith(b"\x89PNG"))
                with urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/health") as response:
                    health = response.read().decode()
                    self.assertEqual(response.status, 200)
                    self.assertIn('"status": "ok"', health)
                with urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/models") as response:
                    models = response.read().decode()
                    self.assertEqual(response.status, 200)
                    self.assertIn("qiskit_vqc_16", models)
                    self.assertIn('"selectable": true', models)
                    self.assertIn("Trained and Evaluated", models)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
