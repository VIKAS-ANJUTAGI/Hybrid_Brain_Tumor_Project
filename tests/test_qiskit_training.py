"""Short, intentional model-fitting and serialization checks for Qiskit VQC-16."""

import csv
import shutil
from pathlib import Path

import numpy as np
import torch

from models.quantum.qiskit_artifact_loader import FEATURE_COLUMNS, load_qiskit_vqc16
from models.quantum.qiskit_vqc_model import QiskitVQC16
from scripts.train_qiskit_vqc16_phase_f import train_batch, weights_for


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/qiskit_vqc16_phase_e"
TRAIN_CSV = ROOT / "results/phase2_full_dataset_seed42/train.csv"


def _one_training_row():
    with TRAIN_CSV.open("r", newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    raw = np.asarray([[float(row[name]) for name in FEATURE_COLUMNS]], dtype=np.float64)
    _source_model, reducer = load_qiskit_vqc16(SOURCE / "vqc_16qubit.joblib")
    return reducer.transform(raw)


def test_training_update_gradients_serialization_and_prediction_interface(tmp_path):
    torch.manual_seed(42)
    initial = np.random.RandomState(42).uniform(-np.pi, np.pi, (2, 16, 2))
    model = QiskitVQC16(initial, 1.0, 0.0, learning_rate=0.05, batch_size=1)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    loss = train_batch(model, torch.optim.Adam(model.parameters(), lr=0.05, betas=(0.9, 0.99), eps=1e-8),
                       _one_training_row(), np.asarray([0]), (1.0, 1.0))
    assert np.isfinite(loss)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert all(not torch.equal(old, parameter.detach()) for old, parameter in zip(before, model.parameters(), strict=True))

    model_path = tmp_path / "qiskit_vqc16.joblib"
    model.save(model_path)
    shutil.copy2(SOURCE / "reducer_16qubit.joblib", tmp_path / "reducer_16qubit.joblib")
    restored = QiskitVQC16.load(model_path)
    assert restored.batch_size == 1
    assert restored.learning_rate == model.learning_rate
    assert restored.max_epochs == model.max_epochs
    angles = _one_training_row()
    prediction = restored.predict_proba(angles)
    assert prediction.shape == (1, 2)
    assert np.isfinite(prediction).all()
    np.testing.assert_allclose(prediction.sum(axis=1), np.ones(1), atol=1e-15)
    np.testing.assert_array_equal(restored.predict(angles), (prediction[:, 1] >= 0.5).astype(np.int64))


def test_balanced_class_weight_formula():
    w0, w1 = weights_for(np.asarray([0, 0, 0, 1]))
    assert w0 == 2.0 / 3.0
    assert w1 == 2.0
