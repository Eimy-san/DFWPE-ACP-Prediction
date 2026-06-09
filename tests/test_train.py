"""Integration test: training loop runs for a few epochs on tiny data."""

import csv
import tempfile
from pathlib import Path

import pytest
import torch

from src.dataset import ACPDataset
from src.model import DFWPE
from src.train import train_one_epoch, DFWPELoss, evaluate
from src.eval import compute_metrics
from torch.utils.data import DataLoader


@pytest.fixture
def tiny_csv(tmp_path):
    p = tmp_path / "tiny_data.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "label"])
        for _ in range(10):
            w.writerow(["KLLKLLKKLLKLL", "1"])
        for _ in range(10):
            w.writerow(["ACDEFGHIKLMNPQRSTVWY", "0"])
    yield str(p)


class TestTrainingLoop:
    def test_train_one_epoch(self, tiny_csv):
        ds = ACPDataset(tiny_csv, max_len=64)
        loader = DataLoader(ds, batch_size=4, shuffle=True)
        model = DFWPE(
            vocab_size=25, d_model=64, n_heads=4, n_layers=2,
            ff_dim=128, max_len=64, fourier_K=32,
            wavelet_kernel_sizes=(3, 5, 7, 9),
            sparsity_lambda=1e-3, dropout=0.1,
        )
        criterion = DFWPELoss(pos_weight=3.8, sparsity_lambda=1e-3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        loss = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
        assert isinstance(loss, float)
        assert loss > 0

    def test_evaluate(self, tiny_csv):
        ds = ACPDataset(tiny_csv, max_len=64)
        loader = DataLoader(ds, batch_size=4)
        model = DFWPE(
            vocab_size=25, d_model=64, n_heads=4, n_layers=2,
            ff_dim=128, max_len=64, fourier_K=32,
            wavelet_kernel_sizes=(3, 5, 7, 9),
            sparsity_lambda=1e-3, dropout=0.1,
        )
        criterion = DFWPELoss(pos_weight=3.8, sparsity_lambda=1e-3)
        avg_loss, metrics = evaluate(model, loader, criterion, torch.device("cpu"))
        assert isinstance(avg_loss, float)
        assert "accuracy" in metrics
        assert "mcc" in metrics
        assert "auc" in metrics


class TestComputeMetrics:
    def test_perfect(self):
        import numpy as np
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0])
        y_prob = np.array([0.9, 0.8, 0.1, 0.2])
        m = compute_metrics(y_true, y_pred, y_prob)
        assert m["accuracy"] == 1.0
        assert m["mcc"] == 1.0
        assert m["auc"] == 1.0

    def test_random(self):
        import numpy as np
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 1])
        m = compute_metrics(y_true, y_pred)
        assert m["accuracy"] == 0.0
        assert m["mcc"] < 0.0