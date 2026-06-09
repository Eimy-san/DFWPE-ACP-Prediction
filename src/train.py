from __future__ import annotations
"""
Training pipeline for DFWPE.

Dual-stage training:
  Stage 1 — Pretrain on the full antimicrobial peptide set (5,785 sequences)
             with weighted BCE (1:3.8 ratio), 50 epochs.
  Stage 2 — Fine-tune on ACP740 with 5-fold cross-validation,
             LR 1e-4, dropout 0.5, early stopping patience 10.

Loss: L = L_BCE + λ · mean|g − 0.5|  (sparsity regularisation on gate)
"""

import copy
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold

from .dataset import ACPDataset
from .model import DFWPE

logger = logging.getLogger(__name__)


class WeightedBCEWithLogitsLoss(nn.Module):
    """BCE with per-class pos_weight to handle class imbalance."""

    def __init__(self, pos_weight: float = 3.8):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor(self.pos_weight, device=logits.device)
        return nn.functional.binary_cross_entropy_with_logits(
            logits.squeeze(-1), targets, pos_weight=pw
        )


class DFWPELoss(nn.Module):
    """Combined BCE + gate sparsity loss.

    L = L_BCE + λ · mean|g − 0.5|
    """

    def __init__(self, pos_weight: float = 3.8, sparsity_lambda: float = 1e-3):
        super().__init__()
        self.bce = WeightedBCEWithLogitsLoss(pos_weight)
        self.sparsity_lambda = sparsity_lambda

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, sparsity_loss: torch.Tensor
    ) -> torch.Tensor:
        bce = self.bce(logits, targets)
        return bce + self.sparsity_lambda * sparsity_loss


def train_one_epoch(
    model: DFWPE,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: DFWPELoss,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits, sparsity_loss = model(input_ids, attention_mask)
        loss = criterion(logits, labels, sparsity_loss)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: DFWPE,
    dataloader: DataLoader,
    criterion: DFWPELoss,
    device: torch.device,
) -> tuple[float, dict]:
    """Return (avg_loss, metrics_dict) on the given dataloader."""
    from .eval import compute_metrics

    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []
    n_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits, sparsity_loss = model(input_ids, attention_mask)
        loss = criterion(logits, labels, sparsity_loss)

        total_loss += loss.item()
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    all_logits = torch.cat(all_logits).squeeze(-1)
    all_labels = torch.cat(all_labels)
    probs = torch.sigmoid(all_logits).numpy()
    preds = (probs >= 0.5).astype(int)
    labels_np = all_labels.numpy().astype(int)

    metrics = compute_metrics(labels_np, preds, probs)
    return avg_loss, metrics


def train_pretrain(
    model: DFWPE,
    dataset: ACPDataset,
    n_epochs: int = 50,
    batch_size: int = 32,
    lr: float = 5e-4,
    pos_weight: float = 3.8,
    sparsity_lambda: float = 1e-3,
    device: str = "cuda",
    save_dir: str | Path = "results",
    grad_clip: float = 1.0,
) -> DFWPE:
    """Stage 1: Pretrain on full AMP set."""
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    criterion = DFWPELoss(pos_weight=pos_weight, sparsity_lambda=sparsity_lambda)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    logger.info("Stage 1: Pretraining on %d sequences for %d epochs", len(dataset), n_epochs)
    best_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, n_epochs + 1):
        loss = train_one_epoch(model, dataloader, optimizer, criterion, device, grad_clip)
        scheduler.step()

        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), save_dir / "pretrained_best.pt")

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            logger.info(
                "  [Pretrain] Epoch %3d/%d  loss=%.4f  best=%.4f  time=%.0fs",
                epoch, n_epochs, loss, best_loss, elapsed,
            )

    elapsed = time.time() - start_time
    logger.info("Pretraining complete in %.0fs  best_loss=%.4f", elapsed, best_loss)
    return model


def train_finetune_cv(
    model: DFWPE,
    dataset: ACPDataset,
    n_folds: int = 5,
    n_epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-4,
    pos_weight: float = 3.8,
    sparsity_lambda: float = 1e-3,
    dropout: float = 0.5,
    patience: int = 10,
    device: str = "cuda",
    save_dir: str | Path = "results",
) -> list[dict]:
    """Stage 2: Fine-tune on ACP740 with 5-fold CV and early stopping."""
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    indices = np.arange(len(dataset))
    fold_results: list[dict] = []

    logger.info("Stage 2: Fine-tuning with %d-fold CV on %d sequences", n_folds, len(dataset))

    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        logger.info("--- Fold %d/%d ---", fold + 1, n_folds)

        fold_model = copy.deepcopy(model)
        fold_model.train()
        for name, param in fold_model.named_parameters():
            if "cls_head" not in name and "gating" not in name:
                param.requires_grad = False

        fold_model = fold_model.to(device)

        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=2)

        criterion = DFWPELoss(pos_weight=pos_weight, sparsity_lambda=sparsity_lambda)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, fold_model.parameters()),
            lr=lr, weight_decay=0.01,
        )

        best_val_mcc = -1.0
        best_state = None
        no_improve = 0

        for epoch in range(1, n_epochs + 1):
            train_loss = train_one_epoch(fold_model, train_loader, optimizer, criterion, device)
            val_loss, val_metrics = evaluate(fold_model, val_loader, criterion, device)

            if val_metrics["mcc"] > best_val_mcc:
                best_val_mcc = val_metrics["mcc"]
                best_state = copy.deepcopy(fold_model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "  [FT Fold %d] Epoch %2d  train_loss=%.4f  val_loss=%.4f  "
                    "val_acc=%.3f  val_mcc=%.3f  val_auc=%.3f",
                    fold + 1, epoch, train_loss, val_loss,
                    val_metrics["accuracy"], val_metrics["mcc"], val_metrics["auc"],
                )

            if no_improve >= patience:
                logger.info("  Early stopping at epoch %d (no improvement for %d epochs)", epoch, patience)
                break

        if best_state is not None:
            fold_model.load_state_dict(best_state)
        torch.save(fold_model.state_dict(), save_dir / f"finetune_fold{fold + 1}.pt")

        _, final_metrics = evaluate(fold_model, val_loader, criterion, device)
        fold_results.append(final_metrics)
        logger.info(
            "  Fold %d best: acc=%.3f  mcc=%.3f  auc=%.3f  prec=%.3f  rec=%.3f  f1=%.3f",
            fold + 1,
            final_metrics["accuracy"], final_metrics["mcc"], final_metrics["auc"],
            final_metrics["precision"], final_metrics["recall"], final_metrics["f1"],
        )

    logger.info("--- Cross-validation summary ---")
    for key in ["accuracy", "mcc", "auc", "precision", "recall", "f1"]:
        vals = [r[key] for r in fold_results]
        logger.info("  %s: %.3f ± %.3f", key, np.mean(vals), np.std(vals))

    return fold_results