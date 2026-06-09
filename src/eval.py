from __future__ import annotations
"""
Evaluation metrics for DFWPE.

Computes: Accuracy, MCC, AUC, Precision, Recall, F1, Specificity.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict:
    """Compute standard binary classification metrics.

    Parameters
    ----------
    y_true : (N,) int array of true labels (0 or 1).
    y_pred : (N,) int array of predicted labels (0 or 1).
    y_prob : (N,) float array of predicted probabilities (for AUC).  Optional.

    Returns
    -------
    dict with keys: accuracy, mcc, auc, precision, recall, f1, specificity.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_prob is not None:
        try:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            metrics["auc"] = 0.0
    else:
        metrics["auc"] = 0.0

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics["specificity"] = float(specificity)

    return metrics


def format_metrics(metrics: dict, header: str = "") -> str:
    """Pretty-print metrics dict."""
    lines = []
    if header:
        lines.append(header)
    for key in ["accuracy", "mcc", "auc", "precision", "recall", "specificity", "f1"]:
        val = metrics.get(key, 0.0)
        lines.append(f"  {key:12s}: {val:.3f}")
    return "\n".join(lines)