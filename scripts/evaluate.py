#!/usr/bin/env python3
"""
Evaluate a trained DFWPE model on a held-out test set.

Usage:
    python scripts/evaluate.py \
        --checkpoint results/demo_run/finetune_fold1.pt \
        --data data/demo_acp_dataset.csv \
        --config config/default.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ACPDataset
from src.eval import compute_metrics, format_metrics
from src.model import DFWPE
from src.train import DFWPELoss
from src.utils import load_config, set_seed, get_device

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="DFWPE evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--split", type=str, default="all",
                        choices=["all", "positive", "negative"])
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(42)

    device = get_device(cfg.get("device", "cuda"))

    mc = cfg["model"]
    model = DFWPE(
        vocab_size=mc["vocab_size"], d_model=mc["d_model"],
        n_heads=mc["n_heads"], n_layers=mc["n_layers"],
        ff_dim=mc["ff_dim"], max_len=mc["max_len"],
        fourier_K=mc["fourier_K"],
        wavelet_kernel_sizes=tuple(mc["wavelet_kernel_sizes"]),
        sparsity_lambda=mc["sparsity_lambda"],
        dropout=mc["dropout"], n_classes=mc["n_classes"],
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device).eval()
    logger.info("Loaded checkpoint: %s", args.checkpoint)

    dataset = ACPDataset(args.data, max_len=mc["max_len"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    criterion = DFWPELoss(
        pos_weight=cfg["finetune"]["pos_weight"],
        sparsity_lambda=mc["sparsity_lambda"],
    )

    all_logits, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits, sp = model(ids, mask)
            loss = criterion(logits, labels, sp)
            total_loss += loss.item()
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits).squeeze(-1).numpy()
    all_labels = torch.cat(all_labels).numpy().astype(int)
    probs = 1.0 / (1.0 + np.exp(-all_logits))
    preds = (probs >= 0.5).astype(int)

    metrics = compute_metrics(all_labels, preds, probs)
    print(format_metrics(metrics, header=f"Results on {args.data}"))
    print(f"  Avg loss:     {total_loss / len(loader):.4f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Metrics saved to %s", args.out)


if __name__ == "__main__":
    main()