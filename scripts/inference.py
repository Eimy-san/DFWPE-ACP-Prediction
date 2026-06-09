#!/usr/bin/env python3
"""
Inference: predict ACP probability for one or more peptide sequences.

Usage:
    # Single sequence
    python scripts/inference.py --checkpoint results/demo_run/finetune_fold1.pt \
        --sequence "KLLKLLKKLLKLL"

    # Batch from CSV
    python scripts/inference.py --checkpoint results/demo_run/finetune_fold1.pt \
        --csv data/demo_acp_dataset.csv --out predictions.csv
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import tokenize, make_attention_mask
from src.model import DFWPE
from src.utils import load_config, get_device

logging.basicConfig(level=logging.INFO, format="%(message)s")


def parse_args():
    parser = argparse.ArgumentParser(description="DFWPE inference")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--sequence", type=str, default=None,
                        help="Single peptide sequence to predict")
    parser.add_argument("--csv", type=str, default=None,
                        help="CSV with 'sequence' column for batch prediction")
    parser.add_argument("--out", type=str, default=None,
                        help="Output CSV for batch predictions")
    return parser.parse_args()


def predict(model, input_ids, attention_mask, device):
    model.eval()
    with torch.no_grad():
        ids = input_ids.unsqueeze(0).to(device)
        mask = attention_mask.unsqueeze(0).to(device)
        logits, _ = model(ids, mask)
        prob = torch.sigmoid(logits).item()
    return prob


def main():
    args = parse_args()
    cfg = load_config(args.config)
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
    model = model.to(device)

    max_len = mc["max_len"]

    if args.sequence:
        ids = tokenize(args.sequence, max_len)
        mask = make_attention_mask(ids)
        ids_t = torch.tensor(ids, dtype=torch.long)
        mask_t = torch.tensor(mask, dtype=torch.long)
        prob = predict(model, ids_t, mask_t, device)
        label = "ACP" if prob >= 0.5 else "non-ACP"
        print(f"Sequence: {args.sequence}")
        print(f"Probability: {prob:.4f}")
        print(f"Prediction:  {label}")

    elif args.csv:
        sequences = []
        with open(args.csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sequences.append(row["sequence"].strip().upper())

        results = []
        for seq in sequences:
            ids = tokenize(seq, max_len)
            mask = make_attention_mask(ids)
            ids_t = torch.tensor(ids, dtype=torch.long)
            mask_t = torch.tensor(mask, dtype=torch.long)
            prob = predict(model, ids_t, mask_t, device)
            results.append({"sequence": seq, "probability": f"{prob:.4f}",
                            "prediction": "ACP" if prob >= 0.5 else "non-ACP"})

        out_path = args.out or "predictions.csv"
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["sequence", "probability", "prediction"])
            w.writeheader()
            w.writerows(results)
        print(f"Wrote {len(results)} predictions to {out_path}")

    else:
        print("Provide --sequence or --csv for input.")
        sys.exit(1)


if __name__ == "__main__":
    main()