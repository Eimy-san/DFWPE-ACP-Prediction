#!/usr/bin/env python3
"""
Main training script — runs dual-stage training (pretrain → finetune).

Usage:
    python scripts/train.py \
        --config config/default.yaml \
        --data data/demo_acp_dataset.csv \
        --outdir results/run_001
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ACPDataset
from src.model import DFWPE
from src.train import train_pretrain, train_finetune_cv
from src.utils import load_config, set_seed, setup_logging, count_parameters

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="DFWPE training pipeline")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--data", type=str, default="data/demo_acp_dataset.csv",
                        help="CSV with sequence,label columns")
    parser.add_argument("--outdir", type=str, default="results/demo_run")
    parser.add_argument("--pretrain-only", action="store_true",
                        help="Stop after pretrain stage")
    parser.add_argument("--skip-pretrain", action="store_true",
                        help="Skip pretrain, go straight to finetune")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    seed = args.seed or cfg.get("seed", 42)
    set_seed(seed)
    setup_logging(args.outdir + "/train.log")
    logger.info("Config: %s", args.config)
    logger.info("Data:   %s", args.data)

    model_cfg = cfg["model"]
    model = DFWPE(
        vocab_size=model_cfg["vocab_size"],
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        ff_dim=model_cfg["ff_dim"],
        max_len=model_cfg["max_len"],
        fourier_K=model_cfg["fourier_K"],
        wavelet_kernel_sizes=tuple(model_cfg["wavelet_kernel_sizes"]),
        sparsity_lambda=model_cfg["sparsity_lambda"],
        dropout=model_cfg["dropout"],
        n_classes=model_cfg["n_classes"],
    )
    n_params = count_parameters(model)
    logger.info("DFWPE created — %d trainable parameters", n_params)

    dataset = ACPDataset(args.data, max_len=model_cfg["max_len"])
    logger.info("Dataset: %d sequences loaded", len(dataset))

    device = cfg.get("device", "cuda")

    if not args.skip_pretrain:
        pt_cfg = cfg["pretrain"]
        logger.info("=== Stage 1: Pretraining ===")
        model = train_pretrain(
            model=model,
            dataset=dataset,
            n_epochs=pt_cfg["epochs"],
            batch_size=pt_cfg["batch_size"],
            lr=pt_cfg["lr"],
            pos_weight=pt_cfg["pos_weight"],
            sparsity_lambda=model_cfg["sparsity_lambda"],
            device=device,
            save_dir=args.outdir,
            grad_clip=pt_cfg["grad_clip"],
        )
    else:
        pretrained_path = Path(args.outdir) / "pretrained_best.pt"
        if pretrained_path.exists():
            model.load_state_dict(torch.load(pretrained_path, map_location="cpu"))
            logger.info("Loaded pretrained weights from %s", pretrained_path)

    if not args.pretrain_only:
        ft_cfg = cfg["finetune"]
        logger.info("=== Stage 2: Fine-tuning with %d-fold CV ===", ft_cfg["n_folds"])
        fold_results = train_finetune_cv(
            model=model,
            dataset=dataset,
            n_folds=ft_cfg["n_folds"],
            n_epochs=ft_cfg["epochs"],
            batch_size=ft_cfg["batch_size"],
            lr=ft_cfg["lr"],
            pos_weight=ft_cfg["pos_weight"],
            sparsity_lambda=model_cfg["sparsity_lambda"],
            dropout=model_cfg["dropout"],
            patience=ft_cfg["patience"],
            device=device,
            save_dir=args.outdir,
        )
        import numpy as np
        import json
        summary = {}
        for key in ["accuracy", "mcc", "auc", "precision", "recall", "f1"]:
            vals = [r[key] for r in fold_results]
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        with open(Path(args.outdir) / "cv_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("CV summary saved to %s/cv_summary.json", args.outdir)

    logger.info("Training complete.")


if __name__ == "__main__":
    main()