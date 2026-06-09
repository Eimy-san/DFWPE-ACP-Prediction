#!/usr/bin/env python3
"""
Visualization utilities: t-SNE embeddings, gating heatmaps.

Usage:
    python scripts/visualize.py \
        --checkpoint results/demo_run/finetune_fold1.pt \
        --data data/demo_acp_dataset.csv \
        --config config/default.yaml \
        --outdir results/figures
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ACPDataset
from src.model import DFWPE
from src.utils import load_config, set_seed, get_device

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="DFWPE visualization")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--outdir", type=str, default="results/figures")
    parser.add_argument("--max-samples", type=int, default=400)
    return parser.parse_args()


@torch.no_grad()
def extract_representations(model, dataloader, device):
    """Extract CLS-token representations and gate values."""
    model.eval()
    all_reprs = []
    all_gates = []
    all_labels = []

    for batch in dataloader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"]

        x = model.embedding(ids)
        x = model.embed_dropout(x) * np.sqrt(model.d_model)

        fourier_out = model.fourier_branch(x)
        wavelet_out = model.wavelet_branch(x)

        g = torch.sigmoid(model.gating.gate_linear(fourier_out + wavelet_out))

        fused = g * fourier_out + (1 - g) * wavelet_out

        if mask is not None:
            src_key_padding_mask = mask == 0
        else:
            src_key_padding_mask = None

        encoded = model.transformer(fused, src_key_padding_mask=src_key_padding_mask)
        cls_repr = encoded[:, 0, :]

        all_reprs.append(cls_repr.cpu().numpy())
        all_gates.append(g.mean(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())

    reprs = np.concatenate(all_reprs, axis=0)
    gates = np.concatenate(all_gates, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return reprs, gates, labels


def plot_tsne(reprs, labels, out_path):
    """t-SNE plot of CLS representations colored by label."""
    try:
        from sklearn.manifold import TSNE
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("sklearn/matplotlib not available; skipping t-SNE plot")
        return

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(reprs) - 1))
    coords = tsne.fit_transform(reprs)

    fig, ax = plt.subplots(figsize=(8, 6))
    pos = labels == 1
    ax.scatter(coords[pos, 0], coords[pos, 1], c="#e74c3c", s=20, alpha=0.7, label="ACP")
    ax.scatter(coords[~pos, 0], coords[~pos, 1], c="#3498db", s=20, alpha=0.5, label="non-ACP")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("DFWPE CLS Representation (t-SNE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved t-SNE plot to %s", out_path)


def plot_gate_heatmap(gates, labels, out_path, max_seqs=50):
    """Heatmap of average gate values per position for ACP vs non-ACP."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available; skipping gate heatmap")
        return

    pos_gates = gates[labels == 1][:max_seqs]
    neg_gates = gates[labels == 0][:max_seqs]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    im0 = axes[0].imshow(pos_gates, aspect="auto", cmap="RdBu_r", vmin=0, vmax=1)
    axes[0].set_title("Gate values — ACP")
    axes[0].set_xlabel("Position (feature dim)")
    axes[0].set_ylabel("Sequence")

    im1 = axes[1].imshow(neg_gates, aspect="auto", cmap="RdBu_r", vmin=0, vmax=1)
    axes[1].set_title("Gate values — non-ACP")
    axes[1].set_xlabel("Position (feature dim)")
    axes[1].set_ylabel("Sequence")

    fig.colorbar(im1, ax=axes, shrink=0.6, label="Gate value")
    fig.suptitle("Fourier vs Wavelet Gate Activation (>0.5 = Fourier dominant)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved gate heatmap to %s", out_path)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(42)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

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

    dataset = ACPDataset(args.data, max_len=mc["max_len"])
    if args.max_samples and len(dataset) > args.max_samples:
        from torch.utils.data import Subset
        dataset = Subset(dataset, range(args.max_samples))

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)

    reprs, gates, labels = extract_representations(model, loader, device)
    logger.info("Extracted %d representations (dim=%d)", reprs.shape[0], reprs.shape[1])

    plot_tsne(reprs, labels, outdir / "tsne_cls.png")
    plot_gate_heatmap(gates, labels, outdir / "gate_heatmap.png")

    logger.info("Visualization complete.")


if __name__ == "__main__":
    main()