# DFWPE Software for Anticancer Peptide Prediction

Official implementation accompanying the iScience article:

> **Dynamic Fourier Wavelet Positional Encoding for Anticancer Peptide Prediction via Transfer Learning**
>
> iScience, accepted in principle

---

## Overview

DFWPE replaces the static sinusoidal positional encoding in a Transformer encoder with a **learnable dual-branch** scheme:

| Branch | Mechanism | Captures |
|--------|-----------|----------|
| **Fourier** | K=256 learnable frequency bands → 2×256 sine/cosine pairs (fills d=512) | Global periodic patterns |
| **Wavelet** | 8 parallel 1-D conv kernels, window sizes {3,5,7,9,11,15,19,25} | Local multi-scale motifs |
| **Gating** | Element-wise sigmoid: `output = g ⊙ Fourier + (1−g) ⊙ Wavelet` | Adaptive fusion per position |

The model is pretrained on 5,785 antimicrobial peptides with weighted BCE (1:3.8 ratio), then fine-tuned on ACP740 with 5-fold cross-validation.

**Key results on ACP740 using 5-fold cross-validation:**

| Model | Acc | MCC | AUC | Prec | Rec |
|-------|-----|-----|-----|------|-----|
| DFWPE | 0.854 ± 0.011 | 0.708 ± 0.020 | 0.921 ± 0.010 | 0.864 ± 0.012 | 0.842 ± 0.013 |
| Transformer-Base | 0.828 ± 0.014 | 0.661 ± 0.030 | 0.899 ± 0.020 | 0.835 ± 0.015 | 0.815 ± 0.017 |

---

## Architecture

```
Input sequence → Token Embedding (25 vocab × 512 dim)
                        │
              ┌─────────┴──────────┐
              │                    │
      FourierBranch          WaveletBranch
   (K=256 learnable       (8 parallel 1D-Convs
    freq + phase)          kernels {3..25})
              │                    │
              └─────────┬──────────┘
                        │
              GatingMechanism (sigmoid fusion)
                        │
              Transformer Encoder (6 layers, 8 heads)
                        │
              CLS token → Linear → Sigmoid
                        │
                  ACP probability
```

---

## Installation

```bash
git clone https://github.com/Eimy-san/DFWPE-ACP-Prediction.git
cd DFWPE-ACP-Prediction
pip install -r requirements.txt
```

**Requirements:** Python ≥ 3.9, PyTorch ≥ 1.9, scikit-learn, PyYAML, matplotlib

---

## Quick Start

### Training (dual-stage)

```bash
# Full pipeline on demo data
python scripts/train.py \
    --config config/default.yaml \
    --data data/acp740/acp740.csv \
    --outdir results/run_001

# Pretrain only
python scripts/train.py --pretrain-only --data data/amp_pretrain/amp_pretrain.csv

# Fine-tune only (assumes pretrained weights exist)
python scripts/train.py --skip-pretrain --data data/acp740/acp740.csv
```

### Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint results/run_001/finetune_fold1.pt \
    --data data/acp740/acp740.csv \
    --config config/default.yaml
```

### Inference

```bash
# Single sequence
python scripts/inference.py \
    --checkpoint results/demo_run/finetune_fold1.pt \
    --sequence "KLLKLLKKLLKLL"

# Batch from CSV
python scripts/inference.py \
    --checkpoint results/demo_run/finetune_fold1.pt \
    --csv data/your_sequences.csv \
    --out predictions.csv
```

### Visualization

```bash
python scripts/visualize.py \
    --checkpoint results/run_001/finetune_fold1.pt \
    --data data/acp740/acp740.csv \
    --outdir results/figures
```

Generates:
- `tsne_cls.png` — t-SNE of CLS-token representations
- `gate_heatmap.png` — Fourier vs Wavelet gate activation heatmap

---

## Project Structure

```
DFWPE-ACP-Prediction/
├── src/
│   ├── model.py          # DFWPE, FourierBranch, WaveletBranch, GatingMechanism
│   ├── dataset.py        # ACPDataset, tokenisation, negative sampling, CD-HIT-2D
│   ├── train.py          # Dual-stage training (pretrain + finetune CV)
│   ├── eval.py           # Metrics: Acc, MCC, AUC, Prec, Rec, F1, Specificity
│   └── utils.py          # Config loader, seed, logging
├── config/
│   ├── default.yaml      # Hyperparameters (manuscript Table 2)
│   └── dataset.yaml      # Dataset paths and negative-sampling config
├── data/
│   ├── acp740/                 # ACP740 benchmark (376 ACP + 364 non-ACP) — download from Zenodo
│   ├── acp240/                 # ACP240 independent test set (120 + 120) — download from Zenodo
│   ├── amp_pretrain/           # AMP pretraining set (5,785 sequences) — download from Zenodo
│   ├── negative_samples/       # UniProt-derived non-ACP negatives (1,500) — download from Zenodo
│   ├── splits/                 # 5-fold CV split indices — download from Zenodo
│   └── README.md               # Dataset documentation
├── scripts/
│   ├── train.py          # Main training entry point
│   ├── evaluate.py       # Evaluation script
│   ├── inference.py      # Single/batch prediction
│   ├── visualize.py      # t-SNE and gate heatmap
│   └── generate_datasets.py  # Dataset generation script
├── tests/
│   ├── test_model.py     # Architecture unit tests
│   ├── test_dataset.py   # Data loading tests
│   └── test_train.py     # Training loop integration test
├── requirements.txt
├── .gitignore
├── LICENSE               # MIT
└── README.md
```

---

## Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| d_model | 512 | Embedding dimension |
| n_heads | 8 | Attention heads |
| n_layers | 6 | Transformer encoder layers |
| ff_dim | 2048 | Feed-forward inner dim (4×d_model) |
| fourier_K | 256 | Learnable frequency bands (2K = d_model) |
| wavelet kernels | {3,5,7,9,11,15,19,25} | 8 parallel 1-D convolutions |
| sparsity λ | 1e-3 | Gate regularisation weight |
| Pretrain LR | 5e-4 | AdamW, cosine annealing |
| Finetune LR | 1e-4 | AdamW, early stopping patience=10 |
| Dropout | 0.5 (finetune) | 0.1 (pretrain) |
| pos_weight | 3.8 | BCE class-imbalance ratio |

---

## Data Availability

The ACP740 and ACP240 benchmark datasets are available from their original cited sources.

The curated pre-training corpus, processed negative samples, and predefined five-fold cross-validation splits generated in this study are available from the Lead Contact, Jingze Li, upon reasonable request after publication.

These datasets are not distributed through this public code repository. After obtaining access, users should place the files under the `data/` directory following the structure documented in `data/README.md`.

---

## Citation

The archived software release should be cited using the Zenodo citation displayed on the corresponding release record.

The associated article is:

```bibtex
@article{you2026dfwpe,
  title={Dynamic Fourier Wavelet Positional Encoding for Anticancer Peptide Prediction via Transfer Learning},
  author={You, Guoping and Li, Zihao and Hu, Yudan and Li, Jingze},
  journal={iScience},
  year={2026},
  note={Accepted in principle}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
