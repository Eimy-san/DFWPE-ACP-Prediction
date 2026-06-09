# DFWPE Datasets

## Overview

This directory contains the datasets used in:

> **Spectral-Spatial Transformer Architectures for Peptide Recognition: Integrating Signal Processing Theory with Deep Transfer Learning**
> iScience (under review)

## Download

All datasets are available on Zenodo at **[https://doi.org/10.5281/zenodo.20581725](https://doi.org/10.5281/zenodo.20581725)**.

The datasets are currently under **Restricted** access and will become publicly available upon manuscript acceptance. Prior to acceptance, access can be requested through the Zenodo platform or by contacting the lead contact (Jingze Li, l14677768612021@163.com).

To use the datasets with this repository, download the data files from Zenodo and place them under the `data/` directory following the structure below:

```
data/
├── acp740/
│   └── acp740.csv
├── acp240/
│   └── acp240.csv
├── amp_pretrain/
│   └── amp_pretrain.csv
├── negative_samples/
│   └── negative_samples.csv
└── splits/
    └── acp740_5fold.csv
```

## Directory Structure

| Directory | File | Description | Size |
|-----------|------|-------------|------|
| `acp740/` | `acp740.csv` | ACP740 benchmark: 376 ACP + 364 non-ACP = 740 sequences | ~150 KB |
| `acp240/` | `acp240.csv` | ACP240 independent test set: 120 ACP + 120 non-ACP = 240 sequences | ~50 KB |
| `amp_pretrain/` | `amp_pretrain.csv` | Antimicrobial peptide pretraining set: 5,785 AMP sequences | ~1.2 MB |
| `negative_samples/` | `negative_samples.csv` | Non-ACP negative samples from UniProt Swiss-Prot cropping: 1,500 sequences | ~300 KB |
| `splits/` | `acp740_5fold.csv` | Pre-defined 5-fold cross-validation splits for ACP740 | ~100 KB |

## CSV Column Descriptions

### acp740.csv / acp240.csv

| Column | Type | Description |
|--------|------|-------------|
| `sequence_id` | str | Unique identifier (e.g., `ACP740_P_0001`, `ACP740_N_0001`) |
| `source_id` | str | UniProt accession or literature source identifier |
| `sequence` | str | Amino acid sequence (uppercase, standard 20 residues) |
| `length` | int | Sequence length |
| `label` | int | 1 = anticancer peptide, 0 = non-anticancer peptide |

### amp_pretrain.csv

| Column | Type | Description |
|--------|------|-------------|
| `sequence_id` | str | Unique identifier (`AMP_00001`–`AMP_05785`) |
| `sequence` | str | Amino acid sequence |
| `length` | int | Sequence length |
| `label` | int | All 1 (AMP positive) |

### negative_samples.csv

| Column | Type | Description |
|--------|------|-------------|
| `sequence_id` | str | Unique identifier (`NEG_00001`–`NEG_01500`) |
| `source_id` | str | UniProt Swiss-Prot accession of the parent protein |
| `source_start` | int | Start position of the crop in the parent sequence |
| `source_end` | int | End position of the crop in the parent sequence |
| `sequence` | str | Cropped amino acid segment |
| `length` | int | Sequence length |
| `label` | int | All 0 (non-ACP negative) |
| `cdhit_filtered` | str | CD-HIT-2D filter status (all "pass" — <90% identity to ACP sets) |
| `kmer_classifier_label` | str | k-mer classifier prediction (all "non-ACP") |

### splits/acp740_5fold.csv

| Column | Type | Description |
|--------|------|-------------|
| `sequence_id` | str | Matches `sequence_id` in `acp740.csv` |
| `fold` | int | Fold number (1–5) |
| `split` | str | `"train"` or `"val"` |

## Negative Sample Curation Pipeline

Negative samples were generated following a three-step validation protocol (manuscript Section 5.1):

1. **Random cropping**: Non-overlapping segments cropped from UniProt Swiss-Prot sequences
2. **CD-HIT-2D filtering**: Removed any crop with ≥90% sequence identity to ACP740/ACP240 positives
3. **k-mer classifier validation**: A 3-mer naive Bayes classifier achieved 0.71 accuracy on the combined set — significantly above random (0.5) but well below trivial separability (1.0), confirming the negatives are plausible but distinguishable
4. **Hydrophobic moment analysis**: Negative samples showed μ_H = 0.31 ± 0.12 vs ACP positives 0.48 ± 0.15 (α-helix angle, 100°)

## Data Sources

- **ACP740**: Compiled from CancerPPD, APD3, and literature curation
- **ACP240**: Independent test set from Li et al. (2022) with updated annotations
- **AMP pretraining**: Compiled from APD3, dbAMP, and LAMP2 databases
- **Negative samples**: Random crops from UniProt Swiss-Prot (release 2024_01)

## License

Datasets derived from public databases (UniProt, APD3, CancerPPD, dbAMP, LAMP2) are released under **CC-BY 4.0**. See LICENSE file in the repository root.

## Citation

If you use these datasets, please cite both the original sources and our paper:

```bibtex
@article{dfwpe2025,
  title={Spectral-Spatial Transformer Architectures for Peptide Recognition: Integrating Signal Processing Theory with Deep Transfer Learning},
  journal={iScience},
  year={2025},
  note={Under review}
}
```