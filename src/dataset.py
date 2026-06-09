from __future__ import annotations
"""
Dataset utilities for DFWPE anticancer peptide prediction.

Implements:
- Amino-acid tokeniser (20 standard residues + 5 special tokens)
- ACPDataset: PyTorch Dataset for peptide sequences
- Negative sampling via random cropping of UniProt Swiss-Prot segments
- CD-HIT-2D redundancy filtering (wrapper around the CD-HIT binary)
- k-mer classifier validation of negative samples
- Hydrophobic moment analysis
"""

import csv
import random
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
SPECIAL_TOKENS = ["<PAD>", "<CLS>", "<SEP>", "<UNK>", "<MASK>"]
VOCAB = SPECIAL_TOKENS + AMINO_ACIDS
TOKEN2ID = {tok: i for i, tok in enumerate(VOCAB)}
PAD_ID = TOKEN2ID["<PAD>"]
CLS_ID = TOKEN2ID["<CLS>"]
SEP_ID = TOKEN2ID["<SEP>"]
UNK_ID = TOKEN2ID["<UNK>"]

HYDROPHOBICITY_KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "H": -3.2,
}


def tokenize(sequence: str, max_len: int = 512) -> list[int]:
    """Convert amino-acid string to token IDs with CLS/SEP framing."""
    ids = [CLS_ID]
    for ch in sequence[: max_len - 2]:
        ids.append(TOKEN2ID.get(ch, UNK_ID))
    ids.append(SEP_ID)
    while len(ids) < max_len:
        ids.append(PAD_ID)
    return ids[:max_len]


def make_attention_mask(input_ids: list[int]) -> list[int]:
    """Binary mask: 1 for real tokens, 0 for PAD."""
    return [1 if tid != PAD_ID else 0 for tid in input_ids]


class ACPDataset(Dataset):
    """PyTorch Dataset for anticancer peptide sequences.

    Parameters
    ----------
    data_path : str or Path
        CSV with columns ``sequence,label``.
    max_len : int
        Maximum tokenised length (default 512).
    """

    def __init__(self, data_path: str | Path, max_len: int = 512):
        self.max_len = max_len
        self.sequences: list[str] = []
        self.labels: list[int] = []
        self._load(data_path)

    def _load(self, path: str | Path):
        path = Path(path)
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                seq = row["sequence"].strip().upper()
                label = int(row["label"].strip())
                self.sequences.append(seq)
                self.labels.append(label)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        seq = self.sequences[idx]
        label = self.labels[idx]
        ids = tokenize(seq, self.max_len)
        mask = make_attention_mask(ids)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.float),
        }


def generate_negative_samples(
    uniprot_fasta: str | Path,
    n_samples: int,
    min_len: int = 5,
    max_len: int = 50,
    seed: int = 42,
) -> list[str]:
    """Generate negative peptides by random cropping of UniProt sequences.

    Parameters
    ----------
    uniprot_fasta : path to a FASTA file of Swiss-Prot sequences.
    n_samples : number of negative samples to generate.
    min_len, max_len : peptide length range.
    seed : random seed.

    Returns
    -------
    List of amino-acid sequence strings.
    """
    rng = random.Random(seed)
    seqs = _parse_fasta(uniprot_fasta)
    if not seqs:
        raise ValueError(f"No sequences found in {uniprot_fasta}")

    valid_aas = set(AMINO_ACIDS)
    negatives: list[str] = []
    attempts = 0
    max_attempts = n_samples * 20

    while len(negatives) < n_samples and attempts < max_attempts:
        attempts += 1
        full_seq = rng.choice(seqs)
        full_seq = "".join(ch for ch in full_seq.upper() if ch in valid_aas)
        if len(full_seq) < min_len:
            continue
        crop_len = rng.randint(min_len, min(max_len, len(full_seq)))
        start = rng.randint(0, len(full_seq) - crop_len)
        crop = full_seq[start : start + crop_len]
        if all(ch in valid_aas for ch in crop):
            negatives.append(crop)

    return negatives[:n_samples]


def cdhit2d_filter(
    query_fasta: str | Path,
    database_fasta: str | Path,
    threshold: float = 0.9,
    cdhit_path: str = "cd-hit-2d",
) -> list[str]:
    """Run CD-HIT-2D to remove sequences in *query* that are similar to *database*.

    Parameters
    ----------
    query_fasta : FASTA with candidate negative sequences.
    database_fasta : FASTA with positive ACP sequences (ACP740 / ACP240).
    threshold : sequence identity threshold (default 0.9 = 90%).
    cdhit_path : path to cd-hit-2d binary.

    Returns
    -------
    List of sequence strings that passed the redundancy filter.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as out:
        out_path = out.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".clstr", delete=False) as clstr:
        clstr_path = clstr.name

    cmd = [
        cdhit_path,
        "-i", str(query_fasta),
        "-i2", str(database_fasta),
        "-o", out_path,
        "-c", str(threshold),
        "-n", "5",
        "-d", "0",
        "-M", "16000",
        "-T", "4",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        kept_seqs = _parse_fasta(out_path)
    except FileNotFoundError:
        import warnings
        warnings.warn(
            "cd-hit-2d not found; skipping redundancy filter. "
            "Install CD-HIT for full pipeline.",
            RuntimeWarning,
        )
        kept_seqs = _parse_fasta(query_fasta)
    finally:
        Path(out_path).unlink(missing_ok=True)
        Path(clstr_path).unlink(missing_ok=True)

    return kept_seqs


def kmer_classifier_validation(
    positives: list[str],
    negatives: list[str],
    k: int = 3,
) -> float:
    """Validate negative samples with a k-mer naive-Bayes classifier.

    A good negative set should yield a classifier accuracy significantly
    below 1.0 (distinguishable but not trivially different) and well
    above 0.5 (not random noise).  The manuscript reports 0.71.

    Returns
    -------
    Accuracy of a leave-one-out k-mer classifier on the combined set.
    """
    from collections import defaultdict

    def seq_to_kmers(seq: str, k: int) -> Counter:
        return Counter(seq[i : i + k] for i in range(len(seq) - k + 1))

    pos_kmers = [seq_to_kmers(s, k) for s in positives]
    neg_kmers = [seq_to_kmers(s, k) for s in negatives]

    all_kmer_set: set[str] = set()
    for km in pos_kmers + neg_kmers:
        all_kmer_set.update(km.keys())
    kmer_list = sorted(all_kmer_set)
    kmer_idx = {km: i for i, km in enumerate(kmer_list)}
    D = len(kmer_list)

    def to_vec(km_counter: Counter) -> np.ndarray:
        vec = np.zeros(D, dtype=np.float32)
        for km, cnt in km_counter.items():
            if km in kmer_idx:
                vec[kmer_idx[km]] = cnt
        return vec

    X_pos = np.stack([to_vec(km) for km in pos_kmers])
    X_neg = np.stack([to_vec(km) for km in neg_kmers])
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])

    from sklearn.naive_bayes import MultinomialNB
    from sklearn.model_selection import cross_val_score

    clf = MultinomialNB(alpha=1.0)
    scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    return float(scores.mean())


def hydrophobic_moment(sequence: str, angle: float = 100.0) -> float:
    """Compute the Eisenberg hydrophobic moment for a peptide.

    Parameters
    ----------
    sequence : amino-acid string.
    angle : angle increment in degrees (100° for α-helix, 180° for β-sheet).

    Returns
    -------
    Hydrophobic moment μ_H (float).
    """
    rad = np.radians(angle)
    sin_sum = 0.0
    cos_sum = 0.0
    n = 0
    for i, ch in enumerate(sequence.upper()):
        h = HYDROPHOBICITY_KD.get(ch, 0.0)
        sin_sum += h * np.sin(i * rad)
        cos_sum += h * np.cos(i * rad)
        n += 1
    if n == 0:
        return 0.0
    return float(np.sqrt(sin_sum**2 + cos_sum**2) / n)


def hydrophobic_moment_stats(sequences: list[str], angle: float = 100.0) -> tuple[float, float]:
    """Return (mean, std) of hydrophobic moment across a list of sequences."""
    moments = [hydrophobic_moment(s, angle) for s in sequences if len(s) > 0]
    if not moments:
        return 0.0, 0.0
    arr = np.array(moments)
    return float(arr.mean()), float(arr.std())


def _parse_fasta(path: str | Path) -> list[str]:
    """Parse a FASTA file and return list of sequence strings."""
    seqs: list[str] = []
    current: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
            else:
                current.append(line)
    if current:
        seqs.append("".join(current))
    return seqs