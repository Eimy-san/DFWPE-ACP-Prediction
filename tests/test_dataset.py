"""Unit tests for dataset utilities."""

import csv
import tempfile
from pathlib import Path

import pytest
import torch

from src.dataset import (
    ACPDataset,
    TOKEN2ID,
    PAD_ID,
    CLS_ID,
    SEP_ID,
    UNK_ID,
    tokenize,
    make_attention_mask,
    hydrophobic_moment,
    hydrophobic_moment_stats,
    VOCAB,
)


@pytest.fixture
def tmp_csv(tmp_path):
    p = tmp_path / "test_data.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "label"])
        w.writerow(["KLLKLLKKLLKLL", "1"])
        w.writerow(["ACDEFGHIKLMNPQRSTVWY", "0"])
        w.writerow(["MKTLLILAVV", "0"])
    yield str(p)


class TestTokenization:
    def test_known_residues(self):
        ids = tokenize("ACDE", max_len=10)
        assert ids[0] == CLS_ID
        assert ids[-1] == SEP_ID or ids[-1] == PAD_ID
        assert TOKEN2ID["A"] in ids

    def test_unknown_residue(self):
        ids = tokenize("X", max_len=10)
        assert UNK_ID in ids

    def test_padding(self):
        ids = tokenize("AC", max_len=16)
        assert len(ids) == 16
        assert ids[-1] == PAD_ID

    def test_truncation(self):
        long_seq = "A" * 600
        ids = tokenize(long_seq, max_len=64)
        assert len(ids) == 64

    def test_attention_mask(self):
        ids = tokenize("AC", max_len=8)
        mask = make_attention_mask(ids)
        assert sum(mask) >= 4  # CLS + A + C + SEP at minimum


class TestACPDataset:
    def test_load(self, tmp_csv):
        ds = ACPDataset(tmp_csv, max_len=64)
        assert len(ds) == 3

    def test_item_shapes(self, tmp_csv):
        ds = ACPDataset(tmp_csv, max_len=64)
        item = ds[0]
        assert item["input_ids"].shape == (64,)
        assert item["attention_mask"].shape == (64,)
        assert item["label"].dim() == 0

    def test_labels(self, tmp_csv):
        ds = ACPDataset(tmp_csv, max_len=64)
        assert ds.labels == [1, 0, 0]


class TestHydrophobicMoment:
    def test_basic(self):
        mu = hydrophobic_moment("KLLKLLKKLLKLL")
        assert isinstance(mu, float)
        assert mu > 0.0

    def test_stats(self):
        seqs = ["KLLKLLKKLLKLL", "ACDEFGHIKLMNPQRSTVWY", "MKTLLILAVV"]
        mean, std = hydrophobic_moment_stats(seqs)
        assert mean > 0.0
        assert std >= 0.0