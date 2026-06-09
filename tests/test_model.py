"""Unit tests for DFWPE model architecture."""

import pytest
import torch

from src.model import DFWPE, TransformerBaseline, FourierBranch, WaveletBranch, GatingMechanism


class TestFourierBranch:
    def test_output_shape(self):
        B, L, D, K = 2, 32, 64, 32
        branch = FourierBranch(D, max_len=64, K=K)
        x = torch.randn(B, L, D)
        out = branch(x)
        assert out.shape == (B, L, D)

    def test_learnable_params(self):
        branch = FourierBranch(64, K=32)
        names = [n for n, _ in branch.named_parameters()]
        assert "freq_bands" in names
        assert "phase" in names


class TestWaveletBranch:
    def test_output_shape(self):
        B, L, D = 2, 32, 64
        ks = (3, 5, 7, 9)
        branch = WaveletBranch(D, kernel_sizes=ks)
        x = torch.randn(B, L, D)
        out = branch(x)
        assert out.shape == (B, L, D)

    def test_n_branches(self):
        ks = (3, 5, 7, 9, 11, 15, 19, 25)
        branch = WaveletBranch(512, kernel_sizes=ks)
        assert len(branch.convs) == 8


class TestGatingMechanism:
    def test_output_and_loss(self):
        B, L, D = 2, 16, 64
        gate = GatingMechanism(D, sparsity_lambda=1e-3)
        f_out = torch.randn(B, L, D)
        w_out = torch.randn(B, L, D)
        fused, sp_loss = gate(f_out, w_out)
        assert fused.shape == (B, L, D)
        assert sp_loss.dim() == 0
        assert sp_loss.item() >= 0


class TestDFWPE:
    @pytest.fixture
    def small_model(self):
        return DFWPE(
            vocab_size=25, d_model=64, n_heads=4, n_layers=2,
            ff_dim=128, max_len=64, fourier_K=32,
            wavelet_kernel_sizes=(3, 5, 7, 9),
            sparsity_lambda=1e-3, dropout=0.1, n_classes=1,
        )

    def test_forward_shape(self, small_model):
        B, L = 4, 32
        ids = torch.randint(0, 25, (B, L))
        mask = torch.ones(B, L, dtype=torch.long)
        logits, sp_loss = small_model(ids, mask)
        assert logits.shape == (B, 1)
        assert sp_loss.dim() == 0

    def test_no_mask(self, small_model):
        B, L = 2, 16
        ids = torch.randint(0, 25, (B, L))
        logits, sp_loss = small_model(ids, None)
        assert logits.shape == (B, 1)

    def test_gradient_flow(self, small_model):
        B, L = 2, 16
        ids = torch.randint(0, 25, (B, L))
        mask = torch.ones(B, L, dtype=torch.long)
        logits, sp_loss = small_model(ids, mask)
        loss = logits.sum() + sp_loss
        loss.backward()
        for name, p in small_model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"


class TestTransformerBaseline:
    def test_forward_shape(self):
        model = TransformerBaseline(
            vocab_size=25, d_model=64, n_heads=4, n_layers=2,
            ff_dim=128, max_len=64, dropout=0.1,
        )
        B, L = 2, 16
        ids = torch.randint(0, 25, (B, L))
        mask = torch.ones(B, L, dtype=torch.long)
        logits, sp_loss = model(ids, mask)
        assert logits.shape == (B, 1)
        assert sp_loss.item() == 0.0


class TestManuscriptConfig:
    """Smoke test: the full-size model from the paper instantiates."""

    def test_full_model(self):
        model = DFWPE(
            vocab_size=25, d_model=512, n_heads=8, n_layers=6,
            ff_dim=2048, max_len=512, fourier_K=256,
            wavelet_kernel_sizes=(3, 5, 7, 9, 11, 15, 19, 25),
            sparsity_lambda=1e-3, dropout=0.5, n_classes=1,
        )
        B, L = 1, 45
        ids = torch.randint(0, 25, (B, L))
        logits, sp_loss = model(ids)
        assert logits.shape == (1, 1)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_params > 1_000_000