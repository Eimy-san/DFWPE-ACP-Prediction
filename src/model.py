from __future__ import annotations
"""
DFWPE: Dynamic Fourier-Wavelet Positional Encoding for Anticancer Peptide Prediction.

Implements the full architecture described in:
  "DFWPE: Dynamic Fourier-Wavelet Positional Encoding for Anticancer Peptide
   Prediction via Transfer Learning from General Antimicrobial Peptides"

Architecture overview
---------------------
1. Embedding layer  (vocab_size × d_model)
2. FourierBranch     (K learnable frequency bands → 2K sine/cosine pairs)
3. WaveletBranch     (8 parallel 1-D conv kernels, window sizes {3,5,7,9,11,15,19,25})
4. GatingMechanism   (sigmoid gate g: output = g ⊙ Fourier + (1−g) ⊙ Wavelet)
5. Transformer encoder (N layers, h heads, d_model, feed-forward dim = 4×d_model)
6. Classification head (CLS token → linear → sigmoid)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierBranch(nn.Module):
    """Learnable Fourier positional encoding.

    Parameters
    ----------
    d_model : int
        Embedding dimension (must be even; 2K == d_model).
    max_len : int
        Maximum sequence length supported.
    K : int
        Number of learnable frequency bands.  2*K must equal d_model so the
        sine/cosine pairs exactly fill the embedding dimension.
    """

    def __init__(self, d_model: int, max_len: int = 512, K: int = 256):
        super().__init__()
        assert d_model % 2 == 0 and d_model // 2 == K, (
            f"d_model={d_model} must satisfy 2*K == d_model (got K={K})"
        )
        self.d_model = d_model
        self.K = K
        self.max_len = max_len

        self.freq_bands = nn.Parameter(
            torch.randn(K) * 0.02, requires_grad=True
        )
        self.phase = nn.Parameter(
            torch.zeros(K), requires_grad=True
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) → (B, L, d_model)"""
        B, L, D = x.shape
        assert D == self.d_model

        pos = torch.arange(L, dtype=torch.float32, device=x.device)
        angles = pos.unsqueeze(1) * self.freq_bands.unsqueeze(0) + self.phase.unsqueeze(0)
        pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        pe = pe.unsqueeze(0).expand(B, -1, -1)

        return self.proj(x + pe)


class WaveletBranch(nn.Module):
    """Multi-scale wavelet positional encoding via parallel 1-D convolutions.

    Parameters
    ----------
    d_model : int
        Embedding dimension.
    kernel_sizes : tuple[int, ...]
        Window sizes for each parallel conv branch.
        Default {3,5,7,9,11,15,19,25} as described in the manuscript.
    """

    def __init__(
        self,
        d_model: int,
        kernel_sizes: tuple = (3, 5, 7, 9, 11, 15, 19, 25),
    ):
        super().__init__()
        self.d_model = d_model
        self.kernel_sizes = kernel_sizes
        self.n_branches = len(kernel_sizes)

        branch_dim = d_model // self.n_branches
        assert d_model % self.n_branches == 0, (
            f"d_model={d_model} must be divisible by n_branches={self.n_branches}"
        )
        self.branch_dim = branch_dim

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for ks in kernel_sizes:
            padding = ks // 2
            self.convs.append(
                nn.Conv1d(d_model, branch_dim, kernel_size=ks, padding=padding)
            )
            self.bns.append(nn.BatchNorm1d(branch_dim))

        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) → (B, L, d_model)"""
        B, L, D = x.shape
        x_t = x.transpose(1, 2)

        branch_outs = []
        for conv, bn in zip(self.convs, self.bns):
            out = conv(x_t)
            out = out[:, :, :L]
            out = bn(out)
            out = F.gelu(out)
            branch_outs.append(out)

        combined = torch.cat(branch_outs, dim=1)
        combined = combined.transpose(1, 2)

        return self.proj(combined)


class GatingMechanism(nn.Module):
    """Element-wise gating fusion: output = g ⊙ F + (1−g) ⊙ W.

    A learnable scalar sparsity weight λ encourages g → 0.5 (balanced)
    via an L1 penalty on (g − 0.5) during training.

    Parameters
    ----------
    d_model : int
        Embedding dimension.
    sparsity_lambda : float
        Weight λ for the sparsity regularisation term.
    """

    def __init__(self, d_model: int, sparsity_lambda: float = 1e-3):
        super().__init__()
        self.d_model = d_model
        self.sparsity_lambda = sparsity_lambda

        self.gate_linear = nn.Linear(d_model, d_model)

    def forward(
        self, fourier_out: torch.Tensor, wavelet_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        fourier_out : (B, L, d_model)
        wavelet_out : (B, L, d_model)

        Returns
        -------
        fused : (B, L, d_model)
        sparsity_loss : scalar tensor  λ · mean|g − 0.5|
        """
        g = torch.sigmoid(self.gate_linear(fourier_out + wavelet_out))
        fused = g * fourier_out + (1 - g) * wavelet_out
        sparsity_loss = self.sparsity_lambda * (g - 0.5).abs().mean()
        return fused, sparsity_loss


class DFWPE(nn.Module):
    """Full DFWPE model for anticancer peptide classification.

    Parameters
    ----------
    vocab_size : int
        Number of amino-acid tokens (default 25: 20 standard + 5 special).
    d_model : int
        Transformer embedding dimension (default 512).
    n_heads : int
        Number of attention heads (default 8).
    n_layers : int
        Number of Transformer encoder layers (default 6).
    ff_dim : int
        Feed-forward inner dimension (default 2048 = 4×512).
    max_len : int
        Maximum peptide sequence length (default 512).
    fourier_K : int
        Number of Fourier frequency bands (default 256; 2K must == d_model).
    wavelet_kernel_sizes : tuple
        Conv kernel sizes for wavelet branch.
    sparsity_lambda : float
        Gate sparsity regularisation weight (default 1e-3).
    dropout : float
        Dropout probability (default 0.5 during fine-tuning).
    n_classes : int
        Output classes (default 1 for binary sigmoid).
    """

    def __init__(
        self,
        vocab_size: int = 25,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        ff_dim: int = 2048,
        max_len: int = 512,
        fourier_K: int = 256,
        wavelet_kernel_sizes: tuple = (3, 5, 7, 9, 11, 15, 19, 25),
        sparsity_lambda: float = 1e-3,
        dropout: float = 0.1,
        n_classes: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_classes = n_classes

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        self.fourier_branch = FourierBranch(d_model, max_len, fourier_K)
        self.wavelet_branch = WaveletBranch(d_model, wavelet_kernel_sizes)
        self.gating = GatingMechanism(d_model, sparsity_lambda)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )

        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        input_ids : (B, L) long tensor of token indices.
        attention_mask : (B, L) optional float mask (1 = keep, 0 = pad).

        Returns
        -------
        logits : (B, n_classes)
        sparsity_loss : scalar
        """
        B, L = input_ids.shape

        x = self.embedding(input_ids)
        x = self.embed_dropout(x)
        x = x * math.sqrt(self.d_model)

        fourier_out = self.fourier_branch(x)
        wavelet_out = self.wavelet_branch(x)

        fused, sparsity_loss = self.gating(fourier_out, wavelet_out)

        if attention_mask is not None:
            src_key_padding_mask = attention_mask == 0
        else:
            src_key_padding_mask = None

        encoded = self.transformer(fused, src_key_padding_mask=src_key_padding_mask)

        cls_repr = encoded[:, 0, :]
        logits = self.cls_head(cls_repr)

        return logits, sparsity_loss


class PositionalEncodingStatic(nn.Module):
    """Standard sinusoidal positional encoding (used for baseline comparisons)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerBaseline(nn.Module):
    """Vanilla Transformer with static sinusoidal PE (for ablation / comparison)."""

    def __init__(
        self,
        vocab_size: int = 25,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        ff_dim: int = 2048,
        max_len: int = 512,
        dropout: float = 0.1,
        n_classes: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncodingStatic(d_model, max_len, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_enc(x)

        src_key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        encoded = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        cls_repr = encoded[:, 0, :]
        logits = self.cls_head(cls_repr)
        return logits, torch.tensor(0.0, device=input_ids.device)