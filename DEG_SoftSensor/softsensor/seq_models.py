"""Supervised sequence encoders + regression head for the DEG soft sensor.

Inputs are 8h DCS windows of shape [B, T, V] (T=97 steps, V=16 process vars).
Each encoder maps a window to a fixed-size representation [B, D]; a small MLP
head then regresses DEG. The head can optionally be *heteroscedastic*
(predict mean + log-variance) to support the uncertainty experiments (C3).

These are the supervised time-series baselines of RESEARCH_PLAN.md section 3/4.A:
    MLP (flattened) / LSTM / GRU / TCN / Transformer
The same encoders are reused later as the backbone for the self-supervised
RA-SSS model, so they live in one place.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Encoders: forward(x) with x [B, T, V] -> [B, out_dim]
# ---------------------------------------------------------------------------
class MLPEncoder(nn.Module):
    """Flatten the window and pass through an MLP (deep analogue of wide baselines)."""

    has_seq_features = False  # no per-timestep features -> not used for masked-recon SSL

    def __init__(self, n_var: int, seq_len: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.out_dim = hidden
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_var * seq_len, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _RNNEncoder(nn.Module):
    #: per-timestep features available via forward_seq (enables SSL reconstruction)
    has_seq_features = True

    def __init__(self, cell, n_var: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.1, bidirectional: bool = False):
        super().__init__()
        self.rnn = cell(
            input_size=n_var, hidden_size=hidden, num_layers=layers,
            batch_first=True, bidirectional=bidirectional,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.out_dim = hidden * (2 if bidirectional else 1)
        self.seq_dim = self.out_dim

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)              # [B, T, H*dir]
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x).mean(dim=1)   # temporal mean pool


class LSTMEncoder(_RNNEncoder):
    def __init__(self, n_var, hidden=64, layers=1, dropout=0.1, bidirectional=False):
        super().__init__(nn.LSTM, n_var, hidden, layers, dropout, bidirectional)


class GRUEncoder(_RNNEncoder):
    def __init__(self, n_var, hidden=64, layers=1, dropout=0.1, bidirectional=False):
        super().__init__(nn.GRU, n_var, hidden, layers, dropout, bidirectional)


class _Chomp1d(nn.Module):
    """Trim trailing padding to keep convolutions causal."""

    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = chomp

    def forward(self, x):
        return x[:, :, : -self.chomp] if self.chomp > 0 else x


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.net = nn.Sequential(
            nn.utils.weight_norm(nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation)),
            _Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout),
            nn.utils.weight_norm(nn.Conv1d(c_out, c_out, kernel, padding=pad, dilation=dilation)),
            _Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout),
        )
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return self.relu(out + res)


class TCNEncoder(nn.Module):
    """Dilated causal temporal convolutional network (Bai et al. 2018)."""

    has_seq_features = True

    def __init__(self, n_var: int, channels=(64, 64, 64), kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        c_prev = n_var
        for i, c in enumerate(channels):
            layers.append(_TCNBlock(c_prev, c, kernel, dilation=2 ** i, dropout=dropout))
            c_prev = c
        self.tcn = nn.Sequential(*layers)
        self.out_dim = channels[-1]
        self.seq_dim = channels[-1]

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x.transpose(1, 2))   # [B, C, T]
        return h.transpose(1, 2)          # [B, T, C]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x)[:, -1, :]   # last (most recent) timestep


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerEncoder(nn.Module):
    """Transformer encoder over the time axis with mean pooling."""

    has_seq_features = True

    def __init__(self, n_var: int, d_model: int = 64, nhead: int = 4,
                 layers: int = 2, dim_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_var, d_model)
        self.pos = _PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.out_dim = d_model
        self.seq_dim = d_model

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos(self.proj(x))
        return self.encoder(h)            # [B, T, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x).mean(dim=1)


# ---------------------------------------------------------------------------
# Regression net = encoder + head
# ---------------------------------------------------------------------------
class RegressionNet(nn.Module):
    """Encoder -> MLP head -> DEG (works on standardized targets).

    heteroscedastic=True makes the head emit (mean, log_var) for C3 uncertainty.
    """

    def __init__(self, encoder: nn.Module, head_hidden: int = 64,
                 dropout: float = 0.1, heteroscedastic: bool = False):
        super().__init__()
        self.encoder = encoder
        self.heteroscedastic = heteroscedastic
        out = 2 if heteroscedastic else 1
        self.head = nn.Sequential(
            nn.Linear(encoder.out_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, out),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        o = self.head(z)
        if self.heteroscedastic:
            mean = o[:, 0]
            log_var = torch.clamp(o[:, 1], -10.0, 5.0)
            return mean, log_var
        return o.squeeze(-1)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_encoder(name: str, n_var: int, seq_len: int) -> nn.Module:
    name = name.lower()
    if name == "mlp":
        return MLPEncoder(n_var, seq_len)
    if name == "lstm":
        return LSTMEncoder(n_var, hidden=64, layers=1)
    if name == "gru":
        return GRUEncoder(n_var, hidden=64, layers=1)
    if name == "tcn":
        return TCNEncoder(n_var, channels=(64, 64, 64), kernel=3)
    if name == "transformer":
        return TransformerEncoder(n_var, d_model=64, nhead=4, layers=2)
    raise ValueError(f"unknown encoder '{name}'")


SEQ_ENCODERS = ["mlp", "lstm", "gru", "tcn", "transformer"]
