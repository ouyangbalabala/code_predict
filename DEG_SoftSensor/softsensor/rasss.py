"""RA-SSS model: C2 Condition-FiLM regression head (+ C3 uncertainty) on top of
the (optionally C1-pretrained) sequence encoder, with a CV evaluation harness.

C2 — Condition-FiLM (RESEARCH_PLAN 2.C2): a small network maps the continuous
window *regime descriptor* (feed mean/std, ester1 temp, final pressure) to
per-feature affine parameters (gamma, beta) that modulate the shared encoder
representation. This lets the rare reduced-rate regime borrow statistical
strength from the high-stable regime instead of training an isolated model.

C3 — Uncertainty (RESEARCH_PLAN 2.C3): heteroscedastic head (mean + log-var),
optionally combined with MC-Dropout, yields predictive std for PICP/MPIW/NLL/CRPS.

The encoder can be initialized from a C1 checkpoint (`ssl.pretrain`) to study
the self-supervision gain (ablation B/C).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from . import metrics as M
from . import splits as S
from . import stats as ST
from .seq_models import build_encoder
from . import ssl as SSL


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class FiLMGenerator(nn.Module):
    """Maps a descriptor vector to per-feature (gamma, beta) modulation."""

    def __init__(self, desc_dim: int, feat_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(desc_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * feat_dim),
        )
        self.feat_dim = feat_dim
        # init to identity modulation (gamma=1, beta=0)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, desc):
        g, b = self.net(desc).chunk(2, dim=-1)
        return 1.0 + g, b      # gamma centered at 1


class RASSSNet(nn.Module):
    """Encoder -> mean-pool -> (optional FiLM) -> head -> DEG."""

    def __init__(self, encoder: nn.Module, desc_dim: int, *,
                 use_film: bool = True, head_hidden: int = 64,
                 dropout: float = 0.1, heteroscedastic: bool = True):
        super().__init__()
        self.encoder = encoder
        self.use_film = use_film
        self.heteroscedastic = heteroscedastic
        feat_dim = encoder.out_dim
        if use_film:
            self.film = FiLMGenerator(desc_dim, feat_dim)
        out = 2 if heteroscedastic else 1
        self.head = nn.Sequential(
            nn.Linear(feat_dim, head_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_hidden, out),
        )

    def _pool(self, x):
        if getattr(self.encoder, "has_seq_features", False):
            return self.encoder.forward_seq(x).mean(dim=1)
        return self.encoder(x)

    def forward(self, x, desc=None):
        z = self._pool(x)
        if self.use_film:
            gamma, beta = self.film(desc)
            z = gamma * z + beta
        o = self.head(z)
        if self.heteroscedastic:
            return o[:, 0], torch.clamp(o[:, 1], -10.0, 5.0)
        return o.squeeze(-1)


def build_rasss(encoder_name, n_var, seq_len, desc_dim, *,
                use_film=True, heteroscedastic=True,
                pretrained: Optional[dict] = None, freeze_encoder=False) -> RASSSNet:
    encoder = build_encoder(encoder_name, n_var, seq_len)
    if pretrained is not None:
        encoder.load_state_dict(pretrained["encoder_state"])
    if freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad = False
    return RASSSNet(encoder, desc_dim, use_film=use_film, heteroscedastic=heteroscedastic)


# ---------------------------------------------------------------------------
# Standardizers
# ---------------------------------------------------------------------------
class _ChannelStd:
    def fit(self, x):
        self.mu_ = x.mean(axis=(0, 1), keepdims=True)
        sd = x.std(axis=(0, 1), keepdims=True); sd[sd == 0] = 1.0
        self.sd_ = sd; return self

    def transform(self, x):
        return (x - self.mu_) / self.sd_


class _VecStd:
    def fit(self, x):
        self.mu_ = np.nanmean(x, axis=0, keepdims=True)
        sd = np.nanstd(x, axis=0, keepdims=True); sd[sd == 0] = 1.0
        self.sd_ = sd; return self

    def transform(self, x):
        return np.nan_to_num((x - self.mu_) / self.sd_, nan=0.0)


def _gaussian_nll(mean, log_var, target):
    return (0.5 * (log_var + (target - mean) ** 2 / torch.exp(log_var))).mean()


# ---------------------------------------------------------------------------
# Train one fold
# ---------------------------------------------------------------------------
def _train_fold(build_net, Xtr, Dtr, ytr, Xva, Dva, yva, *, device, epochs, lr,
                weight_decay, batch_size, patience, heteroscedastic, use_film, seed):
    torch.manual_seed(seed)
    net = build_net().to(device)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=lr, weight_decay=weight_decay)
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    Dtr_t = torch.as_tensor(Dtr, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32, device=device)
    Xva_t = torch.as_tensor(Xva, dtype=torch.float32, device=device)
    Dva_t = torch.as_tensor(Dva, dtype=torch.float32, device=device)
    n = len(Xtr_t)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i: i + batch_size]
            d = Dtr_t[idx] if use_film else None
            opt.zero_grad()
            out = net(Xtr_t[idx], d)
            if heteroscedastic:
                loss = _gaussian_nll(out[0], out[1], ytr_t[idx])
            else:
                loss = nn.functional.mse_loss(out, ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            out = net(Xva_t, Dva_t if use_film else None)
            pred = out[0] if heteroscedastic else out
            val = float(torch.sqrt(nn.functional.mse_loss(
                pred, torch.as_tensor(yva, dtype=torch.float32, device=device))))
        if val < best - 1e-5:
            best, best_state, bad = val, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net


def _predict(net, X, Dsc, *, device, heteroscedastic, use_film, mc_samples=0):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    Dt = torch.as_tensor(Dsc, dtype=torch.float32, device=device) if use_film else None
    if mc_samples and mc_samples > 0:
        net.train()
        ms, vs = [], []
        with torch.no_grad():
            for _ in range(mc_samples):
                out = net(Xt, Dt)
                if heteroscedastic:
                    ms.append(out[0].cpu().numpy()); vs.append(torch.exp(out[1]).cpu().numpy())
                else:
                    ms.append(out.cpu().numpy())
        ms = np.stack(ms, 0)
        mean = ms.mean(0)
        if heteroscedastic:        # total var = aleatoric mean + epistemic var
            var = np.stack(vs, 0).mean(0) + ms.var(0)
            return mean, np.sqrt(var)
        return mean, ms.std(0)
    net.eval()
    with torch.no_grad():
        out = net(Xt, Dt)
        if heteroscedastic:
            return out[0].cpu().numpy(), torch.exp(0.5 * out[1]).cpu().numpy()
        return out.cpu().numpy(), None


# ---------------------------------------------------------------------------
# CV evaluation
# ---------------------------------------------------------------------------
def evaluate_rasss(
    build_net, seq, descriptor, y, regime,
    *, n_splits=5, n_repeats=5, seed=0, device=None,
    epochs=200, lr=1e-3, weight_decay=1e-4, batch_size=32, patience=25,
    val_frac=0.2, heteroscedastic=True, use_film=True, mc_samples=0,
    train_budget=None, n_ensemble=1,
) -> dict:
    """Repeated-stratified-CV; returns the standard result dict (+ interval).

    train_budget: if set, stratified-subsample each fold's training pool to this
    many labels (ablation F label-efficiency curve); test folds stay full.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seq = np.asarray(seq, np.float32)
    descriptor = np.asarray(descriptor, np.float32)
    y = np.asarray(y, np.float32)
    regime = np.asarray(regime, dtype=object)

    oof, oof_std, fold_rmse = {}, {}, []
    for rep, k, tr, te in S.repeated_stratified_cv(regime, n_splits, n_repeats, seed):
        if train_budget is not None and train_budget < len(tr):
            sub = S.subsample_labels(y[tr], regime[tr], train_budget,
                                     seed=seed * 1000 + rep * 10 + k)
            tr = tr[sub]
        rng = np.random.default_rng(seed * 1000 + rep * 10 + k)
        tr_perm = rng.permutation(tr)
        n_val = max(2, int(round(len(tr_perm) * val_frac)))
        va_idx, tr_idx = tr_perm[:n_val], tr_perm[n_val:]

        xs = _ChannelStd().fit(seq[tr_idx])
        ds_ = _VecStd().fit(descriptor[tr_idx])
        Xtr, Xva, Xte = (xs.transform(seq[s]) for s in (tr_idx, va_idx, te))
        Dtr, Dva, Dte = (ds_.transform(descriptor[s]) for s in (tr_idx, va_idx, te))
        ymu, ysd = float(y[tr_idx].mean()), float(y[tr_idx].std() + 1e-8)
        ytr, yva = (y[tr_idx] - ymu) / ysd, (y[va_idx] - ymu) / ysd

        means, vars = [], []
        for e in range(max(1, n_ensemble)):
            net = _train_fold(
                build_net, Xtr, Dtr, ytr, Xva, Dva, yva, device=device, epochs=epochs,
                lr=lr, weight_decay=weight_decay, batch_size=batch_size, patience=patience,
                heteroscedastic=heteroscedastic, use_film=use_film,
                seed=seed * 100 + rep * 10 + k + e * 9973)
            m_z, s_z = _predict(net, Xte, Dte, device=device,
                                heteroscedastic=heteroscedastic, use_film=use_film,
                                mc_samples=mc_samples)
            means.append(m_z)
            vars.append(s_z ** 2 if s_z is not None else None)
        m_z = np.mean(means, axis=0)
        pred = m_z * ysd + ymu
        if vars[0] is not None:                       # aleatoric + ensemble epistemic
            std_z = np.sqrt(np.mean(vars, axis=0) + np.var(means, axis=0))
            std = std_z * ysd
        else:
            std = None
        fold_rmse.append(M.rmse(y[te], pred))
        for i, idx in enumerate(te):
            oof.setdefault(int(idx), []).append(float(pred[i]))
            if std is not None:
                oof_std.setdefault(int(idx), []).append(float(std[i]))

    idx = sorted(oof)
    y_true = y[idx]
    y_pred = np.array([np.mean(oof[i]) for i in idx])
    reg = regime[idx]
    result = {
        "overall": M.point_metrics(y_true, y_pred),
        "per_regime": M.per_regime_metrics(y_true, y_pred, reg),
        "fold_rmse": fold_rmse,
        "fold_rmse_mean_ci": ST.bootstrap_ci(fold_rmse),
        "_oof_idx": idx, "_oof_pred": y_pred.tolist(),
    }
    if oof_std:
        sigma = np.array([np.mean(oof_std[i]) for i in idx])
        result["interval"] = M.interval_metrics(y_true, y_pred, sigma)
    return result
