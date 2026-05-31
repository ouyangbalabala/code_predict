"""Training + CV evaluation harness for the supervised sequence models.

Mirrors `softsensor.evaluate.evaluate_model` (same repeated-stratified CV, same
result dict with overall / per_regime / fold_rmse / fold_rmse_mean_ci), so the
sequence baselines drop straight into `evaluate.results_table` next to the
classical ones.

Key small-sample choices:
  * per-channel standardization of inputs fit on the training fold only;
  * target standardized to zero-mean/unit-std (DEG std is ~0.018, so raw-scale
    MSE is tiny and ill-conditioned for SGD) and inverse-transformed for metrics;
  * an inner validation split for early stopping (best val-RMSE checkpoint);
  * MC-Dropout predictive std available for the uncertainty experiments (C3).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from . import metrics as M
from . import splits as S
from . import stats as ST
from .seq_models import RegressionNet


# ---------------------------------------------------------------------------
# Standardizers
# ---------------------------------------------------------------------------
class _ChannelStd:
    """Per-variable standardization for [N, T, V] sequences."""

    def fit(self, x):
        self.mu_ = x.mean(axis=(0, 1), keepdims=True)
        sd = x.std(axis=(0, 1), keepdims=True)
        sd[sd == 0] = 1.0
        self.sd_ = sd
        return self

    def transform(self, x):
        return (x - self.mu_) / self.sd_


def _gaussian_nll(mean, log_var, target):
    return (0.5 * (log_var + (target - mean) ** 2 / torch.exp(log_var))).mean()


# ---------------------------------------------------------------------------
# Single-fold training
# ---------------------------------------------------------------------------
def _train_one(
    build_net: Callable[[], RegressionNet],
    Xtr, ytr, Xva, yva,
    *, device, epochs, lr, weight_decay, batch_size, patience, heteroscedastic, seed,
):
    torch.manual_seed(seed)
    net = build_net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32, device=device)
    Xva_t = torch.as_tensor(Xva, dtype=torch.float32, device=device)
    n = len(Xtr_t)

    best_val = float("inf")
    best_state = None
    bad = 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            out = net(Xtr_t[idx])
            if heteroscedastic:
                mean, log_var = out
                loss = _gaussian_nll(mean, log_var, ytr_t[idx])
            else:
                loss = nn.functional.mse_loss(out, ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

        net.eval()
        with torch.no_grad():
            out = net(Xva_t)
            pred = out[0] if heteroscedastic else out
            val_rmse = float(torch.sqrt(nn.functional.mse_loss(
                pred, torch.as_tensor(yva, dtype=torch.float32, device=device))))
        if val_rmse < best_val - 1e-5:
            best_val = val_rmse
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net


def _predict(net, X, *, device, heteroscedastic, mc_samples=0):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    if mc_samples and mc_samples > 0:
        net.train()  # keep dropout active
        preds = []
        with torch.no_grad():
            for _ in range(mc_samples):
                out = net(Xt)
                preds.append((out[0] if heteroscedastic else out).cpu().numpy())
        preds = np.stack(preds, 0)
        return preds.mean(0), preds.std(0)
    net.eval()
    with torch.no_grad():
        out = net(Xt)
        if heteroscedastic:
            mean, log_var = out
            return mean.cpu().numpy(), torch.exp(0.5 * log_var).cpu().numpy()
        return out.cpu().numpy(), None


# ---------------------------------------------------------------------------
# CV evaluation
# ---------------------------------------------------------------------------
def evaluate_seq_model(
    build_net: Callable[[], RegressionNet],
    seq, y, regime,
    *,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 0,
    device: str | None = None,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    patience: int = 20,
    val_frac: float = 0.2,
    heteroscedastic: bool = False,
    mc_samples: int = 0,
) -> dict:
    """Repeated-stratified-CV evaluation of a sequence model factory.

    Returns the same dict shape as evaluate.evaluate_model.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seq = np.asarray(seq, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    regime = np.asarray(regime, dtype=object)

    oof: dict[int, list] = {}
    oof_std: dict[int, list] = {}
    fold_rmse: list[float] = []

    for rep, k, tr, te in S.repeated_stratified_cv(regime, n_splits, n_repeats, seed):
        # inner validation split (stratified-ish: random within train fold)
        rng = np.random.default_rng(seed * 1000 + rep * 10 + k)
        tr_perm = rng.permutation(tr)
        n_val = max(2, int(round(len(tr_perm) * val_frac)))
        va_idx, tr_idx = tr_perm[:n_val], tr_perm[n_val:]

        xscaler = _ChannelStd().fit(seq[tr_idx])
        Xtr, Xva, Xte = (xscaler.transform(seq[s]) for s in (tr_idx, va_idx, te))
        ymu, ysd = float(y[tr_idx].mean()), float(y[tr_idx].std() + 1e-8)
        ytr, yva = (y[tr_idx] - ymu) / ysd, (y[va_idx] - ymu) / ysd

        net = _train_one(
            build_net, Xtr, ytr, Xva, yva,
            device=device, epochs=epochs, lr=lr, weight_decay=weight_decay,
            batch_size=batch_size, patience=patience,
            heteroscedastic=heteroscedastic, seed=seed * 100 + rep * 10 + k,
        )
        pred_z, std_z = _predict(
            net, Xte, device=device, heteroscedastic=heteroscedastic, mc_samples=mc_samples)
        pred = pred_z * ysd + ymu
        std = (std_z * ysd) if std_z is not None else None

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
        "_oof_idx": idx,
        "_oof_pred": y_pred.tolist(),
    }
    if oof_std:
        sigma = np.array([np.mean(oof_std[i]) for i in idx])
        result["interval"] = M.interval_metrics(y_true, y_pred, sigma)
    return result
