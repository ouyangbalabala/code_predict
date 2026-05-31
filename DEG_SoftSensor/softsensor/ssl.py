"""C1 — Regime-Contrastive self-supervised pretraining (RESEARCH_PLAN 2.C1).

Pretrains a sequence encoder on the ~7.5k unlabeled 8h windows with a joint
objective:

  * masked reconstruction : random time-blocks are zeroed in the input and an
    MLP decoder reconstructs the original (standardized) values at the masked
    positions -> the encoder learns process dynamics.
  * regime-contrastive    : a SupCon loss over the pooled representation pulls
    windows of the same operating regime together and pushes different regimes
    apart -> the encoder learns regime-discriminative structure.

The novelty (vs TS2Vec / TF-C) is injecting the *operating regime* — a free
weak label from feed-flow rules or KMeans — as the contrastive signal.

Output: a checkpoint (encoder weights + channel-standardization stats) consumed
by the fine-tuning / RA-SSS stage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .seq_models import build_encoder


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------
def make_block_mask(shape, mask_ratio: float, n_blocks: int, generator=None, device="cpu"):
    """Boolean mask [B, T, V]; True = masked. Masks contiguous time-blocks
    (all variables) so the model must infer dynamics, not just interpolate."""
    B, T, V = shape
    mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    target = int(round(mask_ratio * T))
    if target <= 0:
        return mask.unsqueeze(-1).expand(B, T, V)
    blen = max(1, target // max(1, n_blocks))
    for _ in range(n_blocks):
        starts = torch.randint(0, max(1, T - blen + 1), (B,), generator=generator, device=device)
        for b in range(B):
            mask[b, starts[b]: starts[b] + blen] = True
    return mask.unsqueeze(-1).expand(B, T, V)


# ---------------------------------------------------------------------------
# SSL model
# ---------------------------------------------------------------------------
class SSLModel(nn.Module):
    def __init__(self, encoder: nn.Module, n_var: int, proj_dim: int = 64):
        super().__init__()
        if not getattr(encoder, "has_seq_features", False):
            raise ValueError("encoder must expose forward_seq for masked reconstruction")
        self.encoder = encoder
        self.decoder = nn.Sequential(
            nn.Linear(encoder.seq_dim, encoder.seq_dim), nn.ReLU(),
            nn.Linear(encoder.seq_dim, n_var),
        )
        self.proj = nn.Sequential(
            nn.Linear(encoder.out_dim, encoder.out_dim), nn.ReLU(),
            nn.Linear(encoder.out_dim, proj_dim),
        )

    def forward(self, x_masked):
        seq_feat = self.encoder.forward_seq(x_masked)   # [B, T, seq_dim]
        recon = self.decoder(seq_feat)                  # [B, T, V]
        z = self.proj(seq_feat.mean(dim=1))             # [B, proj_dim]
        return recon, z


def sup_con_loss(z, labels, temperature: float = 0.1):
    """Supervised contrastive loss (Khosla et al. 2020) on L2-normalized z."""
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / temperature
    n = z.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e4)
    labels = labels.view(-1, 1)
    pos = (labels == labels.t()) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos.sum(1)
    valid = pos_cnt > 0
    if valid.sum() == 0:
        return torch.zeros((), device=z.device)
    mean_log_prob_pos = (pos.float() * log_prob).sum(1)[valid] / pos_cnt[valid]
    return -mean_log_prob_pos.mean()


# ---------------------------------------------------------------------------
# Channel standardization
# ---------------------------------------------------------------------------
def fit_channel_stats(seq):
    seq = np.asarray(seq, np.float32)
    mu = seq.mean(axis=(0, 1))
    sd = seq.std(axis=(0, 1))
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


# ---------------------------------------------------------------------------
# Pretraining
# ---------------------------------------------------------------------------
def pretrain(
    unlabeled_seq,
    unlabeled_regime,
    *,
    encoder_name: str = "transformer",
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    mask_ratio: float = 0.4,
    n_blocks: int = 3,
    contrastive_weight: float = 1.0,
    recon_weight: float = 1.0,
    temperature: float = 0.1,
    proj_dim: int = 64,
    device: str | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Pretrain an encoder; returns a checkpoint dict (state + stats + config)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    seq = np.asarray(unlabeled_seq, np.float32)
    n_var, seq_len = seq.shape[2], seq.shape[1]
    mu, sd = fit_channel_stats(seq)
    Z = (seq - mu) / sd

    # integer regime labels for SupCon
    regimes = np.asarray(unlabeled_regime, dtype=object)
    classes = sorted(set(regimes.tolist()))
    cls_to_int = {c: i for i, c in enumerate(classes)}
    y_int = np.array([cls_to_int[r] for r in regimes], dtype=np.int64)

    Zt = torch.as_tensor(Z, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_int, dtype=torch.long, device=device)
    n = len(Zt)

    encoder = build_encoder(encoder_name, n_var, seq_len)
    model = SSLModel(encoder, n_var=n_var, proj_dim=proj_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device=device).manual_seed(seed)

    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot_r = tot_c = nb = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i: i + batch_size]
            xb, yb = Zt[idx], yt[idx]
            mask = make_block_mask(xb.shape, mask_ratio, n_blocks, generator=gen, device=device)
            x_in = xb.masked_fill(mask, 0.0)
            recon, z = model(x_in)
            denom = mask.float().sum().clamp(min=1.0)
            recon_loss = (((recon - xb) ** 2) * mask.float()).sum() / denom
            con_loss = sup_con_loss(z, yb, temperature) if contrastive_weight > 0 else torch.zeros((), device=device)
            loss = recon_weight * recon_loss + contrastive_weight * con_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_r += float(recon_loss); tot_c += float(con_loss); nb += 1
        sched.step()
        history.append((tot_r / nb, tot_c / nb))
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  ep {ep:3d} | recon {tot_r/nb:.4f} | supcon {tot_c/nb:.4f}")

    return {
        "encoder_name": encoder_name,
        "encoder_state": {k: v.cpu() for k, v in encoder.state_dict().items()},
        "channel_mu": mu, "channel_sd": sd,
        "n_var": n_var, "seq_len": seq_len,
        "config": {
            "epochs": epochs, "mask_ratio": mask_ratio, "n_blocks": n_blocks,
            "contrastive_weight": contrastive_weight, "recon_weight": recon_weight,
            "temperature": temperature, "proj_dim": proj_dim, "seed": seed,
        },
        "classes": classes,
        "history": history,
    }


def save_checkpoint(ckpt: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    return path


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)
