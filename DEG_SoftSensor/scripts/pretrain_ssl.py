"""Pretrain the C1 self-supervised encoder on the unlabeled window pool.

Usage:
    python scripts/pretrain_ssl.py --encoder transformer --regime rule
    python scripts/pretrain_ssl.py --encoder tcn --regime cluster --epochs 100

Writes a checkpoint to outputs/ssl/<encoder>_<regime>_<task>.pt
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from softsensor import config as C
from softsensor import data as D
from softsensor import regimes as R
from softsensor import ssl as SSL


def main():
    ap = argparse.ArgumentParser(description="C1 self-supervised pretraining")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--encoder", default="transformer",
                    choices=["lstm", "gru", "tcn", "transformer"])
    ap.add_argument("--regime", default="rule", choices=["rule", "cluster"])
    ap.add_argument("--k", type=int, default=2, help="clusters if --regime cluster")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--mask-ratio", type=float, default=0.4)
    ap.add_argument("--contrastive-weight", type=float, default=1.0)
    ap.add_argument("--recon-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ds = D.load_cached(args.stride)
    _, unl_regime = R.assign_regimes(ds, strategy=args.regime, k=args.k, seed=args.seed)
    print(f"unlabeled={ds.unlabeled_seq.shape}  regime={args.regime}  "
          f"dist={dict(zip(*np.unique(unl_regime, return_counts=True)))}")

    # task name reflects which objectives are active (for ablation B)
    task = []
    if args.recon_weight > 0: task.append("recon")
    if args.contrastive_weight > 0: task.append("con")
    task_name = "+".join(task) if task else "none"

    t0 = time.time()
    ckpt = SSL.pretrain(
        ds.unlabeled_seq, unl_regime,
        encoder_name=args.encoder, epochs=args.epochs, batch_size=args.batch_size,
        mask_ratio=args.mask_ratio, contrastive_weight=args.contrastive_weight,
        recon_weight=args.recon_weight, seed=args.seed,
    )
    ckpt["regime_strategy"] = args.regime
    tag = f"_{args.tag}" if args.tag else ""
    out = C.OUTPUTS_DIR / "ssl" / f"{args.encoder}_{args.regime}_{task_name}{tag}.pt"
    SSL.save_checkpoint(ckpt, out)
    print(f"\npretrained in {time.time()-t0:.0f}s  ->  {out}")


if __name__ == "__main__":
    main()
