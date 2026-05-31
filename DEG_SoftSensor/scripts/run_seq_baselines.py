"""Run the supervised sequence baselines (LSTM / GRU / TCN / Transformer / MLP).

Usage:
    python scripts/run_seq_baselines.py                  # all encoders, 5x5 CV
    python scripts/run_seq_baselines.py --models tcn transformer
    python scripts/run_seq_baselines.py --repeats 2 --epochs 120   # quick

Writes:
    outputs/seq_baselines/results.json
    outputs/seq_baselines/results.csv
Also reloads outputs/baselines/results.csv (if present) to print one combined,
RMSE-sorted comparison table (classical + sequence).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from softsensor import config as C
from softsensor import data as D
from softsensor import seq_trainer as T
from softsensor.seq_models import RegressionNet, build_encoder, SEQ_ENCODERS


def main():
    ap = argparse.ArgumentParser(description="Run supervised sequence baselines")
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--models", nargs="+", default=SEQ_ENCODERS,
                    choices=SEQ_ENCODERS)
    ap.add_argument("--heteroscedastic", action="store_true",
                    help="Use the mean+log-var head (uncertainty, C3).")
    ap.add_argument("--mc-samples", type=int, default=0,
                    help="MC-Dropout samples for predictive std (0 = off).")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = D.load_cached(args.stride)
    seq, y, regime = ds.seq, ds.y, ds.regime
    n_var, seq_len = seq.shape[2], seq.shape[1]
    print(f"device={device}  seq={seq.shape}  "
          f"regimes={dict(zip(*np.unique(regime, return_counts=True)))}")
    print(f"y: mean={y.mean():.4f} std={y.std(ddof=1):.4f}\n")

    kw = dict(n_splits=args.splits, n_repeats=args.repeats, seed=args.seed,
              device=device, epochs=args.epochs,
              heteroscedastic=args.heteroscedastic, mc_samples=args.mc_samples)

    results = {}
    for name in args.models:
        t0 = time.time()
        build_net = (lambda nm=name: RegressionNet(
            build_encoder(nm, n_var, seq_len),
            heteroscedastic=args.heteroscedastic))
        results[name] = T.evaluate_seq_model(build_net, seq, y, regime, **kw)
        o = results[name]["overall"]
        print(f"  {name:12s} RMSE={o['rmse']:.4f}  R2={o['r2']:+.3f}  "
              f"RPD={o['rpd']:.3f}  ({time.time()-t0:.0f}s)")

    out_dir = C.OUTPUTS_DIR / "seq_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "rmse", "mae", "r2", "rpd", "mape_pct", "macro_rmse"])
        for name, r in results.items():
            o = r["overall"]
            w.writerow([name, o["rmse"], o["mae"], o["r2"], o["rpd"],
                        o["mape_pct"], r["per_regime"]["macro_rmse"]])

    # ----- combined table (classical + sequence) -----
    rows = []
    cls_csv = C.OUTPUTS_DIR / "baselines" / "results.csv"
    if cls_csv.exists():
        with cls_csv.open() as f:
            for d in csv.DictReader(f):
                rows.append((d["model"], float(d["rmse"]), float(d["mae"]),
                             float(d["r2"]), float(d["rpd"]), float(d["mape_pct"]),
                             float(d["macro_rmse"]), "classical"))
    for name, r in results.items():
        o = r["overall"]
        rows.append((name, o["rmse"], o["mae"], o["r2"], o["rpd"], o["mape_pct"],
                     r["per_regime"]["macro_rmse"], "sequence"))
    rows.sort(key=lambda x: x[1])
    head = (f"{'model':16s} {'kind':9s} {'RMSE':>7s} {'MAE':>7s} {'R2':>7s} "
            f"{'RPD':>6s} {'MAPE%':>6s} {'macroRMSE':>9s}")
    print("\n=== combined (sorted by RMSE) ===")
    print(head)
    print("-" * len(head))
    for n, rmse, mae, r2, rpd, mape, mac, kind in rows:
        print(f"{n:16s} {kind:9s} {rmse:7.4f} {mae:7.4f} {r2:+7.3f} "
              f"{rpd:6.3f} {mape:6.3f} {mac:9.4f}")
    print(f"\nsaved -> {out_dir/'results.json'}\n        {out_dir/'results.csv'}")


if __name__ == "__main__":
    main()
