"""C3 — uncertainty / calibration benchmark (RESEARCH_PLAN 4.E / 5.3).

Compares predictive-interval quality of four uncertainty strategies on the same
sequence backbone (scratch transformer; SSL gives no accuracy gain so the
encoder choice is orthogonal here):

    mc_dropout   : point head + MC-Dropout                (epistemic only)
    hetero       : heteroscedastic head                   (aleatoric only)
    hetero_mc    : heteroscedastic head + MC-Dropout      (aleatoric + epistemic)
    ensemble     : deep ensemble of heteroscedastic heads (aleatoric + ensemble epistemic)

Metrics: RMSE + PICP/MPIW/NLL/CRPS at 95% nominal. Well-calibrated = PICP near
0.95 with the smallest MPIW. Classical GPR / BayesianRidge intervals are pulled
from outputs/baselines/results.json as references if present.

Usage:
    python scripts/run_uncertainty.py --encoder transformer --repeats 5 --epochs 200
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

import torch

from softsensor import config as C
from softsensor import data as D
from softsensor import rasss as RA


def main():
    ap = argparse.ArgumentParser(description="C3 uncertainty/calibration benchmark")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--encoder", default="transformer")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--mc-samples", type=int, default=30)
    ap.add_argument("--ensemble", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = D.load_cached(args.stride)
    n_var, seq_len = ds.seq.shape[2], ds.seq.shape[1]
    desc_dim = ds.descriptor.shape[1]
    enc = args.encoder
    print(f"device={device} encoder={enc}  nominal coverage=0.95\n")

    common = dict(n_splits=args.splits, n_repeats=args.repeats, seed=args.seed,
                  device=device, epochs=args.epochs, use_film=False)

    def build(het):
        return lambda: RA.build_rasss(enc, n_var, seq_len, desc_dim,
                                      use_film=False, heteroscedastic=het, pretrained=None)

    methods = {
        "mc_dropout": dict(heteroscedastic=False, mc_samples=args.mc_samples, n_ensemble=1),
        "hetero":     dict(heteroscedastic=True,  mc_samples=0,               n_ensemble=1),
        "hetero_mc":  dict(heteroscedastic=True,  mc_samples=args.mc_samples, n_ensemble=1),
        "ensemble":   dict(heteroscedastic=True,  mc_samples=0,               n_ensemble=args.ensemble),
    }

    results = {}
    print(f"{'method':12s} {'RMSE':>7s} {'PICP':>6s} {'MPIW':>7s} {'NLL':>8s} {'CRPS':>7s}")
    print("-" * 52)
    for name, cfg in methods.items():
        t0 = time.time()
        res = RA.evaluate_rasss(build(cfg["heteroscedastic"]), ds.seq, ds.descriptor,
                                ds.y, ds.regime, mc_samples=cfg["mc_samples"],
                                heteroscedastic=cfg["heteroscedastic"],
                                n_ensemble=cfg["n_ensemble"], **common)
        results[name] = res
        o, iv = res["overall"], res.get("interval", {})
        print(f"{name:12s} {o['rmse']:7.4f} {iv.get('picp', float('nan')):6.2f} "
              f"{iv.get('mpiw', float('nan')):7.4f} {iv.get('nll', float('nan')):8.3f} "
              f"{iv.get('crps', float('nan')):7.4f}  ({time.time()-t0:.0f}s)")

    # classical references
    cls = C.OUTPUTS_DIR / "baselines" / "results.json"
    if cls.exists():
        with cls.open() as f:
            cj = json.load(f)
        print("\nclassical references (from baselines):")
        for m in ("gpr", "bayes_ridge"):
            iv = cj.get(m, {}).get("interval")
            if iv:
                print(f"  {m:12s} PICP={iv['picp']:.2f} MPIW={iv['mpiw']:.4f} "
                      f"NLL={iv['nll']:.3f} CRPS={iv['crps']:.4f}")

    out_dir = C.OUTPUTS_DIR / "uncertainty"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "rmse", "picp", "mpiw", "nll", "crps"])
        for name, r in results.items():
            o, iv = r["overall"], r.get("interval", {})
            w.writerow([name, o["rmse"], iv.get("picp", ""), iv.get("mpiw", ""),
                        iv.get("nll", ""), iv.get("crps", "")])
    print(f"\nsaved -> {out_dir/'results.json'}")


if __name__ == "__main__":
    main()
