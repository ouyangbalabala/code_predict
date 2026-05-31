"""Robustness appendix — temporal-block CV (RESEARCH_PLAN 6.1).

Re-evaluates the classical baselines under an expanding-window temporal split
(no shuffling) instead of repeated stratified CV, to check the ranking is not
an artifact of random splits / adjacent-sample leakage. Predictions are
out-of-fold (each later block predicted from its past), then scored overall and
per regime.

Usage:
    python scripts/run_temporal_cv.py --stride 15 --splits 5
Writes outputs/temporal_cv/results.{json,csv}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from softsensor import config as C
from softsensor import data as D
from softsensor import evaluate as E
from softsensor import baselines as B
from softsensor import metrics as M
from softsensor import splits as S


def eval_temporal(factory, X, y, regime, sample_time, n_splits):
    oof_idx, oof_pred = [], []
    for k, tr, te in S.temporal_block_cv(sample_time, n_splits=n_splits):
        mdl = factory().fit(X[tr], y[tr])
        pred = mdl.predict(X[te])
        oof_idx.extend(te.tolist()); oof_pred.extend(np.asarray(pred).tolist())
    idx = np.array(oof_idx); pred = np.array(oof_pred)
    yt, rg = y[idx], regime[idx]
    return {
        "overall": M.point_metrics(yt, pred),
        "per_regime": M.per_regime_metrics(yt, pred, rg),
        "n_eval": int(len(idx)),
    }


def main():
    ap = argparse.ArgumentParser(description="Temporal-block CV robustness")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    ds = D.load_cached(args.stride)
    X, y, regime, st = E.prepare_wide(ds)
    print(f"temporal-block CV ({args.splits} expanding folds) on X={X.shape}\n")

    suite = B.all_baselines(include_tabpfn=False)
    results = {}
    for name, factory in suite.items():
        results[name] = eval_temporal(factory, X, y, regime, st, args.splits)

    rows = sorted(results.items(), key=lambda kv: kv[1]["overall"]["rmse"])
    print(f"{'model':14s} {'RMSE':>7s} {'R2':>7s} {'RPD':>6s} {'macroRMSE':>9s}")
    print("-" * 46)
    for name, r in rows:
        o = r["overall"]
        print(f"{name:14s} {o['rmse']:7.4f} {o['r2']:+7.3f} {o['rpd']:6.3f} "
              f"{r['per_regime']['macro_rmse']:9.4f}")

    out_dir = C.OUTPUTS_DIR / "temporal_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "rmse", "r2", "rpd", "macro_rmse", "n_eval"])
        for name, r in rows:
            o = r["overall"]
            w.writerow([name, o["rmse"], o["r2"], o["rpd"],
                        r["per_regime"]["macro_rmse"], r["n_eval"]])
    print(f"\nsaved -> {out_dir/'results.json'}")


if __name__ == "__main__":
    main()
