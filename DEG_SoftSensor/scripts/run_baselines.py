"""Run the classical baseline suite through the evaluation harness.

Usage:
    python scripts/run_baselines.py                 # uses cached stride-60 dataset
    python scripts/run_baselines.py --stride 30
    python scripts/run_baselines.py --repeats 10

Writes:
    outputs/baselines/results.json   (full per-model results)
    outputs/baselines/results.csv    (flat comparison table)
"""

from __future__ import annotations

import argparse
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
from softsensor.baselines import PerRegimeWrapper, RidgeNP


def main():
    ap = argparse.ArgumentParser(description="Run classical DEG soft-sensor baselines")
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sklearn", action="store_true",
                    help="Include scikit-learn baselines (RF/GPR/BayesianRidge/SVR).")
    ap.add_argument("--tabpfn", action="store_true",
                    help="Also include the TabPFN baseline (needs the tabpfn package).")
    args = ap.parse_args()

    ds = D.load_cached(args.stride)
    X, y, regime, _ = E.prepare_wide(ds)
    print(f"labeled (full-seq): X={X.shape}  "
          f"regimes={dict(zip(*np.unique(regime, return_counts=True)))}")
    print(f"y: mean={y.mean():.4f} std={y.std(ddof=1):.4f}  "
          f"(RPD>1 means beating the mean)\n")

    kw = dict(n_splits=args.splits, n_repeats=args.repeats, seed=args.seed)
    if args.sklearn or args.tabpfn:
        suite = B.all_baselines(include_tabpfn=args.tabpfn)
    else:
        suite = B.default_baselines()
    results = E.run_suite(ds, suite, **kw)

    # ablation D preview: per-regime hard-routed Ridge vs single Ridge
    results["ridge_per_regime"] = E.evaluate_model(
        lambda: PerRegimeWrapper(lambda: RidgeNP(alpha=10.0)),
        X, y, regime, per_regime_model=True, **kw,
    )

    table = E.results_table(results)
    print(table)

    out_dir = C.OUTPUTS_DIR / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    # JSON (strip large private arrays for readability but keep oof)
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    # CSV
    import csv
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "rmse", "fold_rmse_ci_lo", "fold_rmse_ci_hi",
                    "mae", "r2", "rpd", "mape_pct", "macro_rmse"])
        for name, r in results.items():
            o = r["overall"]; _, lo, hi = r["fold_rmse_mean_ci"]
            w.writerow([name, o["rmse"], lo, hi, o["mae"], o["r2"], o["rpd"],
                        o["mape_pct"], r["per_regime"]["macro_rmse"]])
    print(f"\nsaved -> {out_dir/'results.json'}\n        {out_dir/'results.csv'}")


if __name__ == "__main__":
    main()
