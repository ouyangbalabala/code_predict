"""Ablation F — label-efficiency curve (RESEARCH_PLAN 4.F).

Tests the central SSL hypothesis: the fewer the labels, the larger the relative
gain from C1 self-supervision. For each label budget, evaluate (under identical
repeated-stratified CV with full test folds, training pool capped to the budget):

    scratch  (supervised sequence, no SSL)
    RA-SSS   (C1 SSL-pretrained encoder + C2 FiLM)

Usage:
    python scripts/run_label_efficiency.py --encoder transformer \
        --ckpt outputs/ssl/transformer_rule_recon+con.pt \
        --budgets 20 40 80 135

Writes outputs/label_efficiency/results.{json,csv} and prints a curve table.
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
from softsensor import ssl as SSL


def main():
    ap = argparse.ArgumentParser(description="Label-efficiency curve (ablation F)")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--encoder", default="transformer")
    ap.add_argument("--ckpt", required=True, help="C1 checkpoint for RA-SSS arm")
    ap.add_argument("--budgets", type=int, nargs="+", default=[20, 40, 80, 135])
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = D.load_cached(args.stride)
    n_var, seq_len = ds.seq.shape[2], ds.seq.shape[1]
    desc_dim = ds.descriptor.shape[1]
    pre = SSL.load_checkpoint(args.ckpt)
    enc = pre["encoder_name"]
    print(f"device={device} encoder={enc} budgets={args.budgets}\n")

    base_kw = dict(n_splits=args.splits, n_repeats=args.repeats, seed=args.seed,
                   device=device, epochs=args.epochs, heteroscedastic=False,
                   mc_samples=0)

    def run(use_film, pretrained, budget):
        build = lambda: RA.build_rasss(enc, n_var, seq_len, desc_dim,
                                       use_film=use_film, heteroscedastic=False,
                                       pretrained=pretrained)
        return RA.evaluate_rasss(build, ds.seq, ds.descriptor, ds.y, ds.regime,
                                 train_budget=budget, **base_kw)

    results = {}
    print(f"{'budget':>7s} {'scratch_RMSE':>13s} {'RA-SSS_RMSE':>12s} "
          f"{'scratch_RPD':>12s} {'RA-SSS_RPD':>11s} {'rel.gain%':>10s}")
    for b in args.budgets:
        t0 = time.time()
        r_sc = run(False, None, b)
        r_ra = run(True, pre, b)
        results[str(b)] = {"scratch": r_sc, "rasss": r_ra}
        s, a = r_sc["overall"], r_ra["overall"]
        gain = 100.0 * (s["rmse"] - a["rmse"]) / s["rmse"]
        print(f"{b:7d} {s['rmse']:13.4f} {a['rmse']:12.4f} "
              f"{s['rpd']:12.3f} {a['rpd']:11.3f} {gain:+10.2f}  ({time.time()-t0:.0f}s)")

    out_dir = C.OUTPUTS_DIR / "label_efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["budget", "scratch_rmse", "rasss_rmse", "scratch_rpd",
                    "rasss_rpd", "scratch_macro", "rasss_macro", "rel_gain_pct"])
        for b in args.budgets:
            s = results[str(b)]["scratch"]; a = results[str(b)]["rasss"]
            so, ao = s["overall"], a["overall"]
            gain = 100.0 * (so["rmse"] - ao["rmse"]) / so["rmse"]
            w.writerow([b, so["rmse"], ao["rmse"], so["rpd"], ao["rpd"],
                        s["per_regime"]["macro_rmse"], a["per_regime"]["macro_rmse"], gain])
    print(f"\nsaved -> {out_dir/'results.json'}")


if __name__ == "__main__":
    main()
