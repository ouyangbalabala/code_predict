"""Path-B analysis: paper figures + Wilcoxon significance from saved results.

Reads outputs/{baselines,seq_baselines,uncertainty,label_efficiency}/results.json
and the cached dataset, and produces:

  outputs/figures/fig1_baseline_rmse.png   - RMSE (+fold 95% CI) of all methods,
                                             with the mean-baseline and noise-floor band.
  outputs/figures/fig2_label_efficiency.png- scratch vs RA-SSS RMSE over label budgets.
  outputs/figures/fig3_calibration.png     - PICP (vs 95% nominal) and MPIW per method.
  outputs/figures/fig4_target_scatter.png  - target quantization (10 levels) + OOF
                                             predicted-vs-true scatter for the best model.
  outputs/analysis/significance.csv        - Wilcoxon signed-rank (paired OOF |error|),
                                             best method vs every other.

Significance uses out-of-fold averaged predictions aligned per sample, so all
methods are compared on identical samples (RESEARCH_PLAN 5.4).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from softsensor import config as C
from softsensor import data as D
from softsensor import stats as ST

FIG = C.OUTPUTS_DIR / "figures"
ANA = C.OUTPUTS_DIR / "analysis"


def _load(path):
    p = C.OUTPUTS_DIR / path
    return json.load(p.open()) if p.exists() else {}


def oof_vector(method_res, n):
    """Per-sample OOF prediction vector (NaN where absent)."""
    v = np.full(n, np.nan)
    for i, idx in enumerate(method_res["_oof_idx"]):
        v[int(idx)] = method_res["_oof_pred"][i]
    return v


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ANA.mkdir(parents=True, exist_ok=True)
    ds = D.load_cached(15)
    y = np.asarray(ds.y, float)
    n = len(y)
    ystd = float(y.std(ddof=1))

    base = _load("baselines/results.json")
    seqs = _load("seq_baselines/results.json")
    unc = _load("uncertainty/results.json")
    le = _load("label_efficiency/results.json")

    # ---- combine classical + sequence for the main comparison ----
    methods = {}
    for k, v in base.items():
        methods[k] = ("classical", v)
    for k, v in seqs.items():
        methods[f"seq_{k}"] = ("sequence", v)

    # ===== Fig 1: RMSE comparison =====
    rows = []
    for name, (kind, r) in methods.items():
        mean, lo, hi = r["fold_rmse_mean_ci"]   # mean fold RMSE +/- 95% CI (rigorous report)
        rows.append((name, kind, mean, lo, hi))
    rows.sort(key=lambda x: x[2], reverse=True)
    names = [r[0] for r in rows]
    rmse = np.array([r[2] for r in rows])
    lo = np.clip(np.array([r[3] for r in rows]), 0, None)
    hi = np.array([r[4] for r in rows])
    lo = np.minimum(lo, rmse); hi = np.maximum(hi, rmse)   # guard CI brackets the mean
    colors = ["#4C72B0" if r[1] == "classical" else "#DD8452" for r in rows]
    fig, ax = plt.subplots(figsize=(8, 6))
    yp = np.arange(len(names))
    ax.barh(yp, rmse, color=colors, alpha=0.85,
            xerr=[rmse - lo, hi - rmse], error_kw=dict(ecolor="0.3", lw=1))
    mean_rmse = base.get("mean", {}).get("overall", {}).get("rmse")
    if mean_rmse:
        ax.axvline(mean_rmse, color="crimson", ls="--", lw=1.3, label=f"mean baseline ({mean_rmse:.4f})")
    ax.axvspan(0.006, 0.013, color="green", alpha=0.08, label="est. noise floor (0.006-0.013)")
    ax.set_yticks(yp); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("RMSE (DEG %)  — 5x5 CV, error bar = 95% CI over folds")
    ax.set_title("DEG soft-sensor: all methods plateau near the predictability ceiling")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(left=0.0); plt.tight_layout()
    fig.savefig(FIG / "fig1_baseline_rmse.png", dpi=140); plt.close(fig)

    # ===== Fig 2: label efficiency =====
    if le:
        budgets = sorted(int(b) for b in le)
        sc = [le[str(b)]["scratch"]["overall"]["rmse"] for b in budgets]
        ra = [le[str(b)]["rasss"]["overall"]["rmse"] for b in budgets]
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.plot(budgets, sc, "o-", label="scratch (supervised seq)", color="#4C72B0")
        ax.plot(budgets, ra, "s-", label="RA-SSS (C1 SSL + C2 FiLM)", color="#DD8452")
        ax.set_xlabel("labeled training budget"); ax.set_ylabel("RMSE (DEG %)")
        ax.set_title("Label-efficiency: SSL gives no consistent gain")
        ax.legend(fontsize=9); ax.grid(alpha=0.3); plt.tight_layout()
        fig.savefig(FIG / "fig2_label_efficiency.png", dpi=140); plt.close(fig)

    # ===== Fig 3: calibration =====
    cal = {}
    for m in ("gpr", "bayes_ridge"):
        if m in base and "interval" in base[m]:
            cal[m] = base[m]["interval"]
    for m, r in unc.items():
        if "interval" in r:
            cal[m] = r["interval"]
    if cal:
        cnames = list(cal.keys())
        picp = [cal[m]["picp"] for m in cnames]
        mpiw = [cal[m]["mpiw"] for m in cnames]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].bar(cnames, picp, color="#55A868", alpha=0.85)
        axes[0].axhline(0.95, color="crimson", ls="--", label="nominal 0.95")
        axes[0].set_ylabel("PICP"); axes[0].set_title("Interval coverage (closer to 0.95 = better)")
        axes[0].legend(fontsize=8); axes[0].tick_params(axis="x", rotation=30)
        axes[1].bar(cnames, mpiw, color="#8172B3", alpha=0.85)
        axes[1].set_ylabel("MPIW"); axes[1].set_title("Interval width (narrower = sharper)")
        axes[1].tick_params(axis="x", rotation=30)
        plt.tight_layout(); fig.savefig(FIG / "fig3_calibration.png", dpi=140); plt.close(fig)

    # ===== Fig 4: target quantization + best-model scatter =====
    best_name, best = min(methods.items(), key=lambda kv: kv[1][1]["overall"]["rmse"])
    pred = oof_vector(best[1], n)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].hist(y, bins=np.arange(1.265, 1.375, 0.01), color="#4C72B0", alpha=0.85, edgecolor="w")
    axes[0].set_xlabel("DEG (%)"); axes[0].set_ylabel("count")
    axes[0].set_title(f"Target is quantized to 0.01 ({len(np.unique(y))} distinct levels)")
    rng = np.random.default_rng(0)
    jit = y + rng.uniform(-0.003, 0.003, size=n)
    axes[1].scatter(jit, pred, s=14, alpha=0.5, color="#DD8452")
    lim = [y.min() - 0.01, y.max() + 0.01]
    axes[1].plot(lim, lim, "k--", lw=1)
    axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].set_xlabel("true DEG (jittered)"); axes[1].set_ylabel("OOF prediction")
    axes[1].set_title(f"Best model = {best_name} (RMSE {best[1]['overall']['rmse']:.4f})")
    plt.tight_layout(); fig.savefig(FIG / "fig4_target_scatter.png", dpi=140); plt.close(fig)

    # ===== Fig 5: stratified vs temporal CV (skill collapse) =====
    tmp = _load("temporal_cv/results.json")
    if tmp:
        common = [m for m in ("svr", "gpr", "rf", "xgboost", "knn_7", "mean")
                  if m in base and m in tmp]
        strat = [base[m]["overall"]["r2"] for m in common]
        temp = [tmp[m]["overall"]["r2"] for m in common]
        x = np.arange(len(common)); wd = 0.38
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        ax.bar(x - wd / 2, strat, wd, label="stratified random CV", color="#4C72B0")
        ax.bar(x + wd / 2, temp, wd, label="temporal-block CV (deployment-realistic)", color="#C44E52")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(common)
        ax.set_ylabel("R²"); ax.legend(fontsize=8)
        ax.set_title("Skill vanishes under temporal extrapolation (R²<0: worse than the mean)")
        plt.tight_layout(); fig.savefig(FIG / "fig5_cv_collapse.png", dpi=140); plt.close(fig)

    # ===== Wilcoxon significance (paired OOF |error|) =====
    err = {}
    for name, (kind, r) in methods.items():
        p = oof_vector(r, n)
        err[name] = np.abs(p - y)
    best_err_name = min(err, key=lambda k: np.nanmean(err[k]))
    a = err[best_err_name]
    sig_rows = []
    for name in names:
        if name == best_err_name:
            continue
        mask = ~np.isnan(a) & ~np.isnan(err[name])
        W, pval = ST.wilcoxon_signed_rank(a[mask], err[name][mask])
        sig_rows.append((name, float(np.nanmean(err[name])), W, pval))
    sig_rows.sort(key=lambda x: x[1])
    with (ANA / "significance.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"best={best_err_name}", "MAE", "wilcoxon_W", "p_value", "sig(p<0.05)"])
        for nm, mae, W, pv in sig_rows:
            w.writerow([nm, f"{mae:.5f}", f"{W:.1f}", f"{pv:.4f}", "yes" if pv < 0.05 else "no"])

    print(f"best by MAE: {best_err_name} (MAE={np.nanmean(a):.5f})")
    print("Wilcoxon vs best (paired OOF |error|):")
    print(f"  {'method':16s} {'MAE':>8s} {'p_value':>9s}  sig")
    for nm, mae, W, pv in sig_rows:
        print(f"  {nm:16s} {mae:8.5f} {pv:9.4f}  {'*' if pv < 0.05 else ''}")
    # ===== per-regime table (high_stable vs reduced_rate) =====
    regs = ["high_stable", "reduced_rate"]
    with (ANA / "per_regime.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "kind"] + [f"{r}_rmse" for r in regs]
                   + [f"{r}_rpd" for r in regs] + ["macro_rmse"])
        prows = []
        for name, (kind, r) in methods.items():
            byr = r["per_regime"]["by_regime"]
            rm = [byr.get(g, {}).get("rmse", float("nan")) for g in regs]
            rp = [byr.get(g, {}).get("rpd", float("nan")) for g in regs]
            prows.append((name, kind, rm, rp, r["per_regime"]["macro_rmse"]))
        prows.sort(key=lambda x: x[4])
        for name, kind, rm, rp, mac in prows:
            w.writerow([name, kind] + [f"{v:.4f}" for v in rm]
                       + [f"{v:.3f}" for v in rp] + [f"{mac:.4f}"])
    print("\nper-regime (sorted by macroRMSE):")
    print(f"  {'model':16s} {'high_RMSE':>9s} {'red_RMSE':>9s} {'high_RPD':>8s} {'red_RPD':>8s} {'macro':>7s}")
    for name, kind, rm, rp, mac in prows[:8]:
        print(f"  {name:16s} {rm[0]:9.4f} {rm[1]:9.4f} {rp[0]:8.3f} {rp[1]:8.3f} {mac:7.4f}")

    print(f"\nfigures -> {FIG}/\nsignificance -> {ANA/'significance.csv'}"
          f"\nper-regime -> {ANA/'per_regime.csv'}")


if __name__ == "__main__":
    main()
