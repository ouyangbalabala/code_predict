"""Pure-Python end-to-end driver for the DEG closed loop.

Runs the whole simulation without needing the Claude agent layer, so the
closed loop can be tested / demonstrated deterministically:

    python run_simulation.py --reset --ticks 400

It replays ZCP14 lab samples chronologically; for each one it identifies the
工况, predicts (once a model exists), checks the deviation, stores the labelled
sample, and (re)trains per the sample-count policy. Finally it prints a report.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from deg_loop import config, dataio, orchestrator, predictor, sample_store, sim_clock


def main():
    ap = argparse.ArgumentParser(description="DEG closed-loop simulation")
    ap.add_argument("--reset", action="store_true", help="wipe runtime state first")
    ap.add_argument("--ticks", type=int, default=10_000, help="max samples to replay")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.reset:
        import shutil
        if config.RUNTIME.exists():
            shutil.rmtree(config.RUNTIME)
    config.ensure_runtime_dirs()

    process = dataio.load_process()
    st = sim_clock.status()
    print(f"== DEG 闭环仿真 ==")
    print(f"过程数据: {st['process_start']} ~ {st['process_end']}")
    print(f"可回放化验样本: {st['total']}  (早于过程数据被丢弃: {st['dropped_before_process']})")
    print(f"开始按时间顺序模拟取数...\n")

    n = 0
    events = []
    for _ in range(args.ticks):
        res = orchestrator.process_tick(process)
        if res is None:
            break
        n += 1
        events.append(res)
        if args.verbose or res.get("status") == "ok":
            _print_tick(res, args.verbose)

    print(f"\n== 仿真结束, 共处理 {n} 条样本 ==\n")
    _final_report(events)


def _print_tick(res, verbose):
    if res.get("status") != "ok":
        if verbose:
            print(f"  #{res.get('index')}  {res.get('status')}")
        return
    pred = res.get("prediction")
    actual = res.get("actual_DEG_pct")
    drift = res.get("drift") or {}
    train = res.get("train_result") or {}
    parts = [f"#{res['index']:>3}", f"{res['sample_time'][:16]}",
             f"工况={res.get('routed_phase'):<12}"]
    if pred is not None:
        flag = {"normal": "·", "outlier": "!", "model_drift": "⚠", "novel": "★"}.get(
            drift.get("classification"), "?")
        parts.append(f"预测={pred:.3f} 实际={actual:.3f} 残差={actual-pred:+.3f} [{flag}{drift.get('classification')}]")
    else:
        parts.append(f"实际={actual:.3f} (无模型, 收集中)")
    if train.get("trained"):
        parts.append(f"→训练[{train.get('model_type')}/{train.get('family')}"
                     f" n={train.get('n_samples')}"
                     f" rmse={train.get('cv_metrics',{}).get('rmse','-') if train.get('cv_metrics') else '-'}]")
    if res.get("opened_phase"):
        parts.append(f"★新工况={res['opened_phase']}")
    print("  " + "  ".join(parts))


def _final_report(events):
    counts = sample_store.all_counts()
    print("各工况样本量与模型:")
    for ph in sorted(counts):
        if predictor.has_model(ph):
            m = predictor.load_meta(ph)
            cv = m.get("metrics", {}).get("cross_val", {})
            print(f"  {ph:<14} n={counts[ph]:<4} "
                  f"模型={m.get('model',{}).get('type'):<14} "
                  f"族={m.get('model_family'):<14} "
                  f"CV_RMSE={cv.get('rmse', float('nan')):.4f} "
                  f"CV_MAPE%={cv.get('mape_pct', float('nan')):.2f}")
        else:
            print(f"  {ph:<14} n={counts[ph]:<4} (样本不足, 仅基线)")

    # deviation accounting from prediction log
    if config.PREDICTION_LOG.exists():
        rows = [json.loads(l) for l in config.PREDICTION_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows:
            df = pd.DataFrame(rows)
            print(f"\n在线预测统计 (共 {len(df)} 次有模型预测):")
            print(f"  全局 MAE  = {df['residual'].abs().mean():.4f}")
            print(f"  全局 RMSE = {np.sqrt((df['residual']**2).mean()):.4f}")
            print(f"  偏差分类分布:")
            for cls, c in df["classification"].value_counts().items():
                print(f"    {cls:<12} {c}")
            print(f"  触发动作分布:")
            for act, c in df["action"].value_counts().items():
                print(f"    {act:<16} {c}")


if __name__ == "__main__":
    main()
