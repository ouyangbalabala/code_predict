"""End-to-end demo: pull a test-set sample from each phase, route it through
the agent, and print the DEG prediction plus the LLM-generated explanation.

Usage:
    python run_demo.py                  # one sample per phase
    python run_demo.py --phase stable   # only stable
    python run_demo.py --n 3            # 3 samples per phase
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import config
from agent import run_agent
from feature_lookup import load_wide_table, pick_samples, row_to_feature_dict


def fmt_metric(v):
    if v is None or (isinstance(v, float) and (v != v)):
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def run_one(row: pd.Series, *, use_llm: bool = True) -> None:
    actual = float(row["target_DEG_pct"])
    actual_phase = str(row["phase"])
    sample_id = str(row["sample_id"])
    feature_row = row_to_feature_dict(row)

    print()
    print("=" * 78)
    print(f"sample_id     : {sample_id}")
    print(f"sample_time   : {row['sample_time']}")
    print(f"actual phase  : {actual_phase}")
    print(f"actual DEG_pct: {actual:.4f}")
    print("-" * 78)

    user_query = (
        f"装置 ZCP14 在 {row['sample_time']} 取样。"
        " 请用合适的工况模型预测当前 DEG 含量。"
    )
    result = run_agent(
        user_query=user_query,
        feature_row=feature_row,
        use_llm=use_llm,
    )

    if result.get("error"):
        print(f"[ERROR] {result['error']}")
        return

    pred = result["prediction"]
    err = pred - actual
    print(f"selected phase: {result['selected_phase']}  "
          f"(match={'✓' if result['selected_phase'] == actual_phase else '✗'})")
    print(f"phase reason  : {result.get('phase_reasoning')}")
    print(f"model type    : {result.get('model_type')}")
    print(f"predicted DEG : {pred:.4f}   error vs actual = {err:+.4f}")
    if result.get("metrics_test"):
        print(
            "test metrics  : "
            f"rmse={fmt_metric(result['metrics_test'].get('rmse'))}  "
            f"mae={fmt_metric(result['metrics_test'].get('mae'))}  "
            f"mape%={fmt_metric(result['metrics_test'].get('mape_pct'))}"
        )
    print("explanation   :")
    print(_indent(result.get("explanation", ""), "    "))


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line for line in (text or "").splitlines())


def main():
    parser = argparse.ArgumentParser(description="DEG Agent end-to-end demo")
    parser.add_argument(
        "--phase",
        action="append",
        help="Restrict to specific phase(s); default: every phase with samples.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        help="How many samples per phase (taken from the test split).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "validation", "test"],
        help="Which chronological split to draw samples from.",
    )
    parser.add_argument("--sample-id", help="Use one specific sample_id (overrides --phase / --n).")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM calls and use heuristic phase routing + template explanation.",
    )
    args = parser.parse_args()

    if not args.no_llm:
        try:
            config.assert_ready()
        except Exception as exc:
            print(f"[fatal] {exc}", file=sys.stderr)
            sys.exit(2)
    else:
        print("[info] running with --no-llm (heuristic routing, no API calls)")

    wide = load_wide_table()
    if args.sample_id:
        rows = wide[wide["sample_id"] == args.sample_id]
        if rows.empty:
            print(f"sample_id '{args.sample_id}' not found", file=sys.stderr)
            sys.exit(1)
        run_one(rows.iloc[0], use_llm=not args.no_llm)
        return

    phases = args.phase or sorted(wide["phase"].dropna().unique())
    for phase in phases:
        samples = pick_samples(wide, phase=phase, n=args.n, split=args.split)
        if not samples:
            print(f"[warn] no '{args.split}' samples for phase '{phase}'", file=sys.stderr)
            continue
        for row in samples:
            run_one(row, use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
