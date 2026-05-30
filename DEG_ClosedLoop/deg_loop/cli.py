"""Unified CLI for the DEG closed loop.

Every deterministic operation a Claude subagent or hook needs is exposed here
as a subcommand that prints a single JSON object to stdout, so agents can parse
results reliably.

Examples
--------
    python -m deg_loop.cli status
    python -m deg_loop.cli peek-next
    python -m deg_loop.cli tick                 # advance one sample, full loop
    python -m deg_loop.cli run --ticks 50       # advance many
    python -m deg_loop.cli identify --index 0   # just classify a sample
    python -m deg_loop.cli train --phase stable
    python -m deg_loop.cli predict --phase stable --index 12
    python -m deg_loop.cli sample-counts
    python -m deg_loop.cli phases
    python -m deg_loop.cli drift-report --phase stable
    python -m deg_loop.cli reset
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="deg_loop", description="DEG closed-loop CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="simulation cursor + coverage")
    sub.add_parser("peek-next", help="show next sample without advancing")
    sub.add_parser("tick", help="advance one sample through the full loop")
    p_run = sub.add_parser("run", help="advance many ticks")
    p_run.add_argument("--ticks", type=int, default=50)
    p_run.add_argument("--quiet", action="store_true")

    p_id = sub.add_parser("identify", help="classify a sample's 工况")
    p_id.add_argument("--index", type=int, required=True)

    p_tr = sub.add_parser("train", help="train/refresh a phase model")
    p_tr.add_argument("--phase", required=True)

    p_pr = sub.add_parser("predict", help="predict DEG for a sample with a phase model")
    p_pr.add_argument("--phase", required=True)
    p_pr.add_argument("--index", type=int, required=True)

    sub.add_parser("sample-counts", help="samples per phase")
    sub.add_parser("phases", help="phase definitions (envelopes)")

    p_dr = sub.add_parser("drift-report", help="rolling residual summary for a phase")
    p_dr.add_argument("--phase", required=True)

    sub.add_parser("summary", help="overall closed-loop summary")
    sub.add_parser("reset", help="reset simulation cursor (keeps trained models)")
    sub.add_parser("reset-all", help="wipe ALL runtime state")

    args = parser.parse_args(argv)

    # lazy imports so `--help` is instant and missing deps surface per-command
    from . import (config, drift, features, orchestrator, phase_rules,
                   predictor, sample_store, sim_clock)

    if args.cmd == "status":
        _print(sim_clock.status())

    elif args.cmd == "peek-next":
        st = sim_clock.status()
        payload = sim_clock.peek(st["cursor"])
        if payload is None:
            _print({"done": True})
        else:
            _print({"index": payload["index"], "sample_id": payload["sample_id"],
                    "sample_time": str(payload["sample_time"]),
                    "actual_DEG_pct": payload["actual_DEG_pct"],
                    "process_window_rows": len(payload["process_window"])})

    elif args.cmd == "tick":
        res = orchestrator.process_tick()
        _print(res if res is not None else {"done": True})

    elif args.cmd == "run":
        from . import dataio
        process = dataio.load_process()
        done = 0
        last = None
        for _ in range(args.ticks):
            res = orchestrator.process_tick(process)
            if res is None:
                break
            done += 1
            last = res
            if not args.quiet:
                print(json.dumps({
                    "i": res.get("index"), "phase": res.get("routed_phase"),
                    "pred": round(res["prediction"], 4) if res.get("prediction") is not None else None,
                    "actual": res.get("actual_DEG_pct"),
                    "cls": res.get("drift", {}).get("classification") if res.get("drift") else None,
                    "train": res.get("train_result", {}).get("model_type") if res.get("train_result") else None,
                }, ensure_ascii=False))
        _print({"advanced": done, "last_status": last.get("status") if last else None,
                "sample_counts": sample_store.all_counts()})

    elif args.cmd == "identify":
        from . import dataio
        payload = sim_clock.peek(args.index)
        if payload is None:
            _print({"error": "index out of range"}); return 1
        feat = features.build_feature_row(payload["sample_time"], payload["process_window"])
        _print(phase_rules.identify(feat))

    elif args.cmd == "train":
        from . import trainer
        _print(trainer.train_phase(args.phase))

    elif args.cmd == "predict":
        payload = sim_clock.peek(args.index)
        if payload is None:
            _print({"error": "index out of range"}); return 1
        if not predictor.has_model(args.phase):
            _print({"error": f"no model for phase {args.phase}"}); return 1
        feat = features.build_feature_row(payload["sample_time"], payload["process_window"])
        out = predictor.predict(args.phase, feat)
        out["actual_DEG_pct"] = payload["actual_DEG_pct"]
        out["residual"] = payload["actual_DEG_pct"] - out["prediction"]
        _print(out)

    elif args.cmd == "sample-counts":
        _print(sample_store.all_counts())

    elif args.cmd == "phases":
        _print(phase_rules.load_definitions())

    elif args.cmd == "drift-report":
        recent = drift.recent_residuals(args.phase, config.DRIFT["rolling_window"])
        meta = predictor.load_meta(args.phase) if predictor.has_model(args.phase) else {}
        _print({
            "phase": args.phase,
            "recent_abs_residuals": recent,
            "rolling_mae": (sum(recent) / len(recent)) if recent else None,
            "hist_cv_rmse": meta.get("metrics", {}).get("cross_val", {}).get("rmse"),
            "n_samples": sample_store.count(args.phase),
        })

    elif args.cmd == "summary":
        _print(_overall_summary())

    elif args.cmd == "reset":
        sim_clock.reset()
        _print({"reset": "cursor"})

    elif args.cmd == "reset-all":
        import shutil
        if config.RUNTIME.exists():
            shutil.rmtree(config.RUNTIME)
        config.ensure_runtime_dirs()
        _print({"reset": "all runtime state"})

    return 0


def _overall_summary() -> dict:
    from . import config, predictor, sample_store, sim_clock
    counts = sample_store.all_counts()
    phases = {}
    for ph in counts:
        if predictor.has_model(ph):
            meta = predictor.load_meta(ph)
            phases[ph] = {
                "n_samples": counts[ph],
                "model_type": meta.get("model", {}).get("type"),
                "model_family": meta.get("model_family"),
                "cv_rmse": meta.get("metrics", {}).get("cross_val", {}).get("rmse"),
                "cv_mape_pct": meta.get("metrics", {}).get("cross_val", {}).get("mape_pct"),
            }
        else:
            phases[ph] = {"n_samples": counts[ph], "model_type": None}
    return {"sim": sim_clock.status(), "phases": phases}


if __name__ == "__main__":
    sys.exit(main())
