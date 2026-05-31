"""Train + evaluate RA-SSS and its C1xC2 ablation cells.

--compare runs the 2x2 matrix that isolates the C1 (self-supervision) and
C2 (Condition-FiLM) contributions, all with the C3 heteroscedastic head:

    scratch        + no-film   (= supervised sequence + uncertainty)
    scratch        + film
    ssl-pretrained + no-film
    ssl-pretrained + film       (= full RA-SSS)

Usage:
    # 1) pretrain once (writes outputs/ssl/<...>.pt)
    python scripts/pretrain_ssl.py --encoder transformer --regime rule --epochs 80
    # 2) compare the four cells
    python scripts/run_rasss.py --encoder transformer \
        --ckpt outputs/ssl/transformer_rule_recon+con.pt --compare

Writes outputs/rasss/results.json + a combined comparison table.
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
from softsensor import rasss as RA
from softsensor import ssl as SSL


def _eval_cell(name, ckpt, use_film, ds, n_var, seq_len, desc_dim, kw, freeze=False):
    pre = SSL.load_checkpoint(ckpt) if ckpt else None
    enc_name = pre["encoder_name"] if pre else kw.pop("_enc_default")
    if pre:
        kw.pop("_enc_default", None)
    build = lambda: RA.build_rasss(
        enc_name, n_var, seq_len, desc_dim,
        use_film=use_film, heteroscedastic=kw["heteroscedastic"],
        pretrained=pre, freeze_encoder=freeze)
    eval_kw = {k: v for k, v in kw.items() if not k.startswith("_")}
    t0 = time.time()
    res = RA.evaluate_rasss(build, ds.seq, ds.descriptor, ds.y, ds.regime, **eval_kw)
    o = res["overall"]
    iv = res.get("interval", {})
    print(f"  {name:22s} RMSE={o['rmse']:.4f} R2={o['r2']:+.3f} RPD={o['rpd']:.3f} "
          f"macro={res['per_regime']['macro_rmse']:.4f}"
          + (f" PICP={iv['picp']:.2f} MPIW={iv['mpiw']:.4f}" if iv else "")
          + f"  ({time.time()-t0:.0f}s)")
    return res


def main():
    ap = argparse.ArgumentParser(description="RA-SSS training + C1xC2 ablation")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--encoder", default="transformer")
    ap.add_argument("--ckpt", default="", help="C1 checkpoint for the pretrained arm")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--mc-samples", type=int, default=30)
    ap.add_argument("--point", action="store_true", help="point head (disable C3 heteroscedastic)")
    ap.add_argument("--compare", action="store_true", help="run the 2x2 C1xC2 matrix")
    ap.add_argument("--no-film", action="store_true", help="single run without FiLM")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = D.load_cached(args.stride)
    n_var, seq_len = ds.seq.shape[2], ds.seq.shape[1]
    desc_dim = ds.descriptor.shape[1]
    het = not args.point
    print(f"device={device} seq={ds.seq.shape} desc_dim={desc_dim} "
          f"heteroscedastic={het} mc={args.mc_samples}\n")

    kw = dict(n_splits=args.splits, n_repeats=args.repeats, seed=args.seed,
              device=device, epochs=args.epochs, heteroscedastic=het,
              mc_samples=args.mc_samples, _enc_default=args.encoder)

    results = {}
    if args.compare:
        ck = args.ckpt or None
        results["scratch_nofilm"] = _eval_cell("scratch + no-film", None, False, ds, n_var, seq_len, desc_dim, dict(kw))
        results["scratch_film"]   = _eval_cell("scratch + film",    None, True,  ds, n_var, seq_len, desc_dim, dict(kw))
        if ck:
            results["ssl_nofilm"] = _eval_cell("ssl + no-film",     ck,   False, ds, n_var, seq_len, desc_dim, dict(kw))
            results["rasss_full"] = _eval_cell("RA-SSS (ssl+film)", ck,   True,  ds, n_var, seq_len, desc_dim, dict(kw))
        else:
            print("  [no --ckpt: skipping SSL arms; run pretrain_ssl.py first]")
    else:
        ck = args.ckpt or None
        nm = "rasss" if (ck and not args.no_film) else "seq"
        results[nm] = _eval_cell(nm, ck, not args.no_film, ds, n_var, seq_len, desc_dim, dict(kw))

    out_dir = C.OUTPUTS_DIR / "rasss"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "rmse", "mae", "r2", "rpd", "macro_rmse", "picp", "mpiw"])
        for name, r in results.items():
            o = r["overall"]; iv = r.get("interval", {})
            w.writerow([name, o["rmse"], o["mae"], o["r2"], o["rpd"],
                        r["per_regime"]["macro_rmse"], iv.get("picp", ""), iv.get("mpiw", "")])
    print(f"\nsaved -> {out_dir/'results.json'}")


if __name__ == "__main__":
    main()
