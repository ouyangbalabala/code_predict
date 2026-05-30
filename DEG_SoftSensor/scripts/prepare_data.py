"""Build and cache the soft-sensor dataset.

Usage:
    python scripts/prepare_data.py                 # stride 60 min (default)
    python scripts/prepare_data.py --stride 30     # denser unlabeled pool
    python scripts/prepare_data.py --no-cache      # just print summary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from softsensor import data as D


def main():
    ap = argparse.ArgumentParser(description="Build/cache DEG soft-sensor dataset")
    ap.add_argument("--stride", type=int, default=60,
                    help="Unlabeled window anchor spacing in minutes (default 60).")
    ap.add_argument("--no-cache", action="store_true", help="Do not write the .npz cache.")
    args = ap.parse_args()

    ds = D.build_dataset(unlabeled_stride_min=args.stride, verbose=True)
    if not args.no_cache:
        p = D.save_dataset(ds, args.stride)
        print(f"\ncached -> {p}")
        # round-trip sanity check
        ds2 = D.load_cached(args.stride)
        assert ds2.seq.shape == ds.seq.shape
        assert ds2.unlabeled_seq.shape == ds.unlabeled_seq.shape
        print("cache round-trip OK")


if __name__ == "__main__":
    main()
