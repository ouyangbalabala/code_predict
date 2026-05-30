"""Cross-validation splitters for small-sample, multi-regime soft sensing.

Two protocols (RESEARCH_PLAN.md section 6):
  - repeated_stratified_cv : 5x5 repeated CV stratified by operating regime (main).
  - temporal_block_cv      : contiguous time blocks, no shuffling (robustness appendix).

A "fold" yields integer index arrays (train_idx, test_idx) into the labeled arrays.
Unlabeled-window leakage is already handled at dataset-build time (data.build_dataset
skips unlabeled anchors overlapping any labeled window), so SSL can safely use all
unlabeled windows for every fold.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np


def repeated_stratified_cv(
    regime: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 0,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (repeat, fold, train_idx, test_idx) stratified by regime.

    Pure-numpy stratification so we do not hard-depend on scikit-learn here.
    Each regime's samples are shuffled then partitioned into n_splits folds;
    fold k across regimes is concatenated to form the test set.
    """
    regime = np.asarray(regime, dtype=object)
    n = len(regime)
    classes = sorted(set(regime.tolist()))
    rng_master = np.random.default_rng(seed)

    for rep in range(n_repeats):
        rep_seed = int(rng_master.integers(0, 2**31 - 1))
        rng = np.random.default_rng(rep_seed)
        # per-class fold assignment
        fold_id = np.full(n, -1, dtype=int)
        for cls in classes:
            idx = np.where(regime == cls)[0]
            rng.shuffle(idx)
            fold_id[idx] = np.arange(len(idx)) % n_splits
        for k in range(n_splits):
            test_idx = np.where(fold_id == k)[0]
            train_idx = np.where(fold_id != k)[0]
            if len(test_idx) == 0 or len(train_idx) == 0:
                continue
            yield rep, k, train_idx, test_idx


def temporal_block_cv(
    sample_time: np.ndarray,
    n_splits: int = 5,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold, train_idx, test_idx) using contiguous time blocks.

    Expanding-window style: block k is the test set, everything before it trains.
    Avoids temporal leakage between adjacent samples.
    """
    order = np.argsort(np.asarray(sample_time))
    n = len(order)
    bounds = np.linspace(0, n, n_splits + 1, dtype=int)
    for k in range(1, n_splits + 1):
        test_pos = order[bounds[k - 1]:bounds[k]]
        train_pos = order[: bounds[k - 1]]
        if len(train_pos) == 0 or len(test_pos) == 0:
            continue
        yield k, train_pos, test_pos


def subsample_labels(
    y: np.ndarray,
    regime: np.ndarray,
    budget: int,
    seed: int = 0,
) -> np.ndarray:
    """Return indices of a stratified label budget (for label-efficiency curves).

    Used by ablation F (RESEARCH_PLAN 4.F): cap total labels to `budget`,
    keeping regime proportions.
    """
    regime = np.asarray(regime, dtype=object)
    n = len(regime)
    if budget >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    classes = sorted(set(regime.tolist()))
    counts = {c: int(np.sum(regime == c)) for c in classes}
    keep: list[int] = []
    for c in classes:
        idx = np.where(regime == c)[0]
        rng.shuffle(idx)
        k = max(1, round(budget * counts[c] / n))
        keep.extend(idx[:k].tolist())
    keep = keep[:budget]
    return np.asarray(sorted(keep), dtype=int)
