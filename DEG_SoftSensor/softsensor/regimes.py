"""Operating-regime labelling strategies (RESEARCH_PLAN.md 4.D / 9.3).

Two interchangeable ways to assign the discrete regime label used by the
self-supervised contrastive task (C1) and the per-regime CV/reporting:

  * "rule"    : feed_flow threshold rule (config.regime_of) — interpretable.
  * "cluster" : unsupervised KMeans on standardized window descriptors — automatic.

Both are exposed through one `assign_regimes` entry point so experiments can
swap strategies as an ablation. The continuous descriptor vector (used by the
Condition-FiLM head, C2) is independent of this discrete choice.
"""

from __future__ import annotations

import numpy as np

from . import config as C


def rule_regimes(descriptor: np.ndarray, descriptor_names: list[str]) -> np.ndarray:
    """Rule-based labels from the feed-flow descriptor (config.regime_of)."""
    feed_idx = descriptor_names.index("feed_mean")
    return np.asarray([C.regime_of(float(d[feed_idx])) for d in descriptor], dtype=object)


class ClusterRegime:
    """KMeans regime assignment on standardized descriptors.

    Fit on a reference pool (typically labeled+unlabeled descriptors together)
    so labeled and unlabeled windows share one clustering, then transform any
    descriptor matrix to string labels 'cluster_k'.
    """

    def __init__(self, k: int = 2, seed: int = 0):
        self.k = k
        self.seed = seed

    def fit(self, descriptor: np.ndarray) -> "ClusterRegime":
        from sklearn.cluster import KMeans

        X = np.asarray(descriptor, dtype=float)
        self.mu_ = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        sd[sd == 0] = 1.0
        self.sd_ = sd
        Z = (np.nan_to_num(X, nan=0.0) - self.mu_) / self.sd_
        self.km_ = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit(Z)
        # order clusters by feed_mean centroid so labels are stable/interpretable
        order = np.argsort(self.km_.cluster_centers_[:, 0])
        self.remap_ = {int(old): int(new) for new, old in enumerate(order)}
        return self

    def predict(self, descriptor: np.ndarray) -> np.ndarray:
        Z = (np.nan_to_num(np.asarray(descriptor, float), nan=0.0) - self.mu_) / self.sd_
        lab = self.km_.predict(Z)
        return np.asarray([f"cluster_{self.remap_[int(l)]}" for l in lab], dtype=object)


def assign_regimes(ds, strategy: str = "rule", k: int = 2, seed: int = 0):
    """Return (labeled_regime, unlabeled_regime) under the chosen strategy.

    strategy="rule"    -> use ds.regime / ds.unlabeled_regime (already rule-based).
    strategy="cluster" -> fit KMeans on the union of labeled+unlabeled descriptors.
    """
    if strategy == "rule":
        return np.asarray(ds.regime, dtype=object), np.asarray(ds.unlabeled_regime, dtype=object)
    if strategy == "cluster":
        ref = np.concatenate([ds.descriptor, ds.unlabeled_descriptor], axis=0)
        cr = ClusterRegime(k=k, seed=seed).fit(ref)
        return cr.predict(ds.descriptor), cr.predict(ds.unlabeled_descriptor)
    raise ValueError(f"unknown regime strategy '{strategy}'")
