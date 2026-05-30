"""Classical soft-sensor baselines that avoid the broken scipy/sklearn BLAS path.

Every model implements:  fit(X, y) -> self   and   predict(X) -> np.ndarray
Optionally:               predict_std(X) -> np.ndarray  (for uncertainty metrics)

Implemented with numpy (linear algebra via numpy.linalg, which works on this
machine) plus xgboost (which loads and runs). scikit-learn / scipy.linalg
estimators (RandomForest, GPR, TabPFN) are intentionally NOT here — they hang
on the current Python 3.9 + macOS BLAS combination and will be added once the
environment is upgraded.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------
class _Standardizer:
    def fit(self, X):
        self.mu_ = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        sd[sd == 0] = 1.0
        self.sd_ = sd
        return self

    def transform(self, X):
        return (X - self.mu_) / self.sd_


def _impute_median(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med[np.isnan(med)] = 0.0
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    return Xtr, Xte, med


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class MeanRegressor:
    """Predict the training-set mean. The reference any model must beat."""

    def fit(self, X, y):
        self.mu_ = float(np.mean(y))
        self.sd_ = float(np.std(y, ddof=1))
        return self

    def predict(self, X):
        return np.full(len(X), self.mu_)

    def predict_std(self, X):
        return np.full(len(X), self.sd_)


class RidgeNP:
    """Closed-form ridge regression (numpy normal equations)."""

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.scaler_ = _Standardizer().fit(X)
        Z = self.scaler_.transform(X)
        self.ybar_ = float(np.mean(y))
        d = Z.shape[1]
        A = Z.T @ Z + self.alpha * np.eye(d)
        self.beta_ = np.linalg.solve(A, Z.T @ (y - self.ybar_))
        resid = (y - self.ybar_) - Z @ self.beta_
        self.sigma_ = float(np.std(resid, ddof=1))
        return self

    def predict(self, X):
        return self.ybar_ + self.scaler_.transform(X) @ self.beta_

    def predict_std(self, X):
        return np.full(len(X), self.sigma_)


class PLSNP:
    """Partial Least Squares regression (NIPALS), the soft-sensing classic."""

    def __init__(self, n_components: int = 8):
        self.n_components = n_components

    def fit(self, X, y):
        self.scaler_ = _Standardizer().fit(X)
        Z = self.scaler_.transform(X)
        y = np.asarray(y, float)
        self.ybar_ = float(y.mean())
        yc = y - self.ybar_
        E = Z.copy()
        f = yc.copy()
        n_comp = min(self.n_components, Z.shape[1])
        W = np.zeros((Z.shape[1], n_comp))
        P = np.zeros((Z.shape[1], n_comp))
        Q = np.zeros(n_comp)
        T = np.zeros((Z.shape[0], n_comp))
        for a in range(n_comp):
            w = E.T @ f
            nrm = np.linalg.norm(w)
            if nrm < 1e-12:
                n_comp = a
                W, P, Q, T = W[:, :a], P[:, :a], Q[:a], T[:, :a]
                break
            w = w / nrm
            t = E @ w
            tt = float(t @ t) + 1e-12
            p = (E.T @ t) / tt
            q = float((f @ t) / tt)
            E = E - np.outer(t, p)
            f = f - q * t
            W[:, a], P[:, a], Q[a], T[:, a] = w, p, q, t
        # regression coefficients in standardized X space
        if W.shape[1] == 0:
            self.beta_ = np.zeros(Z.shape[1])
        else:
            self.beta_ = W @ np.linalg.solve(P.T @ W, Q)
        resid = yc - Z @ self.beta_
        self.sigma_ = float(np.std(resid, ddof=1))
        return self

    def predict(self, X):
        return self.ybar_ + self.scaler_.transform(X) @ self.beta_

    def predict_std(self, X):
        return np.full(len(X), self.sigma_)


class PCRNP:
    """Principal Component Regression (numpy SVD + linear fit)."""

    def __init__(self, n_components: int = 10):
        self.n_components = n_components

    def fit(self, X, y):
        self.scaler_ = _Standardizer().fit(X)
        Z = self.scaler_.transform(X)
        self.ybar_ = float(np.mean(y))
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        k = min(self.n_components, Vt.shape[0])
        self.V_ = Vt[:k].T
        Tk = Z @ self.V_
        A = Tk.T @ Tk + 1e-6 * np.eye(k)
        self.coef_ = np.linalg.solve(A, Tk.T @ (y - self.ybar_))
        resid = (y - self.ybar_) - Tk @ self.coef_
        self.sigma_ = float(np.std(resid, ddof=1))
        return self

    def predict(self, X):
        Tk = self.scaler_.transform(X) @ self.V_
        return self.ybar_ + Tk @ self.coef_

    def predict_std(self, X):
        return np.full(len(X), self.sigma_)


class KNNRegressor:
    """Distance-weighted k-NN on standardized features (numpy)."""

    def __init__(self, k: int = 7):
        self.k = k

    def fit(self, X, y):
        self.scaler_ = _Standardizer().fit(X)
        self.Z_ = self.scaler_.transform(X)
        self.y_ = np.asarray(y, float)
        return self

    def predict(self, X):
        Zt = self.scaler_.transform(X)
        out = np.empty(len(Zt))
        for i, z in enumerate(Zt):
            d = np.sqrt(np.sum((self.Z_ - z) ** 2, axis=1))
            idx = np.argsort(d)[: self.k]
            w = 1.0 / (d[idx] + 1e-9)
            out[i] = float(np.sum(w * self.y_[idx]) / np.sum(w))
        return out


class XGBRegressorWrap:
    """Thin wrapper around xgboost with small-sample-friendly defaults."""

    def __init__(self, **params):
        self.params = {
            "max_depth": 2,
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "lambda": 2.0,
            "n_estimators": 300,
            **params,
        }

    def fit(self, X, y):
        import xgboost as xgb
        Xtr, _, self.med_ = _impute_median(np.asarray(X, float), np.asarray(X, float))
        dtr = xgb.DMatrix(Xtr, label=np.asarray(y, float), missing=np.nan)
        n = self.params.pop("n_estimators", 300) if "n_estimators" in self.params else 300
        p = {k: v for k, v in self.params.items()}
        p.update({"objective": "reg:squarederror", "tree_method": "hist"})
        self.booster_ = xgb.train(p, dtr, num_boost_round=n)
        return self

    def predict(self, X):
        import xgboost as xgb
        Xte = np.where(np.isnan(np.asarray(X, float)), self.med_, np.asarray(X, float))
        return self.booster_.predict(xgb.DMatrix(Xte, missing=np.nan))


class PerRegimeWrapper:
    """Train an independent base model per operating regime (hard routing).

    Baseline for ablation D: 'each regime its own small model'.
    """

    def __init__(self, base_factory):
        self.base_factory = base_factory

    def fit(self, X, y, regime):
        self.models_ = {}
        self.global_ = self.base_factory().fit(X, y)
        self.regime_ = np.asarray(regime, dtype=object)
        for reg in np.unique(self.regime_):
            m = self.regime_ == reg
            if m.sum() >= 8:
                self.models_[reg] = self.base_factory().fit(X[m], np.asarray(y)[m])
        return self

    def predict(self, X, regime):
        regime = np.asarray(regime, dtype=object)
        out = np.empty(len(X))
        for i in range(len(X)):
            reg = regime[i]
            mdl = self.models_.get(reg, self.global_)
            out[i] = mdl.predict(X[i : i + 1])[0]
        return out


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def default_baselines() -> dict:
    """Name -> zero-arg factory. All runnable without scipy/sklearn."""
    return {
        "mean": lambda: MeanRegressor(),
        "ridge_a1": lambda: RidgeNP(alpha=1.0),
        "ridge_a10": lambda: RidgeNP(alpha=10.0),
        "ridge_a50": lambda: RidgeNP(alpha=50.0),
        "pls_4": lambda: PLSNP(n_components=4),
        "pls_8": lambda: PLSNP(n_components=8),
        "pcr_10": lambda: PCRNP(n_components=10),
        "knn_7": lambda: KNNRegressor(k=7),
        "xgboost": lambda: XGBRegressorWrap(),
    }
