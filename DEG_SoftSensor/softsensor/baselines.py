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


class _SkBase:
    """Shared preprocessing for scikit-learn estimators.

    Median-imputes and standardizes X (fit on train) so the downstream
    estimator never sees NaNs and works on comparable scales. Subclasses
    implement `_make()` returning the sklearn estimator and may override
    `predict_std`.
    """

    def _make(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.med_ = np.nanmedian(X, axis=0)
        self.med_[np.isnan(self.med_)] = 0.0
        Xi = np.where(np.isnan(X), self.med_, X)
        self.scaler_ = _Standardizer().fit(Xi)
        Z = self.scaler_.transform(Xi)
        self.est_ = self._make()
        self.est_.fit(Z, np.asarray(y, float))
        return self

    def _Z(self, X):
        X = np.asarray(X, float)
        Xi = np.where(np.isnan(X), self.med_, X)
        return self.scaler_.transform(Xi)

    def predict(self, X):
        return np.asarray(self.est_.predict(self._Z(X)), float)


class RandomForestWrap(_SkBase):
    """Random forest regressor; predict_std from inter-tree spread."""

    def __init__(self, n_estimators: int = 400, max_depth=None, min_samples_leaf: int = 2):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth,
                       min_samples_leaf=min_samples_leaf, n_jobs=-1, random_state=0)

    def _make(self):
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**self.kw)

    def predict_std(self, X):
        Z = self._Z(X)
        preds = np.stack([t.predict(Z) for t in self.est_.estimators_], axis=0)
        return np.std(preds, axis=0)


class BayesianRidgeWrap(_SkBase):
    """Bayesian ridge regression with native predictive std."""

    def _make(self):
        from sklearn.linear_model import BayesianRidge
        return BayesianRidge()

    def predict_std(self, X):
        _, std = self.est_.predict(self._Z(X), return_std=True)
        return np.asarray(std, float)


class GPRWrap(_SkBase):
    """Gaussian process regression (RBF + White kernel), native predictive std."""

    def __init__(self, alpha: float = 1e-6):
        self.alpha = alpha

    def _make(self):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
            length_scale=np.sqrt(336), length_scale_bounds=(1e-1, 1e4)
        ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e1))
        return GaussianProcessRegressor(
            kernel=kernel, alpha=self.alpha, normalize_y=True,
            n_restarts_optimizer=2, random_state=0,
        )

    def predict_std(self, X):
        _, std = self.est_.predict(self._Z(X), return_std=True)
        return np.asarray(std, float)


class SVRWrap(_SkBase):
    """Support vector regression (RBF kernel) — common soft-sensor baseline."""

    def __init__(self, C: float = 1.0, epsilon: float = 0.01, gamma: str = "scale"):
        self.kw = dict(C=C, epsilon=epsilon, gamma=gamma, kernel="rbf")

    def _make(self):
        from sklearn.svm import SVR
        return SVR(**self.kw)


class TabPFNWrap:
    """TabPFN regressor (prior-fitted transformer for small-sample tables).

    Optional dependency; import is lazy so the suite still runs without it.
    Provides predict_std via the model's predictive quantiles when available.
    """

    def __init__(self, device: str = "auto"):
        self.device = device

    def fit(self, X, y):
        from tabpfn import TabPFNRegressor  # type: ignore
        X = np.asarray(X, float)
        self.med_ = np.nanmedian(X, axis=0)
        self.med_[np.isnan(self.med_)] = 0.0
        Xi = np.where(np.isnan(X), self.med_, X)
        dev = self.device
        if dev == "auto":
            try:
                import torch
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                dev = "cpu"
        self.model_ = TabPFNRegressor(device=dev)
        self.model_.fit(Xi, np.asarray(y, float))
        return self

    def _Xi(self, X):
        X = np.asarray(X, float)
        return np.where(np.isnan(X), self.med_, X)

    def predict(self, X):
        return np.asarray(self.model_.predict(self._Xi(X)), float)

    def predict_std(self, X):
        try:
            out = self.model_.predict(self._Xi(X), output_type="full")
            q = out.get("quantiles") if isinstance(out, dict) else None
            if q is not None and 0.84 in q and 0.16 in q:
                return (np.asarray(q[0.84]) - np.asarray(q[0.16])) / 2.0
        except Exception:
            pass
        return None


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


def sklearn_baselines(include_tabpfn: bool = False) -> dict:
    """scikit-learn baselines (RF / GPR / BayesianRidge / SVR [+ TabPFN]).

    These need scikit-learn (and TabPFN its own package); kept separate from
    `default_baselines` which is pure-numpy and always runnable.
    """
    reg = {
        "rf": lambda: RandomForestWrap(),
        "bayes_ridge": lambda: BayesianRidgeWrap(),
        "gpr": lambda: GPRWrap(),
        "svr": lambda: SVRWrap(),
    }
    if include_tabpfn:
        reg["tabpfn"] = lambda: TabPFNWrap()
    return reg


def all_baselines(include_tabpfn: bool = False) -> dict:
    """Full classical baseline suite: numpy + scikit-learn (+ optional TabPFN)."""
    return {**default_baselines(), **sklearn_baselines(include_tabpfn=include_tabpfn)}
