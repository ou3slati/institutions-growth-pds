"""Double/debiased ML for the partially linear model (Chernozhukov et al., 2018).

y = d*alpha + g(x) + e,  d = m(x) + v.  With K-fold cross-fitting, l(x) = E[y|x] and m(x) are
learned out of fold, and alpha solves the Neyman-orthogonal ("partialling-out") moment
    E[(y - l(x) - alpha (d - m(x))) (d - m(x))] = 0.
Repeated over S random splits; alpha and its variance are aggregated by the median
(Chernozhukov et al., 2018, Section 3.4).
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from .rlasso import rlasso


class PostRLasso(BaseEstimator, RegressorMixin):
    """Rigorous Lasso (BCH penalty) to select, OLS on the selected columns to predict."""

    def __init__(self, c=1.1, gamma=0.05):
        self.c, self.gamma = c, gamma

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.sel_ = rlasso(X, y, self.c, self.gamma)
        Z = np.column_stack([np.ones(len(y)), X[:, self.sel_]])
        self.coef_ = np.linalg.lstsq(Z, y, rcond=None)[0]
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return np.column_stack([np.ones(len(X)), X[:, self.sel_]]) @ self.coef_


def lasso_learner(seed=0, c=1.1, gamma=0.05):
    return PostRLasso(c, gamma)


def forest_learner(seed=0, max_features=1.0, min_samples_leaf=3):
    # max_features=1.0 (all features per split): with fewer, the forest underfits confounding and
    # DML is biased in small samples (see tests); 1/3 is reported as a sensitivity check.
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=min_samples_leaf,
                                 max_features=max_features, random_state=seed, n_jobs=-1)


def _one_split(y, d, X, learner, folds, seed):
    ry, rd = np.empty_like(y), np.empty_like(d)
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(X):
        ry[test] = y[test] - clone(learner).fit(X[train], y[train]).predict(X[test])
        rd[test] = d[test] - clone(learner).fit(X[train], d[train]).predict(X[test])
    alpha = rd @ ry / (rd @ rd)
    psi = (ry - alpha * rd) * rd
    var = np.mean(psi**2) / np.mean(rd**2) ** 2 / len(y)
    return alpha, var


def dml_plr(y, d, X, learner, folds=5, repeats=50, seed=0):
    """Return dict with alpha, se (median over `repeats` splits) and the per-split estimates."""
    y, d, X = (np.asarray(a, float) for a in (y, d, X))
    draws = np.array([_one_split(y, d, X, learner, folds, seed + s) for s in range(repeats)])
    a_med = np.median(draws[:, 0])
    var_med = np.median(draws[:, 1] + (draws[:, 0] - a_med) ** 2)
    return {"alpha": a_med, "se": np.sqrt(var_med), "draws": draws[:, 0]}
