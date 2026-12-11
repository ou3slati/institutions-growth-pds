"""Estimators of the coefficient on d. Each returns a dict with alpha, se and the controls used.

Ported from the BCH (2014) replication (github.com/ou3slati/replication), where they are tested
against the paper's Monte Carlo design. Extended with `W`: controls always included and never
penalized (here, initial income). W is partialled out before selection (Frisch-Waugh), as in
hdm. Cross-sectional data, so HC3 errors by default.
"""

import numpy as np

from .ols import ols
from .rlasso import rlasso


def _as2d(W, n):
    return np.empty((n, 0)) if W is None else np.asarray(W, float).reshape(n, -1)


def _resid(A, B):
    """Residuals of each column of A on the columns of B."""
    return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]


def _fit(y, d, X, cols, W, **se):
    n = len(y)
    Z = np.hstack([np.asarray(d, float)[:, None], np.ones((n, 1)), _as2d(W, n), X[:, cols]])
    b, s = ols(y, Z, **se)
    return {"alpha": b[0], "se": s[0], "selected": np.asarray(cols, int)}


def benchmark(y, d, X, cols, W=None, **se):
    """OLS with a hand-picked control set `cols` (the specification a typical paper reports)."""
    return _fit(y, d, np.asarray(X, float), np.asarray(cols, int), W, **se)


def all_controls(y, d, X, W=None, **se):
    X = np.asarray(X, float)
    return _fit(y, d, X, np.arange(X.shape[1]), W, **se)


def single_selection(y, d, X, W=None, c=1.1, gamma=0.05, **se):
    """Lasso of y on (d, W, X) with d and W unpenalized: partial them out, then select."""
    y, d, X = (np.asarray(a, float) for a in (y, d, X))
    B = np.column_stack([np.ones_like(d), d, _as2d(W, len(y))])
    sel = rlasso(_resid(X, B), _resid(y, B), c, gamma, center=False)
    return _fit(y, d, X, sel, W, **se)


def double_selection(y, d, X, W=None, c=1.1, gamma=0.05, force=(), **se):
    """Post-double-selection (BCH 2014); `force` adds controls to the union (amelioration set)."""
    y, d, X = (np.asarray(a, float) for a in (y, d, X))
    B = np.column_stack([np.ones_like(d), _as2d(W, len(y))])
    Xr = _resid(X, B)
    I_y = rlasso(Xr, _resid(y, B), c, gamma, center=False)
    I_d = rlasso(Xr, _resid(d, B), c, gamma, center=False)
    union = np.union1d(np.union1d(I_y, I_d), np.asarray(force, int))
    return {**_fit(y, d, X, union, W, **se), "I_y": I_y, "I_d": I_d}
