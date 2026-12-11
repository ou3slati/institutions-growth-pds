"""OLS with HC3 standard errors (MacKinnon and White, 1985)."""

import numpy as np


def ols(y, X):
    """Return (coefficients, HC3 standard errors)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    B = np.linalg.pinv(X.T @ X)
    b = B @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, B, X)
    V = B @ (X.T * (e / np.clip(1 - h, 1e-8, None)) ** 2) @ X @ B
    return b, np.sqrt(np.clip(np.diag(V), 0, None))
