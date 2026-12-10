"""Run with: python tests/test_pds.py  (or pytest tests/)"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pds import benchmark, double_selection, ols, rlasso, single_selection

rng = np.random.default_rng(0)


def test_rlasso_selects_signal_not_noise():
    X = rng.standard_normal((300, 100))
    y = X[:, [0, 5, 9]] @ [1.0, -0.8, 0.6] + rng.standard_normal(300)
    sel = set(rlasso(X, y))
    assert {0, 5, 9} <= sel and len(sel) <= 6
    assert len(rlasso(X, rng.standard_normal(300))) <= 2


def test_ols_hc3():
    X = np.column_stack([rng.standard_normal(2000), np.ones(2000)])
    b, s = ols(X @ [2.0, 1.0] + rng.standard_normal(2000), X)
    assert abs(b[0] - 2) < 0.1 and abs(s[0] - 1 / np.sqrt(2000)) < 0.003


def test_double_beats_single_with_hidden_confounder():
    """A control strong for d, weak for y: single selection drops it, double selection keeps it."""
    err_s, err_d = [], []
    for _ in range(30):
        X = rng.standard_normal((200, 100))
        d = 1.5 * X[:, 0] + rng.standard_normal(200)
        y = 0.5 * d + 0.25 * X[:, 0] + rng.standard_normal(200)
        err_s.append(single_selection(y, d, X)["alpha"] - 0.5)
        err_d.append(double_selection(y, d, X)["alpha"] - 0.5)
    assert abs(np.mean(err_d)) < 0.05 < abs(np.mean(err_s))


def test_cross_country_scale():
    """n and p of the planned application (about 90 countries, 40 controls)."""
    X = rng.standard_normal((90, 40))
    d = X[:, 0] + rng.standard_normal(90)
    y = 0.5 * d + X[:, 0] + rng.standard_normal(90)
    out = double_selection(y, d, X)
    assert 0 in out["selected"] and abs(out["alpha"] - 0.5) < 0.4


def test_benchmark_uses_given_controls():
    X = rng.standard_normal((100, 10))
    d, y = rng.standard_normal(100), rng.standard_normal(100)
    assert list(benchmark(y, d, X, [2, 7])["selected"]) == [2, 7]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
