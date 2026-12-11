"""Monte Carlo calibrated to the data (Table 5): how do the estimators behave in data shaped like
ours, where the truth is known?

Design. Keep the observed controls X (n = 59, p = 127) and initial income. Fit the treatment and
outcome equations on the controls post-double-selection picked, then regenerate
    d* = d_hat + v*,   y* = alpha0 d* + g_hat + e*,
with wild-bootstrap errors (observed residuals times Rademacher signs) and alpha0 = 0. Design 2
multiplies the outcome coefficients on the treatment-equation controls by `STRONG`, making them
confounders that single selection can still miss.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import LASSO_C, LASSO_GAMMA, PROCESSED, SEED, TABLES
from pds import benchmark, double_selection, single_selection

R, ALPHA0, STRONG = 1000, 0.0, 3.0

a = pd.read_csv(PROCESSED / "analysis.csv")
dic = pd.read_csv(PROCESSED / "control_dictionary.csv")
sel = pd.read_csv(TABLES.parent / "selected_controls.csv").query("panel == 'B'")
names = list(dic.name)
X, w, n = a[names].to_numpy(), a.lny0.to_numpy(), len(a)
I_d = [names.index(v) for v in sel.name[sel.equation == "treatment"]]
I_y = [names.index(v) for v in sel.name[sel.equation == "outcome"]]
true = sorted(set(I_d) | set(I_y))


def fit(target, cols):
    Z = np.column_stack([np.ones(n), w, X[:, cols]])
    b = np.linalg.lstsq(Z, target, rcond=None)[0]
    return Z, b, target - Z @ b


Zd, bd, vd = fit(a.risk.to_numpy(), I_d)
Zy, by, ey = fit(a.growth.to_numpy(), true)       # outcome equation on the true control set
d_hat = Zd @ bd

rng = np.random.default_rng(SEED)
rows = []
for design, mult in (("Calibrated", 1.0), ("Stronger confounding", STRONG)):
    b = by.copy()
    for j in I_d:                                  # scale outcome coefficients on I_d controls
        b[2 + true.index(j)] *= mult
    g_hat = Zy @ b
    out = {k: [] for k in ("Initial income only", "Post-single-selection",
                           "Post-double-selection", "Oracle")}
    for _ in range(R):
        d = d_hat + vd * rng.choice([-1.0, 1.0], n)
        y = ALPHA0 * d + g_hat + ey * rng.choice([-1.0, 1.0], n)
        kw = dict(W=w, c=LASSO_C, gamma=LASSO_GAMMA)
        for k, r in (("Initial income only", benchmark(y, d, X, [], W=w)),
                     ("Post-single-selection", single_selection(y, d, X, **kw)),
                     ("Post-double-selection", double_selection(y, d, X, **kw)),
                     ("Oracle", benchmark(y, d, X, true, W=w))):
            out[k].append((r["alpha"], r["se"], len(r["selected"])))
    for k, v in out.items():
        v = np.array(v)
        rows.append({"design": design, "estimator": k, "bias": v[:, 0].mean() - ALPHA0,
                     "sd": v[:, 0].std(), "rmse": np.sqrt(np.mean((v[:, 0] - ALPHA0) ** 2)),
                     "coverage": np.mean(np.abs(v[:, 0] - ALPHA0) <= 1.96 * v[:, 1]),
                     "mean_k": v[:, 2].mean()})

tab = pd.DataFrame(rows)
tab.to_csv(TABLES.parent / "montecarlo.csv", index=False)

lines = [r"\begin{threeparttable}", r"\small", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Design & Estimator & Bias & SD & RMSE & Coverage & Mean $k$ \\", r"\midrule"]
for i, t in tab.iterrows():
    des = t.design if i % 4 == 0 else ""
    lines.append(rf"{des} & {t.estimator} & {t.bias:.3f} & {t.sd:.3f} & {t.rmse:.3f} & "
                 rf"{t.coverage:.3f} & {t.mean_k:.1f} \\")
    if i == 3:
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize",
          rf"\item \textit{{Notes:}} {R} replications, true $\alpha_0 = {ALPHA0:g}$, $n = {n}$, $p = {len(names)}$. "
          r"Observed controls and initial income held fixed; treatment and outcome regenerated from "
          r"equations fit on the controls selected in Table 3, with wild-bootstrap errors. "
          rf"Stronger confounding multiplies the outcome coefficients on the treatment-equation "
          rf"controls by {STRONG:g}. Coverage: share of nominal 95\% CIs (HC3) containing $\alpha_0$. "
          r"Oracle: OLS on the true control set.",
          r"\end{tablenotes}", r"\end{threeparttable}"]
(TABLES / "table5_montecarlo.tex").write_text("\n".join(lines) + "\n")
print(tab.round(3).to_string(index=False))
