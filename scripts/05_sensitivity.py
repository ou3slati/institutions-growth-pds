"""Sensitivity of the post-double-selection estimate (Table 4). All rows use candidate set B
(p = 127) unless stated. Each row changes one choice relative to the baseline.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import LASSO_C, LASSO_GAMMA, PROCESSED, SEED, TABLES
from pds import benchmark, double_selection, dml_plr, forest_learner, lasso_learner

a = pd.read_csv(PROCESSED / "analysis.csv")
dic = pd.read_csv(PROCESSED / "control_dictionary.csv")
names = list(dic.name)
raw = list(dic.name[dic.kind.isin(["level", "dummy"])])
HAND = ["latitude", "malfal94", "al_ethnic2000", "ssa", "latam",
        "hc0", "inv_pre", "gov_pre", "open_pre", "popgr_pre"]


def pds(df, d="risk", W="lny0", c=LASSO_C, gamma=LASSO_GAMMA, force=()):
    X = df[names].to_numpy()
    r = double_selection(df.growth, df[d], X, W=None if W is None else df[W], c=c, gamma=gamma,
                         force=[names.index(v) for v in force])
    return r["alpha"], r["se"], len(r["selected"]), len(df)


rows = [("Baseline", *pds(a))]
rows += [(rf"Penalty constant $c = {c}$", *pds(a, c=c)) for c in (1.0, 1.5)]
rows += [(r"Penalty level $\gamma = 0.1$", *pds(a, gamma=0.1))]
rows += [("Hand-picked controls forced in (amelioration set)", *pds(a, force=HAND))]
rows += [("Initial income not included", *pds(a, W=None))]
r = benchmark(a.growth, a.risk, np.empty((len(a), 0)), [])
rows += [("Initial income not included, no other controls", r["alpha"], r["se"], 0, len(a))]
rows += [("Excluding Mali", *pds(a[a.iso3 != "MLI"].reset_index(drop=True)))]
rows += [("Excluding Venezuela", *pds(a[a.iso3 != "VEN"].reset_index(drop=True)))]
pol = a.dropna(subset=["polity2_pre"]).reset_index(drop=True)
rows += [("Treatment: Polity2, 1985--94 (per 10 points)",
          *(lambda t: (10 * t[0], 10 * t[1], t[2], t[3]))(pds(pol, d="polity2_pre")))]

# DML robustness: forest tuning, learner seeds.
Xw = np.column_stack([a.lny0, a[raw]])
for label, learner, X in (
        (r"DML, random forest, 1/3 of features per split", forest_learner(SEED, max_features=1 / 3), Xw),
        ("DML, random forest, leaf size 1", forest_learner(SEED, min_samples_leaf=1), Xw)):
    r = dml_plr(a.growth, a.risk, X, learner, repeats=20, seed=SEED)
    rows.append((label, r["alpha"], r["se"], np.nan, len(a)))
r = dml_plr(a.growth, a.risk, np.column_stack([a.lny0, a[names]]), lasso_learner(), repeats=50,
            seed=SEED + 1000)
rows.append(("DML, Lasso, different split seeds", r["alpha"], r["se"], np.nan, len(a)))
spread = (r["draws"].min(), r["draws"].max())

tab = pd.DataFrame(rows, columns=["specification", "alpha", "se", "n_controls", "n"])
tab["lo"], tab["hi"] = tab.alpha - 1.96 * tab.se, tab.alpha + 1.96 * tab.se
tab.to_csv(TABLES.parent / "sensitivity.csv", index=False)

lines = [r"\begin{threeparttable}", r"\small", r"\begin{tabular}{lrrcrr}", r"\toprule",
         r"Specification & $\hat\alpha$ & SE & 95\% CI & $k$ & $n$ \\", r"\midrule"]
for _, t in tab.iterrows():
    k = "" if np.isnan(t.n_controls) else f"{int(t.n_controls)}"
    lines.append(rf"{t.specification} & {t.alpha:.3f} & ({t.se:.3f}) & [{t.lo:.2f}, {t.hi:.2f}] & {k} & {int(t.n)} \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize",
          r"\item \textit{Notes:} Post-double-selection on candidate set B ($p = 127$) unless "
          r"stated; each row changes one choice relative to the baseline. HC3 standard errors. "
          r"DML rows: 5-fold cross-fitting, median over 20 (forest) or 50 (Lasso) splits; across "
          rf"the 50 Lasso splits $\hat\alpha$ ranges from {spread[0]:.3f} to {spread[1]:.3f}.",
          r"\end{tablenotes}", r"\end{threeparttable}"]
(TABLES / "table4_sensitivity.tex").write_text("\n".join(lines) + "\n")
print(tab.round(3).to_string(index=False))
print("DML-Lasso split range:", np.round(spread, 3))
