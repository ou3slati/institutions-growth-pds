"""Main estimates (Table 2), controls selected by post-double-selection (Table 3), and the
first stage of the settler-mortality instrument (reported in the text).

y = growth 1995-2019, d = expropriation risk, W = log GDP per capita 1995 (always included).
Two candidate sets: A = predetermined controls only (p = 52); B = all candidates (p = 127),
adding 1985-95 conditions that institutions may have affected.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import LASSO_C, LASSO_GAMMA, PROCESSED, SEED, TABLES
from pds import (benchmark, dml_plr, double_selection, forest_learner, lasso_learner, ols,
                 single_selection)

OUT = TABLES.parent
DML_REPEATS = 50

a = pd.read_csv(PROCESSED / "analysis.csv")
dic = pd.read_csv(PROCESSED / "control_dictionary.csv")
y, d, w = a.growth.to_numpy(), a.risk.to_numpy(), a.lny0.to_numpy()
n = len(a)

# Controls a typical cross-country paper would use.
HAND = {"A": ["latitude", "malfal94", "al_ethnic2000", "ssa", "latam"],
        "B": ["latitude", "malfal94", "al_ethnic2000", "ssa", "latam",
              "hc0", "inv_pre", "gov_pre", "open_pre", "popgr_pre"]}
PANELS = {"A": dic[dic.predetermined], "B": dic}
LABEL = dict(zip(dic.name, dic.label))


def run_panel(key):
    names = list(PANELS[key].name)
    X = a[names].to_numpy()
    raw = [v for v in names if PANELS[key].set_index("name").loc[v, "kind"] in ("level", "dummy")]
    idx = {v: i for i, v in enumerate(names)}
    lasso = dict(W=w, c=LASSO_C, gamma=LASSO_GAMMA)
    res = {
        "Initial income only": benchmark(y, d, X, [], W=w),
        "Hand-picked controls": benchmark(y, d, X, [idx[v] for v in HAND[key]], W=w),
        "Post-single-selection": single_selection(y, d, X, **lasso),
        "Post-double-selection": double_selection(y, d, X, **lasso),
        "DML, Lasso": dml_plr(y, d, np.column_stack([w, X]), lasso_learner(LASSO_C, LASSO_GAMMA),
                              repeats=DML_REPEATS, seed=SEED),
        "DML, random forest": dml_plr(y, d, np.column_stack([w, a[raw].to_numpy()]),
                                      forest_learner(SEED), repeats=DML_REPEATS, seed=SEED),
    }
    rows = []
    for est, r in res.items():
        k = len(r["selected"]) if "selected" in r else np.nan
        rows.append({"panel": key, "estimator": est, "alpha": r["alpha"], "se": r["se"],
                     "lo": r["alpha"] - 1.96 * r["se"], "hi": r["alpha"] + 1.96 * r["se"],
                     "n_controls": k, "p": len(names)})
    pds, pss = res["Post-double-selection"], res["Post-single-selection"]
    sel = [{"panel": key, "equation": eq, "name": names[j], "label": LABEL[names[j]]}
           for eq, I in (("treatment", pds["I_d"]), ("outcome", pds["I_y"]),
                         ("single", pss["selected"])) for j in I]
    return rows, sel


rows, sel = [], []
for key in PANELS:
    r, s = run_panel(key)
    rows += r
    sel += s
est, sel = pd.DataFrame(rows), pd.DataFrame(sel, columns=["panel", "equation", "name", "label"])
est.to_csv(OUT / "estimates.csv", index=False)
sel.to_csv(OUT / "selected_controls.csv", index=False)

# First stage of settler mortality, with and without initial income.
one = np.ones(n)
fs = []
for spec, Z in (("no controls", np.column_stack([a.logmort0, one])),
                ("initial income", np.column_stack([a.logmort0, w, one]))):
    b, s = ols(d, Z)
    fs.append({"controls": spec, "coef": b[0], "se": s[0], "F": (b[0] / s[0]) ** 2})
pd.DataFrame(fs).to_csv(OUT / "first_stage.csv", index=False)

# --- Table 2 -------------------------------------------------------------------------------
def cell(r):
    k = "" if np.isnan(r.n_controls) else f"{int(r.n_controls)}"
    return f"{r.alpha:.3f} & ({r.se:.3f}) & [{r.lo:.2f}, {r.hi:.2f}] & {k}"

pA, pB = (est[est.panel == k].set_index("estimator") for k in "AB")
lines = [r"\begin{threeparttable}", r"\small", r"\begin{tabular}{lrrcr@{\hspace{1.5em}}rrcr}",
         r"\toprule",
         rf" & \multicolumn{{4}}{{c}}{{A. Predetermined ($p = {int(pA.p.iloc[0])}$)}}"
         rf" & \multicolumn{{4}}{{c}}{{B. All candidates ($p = {int(pB.p.iloc[0])}$)}} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Estimator & $\hat\alpha$ & SE & 95\% CI & $k$ & $\hat\alpha$ & SE & 95\% CI & $k$ \\",
         r"\midrule"]
for e in pA.index:
    lines.append(rf"{e} & {cell(pA.loc[e])} & {cell(pB.loc[e])} \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize",
          rf"\item \textit{{Notes:}} $n = {n}$. Outcome: average annual growth of real GDP per capita, "
          r"1995--2019 (percentage points). $\hat\alpha$: effect of a one-point increase in "
          rf"protection against expropriation risk (0--10 scale; sample SD {d.std(ddof=1):.2f}). Log GDP per capita "
          r"in 1995 is included in every specification. $k$: controls in the final regression "
          r"besides initial income. OLS-based rows use HC3 standard errors; Lasso penalty "
          rf"$\lambda = 2c\sqrt{{n}}\,\Phi^{{-1}}(1-\gamma/2p)$, $c = {LASSO_C}$, $\gamma = {LASSO_GAMMA}$. "
          rf"DML: 5-fold cross-fitting, median over {DML_REPEATS} splits; the Lasso learner "
          r"(rigorous Lasso, then OLS on the selected set) uses the expanded candidate set, the "
          r"random forest the raw controls.",
          r"\end{tablenotes}", r"\end{threeparttable}"]
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / "table2_estimates.tex").write_text("\n".join(lines) + "\n")

# --- Table 3 -------------------------------------------------------------------------------
def listing(key, eq):
    s = sel[(sel.panel == key) & (sel.equation == eq)].label
    return r" \newline ".join(s) if len(s) else "none"

lines = [r"\begin{threeparttable}", r"\small", r"\begin{tabular}{p{0.16\textwidth}p{0.38\textwidth}p{0.38\textwidth}}",
         r"\toprule", r" & Treatment equation ($\hat I_1$) & Outcome equation ($\hat I_2$) \\", r"\midrule"]
for key, title in (("A", "A. Predetermined"), ("B", "B. All candidates")):
    lines.append(rf"{title} & {listing(key, 'treatment')} & {listing(key, 'outcome')} \\ \addlinespace")
lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize",
          r"\item \textit{Notes:} Controls selected by the rigorous Lasso in each step of "
          r"post-double-selection, after partialling out log GDP per capita in 1995.",
          r"\end{tablenotes}", r"\end{threeparttable}"]
(TABLES / "table3_selected.tex").write_text("\n".join(lines) + "\n")

pd.set_option("display.width", 160)
print(est.drop(columns="p").round(3).to_string(index=False))
print(sel.to_string(index=False))
print(pd.DataFrame(fs).round(3).to_string(index=False))
