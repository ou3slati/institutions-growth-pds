"""Build the candidate control set x_i and Table 1.

Raw controls are grouped. Continuous controls enter as levels, squares and pairwise interactions;
region and colonizer enter as dummies. Initial income (lny0) is not a candidate: it is always
included, as in any conditional-convergence growth regression (BCH's amelioration set).

The `initial` group is measured before 1995 but may itself reflect institutions (bad controls);
`predetermined` marks the groups that are time-invariant or historical.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PROCESSED, TABLES

# name: (label, group, source)
CONTINUOUS = {
    "latitude":         ("Absolute latitude", "geography", "AJR"),
    "malfal94":         ("Falciparum malaria index, 1994", "geography", "AJR"),
    "lnarea":           ("Log land area", "geography", "QoG (WDI)"),
    "wdi_precip":       ("Average precipitation (mm/yr)", "geography", "QoG (WDI)"),
    "edes1975":         ("Population of European descent, 1975 (\\%)", "history", "AJR"),
    "sai_statehiste01": ("State history index", "history", "QoG (Borcan et al.)"),
    "al_ethnic2000":    ("Ethnic fractionalization", "fractionalization", "QoG (Alesina et al.)"),
    "al_religion2000":  ("Religious fractionalization", "fractionalization", "QoG (Alesina et al.)"),
    "hc0":              ("Human capital index, 1995", "initial", "PWT"),
    "inv_pre":          ("Investment share of GDP, 1985--94", "initial", "PWT"),
    "gov_pre":          ("Government share of GDP, 1985--94", "initial", "PWT"),
    "open_pre":         ("Trade share of GDP, 1985--94", "initial", "PWT"),
    "popgr_pre":        ("Population growth, 1985--94 (\\%)", "initial", "PWT"),
    "lnpop0":           ("Log population, 1995", "initial", "PWT"),
}
REGIONS = {"latam": 2, "mena": 3, "ssa": 4, "asia": (7, 8), "caribbean": 10}  # base: Western offshoots
COLONIZERS = {"british": 5, "french": 6, "spanish": 2}                        # base: other / never
PREDETERMINED = {"geography", "history", "fractionalization", "region", "colonizer"}
CORE = {"growth": "Growth of real GDP per capita, 1995--2019 (\\%/yr)",
        "risk": "Protection against expropriation risk, 1985--95",
        "logmort0": "Log settler mortality",
        "lny0": "Log GDP per capita, 1995"}

df = pd.read_csv(PROCESSED / "merged.csv")
for name, code in REGIONS.items():
    df[name] = df.ht_region.isin(np.atleast_1d(code)).astype(float).where(df.ht_region.notna())
for name, code in COLONIZERS.items():
    df[name] = (df.ht_colonial == code).astype(float).where(df.ht_colonial.notna())
dummies = list(REGIONS) + list(COLONIZERS)

# --- Complete cases on everything used; log who drops and why ------------------------------
needed = list(CORE) + list(CONTINUOUS) + dummies
miss = df[needed].isna()
dropped = df.loc[miss.any(axis=1), ["iso3", "country"]].assign(
    missing=miss[miss.any(axis=1)].apply(lambda r: ", ".join(r.index[r]), axis=1))
df = df.loc[~miss.any(axis=1)].reset_index(drop=True)
dropped.to_csv(PROCESSED / "dropped_countries.csv", index=False)

# --- Expand: levels, squares, pairwise interactions of continuous; dummies as levels -------
LABELS = {**CORE, **{v: lab for v, (lab, _, _) in CONTINUOUS.items()},
          "latam": "Region: Latin America", "mena": "Region: N. Africa and Middle East",
          "ssa": "Region: Sub-Saharan Africa", "asia": "Region: South and South-East Asia",
          "caribbean": "Region: Caribbean", "british": "Colonizer: British",
          "french": "Colonizer: French", "spanish": "Colonizer: Spanish"}
pre = {v: g in PREDETERMINED for v, (_, g, _) in CONTINUOUS.items()}

cols, rows = {}, []
def add(name, values, group, kind, source, predetermined, label=None):
    cols[name] = values
    rows.append({"name": name, "label": label or LABELS[name], "group": group, "kind": kind,
                 "source": source, "predetermined": predetermined})

for v, (lab, grp, src) in CONTINUOUS.items():
    add(v, df[v], grp, "level", src, pre[v])
for v, (lab, grp, src) in CONTINUOUS.items():
    add(f"{v}^2", df[v] ** 2, grp, "square", src, pre[v], f"{lab}, squared")
for a, b in combinations(CONTINUOUS, 2):
    ga, gb = CONTINUOUS[a][1], CONTINUOUS[b][1]
    add(f"{a}*{b}", df[a] * df[b], ga if ga == gb else "interaction", "interaction",
        "constructed", pre[a] and pre[b], f"{LABELS[a]} $\\times$ {LABELS[b]}")
for v in REGIONS:
    add(v, df[v], "region", "dummy", "QoG (Hadenius-Teorell)", True)
for v in COLONIZERS:
    add(v, df[v], "colonizer", "dummy", "QoG (Hadenius-Teorell)", True)

X = pd.DataFrame(cols)
keep = (X.std() > 0).to_numpy()           # no constant columns in this sample
X, rows = X.loc[:, keep], [r for r, k in zip(rows, keep) if k]
dictionary = pd.DataFrame(rows)

analysis = pd.concat([df[["iso3", "country", "logmortcap250", "logmortjam", "polity2_pre"]
                         + list(CORE)], X], axis=1)
analysis.to_csv(PROCESSED / "analysis.csv", index=False)
dictionary.to_csv(PROCESSED / "control_dictionary.csv", index=False)

n, p = X.shape
print(f"n = {n} countries ({len(dropped)} dropped), p = {p} candidate controls "
      f"({dictionary.predetermined.sum()} predetermined); rank(X) = {np.linalg.matrix_rank(X.values)}")
print(dropped.to_string(index=False))

# --- Table 1: summary statistics of outcome, treatment, instrument, raw controls -----------
blocks =[("Outcome, treatment, instrument", list(CORE)),
          ("Candidate controls: geography and history",
           [v for v, (_, g, _) in CONTINUOUS.items() if g in {"geography", "history", "fractionalization"}]),
          ("Candidate controls: initial conditions",
           [v for v, (_, g, _) in CONTINUOUS.items() if g == "initial"]),
          ("Candidate controls: indicators", dummies)]

def fmt(x):
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.2f}"

lines = [r"\begin{threeparttable}", r"\begin{tabular}{lrrrr}", r"\toprule",
         r" & Mean & SD & Min & Max \\", r"\midrule"]
for title, vars_ in blocks:
    lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\")
    for v in vars_:
        s = df[v]
        lines.append(rf"\quad {LABELS[v]} &{fmt(s.mean())} & {fmt(s.std())} & {fmt(s.min())} & {fmt(s.max())} \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize",
          rf"\item \textit{{Notes:}} $n = {n}$ former colonies (AJR base sample, complete cases). "
          rf"The candidate set $x_i$ expands the {len(CONTINUOUS)} continuous controls into levels, "
          rf"squares and pairwise interactions and adds {len(dummies)} indicators: $p = {p}$. "
          r"Initial income is always included and is not a candidate.",
          r"\end{tablenotes}", r"\end{threeparttable}"]
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / "table1_summary.tex").write_text("\n".join(lines) + "\n")
print("wrote", TABLES / "table1_summary.tex")
