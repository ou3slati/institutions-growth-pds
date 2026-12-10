# Institutions and development after selection among high-dimensional controls

STAT 5200 final project. Estimates the effect of institutional quality on development
across countries, and compares how the estimate, its standard error, and the conclusion change
with the way controls are chosen:

1. OLS with a hand-picked control set (benchmark)
2. Post-single-selection (Lasso on the outcome only, then OLS)
3. Post-double-selection (Belloni, Chernozhukov & Hansen, 2014)
4. Double/debiased ML with cross-fitting (Chernozhukov et al., 2018)

The estimators are ported from my BCH (2014) replication,
[ou3slati/replication](https://github.com/ou3slati/replication), where they reproduce the
paper's Monte Carlo results.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make test      # unit tests, a few seconds
make data      # check raw files, merge, build controls (Table 1)
make estimate  # Tables 2-5
make paper     # paper/main.pdf
```

## Data

Raw files are not committed. Download each into `data/raw/` under the name below, or edit
`RAW_FILES` in `config.py` to match your file names. `python3 scripts/01_check_data.py`
reports what is present.

| File | Source |
|---|---|
| `pwt1001.xlsx` | Penn World Table 10.01 (Feenstra, Inklaar & Timmer, 2015) |
| `qog_std_cs.csv` | Quality of Government Standard Dataset, cross-section |
| `p5v2018.xls` | Polity5 annual time series (Marshall & Gurr, 2020) |
| `ajr_maketable.dta` | Acemoglu, Johnson & Robinson (2001) replication data |

## Layout

```
config.py          paths, raw file names, seed, Lasso constants
pds/
  rlasso.py        rigorous Lasso: BCH penalty level + iterated loadings
  ols.py           OLS with HC3 (or clustered) standard errors
  estimators.py    benchmark, all controls, single selection, double selection
scripts/
  01_check_data.py     verify raw inputs
  02_merge.py          merge on ISO3, log dropped countries
  03_build_controls.py candidate control set, Table 1
  04_estimate.py       Tables 2-3
  05_sensitivity.py    Table 4
  06_montecarlo.py     Table 5
tests/test_pds.py
data/raw/          downloads (git-ignored)
data/processed/    built by scripts
output/tables/     LaTeX tables, read by the paper
paper/             main.tex, sections/, references.bib
```

## Conventions

- Every number in the paper comes from a script; tables are written to `output/tables/` and
  `\input` by the paper, never typed by hand.
- One script per step, run in numbered order. Seed: `config.SEED = 5200`.
- Lasso selects controls only; all estimates come from OLS on the selected set.
- Penalty: λ = 2c√n Φ⁻¹(1 − γ/2p), c = 1.1, γ = 0.05 (BCH 2014).

## Status

| Step | State |
|---|---|
| Estimator library + tests | done (ported, tested) |
| Data merge, controls, Table 1 | stub |
| Estimation, sensitivity, Monte Carlo | stub |
| Paper | skeleton |
