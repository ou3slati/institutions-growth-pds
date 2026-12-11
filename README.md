# Institutions and growth after selection among high-dimensional controls

STAT 5200 final project. Estimates the association between protection against expropriation
risk and growth of GDP per capita, 1995–2019, for 59 former colonies, and compares how the
estimate, its standard error and the conclusion change with the way controls are chosen:

1. OLS with initial income only, and with hand-picked controls
2. Post-single-selection (Lasso on the outcome only, then OLS)
3. Post-double-selection (Belloni, Chernozhukov & Hansen, 2014)
4. Double/debiased ML with Lasso and random-forest learners (Chernozhukov et al., 2018)

The selection code is ported from my BCH (2014) replication,
[ou3slati/replication](https://github.com/ou3slati/replication).

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make all       # tests, data, Tables 1-5 (about 8 minutes), paper/main.pdf
```

`make test`, `make data`, `make estimate` and `make paper` run the steps separately.

## Data

Raw files are not committed. Save each in `data/raw/` under the name below (or edit
`RAW_FILES` in `config.py`); `python3 scripts/01_check_data.py` reports what is missing.

| File | Source |
|---|---|
| `pwt1001.xlsx` | Penn World Table 10.01 (Feenstra, Inklaar & Timmer, 2015) |
| `qog_std_cs.csv` | QoG Standard Dataset, cross-section, version Jan26 (`qog_std_cs_jan26.csv`) |
| `p5v2018.xls` | Polity5 annual time series (Marshall & Gurr, 2020) |
| `ajr_maketable.dta` | AJR (2012) *AER* reply data, openICPSR 112564 (`dataset used for final AER rebuttal Sept 11 2011.dta`) |

## Design

- **Sample:** AJR's 64 former colonies; 59 after dropping Bahamas, Guinea, Hong Kong, Malta and
  Sudan for missing controls (`data/processed/dropped_countries.csv`).
- **Outcome:** average annual growth of real GDP per capita, 1995–2019 (PWT `rgdpna/pop`), in %.
- **Treatment:** AJR protection against expropriation risk, 1985–95.
- **Always included:** log GDP per capita in 1995 (PWT `rgdpe/pop`).
- **Candidate controls:** 14 continuous controls as levels, squares and pairwise interactions,
  plus 8 region and colonizer indicators: p = 127 > n = 59. Set A (p = 52) keeps only
  predetermined terms; set B adds 1985–95 initial conditions. QoG reports 2022 values, so only its
  time-invariant or historical variables are used.
- **Identification:** selection on observables. Settler mortality has no first stage conditional
  on 1995 income, so there is no IV.

## Layout

```
config.py          paths, raw file names, growth window, seed, Lasso constants
pds/
  rlasso.py        rigorous Lasso: BCH penalty level and iterated loadings
  ols.py           OLS with HC3 standard errors
  estimators.py    fixed controls, single and double selection, always-included controls
  dml.py           double/debiased ML, repeated cross-fitting
scripts/
  01_check_data.py     verify raw inputs
  02_merge.py          merge on ISO3
  03_build_controls.py candidate controls, Table 1
  04_estimate.py       Tables 2-3, first stage
  05_sensitivity.py    Table 4
  06_montecarlo.py     Table 5
tests/test_pds.py
data/processed/    built by scripts
output/            CSV results; output/tables/ holds the LaTeX tables the paper reads
paper/             main.tex, sections/, references.bib
```

## Results

Every estimator gives a small association and every 95% CI includes zero; post-double-selection
gives 0.054 (SE 0.277) percentage points of annual growth per point of protection. Single
selection misses both controls that predict the treatment (Latin America, Spanish colonizer). In
a Monte Carlo calibrated to the data, double-selection CIs cover the truth in 95–96% of
replications, single selection in 80–89%.

## Conventions

- Every number in the paper comes from a script; tables are written to `output/tables/` and
  `\input` by the paper.
- The Lasso only selects; estimates come from OLS on the selected set. Penalty
  λ = 2c√n Φ⁻¹(1 − γ/2p), c = 1.1, γ = 0.05. Seed 5200.
- Random-forest DML estimates can differ in the third decimal across machines and scikit-learn
  versions; all other numbers reproduce exactly.
