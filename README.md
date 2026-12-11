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
make estimate  # Tables 2-5 (about 6 minutes; DML repeats dominate)
make paper     # paper/main.pdf
```

## Data

Raw files are not committed. Download each into `data/raw/` under the name below, or edit
`RAW_FILES` in `config.py` to match your file names. `python3 scripts/01_check_data.py`
reports what is present.

| File | Source |
|---|---|
| `pwt1001.xlsx` | Penn World Table 10.01 (Feenstra, Inklaar & Timmer, 2015) |
| `qog_std_cs.csv` | QoG Standard Dataset, cross-section, version Jan26 (`qog_std_cs_jan26.csv`) |
| `p5v2018.xls` | Polity5 annual time series (Marshall & Gurr, 2020) |
| `ajr_maketable.dta` | AJR (2012) *AER* reply data, 64-country base sample (openICPSR 112564; file `dataset used for final AER rebuttal Sept 11 2011.dta`) |

## Sample and variables

- **Sample:** AJR's 64 former colonies; 59 after dropping countries with any missing control
  (`data/processed/dropped_countries.csv`: Bahamas, Guinea, Hong Kong, Malta, Sudan).
- **Outcome:** average annual growth of real GDP per capita, 1995–2019 (PWT `rgdpna/pop`), in %.
- **Treatment:** AJR protection against expropriation risk, 1985–95.
- **Always included:** log GDP per capita in 1995 (PWT `rgdpe/pop`).
- **Identification:** selection on observables. No IV: log settler mortality predicts
  expropriation risk unconditionally but not conditional on 1995 income, so it is not a
  usable instrument for growth conditional on initial income.
- **Candidate controls:** 14 continuous controls (geography, colonial history, fractionalization,
  1985–95 initial conditions) as levels, squares and pairwise interactions, plus 8 region and
  colonizer indicators: p = 127 > n = 59. The QoG cross-section reports 2022 values, so only its
  time-invariant or historical variables are used. `control_dictionary.csv` flags which controls
  are predetermined (52) and which are 1985–95 conditions that institutions may have affected (75).

## Layout

```
config.py          paths, raw file names, seed, Lasso constants
pds/
  rlasso.py        rigorous Lasso: BCH penalty level + iterated loadings
  ols.py           OLS with HC3 (or clustered) standard errors
  estimators.py    benchmark, single and double selection, with always-included controls
  dml.py           double/debiased ML, partially linear model, repeated cross-fitting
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

## Results so far

With n = 59, every estimator gives a small effect of expropriation risk on 1995-2019 growth,
conditional on 1995 income, and every 95% CI includes zero (Table 2). Post-double-selection
keeps Latin America and Spanish colonizer (treatment equation) and precipitation x state history
and South/South-East Asia (outcome equation); single selection keeps one outcome control and
misses both treatment-side controls. In a Monte Carlo calibrated to these data, double-selection
CIs cover at 95.7% versus 89.0% for single selection (80.2% with stronger confounding).

Random-forest DML estimates can differ in the third decimal across machines and scikit-learn
versions (e.g. -0.063 vs -0.064); all other numbers are exactly reproducible.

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
| Data merge, controls, Table 1 | done |
| Estimation, sensitivity, Monte Carlo | done |
| Paper | full draft (all sections, abstract) |
