"""Merge AJR, PWT, QoG and Polity5 for the 64-country AJR base sample. One row per country.

Outcome:   g = 100 * [ln(y_2019) - ln(y_1995)] / 24, y = real GDP per capita (PWT rgdpna/pop),
           i.e. average annual growth in percent.
Treatment: AJR average protection against expropriation risk, 1985-95 (`risk`).
Instrument: AJR log settler mortality (`logmort0`), plus Albouy-style alternatives for robustness.
Controls:  only variables fixed before 1995 or time-invariant. The QoG cross-section reports 2022
           values, so only its historical/time-invariant variables are used.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import GROWTH_END, GROWTH_START, PROCESSED, RAW

ISO_FIX = {"ZAR": "COD"}  # AJR uses the pre-1997 code for the DR Congo

# --- AJR (2012 reply data; 64 countries) ---------------------------------------------------
ajr = pd.read_stata(RAW / "ajr_maketable.dta")
ajr["iso3"] = ajr.shortnam.replace(ISO_FIX)
ajr = ajr.rename(columns={"longname": "country"})[
    ["iso3", "country", "risk", "logmort0", "logmortcap250", "logmortjam", "logmortnaval1",
     "latitude", "malfal94", "edes1975", "loggdp"]]

# --- PWT 10.01: growth, initial income, pre-1995 averages ---------------------------------
pwt = pd.read_excel(RAW / "pwt1001.xlsx", sheet_name="Data")
pwt = pwt[pwt.countrycode.isin(ajr.iso3)].set_index(["countrycode", "year"])
y_na = np.log(pwt.rgdpna / pwt["pop"])  # national-accounts series: for growth over time
y_pp = np.log(pwt.rgdpe / pwt["pop"])   # expenditure-side PPP series: for cross-country levels

T = GROWTH_END - GROWTH_START
pre = pwt.loc[pd.IndexSlice[:, GROWTH_START - 10:GROWTH_START - 1], :].groupby(level=0)
pop = pwt["pop"].unstack()
p = pd.DataFrame({
    "growth": 100 * (y_na.xs(GROWTH_END, level=1) - y_na.xs(GROWTH_START, level=1)) / T,
    "lny0": y_pp.xs(GROWTH_START, level=1),
    "hc0": pwt.hc.xs(GROWTH_START, level=1),
    "lnpop0": np.log(pop[GROWTH_START]),
    "popgr_pre": 100 * (np.log(pop[GROWTH_START - 1]) - np.log(pop[GROWTH_START - 10])) / 9,
    "inv_pre": pre.csh_i.mean(),
    "gov_pre": pre.csh_g.mean(),
    "open_pre": pre.csh_x.mean() - pre.csh_m.mean(),  # csh_m is negative in PWT
}).rename_axis("iso3").reset_index()

# --- QoG cross-section: historical / time-invariant variables only ------------------------
qog = pd.read_csv(RAW / "qog_std_cs.csv", low_memory=False)
qog = qog.rename(columns={"ccodealp": "iso3"})[
    ["iso3", "ccodecow", "al_ethnic2000", "al_religion2000", "sai_statehiste01",
     "wdi_area", "wdi_precip", "ht_colonial", "ht_region"]]
qog["lnarea"] = np.log(qog.pop("wdi_area"))

# --- Polity5: mean polity2 over the 10 years before the growth window (robustness only) ----
pol = pd.read_excel(RAW / "p5v2018.xls")
pol = (pol[pol.year.between(GROWTH_START - 10, GROWTH_START - 1)]
       .groupby("ccode").polity2.mean().rename("polity2_pre").reset_index()
       .rename(columns={"ccode": "ccodecow"}))

# --- Merge: AJR defines the sample; others are left-joined ---------------------------------
df = (ajr.merge(p, on="iso3", how="left")
         .merge(qog, on="iso3", how="left")
         .merge(pol, on="ccodecow", how="left"))
assert len(df) == 64 and df.iso3.is_unique

PROCESSED.mkdir(parents=True, exist_ok=True)
df.to_csv(PROCESSED / "merged.csv", index=False)
print(f"merged.csv: {df.shape[0]} countries x {df.shape[1]} columns")
print("missing values by column (nonzero):")
print(df.isna().sum()[lambda s: s > 0].to_string())
