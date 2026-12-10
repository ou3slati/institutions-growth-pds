"""Paths, raw file names, and constants shared by every script. Edit RAW_FILES to match your downloads."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"

# Raw inputs: file name in data/raw/ -> where to get it. Names change across releases.
RAW_FILES = {
    "pwt1001.xlsx": "Penn World Table 10.01, https://www.rug.nl/ggdc/productivity/pwt/",
    "qog_std_cs.csv": "QoG Standard Dataset, cross-section, https://www.gu.se/en/quality-government/qog-data",
    "p5v2018.xls": "Polity5 annual time series, https://www.systemicpeace.org/inscrdata.html",
    "ajr_maketable.dta": "AJR (2001) replication data (settler mortality), Daron Acemoglu's data page",
}

SEED = 5200
LASSO_C, LASSO_GAMMA = 1.1, 0.05  # BCH (2014) recommended penalty constants
