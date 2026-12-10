"""Check that every raw input is in data/raw/ and report its shape. Exits 1 if any is missing."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW, RAW_FILES

READERS = {".csv": pd.read_csv, ".xlsx": lambda f: pd.read_excel(f, sheet_name="Data"),
           ".xls": pd.read_excel, ".dta": pd.read_stata}

missing = [f for f in RAW_FILES if not (RAW / f).exists()]
for f, source in RAW_FILES.items():
    if f in missing:
        print(f"MISSING {f}\n        get it from: {source}")
    else:
        print(f"ok      {f} {READERS[Path(f).suffix](RAW / f).shape}")
sys.exit(1 if missing else 0)
