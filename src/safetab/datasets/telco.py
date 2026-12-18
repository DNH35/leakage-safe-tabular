"""IBM Telco customer churn (7,043 customers), downloaded on first use and cached locally."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import pandas as pd

TELCO_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def cache_dir() -> Path:
    """``$SAFETAB_DATA`` if set, else ``~/.cache/safetab``."""
    return Path(os.environ.get("SAFETAB_DATA", Path.home() / ".cache" / "safetab"))


def telco_churn(path: Path | None = None) -> pd.DataFrame:
    """Load the Telco churn table, cleaned.

    Downloads the public CSV once into :func:`cache_dir` (or reads ``path``). Cleaning: text columns
    stripped; ``TotalCharges`` parsed as float, its 11 blanks (all customers with ``tenure == 0``, not
    billed yet) set to 0; ``Churn`` mapped to 0/1.
    """
    path = path or cache_dir() / "telco_churn.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(TELCO_URL, headers={"User-Agent": "safetab"})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    df = pd.read_csv(path)
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].astype(str).str.strip()
    total = pd.to_numeric(df["TotalCharges"].replace("", None), errors="coerce")
    df["TotalCharges"] = total.fillna(0.0).astype(float)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df
