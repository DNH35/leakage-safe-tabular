"""Column audit: flag the properties of a table that decide how it must be validated and encoded."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

SENTINELS = (-1, -99, -999, 999, 9999, 99999, 999999)


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "categorical"


def _signal(s: pd.Series, y: pd.Series, kind: str) -> float:
    if kind == "categorical":
        # Leave-one-out category mean: an ID-like column cannot look perfect by memorising labels.
        key = s.astype(str)
        total, count = y.groupby(key).transform("sum"), y.groupby(key).transform("count")
        loo = ((total - y) / (count - 1)).where(count > 1)
        ok = loo.notna()
        rho = stats.spearmanr(loo[ok], y[ok]).statistic if ok.sum() > 10 else 0.0
    else:
        ok = s.notna()
        rho = stats.spearmanr(s[ok].astype(float), y[ok]).statistic
    return 0.0 if np.isnan(rho) else float(abs(rho))


def audit_columns(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """One row per feature column with descriptive statistics and a list of flags.

    Columns of the result:

    ``kind``           ``numeric``, ``bool`` or ``categorical``
    ``n_unique``       distinct non-missing values
    ``missing_frac``   fraction missing
    ``missing_gap``    ``|mean target where missing - mean target where present|`` (NaN if none missing)
    ``sentinel_frac``  numeric only: fraction of values in :data:`SENTINELS`
    ``signal``         ``|Spearman|`` with the target; for categoricals, of the leave-one-out category mean
    ``flags``          sorted list of:

    * ``id_like``: integer or categorical with ``n_unique >= 0.95 * rows``. Drop it or group-split on it.
    * ``high_cardinality``: categorical with more than 50 levels. Needs out-of-fold encoding.
    * ``informative_missing``: ``missing_gap > 0.25 * std(target)``. Add a missing indicator.
    * ``sentinel``: more than 0.5% sentinel values. Replace with NaN.
    * ``leak_suspect``: ``signal > 0.8``. Check that the value is known, with the same meaning, at
      prediction time.
    * ``collinear:<other>``: ``|Pearson| > 0.98`` with an earlier numeric column.
    """
    y = df[target].astype(float)
    n, y_std = len(df), y.std()
    rows, numeric_seen = {}, []
    for col in df.columns.drop(target):
        s = df[col]
        kind = _kind(s)
        miss = s.isna()
        gap = abs(y[miss].mean() - y[~miss].mean()) if 0 < miss.sum() < n else np.nan
        sentinel = float(s.isin(SENTINELS).mean()) if kind == "numeric" else 0.0
        signal = _signal(s, y, kind)
        n_unique = int(s.nunique())

        flags = []
        discrete = kind == "categorical" or pd.api.types.is_integer_dtype(s)
        if discrete and n_unique >= 0.95 * n:
            flags.append("id_like")
        elif kind == "categorical" and n_unique > 50:
            flags.append("high_cardinality")
        if not np.isnan(gap) and gap > 0.25 * y_std:
            flags.append("informative_missing")
        if sentinel > 0.005:
            flags.append("sentinel")
        if signal > 0.8:
            flags.append("leak_suspect")
        if kind == "numeric":
            for other in numeric_seen:
                pair = df[[col, other]].dropna()
                if len(pair) > 2 and abs(np.corrcoef(pair[col], pair[other])[0, 1]) > 0.98:
                    flags.append(f"collinear:{other}")
            numeric_seen.append(col)

        rows[col] = {
            "kind": kind,
            "n_unique": n_unique,
            "missing_frac": float(miss.mean()),
            "missing_gap": gap,
            "sentinel_frac": sentinel,
            "signal": signal,
            "flags": sorted(flags),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
