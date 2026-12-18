"""Feature builders that cannot look ahead: past-only lags and cross-sectional ranks."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def past_only_features(
    df: pd.DataFrame,
    entity: str,
    time: str,
    col: str,
    lags: Sequence[int] = (1, 7),
    windows: Sequence[int] = (7, 28),
    min_lag: int = 1,
) -> pd.DataFrame:
    """Lags and trailing means of ``col`` per entity, using only values known ``min_lag`` steps ago.

    For each row (one row per entity per time step, ordered by ``time`` within an entity):

    * ``lag_{L}``: the value ``L`` rows earlier;
    * ``roll_mean_{W}``: the mean of the ``W`` values ending ``min_lag`` rows earlier
      (rows ``t - min_lag - W + 1 .. t - min_lag``). NaN until the full window exists.

    When forecasting ``h`` steps ahead the last ``h - 1`` values are unknown at prediction time, so set
    ``min_lag = h``. A lag below ``min_lag`` raises ``ValueError`` rather than silently leaking.
    Returns a frame aligned with ``df.index``.
    """
    if any(lag < min_lag for lag in lags):
        raise ValueError(f"lags {tuple(lags)} include values below min_lag={min_lag}: unknown at prediction time")
    ordered = df.sort_values([entity, time])
    grouped = ordered.groupby(entity, sort=False)[col]
    out = pd.DataFrame(index=ordered.index)
    for lag in lags:
        out[f"lag_{lag}"] = grouped.shift(lag)
    for w in windows:
        out[f"roll_mean_{w}"] = grouped.transform(lambda s, w=w: s.shift(min_lag).rolling(w, min_periods=w).mean())
    return out.loc[df.index]


def cross_sectional_rank(df: pd.DataFrame, time: str, cols: Sequence[str]) -> pd.DataFrame:
    """Percentile rank of each column within each timestamp, centred to (-0.5, 0.5].

    Ties are averaged. Ranks keep the *relative* ordering of entities at a point in time, which
    survives drift in absolute levels (a market-wide volatility regime, a size variable that grows
    over time) that would otherwise put deployment rows outside the training range.
    """
    return df.groupby(time)[list(cols)].rank(pct=True) - 0.5
