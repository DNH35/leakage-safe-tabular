"""28-day demand forecast: only what is known on the forecast date may enter a feature or a backtest.

Yesterday's sales are the strongest predictor of today's, and a shuffled split rewards a lag-1
model handsomely. On the forecast date, however, the row 20 days ahead does not have yesterday's
sales: every lag must be at least as old as the forecast date. The honest design is a backtest from
past forecast origins with a direct multi-horizon model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from safetab.features import past_only_features
from safetab.metrics import poisson_deviance
from safetab.splits import make_splits

KEYS = ["store", "item"]


def _poisson_booster(max_iter: int = 400) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.03,
        max_iter=max_iter,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        categorical_features="from_dtype",
        random_state=0,
    )


def _as_categories(r: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    for c in KEYS:
        r[c] = r[c].astype(pd.CategoricalDtype(sorted(reference[c].unique())))
    return r


def naive(history: pd.DataFrame, future: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Lag-1/7/14 and 7-day mean features, scored by shuffled 5-fold CV.

    At deployment the lags pointing past the forecast date are unknown, so each one is carried
    forward from its last known value: the stale features the model will really see.
    """
    full = pd.concat([history, future], ignore_index=True).sort_values([*KEYS, "date"], ignore_index=True)
    full["series"] = full["store"] + "/" + full["item"]
    lags = past_only_features(full, "series", "date", "sales", lags=(1, 7, 14), windows=(7,))
    lags = lags.groupby(full["series"]).ffill()  # future rows: last value known on the forecast date
    X = _as_categories(
        full[[*KEYS, "promo"]].assign(dow=full["date"].dt.dayofweek, promo=full["promo"].astype(int)), full
    )
    X = X.join(lags)
    known = full["sales"].notna().to_numpy()
    X_hist, y_hist = X[known], full.loc[known, "sales"].to_numpy()
    scores = [
        poisson_deviance(y_hist[va], _poisson_booster().fit(X_hist.iloc[tr], y_hist[tr]).predict(X_hist.iloc[va]))
        for tr, va in make_splits(X_hist, "iid")
    ]
    pred = pd.Series(_poisson_booster().fit(X_hist, y_hist).predict(X[~known]), index=full.index[~known])
    # Map back to the row order of `future`.
    key = full.loc[~known, ["date", *KEYS]].assign(pred=pred.to_numpy())
    return future[["date", *KEYS]].merge(key, on=["date", *KEYS], how="left")["pred"].to_numpy(), float(np.mean(scores))


def _at_origin(origin: pd.Timestamp, rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Features for `rows` (dates >= origin) computed only from history before `origin`."""
    past = history[history["date"] < origin]
    w8 = past[past["date"] >= origin - pd.Timedelta(days=56)]
    w2 = past[past["date"] >= origin - pd.Timedelta(days=14)]
    r = rows[["date", *KEYS, "promo"]].copy()
    r["dow"] = r["date"].dt.dayofweek
    r = r.join(w8.groupby(KEYS)["sales"].mean().rename("level_8w"), on=KEYS)
    r = r.join(w2.groupby(KEYS)["sales"].mean().rename("level_2w"), on=KEYS)
    dow_level = w8.assign(dow=w8["date"].dt.dayofweek).groupby([*KEYS, "dow"])["sales"].mean()
    r = r.join(dow_level.rename("level_dow"), on=[*KEYS, "dow"])
    r = r.join(w8.groupby(KEYS)["promo"].mean().rename("promo_share_8w"), on=KEYS)
    r["ahead"] = (r["date"] - origin).dt.days
    doy = r["date"].dt.dayofyear
    r["season_s"], r["season_c"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    r["promo"] = r["promo"].astype(int)
    return _as_categories(r, history).drop(columns="date")


def _examples(origins: list[pd.Timestamp], history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    parts = []
    for origin in origins:
        rows = history[(history["date"] >= origin) & (history["date"] < origin + pd.Timedelta(days=horizon))]
        parts.append(_at_origin(origin, rows, history).assign(sales=rows["sales"].to_numpy()))
    return pd.concat(parts, ignore_index=True)


def _fit(examples: pd.DataFrame) -> HistGradientBoostingRegressor:
    return _poisson_booster().fit(examples.drop(columns="sales"), examples["sales"])


def safe(history: pd.DataFrame, future: pd.DataFrame, horizon: int = 28) -> tuple[np.ndarray, float]:
    """Direct multi-horizon Poisson model trained on (forecast origin, day ahead) examples.

    Features are recent levels (8 and 2 weeks, since levels drift), the same-weekday level, promo,
    season and days ahead, all computed from history before the origin. The estimate is a backtest:
    the most recent origin is held out and the model is trained on earlier origins only.
    """
    today = history["date"].max() + pd.Timedelta(days=1)
    origins = [today - pd.Timedelta(days=horizon * k) for k in range(1, 11)]
    held_out = _examples(origins[:1], history, horizon)
    backtest = _fit(_examples(origins[1:], history, horizon)).predict(held_out.drop(columns="sales"))
    estimate = poisson_deviance(held_out["sales"], backtest)
    model = _fit(_examples(origins, history, horizon))
    return model.predict(_at_origin(today, future, history)), estimate
