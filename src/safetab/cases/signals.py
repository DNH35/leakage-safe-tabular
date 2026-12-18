"""Stock signals: overlapping labels and drifting levels make a shuffled split wildly optimistic.

Day ``d``'s 5-day forward return shares four days with day ``d + 1``'s. Under a shuffled split a
flexible model memorises near-duplicate neighbours across the fold boundary. Walk-forward folds with
an embargo of the label horizon, within-day ranks and a heavily regularised linear model give an
estimate that holds up on the following months.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from safetab.features import cross_sectional_rank
from safetab.metrics import mean_daily_ic
from safetab.splits import make_splits

FEATURES = ["mom_20", "rev_1", "vol_20", "value", "size", "beta_est"]
TARGET = "fwd_ret_5"


def naive(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Gradient boosting on raw feature levels, scored by shuffled 5-fold CV."""
    X, y = train[FEATURES], train[TARGET].to_numpy()

    def model() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=63, random_state=0)

    ics = [
        mean_daily_ic(train["day"].iloc[va], model().fit(X.iloc[tr], y[tr]).predict(X.iloc[va]), y[va])
        for tr, va in make_splits(train, "iid")
    ]
    return model().fit(X, y).predict(test[FEATURES]), float(np.mean(ics))


def safe(train: pd.DataFrame, test: pd.DataFrame, horizon: int = 5) -> tuple[np.ndarray, float]:
    """Ridge on within-day feature ranks, target demeaned within day, walk-forward with embargo.

    Only the order within a day matters for a long/short book, so the market's move is noise
    and is removed from the target; ranks make features comparable across volatility regimes.
    """
    X_train = cross_sectional_rank(train, "day", FEATURES)
    X_test = cross_sectional_rank(test, "day", FEATURES)
    y = (train[TARGET] - train.groupby("day")[TARGET].transform("mean")).to_numpy()
    ics = []
    for tr, va in make_splits(train, "time", n_splits=4, time_col="day", embargo=horizon):
        model = Ridge(alpha=100.0).fit(X_train.iloc[tr], y[tr])
        ics.append(mean_daily_ic(train["day"].iloc[va], model.predict(X_train.iloc[va]), train[TARGET].iloc[va]))
    return Ridge(alpha=100.0).fit(X_train, y).predict(X_test), float(np.mean(ics))
