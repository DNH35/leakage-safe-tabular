"""House prices: validate on the latest months and drop the column that changes meaning at deployment.

``assessed_value`` correlates almost perfectly with ``price`` in training because counties reassess a
house when it sells. For listings it is a years-old assessment. A random split cannot notice: the
column means the same thing in every fold. Adversarial validation between train and test, or the
question "is this value known, with this meaning, before the sale?", exposes it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from safetab.encoding import oof_target_encode
from safetab.metrics import rmsle
from safetab.splits import make_splits

CONDITION_ORDER = {"poor": 0, "fair": 1, "good": 2, "excellent": 3}


def _booster(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=700, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed
    )


def naive(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Gradient boosting on log price with every raw column, scored by shuffled 5-fold CV."""
    raw = train.columns.drop(["price", "house_id"])

    def matrix(df: pd.DataFrame) -> pd.DataFrame:
        X = df[raw].copy()
        X["neighborhood"] = X["neighborhood"].astype(pd.CategoricalDtype(sorted(train["neighborhood"].unique())))
        X["condition"] = X["condition"].map(CONDITION_ORDER)
        X["has_pool"] = X["has_pool"].astype(int)
        return X

    def model() -> HistGradientBoostingRegressor:
        return _booster().set_params(categorical_features="from_dtype")

    X, y = matrix(train), np.log(train["price"].to_numpy())
    scores = [
        rmsle(train["price"].iloc[va], np.exp(model().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])))
        for tr, va in make_splits(train, "iid")
    ]
    return np.exp(model().fit(X, y).predict(matrix(test))), float(np.mean(scores))


def _features(df: pd.DataFrame, hood_enc: np.ndarray) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["log_sqft"] = np.log(df["sqft"].replace(0, np.nan))
    X["log_lot"] = np.log(df["lot_sqft"].replace(999999, np.nan))
    X["year_built"] = df["year_built"].replace(0, np.nan)
    X["bedrooms"], X["bathrooms"] = df["bedrooms"], df["bathrooms"]
    X["condition"] = df["condition"].map(CONDITION_ORDER)
    X["has_pool"] = df["has_pool"].astype(int)
    X["garage_sqft"] = df["garage_sqft"]
    X["has_garage"] = df["garage_sqft"].notna().astype(int)
    X["hood"] = hood_enc
    return X


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    # Trees cannot extrapolate `month` beyond the training range, so a linear market trend is
    # removed first, the residual is boosted, and the trend is added back for later months.
    y = np.log(train["price"].to_numpy())
    trend = Ridge(alpha=1.0).fit(train[["month"]], y).coef_[0]
    resid = y - trend * train["month"].to_numpy()
    hood_tr, hood_te = oof_target_encode(train["neighborhood"], resid, test["neighborhood"], smoothing=10)
    model = _booster().fit(_features(train, hood_tr), resid)
    return np.exp(model.predict(_features(test, hood_te)) + trend * test["month"].to_numpy())


def safe(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Leak column dropped, sentinels to NaN, shrunk neighbourhood encoding, de-trended target.

    Validation mirrors deployment: fit on earlier months, score on the latest 20% of months.
    """
    latest = train["month"] >= train["month"].quantile(0.8)
    estimate = rmsle(train.loc[latest, "price"], _fit_predict(train[~latest], train[latest]))
    return _fit_predict(train, test), estimate
