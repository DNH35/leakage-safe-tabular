"""Repeat borrowers: deployment is new customers, so validation must hold out whole customers.

A customer's applications share a hidden risk. Under a row-level split, a target encoding of
``customer_id`` reads that risk from the customer's other loans and looks excellent; for a customer
never seen before it can only return the prior.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from safetab.encoding import oof_target_encode
from safetab.metrics import log_loss
from safetab.splits import Split, make_splits


def _model() -> Pipeline:
    # Unweighted logistic regression: its probabilities are calibrated, which a log-loss (and any
    # pricing built on the probability) needs. Reweighting the minority class would break that.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _features(df: pd.DataFrame, purposes: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(
        {
            "log_income": np.log(df["income"]),
            "log_amount": np.log(df["amount"]),
            "ratio": np.log(df["amount"]) - np.log(df["income"]),
            "credit_score": df["credit_score"],
            "employment_years": df["employment_years"],
            "term": df["term"],
            "first_application": (df["application_number"] == 1).astype(int),
        },
        index=df.index,
    )
    dummies = pd.get_dummies(df["purpose"], prefix="purpose", dtype=float)
    return X.join(dummies.reindex(columns=[f"purpose_{p}" for p in purposes], fill_value=0.0))


def _oof_log_loss(model: Pipeline, X: pd.DataFrame, y: np.ndarray, splits: list[Split]) -> float:
    oof = np.empty(len(y))
    for tr, va in splits:
        oof[va] = clone(model).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    return log_loss(y, oof)


def naive(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Adds an out-of-fold target encoding of ``customer_id``; validated with a row-level split."""
    purposes = sorted(train["purpose"].unique())
    y = train["default"].to_numpy()
    oof = np.empty(len(train))
    for tr, va in make_splits(train, "iid"):
        fit, val = train.iloc[tr], train.iloc[va]
        enc_tr, enc_va = oof_target_encode(fit["customer_id"], y[tr], val["customer_id"])
        X_tr = _features(fit, purposes).assign(customer_te=enc_tr)
        X_va = _features(val, purposes).assign(customer_te=enc_va)
        oof[va] = _model().fit(X_tr, y[tr]).predict_proba(X_va)[:, 1]
    enc_train, enc_test = oof_target_encode(train["customer_id"], y, test["customer_id"])
    model = _model().fit(_features(train, purposes).assign(customer_te=enc_train), y)
    proba = model.predict_proba(_features(test, purposes).assign(customer_te=enc_test))[:, 1]
    return proba, log_loss(y, oof)


def safe(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Logistic regression on borrower and loan features, validated with ``GroupKFold`` on customer."""
    purposes = sorted(train["purpose"].unique())
    X, y = _features(train, purposes), train["default"].to_numpy()
    estimate = _oof_log_loss(_model(), X, y, make_splits(train, "group", group_col="customer_id"))
    return _model().fit(X, y).predict_proba(_features(test, purposes))[:, 1], estimate
