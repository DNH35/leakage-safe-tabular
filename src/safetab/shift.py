"""Adversarial validation: detect train/deployment shift and find the columns that cause it."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def adversarial_auc(A: pd.DataFrame, B: pd.DataFrame, seed: int = 0, n_splits: int = 5) -> float:
    """Out-of-fold ROC AUC of a classifier trained to tell rows of ``A`` (0) from rows of ``B`` (1).

    About 0.5 means the two tables look alike. Well above 0.5 means the model will meet rows unlike
    its training data (or a column means something different on the two sides); see
    :func:`drifting_columns` for which ones. Columns must be numeric, bool or NaN.
    """
    X = pd.concat([A, B], ignore_index=True)
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    oof = np.zeros(len(X))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        model = HistGradientBoostingClassifier(random_state=seed).fit(X.iloc[tr], y[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    return float(roc_auc_score(y, oof))


def drifting_columns(A: pd.DataFrame, B: pd.DataFrame, seed: int = 0, n_splits: int = 3) -> pd.Series:
    """Adversarial AUC of each column on its own, sorted from most to least shifted.

    A column near 0.5 is distributed alike in both tables. One far above 0.5 either drifts (time,
    a growing variable) or is recorded differently at deployment, which is the signature of a leak.
    """
    aucs = {c: adversarial_auc(A[[c]], B[[c]], seed=seed, n_splits=n_splits) for c in A.columns}
    return pd.Series(aucs).sort_values(ascending=False)
