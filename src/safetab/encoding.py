"""Out-of-fold target encoding for high-cardinality categoricals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def _shrunk_means(fit_cat: pd.Series, fit_y: pd.Series, apply_cat: pd.Series, smoothing: float) -> np.ndarray:
    prior = fit_y.mean()
    stats = fit_y.groupby(fit_cat.to_numpy()).agg(["sum", "count"])
    enc = (stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)
    return apply_cat.map(enc).fillna(prior).to_numpy(float)


def oof_target_encode(
    train_cat: Sequence[object] | pd.Series,
    y: Sequence[float] | np.ndarray | pd.Series,
    test_cat: Sequence[object] | pd.Series,
    n_splits: int = 5,
    smoothing: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Shrunk target encoding, computed out of fold on the training rows.

    ``enc(c) = (sum of y in c + smoothing * prior) / (count of c + smoothing)``

    Training rows are encoded with statistics from the *other* folds (shuffled K-fold), so a row
    never sees its own label; test rows use all training rows. Unseen categories get the prior.
    Small categories are pulled toward the prior, which makes this also a strong "shrunk group
    mean" baseline.

    Note: the out-of-fold scheme protects against a row seeing its own label. It does not make an
    entity ID useful for entities never seen in training; validate such features with a group split.

    Returns ``(train_encoded, test_encoded)`` as float arrays.
    """
    train_cat = pd.Series(train_cat).reset_index(drop=True)
    test_cat = pd.Series(test_cat).reset_index(drop=True)
    y = pd.Series(np.asarray(y, float))

    train_enc = np.empty(len(train_cat))
    for tr, va in KFold(n_splits, shuffle=True, random_state=seed).split(train_cat):
        train_enc[va] = _shrunk_means(train_cat.iloc[tr], y.iloc[tr], train_cat.iloc[va], smoothing)
    return train_enc, _shrunk_means(train_cat, y, test_cat, smoothing)
