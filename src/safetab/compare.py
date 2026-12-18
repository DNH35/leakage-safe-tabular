"""Compare models on identical folds, and decide whether a gain is larger than fold noise."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from safetab.splits import Split

Metric = Callable[[np.ndarray, np.ndarray], float]


def predict_scores(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Positive-class probability for classifiers with ``predict_proba``, else ``predict``."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def cv_table(
    models: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: Sequence[float] | np.ndarray | pd.Series,
    splits: Sequence[Split],
    metric: Metric,
) -> pd.DataFrame:
    """Score every model on the same folds.

    ``models`` maps a name to an *unfitted* estimator or Pipeline; all preprocessing that learns
    from data belongs inside it so that it is refitted per fold. Each fold fits a fresh clone, so the
    estimators passed in are never modified.

    Returns a frame indexed by model name with columns ``mean``, ``std`` (ddof=1) and ``fold_0``,
    ``fold_1``, ... in the order of ``splits``. Keeping per-fold scores makes paired comparisons
    (:func:`gain_is_real`) possible.
    """
    y = np.asarray(y)
    out = {}
    for name, model in models.items():
        scores = np.array(
            [metric(y[va], predict_scores(clone(model).fit(X.iloc[tr], y[tr]), X.iloc[va])) for tr, va in splits],
            dtype=float,
        )
        out[name] = {
            "mean": scores.mean(),
            "std": scores.std(ddof=1),
            **{f"fold_{k}": v for k, v in enumerate(scores)},
        }
    return pd.DataFrame.from_dict(out, orient="index")


def gain_is_real(
    new_scores: Sequence[float] | np.ndarray,
    old_scores: Sequence[float] | np.ndarray,
    lower_is_better: bool = True,
    z: float = 2.0,
) -> bool:
    """True if ``new`` beats ``old`` by more than ``z`` standard errors of the *paired* difference.

    Both inputs are per-fold scores on the same folds. Pairing cancels the fold-to-fold variation
    that both models share, which comparing two means with their own standard deviations ignores.
    """
    d = np.asarray(old_scores, float) - np.asarray(new_scores, float)
    if not lower_is_better:
        d = -d
    se = d.std(ddof=1) / np.sqrt(len(d))
    return bool(d.mean() > z * se) if se > 0 else bool(d.mean() > 0)
