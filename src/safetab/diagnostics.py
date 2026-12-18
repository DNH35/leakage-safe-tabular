"""Error analysis on validation folds: worst slices and feature-group ablations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from safetab.compare import Metric, cv_table
from safetab.splits import Split


def slice_errors(
    errors: Sequence[float] | np.ndarray,
    by: Sequence[object] | pd.Series,
    min_count: int = 20,
) -> pd.DataFrame:
    """Mean per-row loss by slice, worst first.

    ``errors`` is a per-row loss (squared error, log loss, ...); ``by`` the slice key per row (a
    group, a binned target, a period). Returns ``count``, ``mean_error`` and ``lift`` (mean error over
    the overall mean error) for slices with at least ``min_count`` rows.
    """
    d = pd.DataFrame({"e": np.asarray(errors, float), "k": np.asarray(by)})
    table = d.groupby("k")["e"].agg(count="count", mean_error="mean")
    table["lift"] = table["mean_error"] / d["e"].mean()
    table.index.name = None
    return table[table["count"] >= min_count].sort_values("mean_error", ascending=False)


def group_ablation(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: Sequence[float] | np.ndarray | pd.Series,
    splits: Sequence[Split],
    metric: Metric,
    groups: Mapping[str, Sequence[str]],
) -> pd.Series:
    """Change in mean CV metric when each feature group is removed, on the same splits.

    Returns ``metric(without group) - metric(with everything)`` per group, sorted by absolute size.
    For a loss, a large positive value means the group matters, either because it carries signal or
    because it leaks; a suspiciously large one deserves the question "is this known at prediction
    time?".
    """
    base = cv_table({"all": model}, X, y, splits, metric)["mean"].iloc[0]
    change = {
        name: cv_table({name: model}, X.drop(columns=list(cols)), y, splits, metric)["mean"].iloc[0] - base
        for name, cols in groups.items()
    }
    s = pd.Series(change)
    return s.reindex(s.abs().sort_values(ascending=False).index)
