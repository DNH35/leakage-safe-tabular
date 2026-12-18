"""Validation splits shaped like deployment.

A cross-validation estimate is only as honest as the resemblance between its validation folds and
the rows the model will meet in production. Pick the split from what a deployment row looks like:

| Deployment looks like            | kind           | Guards against                              |
|----------------------------------|----------------|---------------------------------------------|
| new i.i.d. rows                  | ``iid``        | nothing beyond sampling noise               |
| new entities (customers, stores) | ``group``      | an entity's rows on both sides of the split |
| future periods                   | ``time``       | training on the future                      |
| future, overlapping labels       | ``time`` + embargo | labels that straddle the fold boundary  |
| future rows of new entities      | ``time_group`` | both of the above                           |
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

Split = tuple[np.ndarray, np.ndarray]
SplitKind = Literal["iid", "group", "time", "time_group"]


def make_splits(
    df: pd.DataFrame,
    kind: SplitKind,
    n_splits: int = 5,
    time_col: str | None = None,
    group_col: str | None = None,
    embargo: float = 0,
    seed: int = 0,
) -> list[Split]:
    """Return ``[(train_positions, val_positions), ...]`` as integer arrays of row positions.

    ``iid``
        Shuffled K-fold.
    ``group``
        ``GroupKFold`` on ``group_col``: no group appears in both train and validation.
    ``time``
        Walk-forward. The sorted unique values of ``time_col`` are cut into ``n_splits + 1``
        consecutive blocks; fold ``k`` validates on block ``k + 1`` and trains on every row with
        ``time < first time of that block - embargo``. Nothing is shuffled.
    ``time_group``
        ``time``, and additionally every row whose group appears in the validation block is dropped
        from training (deployment = future rows of entities never seen before).

    ``embargo`` is in units of ``time_col``; set it to the label horizon when each label looks that
    many steps ahead, so no training label overlaps the validation period.
    """
    pos = np.arange(len(df))
    if kind == "iid":
        return list(KFold(n_splits, shuffle=True, random_state=seed).split(pos))
    if kind == "group":
        if group_col is None:
            raise ValueError("kind='group' needs group_col")
        return list(GroupKFold(n_splits).split(pos, groups=df[group_col].to_numpy()))
    if kind not in ("time", "time_group"):
        raise ValueError(f"unknown split kind {kind!r}")
    if time_col is None:
        raise ValueError(f"kind={kind!r} needs time_col")
    if kind == "time_group" and group_col is None:
        raise ValueError("kind='time_group' needs group_col")

    t = df[time_col].to_numpy()
    blocks = np.array_split(np.sort(np.unique(t)), n_splits + 1)
    splits = []
    for block in blocks[1:]:
        val = pos[np.isin(t, block)]
        train_mask = t < block[0] - embargo
        if kind == "time_group":
            g = df[group_col].to_numpy()
            train_mask &= ~np.isin(g, np.unique(g[val]))
        splits.append((pos[train_mask], val))
    return splits
