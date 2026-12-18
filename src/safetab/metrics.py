"""Metrics used by the case studies (plain numpy, no estimator dependencies)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

ArrayLike = Sequence[float] | np.ndarray | pd.Series


def rmsle(y: ArrayLike, pred: ArrayLike) -> float:
    """Root mean squared log error: RMSE of ``log1p`` values, i.e. a relative error."""
    diff = np.log1p(np.asarray(pred, float)) - np.log1p(np.asarray(y, float))
    return float(np.sqrt(np.mean(diff**2)))


def poisson_deviance(y: ArrayLike, mu: ArrayLike) -> float:
    """Mean Poisson deviance for count targets; ``mu`` is clipped at 1e-9."""
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), 1e-9, None)
    ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return float(np.mean(2 * (ylogy - (y - mu))))


def log_loss(y: ArrayLike, p: ArrayLike) -> float:
    """Binary cross-entropy; probabilities are clipped to [1e-9, 1 - 1e-9]."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def mean_daily_ic(day: ArrayLike, score: ArrayLike, target: ArrayLike) -> float:
    """Rank information coefficient: Spearman(score, target) within each day, averaged over days."""
    d = pd.DataFrame({"day": np.asarray(day), "s": np.asarray(score, float), "y": np.asarray(target, float)})
    ranks = d.groupby("day")[["s", "y"]].rank()
    centred = ranks - ranks.groupby(d["day"]).transform("mean")
    sums = (
        pd.DataFrame(
            {
                "sy": centred["s"] * centred["y"],
                "ss": centred["s"] ** 2,
                "yy": centred["y"] ** 2,
            }
        )
        .groupby(d["day"])
        .sum()
    )
    return float((sums["sy"] / np.sqrt(sums["ss"] * sums["yy"])).mean())
