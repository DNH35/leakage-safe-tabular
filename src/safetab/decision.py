"""From probabilities to decisions: calibration checks and cost-optimal thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safetab.metrics import ArrayLike


def calibration_table(y: ArrayLike, proba: ArrayLike, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table over quantile bins of ``proba``.

    One row per bin (duplicate edges dropped) with ``n``, ``mean_pred``, ``observed`` (event rate)
    and ``se``, the binomial standard error of ``observed``. A calibrated model has
    ``|observed - mean_pred|`` within a couple of ``se`` in every bin.
    """
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(proba, float)})
    out = (
        d.groupby(pd.qcut(d["p"], n_bins, duplicates="drop"), observed=True)
        .agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
        .reset_index(drop=True)
    )
    out["se"] = np.sqrt(out["observed"] * (1 - out["observed"]) / out["n"])
    return out


def best_threshold(y: ArrayLike, proba: ArrayLike, cost_fp: float, cost_fn: float) -> float:
    """Threshold ``t`` (act when ``proba >= t``) minimising ``cost_fp * FP + cost_fn * FN``.

    The thresholds tried are the distinct values of ``proba`` plus ``inf`` ("never act"); ties go to the
    smallest threshold. Runs in ``O(n log n)`` with one sort and cumulative sums.
    """
    y, proba = np.asarray(y, float), np.asarray(proba, float)
    thresholds = np.r_[np.unique(proba), np.inf]
    order = np.argsort(proba)
    p_sorted, y_sorted = proba[order], y[order]
    below = np.searchsorted(p_sorted, thresholds, side="left")  # rows predicted negative
    fn = np.r_[0, np.cumsum(y_sorted)][below]
    fp = (len(y) - y.sum()) - (below - fn)
    return float(thresholds[np.argmin(cost_fn * fn + cost_fp * fp)])


def bayes_threshold(cost_fp: float, cost_fn: float) -> float:
    """Cost-optimal threshold for *calibrated* probabilities: ``cost_fp / (cost_fp + cost_fn)``.

    When :func:`best_threshold` on held-out data lands far from this, the probabilities are
    miscalibrated or the costs are mis-specified.
    """
    return cost_fp / (cost_fp + cost_fn)
