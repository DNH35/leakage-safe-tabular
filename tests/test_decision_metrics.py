import numpy as np
import pandas as pd
import pytest
from scipy import stats

from safetab import bayes_threshold, best_threshold, calibration_table
from safetab.metrics import log_loss, mean_daily_ic, poisson_deviance, rmsle


def test_best_threshold_matches_brute_force_and_bayes_rule():
    rng = np.random.default_rng(0)
    proba = rng.random(3000).round(3)
    y = (rng.random(3000) < proba).astype(int)

    def cost(t: float) -> int:
        pred = proba >= t
        return 5 * np.sum(pred & (y == 0)) + 1 * np.sum(~pred & (y == 1))

    got = best_threshold(y, proba, cost_fp=5, cost_fn=1)
    options = np.r_[np.unique(proba), np.inf]
    assert got == options[np.argmin([cost(t) for t in options])]
    assert got == pytest.approx(bayes_threshold(5, 1), abs=0.06)
    assert best_threshold(np.array([0, 0]), np.array([0.2, 0.9]), 1, 1) == np.inf


def test_calibration_table_on_calibrated_probabilities():
    rng = np.random.default_rng(1)
    proba = rng.random(5000)
    y = (rng.random(5000) < proba).astype(int)
    got = calibration_table(y, proba, 10)
    assert list(got.columns) == ["n", "mean_pred", "observed", "se"] and len(got) == 10
    assert got["n"].sum() == 5000 and got["mean_pred"].is_monotonic_increasing
    assert np.all(np.abs(got["observed"] - got["mean_pred"]) < 4 * got["se"] + 0.01)


def test_metrics_against_references():
    y, p = np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.6, 0.3])
    assert log_loss(y, p) == pytest.approx(-np.mean(np.log([0.9, 0.8, 0.6, 0.7])))
    assert rmsle([np.e - 1], [np.e**2 - 1]) == pytest.approx(1.0)
    assert poisson_deviance([2.0, 0.0], [2.0, 1.0]) == pytest.approx(1.0)


def test_mean_daily_ic_matches_per_day_spearman():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(5), 40)
    score, target = rng.normal(size=200), rng.normal(size=200)
    target += 0.5 * score
    expected = np.mean([stats.spearmanr(score[day == d], target[day == d]).statistic for d in range(5)])
    assert mean_daily_ic(pd.Series(day), score, target) == pytest.approx(expected)
