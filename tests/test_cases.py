"""End-to-end checks of the case studies.

Fast tests run every pipeline on a small world. Slow tests play three full-size worlds per case and
check both the deployment score and how close each pipeline's own CV estimate came to it.
"""

import numpy as np
import pandas as pd
import pytest

from safetab import datasets
from safetab.cases import CASES, compare
from safetab.datasets import SimulatedCase
from safetab.metrics import log_loss, poisson_deviance

SEEDS = (700, 701, 702)

SMALL_WORLDS = {
    "houses": lambda: datasets.houses(1, n_train=800, n_test=300),
    "demand": lambda: datasets.store_demand(1, n_stores=2, n_items=3, n_days=320),
    "loans": lambda: datasets.loan_applications(1, n_customers=400),
    "signals": lambda: datasets.stock_panel(1, n_stocks=30, n_days=260, test_days=60),
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("approach", ["naive", "safe"])
def test_pipeline_returns_one_finite_prediction_per_row(name: str, approach: str):
    case = SMALL_WORLDS[name]()
    pred, estimate = CASES[name].pipelines[approach](case)
    pred = np.asarray(pred, float)
    assert pred.shape == (len(case.test),) and np.isfinite(pred).all()
    assert np.isfinite(estimate)
    assert np.isfinite(CASES[name].score(case, pred))


def test_simulated_cases_hide_the_target_from_test():
    for make in SMALL_WORLDS.values():
        case: SimulatedCase = make()
        assert len(case.test_target) == len(case.test)
        assert set(case.test.columns) < set(case.train.columns)


def seasonal_naive(history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """Mean of the last four same-weekday values per store x item."""
    last = history[history["date"] > history["date"].max() - pd.Timedelta(days=28)]
    level = last.assign(dow=last["date"].dt.dayofweek).groupby(["store", "item", "dow"])["sales"].mean()
    keys = future.assign(dow=future["date"].dt.dayofweek)[["store", "item", "dow"]]
    return level.reindex(pd.MultiIndex.from_frame(keys)).to_numpy()


@pytest.fixture(scope="module", params=list(CASES))
def results(request) -> tuple[str, pd.DataFrame]:
    return request.param, compare(request.param, SEEDS)


@pytest.mark.slow
def test_safe_estimate_tracks_deployment_and_naive_does_not(results):
    name, table = results
    safe_err = table.loc["safe", "estimate_error"].abs()
    naive_err = table.loc["naive", "estimate_error"].abs()
    assert (safe_err < naive_err).all(), table
    deployment = table.loc["safe", "deployment"]
    if name == "demand":
        assert (safe_err / deployment < 0.12).all(), table
    else:
        assert (safe_err < 0.03).all(), table
    if name == "loans":
        optimism = -table.loc["safe", "estimate_error"]
        assert optimism.mean() < 0.02, table


@pytest.mark.slow
def test_safe_pipeline_beats_naive_at_deployment(results):
    name, table = results
    safe, naive = table.loc["safe", "deployment"].mean(), table.loc["naive", "deployment"].mean()
    assert (safe < naive) if CASES[name].lower_is_better else (safe > naive), table


@pytest.mark.slow
def test_safe_pipeline_clears_baselines(results):
    name, table = results
    safe = table.loc["safe", "deployment"]
    if name == "houses":
        assert safe.mean() < 0.21
    elif name == "demand":
        ratios = []
        for seed in SEEDS:
            case = datasets.store_demand(seed)
            ratios.append(safe[seed] / poisson_deviance(case.test_target, seasonal_naive(case.train, case.test)))
        assert np.mean(ratios) < 0.75, ratios
    elif name == "loans":
        ratios = []
        for seed in SEEDS:
            case = datasets.loan_applications(seed)
            prior = log_loss(case.test_target, np.full(len(case.test), case.train["default"].mean()))
            ratios.append(safe[seed] / prior)
        assert np.mean(ratios) < 0.80, ratios
    else:
        assert safe.mean() > 0.03
