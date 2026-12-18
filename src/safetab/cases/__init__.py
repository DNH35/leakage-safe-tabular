"""Reference pipelines for the four simulated case studies, each in a naive and a safe version.

Every pipeline sees only the training table and the deployment rows and returns
``(predictions, cv_estimate)``. :func:`evaluate` then scores the predictions against the simulated
truth, which also measures how far the pipeline's own validation estimate was from reality.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from safetab import datasets
from safetab.cases import demand, houses, loans, signals
from safetab.datasets import SimulatedCase
from safetab.metrics import log_loss, mean_daily_ic, poisson_deviance, rmsle

Approach = Literal["naive", "safe"]
Pipeline = Callable[[SimulatedCase], tuple[np.ndarray, float]]


@dataclass(frozen=True)
class CaseStudy:
    name: str
    metric: str
    lower_is_better: bool
    simulate: Callable[[int], SimulatedCase]
    score: Callable[[SimulatedCase, np.ndarray], float]
    pipelines: dict[str, Pipeline]
    naive_description: str
    safe_description: str


@dataclass(frozen=True)
class Evaluation:
    case: str
    approach: str
    seed: int
    cv_estimate: float
    deployment_score: float

    @property
    def estimate_error(self) -> float:
        """``cv_estimate - deployment_score``: how wrong the validation number was."""
        return self.cv_estimate - self.deployment_score


CASES: dict[str, CaseStudy] = {
    "houses": CaseStudy(
        name="houses",
        metric="RMSLE",
        lower_is_better=True,
        simulate=datasets.houses,
        score=lambda c, p: rmsle(c.test_target, p),
        pipelines={
            "naive": lambda c: houses.naive(c.train, c.test),
            "safe": lambda c: houses.safe(c.train, c.test),
        },
        naive_description="all columns, shuffled K-fold",
        safe_description="leak dropped, de-trended, latest-months holdout",
    ),
    "demand": CaseStudy(
        name="demand",
        metric="Poisson deviance",
        lower_is_better=True,
        simulate=datasets.store_demand,
        score=lambda c, p: poisson_deviance(c.test_target, p),
        pipelines={
            "naive": lambda c: demand.naive(c.train, c.test),
            "safe": lambda c: demand.safe(c.train, c.test, c.horizon),
        },
        naive_description="lag-1/7/14 features, shuffled K-fold",
        safe_description="direct model from forecast origins, backtest",
    ),
    "loans": CaseStudy(
        name="loans",
        metric="log loss",
        lower_is_better=True,
        simulate=datasets.loan_applications,
        score=lambda c, p: log_loss(c.test_target, p),
        pipelines={
            "naive": lambda c: loans.naive(c.train, c.test),
            "safe": lambda c: loans.safe(c.train, c.test),
        },
        naive_description="customer-ID target encoding, row-level K-fold",
        safe_description="no ID features, GroupKFold on customer",
    ),
    "signals": CaseStudy(
        name="signals",
        metric="mean daily rank IC",
        lower_is_better=False,
        simulate=datasets.stock_panel,
        score=lambda c, p: mean_daily_ic(c.test["day"], p, c.test_target),
        pipelines={
            "naive": lambda c: signals.naive(c.train, c.test),
            "safe": lambda c: signals.safe(c.train, c.test, c.horizon),
        },
        naive_description="boosting on raw levels, shuffled K-fold",
        safe_description="within-day ranks, ridge, walk-forward + embargo",
    ),
}


def evaluate(name: str, approach: Approach, seed: int) -> Evaluation:
    """Simulate world ``seed`` of case ``name``, run one pipeline and score it on the truth."""
    study = CASES[name]
    case = study.simulate(seed)
    pred, estimate = study.pipelines[approach](case)
    pred = np.asarray(pred, float)
    if pred.shape != (len(case.test),) or not np.isfinite(pred).all():
        raise ValueError(f"{name}/{approach}: expected {len(case.test)} finite predictions, got shape {pred.shape}")
    return Evaluation(name, approach, seed, float(estimate), study.score(case, pred))


def compare(name: str, seeds: Iterable[int] = (700, 701, 702)) -> pd.DataFrame:
    """Naive and safe pipelines of one case over several worlds, one row per (approach, seed).

    Columns: ``cv_estimate``, ``deployment`` (score on the simulated truth) and ``estimate_error``.
    """
    rows = []
    for seed in seeds:
        for approach in ("naive", "safe"):
            e = evaluate(name, approach, seed)
            rows.append(
                {
                    "approach": approach,
                    "seed": seed,
                    "cv_estimate": e.cv_estimate,
                    "deployment": e.deployment_score,
                    "estimate_error": e.estimate_error,
                }
            )
    return pd.DataFrame(rows).set_index(["approach", "seed"]).sort_index()
