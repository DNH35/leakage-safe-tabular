"""Loan defaults with repeat borrowers; deployment is customers never lent to before."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safetab.datasets._case import SimulatedCase

PURPOSES = ["car", "home", "education", "medical", "business", "other"]


def loan_applications(seed: int = 0, n_customers: int = 4000, test_fraction: float = 0.4) -> SimulatedCase:
    """Simulate 4 to 14 applications per customer; a hidden per-customer risk drives default.

    Columns: ``customer_id``, ``application_number`` (1 = first), ``income``, ``employment_years``,
    ``credit_score``, ``amount``, ``purpose``, ``term``, ``default`` (train only). A random
    ``test_fraction`` of customers is held out entirely: every one of their applications is in
    ``test`` and none is in ``train``.
    """
    rng = np.random.default_rng(seed)
    risk = rng.normal(0, 2.0, n_customers)
    income = np.exp(rng.normal(10.9, 0.5, n_customers) - 0.1 * risk).round(-2)
    employment_years = rng.gamma(2, 3, n_customers).round(1)
    credit_score = np.clip(690 - 30 * risk + rng.normal(0, 55, n_customers), 300, 850).round()
    n_apps = rng.integers(4, 15, n_customers)
    purpose_effect = np.array([0, -0.3, 0.1, 0.5, 0.6, 0.2])
    rows = []
    for c in range(n_customers):
        for k in range(n_apps[c]):
            amount = float(np.exp(rng.normal(9.3, 0.6)).round(-2))
            purpose = rng.choice(len(PURPOSES), p=[0.25, 0.2, 0.15, 0.1, 0.15, 0.15])
            term = rng.choice([12, 36, 60])
            logit = (
                -3.0
                + 1.0 * risk[c]
                + 0.6 * (np.log(amount) - np.log(income[c]) + 1.6)
                + purpose_effect[purpose]
                + 0.006 * (term - 36)
                - 0.04 * employment_years[c]
                - 0.3 * (k == 0)
            )
            rows.append(
                {
                    "customer_id": 1000 + c,
                    "application_number": k + 1,
                    "income": income[c],
                    "employment_years": employment_years[c],
                    "credit_score": credit_score[c],
                    "amount": amount,
                    "purpose": PURPOSES[purpose],
                    "term": term,
                    "default": int(rng.random() < 1 / (1 + np.exp(-logit))),
                }
            )
    df = pd.DataFrame(rows)
    new_customers = rng.random(n_customers) < test_fraction
    is_test = new_customers[df.customer_id - 1000]
    train = df[~is_test].sample(frac=1, random_state=seed).reset_index(drop=True)
    test = df[is_test].reset_index(drop=True)
    return SimulatedCase(train=train, test=test.drop(columns="default"), test_target=test["default"].to_numpy())
