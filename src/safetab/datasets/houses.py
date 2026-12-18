"""House prices: a feature whose meaning changes at deployment, sentinels, and a drifting market.

Training rows are sold houses; deployment rows are later listings. ``assessed_value`` is the
county's assessment, and counties reassess a house when it sells: for sold houses it is
essentially the sale price, for listings it is a stale assessment from years ago.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from safetab.datasets._case import SimulatedCase

CONDITIONS = ["poor", "fair", "good", "excellent"]


def houses(seed: int = 0, n_train: int = 4000, n_test: int = 2000) -> SimulatedCase:
    """Simulate county sales records (train) and the next year's listings (test, target ``price``).

    Columns: ``house_id``, ``neighborhood`` (150, sizes Zipf-distributed), ``sqft``, ``lot_sqft``,
    ``bedrooms``, ``bathrooms``, ``year_built``, ``condition``, ``has_pool``, ``garage_sqft`` (NaN = no
    garage), ``month`` (months since Jan 2022), ``assessed_value``, ``price``. Sentinels as a county
    export would contain them: ``sqft = 0``, ``lot_sqft = 999999``, ``year_built = 0``.
    """
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    n_hoods = 150
    hood_size = rng.zipf(1.6, n_hoods).clip(1, 200).astype(float)
    hood = rng.choice(n_hoods, n, p=hood_size / hood_size.sum())
    hood_effect = rng.normal(0, 0.35, n_hoods)
    sqft = np.exp(rng.normal(7.45, 0.35, n)).round(-1)
    bedrooms = np.clip(np.round(sqft / 600 + rng.normal(0, 0.7, n)), 1, 7)
    bathrooms = np.clip(np.round(bedrooms * 0.6 + rng.normal(0, 0.5, n)), 1, 5)
    year_built = rng.integers(1890, 2024, n)
    age = 2025 - year_built
    cond = rng.choice(4, n, p=[0.1, 0.3, 0.45, 0.15])
    pool = rng.random(n) < 0.12
    garage_sqft = np.where(rng.random(n) < 0.7, rng.normal(400, 120, n).clip(150, 900).round(-1), np.nan)
    lot_sqft = np.exp(rng.normal(8.8, 0.5, n)).round(-1)
    months = rng.integers(0, 36, n)
    # Deployment rows are the latest listings.
    order = np.argsort(months + rng.random(n), kind="stable")
    log_price = (
        12.2
        + hood_effect[hood]
        + 0.75 * (np.log(sqft) - 7.45)
        + 0.03 * (bathrooms - 2)
        + np.array([-0.35, -0.12, 0.0, 0.15])[cond]
        - 0.25 * np.tanh((age - 40) / 25)
        + 0.30 * np.exp(-(((age - 120) / 20) ** 2))  # historic-home premium
        + 0.08 * pool
        + 0.06 * ~np.isnan(garage_sqft)
        + 0.08 * (np.log(lot_sqft) - 8.8)
        + 0.004 * months  # market drifts upward
        + 0.12 * rng.standard_t(4, n)  # heavy-tailed idiosyncratic noise
    )
    price = np.exp(log_price).round(-2)
    assessed_on_sale = price * np.exp(rng.normal(0, 0.02, n))
    assessed_stale = np.exp(log_price - 0.004 * months - 0.25 + rng.normal(0, 0.3, n))

    sqft_out = sqft.copy()
    sqft_out[rng.random(n) < 0.03] = 0
    lot_out = lot_sqft.copy()
    lot_out[rng.random(n) < 0.04] = 999999
    year_out = year_built.astype(float)
    year_out[rng.random(n) < 0.03] = 0
    df = (
        pd.DataFrame(
            {
                "house_id": rng.permutation(n) + 100000,
                "neighborhood": [f"N{h:03d}" for h in hood],
                "sqft": sqft_out,
                "lot_sqft": lot_out,
                "bedrooms": bedrooms.astype(int),
                "bathrooms": bathrooms.astype(int),
                "year_built": year_out.astype(int),
                "condition": [CONDITIONS[c] for c in cond],
                "has_pool": pool,
                "garage_sqft": garage_sqft,
                "month": months,
                "assessed_value": assessed_on_sale.round(-2),
                "price": price,
            }
        )
        .iloc[order]
        .reset_index(drop=True)
    )
    stale = assessed_stale[order]
    train = df.iloc[:n_train].sample(frac=1, random_state=seed).reset_index(drop=True)
    test = df.iloc[n_train:].reset_index(drop=True)
    test["assessed_value"] = stale[n_train:].round(-2)
    return SimulatedCase(train=train, test=test.drop(columns="price"), test_target=test["price"].to_numpy())
