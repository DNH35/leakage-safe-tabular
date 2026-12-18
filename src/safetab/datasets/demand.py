"""Daily store x item demand, forecast 28 days ahead from a single forecast date."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safetab.datasets._case import SimulatedCase


def store_demand(
    seed: int = 0, n_stores: int = 8, n_items: int = 15, n_days: int = 420, horizon: int = 28
) -> SimulatedCase:
    """Simulate daily unit sales; ``test`` is the next ``horizon`` days for every store x item.

    Columns: ``date``, ``store``, ``item``, ``promo`` (planned in advance, so known for the future),
    ``sales`` (train only). Sales are Poisson-gamma around a log-rate with store, item and
    store x item levels, weekday shapes that differ between item types, annual seasonality, a
    store trend, promotion lifts and a slow random-walk drift per store x item.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days + horizon, freq="D")
    t = np.arange(len(days))
    store_level = rng.normal(0, 0.4, n_stores)
    item_level = rng.normal(1.2, 0.7, n_items)
    store_item = rng.normal(0, 0.25, (n_stores, n_items))
    item_kind = rng.integers(0, 2, n_items)  # 0: weekend items, 1: weekday items
    dow_shape = np.array([[-0.15, -0.2, -0.15, -0.05, 0.15, 0.35, 0.3], [0.1, 0.12, 0.1, 0.08, 0.0, -0.25, -0.3]])
    store_trend = rng.normal(0.0004, 0.0008, n_stores)
    promo_lift = rng.uniform(0.2, 0.7, n_items)
    rows = []
    for s in range(n_stores):
        for i in range(n_items):
            promo = np.zeros(len(t), bool)
            for start in rng.choice(len(t) - 7, size=len(t) // 45, replace=False):
                promo[start : start + rng.integers(3, 8)] = True
            drift = np.cumsum(rng.normal(0, 0.015, len(t)))
            log_rate = (
                store_level[s]
                + item_level[i]
                + store_item[s, i]
                + dow_shape[item_kind[i], days.dayofweek]
                + 0.15 * np.sin(2 * np.pi * (days.dayofyear - 80) / 365.25)
                + store_trend[s] * t
                + promo_lift[i] * promo
                + drift
            )
            sales = rng.poisson(np.exp(log_rate) * rng.gamma(20, 1 / 20, len(t)))
            rows.append(
                pd.DataFrame({"date": days, "store": f"S{s}", "item": f"I{i:02d}", "promo": promo, "sales": sales})
            )
    df = pd.concat(rows, ignore_index=True)
    cut = days[n_days]
    history = df[df.date < cut].reset_index(drop=True)
    future = df[df.date >= cut].reset_index(drop=True)
    return SimulatedCase(
        train=history,
        test=future.drop(columns="sales"),
        test_target=future["sales"].to_numpy(),
        horizon=horizon,
    )
