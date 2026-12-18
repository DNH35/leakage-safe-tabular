"""A daily stock panel with weak signals, overlapping 5-day labels and drifting feature levels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safetab.datasets._case import SimulatedCase


def stock_panel(
    seed: int = 0, n_stocks: int = 150, n_days: int = 700, test_days: int = 200, h: int = 5
) -> SimulatedCase:
    """Simulate returns with value, momentum and short-term reversal effects.

    Features known at the start of ``day``: ``mom_20``, ``rev_1``, ``vol_20``, ``value``, ``size``,
    ``beta_est``. Target ``fwd_ret_5``: the return over days ``day .. day + h - 1``, so labels of
    neighbouring days overlap. ``test`` is the last ``test_days`` days; ``train`` ends ``h`` days
    before it so that no training label overlaps the test period.
    """
    rng = np.random.default_rng(seed)
    T = n_days + h
    market = rng.normal(0, 0.012, T)
    beta = rng.normal(1, 0.3, n_stocks)
    size = rng.normal(0, 1, n_stocks)
    value = np.zeros((T, n_stocks))
    value[0] = rng.normal(0, 1, n_stocks)
    for d in range(1, T):
        value[d] = 0.995 * value[d - 1] + 0.1 * rng.normal(0, 1, n_stocks)
    vol_regime = np.exp(np.cumsum(rng.normal(0, 0.03, T)))  # market-wide volatility drifts
    idio_vol = 0.018 * np.exp(0.3 * rng.normal(0, 1, n_stocks))
    eps = rng.normal(0, 1, (T, n_stocks)) * idio_vol * vol_regime[:, None]
    ret = np.zeros((T, n_stocks))
    for d in range(T):
        alpha = 0.0009 * (value[d] - value[d].mean()) / value[d].std()
        if d >= 21:
            mom = ret[d - 21 : d - 1].sum(0)
            alpha += 0.0007 * np.tanh((mom - mom.mean()) / mom.std())
        if d >= 1:
            rev = ret[d - 1]
            alpha -= 0.0015 * (rev - rev.mean()) / rev.std()
        ret[d] = beta * market[d] + alpha + eps[d]
    rows = []
    csum = np.vstack([np.zeros(n_stocks), np.cumsum(ret, 0)])
    for d in range(25, n_days):
        rows.append(
            pd.DataFrame(
                {
                    "day": d,
                    "stock": np.arange(n_stocks),
                    "mom_20": csum[d - 1] - csum[d - 21],
                    "rev_1": ret[d - 1],
                    "vol_20": ret[d - 20 : d].std(0),
                    "value": value[d] + 0.5,
                    "size": size + 0.002 * d,
                    "beta_est": beta + rng.normal(0, 0.1, n_stocks),
                    "fwd_ret_5": csum[d + h] - csum[d],
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    cut = n_days - test_days
    train = df[df.day < cut - h].reset_index(drop=True)
    test = df[df.day >= cut].reset_index(drop=True)
    return SimulatedCase(
        train=train, test=test.drop(columns="fwd_ret_5"), test_target=test["fwd_ret_5"].to_numpy(), horizon=h
    )
