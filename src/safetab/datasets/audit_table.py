"""A small table with one known problem per column, for exercising :func:`safetab.audit_columns`."""

from __future__ import annotations

import numpy as np
import pandas as pd


def planted_problems_table(seed: int = 0, n: int = 3000) -> pd.DataFrame:
    """Binary target ``churned`` and columns with these planted properties:

    ``customer_id`` an identifier; ``x`` a clean signal; ``income`` missing more often when the
    target is 1; ``tenure`` and ``age`` with sentinel codes; ``city`` 800 noise levels;
    ``refund_issued`` a near-copy of the target (a leak); ``x_copy`` a rescaled copy of ``x``;
    ``segment`` a clean low-cardinality noise categorical.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(x - 1)))).astype(int)
    income = np.exp(rng.normal(10.5, 0.6, n)).round(-2)
    income_missing = rng.random(n) < np.where(y == 1, 0.30, 0.05)
    tenure = rng.integers(0, 120, n).astype(float)
    tenure[rng.random(n) < 0.05] = -1
    age = rng.integers(18, 90, n).astype(float)
    age[rng.random(n) < 0.04] = 999
    return pd.DataFrame(
        {
            "customer_id": np.arange(n) + 50000,
            "x": x,
            "income": np.where(income_missing, np.nan, income),
            "tenure": tenure,
            "age": age,
            "city": [f"C{c}" for c in rng.integers(0, 800, n)],
            "refund_issued": np.where(rng.random(n) < 0.97, y, 1 - y),
            "x_copy": x * 2.54 + rng.normal(0, 0.01, n),
            "segment": rng.choice(["a", "b", "c"], n),
            "churned": y,
        }
    )
