from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimulatedCase:
    """A simulated train/deployment pair with known ground truth.

    ``train``
        The labelled history a modeller would receive.
    ``test``
        The deployment rows, drawn the way production draws them, without the target column.
    ``test_target``
        The true target for ``test``. It exists only because the data is simulated: use it to score
        predictions and to measure how far a validation estimate was from reality, never to fit.
    ``horizon``
        Forecast horizon (steps ahead), for cases where labels look into the future; else ``None``.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    test_target: np.ndarray
    horizon: int | None = None
