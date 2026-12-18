# Features that cannot look ahead

## Past-only lags

`safetab.past_only_features(df, entity, time, col, lags, windows, min_lag)` builds `lag_L` and
`roll_mean_W` per entity, where the rolling window ends `min_lag` rows before the current row.

When forecasting `h` steps ahead from a single forecast date, the last values before each target
day are unknown for every day after the first. Set `min_lag = h`; a lag shorter than that raises
`ValueError` instead of silently using information that will not exist at prediction time.

The `demand` case shows the trap. Lag-1 sales is the best feature in a shuffled CV. At deployment
the 20th day ahead has no "yesterday", so its lag is the last value known on the forecast date. The
naive pipeline's CV deviance (1.48, mean of three worlds) is well below what it achieves on the
28-day horizon (1.64). The safe pipeline
builds a *direct* model: one training example per (forecast origin, day ahead) with features computed
from history before the origin, and validates by backtesting from the most recent origin.

## Cross-sectional ranks

`safetab.cross_sectional_rank(df, time, cols)` replaces each column by its percentile rank within
each timestamp, centred to (-0.5, 0.5].

In a panel whose absolute levels drift (market volatility regimes, a size variable that grows over
time), deployment rows fall outside the range seen in training. Ranks keep only the ordering at each
point in time, which is also exactly what a long/short decision uses. In the `signals` case, ridge
on ranks with a within-day demeaned target beats boosting on raw levels at deployment.
