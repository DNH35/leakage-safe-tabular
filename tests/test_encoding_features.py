import numpy as np
import pandas as pd
import pytest

from safetab import cross_sectional_rank, oof_target_encode, past_only_features


def test_target_encoding_never_sees_its_own_label():
    rng = np.random.default_rng(0)
    ids = pd.Series(np.arange(2000))  # every row its own category
    y = rng.random(2000) < 0.3
    train_enc, _ = oof_target_encode(ids, y, ids[:5], smoothing=20)
    assert np.abs(train_enc - y.mean()).max() < 0.02


def test_target_encoding_shrinks_and_handles_unseen():
    cats = pd.Series(["a"] * 50 + ["b"] * 5)
    y = np.r_[np.ones(50), np.zeros(5)]
    _, test_enc = oof_target_encode(cats, y, pd.Series(["a", "b", "zzz"]), smoothing=10)
    prior = y.mean()
    assert test_enc[0] == pytest.approx((50 + 10 * prior) / 60)
    assert test_enc[1] == pytest.approx((0 + 10 * prior) / 15)
    assert test_enc[2] == pytest.approx(prior)


def _panel(n_entities: int, n_times: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame([(e, t) for e in range(n_entities) for t in range(n_times)], columns=["entity", "t"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True).assign(v=lambda d: rng.normal(size=len(d)))


def test_past_only_features_have_no_lookahead():
    df = _panel(3, 40)
    out = past_only_features(df, "entity", "t", "v", lags=(3, 5), windows=(4,), min_lag=3)
    assert list(out.columns) == ["lag_3", "lag_5", "roll_mean_4"] and out.index.equals(df.index)
    wide = df.pivot(index="t", columns="entity", values="v")
    row = df[(df.entity == 1) & (df.t == 20)].index[0]
    assert out.loc[row, "lag_3"] == pytest.approx(wide.loc[17, 1])
    assert out.loc[row, "lag_5"] == pytest.approx(wide.loc[15, 1])
    assert out.loc[row, "roll_mean_4"] == pytest.approx(wide.loc[14:17, 1].mean())
    early = df[(df.entity == 2) & (df.t == 5)].index[0]
    assert np.isnan(out.loc[early, "roll_mean_4"])


def test_lags_shorter_than_the_horizon_are_refused():
    with pytest.raises(ValueError):
        past_only_features(_panel(3, 40), "entity", "t", "v", lags=(1, 28), windows=(), min_lag=28)


def test_cross_sectional_rank():
    df = pd.DataFrame({"day": [0, 0, 0, 0, 1, 1], "f": [10.0, 30.0, 20.0, 40.0, 1000.0, 2000.0]})
    assert cross_sectional_rank(df, "day", ["f"])["f"].tolist() == pytest.approx([-0.25, 0.25, 0.0, 0.5, 0.0, 0.5])
