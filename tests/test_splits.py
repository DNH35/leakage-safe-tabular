import numpy as np
import pandas as pd
import pytest

from safetab import make_splits


def panel(n_entities: int = 12, n_times: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame([(e, t) for e in range(n_entities) for t in range(n_times)], columns=["entity", "t"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True).assign(v=lambda d: rng.normal(size=len(d)))


def test_iid_folds_partition_the_rows():
    df = panel()
    splits = make_splits(df, "iid", n_splits=5)
    assert len(splits) == 5
    assert sorted(np.concatenate([va for _, va in splits])) == list(range(len(df)))


def test_group_folds_never_share_a_group():
    df = panel()
    for tr, va in make_splits(df, "group", n_splits=4, group_col="entity"):
        assert not set(df.entity.iloc[tr]) & set(df.entity.iloc[va])


def test_time_folds_walk_forward_with_embargo():
    df = panel()
    splits = make_splits(df, "time", n_splits=4, time_col="t", embargo=3)
    assert len(splits) == 4
    previous_start = -1
    for tr, va in splits:
        start = df.t.iloc[va].min()
        assert start > previous_start
        assert df.t.iloc[tr].max() < start - 3
        previous_start = start
    assert df.t.iloc[splits[-1][1]].max() == 29


def test_time_group_drops_validation_entities_from_training():
    # entities live for 6 steps each, a new one every 2 steps
    df = pd.DataFrame([(e, t) for e in range(20) for t in range(2 * e, 2 * e + 6)], columns=["entity", "t"])
    tg = make_splits(df, "time_group", n_splits=3, time_col="t", group_col="entity")
    for tr, va in tg:
        assert len(tr) > 0 and df.t.iloc[tr].max() < df.t.iloc[va].min()
        assert not set(df.entity.iloc[tr]) & set(df.entity.iloc[va])
    plain = make_splits(df, "time", n_splits=3, time_col="t")
    assert sum(len(tr) for tr, _ in tg) < sum(len(tr) for tr, _ in plain)


@pytest.mark.parametrize(
    "kwargs", [{"kind": "bogus"}, {"kind": "group"}, {"kind": "time"}, {"kind": "time_group", "time_col": "t"}]
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        make_splits(panel(), **kwargs)
