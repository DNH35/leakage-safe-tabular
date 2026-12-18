import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safetab import cv_table, gain_is_real, make_splits


def test_cv_table_fits_fresh_clones_on_the_same_folds():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    y = X.a * 2 + rng.normal(size=300)
    splits = make_splits(X, "iid", n_splits=4)
    models = {"ols": make_pipeline(StandardScaler(), LinearRegression()), "ridge": Ridge(alpha=50.0)}
    table = cv_table(models, X, y, splits, mean_squared_error)
    folds = [f"fold_{k}" for k in range(4)]
    assert list(table.columns) == ["mean", "std", *folds]
    tr, va = splits[2]
    manual = mean_squared_error(y.iloc[va], Ridge(alpha=50.0).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va]))
    assert table.loc["ridge", "fold_2"] == pytest.approx(manual)
    assert table.loc["ols", "std"] == pytest.approx(table.loc["ols", folds].std(ddof=1))
    assert not hasattr(models["ridge"], "coef_"), "the estimators passed in must stay unfitted"


def test_gain_is_real_uses_paired_folds():
    folds = np.array([0.30, 0.50, 0.20, 0.60, 0.40])
    assert gain_is_real(folds - 0.02, folds)
    assert not gain_is_real(folds + 0.02, folds)
    noisy = folds + np.array([0.05, -0.06, 0.04, -0.05, 0.01])
    assert not gain_is_real(noisy, folds)
    assert gain_is_real(folds + 0.02, folds, lower_is_better=False)


def test_feature_selection_outside_the_pipeline_leaks():
    """Selecting features on all rows before CV makes pure noise look predictive."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 2000)))
    y = rng.integers(0, 2, 80)
    splits = make_splits(X, "iid", n_splits=5)
    preselected = X.iloc[:, SelectKBest(f_classif, k=20).fit(X, y).get_support()]
    leaky = cv_table({"m": LogisticRegression(max_iter=1000)}, preselected, y, splits, _accuracy)
    honest = cv_table(
        {"m": make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))}, X, y, splits, _accuracy
    )
    assert leaky.loc["m", "mean"] > 0.75
    assert abs(honest.loc["m", "mean"] - 0.5) < 0.15


def _accuracy(y, p):
    return accuracy_score(y, p > 0.5)
