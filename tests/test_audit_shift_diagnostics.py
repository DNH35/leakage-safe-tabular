import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

from safetab import adversarial_auc, audit_columns, drifting_columns, group_ablation, make_splits, slice_errors
from safetab.datasets import planted_problems_table


def test_audit_flags_each_planted_problem():
    table = planted_problems_table()
    report = audit_columns(table, "churned")
    assert "churned" not in report.index
    flags = report["flags"].to_dict()
    assert "id_like" in flags["customer_id"]
    assert "informative_missing" in flags["income"]
    assert "sentinel" in flags["tenure"] and "sentinel" in flags["age"]
    assert "high_cardinality" in flags["city"] and "id_like" not in flags["city"]
    assert "leak_suspect" in flags["refund_issued"]
    assert "collinear:x" in flags["x_copy"]
    assert flags["segment"] == [] and flags["x"] == []
    assert report.loc["city", "signal"] < 0.2, "leave-one-out: a noise category must not look predictive"
    assert report.loc["city", "kind"] == "categorical" and report.loc["x", "kind"] == "numeric"
    assert report.loc["income", "missing_frac"] == pytest.approx(table["income"].isna().mean())


def test_adversarial_auc_detects_shift():
    rng = np.random.default_rng(0)
    A = pd.DataFrame(rng.normal(size=(800, 4)), columns=list("abcd"))
    B = pd.DataFrame(rng.normal(size=(800, 4)), columns=list("abcd"))
    assert adversarial_auc(A, B) < 0.6
    assert adversarial_auc(A, B.assign(c=B.c + 1.0)) > 0.7


def test_drifting_columns_ranks_the_shifted_column_first():
    rng = np.random.default_rng(1)
    A = pd.DataFrame(rng.normal(size=(600, 3)), columns=list("abc"))
    B = pd.DataFrame(rng.normal(size=(600, 3)), columns=list("abc")).assign(b=lambda d: d.b + 1.0)
    drift = drifting_columns(A, B)
    assert drift.index[0] == "b" and drift["b"] > 0.7 and drift.drop("b").max() < 0.6


def test_slice_errors_worst_first():
    errors = np.r_[np.full(30, 1.0), np.full(30, 3.0), np.full(5, 100.0)]
    by = ["a"] * 30 + ["b"] * 30 + ["tiny"] * 5
    t = slice_errors(errors, pd.Series(by), min_count=20)
    assert t.index.tolist() == ["b", "a"]
    assert t.loc["b", "count"] == 30 and t.loc["b", "mean_error"] == pytest.approx(3.0)
    assert t.loc["b", "lift"] == pytest.approx(3.0 / errors.mean())


def test_group_ablation_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=["s1", "s2", "n1", "n2"])
    y = X.s1 + X.s2 + 0.5 * rng.normal(size=600)
    splits = make_splits(X, "iid", n_splits=4)
    change = group_ablation(
        Ridge(alpha=1.0), X, y, splits, mean_squared_error, {"signal": ["s1", "s2"], "noise": ["n1", "n2"]}
    )
    assert change.index.tolist() == ["signal", "noise"]
    assert change["signal"] > 1.5 and abs(change["noise"]) < 0.02
