"""Real data: IBM Telco customer churn (downloaded once to ~/.cache/safetab, about 1 MB).

Audit the columns, cross-validate a pipeline with all preprocessing inside the folds, check that
the CV estimate matches a held-out quarter, then turn the probabilities into a contact decision
with a cost-optimal threshold.

    python examples/telco_churn.py
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from safetab import audit_columns, bayes_threshold, best_threshold, calibration_table, cv_table, make_splits
from safetab.datasets import telco_churn
from safetab.metrics import log_loss

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]  # fmt: skip

# A retention offer costs 20 for everyone contacted; it keeps 30% of the churners who get it,
# each worth 500. Not contacting a churner forfeits that expected saving.
COST_FP, COST_FN = 20.0, 0.3 * 500 - 20.0


def cost(y: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    act = proba >= threshold
    return COST_FP * float(np.sum(act & (y == 0))) + COST_FN * float(np.sum(~act & (y == 1)))


def pipeline() -> Pipeline:
    prep = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]
    )  # customerID and every other column are dropped
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000))])


if __name__ == "__main__":
    df = telco_churn()
    print(f"{len(df)} customers, churn rate {df['Churn'].mean():.3f}\n")
    audit = audit_columns(df, "Churn")
    print("audit flags:", {c: f for c, f in audit["flags"].items() if f}, "\n")

    train, test = train_test_split(df, test_size=0.25, stratify=df["Churn"], random_state=0)
    X, y = train.drop(columns="Churn"), train["Churn"].to_numpy()
    splits = make_splits(train, "iid", n_splits=5)
    cv = cv_table({"logreg": pipeline()}, X, y, splits, log_loss)
    proba = pipeline().fit(X, y).predict_proba(test.drop(columns="Churn"))[:, 1]
    held_out_loss, held_out_auc = log_loss(test["Churn"], proba), roc_auc_score(test["Churn"], proba)
    print(f"log loss: CV estimate {cv.loc['logreg', 'mean']:.4f} +/- {cv.loc['logreg', 'std']:.4f}, "
          f"held-out {held_out_loss:.4f}; held-out ROC AUC {held_out_auc:.3f}\n")  # fmt: skip

    print("calibration on the held-out quarter:")
    print(calibration_table(test["Churn"], proba, n_bins=5).round(3).to_string(), "\n")

    # Choose the threshold on out-of-fold training predictions, then evaluate it on the held-out quarter.
    oof = np.empty(len(train))
    for tr, va in splits:
        oof[va] = pipeline().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    t = best_threshold(y, oof, COST_FP, COST_FN)
    for name, threshold in [("chosen on OOF", t), ("Bayes rule", bayes_threshold(COST_FP, COST_FN))]:
        print(f"threshold {threshold:.3f} ({name}): contact {(proba >= threshold).mean():.1%}, "
              f"held-out cost {cost(test['Churn'].to_numpy(), proba, threshold):,.0f}")  # fmt: skip
    print(f"contact nobody: held-out cost {cost(test['Churn'].to_numpy(), proba, np.inf):,.0f}")
