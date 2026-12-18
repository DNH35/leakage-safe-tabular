# Comparing models on identical folds

`safetab.cv_table(models, X, y, splits, metric)` fits a fresh clone of every model on every fold
and returns one row per model: `mean`, `std` and the per-fold scores `fold_0 ... fold_k`.

* **Everything that learns from data goes inside the estimator.** Scalers, imputers, encoders and
  feature selectors belong in a `Pipeline` so each fold refits them on its own training rows.
  Selecting 20 of 2,000 pure-noise features on all rows before CV gives over 90% accuracy on
  random labels; inside the pipeline it gives about 50% (0.93 vs 0.49 in `tests/test_compare.py`).
* **Same folds for every model.** Fold difficulty varies more than model quality does. Scoring all
  models on identical splits lets you compare them fold by fold.

`safetab.gain_is_real(new_fold_scores, old_fold_scores, lower_is_better=True, z=2.0)` tests the
*paired* per-fold difference: the gain is real if its mean exceeds `z` standard errors of the
differences. Comparing two means with their own standard deviations ignores the shared fold
noise and calls most real-but-small gains noise (and vice versa).

```python
from safetab import cv_table, gain_is_real

table = cv_table({"ridge": ridge_pipe, "hgb": hgb_pipe}, X, y, splits, mean_squared_error)
folds = [c for c in table.columns if c.startswith("fold_")]
gain_is_real(table.loc["hgb", folds], table.loc["ridge", folds])
```
