# Adversarial validation

`safetab.adversarial_auc(A, B)` trains a gradient-boosting classifier to distinguish rows of `A`
(e.g. training rows) from rows of `B` (e.g. deployment rows) and returns its out-of-fold ROC AUC.

* About **0.5**: the two tables look alike, and an i.i.d. validation split is a fair proxy.
* Well **above 0.5**: the model will meet rows unlike its training data. Either the distribution
  drifts (time, growth) or a column is *recorded differently* at deployment.

`safetab.drifting_columns(A, B)` scores each column on its own and sorts them, so you can see which
columns are responsible.

```python
from safetab import drifting_columns

drifting_columns(train[features], test[features]).head()
```

In the `houses` case, `assessed_value` and `month` top the list. `month` is expected drift (later
listings); handle it by validating on the latest months and de-trending. `assessed_value` is the
interesting one: in training it is reassessed at sale and nearly equals the price; for listings it is
years old. No split of the training data can detect this, because the column means the same thing in
every fold. Comparing train against the deployment rows does.
