# Deployment-shaped splits

`safetab.make_splits(df, kind, ...)` returns `[(train_positions, val_positions), ...]`.

A cross-validation score estimates performance on rows *drawn the way the validation rows were
drawn*. If deployment draws rows differently, the score answers the wrong question. Start from the
sentence "the model will predict **Y** for rows that look like **R**, trained on rows before **T**",
then pick the split that reproduces it:

| Deployment looks like | `kind` | What goes wrong otherwise |
|---|---|---|
| New i.i.d. rows | `iid` | Nothing beyond sampling noise (check for duplicate rows across folds) |
| New entities (customers, patients, stores) | `group` | An entity's other rows give its label away; ID-like features look strong |
| Future periods | `time` | The model trains on the future; drift is invisible |
| Future, with labels that look `h` steps ahead | `time`, `embargo=h` | Labels straddling the fold boundary share outcomes with validation rows |
| Future rows of new entities | `time_group` | Both of the above |

Walk-forward folds: the unique time values are cut into `n_splits + 1` consecutive blocks; fold
`k` validates on block `k + 1` and trains on everything strictly before it minus the embargo.
Nothing is shuffled, and each fold refits from scratch.

```python
from safetab import make_splits

splits = make_splits(panel, "time", n_splits=4, time_col="day", embargo=5)
splits = make_splits(loans, "group", group_col="customer_id")
```

**In the case studies.** The `signals` case shows the size of the effect: with overlapping 5-day
labels, a shuffled K-fold reports a rank IC of 0.26 for a boosted model that achieves 0.004 on the
following months; walk-forward with a 5-day embargo estimates 0.050 for a ridge model that achieves 0.044. In `loans`, a row-level split rewards a
customer-ID encoding that is worthless for new customers.
