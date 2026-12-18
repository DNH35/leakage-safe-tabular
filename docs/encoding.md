# Out-of-fold target encoding

`safetab.oof_target_encode(train_cat, y, test_cat, n_splits=5, smoothing=20)` returns
`(train_encoded, test_encoded)`:

    enc(c) = (sum of y in c + smoothing * prior) / (count of c + smoothing)

* **Out of fold.** Each training row is encoded with statistics from the *other* folds, so a row
  never sees its own label. With in-sample encoding, a category with one row encodes its own target
  exactly and the model learns to trust the encoding far more than it deserves.
* **Shrinkage.** Small categories are pulled toward the prior; a neighbourhood with two sales gets
  mostly the city-wide mean. Unseen categories get the prior.
* **Not a fix for entity leakage.** Out-of-fold encoding of a *customer ID* under a row-level split
  still lets a customer's other loans reveal its risk. If deployment is new customers, the ID
  carries no information at deployment; only a group split shows that (the `loans` case).

The `houses` case encodes 150 neighbourhoods of very uneven size this way, on a de-trended target.
