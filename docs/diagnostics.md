# Diagnostics: audit, slices, ablations, decisions

## Column audit

`safetab.audit_columns(df, target)` returns one row per column with kind, cardinality, missingness,
the target gap between missing and present rows, sentinel share, univariate signal and flags:

| Flag | Meaning | Usual action |
|---|---|---|
| `id_like` | integer or categorical, almost all values unique | drop it, or group-split on it |
| `high_cardinality` | categorical with more than 50 levels | out-of-fold target encoding |
| `informative_missing` | target differs between missing and present rows | add a missing indicator |
| `sentinel` | codes like -1, 999, 999999 | replace with NaN |
| `leak_suspect` | \|Spearman\| with the target above 0.8 | ask when the value is known, and what it means then |
| `collinear:<col>` | near-copy of an earlier numeric column | drop one, or regularise |

Signal for categoricals uses the *leave-one-out* category mean, so an ID column does not look
perfectly predictive by memorising its own labels.

## Slices and ablations

`safetab.slice_errors(errors, by, min_count)` ranks slices (a group, a period, a binned target) by
mean per-row loss, with the lift over the overall mean. `safetab.group_ablation(model, X, y, splits,
metric, groups)` retrains without each feature group on the same splits. A large drop means the
group carries signal *or* a leak; a suspiciously large one is a reason to re-check when the
features are known.

## From probabilities to decisions

`safetab.calibration_table(y, proba)` gives observed rates against mean predictions per quantile
bin, with binomial standard errors. `safetab.best_threshold(y, proba, cost_fp, cost_fn)` finds the
cost-minimising threshold on held-out data in one sort; for calibrated probabilities it should sit
near `safetab.bayes_threshold(cost_fp, cost_fn) = cost_fp / (cost_fp + cost_fn)`.
