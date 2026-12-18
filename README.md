# safetab — leakage-safe validation for tabular ML

[![CI](https://github.com/DNH35/leakage-safe-tabular/actions/workflows/ci.yml/badge.svg)](https://github.com/DNH35/leakage-safe-tabular/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**How wrong was your cross-validation?** Most tabular models are judged by a CV number, and that
number is only as honest as the resemblance between the validation folds and the rows the model
will see in production. `safetab` is a small toolkit for making that resemblance explicit
(splits shaped like deployment, features that cannot look ahead, train-vs-deployment shift
detection) plus four simulated case studies with known ground truth. Each case scores the
predictions *and* the accuracy of the pipeline's own validation estimate.

## Results

Each case is simulated three times (seeds 700–702). Every pipeline sees only the training table and
the deployment rows and reports its own CV estimate; the simulator's ground truth then gives the
actual deployment score. Means over the three worlds, produced by `python examples/benchmark.py`:

| Case | Metric | Naive CV estimate | Naive deployment | Safe CV estimate | Safe deployment |
|---|---|---|---|---|---|
| `houses` | RMSLE ↓ | 0.029 | 0.461 | 0.214 | 0.202 |
| `demand` | Poisson deviance ↓ | 1.477 | 1.639 | 1.509 | 1.507 |
| `loans` | log loss ↓ | 0.273 | 0.323 | 0.299 | 0.304 |
| `signals` | mean daily rank IC ↑ | 0.256 | 0.004 | 0.050 | 0.044 |

On average the naive estimates miss by 0.43 RMSLE, 10% of the deviance, 0.05 log loss and 0.25 IC; the safe
estimates by 0.012, 0.1%, 0.005 and 0.006. The safe pipelines also score better at deployment in
every case.

* **houses**: `assessed_value` is reassessed when a house sells, so in training it is
  the price; for listings it is years old. A random split cannot see this.
* **demand**: lag-1 sales do not exist 20 days into a 28-day forecast. The safe pipeline is a
  direct multi-horizon model backtested from past forecast dates.
* **loans**: repeat borrowers; deployment is new customers. A customer-ID target encoding
  looks strong under a row split and is worthless for new customers.
* **signals**: overlapping 5-day labels let a shuffled split memorise neighbouring days.
  Walk-forward with a 5-day embargo, within-day ranks and ridge regression hold up.

## Install

```bash
git clone https://github.com/DNH35/leakage-safe-tabular.git
cd leakage-safe-tabular
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.10+, numpy, pandas, scipy and scikit-learn (≥ 1.4).

## Quickstart

```python
from safetab import adversarial_auc, drifting_columns, make_splits, oof_target_encode
from safetab.datasets import houses

case = houses(seed=0)
features = ["sqft", "lot_sqft", "bedrooms", "bathrooms", "year_built", "month", "assessed_value"]

# 1. Does deployment look like training?
adversarial_auc(case.train[features], case.test[features])  # well above 0.5: it does not
drifting_columns(case.train[features], case.test[features])  # which columns differ, and how much

# 2. Validate the way deployment draws rows.
splits = make_splits(case.train, "time", n_splits=4, time_col="month")

# 3. Encode a high-cardinality column without letting a row see its own label.
train_enc, test_enc = oof_target_encode(case.train["neighborhood"], case.train["price"], case.test["neighborhood"])
```

Run a case study end to end (naive vs safe pipeline on three worlds):

```bash
python examples/houses.py
python examples/demand.py
python examples/loans.py
python examples/signals.py
python examples/benchmark.py        # all four, as a markdown table
python examples/telco_churn.py      # real data, downloaded once (about 1 MB)
```

## What's inside

| Module | Functions | Guide |
|---|---|---|
| `safetab.splits` | `make_splits`: `iid`, `group`, walk-forward `time` with embargo, `time_group` | [splits](docs/splits.md) |
| `safetab.compare` | `cv_table` (fresh clones, identical folds), `gain_is_real` (paired fold test) | [comparing models](docs/comparing-models.md) |
| `safetab.encoding` | `oof_target_encode`: shrunk, out-of-fold target encoding | [encoding](docs/encoding.md) |
| `safetab.features` | `past_only_features` (refuses lags shorter than the horizon), `cross_sectional_rank` | [time features](docs/time-features.md) |
| `safetab.shift` | `adversarial_auc`, `drifting_columns` | [adversarial validation](docs/adversarial-validation.md) |
| `safetab.audit` | `audit_columns`: IDs, sentinels, informative missingness, leak suspects, collinearity | [diagnostics](docs/diagnostics.md) |
| `safetab.diagnostics` | `slice_errors`, `group_ablation` | [diagnostics](docs/diagnostics.md) |
| `safetab.decision` | `calibration_table`, `best_threshold`, `bayes_threshold` | [diagnostics](docs/diagnostics.md) |
| `safetab.datasets` | four simulated cases with ground truth, a planted-problems table, IBM Telco churn | |
| `safetab.cases` | naive and safe reference pipelines, `evaluate`, `compare` | |

### Real data: Telco churn

`examples/telco_churn.py` applies the same discipline to the public IBM Telco churn table: a
column audit, a `ColumnTransformer` pipeline so every scaler and encoder is fitted inside each fold,
a check that the CV log loss matches a held-out quarter, a calibration table, and a cost-optimal
contact threshold chosen on out-of-fold predictions and compared with the Bayes-rule threshold.
The CSV is downloaded on first use into `~/.cache/safetab` (override with `$SAFETAB_DATA`); no data
is stored in this repository.

## Tests

```bash
pytest -m "not slow"   # unit tests and small-world smoke tests of every pipeline (CI runs this)
pytest                 # adds the full three-world case studies
ruff check .
```

The slow tests assert, for every case, that the safe pipeline's CV estimate is within tolerance of
its deployment score, that it is closer than the naive pipeline's, that the safe pipeline scores
better at deployment, and that it clears a simple baseline (seasonal naive, prior-only, ...).

`HistGradientBoosting` uses OpenMP. On a heavily loaded machine, `OMP_NUM_THREADS=1` can be much
faster than the default.

## Layout

```
src/safetab/
  splits.py  compare.py  encoding.py  features.py  shift.py
  audit.py  diagnostics.py  decision.py  metrics.py
  datasets/   houses, demand, loans, signals simulators; planted-problems table; Telco loader
  cases/      naive and safe pipelines per case; evaluate() and compare()
examples/     one script per case, benchmark.py, telco_churn.py
docs/         a short guide per technique
tests/
```

## License

MIT. See [LICENSE](LICENSE).
