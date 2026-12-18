"""Run the naive and the leakage-safe pipeline of the `houses` case on three simulated worlds.

python examples/houses.py [--seeds 700 701 702]
"""

import argparse

from safetab import drifting_columns
from safetab.cases import CASES, compare

NAME = "houses"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[700, 701, 702])
    args = parser.parse_args()
    study = CASES[NAME]
    print(f"{NAME}: {study.metric} ({'lower' if study.lower_is_better else 'higher'} is better)")
    print(f"  naive: {study.naive_description}")
    print(f"  safe:  {study.safe_description}\n")
    table = compare(NAME, args.seeds)
    print(table.round(4).to_string())
    print("\nmean over worlds:")
    print(table.groupby(level="approach").mean().round(4).to_string())

    # Which columns differ between sold houses and current listings? (train vs deployment rows)
    case = study.simulate(args.seeds[0])
    numeric = case.test.select_dtypes("number").columns.drop("house_id")
    print(f"\nper-column adversarial AUC, train vs deployment (seed {args.seeds[0]}):")
    print(drifting_columns(case.train[numeric], case.test[numeric]).round(3).to_string())
