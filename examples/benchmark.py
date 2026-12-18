"""Run every case study on three simulated worlds and print the README results table (markdown).

python examples/benchmark.py [--seeds 700 701 702]
"""

import argparse

from safetab.cases import CASES, compare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[700, 701, 702])
    args = parser.parse_args()
    print("| Case | Metric | Naive CV estimate | Naive deployment | Safe CV estimate | Safe deployment |")
    print("|---|---|---|---|---|---|")
    for name, study in CASES.items():
        mean = compare(name, args.seeds).groupby(level="approach").mean()
        arrow = "↓" if study.lower_is_better else "↑"
        cells = [f"{mean.loc[a, c]:.3f}" for a in ("naive", "safe") for c in ("cv_estimate", "deployment")]
        print(f"| `{name}` | {study.metric} {arrow} | " + " | ".join(cells) + " |")
