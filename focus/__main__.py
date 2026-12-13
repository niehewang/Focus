"""Evaluate three disjoint collections of replayed responses."""

import argparse
import json
import math
import sys

import numpy as np

from .review import evaluate


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", help="NPZ with fit, calibration and test arrays")
    cli.add_argument("--budgets", nargs="+", type=int, required=True, metavar="Q")
    cli.add_argument("--alpha", type=float, default=0.05)
    cli.add_argument("--ridge", type=float, default=150.0)
    cli.add_argument("--exponent", type=float, default=0.5)
    cli.add_argument("--pooled", action="store_true", help="pool depths within each origin")
    args = cli.parse_args(argv)
    try:
        with np.load(args.archive, allow_pickle=False) as data:
            tau, metrics = evaluate(
                data["fit"], data["calibration"], data["test"], args.budgets,
                alpha=args.alpha, ridge=args.ridge, exponent=args.exponent,
                pooled=args.pooled,
            )
    except (KeyError, OSError, ValueError, TypeError) as exc:
        cli.error(str(exc))
    result = dict(budgets=args.budgets, alpha=args.alpha, ridge=args.ridge,
                  pooled=args.pooled, exponent=args.exponent,
                  cutoff=tau if math.isfinite(tau) else None, metrics=metrics)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
