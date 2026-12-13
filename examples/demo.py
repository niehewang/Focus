"""Build a small synthetic task and evaluate it in memory."""

import argparse
import json
from pathlib import Path

import numpy as np

from focus import evaluate
from focus.replay import replay


def synthetic(seed=7):
    rng = np.random.default_rng(seed)
    features = rng.standard_normal((1000, 16))
    teacher = rng.standard_normal((16, 6))
    logits = features @ teacher + rng.standard_normal((1000, 6))
    y = logits.argmax(axis=1)
    bank, _, _ = replay(
        features[:400], y[:400], features[400:800], y[400:800],
        features[800:], y[800:], blocks=72, registered=4,
        depths=(1, 4, 16), probes=64, seed=seed,
        train_steps=24, train_batch_size=32, batch_size=32,
    )
    return dict(fit=bank[:12], calibration=bank[12:51], test=bank[51:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="write synthetic arrays to a new NPZ")
    args = parser.parse_args()
    arrays = synthetic()
    if args.save:
        with args.save.open("xb") as f:
            np.savez_compressed(f, **arrays)
    cutoff, metrics = evaluate(
        arrays["fit"], arrays["calibration"], arrays["test"], (8, 16, 32, 64)
    )
    print(json.dumps(dict(cutoff=cutoff, metrics=metrics), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
