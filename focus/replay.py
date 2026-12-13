"""Replay linear classifiers on fixed feature vectors."""

from numbers import Integral, Real

import numpy as np

from .model import labels


def _integer(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _rate(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def _features(values, target, center=None):
    x = np.asarray(values)
    if x.ndim != 2 or not x.size or x.dtype.kind not in "iuf" or len(x) != len(target):
        raise ValueError("expected a nonempty real feature matrix with one row per label")
    if center is None:
        center = x.mean(axis=0, dtype=np.float64)
    if x.shape[1] != len(center):
        raise ValueError("feature dimensions must agree")
    x = np.subtract(x, center, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x *= 8.0 / np.maximum(norms, 1e-12)
    return x, center


def _step(weights, x, y, rate):
    # The same update accepts one head or a stack sharing a minibatch.
    p = x @ weights
    p -= p.max(axis=-1, keepdims=True)
    np.exp(p, out=p)
    p /= p.sum(axis=-1, keepdims=True)
    p[..., np.arange(len(y)), y] -= 1.0
    weights -= (rate / len(y)) * (x.T @ p)


def _predict(weights, x):
    # Bound the size of the temporary logit array to one head.
    return np.stack([(x @ w).argmax(axis=1) for w in weights]).astype(np.int32)


def _disagreement_order(votes):
    # Each class with n votes contributes n matches for each of its n voters.
    # Ascending sum of squared counts is descending Gini impurity.
    matches = sum(np.count_nonzero(votes == row, axis=0) for row in votes)
    return np.argsort(matches, kind="stable")


def replay(
    x_fit, y_fit, x_update, y_update, x_probe, y_probe, *,
    blocks, registered=4, depths=(1, 4, 16), probes=64, seed=0,
    selection="disagreement", train_steps=64, batch_size=64,
    train_batch_size=None, learning_rate=0.25, update_rate=None, classes=None,
):
    """Train bias-free softmax heads and replay shared minibatch updates.

    Supply separate fitting, update and probe pools of frozen features. Rows
    are centered on the fitting mean and scaled to norm eight. Labels are
    zero-based. The class count defaults to one plus the largest fitting
    label. Selection is "disagreement" (ties follow input order) or "random".
    The training batch size defaults to batch_size and the update rate to
    learning_rate. Depths are increasing update counts and may include zero.

    Returns (bank, reg, truth). The bank axes are block, origin, depth and
    probe. Origin zero starts from a separately trained head in each block.
    Other origins start from copies of the registered heads. The matrix reg
    holds their initial predictions in order, excluding origin zero. The
    vector truth contains the selected probe labels in query order.

    Generate all blocks in one call and split them along the first axis.
    With a fixed seed, changing probe selection or update rate preserves the
    initial heads and update streams for paired comparisons.
    """
    blocks = _integer("blocks", blocks)
    registered = _integer("registered", registered)
    probes = _integer("probes", probes)
    seed = _integer("seed", seed, 0)
    train_steps = _integer("train_steps", train_steps)
    batch_size = _integer("batch_size", batch_size)
    train_size = batch_size if train_batch_size is None else _integer("train_batch_size", train_batch_size)
    learning_rate = _rate("learning_rate", learning_rate)
    update_rate = learning_rate if update_rate is None else _rate("update_rate", update_rate)
    depths = tuple(_integer("depth", d, 0) for d in depths)
    if not depths or any(a >= b for a, b in zip(depths, depths[1:])):
        raise ValueError("depths must be nonempty and strictly increasing")
    if selection not in ("disagreement", "random"):
        raise ValueError("selection must be 'disagreement' or 'random'")

    y_fit, y_update, y_probe = (labels(y, 1) for y in (y_fit, y_update, y_probe))
    if classes is None:
        classes = int(y_fit.max()) + 1
    classes = _integer("classes", classes, 2)
    if any(y.max() >= classes for y in (y_fit, y_update, y_probe)):
        raise ValueError("labels must be smaller than classes")
    if probes > len(y_probe):
        raise ValueError("probes exceeds the size of the probe pool")
    x_fit, center = _features(x_fit, y_fit)
    x_update, _ = _features(x_update, y_update, center)
    x_probe, _ = _features(x_probe, y_probe, center)

    starts, outsiders, streams, order = np.random.SeedSequence(seed).spawn(4)

    def train(rng):
        w = rng.normal(0, 0.035, size=(x_fit.shape[1], classes))
        for _ in range(train_steps):
            idx = rng.integers(len(x_fit), size=train_size)
            _step(w, x_fit[idx], y_fit[idx], learning_rate)
        return w

    heads = np.stack([train(np.random.default_rng(s)) for s in starts.spawn(registered)])
    initial = _predict(heads, x_probe)
    if selection == "random":
        indices = np.random.default_rng(order).permutation(len(y_probe))[:probes]
    else:
        indices = _disagreement_order(initial)[:probes]
    queries = x_probe[indices]
    bank = np.empty((blocks, registered + 1, len(depths), probes), dtype=np.int32)
    weights = np.empty((registered + 1, x_fit.shape[1], classes))
    for block in range(blocks):
        weights[0] = train(np.random.default_rng(outsiders.spawn(1)[0]))
        weights[1:] = heads
        rng = np.random.default_rng(streams.spawn(1)[0])
        step = 0
        for column, depth in enumerate(depths):
            while step < depth:
                idx = rng.integers(len(x_update), size=batch_size)
                _step(weights, x_update[idx], y_update[idx], update_rate)
                step += 1
            bank[block, :, column] = _predict(weights, queries)
    return bank, initial[:, indices], y_probe[indices]
