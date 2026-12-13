"""Prefix scoring, block calibration and sequential decisions."""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np

from .model import fit, labels


def budgets_for(budgets, width):
    qs = tuple(budgets)
    if not qs or any(isinstance(q, bool) or not isinstance(q, Integral) for q in qs):
        raise ValueError("budgets must contain integers")
    if not (0 < qs[0] and qs[-1] <= width) or any(a >= b for a, b in zip(qs, qs[1:])):
        raise ValueError("budgets must be increasing and within the probe sequence")
    return tuple(map(int, qs))


@dataclass(frozen=True)
class Trace:
    """A winner and nonnegative lead per row and prefix, including unused looks."""

    budgets: tuple
    winner: np.ndarray
    lead: np.ndarray

    def __post_init__(self):
        if self.winner.shape != self.lead.shape or self.winner.ndim < 2:
            raise ValueError("winner and lead must have the same shape with a budget axis")
        if self.winner.shape[-1] != len(self.budgets) or not self.budgets:
            raise ValueError("inconsistent budget axis")
        budgets_for(self.budgets, self.budgets[-1])
        if self.winner.dtype.kind not in "iu" or np.any(self.winner < 0):
            raise ValueError("invalid origin indices")
        if np.any(self.lead < 0) or not np.all(np.isfinite(self.lead)):
            raise ValueError("invalid leads")
        if np.any(self.lead[self.winner == 0] != 0):
            raise ValueError("independent origin wins must have zero lead")

    def error_maxima(self):
        """Largest wrong lead in each block, across origins, depths and looks."""
        if self.winner.ndim != 4:
            raise ValueError("expected [block, origin, depth, budget]")
        n, origins, depths, _ = self.winner.shape
        if n == 0 or origins < 2 or depths == 0 or self.winner.max() >= origins:
            raise ValueError("calibration must include all origins")
        correct = self.winner == np.arange(origins)[None, :, None, None]
        return np.where(correct, 0.0, self.lead).max(axis=(1, 2, 3))

    def cutoff(self, alpha=0.05):
        """Use the ceil((n+1)*(1-alpha)) order statistic, or infinity if unattainable."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between 0 and 1")
        values = self.error_maxima()
        # Avoid rounding an exactly integral rank up by one.
        rank = (len(values) + 1) * (1 - Fraction(str(alpha)))
        k = -(-rank.numerator // rank.denominator)
        return np.inf if k > len(values) else float(np.partition(values, k - 1)[k - 1])

    def first(self, cutoff):
        """Return (origin or 0 for abstention, queries consumed) for every row."""
        if np.ndim(cutoff) != 0 or not cutoff >= 0:
            raise ValueError("cutoff must be a nonnegative scalar")
        crosses = self.lead > cutoff
        idx = crosses.argmax(axis=-1)
        origin = np.take_along_axis(self.winner, idx[..., None], axis=-1)[..., 0]
        found = crosses.any(axis=-1)
        return np.where(found, origin, 0), np.where(found, np.array(self.budgets)[idx], self.budgets[-1])

    def summarize(self, cutoff):
        """Separate realized first-report errors from any wrong opportunity."""
        maxima = self.error_maxima()
        reported, cost = self.first(cutoff)
        truth = np.arange(reported.shape[1])[None, :, None]
        error = (reported != 0) & (reported != truth)
        return {
            "blocks": len(maxima),
            "registered_versions": int(cost[:, 1:].size),
            "correct": int((reported[:, 1:] == truth[:, 1:]).sum()),
            "wrong": int(error[:, 1:].sum()),
            "abstained": int((reported[:, 1:] == 0).sum()),
            "mean_queries": float(cost[:, 1:].mean()),
            "independent_reports": int((reported[:, 0] != 0).sum()),
            "blocks_with_wrong_report": int(error.any(axis=(1, 2)).sum()),
            "blocks_with_wrong_opportunity": int((maxima > cutoff).sum()),
        }


def trace(replays, answers, budgets, *, ridge=150.0, pooled=False, exponent=0.5):
    """Fit each prefix once and score rows of any leading shape."""
    x = labels(replays, 4)
    y = np.asarray(answers)
    if y.ndim < 2:
        raise ValueError("expected an array of answer sequences")
    qs = budgets_for(budgets, min(x.shape[-1], y.shape[-1]))
    rows = y.reshape(-1, y.shape[-1])
    win = np.empty((len(rows), len(qs)), dtype=np.int64)
    gap = np.empty_like(win, dtype=np.float64)
    for i, q in enumerate(qs):
        model = fit(x[..., :q], ridge=ridge, pooled=pooled)
        win[:, i], gap[:, i] = model.predict(rows[:, :q], exponent=exponent)
    shape = y.shape[:-1] + (len(qs),)
    return Trace(qs, win.reshape(shape), gap.reshape(shape))


def evaluate(replays, calibration, test, budgets, *, alpha=0.05, **params):
    """Use disjoint blocks for fitting, calibration and evaluation."""
    x, cal, held = (labels(a, 4) for a in (replays, calibration, test))
    if cal.shape[1:] != held.shape[1:] or x.shape[1] != cal.shape[1]:
        raise ValueError("inconsistent calibration or test axes")
    if x.shape[-1] != cal.shape[-1]:
        raise ValueError("inconsistent probe counts")
    path = trace(x, np.concatenate((cal, held)), budgets, **params)
    n = len(cal)
    tau = Trace(path.budgets, path.winner[:n], path.lead[:n]).cutoff(alpha)
    return tau, Trace(path.budgets, path.winner[n:], path.lead[n:]).summarize(tau)
