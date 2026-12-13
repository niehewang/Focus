"""Fixed-size hard-label comparisons and categorical ridge predictors.

Both entry points return winners and leads indexed by [row, budget, method].
Index zero represents an independent origin. Calibrate each method separately.
Only score() needs the companion C++ shared library.
"""

import ctypes as ct
from numbers import Integral
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist, squareform


BUDGETS = (16, 32, 64, 128, 256, 512, 1024)
METHODS = (
    "Fidelity", "AKH", "SAC", "FBI", "Kappa", "EC", "CAPA",
    "CWR", "NB", "Replay", "CKA", "Jacc", "FamMI", "Ridge",
)
FULL_METHODS = ("Full17L1", "Full17L150", "Full51L1", "Full51L150")
_LIBRARY = Path(__file__).with_name("score.dll" if sys.platform == "win32" else "score.so")


def _labels(values, shape, classes, name):
    x = np.asarray(values)
    if x.shape != shape or not x.size or x.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty integer array of shape {shape}")
    if x.min() < 0 or x.max() >= classes:
        raise ValueError(f"{name} contains labels outside [0, {classes})")
    return np.require(x, dtype=np.uint16, requirements=["C", "A"])


def _rows(target, classes):
    x = np.asarray(target)
    if x.ndim != 2 or x.shape[0] > 1_000_000:
        raise ValueError("expected a matrix of at most one million target sequences")
    return _labels(x, (len(x), 1024), classes, "target")


def _choose(values, factor):
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite candidate score")
    winner = values.argmax(-1).astype(np.uint8)
    top = np.partition(values, -2, axis=-1)
    lead = top[..., -1] - top[..., -2]
    return winner, np.where((winner > 0) & (lead > 1e-12), lead * factor, 0.0)


def _correctness_ridge(fit, truth, target):
    """Center predictors and targets to leave the intercept unpenalized."""
    bank = fit.transpose(1, 0, 2, 3).reshape(-1, 1024)
    x = (bank == truth).astype(np.float64)
    t = np.repeat(np.eye(17), 64 * 4, axis=0)
    mx, mt = x.mean(0), t.mean(0)
    x -= mx
    t -= mt
    gram = x.T @ x + np.eye(1024)
    cross = x.T @ t
    pred = np.empty((len(target), len(BUDGETS), 17))
    for k, q in enumerate(BUDGETS):
        weights = solve(gram[:q, :q], cross[:q], assume_a="pos")
        for start in range(0, len(target), 2048):
            batch = slice(start, start + 2048)
            z = (target[batch, :q] == truth[:q]) - mx[:q]
            pred[batch, k] = z @ weights + mt
    return pred


def score(c, reg, y, fit, target, *, library=None, audit=False):
    """Compute the 14 comparisons in METHODS for integer labels in [0, c).

    reg has shape (16, 1024) and y contains 1024 true probe labels.
    fit has shape (64, 17, 4, 1024) in block, origin, depth and probe order.
    Include the initial depth in fit. target has shape (rows, 1024).
    Pass library to select a local build of score.cpp. With audit=True a
    third array contains scores by origin, using -inf for excluded candidates.
    """
    if not isinstance(c, Integral) or not 2 <= c <= 1000:
        raise ValueError("c must be an integer in [2, 1000]")
    c = int(c)
    reg = _labels(reg, (16, 1024), c, "reg")
    y = _labels(y, (1024,), c, "y")
    fit = _labels(fit, (64, 17, 4, 1024), c, "fit")
    target = _rows(target, c)
    path = _LIBRARY if library is None else Path(library)
    native = ct.CDLL(str(path.resolve(strict=True))).focus_score
    native.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 7
    native.restype = ct.c_int
    shape = (len(target), len(BUDGETS), len(METHODS) - 1)
    win = np.empty(shape, dtype=np.uint8)
    gap = np.empty(shape, dtype=np.float64)
    raw = np.empty(shape + (17,)) if audit else None
    status = native(len(target), c, *(x.ctypes.data for x in (reg, y, fit, target, win, gap)),
                    None if raw is None else raw.ctypes.data)
    if status:
        raise MemoryError("native scorer could not allocate its working arrays")
    if win.max() > 16 or not np.isfinite(gap).all() or gap.min() < 0 or gap[win == 0].any():
        raise ArithmeticError("invalid native result")
    ridge = _correctness_ridge(fit, y, target)
    w, g = _choose(ridge, np.sqrt(BUDGETS))
    win = np.concatenate((win, w[..., None]), axis=-1)
    gap = np.concatenate((gap, g[..., None]), axis=-1)
    if audit:
        raw[:, :, [0, 1, 2, 3, 4, 5, 6, 7, 10, 11], 0] = -np.inf
        return win, gap, np.concatenate((raw, ridge[:, :, None, :]), axis=2)
    return win, gap


def _encode(bank, target):
    # Columns depend exclusively on the fit bank. Unseen categories map to
    # column zero, which has no training entries and thus zero coefficient.
    seen = np.zeros((bank.shape[1], 1000), dtype=bool)
    probe = np.arange(len(seen))
    seen[probe, bank] = True
    lookup = np.cumsum(seen, dtype=np.int32).reshape(seen.shape)
    lookup[~seen] = 0
    return lookup[probe, bank], lookup[probe, target]


def _sparse(codes, width):
    rows, q = codes.shape
    indptr = np.arange(rows + 1, dtype=np.int32) * q
    return csr_matrix((np.ones(codes.size), codes.ravel(), indptr), shape=(rows, width))


def _dual(kernel, targets, penalty):
    """Eliminate the unpenalized intercept using a Schur complement."""
    system = kernel.copy(order="F")
    system.flat[::len(kernel) + 1] += penalty
    rhs = np.column_stack((targets, np.ones(len(targets))))
    sol = solve(system, rhs, assume_a="pos", overwrite_a=True)
    bias = sol[:, :-1].sum(0) / sol[:, -1].sum()
    return bias, sol[:, :-1] - sol[:, [-1]] * bias


def full_ridge(fit, target):
    """Compute four ridge comparisons in FULL_METHODS using categorical labels.

    Use only updated depths. fit is (blocks, 17, 3, 1024), target is
    (rows, 1024), and labels are integers in [0, 1000). No probe truths enter
    these fits. The 17-way predictors sum depth-specific scores by linearity.
    The 51-way predictors take the best depth for each origin.
    """
    x = np.asarray(fit)
    if x.ndim != 4:
        raise ValueError("expected fit axes [block, origin, depth, probe]")
    fit = _labels(x, (len(x), 17, 3, 1024), 1000, "fit")
    target = _rows(target, 1000)
    bank = fit.reshape(-1, 1024)
    train_codes, test_codes = _encode(bank, target)
    labels = np.tile(np.eye(51), (len(fit), 1))
    shape = (len(target), len(BUDGETS), len(FULL_METHODS))
    win = np.empty(shape, dtype=np.uint8)
    gap = np.empty(shape)
    counts = np.zeros(len(bank) * (len(bank) - 1) // 2)
    last = 0
    for k, q in enumerate(BUDGETS):
        # The kernel counts matching labels. Extend it with new probes only.
        counts += (q - last) * (1 - pdist(bank[:, last:q].astype(float), "hamming"))
        last = q
        kernel = squareform(counts)
        np.fill_diagonal(kernel, q)
        width = int(train_codes[:, :q].max()) + 1
        design = _sparse(train_codes[:, :q], width)
        queries = _sparse(test_codes[:, :q], width)
        for h, penalty in enumerate((1.0, 150.0)):
            bias, dual = _dual(kernel, labels, penalty)
            scores = (queries @ (design.T @ dual) + bias).reshape(len(target), 17, 3)
            for j, values in ((h, scores.sum(2)), (2 + h, scores.max(2))):
                win[:, k, j], gap[:, k, j] = _choose(values, np.sqrt(q / 16))
    return win, gap
