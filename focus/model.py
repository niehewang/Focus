"""Linear discriminants for sequences of categorical responses."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist, squareform


def labels(values, ndim):
    x = np.asarray(values)
    if x.ndim != ndim or x.size == 0 or x.dtype.kind not in "iu":
        raise ValueError(f"expected a nonempty {ndim}-dimensional integer array")
    if x.min() < 0 or x.max() > 2**31 - 1:
        raise ValueError("labels must be between 0 and 2**31 - 1")
    return x


def _keys(x):
    # Distinct probes have distinct coordinate ranges even for the same label.
    return x.astype(np.int64) + (np.arange(x.shape[1], dtype=np.int64) << 32)


def _design(bank):
    keys, inverse = np.unique(_keys(bank), return_inverse=True)
    rows, q = bank.shape
    indptr = np.arange(rows + 1, dtype=np.int64) * q
    x = csr_matrix((np.ones(bank.size), inverse.ravel(), indptr), shape=(rows, len(keys)))
    return keys, x


def _center(a, origins, depths, pooled):
    """Project out the average of each group without forming a projector."""
    z = a.reshape(-1, origins, depths, a.shape[1])
    axes = (0, 2) if pooled else (0,)
    return (z - z.mean(axis=axes, keepdims=True)).reshape(a.shape)


@dataclass(frozen=True)
class Model:
    """A single query budget. Index zero represents an independent origin."""

    width: int
    origins: int
    keys: np.ndarray
    weights: np.ndarray
    offsets: np.ndarray

    def scores(self, answers):
        """Return a score for every candidate depth. Never infer using future labels."""
        y = labels(answers, 2)
        if y.shape[1] != self.width:
            raise ValueError(f"expected exactly {self.width} answers per row")
        values = np.broadcast_to(self.offsets, (len(y), len(self.offsets))).copy()
        # Avoid allocating rows x queries x prototypes. Unseen categories have
        # zero weight because they are absent from every fitted response.
        for i in range(self.width):
            key = y[:, i].astype(np.int64) + (i << 32)
            idx = np.searchsorted(self.keys, key)
            idx = np.minimum(idx, self.keys.size - 1)
            known = self.keys[idx] == key
            values[known] += self.weights[idx[known]]
        return values.reshape(len(y), self.origins, -1)

    def predict(self, answers, *, exponent=0.5):
        """Choose a distinct origin, then scale its advantage over the runner-up."""
        if not np.isfinite(exponent):
            raise ValueError("exponent must be finite")
        scores = self.scores(answers).max(axis=2)
        return decision(scores, (self.width / 16.0) ** exponent)


def decision(scores, factor):
    """Suppress ties and wins by the independent origin."""
    if not np.isfinite(scores).all() or not np.isfinite(factor) or factor <= 0:
        raise ValueError("invalid scores or scaling factor")
    winner = scores.argmax(axis=1)
    top = np.partition(scores, -2, axis=1)
    gap = top[:, -1] - top[:, -2]
    return winner, np.where((winner > 0) & (gap > 1e-12), gap * factor, 0.0)


def fit(replays, *, ridge=150.0, pooled=False):
    """Fit one prefix from [block, origin, depth, probe] hard labels.

    Depths in the input are the candidate depths used to learn prototypes.
    All origins receive the same total weight. The within-group scatter is
    a sum rather than an average, so the ridge parameter is in count units.
    """
    data = labels(replays, 4)
    blocks, origins, depths, width = data.shape
    if origins < 2 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("need an independent origin, a registered origin and positive ridge")
    bank = data.reshape(-1, width)
    keys, x = _design(bank)
    groups = origins if pooled else origins * depths
    membership = np.eye(groups)
    if pooled:
        membership = membership.repeat(depths, axis=0)
    means = np.tile(membership, (blocks, 1)) * (groups / len(bank))

    # With X the indicator matrix and P the within-group centering operator,
    # solve (ridge I + X.T P X) W = X.T means via the sample Gram matrix.
    if width <= 64:
        kernel = (x @ x.T).toarray()
    else:
        # Pairwise matches are the same inner products without the
        # high cost of multiplying wide, heavily repeated indicators.
        counts = pdist(bank, "hamming")
        np.subtract(1.0, counts, out=counts)
        np.rint(counts * width, out=counts)
        kernel = squareform(counts)
        np.fill_diagonal(kernel, width)
        del counts
    cross = kernel @ means
    h = _center(kernel, origins, depths, pooled)
    system = _center(h.T, origins, depths, pooled)
    system.flat[::len(bank) + 1] += ridge
    rhs = _center(cross, origins, depths, pooled)
    del kernel, h
    sol = solve(system, rhs, assume_a="pos", overwrite_a=True)
    dual = (means - _center(sol, origins, depths, pooled)) / ridge
    offsets = -0.5 * np.einsum("ij,ij->j", cross, dual)
    return Model(width, origins, keys, x.T @ dual, offsets)
