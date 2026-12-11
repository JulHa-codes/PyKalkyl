"""Seeded uniform and weighted sampling from arrays."""

import numpy as np

from .catalog import _integer, _working_array
from .statistical_learning import _outputs, _sample_vector
from .statistical_multivariate import _rng


def _draw_indices(length, k, replace, weights, seed):
    count = _integer(k, 0, "Sample count")
    if not isinstance(replace, (bool, np.bool_)):
        raise ValueError("Replace must be a boolean")
    if not replace and count > length:
        raise ValueError("Cannot sample more observations than available without replacement")
    p = None
    if weights is not None:
        p = _sample_vector(weights, "Weights").astype(float)
        if p.size != length or not np.all(np.isfinite(p) & (p >= 0)) or not np.any(p > 0):
            raise ValueError("Supply one finite nonnegative weight per observation and at least one positive weight")
        p = p / p.max()
        p /= p.sum()
        if not replace and np.count_nonzero(p) < count:
            raise ValueError("Too few positive-weight observations for sampling without replacement")
    return _rng(seed).choice(length, size=count, replace=replace, p=p)


def randsample(population, k, replacement=False, weights=None, *, seed=None):
    """Draw samples from 1 to n or from a vector, with an optional NumPy seed.

    By default the draw is uniform and without replacement. Weights require
    replacement. A scalar population size produces a column of indices.

    Example: randsample(10, 4, seed=2)
    """
    data = np.asarray(population)
    if weights is not None and not replacement:
        raise ValueError("Weighted randsample requires replacement")
    if data.ndim == 0:
        length = _integer(data.item(), 1, "Population size")
        return (_draw_indices(length, k, replacement, weights, seed) + 1)[:, None]
    if data.ndim > 2 or (data.ndim == 2 and 1 not in data.shape):
        raise ValueError("Population must be a vector or a positive integer")
    selected = data.ravel()[_draw_indices(data.size, k, replacement, weights, seed)]
    if data.ndim == 2:
        return selected[None, :] if data.shape[0] == 1 else selected[:, None]
    return selected


def datasample(data, k, dim=None, *, replace=True, weights=None, seed=None, nargout=1):
    """Sample observations along a one-based dimension of an array.

    Defaults to rows of a matrix or elements of a vector. Sampling is with
    replacement by default. A second output gives one-based indices.

    Example: rows, indices = datasample([[1, 2], [3, 4]], 4, seed=2, nargout=2)
    """
    original = np.asarray(data)
    _, working, axis = _working_array(original, dim)
    if axis >= working.ndim:
        raise ValueError("Dimension exceeds the number of data dimensions")
    indices = _draw_indices(working.shape[axis], k, replace, weights, seed)
    result = np.take(working, indices, axis=axis)
    if original.ndim == 1 and axis == 1:
        result = result.ravel()
    return _outputs(nargout, result, (indices + 1)[:, None])
