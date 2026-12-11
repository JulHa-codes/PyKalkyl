"""Multidimensional covariance, quantiles, interquartile ranges, and modes."""

from math import prod

import numpy as np

from .array_reductions_m24 import _dimensions, _restore
from .array_tools import _entries
from .array_ordering_m23 import _sort_keys
from .catalog import _integer
from .container_types_m26 import CellArray
from .statistics import _numeric_array, _percentiles
from .statistical_learning import _outputs


def _covariance(data, w):
    if data.shape[0] == 0:
        return np.full((data.shape[1], data.shape[1]), np.nan, dtype=data.dtype)
    with np.errstate(invalid="ignore"):
        centered = data - np.mean(data, axis=0, keepdims=True)
        length = max(data.shape[0] - (w == 0), 1)
        return centered.conj().T @ centered / length


def cov(a, *args, w=None, nanflag="includenan"):
    """Compute covariance of matrix columns or of two flattened equal-length inputs.

    Weight 0 uses sample normalization, and weight 1 uses population
    normalization. Use omitrows for complete rows or partialrows for pairwise deletion.

    Example: cov([[1, 2], [2, 4], [3, 8]], 0)
    """
    if args and isinstance(args[-1], str):
        args, nanflag = args[:-1], args[-1]
    if len(args) > 2 or (len(args) == 2 and w is not None):
        raise TypeError("Supply optional B, weight and missing-value option once")
    if len(args) == 2:
        b, w = args
    elif len(args) == 1 and w is None and np.ndim(args[0]) == 0 and args[0] in (0, 1):
        b, w = None, args[0]
    else:
        b = args[0] if args else None
    w = 0 if w is None else w
    if np.ndim(w) or w not in (0, 1) or nanflag not in ("includenan", "includemissing", "omitrows", "partialrows"):
        raise ValueError("Choose weight 0 or 1 and includenan, omitrows or partialrows")
    data = _numeric_array(a, "A", complex_ok=True)
    vector = data.ndim <= 1 or (data.ndim == 2 and (1 in data.shape or data.shape == (0, 0)))
    if b is not None:
        other = _numeric_array(b, "B", complex_ok=True)
        if data.size != other.size:
            raise ValueError("A and B must have the same number of elements")
        data = np.column_stack((data.ravel(order="F"), other.ravel(order="F")))
        vector = False
    elif vector:
        data = data.reshape(-1, 1)
    elif data.ndim != 2:
        raise ValueError("A single input must be a vector or a matrix")
    if data.dtype.kind not in "fc":
        data = data.astype(float)
    missing = np.isnan(data)
    if nanflag == "omitrows":
        data = data[~missing.any(axis=1)]
    if nanflag == "partialrows" and missing.any():
        count = data.shape[1]
        result = np.empty((count, count), dtype=data.dtype)
        for j in range(count):
            for i in range(j + 1):
                mask = ~(missing[:, i] | missing[:, j])
                value = _covariance(data[mask][:, [i, j]], w)[0, 1]
                result[i, j], result[j, i] = value, np.conjugate(value)
    else:
        result = _covariance(data, w)
    return result[0, 0] if vector else result


def _layout(values, dim):
    original, working, axes = _dimensions(values, dim)
    if axes is None:
        return original, working.ravel(order="F"), None, ()
    if not axes:
        requested = min(_integer(x, 1, "Dimension") - 1 for x in _entries(dim, "Dimensions"))
        if requested >= 64:
            raise ValueError("Dimension exceeds the supported NumPy limit")
        working = working.reshape(working.shape + (1,) * (requested + 1 - working.ndim))
        axes = (requested,)
    kept = tuple(i for i in range(working.ndim) if i not in axes)
    shape = tuple(working.shape[i] for i in kept)
    slices = working.transpose((*kept, *axes)).reshape(
        (*shape, prod(working.shape[i] for i in axes)))
    return original, slices, axes, working.shape


def _reinsert(result, original, axes, tensor_shape):
    # result stores one or more output values along its final axis.
    count = result.shape[-1]
    if axes is None:
        return result[0] if count == 1 else result.reshape(count, 1)
    axis = axes[0]
    position = sum(i not in axes for i in range(axis))
    result = np.moveaxis(result, -1, position)
    shape = [1 if i in axes else n for i, n in enumerate(tensor_shape)]
    shape[axis] = count
    if original.ndim < 2 and result.size == 1:
        return result.reshape(())[()]
    return _restore(result.reshape(shape), original, axis)


def _quantile_parts(a, probabilities, dim, method):
    if method not in ("midpoint", "exact", "inclusive", "exclusive"):
        raise ValueError("Use midpoint, inclusive or exclusive quantiles")
    original, samples, axes, shape = _layout(_numeric_array(a, "Data"), dim)
    q = _percentiles(samples, probabilities, method)
    return original, q, axes, shape


def quantile(a, p, dim=None, *, method="midpoint"):
    """Compute quantiles across 1-based dimensions or all elements, ignoring NaNs.

    Supply probabilities in [0,1], or an integer n>1 for n evenly spaced
    probability levels. Use midpoint, inclusive or exclusive interpolation.

    Example: quantile([[1, 2], [5, 6], [9, 10]], [0.25, 0.75])
    """
    fractions = _entries(_numeric_array(p, "Probabilities"), "Probabilities")
    if fractions.size == 1 and fractions[0] > 1:
        count = _integer(fractions[0], 2, "Number of probabilities")
        fractions = np.arange(1, count + 1, dtype=float) / (count + 1)
    elif not np.all((0 <= fractions) & (fractions <= 1)):
        raise ValueError("Probabilities must lie in [0,1]")
    original, q, axes, shape = _quantile_parts(a, fractions.astype(float), dim, method)
    return _reinsert(q, original, axes, shape)


def iqr(a, dim=None, *, nargout=1):
    """Return the midpoint interquartile range and optionally the lower and upper quartiles.

    Use a scalar 1-based dimension, a vector of dimensions, or 'all'.

    Example: iqr([1, 2, 5, 9, 12], nargout=2)
    """
    original, q, axes, shape = _quantile_parts(a, np.array([0.25, 0.75]), dim, "midpoint")
    with np.errstate(invalid="ignore"):
        spread = q[..., 1:] - q[..., :1]
    return _outputs(nargout, _reinsert(spread, original, axes, shape), _reinsert(q, original, axes, shape))


def mode(a, dim=None, *, nargout=1):
    """Compute per-slice modes, ignoring NaNs and choosing the smallest tied value.

    With nargout=2 also return frequencies. A third output is a cell array
    with all equally frequent values. Dim is 1-based, a vector, or 'all'.

    Example: mode([[2, 9], [1, 9], [2, 8], [1, 9]], 1, nargout=3)
    """
    if nargout not in (1, 2, 3):
        raise ValueError("Choose one, two or three outputs")
    original, samples, axes, shape = _layout(_numeric_array(a, "Data", complex_ok=True), dim)
    layout = samples.shape[:-1]
    dtype = samples.dtype if samples.shape[-1] or samples.dtype.kind in "fc" else np.float64
    values = np.empty((*layout, 1), dtype=dtype)
    frequency = np.zeros((*layout, 1), dtype=int)
    ties = np.empty((*layout, 1), dtype=object) if nargout == 3 else None
    for idx in np.ndindex(layout):
        sample = samples[idx]
        distinct, counts = np.unique(sample[~np.isnan(sample)], return_counts=True)
        if len(counts):
            maximum = counts.max()
            candidates = distinct[counts == maximum]
            if np.iscomplexobj(candidates) and len(candidates) > 1:
                keys = _sort_keys(candidates, False, "last", "auto")
                candidates = candidates[np.lexsort(keys[::-1])]
            value = candidates[0]
        else:
            maximum, candidates, value = 0, distinct, np.nan
        values[idx + (0,)] = value
        frequency[idx + (0,)] = maximum
        if ties is not None:
            ties[idx + (0,)] = candidates
    result = _reinsert(values, original, axes, shape)
    if nargout == 1:
        return result
    count = _reinsert(frequency, original, axes, shape)
    if ties is None:
        return result, count
    if axes is None or original.ndim == 0:
        cells = CellArray((1, 1), [ties.flat[0]])
    else:
        target = tuple(1 if i in axes else n for i, n in enumerate(shape))
        cells = CellArray(target, ties.reshape(target).ravel(order="F"))
    return result, count, cells
