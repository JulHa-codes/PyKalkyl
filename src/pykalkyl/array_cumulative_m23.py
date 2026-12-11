"""Cumulative operations, differences and phase unwrapping for dense arrays."""

import numpy as np

from .catalog import _integer, _working_array


def _cumulative_inputs(a, dim, direction, nanflag, default):
    directions = ("forward", "reverse")
    missing = {"omitnan": True, "omitmissing": True, "includenan": False, "includemissing": False}
    if isinstance(direction, str) and direction in missing and nanflag is None:
        nanflag, direction = direction, None
    if isinstance(dim, str):
        if dim in directions and direction is None:
            direction = dim
        elif dim in missing and nanflag is None:
            nanflag = dim
        else:
            raise ValueError("Use a dimension, a direction or a missing-value option")
        dim = None
    if direction is not None and direction not in directions:
        raise ValueError("Direction must be 'forward' or 'reverse'")
    if nanflag is not None and (not isinstance(nanflag, str) or nanflag not in missing):
        raise ValueError("Missing-value option must be 'omitnan', 'includenan' or its missing alias")
    original, values, axis = _working_array(a, dim)
    if values.dtype.kind not in "buifc":
        raise ValueError("Dense numeric or logical array is required")
    reverse = direction == "reverse"
    if reverse and axis < values.ndim:
        values = np.flip(values, axis=axis)
    return original, values, axis, reverse, missing.get(nanflag, default)


def _cumulative(a, dim, direction, nanflag, operation, identity):
    original, values, axis, reverse, omit = _cumulative_inputs(a, dim, direction, nanflag, False)
    if axis >= values.ndim:
        return original[()]
    if omit and values.dtype.kind in "fc":
        values = np.where(np.isnan(values), identity, values)
    dtype = np.float64 if values.dtype.kind == "b" else values.dtype
    result = operation(values, axis=axis, dtype=dtype)
    if reverse:
        result = np.flip(result, axis=axis)
    return result.reshape(original.shape)[()]


def cumsum(a, dim=None, direction=None, nanflag=None):
    """Cumulatively sum along a 1-based dimension, defaulting to the first non-singleton.

    Use 'reverse' to start at the end or 'omitnan' to skip missing values.
    Logical inputs produce doubles. Integer overflow follows NumPy's wraparound.

    Example: cumsum([[1, 2], [3, 4]], 1, 'reverse')
    """
    return _cumulative(a, dim, direction, nanflag, np.cumsum, 0)


def cumprod(a, dim=None, direction=None, nanflag=None):
    """Cumulatively multiply along a 1-based dimension, defaulting to the first non-singleton.

    Use 'reverse' to start at the end or 'omitnan' to skip missing values.
    Logical inputs produce doubles. Integer overflow follows NumPy's wraparound.

    Example: cumprod([1, 2, 3, 4])
    """
    return _cumulative(a, dim, direction, nanflag, np.cumprod, 1)


def _complex_extreme(values, axis, greatest, omit):
    if not values.size:
        return values
    flat = values.ravel()
    missing = np.isnan(flat)
    valid = np.flatnonzero(~missing)
    phase = np.angle(flat[valid])
    phase[phase == -np.pi] = np.pi
    order = np.lexsort((phase, np.abs(flat[valid])))
    ordered = valid[order[::-1] if greatest else order]
    ranks = np.full(flat.size, ordered.size, dtype=np.intp)
    ranks[ordered] = np.arange(ordered.size)
    lookup = np.append(flat[ordered], np.asarray(np.nan, dtype=values.dtype))
    result = lookup[np.minimum.accumulate(ranks.reshape(values.shape), axis=axis)]
    if not omit:
        result[np.logical_or.accumulate(missing.reshape(values.shape), axis=axis)] = np.nan
    return result


def _extreme(a, dim, direction, nanflag, greatest):
    original, values, axis, reverse, omit = _cumulative_inputs(a, dim, direction, nanflag, True)
    if axis >= values.ndim:
        return original[()]
    if np.iscomplexobj(values):
        result = _complex_extreme(values, axis, greatest, omit)
    else:
        operation = (np.fmax if omit else np.maximum) if greatest else (np.fmin if omit else np.minimum)
        result = operation.accumulate(values, axis=axis)
    if reverse:
        result = np.flip(result, axis=axis)
    return result.reshape(original.shape)[()]


def cummin(a, dim=None, direction=None, nanflag=None):
    """Compute running minima along a 1-based dimension, omitting NaNs by default.

    Use 'reverse' to start at the end or 'includenan' to propagate NaNs.
    Complex values are compared by magnitude and then by phase.

    Example: cummin([8, 9, 1, 10])
    """
    return _extreme(a, dim, direction, nanflag, False)


def cummax(a, dim=None, direction=None, nanflag=None):
    """Compute running maxima along a 1-based dimension, omitting NaNs by default.

    Use 'reverse' to start at the end or 'includenan' to propagate NaNs.
    Complex values are compared by magnitude and then by phase.

    Example: cummax([[3, 5, 2], [1, 6, 3]], 2)
    """
    return _extreme(a, dim, direction, nanflag, True)


def diff(x, n=1, dim=None):
    """Return nth consecutive differences along one 1-based dimension.

    The default dimension is the first non-singleton one. The selected
    dimension shrinks by n, to a minimum size of zero. Unsigned and logical
    inputs use double-precision differences. Signed integer arithmetic wraps.

    Example: diff([1, 4, 9, 16], 2)
    """
    order = _integer(n, 0, "Difference order")
    original, values, axis = _working_array(x, dim)
    if values.dtype.kind not in "buifc":
        raise ValueError("Dense numeric or logical array is required")
    if order == 0:
        return original[()]
    if axis >= values.ndim:
        if axis >= 64:
            raise ValueError("The result exceeds NumPy's 64-dimensional array limit")
        shape = values.shape + (1,) * (axis - values.ndim) + (0,)
        return np.empty(shape, dtype=values.dtype)
    if values.dtype.kind in "bu":
        values = values.astype(np.float64)
    if order >= values.shape[axis]:
        result = values.take([], axis=axis)
    else:
        result = np.diff(values, n=order, axis=axis)
    return result[0] if original.ndim == 1 and axis == 1 else result


def unwrap(p, tol=None, dim=None):
    """Remove 2π phase jumps along a 1-based dimension.

    The jump tolerance defaults to π. Values smaller than π use π.
    Nonfinite samples split a slice into independent finite runs.

    Example: unwrap([0, 3.0, -3.0, -2.8])
    """
    original, values, axis = _working_array(p, dim)
    if values.dtype.kind not in "buif":
        raise ValueError("Phase angles must be real")
    if tol is None or (isinstance(tol, (list, tuple, np.ndarray)) and np.size(tol) == 0):
        tol = np.pi
    threshold = np.asarray(tol)
    if threshold.ndim or threshold.dtype.kind not in "uif" or not np.isfinite(threshold):
        raise ValueError("Tolerance must be a finite real scalar")
    threshold = max(float(threshold), np.pi)
    if axis >= values.ndim or values.shape[axis] < 2:
        return original[()]
    if values.dtype.kind != "f":
        values = values.astype(np.float64)
    finite = np.isfinite(values)
    if finite.all():
        return np.unwrap(values, discont=threshold, axis=axis).reshape(original.shape)[()]
    moved = np.moveaxis(values, axis, -1)
    result = moved.copy()
    for source, target, valid in zip(moved.reshape(-1, moved.shape[-1]),
                                     result.reshape(-1, result.shape[-1]),
                                     np.moveaxis(finite, axis, -1).reshape(-1, moved.shape[-1])):
        changes = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for start, stop in changes.reshape(-1, 2):
            target[start:stop] = np.unwrap(source[start:stop], discont=threshold)
    return np.moveaxis(result, -1, axis).reshape(original.shape)[()]
