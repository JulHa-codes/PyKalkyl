"""Finite differences and trapezoidal integration for sampled data."""

import numpy as np

from .array_tools import _entries, ndims
from .catalog import _integer, _working_array


def _samples(a):
    a = np.asarray(a)
    if a.dtype.kind not in "buifc":
        raise TypeError("Sample values must be numeric")
    return a.astype(np.float64) if a.dtype.kind in "bui" else a


def _spacing(value, length):
    value = np.asarray(value)
    if value.dtype.kind not in "uif" or not np.all(np.isfinite(value)):
        raise ValueError("Spacing must be real and finite")
    if value.ndim == 0:
        return value[()]
    value = _entries(value, "Coordinates")
    if value.size != length:
        raise ValueError("Supply one coordinate per sample along the specified dimension")
    return np.diff(value.astype(np.float64, copy=False))


def _grid(a, spacings):
    if ndims(a) == 2 and 1 in a.shape[:2]:
        axes = (0,) if a.shape[1] == 1 else (1,)
    else:
        axes = (1, 0, *range(2, ndims(a)))
    if not spacings:
        spacings = (1,) * len(axes)
    elif len(spacings) == 1 and np.ndim(spacings[0]) == 0:
        spacings *= len(axes)
    elif len(spacings) != len(axes):
        raise ValueError("Supply either uniform scalar spacing or one spacing per coordinate axis")
    steps = tuple(_spacing(value, a.shape[axis]) for axis, value in zip(axes, spacings))
    if any(np.any(step == 0) for step in steps):
        raise ValueError("Adjacent sample coordinates must differ")
    if any(np.ndim(step) and np.any(step > 0) and np.any(step < 0) for step in steps):
        raise ValueError("Sample coordinates must be monotonic")
    return axes, steps


def _first_difference(a, step):
    if a.shape[-1] < 2:
        return np.zeros_like(a)
    derivative = np.empty_like(a)
    differences = np.diff(a, axis=-1)
    if np.ndim(step):
        derivative[..., 0] = differences[..., 0] / step[0]
        derivative[..., -1] = differences[..., -1] / step[-1]
        span = step[1:] + step[:-1]
    else:
        derivative[..., 0] = differences[..., 0] / step
        derivative[..., -1] = differences[..., -1] / step
        span = 2 * step
    derivative[..., 1:-1] = (a[..., 2:] - a[..., :-2]) / span
    return derivative


def gradient(a, *spacing, nargout=1):
    """Differentiate samples with central interior and one-sided boundary differences.

    Use uniform spacing or a scalar or coordinate vector per axis. Request multiple
    outputs with nargout for derivatives along columns, rows, and deeper axes.

    Example: gx, gy = gradient([[1, 2, 3], [3, 4, 5]], nargout=2)
    """
    original, working, _ = _working_array(_samples(a), None)
    axes, steps = _grid(working, spacing)
    count = _integer(nargout, 1, "Output count")
    if count > len(axes):
        raise ValueError("nargout exceeds the number of coordinate axes")
    results = []
    for axis, step in zip(axes[:count], steps):
        derivative = _first_difference(np.moveaxis(working, axis, -1), step)
        results.append(np.moveaxis(derivative, -1, axis).reshape(original.shape)[()])
    return results[0] if count == 1 else tuple(results)


def _second_difference(a, step):
    second = np.zeros_like(a)
    if a.shape[-1] < 3:
        return second
    if np.ndim(step):
        slopes = np.diff(a, axis=-1) / step
        second[..., 1:-1] = 2 * np.diff(slopes, axis=-1) / (step[1:] + step[:-1])
    else:
        second[..., 1:-1] = np.diff(a, n=2, axis=-1) / (step * step)
    if a.shape[-1] == 3:
        second[..., 0] = second[..., -1] = second[..., 1]
    else:
        second[..., 0] = 2 * second[..., 1] - second[..., 2]
        second[..., -1] = 2 * second[..., -2] - second[..., -3]
    return second


def del2(a, *spacing):
    """Compute the scaled discrete Laplacian (del2 convention) with extrapolated boundary differences.

    Use uniform spacing or one scalar or coordinate vector per axis in x, y, then page order.

    Example: del2([0, 1, 4, 9, 16])
    """
    original, working, _ = _working_array(_samples(a), None)
    axes, steps = _grid(working, spacing)
    laplacian = np.zeros_like(working)
    for axis, step in zip(axes, steps):
        second = _second_difference(np.moveaxis(working, axis, -1), step)
        laplacian += np.moveaxis(second, -1, axis)
    return (laplacian / (2 * ndims(working))).reshape(original.shape)[()]


def _integration_inputs(args, dim):
    spacing = 1
    if len(args) == 1:
        a = args[0]
    elif len(args) == 2:
        first, second = args
        if dim is None and np.ndim(first) and isinstance(second, (int, float, np.integer, np.floating)):
            a, dim = first, second
        else:
            spacing, a = first, second
    elif len(args) == 3 and dim is None:
        spacing, a, dim = args
    else:
        raise TypeError("Supply Y, X and Y, and an optional dimension")
    original, a, axis = _working_array(_samples(a), dim)
    length = a.shape[axis] if axis < a.ndim else 1
    return original, a, axis, _spacing(spacing, length)


def _integrate(args, dim, cumulative=False):
    original, a, axis, step = _integration_inputs(args, dim)
    if axis >= a.ndim:
        return np.zeros_like(original)[()]
    a = np.moveaxis(a, axis, -1)
    areas = (a[..., 1:] + a[..., :-1]) * 0.5 * step
    if cumulative:
        if a.shape[-1] == 0:
            return original.copy()
        totals = np.cumsum(areas, axis=-1)
        totals = np.concatenate((np.zeros_like(a[..., :1]), totals), axis=-1)
        return np.moveaxis(totals, -1, axis).reshape(original.shape)[()]
    total = np.moveaxis(np.sum(areas, axis=-1, keepdims=True), -1, axis)
    if original.ndim == 0 or (original.ndim == 1 and axis == 1):
        return total[0, 0]
    return total.ravel() if original.ndim == 1 else total


def trapz(*args, dim=None):
    """Integrate sampled data with the trapezoid rule along a 1-based dimension.

    Call trapz(Y) for unit spacing or trapz(X, Y) with coordinates or scalar spacing.
    Use the dim keyword for an unambiguous explicit dimension.

    Example: trapz([0, 1, 3], [0, 2, 6])
    """
    return _integrate(args, dim)


def cumtrapz(*args, dim=None):
    """Accumulate trapezoid areas from zero while retaining the sampled data shape.

    Call cumtrapz(Y) for unit spacing or cumtrapz(X, Y) with coordinates or scalar
    spacing. Use the dim keyword to specify a 1-based dimension.

    Example: cumtrapz([0, 1, 3], [0, 2, 6])
    """
    return _integrate(args, dim, cumulative=True)
