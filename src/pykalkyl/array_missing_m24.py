"""Detect, remove and fill missing values in dense arrays."""

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator, interp1d

from .array_binning_m23 import _numeric
from .array_windows_m24 import _sample_points, movmean, movmedian
from .catalog import _integer, _working_array
from .statistical_learning import _outputs


def _missing(values):
    if values.dtype.kind in "fc":
        return np.isnan(values)
    if values.dtype.kind in "mM":
        return np.isnat(values)
    if values.dtype.kind == "O":
        return np.fromiter((item is None or (
            isinstance(item, (float, complex, np.floating, np.complexfloating)) and np.isnan(item))
            for item in values.flat), dtype=bool, count=values.size).reshape(values.shape)
    return np.zeros(values.shape, dtype=bool)


def ismissing(a, indicator=None):
    """Locate missing elements or entries matching explicit indicators.

    Standard markers are numeric NaN, NumPy NaT, and Python None. Explicit
    indicators replace the default marker list.

    Example: ismissing([1.0, -99, 2.0], -99)
    """
    values = np.asarray(a)
    if indicator is None:
        return _missing(values)[()]
    markers = np.asarray(indicator)
    if sum(length > 1 for length in markers.shape) > 1:
        raise ValueError("Missing indicators must be a scalar or vector")
    result = np.isin(values, markers)
    if np.any(_missing(markers)):
        result |= _missing(values)
    return result[()]


def anymissing(a):
    """Return true if any entry is a standard missing value.

    Example: anymissing([3.0, float('nan')])
    """
    return bool(np.any(ismissing(a)))


def standardizeMissing(a, indicator):
    """Replace explicit indicators with NaN or NaT in supported dense arrays.

    Integer and logical arrays are converted to floating point if needed.

    Example: standardizeMissing([1, -999, 3], -999)
    """
    values = np.asarray(a)
    marker = ismissing(values, indicator)
    if values.dtype.kind == "M":
        return np.where(marker, np.datetime64("NaT"), values)[()]
    if values.dtype.kind == "m":
        return np.where(marker, np.timedelta64("NaT"), values)[()]
    values = _numeric(values, "Input")
    if not np.any(marker):
        return values.copy()[()]
    if values.dtype.kind not in "fc":
        values = values.astype(float)
    return np.where(marker, np.array(np.nan, dtype=values.dtype), values)[()]


def _missing_locations(a, locations):
    values = np.asarray(a)
    if locations is None:
        return _missing(values)
    mask = np.asarray(locations)
    if mask.shape != values.shape or mask.dtype.kind != "b":
        raise ValueError("Missing locations must be a logical array with the input shape")
    return mask


def rmmissing(a, dim=None, *, min_num_missing=1, missing_locations=None, nargout=1):
    """Remove incomplete rows, columns, or elements of a vector.

    Supply a missing-count threshold or a matching logical mask.
    Use nargout=2 for the removal mask along the operating dimension.

    Example: rmmissing([[1, 3], [float('nan'), 4], [2, 5]], nargout=2)
    """
    original, values, axis = _working_array(a, dim)
    if values.ndim != 2 or axis > 1:
        raise ValueError("Vector or matrix and a dimension of 1 or 2 is required")
    threshold = _integer(min_num_missing, 0, "Minimum missing count")
    missing = _missing_locations(original, missing_locations).reshape(values.shape)
    removed = (np.count_nonzero(missing, axis=1 - axis) >= threshold)
    trimmed = values.compress(~removed, axis=axis)
    if original.ndim == 0:
        return _outputs(nargout, trimmed.item() if trimmed.size else trimmed, bool(removed[0]))
    if original.ndim == 1 and axis == 1:
        return _outputs(nargout, trimmed[0], removed)
    return _outputs(nargout, trimmed, removed[:, None] if axis == 0 else removed[None, :])


def _interpolate(x, y, target, method):
    left = np.searchsorted(x, target, side="right") - 1
    right = np.searchsorted(x, target, side="left")
    if method == "previous":
        return np.where(left >= 0, y[left.clip(0, x.size - 1)], np.nan)
    if method == "next":
        return np.where(right < x.size, y[right.clip(0, x.size - 1)], np.nan)
    if method == "nearest":
        lo, hi = left.clip(0, x.size - 1), right.clip(0, x.size - 1)
        return y[np.where(target - x[lo] < x[hi] - target, lo, hi)]
    if x.size == 1:
        return np.full(target.shape, y[0])
    if method == "linear":
        return interp1d(x, y, fill_value="extrapolate", assume_sorted=True)(target)
    if method == "spline":
        return CubicSpline(x, y)(target)
    if np.iscomplexobj(y):
        raise ValueError("PCHIP and Makima require real data")
    if method == "pchip":
        return PchipInterpolator(x, y)(target)
    return Akima1DInterpolator(x, y, method="makima", extrapolate=True)(target)


_INTERPOLATORS = ("previous", "next", "nearest", "linear", "spline", "pchip", "makima")


def _fill_values(value, shape):
    constant = _numeric(value, "Fill value")
    if constant.size == np.prod(shape):
        return constant.reshape(shape, order="F")
    return np.broadcast_to(constant, shape)


def fillmissing(a, method, parameter=None, dim=None, *, sample_points=None, end_values="extrap",
                max_gap=None, missing_locations=None, nargout=1):
    """Fill gaps in numeric data along a 1-based dimension.

    Supports constants, previous/next/nearest neighbors, linear, spline,
    PCHIP and Makima interpolation, or moving mean/median. Optional
    sample points, gap and endpoint rules control which entries are filled.
    Use nargout=2 for the logical mask of filled entries.

    Example: fillmissing([0.0, float('nan'), 4.0], 'linear', nargout=2)
    """
    if method not in (*_INTERPOLATORS, "constant", "movmean", "movmedian"):
        raise ValueError("Unknown fill method")
    if method in _INTERPOLATORS and parameter is not None:
        if dim is not None:
            raise ValueError("Specify the dimension only once")
        dim, parameter = parameter, None
    original, working, axis = _working_array(_numeric(a, "Input"), dim)
    mask = _missing_locations(original, missing_locations)
    if axis >= 64:
        raise ValueError("The result exceeds NumPy's 64-dimensional array limit")
    shape = working.shape + (1,) * (axis + 1 - working.ndim)
    values = np.moveaxis(working.reshape(shape), axis, -1)
    masks = np.moveaxis(mask.reshape(shape), axis, -1)
    length = values.shape[-1]
    x = np.arange(length, dtype=float) if sample_points is None else _sample_points(sample_points, length)
    if max_gap is not None:
        max_gap = _numeric(max_gap, "Maximum gap")
        if max_gap.ndim or np.iscomplexobj(max_gap) or np.isnan(max_gap) or max_gap < 0:
            raise ValueError("Maximum gap must be a nonnegative real scalar")
    if isinstance(end_values, str) and end_values not in ("extrap", "none", *_INTERPOLATORS[:3]):
        raise ValueError("Unknown endpoint fill")
    if method == "constant" and parameter is None:
        raise ValueError("Provide a constant fill value")
    if method in ("movmean", "movmedian") and parameter is None:
        raise ValueError("Provide a moving window")
    constant = _fill_values(parameter, values.shape[:-1]) if method == "constant" else None
    end_fill = _fill_values(end_values, values.shape[:-1]) if not isinstance(end_values, str) else None
    dtype = values.dtype if values.dtype.kind in "fc" else np.dtype("float64")
    if np.iscomplexobj(constant) or np.iscomplexobj(end_fill):
        dtype = np.result_type(dtype, np.complex64)
    result = values.astype(dtype, copy=True)
    filled = np.zeros(values.shape, dtype=bool)
    for indices in np.ndindex(values.shape[:-1]):
        missing = masks[indices]
        if not np.any(missing):
            continue
        valid = ~missing
        proposed = np.full(length, np.nan, dtype=dtype)
        if method == "constant":
            proposed[...] = constant[indices]
        elif method in ("movmean", "movmedian"):
            data = np.where(valid, values[indices], np.nan)
            operation = movmean if method == "movmean" else movmedian
            proposed[:] = operation(data, parameter, missing="omitnan", sample_points=sample_points)
        elif np.any(valid):
            proposed[missing] = _interpolate(x[valid], values[indices][valid], x[missing], method)

        starts = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        for begin, stop in starts.reshape(-1, 2):
            end = begin == 0 or stop == length
            if max_gap is not None and not (end and stop - begin == 1):
                gap = x[min(stop, length - 1)] - x[max(begin - 1, 0)]
                if gap > max_gap:
                    continue
            if end and end_fill is not None:
                proposed[begin:stop] = end_fill[indices]
            elif end and end_values == "none":
                continue
            elif end and end_values in _INTERPOLATORS[:3] and np.any(valid):
                proposed[begin:stop] = _interpolate(x[valid], values[indices][valid], x[begin:stop], end_values)
            take = ~np.isnan(proposed[begin:stop])
            result[indices][begin:stop][take] = proposed[begin:stop][take]
            filled[indices][begin:stop] = take
    if original.dtype.kind not in "fc" and not np.any(filled):
        result = result.astype(original.dtype)
    return _outputs(nargout, np.moveaxis(result, -1, axis).reshape(original.shape)[()],
                    np.moveaxis(filled, -1, axis).reshape(original.shape)[()])
