"""Moving statistics and local extrema along dense numeric dimensions."""

from warnings import catch_warnings, filterwarnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

from .array_binning_m23 import _numeric
from .array_reductions_m24 import _missing_flag, _restore
from .catalog import _integer, _working_array
from .statistical_learning import _outputs
from .statistics import _MISSING_FLAGS


def _sample_points(points, size):
    raw = _numeric(points, "Sample points")
    if np.iscomplexobj(raw) or sum(length > 1 for length in raw.shape) > 1 or raw.size != size:
        raise ValueError("Sample points must be a real vector matching the operating dimension")
    values = raw.astype(float).ravel()
    if not np.isfinite(values).all() or np.any(values[1:] <= values[:-1]):
        raise ValueError("Sample points must be finite and strictly increasing")
    return values


def _window_bounds(k, size, sample_points):
    window = _numeric(k, "Window")
    if window.size not in (1, 2) or np.iscomplexobj(window):
        raise ValueError("One window length or two nonnegative offsets is required")
    window = window.ravel()
    if sample_points is not None:
        coordinates = _sample_points(sample_points, size)
        if not np.isfinite(window).all() or np.any(window < 0) or (window.size == 1 and window[0] == 0):
            raise ValueError("Invalid sample-point window")
        if window.size == 1:
            half = window[0] / 2
            return (np.searchsorted(coordinates, coordinates - half),
                    np.searchsorted(coordinates, coordinates + half))
        return (np.searchsorted(coordinates, coordinates - window[0]),
                np.searchsorted(coordinates, coordinates + window[1], side="right"))
    if window.size == 1:
        width = _integer(window[0], 1, "Window length")
        before, after = width // 2, (width - 1) // 2
    else:
        before, after = (_integer(offset, 0, "Window offset") for offset in window)
    indexes = np.arange(size)
    # Clip huge windows before subtracting them from fixed-width indices.
    return indexes - min(before, size + 1), indexes + min(after, size + 1) + 1


def _moving_value(values, operation, omit, weight):
    with catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        filterwarnings("ignore", category=RuntimeWarning)
        if operation in ("std", "var"):
            if omit:
                result = np.nanvar(values, axis=-1)
                count = np.count_nonzero(~np.isnan(values), axis=-1)
                if weight == 0:
                    result *= (count / np.maximum(count - 1, 1)).astype(result.dtype)
            else:
                result = np.var(values, axis=-1, ddof=int(weight == 0 and values.shape[-1] > 1))
            return np.sqrt(result) if operation == "std" else result
        if operation == "mad":
            median = np.nanmedian if omit else np.median
            return median(np.abs(values - median(values, axis=-1, keepdims=True)), axis=-1)
        reducer = getattr(np, ("nan" if omit else "") + operation)
        if operation in ("max", "min") and np.iscomplexobj(values):
            raise ValueError("Moving extrema require real data")
        return reducer(values, axis=-1)


def _moving(a, k, dim, missing, endpoints, sample_points, operation, weight=0):
    if isinstance(dim, str) and dim in _MISSING_FLAGS:
        missing, dim = dim, None
    omit = _missing_flag(missing)
    original, values, axis = _working_array(_numeric(a, "Input"), dim)
    if axis >= 64:
        raise ValueError("The result exceeds NumPy's 64-dimensional array limit")
    working = values.reshape(values.shape + (1,) * (axis + 1 - values.ndim))
    work = np.moveaxis(working, axis, -1)
    size = work.shape[-1]
    left, right = _window_bounds(k, size, sample_points)
    if isinstance(endpoints, str):
        if endpoints not in ("shrink", "discard", "fill"):
            raise ValueError("Endpoints must be 'shrink', 'discard', 'fill', or a scalar")
        fill = np.nan
        extend = endpoints == "fill"
    else:
        fill = _numeric(endpoints, "Endpoint fill")
        if fill.ndim != 0:
            raise ValueError("Endpoint fill must be scalar")
        extend = True
    if sample_points is not None and (extend or endpoints == "discard"):
        raise ValueError("Sample-point windows support only shrink endpoints")
    if operation == "mad" and np.iscomplexobj(work):
        raise ValueError("Moving median absolute deviation requires real data")
    dtype = (work.dtype if work.dtype.kind in "fc" or operation in ("min", "max") else float)
    work = work.astype(dtype, copy=False)
    if not size:
        return original.astype(dtype, copy=True)[()]
    if extend:
        # Repeated boundary values count toward normalization, even when the
        # requested window spans more samples than the input.
        offsets = np.asarray(k).ravel()
        if offsets.size == 1:
            width = _integer(offsets[0], 1, "Window length")
            before, after = width // 2, (width - 1) // 2
        else:
            before, after = (_integer(offset, 0, "Window offset") for offset in offsets)
        padded = np.pad(work.astype(np.result_type(work.dtype, fill), copy=False),
                        [(0, 0)] * (work.ndim - 1) + [(before, after)], constant_values=fill)
        windows = sliding_window_view(padded, before + after + 1, axis=-1)
        result = _window_blocks(windows, operation, omit, weight)
    else:
        valid = (left >= 0) & (right <= size)
        if endpoints == "discard":
            left, right = left[valid], right[valid]
            valid = np.ones(left.size, dtype=bool)
        result_shape = (*work.shape[:-1], left.size)
        if not left.size:
            result = np.empty(result_shape, dtype=work.real.dtype if operation in ("std", "var") else work.dtype)
        elif sample_points is None and np.any(valid):
            first, last = np.flatnonzero(valid)[[0, -1]]
            width = right[first] - left[first]
            windows = sliding_window_view(work[..., left[first]:right[last]], width, axis=-1)
            initial = [_moving_value(work[..., :r], operation, omit, weight)[..., None]
                       for r in right[:first]]
            middle = _window_blocks(windows, operation, omit, weight)
            final = [_moving_value(work[..., l:], operation, omit, weight)[..., None]
                     for l in left[last + 1:]]
            result = np.concatenate((*initial, middle, *final), axis=-1) if initial or final else middle
        else:
            result = np.stack([_moving_value(work[..., max(l, 0):min(r, size)], operation, omit, weight)
                               for l, r in zip(left, right)], axis=-1)
    result = np.moveaxis(result, -1, axis)
    if axis >= values.ndim and result.size == original.size:
        return result.reshape(original.shape)[()]
    return _restore(result, original)


def _window_blocks(windows, operation, omit, weight):
    # Avoid materializing very large median/deviation temporaries at once.
    width = windows.shape[-1]
    views = max(int(np.prod(windows.shape[:-2])), 1)
    block = max(1, 524288 // (width * views))
    return np.concatenate([_moving_value(windows[..., i:i + block, :], operation, omit, weight)
                           for i in range(0, windows.shape[-2], block)], axis=-1)


def movmax(a, k, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Compute a moving maximum along a 1-based dimension of real data.

    Use a centered window length or [backward, forward] offsets, a NaN flag,
    endpoint treatment, and optional increasing sample points.

    Example: movmax([1, 3, 0, 5], 3)
    """
    return _moving(a, k, dim, missing, endpoints, sample_points, "max")


def movmin(a, k, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Compute a moving minimum along a 1-based dimension of real data.

    Use a centered window length or [backward, forward] offsets, a NaN flag,
    endpoint treatment, and optional increasing sample points.

    Example: movmin([1, 3, 0, 5], [1, 0])
    """
    return _moving(a, k, dim, missing, endpoints, sample_points, "min")


def movsum(a, k, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Sum moving windows along a 1-based dimension of numeric data.

    Use a centered window length or [backward, forward] offsets, a NaN flag,
    endpoint treatment, and optional increasing sample points.

    Example: movsum([1, 2, 3, 4], 3, endpoints='discard')
    """
    return _moving(a, k, dim, missing, endpoints, sample_points, "sum")


def movprod(a, k, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Multiply values in moving numeric windows along a 1-based dimension.

    Use a centered window length or [backward, forward] offsets, a NaN flag,
    endpoint treatment, and optional increasing sample points.

    Example: movprod([1, 2, 3, 4], 2)
    """
    return _moving(a, k, dim, missing, endpoints, sample_points, "prod")


def movmean(a, k, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Average moving windows along a 1-based dimension of numeric data.

    Use a centered window length or [backward, forward] offsets, a NaN flag,
    endpoint treatment, and optional increasing sample points.

    Example: movmean([0, 10, 20, 30], 2, sample_points=[0, 1, 3, 4])
    """
    return _moving(a, k, dim, missing, endpoints, sample_points, "mean")


def movmedian(a, k, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Compute moving medians along a 1-based dimension of real numeric data.

    Use a centered window length or [backward, forward] offsets, a NaN flag,
    endpoint treatment, and optional increasing sample points.

    Example: movmedian([1, 2, 90, 4, 5], 3)
    """
    if np.iscomplexobj(a):
        raise ValueError("Moving medians require real data")
    return _moving(a, k, dim, missing, endpoints, sample_points, "median")


def movmad(a, k, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Compute moving median absolute deviations for real numeric data.

    Use a centered window length or [backward, forward] offsets, a NaN flag,
    endpoint treatment, and optional increasing sample points.

    Example: movmad([1, 2, 90, 4, 5], 3)
    """
    return _moving(a, k, dim, missing, endpoints, sample_points, "mad")


def _weight(w, dim, missing):
    if isinstance(w, str) and w in _MISSING_FLAGS:
        return 0, dim, w
    weights = np.asarray(w)
    if weights.ndim != 0 or weights.dtype.kind not in "uif" or weights not in (0, 1):
        raise ValueError("Weight must be 0 (sample) or 1 (population)")
    return int(weights), dim, missing


def movstd(a, k, w=0, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Compute moving standard deviations along a 1-based dimension.

    Supports centered or asymmetric windows, NaN flags, endpoint treatment,
    and increasing sample points. Use w=0 for sample or 1 for population.

    Example: movstd([1, 2, 6, 4], 3, 1)
    """
    w, dim, missing = _weight(w, dim, missing)
    return _moving(a, k, dim, missing, endpoints, sample_points, "std", w)


def movvar(a, k, w=0, dim=None, missing="includenan", *, endpoints="shrink", sample_points=None):
    """Compute moving variances along a 1-based dimension.

    Supports centered or asymmetric windows, NaN flags, endpoint treatment,
    and increasing sample points. Use w=0 for sample or 1 for population.

    Example: movvar([1, 2, 6, 4], [1, 0])
    """
    w, dim, missing = _weight(w, dim, missing)
    return _moving(a, k, dim, missing, endpoints, sample_points, "var", w)


def _local_extrema(a, dim, flat_selection, min_prominence, nargout, minima):
    original, values, axis = _working_array(_numeric(a, "Input"), dim)
    if np.iscomplexobj(values):
        raise ValueError("Local extrema require real data")
    prominence = np.asarray(min_prominence)
    if prominence.ndim or prominence.dtype.kind not in "uif" or np.isnan(prominence) or prominence < 0:
        raise ValueError("Minimum prominence must be a nonnegative scalar")
    if flat_selection not in ("center", "first", "last", "all"):
        raise ValueError("Flat selection must be 'center', 'first', 'last' or 'all'")
    mask = np.zeros(values.shape, dtype=bool)
    heights = np.zeros(values.shape)
    if axis < values.ndim and values.size:
        source = np.moveaxis(values, axis, -1)
        targets = np.moveaxis(mask, axis, -1)
        properties = np.moveaxis(heights, axis, -1)
        for outer in np.ndindex(source.shape[:-1]):
            series = source[outer]
            valid = np.flatnonzero(~np.isnan(series))
            data = series[valid].astype(float)
            if minima:
                data = -data
            _, measures = find_peaks(data, prominence=float(prominence), plateau_size=(1, None))
            for left, right, height in zip(measures["left_edges"], measures["right_edges"],
                                           measures["prominences"]):
                locations = {"center": valid[(left + right + 1) // 2], "first": valid[left],
                             "last": valid[right], "all": valid[left:right + 1]}[flat_selection]
                targets[outer][locations] = True
                properties[outer][locations] = height
    return _outputs(nargout, mask.reshape(original.shape)[()], heights.reshape(original.shape)[()])


def islocalmax(a, dim=None, *, flat_selection="center", min_prominence=0, nargout=1):
    """Detect interior local maxima along a 1-based dimension, ignoring NaNs.

    Set a plateau selection and minimum prominence. Use nargout=2 for
    prominence at the selected maxima and zero elsewhere.

    Example: islocalmax([0, 2, 2, 0, 3, 1], flat_selection='all', nargout=2)
    """
    return _local_extrema(a, dim, flat_selection, min_prominence, nargout, False)


def islocalmin(a, dim=None, *, flat_selection="center", min_prominence=0, nargout=1):
    """Detect interior local minima along a 1-based dimension, ignoring NaNs.

    Set a plateau selection and minimum prominence. Use nargout=2 for
    prominence at the selected minima and zero elsewhere.

    Example: islocalmin([3, 1, 2, 0, 4], nargout=2)
    """
    return _local_extrema(a, dim, flat_selection, min_prominence, nargout, True)
