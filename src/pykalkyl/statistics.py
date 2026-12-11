"""Statistics for dense arrays using PyKalkyl dimension conventions."""

from warnings import catch_warnings, filterwarnings

import numpy as np

from .catalog import _working_array, size


_MISSING_FLAGS = ("includenan", "omitnan", "includemissing", "omitmissing")


def _numeric_array(value, name, *, complex_ok=False):
    result = np.asarray(value)
    kinds = "biufc" if complex_ok else "biuf"
    if result.dtype.kind not in kinds:
        raise ValueError(f"{name} must be {'a numeric' if complex_ok else 'a real numeric'} array")
    return result


def _missing_option(dim, missing):
    if isinstance(dim, str) and dim in _MISSING_FLAGS:
        if missing != "includenan":
            raise ValueError("Specify the missing-value option only once")
        dim, missing = None, dim
    if not isinstance(missing, str) or missing not in _MISSING_FLAGS:
        raise ValueError("Missing-value option must be 'includenan' or 'omitnan' (or their 'missing' aliases)")
    return dim, missing.startswith("omit")


def _all_elements(a, dim):
    return (isinstance(dim, str) and dim == "all") or (dim is None and a.shape == (0, 0))


def _reduction_result(result, original, axis):
    if original.ndim == 1 and axis == 0:
        return result[0]
    if original.ndim < 2 and axis is not None:
        return result[0, 0]
    return result


def _variance(a, w, dim, missing):
    if isinstance(w, str) and w in _MISSING_FLAGS and dim is None:
        w, dim = 0, w
    weight = np.asarray(w)
    if weight.ndim != 0 or weight.dtype.kind not in "iuf" or weight not in (0, 1):
        raise ValueError("Weight must be the scalar 0 (sample) or 1 (population)")
    dim, omit = _missing_option(dim, missing)
    original = _numeric_array(a, "Data", complex_ok=True)
    if _all_elements(original, dim):
        working, axis = original, None
        length = working.size
    else:
        _, working, axis = _working_array(original, dim)
        if axis >= working.ndim:
            dtype = original.real.dtype if original.dtype.kind in "fc" else float
            return np.zeros_like(original, dtype=dtype)[()]
        length = working.shape[axis]

    keepdims = axis is not None
    with catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        filterwarnings("ignore", "Degrees of freedom <= 0 for slice", RuntimeWarning)
        if not omit:
            result = np.var(working, axis=axis, ddof=int(weight == 0 and length > 1), keepdims=keepdims)
        else:
            result = np.nanvar(working, axis=axis, keepdims=keepdims)
            if weight == 0:
                count = np.count_nonzero(~np.isnan(working), axis=axis, keepdims=keepdims)
                correction = (count / np.maximum(count - 1, 1)).astype(result.dtype)
                result = result * correction
    return _reduction_result(result, original, axis)


def var(a, w=0, dim=None, missing="includenan"):
    """Compute variance with sample normalization (0) or population normalization (1).

    Use the first non-singleton dimension, a 1-based dimension, or 'all'.
    Supply 'omitnan' to exclude NaNs. Supports real and complex data.

    Example: var([[1, 2], [3, 6]], 0, 1)
    """
    return _variance(a, w, dim, missing)


def std(a, w=0, dim=None, missing="includenan"):
    """Compute standard deviation with sample (0) or population (1) normalization.

    Use the first non-singleton dimension, a 1-based dimension, or 'all'.
    Supply 'omitnan' to exclude NaNs. Supports real and complex data.

    Example: std([1, 2, 3])
    """
    return np.sqrt(_variance(a, w, dim, missing))


def median(a, dim=None, missing="includenan"):
    """Compute the median of real data, using NumPy output types.

    Use the first non-singleton dimension, a 1-based dimension, or 'all'.
    Supply 'omitnan' to exclude NaNs.

    Example: median([1, 2, 8, 10])
    """
    dim, omit = _missing_option(dim, missing)
    original = _numeric_array(a, "Data")
    if _all_elements(original, dim):
        working, axis = original, None
    else:
        _, working, axis = _working_array(original, dim)
        if axis >= working.ndim:
            return original[()]

    operation = np.nanmedian if omit else np.median
    with catch_warnings(), np.errstate(invalid="ignore"):
        filterwarnings("ignore", "(?:Mean of empty slice|All-NaN slice encountered)", RuntimeWarning)
        result = operation(working, axis=axis, keepdims=axis is not None)
    return _reduction_result(result, original, axis)


def corrcoef(a, b=None, *, rows="all"):
    """Return Pearson correlation coefficients for real data.

    With one matrix, each column is a variable and each row an observation.
    With two equally shaped arrays, flatten both in column-major order.
    Use rows='complete' to omit rows that contain NaNs.

    Example: corrcoef([1, 2, 3], [3, 2, 1])
    """
    if not isinstance(rows, str) or rows not in ("all", "complete"):
        raise ValueError("Rows must be 'all' or 'complete'")
    data = _numeric_array(a, "A")
    if b is not None:
        other = _numeric_array(b, "B")
        if size(data) != size(other):
            raise ValueError("A and B must have the same size")
        if data.size == 1:
            left, right = data.item(), other.item()
            return 1.0 if np.isfinite(left) and np.isfinite(right) and left != right else np.nan
        data = np.column_stack((data.ravel(order="F"), other.ravel(order="F")))
    else:
        if data.ndim > 2:
            raise ValueError("A single input must be a vector or matrix")
        if data.ndim < 2 or 1 in data.shape or data.shape == (0, 0):
            data = data.reshape(-1, 1)

    if rows == "complete":
        data = data[~np.isnan(data).any(axis=1)]
    observations, variables = data.shape
    if observations < 2 or variables == 0:
        return np.full((variables, variables), np.nan).squeeze()[()]
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.corrcoef(data, rowvar=False).reshape(variables, variables)
    constant = np.all(data == data[0], axis=0)
    result[constant, :] = np.nan
    result[:, constant] = np.nan
    valid = np.flatnonzero(np.isfinite(result.diagonal()))
    result[valid, valid] = 1.0
    return result.squeeze()[()]


def _percentiles(samples, fractions, method):
    """Interpolate over the last axis of each slice after excluding NaNs."""
    dtype = samples.dtype if samples.dtype.kind == "f" else np.float64
    if samples.shape[-1] == 0:
        return np.full((*samples.shape[:-1], fractions.size), np.nan, dtype=dtype)

    count = np.count_nonzero(~np.isnan(samples), axis=-1, keepdims=True)
    if method in ("midpoint", "exact"):
        index = count * fractions - 0.5
    elif method == "inclusive":
        index = (count - 1) * fractions
    else:
        index = (count + 1) * fractions - 1
    index = np.clip(index, 0, np.maximum(count - 1, 0))
    lower = np.floor(index).astype(np.intp)
    upper = np.ceil(index).astype(np.intp)
    values = np.sort(samples, axis=-1)
    low = np.take_along_axis(values, lower, axis=-1)
    high = np.take_along_axis(values, upper, axis=-1)
    fraction = index - lower
    with np.errstate(invalid="ignore"):
        result = np.where(lower == upper, low, (1 - fraction) * low + fraction * high)
    return result.astype(dtype, copy=False)


def prctile(a, pct, dim=None, *, method="midpoint"):
    """Compute real-data percentiles for percentages from 0 to 100, omitting NaNs.

    Use the first non-singleton dimension, a 1-based dimension, or 'all'.
    Supported methods are 'midpoint' (also 'exact'), 'inclusive', and 'exclusive'.

    Example: prctile([1, 2, 3, 4, 5], [25, 50, 75])
    """
    if not isinstance(method, str) or method not in ("midpoint", "exact", "inclusive", "exclusive"):
        raise ValueError("Method must be 'midpoint', 'exact', 'inclusive', or 'exclusive'")
    percentages = _numeric_array(pct, "Percentages")
    if percentages.ndim > 2 or (percentages.ndim == 2 and 1 not in percentages.shape):
        raise ValueError("Percentages must be a scalar or vector")
    if not np.all((percentages >= 0) & (percentages <= 100)):
        raise ValueError("Percentages must be between 0 and 100")
    fractions = percentages.reshape(-1).astype(float) / 100

    original = _numeric_array(a, "Data")
    if _all_elements(original, dim):
        result = _percentiles(original.ravel(), fractions, method)
        return result[0] if fractions.size == 1 else result.reshape(-1, 1)
    _, working, axis = _working_array(original, dim)
    if axis >= working.ndim:
        if fractions.size == 1:
            dtype = original.dtype if original.dtype.kind == "f" else np.float64
            return original.astype(dtype, copy=False)[()]
        if axis >= 64:
            raise ValueError("Dimension exceeds the NumPy array limit of 64 dimensions")
        working = working.reshape(working.shape + (1,) * (axis + 1 - working.ndim))

    last_axis = np.moveaxis(working, axis, -1)
    result = np.moveaxis(_percentiles(last_axis, fractions, method), -1, axis)
    if original.ndim == 0 and axis < 2:
        return result[0, 0] if fractions.size == 1 else result.ravel()
    if original.ndim == 1 and result.ndim == 2 and result.shape[0] == 1:
        return result[0, 0] if axis == 1 and fractions.size == 1 else result[0]
    return result
