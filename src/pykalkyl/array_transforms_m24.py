"""Dense array normalization, accuracy metrics, trends and resizing."""

from warnings import catch_warnings, filterwarnings

import numpy as np

from .array_binning_m23 import _numeric
from .array_reductions_m24 import _dimensions, _missing_flag, _restore
from .array_windows_m24 import _sample_points
from .catalog import _integer, _working_array
from .statistical_learning import _outputs
from .statistics import _MISSING_FLAGS


def _floating(a, label):
    values = _numeric(a, label)
    return values if values.dtype.kind in "fc" else values.astype(float)


def _expand(values, rank):
    _, work, _ = _working_array(values, None)
    return work.reshape(work.shape + (1,) * (rank - work.ndim))


def _broadcast(*arrays):
    rank = max(2, *(array.ndim for array in arrays))
    return np.broadcast_arrays(*(_expand(array, rank) for array in arrays))


def _weight_array(weights, values, axes):
    weight = _floating(weights, "Weights")
    if np.iscomplexobj(weight) or not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError("Weights must be finite and nonnegative")
    if axes and len(axes) == 1 and weight.ndim == 1 and weight.size == values.shape[axes[0]]:
        shape = [1] * values.ndim
        shape[axes[0]] = weight.size
        weight = weight.reshape(shape)
    return np.broadcast_to(_expand(weight, values.ndim), values.shape)


def _error_metric(forecast, actual, dim, missing, weights, zeroflag):
    if isinstance(dim, str) and dim in _MISSING_FLAGS:
        missing, dim = dim, None
    if isinstance(dim, str) and dim in ("includezero", "omitzero") and zeroflag is not None:
        zeroflag, dim = dim, None
    if missing in ("includezero", "omitzero") and zeroflag is not None:
        zeroflag, missing = missing, "includenan"
    if zeroflag not in (None, "includezero", "omitzero"):
        raise ValueError("Zero flag must be 'includezero' or 'omitzero'")
    omit = _missing_flag(missing)
    f, a = _floating(forecast, "Forecast"), _floating(actual, "Actual")
    left, right = _broadcast(f, a)
    original = f if f.ndim >= a.ndim else a
    if original.ndim == 0:
        reduced_input = left.reshape(())
    elif original.ndim == 1:
        reduced_input = left[0]
    else:
        reduced_input = left
    _, _, axes = _dimensions(reduced_input, dim)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        delta = left - right
        if zeroflag is None:
            losses = np.abs(delta) ** 2
        else:
            losses = np.abs(delta / right)
        keep = ~np.isnan(losses) if omit else np.ones(losses.shape, dtype=bool)
        if zeroflag == "omitzero":
            keep &= (right != 0) & ~np.isinf(losses)
        mass = np.ones_like(losses) if weights is None else _weight_array(weights, losses, axes)
        mass = np.where(keep, mass, 0)
        active = keep & (mass != 0)
        numerator = np.sum(np.where(active, losses, 0) * mass, axis=axes, keepdims=axes is not None)
        denominator = np.sum(mass, axis=axes, keepdims=axes is not None)
        error = numerator / denominator
    axis = 1 if axes is not None and 1 in axes else None
    result = np.sqrt(error) if zeroflag is None else 100 * error
    return _restore(result, original, axis)


def rmse(forecast, actual, dim=None, missing="includenan", *, weights=None):
    """Compute root mean squared error using the magnitude for complex data.

    Uses singleton expansion, one or more 1-based dimensions, 'all',
    optional NaN omission, and nonnegative weights.

    Example: rmse([1, 2, 7], [1, 2, 3], weights=[1, 2, 1])
    """
    return _error_metric(forecast, actual, dim, missing, weights, None)


def mape(forecast, actual, dim=None, missing="includenan", zeroflag="includezero", *, weights=None):
    """Compute mean absolute percentage error for compatible numeric arrays.

    Supports 1-based dimensions or 'all', NaN and zero inclusion flags,
    and nonnegative weights.

    Example: mape([1.5, 9, 3], [1, 0, 3], 'omitzero')
    """
    return _error_metric(forecast, actual, dim, missing, weights, zeroflag)


def _real_float(a, label):
    value = _floating(a, label)
    if np.iscomplexobj(value):
        raise ValueError(f"{label} must be real")
    return value


def rescale(a, lower=0, upper=1, *, input_min=None, input_max=None):
    """Map the global numeric range into [lower, upper].

    Optional compatible bounds define the source interval and clip values
    outside it. Constant inputs map to the lower bound.

    Example: rescale([0, 2, 4, 6], -1, 1, input_min=2, input_max=4)
    """
    values = _real_float(a, "Input")
    if not values.size:
        return values[()]
    low = _real_float(lower, "Lower bound")
    high = _real_float(upper, "Upper bound")
    with catch_warnings():
        filterwarnings("ignore", category=RuntimeWarning)
        source_low = np.asarray(np.nanmin(values)) if input_min is None else _real_float(input_min, "Input minimum")
        source_high = np.asarray(np.nanmax(values)) if input_max is None else _real_float(input_max, "Input maximum")
    work, low, high, source_low, source_high = _broadcast(values, low, high, source_low, source_high)
    if np.any(low >= high) or np.any(source_low > source_high):
        raise ValueError("Input and output bounds must be ordered")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        clipped = np.clip(work, source_low, source_high)
        result = low + (clipped - source_low) / (source_high - source_low) * (high - low)
        constant = (source_low == source_high) & np.isfinite(low) & np.isfinite(high)
        result = np.where(constant & ~np.isnan(work), low, result)
    return _restore(result, values)


def _center(values, axis, method):
    if isinstance(method, str):
        methods = {"mean": np.nanmean, "median": np.nanmedian}
        if method not in methods:
            raise ValueError("Center must be 'mean', 'median', or a numeric array")
        return methods[method](values, axis=axis, keepdims=True)
    return _expand(_floating(method, "Center"), values.ndim)


def _scale(values, axis, method):
    if not isinstance(method, str):
        return _expand(_floating(method, "Scale"), values.ndim)
    if method == "std":
        count = np.count_nonzero(~np.isnan(values), axis=axis, keepdims=True)
        population = np.nanvar(values, axis=axis, keepdims=True)
        return np.sqrt(population * count / np.maximum(count - 1, 1))
    if method == "mad":
        distance = np.abs(values - np.nanmedian(values, axis=axis, keepdims=True))
        return np.nanmedian(distance, axis=axis, keepdims=True)
    if method == "iqr":
        limits = np.nanpercentile(values, [25, 75], axis=axis, method="hazen", keepdims=True)
        return limits[1] - limits[0]
    if method == "first":
        return np.take(values, [0], axis=axis)
    raise ValueError("Scale must be 'std', 'mad', 'iqr', 'first', or a numeric array")


def normalize(a, dim=None, method="zscore", methodtype=None, *, center=None, scale=None, nargout=1):
    """Normalize real dense slices by z-score, p-norm, range, median/IQR, or center and scale.

    NaNs are omitted when computing statistics. Z-score supports 'std' and
    'robust'. Request nargout=3 for the applied center and scale as well.

    Example: normalize([[1, 4], [2, 6], [3, 8]], 1, nargout=3)
    """
    if isinstance(dim, str):
        if not isinstance(method, str) or method != "zscore":
            methodtype = method
        method, dim = dim, None
    original, values, axis = _working_array(_real_float(a, "Input"), dim)
    if not values.size:
        return _outputs(nargout, original.copy(), np.nan, np.nan)
    if axis >= values.ndim:
        if axis >= 64:
            raise ValueError("The result exceeds NumPy's 64-dimensional array limit")
        values = values.reshape(values.shape + (1,) * (axis + 1 - values.ndim))
    center_result, scale_result = 0.0, 1.0
    with catch_warnings(), np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        filterwarnings("ignore", category=RuntimeWarning)
        if center is not None or scale is not None:
            center_result = _center(values, axis, center if center is not None else 0)
            scale_result = _scale(values, axis, scale if scale is not None else 1)
        elif method == "zscore":
            variant = "std" if methodtype is None else methodtype
            if variant not in ("std", "robust"):
                raise ValueError("Z-score method type must be 'std' or 'robust'")
            robust = variant == "robust"
            center_result = _center(values, axis, "median" if robust else "mean")
            scale_result = _scale(values, axis, "mad" if robust else "std")

        elif method == "norm":
            p = np.asarray(2 if methodtype is None else methodtype)
            if p.ndim or p.dtype.kind not in "uif" or np.isnan(p) or p <= 0:
                raise ValueError("Norm order must be a positive scalar")
            magnitudes = np.abs(np.nan_to_num(values, nan=0, posinf=np.inf, neginf=-np.inf))
            magnitude = np.max(magnitudes, axis=axis, keepdims=True)
            if np.isinf(p):
                scale_result = magnitude
            else:
                base = np.where((magnitude == 0) | np.isinf(magnitude), 1, magnitude)
                scale_result = base * np.sum((magnitudes / base) ** p, axis=axis, keepdims=True) ** (1 / p)
        elif method == "range":
            limits = np.asarray([0, 1] if methodtype is None else methodtype, dtype=float).ravel()
            if limits.size != 2 or not limits[0] < limits[1]:
                raise ValueError("Range requires an increasing pair of bounds")
            minimum = np.nanmin(values, axis=axis, keepdims=True)
            maximum = np.nanmax(values, axis=axis, keepdims=True)
            scale_result = (maximum - minimum) / (limits[1] - limits[0])
            center_result = minimum - limits[0] * scale_result
            # Use a unit scale for constant slices so the lower bound is retained.
            center_result = np.where(scale_result == 0, minimum - limits[0], center_result)
            scale_result = np.where(scale_result == 0, 1, scale_result)
        elif method == "medianiqr":
            center_result = _center(values, axis, "median")
            scale_result = _scale(values, axis, "iqr")
        elif method == "center":
            center_result = _center(values, axis, "mean" if methodtype is None else methodtype)
        elif method == "scale":
            scale_result = _scale(values, axis, "std" if methodtype is None else methodtype)
        else:
            raise ValueError("Unknown normalization method")
        result = (values - center_result) / scale_result
    return _outputs(nargout, _restore(result, original),
                    _restore(np.asarray(center_result), original, axis),
                    _restore(np.asarray(scale_result), original, axis))


def _trend_basis(x, order, breaks, continuous):
    if not x.size:
        return np.empty((0, 0))
    scaled = (x - x[0]) / (x[-1] - x[0]) if x.size > 1 else np.zeros_like(x)
    basis = np.polynomial.polynomial.polyvander(scaled, min(order, x.size - 1))
    if not breaks.size:
        return basis
    if continuous and not order:
        return basis
    if continuous:
        hinges = np.maximum(scaled[:, None] - scaled[breaks], 0)
        return np.column_stack((basis, *(hinges ** exponent for exponent in range(1, min(order, x.size - 1) + 1))))
    segment = np.searchsorted(breaks, np.arange(x.size), side="right")
    return np.column_stack([basis * (segment == i)[:, None] for i in range(breaks.size + 1)])


def detrend(a, n=1, breakpoints=None, missing="includenan", *, dim=None, sample_points=None, continuous=True):
    """Remove a least-squares polynomial trend from dense numeric slices.

    Default degree is 1. Supply sample points or real/logical breakpoints
    for continuous or discontinuous piecewise fits. Supports NaN flags.

    Example: detrend([1, 3, 5, 7])
    """
    if isinstance(n, str):
        if n in _MISSING_FLAGS:
            missing, n = n, 1
        elif n in ("constant", "linear"):
            n = int(n == "linear")
        else:
            raise ValueError("Unknown detrend option")
    if isinstance(breakpoints, str) and breakpoints in _MISSING_FLAGS:
        missing, breakpoints = breakpoints, None
    omit = _missing_flag(missing)
    order = _integer(n, 0, "Trend degree")
    original, values, axis = _working_array(_floating(a, "Input"), dim)
    if axis >= values.ndim:
        return np.where(np.isfinite(original), 0, np.nan)[()]
    work = np.moveaxis(values, axis, -1)
    length = work.shape[-1]
    x = np.arange(1, length + 1, dtype=float) if sample_points is None else _sample_points(sample_points, length)
    if breakpoints is None:
        indices = np.empty(0, dtype=np.intp)
    else:
        breaks = _numeric(breakpoints, "Breakpoints").ravel()
        if breaks.dtype.kind == "b":
            if breaks.size != length:
                raise ValueError("Logical breakpoints must match the operating dimension")
            indices = np.flatnonzero(breaks)
        elif not np.iscomplexobj(breaks) and np.isin(breaks, x).all():
            indices = np.searchsorted(x, np.unique(breaks))
        else:
            raise ValueError("Breakpoints must be sample locations")
    if not work.size:
        return original.copy()[()]
    basis = _trend_basis(x, order, indices, continuous)
    flattened = work.reshape(-1, length)
    valid_rows = np.all(np.isfinite(flattened), axis=-1)
    residual = np.full_like(flattened, np.nan)
    if np.any(valid_rows):
        coefficients = np.linalg.lstsq(basis, flattened[valid_rows].T, rcond=None)[0]
        residual[valid_rows] = flattened[valid_rows] - (basis @ coefficients).T
    if omit:
        for row in np.flatnonzero(~valid_rows):
            series = flattened[row]
            valid = np.isfinite(series)
            if np.any(valid):
                coefficients = np.linalg.lstsq(basis[valid], series[valid], rcond=None)[0]
                residual[row, valid] = series[valid] - basis[valid] @ coefficients
    return np.moveaxis(residual.reshape(work.shape), -1, axis).reshape(original.shape)[()]


_PAD_MODES = {"constant": "constant", "edge": "edge", "circular": "wrap", "flip": "symmetric", "reflect": "reflect"}


def _side(length, side):
    if side == "trailing":
        return 0, length
    if side == "leading":
        return length, 0
    if side == "both":
        return length // 2, length - length // 2
    raise ValueError("Side must be 'trailing', 'leading' or 'both'")


def _adjust(a, m, dim, side, fill_value, pattern, trim, pad):
    original, values, default_axis = _working_array(_numeric(a, "Input"), None)
    sizes = np.asarray(m)
    if sizes.ndim > 2 or sum(length > 1 for length in sizes.shape) > 1 or not sizes.size:
        raise ValueError("Target size must be a scalar or vector")
    target = tuple(_integer(value, 0, "Target size") for value in sizes.flat)
    if dim is None or (isinstance(dim, str) and dim == "auto"):
        axes = (default_axis,) if len(target) == 1 else tuple(range(len(target)))
    else:
        dims = np.asarray(dim)
        axes = tuple(_integer(axis, 1, "Dimension") - 1 for axis in dims.flat)
        if len(axes) != len(target) or len(set(axes)) != len(axes):
            raise ValueError("Supply one distinct dimension per target size")
    rank = max(values.ndim, max(axes) + 1)
    if rank > 64:
        raise ValueError("The result exceeds NumPy's 64-dimensional array limit")
    output = values.reshape(values.shape + (1,) * (rank - values.ndim))
    ranges = [slice(None)] * rank
    widths = [(0, 0)] * rank
    for axis, length in zip(axes, target):
        removed = max(output.shape[axis] - length, 0) if trim else 0
        added = max(length - output.shape[axis], 0) if pad else 0
        before, after = _side(removed, side)
        ranges[axis] = slice(before, output.shape[axis] - after)
        widths[axis] = _side(added, side)
    output = output[tuple(ranges)]
    if pattern not in _PAD_MODES:
        raise ValueError("Pattern must be 'constant', 'edge', 'circular', 'flip' or 'reflect'")
    if fill_value is not None and pattern != "constant":
        raise ValueError("Fill value is compatible only with constant padding")
    if any(before or after for before, after in widths):
        if pattern == "constant":
            fill = _numeric(0 if fill_value is None else fill_value, "Fill value")
            if fill.ndim:
                raise ValueError("Fill value must be a scalar")
            if (values.dtype.kind in "bui" and not np.isfinite(fill)) or (
                    values.dtype.kind in "buif" and np.iscomplexobj(fill)):
                output = output.astype(np.result_type(values.dtype, fill.dtype))
            output = np.pad(output, widths, mode="constant", constant_values=fill)
        else:
            output = np.pad(output, widths, mode=_PAD_MODES[pattern])
    else:
        output = output.copy()
    return _restore(output, original)


def trimdata(a, m, *, dim=None, side="trailing"):
    """Trim dense data to target lengths along 1-based dimensions.

    Trim the leading side, trailing side, or both. Larger requested sizes
    leave the corresponding dimension unchanged.

    Example: trimdata([0, 1, 2, 3, 4], 2, side='both')
    """
    return _adjust(a, m, dim, side, None, "constant", True, False)


def paddata(a, m, *, dim=None, side="trailing", fill_value=None, pattern="constant"):
    """Pad dense numeric data to target lengths along 1-based dimensions.

    Supports a scalar fill or edge, circular, flip and reflect patterns.

    Example: paddata([1, 2, 3], 6, pattern='circular')
    """
    return _adjust(a, m, dim, side, fill_value, pattern, False, True)


def resize(a, m, *, dim=None, side="trailing", fill_value=None, pattern="constant"):
    """Resize dense data by changing lengths along one or more 1-based dimensions.

    Applies cropping and padding on the chosen side with a scalar fill or
    edge, circular, flip and reflect patterns.

    Example: resize([[1, 2], [3, 4]], [1, 3], fill_value=-1)
    """
    return _adjust(a, m, dim, side, fill_value, pattern, True, True)
