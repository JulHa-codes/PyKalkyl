"""Change points, outlier treatment, and local smoothing."""

import warnings
from math import prod

import numpy as np
from scipy import interpolate, ndimage, signal, spatial

from .array_missing_m24 import fillmissing
from .array_windows_m24 import islocalmax, islocalmin, movmad, movmean, movmedian, movstd
from .catalog import _integer, _working_array
from .numeric_sets_m27 import _real_scalar
from .statistical_learning import _outputs


def _real_array(value):
    result = np.asarray(value)
    if result.dtype.kind not in "buif":
        raise TypeError("Real numeric data is required")
    return result


def _axis(value, dim):
    original, working, axis = _working_array(_real_array(value), dim)
    if axis >= working.ndim:
        working = working.reshape(working.shape + (1,) * (axis + 1 - working.ndim))
    return original, working, axis


def _mad(x, axis):
    middle = np.nanmedian(x, axis=axis, keepdims=True)
    return middle, 1.482602218505602 * np.nanmedian(np.abs(x - middle), axis=axis, keepdims=True)


def _outlier_args(method, args, dim, window):
    if not isinstance(method, str):
        if dim is not None or args:
            raise ValueError("Specify the dimension only once")
        return "median", method, window
    if method in ("percentiles", "movmean", "movmedian") and args:
        if window is not None:
            raise ValueError("Specify the threshold or window only once")
        window, args = args[0], args[1:]
    if args:
        if len(args) != 1 or dim is not None:
            raise ValueError("Too many positional options")
        dim = args[0]
    return method, dim, window


def _outliers(a, method, args, dim, window, factor):
    method, dim, window = _outlier_args(method, args, dim, window)
    x, source, axis = _axis(a, dim)
    work = source.astype(float)
    if not work.size:
        reduced = work.shape[:axis] + (1,) + work.shape[axis + 1:]
        empty = np.full(reduced, np.nan)
        return x, source, axis, np.zeros(work.shape, dtype=bool), empty, empty, empty
    factor = (1.5 if method == "quartiles" else 3.0) if factor is None else _real_scalar(factor, "threshold factor")
    if factor < 0:
        raise ValueError("Threshold factor must be nonnegative")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if method in ("median", "mean"):
            if method == "median":
                center, spread = _mad(work, axis)
            else:
                center = np.nanmean(work, axis=axis, keepdims=True)
                ddof = (np.sum(np.isfinite(work), axis=axis, keepdims=True) > 1).astype(int)
                denominator = np.maximum(np.sum(~np.isnan(work), axis=axis, keepdims=True) - ddof, 1)
                spread = np.sqrt(np.nansum((work - center)**2, axis=axis, keepdims=True) / denominator)
            lower, upper = center - factor * spread, center + factor * spread
        elif method in ("quartiles", "percentiles"):
            bounds = np.array([25, 75] if method == "quartiles" else window, dtype=float).ravel()
            if bounds.size != 2 or not (0 <= bounds[0] <= bounds[1] <= 100):
                raise ValueError("Two ordered percentile bounds is required")
            lo, hi = np.nanquantile(work, bounds / 100, axis=axis, method="hazen", keepdims=True)
            center = np.nanmedian(work, axis=axis, keepdims=True)
            if method == "quartiles":
                margin = factor * (hi - lo)
                lower, upper = lo - margin, hi + margin
            else:
                lower, upper = lo, hi
        elif method in ("movmedian", "movmean"):
            if window is None:
                raise ValueError("Supply a moving window")
            if method == "movmedian":
                center = movmedian(work, window, axis + 1, "omitnan")
                spread = 1.482602218505602 * movmad(work, window, axis + 1, "omitnan")
            else:
                center = movmean(work, window, axis + 1, "omitnan")
                spread = movstd(work, window, 0, axis + 1, "omitnan")
            lower, upper = center - factor * spread, center + factor * spread
        else:
            raise ValueError("Choose median, mean, quartiles, percentiles, movmedian or movmean")
        mask = (work < lower) | (work > upper)
    return x, source, axis, mask, lower, upper, center


def _summary_shape(value, original):
    result = np.asarray(value)
    return result if original.ndim >= 2 else result.ravel()[0] if result.size == 1 else result.reshape(-1)


def isoutlier(a, method="median", *args, dim=None, window=None, ThresholdFactor=None, nargout=1):
    """Detect outliers and optionally return lower, upper and center estimates.

    Supports median/MAD, mean, quartiles, percentiles and moving estimates.

    Example: isoutlier([1, 1, 1, 50, 2])
    """
    x, _, _, flags, lo, hi, center = _outliers(a, method, args, dim, window, ThresholdFactor)
    return _outputs(nargout, flags.reshape(x.shape)[()], *(_summary_shape(v, x) for v in (lo, hi, center)))


def rmoutliers(a, method="median", *args, dim=None, window=None, ThresholdFactor=None, nargout=1):
    """Remove slices that contain outliers along one axis.

    The second output marks removed positions and further outputs report the bounds and center.

    Example: rmoutliers([1, 1, 50, 2, 1], nargout=2)
    """
    x, data, axis, flags, lo, hi, center = _outliers(a, method, args, dim, window, ThresholdFactor)
    others = tuple(i for i in range(flags.ndim) if i != axis)
    removed = np.any(flags, axis=others)
    kept = np.compress(~removed, data, axis=axis)
    if x.ndim < 2 and kept.ndim <= 2:
        kept = kept.reshape(-1)
    if x.ndim == 2 and x.shape[0] == 1:
        removed = removed[None, :]
    elif x.ndim > 1:
        removed = removed[:, None]
    return _outputs(nargout, kept, removed, *(_summary_shape(v, x) for v in (lo, hi, center)))


def filloutliers(a, fillmethod, findmethod="median", *args, dim=None, window=None,
                 ThresholdFactor=None, nargout=1):
    """Replace detected outliers with bounds, center, a constant, or interpolation.

    Example: filloutliers([1, 1, 50, 1, 1], "center", nargout=2)
    """
    x, data, axis, flags, lo, hi, center = _outliers(a, findmethod, args, dim, window, ThresholdFactor)
    if not isinstance(fillmethod, str):
        result = np.where(flags, _real_scalar(fillmethod, "replacement", finite=False), data)
    elif fillmethod == "center":
        result = np.where(flags, center, data)
    elif fillmethod == "clip":
        clipped = np.minimum(np.maximum(data, lo), hi)
        result = np.where(flags, clipped, data)
    else:
        supported = ("linear", "nearest", "previous", "next", "spline", "pchip", "makima")
        if fillmethod not in supported:
            raise ValueError("Choose center, clip, a constant, or an interpolation method")
        result = fillmissing(data, fillmethod, dim=axis + 1, missing_locations=flags)
    return _outputs(nargout, result.reshape(x.shape)[()], flags.reshape(x.shape)[()],
                    *(_summary_shape(v, x) for v in (lo, hi, center)))


def _change_segments(row, method, threshold, limit):
    n = row.size
    t = np.arange(n, dtype=float)
    total = np.r_[0, np.cumsum(row)]
    square = np.r_[0, np.cumsum(row**2)]
    sums_t = np.r_[0, np.cumsum(t)]
    square_t = np.r_[0, np.cumsum(t**2)]
    product_t = np.r_[0, np.cumsum(t * row)]
    minimum = min(n, 2 if method == "mean" else 3)

    def cost(left, right):
        count = right - left
        sy = total[right] - total[left]
        syy = square[right] - square[left]
        residual = np.maximum(syy - sy**2 / count, 0)
        if method == "variance":
            return count * np.log(np.maximum(residual / count, np.finfo(float).eps))
        if method == "linear":
            sx = sums_t[right] - sums_t[left]
            sxx = square_t[right] - square_t[left]
            sxy = product_t[right] - product_t[left]
            residual = np.maximum(residual - (sxy - sx*sy/count)**2 / (sxx - sx*sx/count), 0)
        return residual

    if n < 2 * minimum or limit == 0:
        return [0, n]
    if threshold is None:
        delta = np.diff(row)
        sigma = 1.482602218505602 * np.median(np.abs(delta - np.median(delta))) / np.sqrt(2)
        threshold = np.log(n) * (1.0 if method == "variance" else max(sigma**2, np.var(row) * 1e-6))
    if limit is not None:
        # Keep the strongest remaining split after fitting each new segment.
        points = [0, n]
        for _ in range(limit):
            best = (threshold, None)
            for left, right in zip(points, points[1:]):
                candidates = np.arange(left + minimum, right - minimum + 1)
                if candidates.size:
                    benefit = cost(left, right) - cost(left, candidates) - cost(candidates, right)
                    choice = int(np.argmax(benefit))
                    if benefit[choice] > best[0]:
                        best = (benefit[choice], int(candidates[choice]))
            if best[1] is None:
                break
            points.append(best[1])
            points.sort()
        return points
    # Optimal segmentation for the penalized residual sum.
    score = np.full(n + 1, np.inf)
    previous = np.full(n + 1, -1, dtype=int)
    score[0] = -float(threshold)
    for right in range(minimum, n + 1):
        candidates = np.r_[0, np.arange(minimum, right - minimum + 1)]
        values = score[candidates] + cost(candidates, right) + threshold
        pick = int(np.argmin(values))
        score[right], previous[right] = values[pick], candidates[pick]
    points = [n]
    while points[-1]:
        points.append(int(previous[points[-1]]))
    return points[::-1]


def ischange(a, method="mean", dim=None, *, Threshold=None, MaxNumChanges=None, nargout=1):
    """Detect changes in piecewise mean, variance, or linear fits along a dimension.

    Threshold is a segmentation penalty. The second and third outputs contain fitted segment statistics.

    Example: ischange([1, 1, 1, 8, 8, 8], Threshold=1, nargout=3)
    """
    if not isinstance(method, str):
        if dim is not None:
            raise ValueError("Specify the dimension once")
        dim, method = method, "mean"
    if method not in ("mean", "variance", "linear"):
        raise ValueError("Unknown change model")
    threshold = None if Threshold is None else _real_scalar(Threshold, "threshold")
    if threshold is not None and threshold < 0:
        raise ValueError("Threshold must be nonnegative")
    limit = None if MaxNumChanges is None else _integer(MaxNumChanges, 0, "maximum number of changes")
    original, values, axis = _axis(a, dim)
    values = np.moveaxis(values.astype(float), axis, -1)
    if not np.isfinite(values).all():
        raise ValueError("Change detection requires finite samples")
    flags, first, second = np.zeros(values.shape, dtype=bool), np.zeros(values.shape), np.zeros(values.shape)
    for index in np.ndindex(values.shape[:-1]):
        row = values[index]
        if not row.size:
            continue
        points = _change_segments(row, method, threshold, limit)
        flags[index][points[1:-1]] = True
        for start, stop in zip(points, points[1:]):
            segment = row[start:stop]
            if method == "linear":
                fit = np.polyfit(np.arange(start, stop, dtype=float) + 1, segment, 1) if segment.size > 1 else (0, segment[0])
                first[index][start:stop], second[index][start:stop] = fit
            else:
                first[index][start:stop] = np.mean(segment)
                second[index][start:stop] = np.var(segment, ddof=int(segment.size > 1))
    return _outputs(nargout, *(np.moveaxis(v, -1, axis).reshape(original.shape)[()] for v in (flags, first, second)))


def _window(n, option):
    if option is None:
        option = max(1, min(n, 2 * int(np.round(n / 20)) + 1))
    vector = np.asarray(option)
    if vector.size == 1:
        width = _integer(vector.item(), 1, "window")
        before = width // 2
        return before, width - 1 - before
    if vector.size != 2:
        raise ValueError("Window must be a positive length or [before, after]")
    return tuple(_integer(v, 0, "window extent") for v in vector.ravel())


def _smoother(row, method, window, omit, degree):
    left, right = _window(row.size, window)
    radius = max(left, right)
    source = np.arange(row.size)
    result = np.full(row.shape, np.nan)
    for i in range(row.size):
        low, high = max(0, i - left), min(row.size, i + right + 1)
        nodes = source[low:high] - i
        values = row[low:high]
        if omit:
            valid = ~np.isnan(values)
            nodes, values = nodes[valid], values[valid]
        if not values.size or np.isnan(values).any():
            continue
        if method == "movmean":
            result[i] = np.mean(values)
        elif method == "movmedian":
            result[i] = np.median(values)
        elif method == "gaussian":
            weights = np.exp(-0.5 * (nodes / max(radius / 2.5, .2))**2)
            result[i] = np.dot(weights, values) / weights.sum()
        elif method == "sgolay":
            result[i] = np.polynomial.polynomial.polyfit(nodes, values, min(degree, values.size - 1))[0]
        else:
            raise ValueError("Unknown smoothing method")
    return result, left + right + 1


def smoothdata(a, *args, dim=None, method="movmean", window=None, nanflag="omitmissing", Degree=2, nargout=1):
    """Smooth a real array along a dimension with moving statistics, Gaussian or Savitzky–Golay.

    Supports positional dimension, method, window and NaN policy.

    Example: smoothdata([1, 2, 10, 4, 5], "movmedian", 3)
    """
    if args and not isinstance(args[0], str):
        if dim is not None:
            raise ValueError("Specify the dimension once")
        dim, args = args[0], args[1:]
    if args and isinstance(args[0], str) and args[0] in ("movmean", "movmedian", "gaussian", "sgolay"):
        method, args = args[0], args[1:]
    if args and not isinstance(args[0], str):
        window, args = args[0], args[1:]
    if args and len(args) == 1:
        nanflag, args = args[0], ()
    if args or nanflag not in ("omitnan", "omitmissing", "includenan", "includemissing") or method not in ("movmean", "movmedian", "gaussian", "sgolay"):
        raise ValueError("Unsupported smoothing options")
    degree = _integer(Degree, 0, "polynomial degree")
    original, values, axis = _axis(a, dim)
    moved = np.moveaxis(values.astype(float), axis, -1)
    result = np.empty_like(moved)
    width = sum(_window(moved.shape[-1], window)) + 1
    for i in np.ndindex(moved.shape[:-1]):
        result[i], _ = _smoother(moved[i], method, window, nanflag.startswith("omit"), degree)
    return _outputs(nargout, np.moveaxis(result, -1, axis).reshape(original.shape)[()], width)


def _grid_window(window, dims):
    sizes = np.asarray(window).ravel()
    if sizes.size == 1:
        sizes = np.repeat(sizes, dims)
    if sizes.size != dims:
        raise ValueError("Window must be one length or one length per axis")
    return tuple(_integer(size, 1, "window size") for size in sizes)


def _smooth2(values, method, sizes, omit):
    if method in ("movmean", "gaussian"):
        if method == "movmean":
            kernel = np.ones(sizes)
        else:
            vectors = [signal.windows.gaussian(s, max(s / 5, 0.2)) for s in sizes]
            kernel = np.outer(*vectors)
        valid = ~np.isnan(values)
        numerator = ndimage.convolve(np.where(valid, values, 0), kernel, mode="constant", cval=0)
        weights = ndimage.convolve(valid.astype(float), kernel, mode="constant", cval=0)
        if not omit:
            expected = ndimage.convolve(np.ones(values.shape), kernel, mode="constant", cval=0)
            weights[~np.isclose(weights, expected)] = 0
        return np.divide(numerator, weights, out=np.full(values.shape, np.nan), where=weights > 0)
    if method == "movmedian":
        top, left = (n // 2 for n in sizes)
        result = np.full(values.shape, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i, j in np.ndindex(values.shape):
                patch = values[max(0, i-top):i+sizes[0]-top, max(0, j-left):j+sizes[1]-left]
                result[i, j] = np.nanmedian(patch) if omit else np.median(patch)
        return result
    raise ValueError("Choose movmean, movmedian or gaussian")


def smoothdata2(a, method="movmean", window=None, nanflag="omitmissing", *, nargout=1):
    """Smooth a real matrix with a 2-D moving mean, median or Gaussian window.

    Example: smoothdata2([[1, 3, 1], [2, 10, 2], [1, 3, 1]], "movmean", 3)
    """
    data = _real_array(a)
    if data.ndim != 2 or nanflag not in ("omitnan", "omitmissing", "includenan", "includemissing"):
        raise ValueError("Matrix and a valid NaN policy is required")
    sizes = _grid_window([sum(_window(n, None)) + 1 for n in data.shape] if window is None else window, 2)
    return _outputs(nargout, _smooth2(data.astype(float), method, sizes, nanflag.startswith("omit")), np.array(sizes))


def smooth3(v, method="box", size=3, sd=.65):
    """Smooth a 3-D volume with a box or Gaussian kernel and replicated boundaries.

    Example: smooth3([[[1, 1], [1, 2]], [[0, 0], [2, 2]]], "gaussian")
    """
    values = _real_array(v)
    widths = _grid_window(size, 3)
    if values.ndim != 3 or any(n % 2 == 0 for n in widths):
        raise ValueError("Volume and odd window lengths is required")
    if method == "box":
        return ndimage.uniform_filter(values.astype(float), size=widths, mode="nearest")
    if method != "gaussian":
        raise ValueError("Choose box or gaussian")
    sigma = np.asarray(sd, dtype=float).ravel()
    if sigma.size == 1:
        sigma = np.repeat(sigma, 3)
    if sigma.size != 3 or not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("Standard deviations must be positive and finite")
    return ndimage.gaussian_filter(values.astype(float), sigma=sigma, radius=tuple(n // 2 for n in widths), mode="nearest")


def fillmissing2(a, method, window=None, *, SamplePoints=None, nargout=1):
    """Fill matrix NaNs by scattered interpolation or a 2-D moving window.

    Supports nearest, linear, cubic, moving mean and moving median.

    Example: fillmissing2([[1, 2, 3], [2, float("nan"), 4], [3, 4, 5]], "linear", nargout=2)
    """
    values = _real_array(a)
    if values.ndim != 2:
        raise ValueError("Two-dimensional real matrix is required")
    result = values.astype(float, copy=True)
    missing = np.isnan(values)
    if method in ("movmean", "movmedian"):
        if window is None or SamplePoints is not None:
            raise ValueError("Supply a window with equally spaced samples")
        estimates = _smooth2(result, method, _grid_window(window, 2), True)
        result[missing] = estimates[missing]
    elif method in ("nearest", "linear", "cubic"):
        if window is not None:
            raise ValueError("Interpolation does not take a moving window")
        coords = tuple(np.arange(n, dtype=float) for n in values.shape)
        if SamplePoints is not None:
            if len(SamplePoints) != 2:
                raise ValueError("Supply one coordinate vector per dimension")
            coords = tuple(np.asarray(p, dtype=float).ravel() for p in SamplePoints)
            if any(len(p) != n or not np.isfinite(p).all() or np.any(np.diff(p) <= 0) for p, n in zip(coords, values.shape)):
                raise ValueError("Coordinate vectors must match the matrix and be strictly increasing")
        if missing.any() and (~missing).any():
            grid = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1)
            try:
                estimates = interpolate.griddata(grid[~missing], result[~missing], grid[missing], method=method)
            except spatial.QhullError as exc:
                raise ValueError("Interpolation requires enough noncollinear samples") from exc
            result[missing] = estimates
    else:
        raise ValueError("Choose nearest, linear, cubic, movmean, or movmedian")
    return _outputs(nargout, result, missing & ~np.isnan(result))


def _local_extrema2(a, minimum, flat, maximum, prominence, nargout):
    data = _real_array(a)
    if data.ndim != 2:
        raise ValueError("Two-dimensional real matrix is required")
    operation = islocalmin if minimum else islocalmax
    row, pr = operation(data, 1, flat_selection=flat, min_prominence=prominence, nargout=2)
    col, pc = operation(data, 2, flat_selection=flat, min_prominence=prominence, nargout=2)
    result = row & col
    score = np.where(result, np.minimum(pr, pc), 0)
    if maximum is not None:
        limit = _integer(maximum, 0, "maximum number of extrema")
        positions = np.flatnonzero(result.ravel(order="F"))
        ranking = np.argsort(-score.ravel(order="F")[positions], kind="stable")
        selected = positions[ranking[:limit]]
        result = np.isin(np.arange(data.size), selected).reshape(data.shape, order="F")
        score = np.where(result, score, 0)
    return _outputs(nargout, result, score)


def islocalmax2(a, *, FlatSelection="center", MaxNumExtrema=None, MinProminence=0, nargout=1):
    """Find local matrix peaks across both axes and optionally report their prominence.

    Example: islocalmax2([[0, 0, 0], [0, 8, 0], [0, 0, 0]], nargout=2)
    """
    return _local_extrema2(a, False, FlatSelection, MaxNumExtrema, MinProminence, nargout)


def islocalmin2(a, *, FlatSelection="center", MaxNumExtrema=None, MinProminence=0, nargout=1):
    """Find local matrix valleys across both axes and optionally report their prominence.

    Example: islocalmin2([[4, 4, 4], [4, 0, 4], [4, 4, 4]], nargout=2)
    """
    return _local_extrema2(a, True, FlatSelection, MaxNumExtrema, MinProminence, nargout)


def trenddecomp(a, method="ssa", lag=None, *, NumSeasonal=1, nargout=1):
    """Decompose a finite real vector with singular spectrum analysis.

    The leading elementary reconstruction is the long trend. Subsequent pairs
    of components form the requested seasonal terms. The remainder closes the sum.

    Example: trenddecomp([3, 5, 4, 6, 6, 8, 7, 9, 9, 11], "ssa", 4, nargout=3)
    """
    original = _real_array(a)
    if method != "ssa" or original.ndim > 2 or (original.ndim == 2 and 1 not in original.shape):
        raise ValueError("Use singular spectrum analysis on a real vector")
    values = original.ravel().astype(float)
    n = len(values)
    width = max(3, n // 3) if lag is None else _integer(lag, 3, "lag")
    groups = _integer(NumSeasonal, 0, "number of seasonal components")
    if not np.isfinite(values).all() or width > n // 2:
        raise ValueError("Use finite samples and lag at most half the signal length")
    window = np.lib.stride_tricks.sliding_window_view(values, width)
    u, s, v = np.linalg.svd(window, full_matrices=False)
    weights = np.convolve(np.ones(window.shape[0]), np.ones(width))
    def component(i):
        return s[i] * np.convolve(u[:, i], v[i]) / weights
    long = component(0)
    seasonal = np.zeros((n, groups))
    for j in range(groups):
        for i in range(1 + 2*j, min(3 + 2*j, s.size)):
            seasonal[:, j] += component(i)
    remainder = values - long - np.sum(seasonal, axis=1)
    if groups == 1:
        seasonal = seasonal.reshape(original.shape)
    return _outputs(nargout, long.reshape(original.shape), seasonal, remainder.reshape(original.shape))
