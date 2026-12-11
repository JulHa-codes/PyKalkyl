"""Sample serial correlations, lag construction and price-return transforms."""

import numpy as np

from .catalog import _integer
from .statistical_learning import _outputs, _sample_vector
from .statistics import _numeric_array


def _series_vector(value, label="Series", *, missing=True):
    data = _sample_vector(value, label).astype(float)
    if np.isinf(data).any() or (not missing and np.isnan(data).any()):
        raise ValueError(f"{label} contains unsupported nonfinite values")
    return data


def _series_matrix(value, label="Series", *, missing=True):
    data = _numeric_array(value, label).astype(float, copy=False)
    if data.ndim < 2:
        data = data.reshape(-1, 1)
    if data.ndim != 2 or not data.shape[1] or np.isinf(data).any() or (not missing and np.isnan(data).any()):
        raise ValueError(f"{label} must be a real observation matrix with supported finite or missing values")
    return data


def _lag_count(requested, length):
    if length < 2:
        raise ValueError("At least two observations are required")
    result = min(20, length - 1) if requested is None else _integer(requested, 0, "Number of lags")
    if result >= length:
        raise ValueError("Number of lags must be smaller than the number of observations")
    return result


def _finite_scalar(value, label):
    data = _numeric_array(value, label)
    if data.ndim != 0 or not np.isfinite(data):
        raise ValueError(f"{label} must be a finite real scalar")
    return float(data)


def _bounds(num_std, sample_count, inflation=1):
    multiplier = _finite_scalar(num_std, "NumSTD")
    if multiplier < 0:
        raise ValueError("NumSTD must be nonnegative")
    return np.array([[1.0], [-1.0]]) * (multiplier * np.sqrt(inflation / sample_count))


def _acf(data, lags):
    from scipy.signal import correlate

    complete = ~np.isnan(data)
    count = complete.sum()
    if count < 2:
        raise ValueError("At least two nonmissing observations are required")
    centered = np.where(complete, data - np.nanmean(data), 0)
    scale = np.max(abs(centered))
    if not scale:
        return np.r_[1.0, np.full(lags, np.nan)]
    centered /= scale
    middle = len(data) - 1
    values = correlate(centered, centered, method="auto")[middle:middle + lags + 1]
    if not complete.all():
        indicator = complete.astype(float)
        pairs = correlate(indicator, indicator, method="auto")[middle:middle + lags + 1]
        pairs = np.rint(pairs)
        eligible = np.arange(len(data), len(data) - lags - 1, -1)
        with np.errstate(invalid="ignore", divide="ignore"):
            values *= np.where(pairs > 0, eligible / pairs, np.nan)
    result = values / values[0]
    result[0] = 1
    return result


def autocorr(y, *, num_lags=None, num_ma=0, num_std=2, nargout=1):
    """Return sample autocorrelation at nonnegative lags and optional Bartlett bounds.

    Missing values retain their positions and are excluded from lag products.
    Outputs are coefficients, lag indices, and upper/lower confidence bounds.

    Example: acf, lags = autocorr([1, 2, 3, 2, 1], num_lags=2, nargout=2)
    """
    series = _series_vector(y)
    lags = _lag_count(num_lags, len(series))
    ma = _integer(num_ma, 0, "NumMA")
    if ma and ma >= lags:
        raise ValueError("NumMA must be smaller than NumLags")
    rho = _acf(series, lags)
    inflation = 1 + 2 * (rho[1:ma + 1] @ rho[1:ma + 1])
    bounds = _bounds(num_std, np.count_nonzero(~np.isnan(series)), inflation)
    return _outputs(nargout, rho[:, None], np.arange(lags + 1)[:, None], bounds)


def parcorr(y, *, num_lags=None, num_ar=0, num_std=2, method=None, nargout=1):
    """Return partial autocorrelation by lagged OLS or Yule-Walker equations.

    The default uses OLS for complete series and Yule-Walker with missing data.

    Example: pacf, lags = parcorr([1, 2, 3, 2, 1, 2, 1], num_lags=2, nargout=2)
    """
    from scipy.linalg import solve_toeplitz

    series = _series_vector(y)
    lags = _lag_count(num_lags, len(series))
    ar = _integer(num_ar, 0, "NumAR")
    if ar and ar >= lags:
        raise ValueError("NumAR must be smaller than NumLags")
    missing = np.isnan(series).any()
    method = ("yule-walker" if missing else "ols") if method is None else method
    if not isinstance(method, str) or method not in ("ols", "yule-walker") or (method == "ols" and missing):
        raise ValueError("Use 'ols' for complete data or 'yule-walker'")
    rho = np.full(lags + 1, np.nan)
    rho[0] = 1
    if method == "yule-walker":
        acf = _acf(series, lags)
        for k in range(1, lags + 1):
            if np.isfinite(acf[:k + 1]).all():
                try:
                    rho[k] = solve_toeplitz(acf[:k], acf[1:k + 1])[-1]
                except np.linalg.LinAlgError:
                    break
    else:
        for k in range(1, lags + 1):
            windows = np.lib.stride_tricks.sliding_window_view(series, k + 1)
            previous = windows[:, :-1]
            design = np.column_stack((np.ones(len(windows)), previous))
            beta, _, rank, _ = np.linalg.lstsq(design, windows[:, -1], rcond=None)
            if rank == design.shape[1]:
                rho[k] = beta[1]
    bounds = _bounds(num_std, np.count_nonzero(~np.isnan(series)))
    return _outputs(nargout, rho[:, None], np.arange(lags + 1)[:, None], bounds)


def crosscorr(y1, y2, *, num_lags=None, num_std=2, nargout=1):
    """Return sample cross-correlation, with positive lags shifting Y2 forward.

    The optional second and third results give lag indices and confidence bounds.

    Example: xcf, lags = crosscorr([1, 0, 0, 0], [0, 1, 0, 0], num_lags=2, nargout=2)
    """
    from scipy.signal import correlate

    first, second = _series_vector(y1, "Y1"), _series_vector(y2, "Y2")
    if len(first) != len(second):
        raise ValueError("Series must have equal lengths")
    lags = _lag_count(num_lags, len(first))
    result = np.full(2 * lags + 1, np.nan)
    if not (np.isnan(first).any() or np.isnan(second).any()):
        first, second = first - first.mean(), second - second.mean()
        scale = np.linalg.norm(first) * np.linalg.norm(second)
        if scale > 0:
            middle = len(first) - 1
            result = correlate(second, first, method="auto")[middle - lags:middle + lags + 1] / scale
    return _outputs(nargout, result[:, None], np.arange(-lags, lags + 1)[:, None], _bounds(num_std, len(first)))


def lagmatrix(y, lags, *, presample=None, postsample=None, shape="same"):
    """Shift observation columns by integer lags, inserting NaNs at endpoints.

    Positive lags shift into later rows and negative lags lead the series.
    Supply endpoint samples or request a full time base with shape='full'.

    Example: lagmatrix([1, 2, 3], [-1, 0, 1])
    """
    data = _series_matrix(y)
    shift = _sample_vector(lags, "Lags")
    if not (np.isfinite(shift) & (shift == np.floor(shift)) & (np.abs(shift) < 2**62)).all():
        raise ValueError("Lags must be finite integers representable as row offsets")
    shift = shift.astype(np.intp)
    if not isinstance(shape, str) or shape not in ("same", "full"):
        raise ValueError("Shape must be 'same' or 'full'")
    variables = data.shape[1]
    before = np.empty((0, variables)) if presample is None else _series_matrix(presample, "Presample")
    after = np.empty((0, variables)) if postsample is None else _series_matrix(postsample, "Postsample")
    if before.shape[1] != variables or after.shape[1] != variables:
        raise ValueError("Endpoint samples must have the same number of columns as Y")
    full = np.vstack((before, data, after))
    start, end = (shift.min(initial=0), len(data) + shift.max(initial=0)) if shape == "full" else (0, len(data))
    base = np.arange(start, end) + len(before)
    result = np.full((len(base), len(shift), variables), np.nan)
    for column, delay in enumerate(shift):
        sources = base - delay
        valid = (sources >= 0) & (sources < len(full))
        result[valid, column] = full[sources[valid]]
    return result.reshape(len(base), len(shift) * variables)


def _method(method):
    if not isinstance(method, str) or method not in ("continuous", "periodic"):
        raise ValueError("Method must be 'continuous' or 'periodic'")
    return method


def price2ret(prices, ticks=None, method="continuous", *, nargout=1):
    """Convert serial prices to continuous or periodic returns per time interval.

    Optional increasing numeric ticks determine interval lengths. A second
    output returns those intervals as a column.

    Example: r, dt = price2ret([100, 102, 105], [0, 1, 3], nargout=2)
    """
    method = _method(method)
    data = _series_matrix(prices, "Prices")
    time = np.arange(len(data)) if ticks is None else _series_vector(ticks, "Ticks", missing=False)
    if len(time) != len(data) or len(data) < 2 or not np.all(np.diff(time) > 0):
        raise ValueError("Supply at least two prices and a strictly increasing time per row")
    if np.any(data <= 0):
        raise ValueError("Prices must be positive or missing")
    dt = np.diff(time)[:, None]
    with np.errstate(over="ignore", under="ignore"):
        change = np.diff(data, axis=0) / data[:-1]
        if method == "continuous":
            # Use log differences for extreme price ratios outside log1p's range.
            with np.errstate(divide="ignore"):
                change = np.where((abs(change) < 0.5), np.log1p(change), np.diff(np.log(data), axis=0))
    return _outputs(nargout, change / dt, dt)


def ret2price(returns, start_price=1, intervals=1, start_time=0, method="continuous", *, nargout=1):
    """Reconstruct prices from continuous or periodic rates and numeric intervals.

    The initial price is included. A second output returns observation times.

    Example: prices, ticks = ret2price([0.02, 0.03], 100, [1, 2], nargout=2)
    """
    method = _method(method)
    rates = _series_matrix(returns, "Returns")
    initial = _series_vector(start_price, "Start price", missing=False)
    dt = _series_vector(intervals, "Intervals", missing=False)
    origin = _finite_scalar(start_time, "Start time")
    if initial.size not in (1, rates.shape[1]) or not (initial > 0).all():
        raise ValueError("Start price must be positive and scalar or one per column")
    if dt.size not in (1, len(rates)) or not (dt > 0).all():
        raise ValueError("Intervals must be positive and scalar or one per row")
    initial = np.broadcast_to(initial, (rates.shape[1],))
    dt = np.broadcast_to(dt, (len(rates),))
    total = rates * dt[:, None]
    if method == "periodic":
        if np.any(total <= -1):
            raise ValueError("Periodic change over an interval must exceed -1")
        total = np.log1p(total)
    with np.errstate(over="ignore", under="ignore"):
        rest = np.exp(np.log(initial) + np.cumsum(total, axis=0))
    prices = np.vstack((initial, rest))
    times = (origin + np.r_[0, np.cumsum(dt)])[:, None]
    return _outputs(nargout, prices, times)
