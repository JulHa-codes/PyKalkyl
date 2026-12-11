"""Time-series trend filters and univariate ARMA lag expansions."""

import numpy as np

from .catalog import _integer
from .econometric_series import _series_matrix, _series_vector
from .statistical_learning import _outputs


def _arma_expansion(ar0, ma0, num_lags, invert, nargout):
    from scipy.signal import lfilter

    ar = _series_vector(ar0, "AR coefficients", missing=False)
    ma = _series_vector(ma0, "MA coefficients", missing=False)
    count = _integer(num_lags, 0, "NumLags")
    phi, theta = np.r_[1, -ar], np.r_[1, ma]
    numerator, denominator = (phi, theta) if invert else (theta, phi)
    impulse = np.zeros(count + 1)
    impulse[0] = 1
    polynomial = lfilter(numerator, denominator, impulse)
    coefficients = -polynomial[1:] if invert else polynomial[1:]
    if not np.isfinite(coefficients).all():
        raise ValueError("Lag expansion does not fit in floating-point range")
    return _outputs(nargout, coefficients[None, :], polynomial[None, :])


def arma2ma(ar0, ma0, num_lags=20, *, nargout=1):
    """Expand a univariate ARMA difference equation into MA lag coefficients.

    Returns exactly num_lags coefficients. A second result includes lag zero.

    Example: arma2ma([0.2, -0.1], [0.5], 4)
    """
    return _arma_expansion(ar0, ma0, num_lags, False, nargout)


def arma2ar(ar0, ma0, num_lags=20, *, nargout=1):
    """Expand a univariate ARMA difference equation into AR lag coefficients.

    A second output gives the lag operator polynomial with negated AR lags.

    Example: arma2ar([0.2, -0.1], [0.5], 4)
    """
    return _arma_expansion(ar0, ma0, num_lags, True, nargout)


def _filter_matrix(y, minimum):
    data = _series_matrix(y)
    data = data[~np.isnan(data).any(axis=1)]
    if len(data) < minimum:
        raise ValueError(f"At least {minimum} complete observation rows are required")
    return data


def _by_column(value, columns, label):
    vector = _series_vector(value, label, missing=True)
    if vector.size not in (1, columns) or np.isnan(vector).any():
        raise ValueError(f"{label} must be scalar or one per series")
    return np.broadcast_to(vector, (columns,))


def hpfilter(y, *, smoothing=1600, nargout=1):
    """Split series into a two-sided Hodrick-Prescott trend and optional cycle.

    The smoothing penalty is scalar or one per series. Infinity fits a line.

    Example: trend, cycle = hpfilter([1, 2, 8, 4, 5], nargout=2)
    """
    from scipy.linalg import solveh_banded

    data = _filter_matrix(y, 3)
    length, columns = data.shape
    levels = np.asarray(smoothing, dtype=float).ravel()
    if levels.size not in (1, columns) or np.isnan(levels).any() or np.any(levels < 0):
        raise ValueError("Smoothing must be nonnegative and scalar or one per series")
    levels = np.broadcast_to(levels, (columns,))
    trend = np.empty_like(data)
    diag = np.zeros(length)
    diag[:-2] += 1
    diag[1:-1] += 4
    diag[2:] += 1
    adjacent = np.zeros(length)
    adjacent[:-2] -= 2
    adjacent[1:-1] -= 2
    second = np.r_[np.ones(length - 2), 0, 0]
    bands = np.vstack((diag, adjacent, second))
    for level in np.unique(levels):
        selected = levels == level
        if np.isinf(level):
            design = np.column_stack((np.ones(length), np.arange(length)))
            trend[:, selected] = design @ np.linalg.lstsq(design, data[:, selected], rcond=None)[0]
        else:
            system = bands * level
            system[0] += 1
            trend[:, selected] = solveh_banded(system, data[:, selected], lower=True)
    return _outputs(nargout, trend, data - trend)


def _cutoffs(lower, upper, columns):
    low = _by_column(lower, columns, "LowerCutoff")
    high = _by_column(upper, columns, "UpperCutoff")
    if np.any(low < 2) or np.any(high <= low):
        raise ValueError("Require UpperCutoff > LowerCutoff >= 2")
    return 2 * np.pi / high, 2 * np.pi / low


def _window_coefficients(start, end, max_lag):
    lags = np.arange(1, max_lag + 1)
    return np.r_[(end - start) / np.pi, (np.sin(end * lags) - np.sin(start * lags)) / (np.pi * lags)]


def bkfilter(y, *, lower_cutoff=6, upper_cutoff=32, lag_length=12, nargout=1):
    """Split series with a Baxter-King symmetric band-pass filter.

    Endpoint rows within lag_length are NaN. Cutoff units are sample periods.

    Example: trend, cycle = bkfilter([1, 2, 8, 4, 5, 6, 7], lag_length=2, nargout=2)
    """
    from scipy.signal import convolve

    lag = _integer(lag_length, 1, "LagLength")
    data = _filter_matrix(y, 2 * lag + 1)
    early, late = _cutoffs(lower_cutoff, upper_cutoff, data.shape[1])
    cycle = np.full_like(data, np.nan)
    for column, (a, b) in enumerate(zip(early, late)):
        coeff = _window_coefficients(a, b, lag)
        kernel = np.r_[coeff[:0:-1], coeff]
        kernel -= kernel.mean()
        cycle[lag:-lag, column] = convolve(data[:, column], kernel, mode="valid")
    return _outputs(nargout, data - cycle, cycle)


def cffilter(y, *, lower_cutoff=6, upper_cutoff=32, drift=False, nargout=1):
    """Split series with the asymmetric Christiano-Fitzgerald random-walk filter.

    Can remove the endpoint-to-endpoint drift before filtering.

    Example: trend, cycle = cffilter([1, 2, 8, 4, 5, 6, 7], drift=True, nargout=2)
    """
    from scipy.signal import convolve

    if not isinstance(drift, (bool, np.bool_)):
        raise ValueError("Drift must be boolean")
    data = _filter_matrix(y, 3)
    length, columns = data.shape
    early, late = _cutoffs(lower_cutoff, upper_cutoff, columns)
    x = data - np.linspace(0, 1, length)[:, None] * (data[-1] - data[0]) if drift else data
    cycle = np.empty_like(data)
    time = np.arange(length)
    for column, (a, b) in enumerate(zip(early, late)):
        coeff = _window_coefficients(a, b, length - 1)
        kernel = np.r_[coeff[:0:-1], coeff]
        value = convolve(x[:, column], kernel, mode="same")
        partial_sum = np.cumsum(np.r_[0, coeff[1:]])
        left = -coeff[0] / 2 - partial_sum[np.maximum(time - 1, 0)]
        right = left[::-1]
        value += (left - np.where(time > 0, coeff, 0)) * x[0, column]
        value += (right - np.where(time < length - 1, coeff[::-1], 0)) * x[-1, column]
        cycle[:, column] = value
    return _outputs(nargout, data - cycle, cycle)
