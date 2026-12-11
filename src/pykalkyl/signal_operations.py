"""Covariance, delay estimation and polyphase pulse shaping."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_column, _is_single, _signal_channels, _vector, xcorr


def xcov(x, y=None, maxlag=None, scaleopt="none", *, lag_selection="all", return_lags=False):
    """Compute cross-covariance by subtracting each signal's sample mean.

    Accept two vectors, or one vector or channel matrix for autocovariance.
    Supports the same lag ranges and normalization as xcorr. A scalar y
    argument is interpreted as maxlag. Set return_lags=True for both outputs.

    Example: c, k = xcov([2, 3, 5], 1, 'coeff', return_lags=True)
    """
    if isinstance(y, str):
        scaleopt, y = y, None
    elif y is not None and np.ndim(y) == 0:
        if isinstance(maxlag, str):
            scaleopt = maxlag
        elif maxlag is not None:
            raise ValueError("Supply only one maximum lag")
        maxlag, y = y, None
    if isinstance(maxlag, str):
        scaleopt, maxlag = maxlag, None

    first, left = _signal_channels(x)
    left = left.astype(_arithmetic_dtype(_is_single(left), left), copy=False)
    centered = (left - left.mean(axis=0)).reshape(first.shape)
    if y is not None:
        second = _vector(y, "Second signal")
        second = second.astype(_arithmetic_dtype(_is_single(second), second), copy=False)
        y = second - second.mean()
    return xcorr(centered, y, maxlag, scaleopt, lag_selection=lag_selection, return_lags=return_lags)


def _matching_channels(first, second):
    channels = max(first.shape[1], second.shape[1])
    if first.shape[1] not in (1, channels) or second.shape[1] not in (1, channels):
        raise ValueError("Supply one shared vector or matrices with matching column counts")
    return channels


def finddelay(x, y, maxlag=None):
    """Estimate delays between sampled signals using absolute cross-correlation.

    Positive delays indicate that y follows x. Match matrix columns or
    compare a shared vector against each column. Maxlag can be a scalar or
    one signed integer per pair, interpreted by magnitude. Ties pick the
    smallest absolute delay, then the positive delay.

    Example: finddelay([1, 2, 3], [0, 0, 1, 2, 3])
    """
    from scipy.signal import correlate

    _, left = _signal_channels(x)
    _, right = _signal_channels(y)
    channels = _matching_channels(left, right)
    limits = _vector(maxlag, "Maximum delay").ravel() if maxlag is not None else [max(len(left), len(right)) - 1]
    if len(limits) not in (1, channels):
        raise ValueError("Maximum delay must be a scalar or match the number of channel pairs")
    if np.iscomplexobj(limits):
        raise ValueError("Maximum delay must be real and integer-valued")
    limits = [_integer(abs(value.item() if isinstance(value, np.generic) else value), 0, "Maximum delay")
              for value in limits]
    left = np.broadcast_to(left, (len(left), channels))
    right = np.broadcast_to(right, (len(right), channels))
    delays = np.zeros((1, channels), dtype=np.int64)
    for channel, (first, second) in enumerate(zip(left.T, right.T)):
        limit = limits[channel] if len(limits) > 1 else limits[0]
        # Use separate positive constants to keep the products in range.
        dtype = _arithmetic_dtype(False, first, second)
        first, second = first.astype(dtype, copy=False), second.astype(dtype, copy=False)
        scale_x = max(np.max(np.abs(first.real)), np.max(np.abs(first.imag)))
        scale_y = max(np.max(np.abs(second.real)), np.max(np.abs(second.imag)))
        if limit == 0 or scale_x == 0 or scale_y == 0:
            continue
        first, second = first / scale_x, second / scale_y
        # Normalize by full-signal energies. This only changes the peak
        # selection when all normalized correlations are negligible.
        norm = np.linalg.norm(first) * np.linalg.norm(second)
        lo, hi = max(-limit, 1 - len(first)), min(limit, len(second) - 1)
        correlation = correlate(second, first)
        score = np.abs(correlation[lo + len(first) - 1:hi + len(first)]) / norm
        maximum = score.max()
        if maximum < np.finfo(float).eps:
            continue
        eligible = np.flatnonzero(np.isclose(score, maximum, rtol=8 * np.finfo(float).eps, atol=0)) + lo
        delays[0, channel] = min(eligible, key=lambda delay: (abs(delay), -delay))
    return int(delays[0, 0]) if channels == 1 else delays


def upfirdn(x, h, p=1, q=1):
    """Upsample by p, apply a zero-extended FIR filter, then downsample by q.

    x and h can be vectors or matrices whose columns pair up. A vector
    can be shared across columns. Single-precision input gives a
    single-precision result. Output includes the FIR convolution tail.

    Example: upfirdn([1, 2, 3], [1, 0.5], 2, 1)
    """
    from scipy.signal import upfirdn as apply

    original, values = _signal_channels(x)
    _, filters = _signal_channels(h)
    channels = _matching_channels(values, filters)
    up = _integer(p, 1, "Upsampling factor")
    down = _integer(q, 1, "Downsampling factor")
    dtype = _arithmetic_dtype(_is_single(values) or _is_single(filters), values, filters)
    values, filters = values.astype(dtype, copy=False), filters.astype(dtype, copy=False)
    if filters.shape[1] == 1:
        result = apply(filters[:, 0], values, up=up, down=down, axis=0)
    else:
        values = np.broadcast_to(values, (len(values), channels))
        result = np.stack([apply(taps, signal, up=up, down=down)
                           for taps, signal in zip(filters.T, values.T)], axis=1)
    if channels == 1 and not _is_column(original):
        return result.T if original.ndim == 2 else result[:, 0]
    return result


def rcosdesign(beta, span, sps, shape="sqrt"):
    """Design a unit-energy raised cosine FIR pulse-shaping filter.

    beta is the rolloff factor in [0, 1]. span covers an integer number
    of symbols and sps counts samples per symbol. Their product is the
    even filter order. Choose 'sqrt' or 'normal' for the filter shape.

    Example: h = rcosdesign(0.25, 6, 4)
    """
    beta = _real_scalar(beta, "Rolloff")
    if not 0 <= beta <= 1:
        raise ValueError("Rolloff must be in [0, 1]")
    if not isinstance(shape, str) or shape not in ("sqrt", "normal"):
        raise ValueError("Shape must be 'sqrt' or 'normal'")
    span, sps = _integer(span, 1, "Span"), _integer(sps, 1, "Samples per symbol")
    order = span * sps
    if order % 2:
        raise ValueError("Filter order span*sps must be even")
    t = np.arange(-order // 2, order // 2 + 1) / sps
    if beta == 0:
        coefficients = np.sinc(t)
    elif shape == "normal":
        argument = 2 * beta * t
        singular = np.abs(np.abs(argument) - 1) <= 8 * np.finfo(float).eps
        denominator = 1 - argument[~singular] ** 2
        coefficients = np.empty(t.size)
        coefficients[~singular] = np.sinc(t[~singular]) * np.cos(np.pi * argument[~singular] / 2) / denominator
        coefficients[singular] = np.sinc(t[singular]) * np.pi / 4
    else:
        argument = 4 * beta * t
        singular = np.abs(np.abs(argument) - 1) <= 8 * np.finfo(float).eps
        ordinary = (t != 0) & ~singular
        z = t[ordinary]
        coefficients = np.empty(t.size)
        coefficients[ordinary] = (np.sin(np.pi * z * (1 - beta))
                                   + argument[ordinary] * np.cos(np.pi * z * (1 + beta))) / (
                                       np.pi * z * (1 - argument[ordinary] ** 2))
        coefficients[t == 0] = 1 - beta + 4 * beta / np.pi
        phi = np.pi / (4 * beta) if singular.any() else 0
        coefficients[singular] = beta / np.sqrt(2) * (
            (1 + 2 / np.pi) * np.sin(phi) + (1 - 2 / np.pi) * np.cos(phi))
    return coefficients / np.linalg.norm(coefficients)
