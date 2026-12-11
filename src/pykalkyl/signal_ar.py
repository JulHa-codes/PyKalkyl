"""Autoregressive modeling and parametric power spectral estimation."""

import numpy as np

from .catalog import _integer
from .signal import _arithmetic_dtype, _is_single, _signal_channels, _vector
from .signal_analysis import _spectrum_options


def _levinson(correlation):
    order = len(correlation) - 1
    channels = correlation.shape[1]
    dtype = correlation.dtype
    coefficients = np.zeros((order + 1, channels), dtype=dtype)
    reflections = np.zeros((order, channels), dtype=dtype)
    coefficients[0] = 1
    variance = correlation[0].real.copy()
    for index in range(1, order + 1):
        terms = correlation[index] + np.sum(coefficients[1:index] * correlation[index - 1:0:-1], axis=0)
        # A zero-variance channel has no further predictable content.
        reflection = np.divide(-terms, variance, out=np.zeros_like(terms), where=variance != 0)
        coefficients[1:index] += reflection * coefficients[index - 1:0:-1].conj()
        coefficients[index] = reflection
        reflections[index - 1] = reflection
        variance *= 1 - abs(reflection)**2
    return coefficients, variance, reflections


def _model_outputs(coeffs, error, reflections, nargout, *, error_axis=0):
    outputs = _integer(nargout, 1, "Output count")
    if outputs > 3:
        raise ValueError("Supply an output count from one through three")
    single_channel = coeffs.shape[1] == 1
    coefficients = coeffs[:, 0] if single_channel else coeffs.T
    if outputs == 1:
        return coefficients
    variance = error[0] if single_channel else np.expand_dims(error, error_axis)
    return (coefficients, variance, reflections)[:outputs]


def levinson(r, n=None, *, nargout=1):
    """Solve a Hermitian Toeplitz prediction system by Levinson-Durbin recursion.

    The first sample of each column is the zero-lag autocorrelation.
    Specify nargout=2 for the error or nargout=3 to add reflection coefficients.

    Example: a, e, k = levinson([1, .5, .25], nargout=3)
    """
    _, data = _signal_channels(r)
    order = len(data) - 1 if n is None else _integer(n, 0, "Model order")
    if order >= len(data) or np.any(data[0].imag != 0) or np.any(data[0].real < 0):
        raise ValueError("The model needs enough autocorrelation samples and real nonnegative zero lag")
    if np.any((data[0] == 0) & np.any(data != 0, axis=0)):
        raise ValueError("Zero-lag correlation cannot vanish for a nonzero process")
    dtype = _arithmetic_dtype(_is_single(data), data)
    return _model_outputs(*_levinson(data[:order + 1].astype(dtype)), nargout, error_axis=1)


def _signal_order(x, p, *, allow_equal=False):
    _, samples = _signal_channels(x)
    order = len(samples) - 1 if p is None else _integer(p, 0, "Model order")
    if order >= len(samples) + allow_equal:
        raise ValueError("Model order must fit within the number of samples per channel")
    dtype = _arithmetic_dtype(_is_single(samples), samples)
    return samples.astype(dtype, copy=False), order


def _yule_walker(samples, order):
    from scipy.signal import correlate

    length, channels = samples.shape
    correlations = np.zeros((order + 1, channels), dtype=samples.dtype)
    lags = min(order + 1, length)
    # Scaling is restored after fitting, keeping the Toeplitz system away from overflow.
    scale = np.max(np.maximum(abs(samples.real), abs(samples.imag)), axis=0)
    normalized = samples / np.where(scale == 0, 1, scale)
    correlations[0] = np.mean(abs(normalized)**2, axis=0)
    for channel, values in enumerate(normalized.T):
        if order <= 24:
            for lag in range(1, lags):
                correlations[lag, channel] = np.vdot(values[:-lag], values[lag:]) / length
        else:
            correlations[1:lags, channel] = correlate(values, values)[length:length + lags - 1] / length
    coefficients, variance, reflections = _levinson(correlations)
    variance = (variance * scale) * scale
    return coefficients, variance, reflections


def lpc(x, p=None, *, nargout=1):
    """Fit linear prediction coefficients by the autocorrelation method.

    Input columns are independent channels. Use nargout=2 for the estimated
    prediction error variance. The default order is the sample count minus one.

    Example: a, g = lpc([1, .5, .25, .125], 1, nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("lpc supports one or two outputs")
    return _model_outputs(*_yule_walker(*_signal_order(x, p, allow_equal=True)), nargout)


def aryule(x, p, *, nargout=1):
    """Fit a Yule-Walker autoregressive model to each signal column.

    Use nargout=2 or 3 for the error variance and reflection coefficients.

    Example: a, e, k = aryule([1, .5, .25, .125], 1, nargout=3)
    """
    return _model_outputs(*_yule_walker(*_signal_order(x, p)), nargout)


def _burg(samples, order):
    length, channels = samples.shape
    coefficients = np.zeros((order + 1, channels), dtype=samples.dtype)
    reflections = np.zeros((order, channels), dtype=samples.dtype)
    coefficients[0] = 1
    scale = np.max(np.maximum(abs(samples.real), abs(samples.imag)), axis=0)
    normalized = samples / np.where(scale == 0, 1, scale)
    variance = (np.sum(abs(normalized)**2, axis=0) / length).astype(samples.real.dtype)
    forward, backward = normalized[1:], normalized[:-1]
    for index in range(1, order + 1):
        denominator = np.sum(abs(forward)**2 + abs(backward)**2, axis=0)
        numerator = -2 * np.sum(forward * backward.conj(), axis=0)
        reflection = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
        coefficients[1:index] += reflection * coefficients[index - 1:0:-1].conj()
        coefficients[index] = reflection
        reflections[index - 1] = reflection
        variance *= np.maximum(0, 1 - abs(reflection)**2)
        forward, backward = (forward + reflection * backward)[1:], (backward + reflection.conj() * forward)[:-1]
    return coefficients, (variance * scale) * scale, reflections


def arburg(x, p, *, nargout=1):
    """Fit Burg autoregressive coefficients from forward and backward prediction.

    Supply a vector or one signal per matrix column. Use nargout=2 or 3
    for the variance and reflection coefficients.

    Example: a, e, k = arburg([1, .5, .25, .125], 1, nargout=3)
    """
    return _model_outputs(*_burg(*_signal_order(x, p)), nargout)


def _covariance(samples, order, *, modified):
    if order == 0:
        return np.ones((1, samples.shape[1]), dtype=samples.dtype), np.mean(abs(samples)**2, axis=0)
    coefficients = np.ones((order + 1, samples.shape[1]), dtype=samples.dtype)
    variance = np.empty(samples.shape[1], dtype=samples.real.dtype)
    for channel, values in enumerate(samples.T):
        snapshots = np.lib.stride_tricks.sliding_window_view(values, order + 1)[:, ::-1]
        if modified:
            snapshots = np.vstack((snapshots, snapshots[:, ::-1].conj()))
        predictors = snapshots[:, 1:]
        target = snapshots[:, 0]
        fitted = np.linalg.lstsq(predictors, -target, rcond=None)[0]
        coefficients[1:, channel] = fitted
        variance[channel] = np.mean(abs(target + predictors @ fitted)**2)
    return coefficients, variance


def _ar_psd(x, p, nfft, fs, freq_range, method):
    from scipy.signal import freqz

    samples, order = _signal_order(x, p)
    if method == "yule":
        coefficients, variance, _ = _yule_walker(samples, order)
    elif method == "burg":
        coefficients, variance, _ = _burg(samples, order)
    else:
        coefficients, variance = _covariance(samples, order, modified=method == "modified")
    rate, freq_range, _ = _spectrum_options(fs, freq_range, "psd")
    spec = _vector([] if nfft is None else nfft, "Frequency specification", allow_empty=True).ravel()
    if spec.size > 1:
        if np.iscomplexobj(spec) or not np.isfinite(spec).all() or freq_range is not None:
            raise ValueError("Supply finite real explicit frequencies without a range")
        frequency = spec
        one_sided = False
    else:
        count = _integer(spec.item(), 1, "FFT length") if spec.size else 256
        if freq_range is None:
            freq_range = "twosided" if np.iscomplexobj(samples) else "onesided"
        one_sided = freq_range == "onesided"
        if one_sided and np.iscomplexobj(samples):
            raise ValueError("A one-sided estimate requires a real signal")
        if one_sided:
            bins = np.arange(count // 2 + 1)
        elif freq_range == "centered":
            bins = np.arange(-((count - 1) // 2), count // 2 + 1)
        else:
            bins = np.arange(count)
        frequency = rate * bins / count
    _, denominator = freqz(coefficients[:, :, None], worN=frequency, fs=rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        power = (variance / rate) / abs(denominator.T)**2
    if one_sided:
        end = None if count % 2 else -1
        power[1:end] *= 2
    return power.astype(samples.real.dtype, copy=False), frequency[:, None]


def pyulear(x, order, nfft=None, fs=None, freq_range=None):
    """Return (PSD, frequencies) from a Yule-Walker autoregressive model.

    Choose the FFT count or explicit frequencies, a sample rate, and a
    one-sided, two-sided or centered range for regularly spaced grids.

    Example: pxx, f = pyulear([1, .6, .1, -.2, -.1], 2, 16)
    """
    return _ar_psd(x, order, nfft, fs, freq_range, "yule")


def pburg(x, order, nfft=None, fs=None, freq_range=None):
    """Return (PSD, frequencies) from a fitted Burg autoregressive model.

    Frequency arguments follow pyulear. Columns estimate independent spectra.

    Example: pxx, f = pburg([1, .6, .1, -.2, -.1], 2, 16)
    """
    return _ar_psd(x, order, nfft, fs, freq_range, "burg")


def pcov(x, order, nfft=None, fs=None, freq_range=None):
    """Return (PSD, frequencies) from a forward covariance AR estimate.

    The model minimizes squared forward prediction errors on complete lags.

    Example: pxx, f = pcov([1, .6, .1, -.2, -.1], 2, 16)
    """
    return _ar_psd(x, order, nfft, fs, freq_range, "covariance")


def pmcov(x, order, nfft=None, fs=None, freq_range=None):
    """Return (PSD, frequencies) from a modified covariance AR estimate.

    The model minimizes squared forward and backward prediction errors together.

    Example: pxx, f = pmcov([1, .6, .1, -.2, -.1], 2, 16)
    """
    return _ar_psd(x, order, nfft, fs, freq_range, "modified")
