"""Convolution, digital filters, and spectral analysis commands."""

import builtins
from math import floor

import numpy as np

from .catalog import _integer, _working_array


class _OmittedSignal:
    def __repr__(self):
        return "..."


_OMITTED_SIGNAL = _OmittedSignal()


def _numeric(values, label):
    result = np.asarray(values)
    if result.dtype.kind not in "buifc":
        raise ValueError(f"{label} must contain numeric or logical values")
    return result


def _is_vector(values):
    return values.ndim < 2 or (values.ndim == 2 and 1 in values.shape)


def _vector(values, label, *, allow_empty=False):
    values = _numeric(values, label)
    if not _is_vector(values) and not (values.shape == (0, 0) and allow_empty):
        raise ValueError(f"{label} must be a scalar, row vector or column vector")
    if not allow_empty and values.size == 0:
        raise ValueError(f"{label} must be nonempty")
    return values


def _is_single(values):
    return values.dtype in (np.float32, np.complex64)


def _arithmetic_dtype(single, *values):
    if any(np.iscomplexobj(item) for item in values):
        return np.complex64 if single else np.complex128
    return np.float32 if single else np.float64


def _is_column(values):
    return values.ndim == 2 and values.shape[1] == 1


def conv(u, v, shape="full"):
    """Convolve two nonempty dense vectors. Choose 'full', 'same', or 'valid'.

    'full' returns a column only when both inputs are columns. 'same' keeps
    the size and orientation of u, and 'valid' keeps its orientation. Native
    Python vectors are rows.

    Example: conv([1, 0, 1], [2, 7])
    """
    u = _vector(u, "First input")
    v = _vector(v, "Second input")
    if not isinstance(shape, str) or shape not in ("full", "same", "valid"):
        raise ValueError("Convolution shape must be 'full', 'same', or 'valid'")
    dtype = _arithmetic_dtype(_is_single(u) or _is_single(v), u, v)
    first = u.astype(dtype, copy=False).reshape(-1)
    second = v.astype(dtype, copy=False).reshape(-1)
    if shape == "valid" and u.size < v.size:
        result = np.empty(0, dtype=dtype)
    else:
        result = np.convolve(first, second, mode="valid" if shape == "valid" else "full")
        if shape == "same":
            start = v.size // 2
            result = result[start:start + u.size]

    if shape == "full":
        both_column_like = all(value.ndim == 0 or _is_column(value) for value in (u, v))
        if both_column_like and max(u.ndim, v.ndim) == 2:
            return result.reshape(-1, 1)
        return result.reshape(1, -1) if u.ndim == v.ndim == 2 else result
    if u.ndim == 2:
        return result.reshape(-1, 1) if _is_column(u) else result.reshape(1, -1)
    return result


def _delay_state(zi, shape, dtype):
    if zi.size == 0:
        return np.zeros(shape, dtype=dtype)
    if zi.shape == shape:
        return zi.astype(dtype, copy=False)
    if not _is_vector(zi) or zi.size != shape[0]:
        raise ValueError(
            f"Initial state must be a vector of length {shape[0]} or an array of shape {shape}"
        )
    shared_shape = (shape[0],) + (1,) * (len(shape) - 1)
    return np.broadcast_to(zi.astype(dtype, copy=False).reshape(shared_shape), shape)


def filter(b, a, x=_OMITTED_SIGNAL, zi=None, dim=None, *, return_state=False):
    """Apply a digital filter along the first non-singleton or a 1-based dimension.

    b and a are numerator and denominator coefficient vectors. The default
    delay state is zero. Supply one shared delay vector or an array with delay
    first and the unfiltered dimensions following. Set return_state=True
    to receive (y, zf) and continue filtering another chunk using zf as zi.
    A two-argument call retains Python's built-in filter behavior.

    Example: y, zf = filter([1, 1], 1, [1, 2, 3], return_state=True)
    """
    if x is _OMITTED_SIGNAL:
        if zi is not None or dim is not None or return_state:
            raise TypeError("Digital filtering requires an input signal x")
        return builtins.filter(b, a)

    from scipy.signal import lfilter

    b = _vector(b, "Numerator").reshape(-1)
    a = _vector(a, "Denominator").reshape(-1)
    if a[0] == 0:
        raise ValueError("First denominator coefficient must be nonzero")
    x = _numeric(x, "Input signal")
    zi = _numeric([] if zi is None else zi, "Initial state")
    dtype = _arithmetic_dtype(_is_single(x), b, a, x, zi)
    original, working, axis = _working_array(x, dim)
    if axis >= working.ndim:
        samples = working[np.newaxis, ...]
    else:
        samples = np.moveaxis(working, axis, 0)
    samples = samples.astype(dtype, copy=False)

    state_shape = (max(a.size, b.size) - 1, *samples.shape[1:])
    state = None
    if return_state or zi.size:
        state = _delay_state(zi, state_shape, dtype)
    final_state = state
    if samples.size == 0:
        y = samples
        if return_state:
            final_state = state.copy()
    else:
        b = b.astype(dtype, copy=False)
        a = a.astype(dtype, copy=False)
        if state is None:
            y = lfilter(b, a, samples, axis=0)
        else:
            y, final_state = lfilter(b, a, samples, axis=0, zi=state)

    if axis < working.ndim:
        y = np.moveaxis(y, 0, axis)
    y = y.reshape(original.shape)
    if original.ndim == 0:
        y = y[()]
    return (y, final_state) if return_state else y


def butter(n, Wn, ftype=None):
    """Design a digital Butterworth filter and return (b, a) transfer-function vectors.

    Cutoffs are fractions of the Nyquist frequency. A scalar cutoff defaults
    to 'low' and two ordered cutoffs default to 'bandpass'. Use 'high' or 'stop'
    for the corresponding highpass or bandstop response. Higher orders can
    make transfer-function coefficients numerically unstable.

    Example: b, a = butter(3, 0.25)
    """
    from scipy.signal import butter as scipy_butter

    order = _integer(n, 0, "Filter order")
    if order > 500:
        raise ValueError("Filter order must be at most 500")
    cutoff = _vector(Wn, "Cutoff").reshape(-1)
    if np.iscomplexobj(cutoff) or cutoff.size > 2 or not np.all((0 < cutoff) & (cutoff < 1)):
        raise ValueError("Supply one or two real cutoffs strictly between 0 and 1")
    if cutoff.size == 2 and cutoff[0] >= cutoff[1]:
        raise ValueError("The lower cutoff must be smaller than the upper cutoff")
    if ftype is None:
        ftype = "low" if cutoff.size == 1 else "bandpass"
    if not isinstance(ftype, str) or ftype not in ("low", "high", "bandpass", "stop"):
        raise ValueError("Filter type must be 'low', 'high', 'bandpass', or 'stop'")
    expected = 1 if ftype in ("low", "high") else 2
    if cutoff.size != expected:
        raise ValueError(f"Filter type '{ftype}' requires {expected} cutoff value(s)")
    cutoff = cutoff.astype(np.float64, copy=False)
    return scipy_butter(order, cutoff[0] if cutoff.size == 1 else cutoff, btype=ftype)


def freqz(b, a, n=512, range_or_fs=None, fs=None):
    """Return the digital transfer-function response (h, w) at n evenly spaced frequencies.

    The grid covers a half-circle in radians per sample by default. Supply
    'whole' for the full circle or a sample rate fs for frequencies in hertz.
    Pass a vector of at least two frequencies instead of n to return only h.

    Example: h, f = freqz([1, 1], 1, 256, 1000)
    """
    from scipy.signal import freqz as scipy_freqz

    b = _vector(b, "Numerator").reshape(-1)
    a = _vector(a, "Denominator").reshape(-1)
    if not np.any(a):
        raise ValueError("Denominator must have a nonzero coefficient")
    whole = isinstance(range_or_fs, str)
    if whole and range_or_fs != "whole":
        raise ValueError("Frequency range must be 'whole'")
    if range_or_fs is not None and not whole:
        if fs is not None:
            raise ValueError("Supply only one sample rate")
        fs = range_or_fs
    if fs is None:
        fs = 2 * np.pi
    else:
        rate = _vector(fs, "Sample rate")
        if rate.size != 1 or np.iscomplexobj(rate):
            raise ValueError("Sample rate must be a positive finite scalar")
        fs = float(rate.item())
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Sample rate must be a positive finite scalar")

    dtype = _arithmetic_dtype(_is_single(b) or _is_single(a), b, a)
    b = b.astype(dtype, copy=False)
    a = a.astype(dtype, copy=False)
    points = _vector(n, "Frequency count or vector", allow_empty=True)
    if points.size <= 1:
        count = 512 if points.size == 0 else _integer(points.item(), 2, "Frequency count")
        w, h = scipy_freqz(b, a, worN=count, whole=whole, fs=fs)
        return h, w

    if whole or np.iscomplexobj(points) or not np.all(np.isfinite(points)):
        raise ValueError("Supply real finite frequencies without 'whole'")
    _, h = scipy_freqz(b, a, worN=points.reshape(-1), fs=fs)
    return h.reshape(points.shape)


def _window(function, length, sampling, dtype):
    length = _numeric(length, "Window length")
    if length.ndim or length.dtype.kind not in "uif" or not np.isfinite(length) or length < 0:
        raise ValueError("Window length must be a finite nonnegative number")
    if isinstance(sampling, str) and sampling in ("single", "double") and dtype == "double":
        sampling, dtype = "symmetric", sampling
    if not isinstance(sampling, str) or sampling not in ("symmetric", "periodic"):
        raise ValueError("Window sampling must be 'symmetric' or 'periodic'")
    if not isinstance(dtype, str) or dtype not in ("single", "double"):
        raise ValueError("Window dtype must be 'single' or 'double'")
    count = int(length) if length.dtype.kind in "ui" else floor(float(length) + 0.5)
    result = function(count, sym=sampling == "symmetric")
    return result.astype(np.float32 if dtype == "single" else np.float64, copy=False).reshape(-1, 1)


def hann(length, sampling="symmetric", dtype="double"):
    """Return a symmetric or periodic Hann window as a column vector.

    Specify 'single' or 'double' for output precision. Fractional lengths
    are rounded to the nearest integer, with ties rounded up.

    Example: hann(8, 'periodic')
    """
    from scipy.signal.windows import hann as scipy_hann

    return _window(scipy_hann, length, sampling, dtype)


def hamming(length, sampling="symmetric", dtype="double"):
    """Return a symmetric or periodic Hamming window as a column vector.

    Specify 'single' or 'double' for output precision. Fractional lengths
    are rounded to the nearest integer, with ties rounded up.

    Example: hamming(8, 'symmetric', 'single')
    """
    from scipy.signal.windows import hamming as scipy_hamming

    return _window(scipy_hamming, length, sampling, dtype)


def _signal_channels(x):
    values = _numeric(x, "Signal")
    if values.ndim > 2 or not values.size or not np.all(np.isfinite(values)):
        raise ValueError("Supply a nonempty finite signal vector or channel matrix")
    return values, values.reshape(-1, 1) if _is_vector(values) else values


def xcorr(x, y=None, maxlag=None, scaleopt="none", *, lag_selection="all", return_lags=False):
    """Cross-correlate two vectors or correlate every column pair in one matrix.

    Unequal vectors are zero-padded and support only 'none' scaling. Other
    modes are 'biased', 'unbiased', and 'normalized' (alias 'coeff'). Use
    maxlag to set the lag limit and lag_selection to keep 'all', 'nonnegative',
    or 'nonpositive' lags. Set return_lags=True for (correlation, row of lags).

    Example: r, lags = xcorr([1, 0, 0], [0, 1, 0], return_lags=True)
    """
    from scipy.signal import correlate

    first, left = _signal_channels(x)
    if y is None:
        right = left
    else:
        second, right = _signal_channels(y)
        if not _is_vector(first) or not _is_vector(second):
            raise ValueError("Cross-correlation of two inputs requires vectors")
    if not isinstance(scaleopt, str) or scaleopt not in ("none", "biased", "unbiased", "normalized", "coeff"):
        raise ValueError("Unknown correlation normalization")
    if not isinstance(lag_selection, str) or lag_selection not in ("all", "nonnegative", "nonpositive"):
        raise ValueError("Lag selection must be 'all', 'nonnegative', or 'nonpositive'")
    length = max(len(left), len(right))
    if scaleopt != "none" and len(left) != len(right):
        raise ValueError("Normalization requires equal-length signals")
    limit = length - 1 if maxlag is None else _integer(maxlag, 0, "Maximum lag")
    lower = 0 if lag_selection == "nonnegative" else -limit
    upper = 0 if lag_selection == "nonpositive" else limit
    lags = np.arange(lower, upper + 1)
    dtype = _arithmetic_dtype(_is_single(left) or _is_single(right), left, right)
    left, right = left.astype(dtype, copy=False), right.astype(dtype, copy=False)
    result = np.zeros((len(lags), left.shape[1] * right.shape[1]), dtype=dtype)
    if scaleopt in ("normalized", "coeff"):
        with np.errstate(invalid="ignore", divide="ignore"):
            left = left / np.linalg.norm(left, axis=0)
            right = right / np.linalg.norm(right, axis=0)
    start, stop = max(lower, 1 - len(right)), min(upper, len(left) - 1) + 1
    source = slice(start + len(right) - 1, stop + len(right) - 1)
    destination = slice(start - lower, stop - lower)
    for left_index, first_channel in enumerate(left.T):
        for right_index, second_channel in enumerate(right.T):
            column = left_index * right.shape[1] + right_index
            if limit == 0:
                common = min(len(left), len(right))
                result[0, column] = np.vdot(second_channel[:common], first_channel[:common])
            else:
                result[destination, column] = correlate(first_channel, second_channel)[source]
    if scaleopt == "biased":
        result /= length
    elif scaleopt == "unbiased":
        result[destination] /= (length - np.abs(lags[destination]))[:, None]
    if _is_vector(first):
        result = result[:, 0]
        if first.ndim == 2:
            result = result.reshape(-1, 1) if _is_column(first) else result.reshape(1, -1)
    return (result, lags.reshape(1, -1)) if return_lags else result


def pwelch(x, window=None, noverlap=None, nfft=None, fs=None, freq_range=None):
    """Return (PSD, frequencies) from Welch's averaged periodograms.

    Each matrix column is a channel. Use a Hamming window by default or
    supply a segment length or explicit weights. noverlap counts shared
    samples. nfft must be at least the segment length. Omitted parameters
    can be None. Output frequencies are in radians/sample or Hz with fs.
    Choose 'onesided', 'twosided', or 'centered' for the output frequency grid.

    Example: psd, f = pwelch(sin(linspace(0, 32, 256)), hann(64), 32, 256)
    """
    from scipy.signal import welch

    _, values = _signal_channels(x)
    overlap = None if noverlap is None else _integer(noverlap, 0, "Overlap")
    if window is None:
        length = max(1, 2 * len(values) // 9) if overlap is None else (len(values) + 7 * overlap) // 8
        if length <= (overlap or 0) or length > len(values):
            raise ValueError("Overlap must allow a complete window in the signal")
        weights = hamming(length).ravel()
    else:
        weights = _vector(window, "Window")
        if np.iscomplexobj(weights) or not np.all(np.isfinite(weights)):
            raise ValueError("Window must be a length or a vector of finite real weights")
        if weights.size == 1:
            length = _integer(weights.item(), 1, "Window length")
            if length > len(values):
                raise ValueError("Window cannot be longer than the signal")
            weights = hamming(length)
        weights = weights.ravel()
        length = weights.size
    if length > len(values):
        raise ValueError("Window cannot be longer than the signal")
    if overlap is None:
        overlap = length // 2
    if overlap >= length:
        raise ValueError("Overlap must be smaller than the window length")
    magnitude = np.max(np.abs(weights.astype(np.float64)))
    if magnitude == 0:
        raise ValueError("Window must include at least one nonzero weight")
    weights = weights / magnitude
    count = max(256, 1 << (length - 1).bit_length()) if nfft is None else _integer(nfft, length, "FFT length")
    rate = 2 * np.pi if fs is None else _numeric(fs, "Sample rate")
    if np.ndim(rate) or np.asarray(rate).dtype.kind not in "uif" or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Sample rate must be a positive finite scalar")
    rate = float(rate)
    is_complex = np.iscomplexobj(values)
    if freq_range is None:
        freq_range = "twosided" if is_complex else "onesided"
    if not isinstance(freq_range, str) or freq_range not in ("onesided", "twosided", "centered"):
        raise ValueError("Frequency range must be 'onesided', 'twosided', or 'centered'")
    one_sided = freq_range == "onesided"
    if one_sided and is_complex:
        raise ValueError("One-sided PSD requires a real signal")
    dtype = _arithmetic_dtype(_is_single(values), values)
    _, density = welch(values.astype(dtype, copy=False), fs=rate, window=weights,
                       noverlap=overlap, nfft=count, detrend=False, axis=0,
                       return_onesided=one_sided)
    if freq_range == "centered":
        # The centered range includes positive Nyquist for even FFT lengths.
        half = (count - 1) // 2
        density = np.roll(density, half, axis=0)
        bins = np.arange(-half, count - half)
    else:
        bins = np.arange(density.shape[0])
    frequencies = (bins / count * rate).reshape(-1, 1)
    return density, frequencies
