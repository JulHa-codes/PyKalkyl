"""Signal levels, spectral window checks, framing and FFT filtering."""

import numpy as np

from .catalog import _integer, _working_array
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_column, _is_single, _numeric, _signal_channels, _vector
from .signal_operations import _matching_channels
from .signal_transforms import _real_signal, rms


def db2pow(ydb):
    """Convert decibels to linear power using 10**(ydb/10).

    Example: db2pow([-10, 0, 10])
    """
    values = _real_signal(ydb, "Decibels", finite=False)
    with np.errstate(over="ignore", under="ignore"):
        return np.power(10, values / 10)


def pow2db(y):
    """Convert nonnegative power to decibels. Zero yields negative infinity.

    Example: pow2db([0.1, 1, 10])
    """
    values = _real_signal(y, "Power", finite=False)
    if np.any(values < 0):
        raise ValueError("Power must be nonnegative")
    with np.errstate(divide="ignore"):
        return 10 * np.log10(values)


def _reduction_axes(x, dim):
    original, working, default_axis = _working_array(x, None)
    if dim is None:
        return original, working, (default_axis,)
    if isinstance(dim, str) and dim == "all":
        return original, working, tuple(range(working.ndim))
    dimensions = _vector(dim, "Dimensions").ravel()
    axes = tuple(_integer(value, 1, "Dimension") - 1 for value in dimensions)
    if len(set(axes)) != len(axes):
        raise ValueError("Dimensions must be distinct")
    return original, working, tuple(axis for axis in axes if axis < working.ndim)


def _signal_level(result, original, axes, dim):
    if (isinstance(dim, str) and dim == "all") or original.ndim == 0:
        return result.flat[0]
    if original.ndim == 1:
        return result[0, 0] if 1 in axes else result[0]
    return result


def _collapse_reduction(values, axes):
    remaining = tuple(axis for axis in range(values.ndim) if axis not in axes)
    moved = values.transpose((*remaining, *axes))
    length = np.prod([values.shape[axis] for axis in axes], dtype=np.intp)
    return moved.reshape(moved.shape[:len(remaining)] + (length,))


def peak2peak(x, dim=None):
    """Return maximum minus minimum along the default or specified dimensions.

    Complex extrema are compared by magnitude, then phase. Supports
    1-based dimensions and 'all'.

    Example: peak2peak([[1, 3], [-2, 4]], 1)
    """
    original, working, axes = _reduction_axes(_numeric(x, "Signal"), dim)
    working = working.astype(_arithmetic_dtype(_is_single(working), working), copy=False)
    if any(working.shape[axis] == 0 for axis in axes):
        return original.copy()
    if np.iscomplexobj(working) and axes:
        samples = _collapse_reduction(working, axes)
        indices = np.lexsort((np.angle(samples), abs(samples)), axis=-1)
        extremes = np.take_along_axis(samples, indices[..., [0, -1]], axis=-1)
        difference = np.expand_dims(extremes[..., 1] - extremes[..., 0], axes)
    else:
        maxima = np.max(working, axis=axes, keepdims=True)
        minima = np.min(working, axis=axes, keepdims=True)
        difference = maxima - minima
    return _signal_level(difference, original, axes, dim)


def peak2rms(x, dim=None):
    """Return peak magnitude divided by RMS for each slice of a signal.

    Accepts real or complex data, 1-based dimensions and 'all'.

    Example: peak2rms([1, -1, 0, 0])
    """
    original, working, axes = _reduction_axes(_numeric(x, "Signal"), dim)
    data = working.astype(_arithmetic_dtype(_is_single(working), working), copy=False)
    magnitude = np.abs(data)
    peaks = np.max(magnitude, axis=axes, keepdims=True, initial=0)
    peak_values = _signal_level(peaks, original, axes, dim)
    with np.errstate(divide="ignore", invalid="ignore"):
        return peak_values / rms(x, dim)


def rssq(x, dim=None):
    """Return the square root of summed squared magnitudes.

    Accepts real or complex data, 1-based dimensions and 'all'.

    Example: rssq([3, 4j])
    """
    original, working, axes = _reduction_axes(_numeric(x, "Signal"), dim)
    data = working.astype(_arithmetic_dtype(_is_single(working), working), copy=False)
    magnitude = np.abs(data)
    if axes:
        # hypot has no direct multi-axis reduction. Collapse the selected dimensions first.
        result = np.hypot.reduce(_collapse_reduction(magnitude, axes), axis=-1, initial=0)
        result = np.expand_dims(result, axes)
    else:
        result = magnitude
    return _signal_level(result, original, axes, dim)


def enbw(window, fs=None):
    """Return the two-sided equivalent noise bandwidth in bins or hertz.

    Supply a real window vector and, optionally, a positive sample rate.

    Example: enbw(hamming(100), 1000)
    """
    window = _real_signal(_vector(window, "Window"), "Window").ravel()
    rate = len(window) if fs is None else _real_scalar(fs, "Sample rate")
    if rate <= 0:
        raise ValueError("Sample rate must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        values = window / np.max(abs(window))
        return rate * np.dot(values, values) / np.sum(values)**2


def iscola(window, noverlap, method="wola", *, nargout=1):
    """Check constant overlap-add of a window or its square for 'wola'.

    Use nargout=2 or 3 for the median phase sum and maximum deviation.

    Example: iscola(hann(8, 'periodic'), 4, 'ola', nargout=3)
    """
    weights = _real_signal(_vector(window, "Window"), "Window").ravel()
    overlap = _integer(noverlap, 0, "Overlap")
    outputs = _integer(nargout, 1, "Output count")
    if overlap >= len(weights) or method not in ("ola", "wola") or outputs > 3:
        raise ValueError("Use overlap shorter than the window, 'ola' or 'wola', and up to three outputs")
    if method == "wola":
        weights = weights**2
    hop = len(weights) - overlap
    sums = np.zeros(hop, dtype=weights.dtype)
    np.add.at(sums, np.arange(len(weights)) % hop, weights)
    median = np.median(sums)
    deviation = np.max(abs(sums - median))
    # Sum error scales with the number and magnitude of overlapping weights.
    scale = np.max(abs(sums))
    tolerance = 10 * np.finfo(weights.dtype).eps * scale
    compliant = bool(median != 0 and deviation <= tolerance)
    return compliant if outputs == 1 else (compliant, median, deviation)[:outputs]


def buffer(x, n, p=0, opt=None, *, nargout=1):
    """Pack a signal vector into length-n columns with optional overlap.

    Positive p overlaps frames. Negative p skips samples between frames.
    Supply initial overlap values, 'nodelay', or the initial skip count.
    Two or three outputs return full frames, unused samples and optional state.

    Example: buffer([1, 2, 3, 4, 5], 3, 1)
    """
    original = _vector(x, "Signal", allow_empty=True)
    values = original.ravel()
    length = _integer(n, 1, "Frame size")
    overlap = _integer(p, -np.iinfo(np.intp).max, "Overlap")
    outputs = _integer(nargout, 1, "Output count")
    if overlap >= length or outputs > 3:
        raise ValueError("Overlap must be smaller than the frame size and at most three outputs are supported")
    hop = length - overlap
    prefix = np.empty(0, dtype=values.dtype)
    skip = 0
    if overlap > 0:
        if opt is None:
            prefix = np.zeros(overlap, dtype=values.dtype)
        elif not isinstance(opt, str):
            prefix = _vector(opt, "Initial overlap").ravel()
            if len(prefix) != overlap:
                raise ValueError("Supply one initial sample per overlap position")
        elif opt != "nodelay":
            raise ValueError("Overlap mode must be 'nodelay'")
    elif opt is not None:
        skip = _integer(opt, 0, "Initial skip")
        if skip > -overlap:
            raise ValueError("Initial skip must not exceed the underlap")

    data = np.concatenate((prefix, values[skip:]))
    full = max(0, (len(data) - length) // hop + 1)
    if outputs == 1:
        count = 1 + max(0, (len(data) - length + hop - 1) // hop) if values.size > skip else 0
        if overlap <= 0:
            count = (len(data) + hop - 1) // hop
    else:
        count = full
    if count:
        final = length + (count - 1) * hop
        padded = np.pad(data, (0, max(0, final - len(data))))
        frames = np.lib.stride_tricks.sliding_window_view(padded, length)[::hop][:count].T.copy()
    else:
        frames = np.empty((length, 0), dtype=data.dtype)
    if outputs == 1:
        return frames

    used = (full - 1) * hop + length if full else 0
    # Underlap samples are discarded immediately when available; an outstanding
    # skip is carried through the state for continuous buffering.
    consumed = max(used, full * hop) if overlap < 0 else used
    remainder = data[max(len(prefix), consumed):]
    if original.ndim == 2:
        if overlap >= 0 and _is_column(original):
            remainder = remainder.reshape(-1, 1)
        else:
            remainder = remainder.reshape(1, -1)
    if outputs == 2:
        return frames, remainder
    if overlap > 0:
        state = frames[-overlap:, -1].copy() if full else (prefix.copy() if prefix.size else "nodelay")
    else:
        state = max(0, skip - len(values), consumed - len(data))
    return frames, remainder, state


def fftfilt(b, x, nfft=None):
    """Apply a causal FIR filter using overlap-add FFT convolution.

    Vectors can be shared across channels or paired by matrix columns.
    Specify nfft to select a power-of-two transform size. The output has
    the input's sample count, excluding the convolution tail.

    Example: fftfilt([1, .5], [1, 2, 3, 4])
    """
    from scipy.fft import fft, ifft
    from scipy.signal import oaconvolve

    original, samples = _signal_channels(x)
    _, taps = _signal_channels(b)
    channels = _matching_channels(samples, taps)
    dtype = _arithmetic_dtype(_is_single(samples) or _is_single(taps), samples, taps)
    samples, taps = samples.astype(dtype, copy=False), taps.astype(dtype, copy=False)
    if nfft is None or np.size(nfft) == 0:
        result = oaconvolve(samples, taps, axes=0)[:len(samples)]
    else:
        size = max(_integer(nfft, 1, "FFT length"), len(taps))
        size = 1 << (size - 1).bit_length()
        stride = size - len(taps) + 1
        response = fft(taps, n=size, axis=0)
        result = np.zeros((len(samples) + size, channels), dtype=dtype)
        for start in range(0, len(samples), stride):
            transformed = fft(samples[start:start + stride], n=size, axis=0)
            block = ifft(transformed * response, axis=0)
            result[start:start + size] += block if np.iscomplexobj(result) else block.real
        result = result[:len(samples)]
    if channels == 1 and not _is_column(original):
        return result.T if original.ndim == 2 else result[:, 0]
    return result
