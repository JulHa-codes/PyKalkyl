"""Convolution matrices, FFT-related transforms and sampled pulses."""

from warnings import catch_warnings, filterwarnings

import numpy as np

from .catalog import _integer, _working_array
from .noise import _real_scalar
from .signal import _numeric, _signal_channels, _vector


def _real_values(x):
    data = _numeric(x, "Input")
    if np.iscomplexobj(data):
        raise ValueError("Supply real input")
    return data.astype(np.result_type(data, np.float32), copy=False)


def cconv(a, b, n=None):
    """Circularly convolve vectors, folding both inputs to the specified length.

    The default length produces the ordinary linear convolution.

    Example: cconv([1, 2, 3], [4, 5], 3)
    """
    from scipy.fft import fft, ifft

    left = _vector(a, "First signal").ravel()
    right = _vector(b, "Second signal").ravel()
    length = left.size + right.size - 1 if n is None else _integer(n, 1, "Length")
    dtype = np.result_type(left, right, np.float64)

    def fold(values):
        result = np.zeros(length, dtype=dtype)
        np.add.at(result, np.arange(len(values)) % length, values)
        return result

    result = ifft(fft(fold(left)) * fft(fold(right)))
    if dtype.kind != "c":
        result = result.real
    return result[:, None] if np.ndim(a) == 2 and np.shape(a)[1] == 1 else result


def convmtx(h, n):
    """Return the Toeplitz matrix for linear convolution with h.

    Column h produces a tall matrix. A flat or row vector produces a wide matrix.

    Example: convmtx([[1], [2], [3]], 4)
    """
    from scipy.linalg import convolution_matrix

    data = _vector(h, "Filter")
    result = convolution_matrix(data.ravel(), _integer(n, 1, "Input length"), mode="full")
    return result if data.ndim == 2 and data.shape[1] == 1 else result.T


def czt(x, m=None, w=None, a=1):
    """Evaluate the chirp Z-transform along the first non-singleton dimension.

    With default w and a, evaluate equally spaced frequencies on the unit circle.

    Example: czt([1, 2, 3], 6)
    """
    from scipy.signal import czt as transform

    original, values, axis = _working_array(x, None)
    _numeric(original, "Signal")
    count = values.shape[axis] if m is None else _integer(m, 1, "Transform length")
    result = transform(values, m=count, w=w, a=a, axis=axis)
    return result.ravel() if original.ndim < 2 else result


def dftmtx(n):
    """Construct the unnormalized forward DFT matrix of order n.

    Example: dftmtx(4)
    """
    from scipy.linalg import dft

    return dft(_integer(n, 1, "Transform length"))


def _reverse_indices(length, radix):
    indices = np.arange(length, dtype=np.intp)
    remaining = indices.copy()
    reversed_indices = np.zeros_like(indices)
    while length > 1:
        length, remainder = divmod(length, radix)
        if remainder:
            raise ValueError("Signal length must be an integer power of the radix")
        reversed_indices = reversed_indices * radix + remaining % radix
        remaining //= radix
    return reversed_indices


def digitrevorder(x, radix, *, nargout=1):
    """Reorder vector digits of zero-based positions in the requested radix.

    Request nargout=2 for the corresponding 1-based positions.

    Example: digitrevorder([0, 1, 2, 3, 4, 5, 6, 7], 2, nargout=2)
    """
    values = _vector(x, "Input vector")
    base = _integer(radix, 2, "Radix")
    count = _integer(nargout, 1, "Output count")
    if count > 2 or base > 36:
        raise ValueError("Use radix 2 through 36 and one or two outputs")
    permutation = _reverse_indices(values.size, base)
    result = values.ravel()[permutation].reshape(values.shape)
    return result if count == 1 else (result, (permutation + 1).reshape(values.shape))


def bitrevorder(x, *, nargout=1):
    """Permute a vector by reversing the bits of each zero-based position.

    Example: bitrevorder([0, 1, 2, 3, 4, 5, 6, 7])
    """
    return digitrevorder(x, 2, nargout=nargout)


def _walsh(x, n, ordering, inverse):
    original, values = _signal_channels(x)
    count = (1 << (len(values) - 1).bit_length()
             if n is None or np.size(n) == 0 else _integer(n, 1, "Transform length"))
    if count & (count - 1):
        raise ValueError("Transform length must be a power of two")
    indices = np.arange(count)
    if ordering in ("sequency", "dyadic"):
        gray = indices ^ (indices >> 1)
        sequency = _reverse_indices(count, 2)[gray]
        permutation = sequency if ordering == "sequency" else sequency[gray]
    elif ordering == "hadamard":
        permutation = indices
    else:
        raise ValueError("Choose 'sequency', 'dyadic' or 'hadamard' ordering")
    data = np.zeros((count, values.shape[1]), dtype=np.result_type(values, np.float32))
    copied = min(len(values), count)
    data[:copied] = values[:copied]
    if inverse:
        data = data[np.argsort(permutation)]
    width = 1
    while width < count:
        blocks = data.reshape(-1, 2, width, data.shape[1])
        first, second = blocks[:, 0].copy(), blocks[:, 1]
        blocks[:, 0] = first + second
        blocks[:, 1] = first - second
        width *= 2
    if not inverse:
        data = data[permutation] / count
    if original.ndim == 2 and original.shape[0] == 1:
        return data.T
    return data[:, 0] if original.ndim < 2 else data


def fwht(x, n=None, ordering="sequency"):
    """Compute the normalized fast Walsh-Hadamard transform by column.

    Supports sequency, dyadic and Hadamard ordering and power-of-two lengths.

    Example: fwht([1, 2, 3, 4])
    """
    return _walsh(x, n, ordering, False)


def ifwht(x, n=None, ordering="sequency"):
    """Invert the Walsh-Hadamard transform using the same ordering as fwht.

    Example: ifwht(fwht([1, 2, 3, 4]))
    """
    return _walsh(x, n, ordering, True)


def _cepstral_input(x, n):
    values = _vector(x, "Signal")
    if np.iscomplexobj(values):
        raise ValueError("Supply a real signal vector")
    length = values.size if n is None else _integer(n, 1, "Transform length")
    return values, length


def _cepstral_shape(result, values):
    if values.ndim == 2:
        return result[None, :] if values.shape[0] == 1 else result[:, None]
    return result


def cceps(x, n=None, *, nargout=1):
    """Return the FFT-based complex cepstrum and an optional circular delay.

    Supports real vectors with positive DC and a nonvanishing sampled spectrum.

    Example: cceps([1, .5, .1], nargout=2)
    """
    from scipy.fft import fft, ifft

    values, length = _cepstral_input(x, n)
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    transform = fft(values.ravel(), length)
    if transform[0].real <= 0 or np.any(transform == 0):
        raise ValueError("The signal needs positive DC and a nonzero sampled spectrum")
    phase = np.unwrap(np.angle(transform))
    middle = length // 2
    delay = int(np.rint((phase[middle] + phase[-middle]) / (2 * np.pi))) if middle else 0
    phase -= (2 * np.pi * delay / length) * np.arange(length)
    cepstrum = _cepstral_shape(ifft(np.log(abs(transform)) + 1j * phase).real, values)
    return cepstrum if count == 1 else (cepstrum, delay)


def icceps(x, nd=0):
    """Invert a real complex cepstrum with the integer delay from cceps.

    Example: c, delay = cceps([1, .5, .1], nargout=2); icceps(c, delay)
    """
    from scipy.fft import fft, ifft

    values, length = _cepstral_input(x, None)
    delay = _real_scalar(nd, "Delay")
    if delay != int(delay):
        raise ValueError("Delay must be an integer")
    logarithm = fft(values.ravel())
    phase = (2 * np.pi * delay / length) * np.arange(length)
    return _cepstral_shape(ifft(np.exp(logarithm + 1j * phase)).real, values)


def rceps(x, *, nargout=1):
    """Return the real cepstrum and optionally its minimum-phase reconstruction.

    Accepts real vectors with nonvanishing FFT bins.

    Example: rceps([1, .5, .1], nargout=2)
    """
    from scipy.fft import fft, ifft

    values, length = _cepstral_input(x, None)
    count = _integer(nargout, 1, "Output count")
    magnitude = abs(fft(values.ravel()))
    if count > 2 or np.any(magnitude == 0):
        raise ValueError("Request up to two outputs and supply a nonvanishing spectrum")
    result = ifft(np.log(magnitude)).real
    cepstrum = _cepstral_shape(result, values)
    if count == 1:
        return cepstrum
    window = np.zeros(length)
    window[0] = 1
    window[1:(length + 1) // 2] = 2
    if length % 2 == 0:
        window[length // 2] = 1
    reconstructed = ifft(np.exp(fft(result * window))).real
    return cepstrum, _cepstral_shape(reconstructed, values)


def db(x, signalType="voltage", R=1):
    """Express voltage magnitude or nonnegative power in decibels.

    For voltage, the optional resistance is in ohms.

    Example: db([1, 2], 'voltage', 2)
    """
    data = _numeric(x, "Measurements")
    if not isinstance(signalType, str):
        R, signalType = signalType, "voltage"
    with np.errstate(divide="ignore"):
        if signalType.casefold() == "power":
            if np.iscomplexobj(data) or np.any(data < 0):
                raise ValueError("Power must be real and nonnegative")
            return 10 * np.log10(data)
        resistance = _real_scalar(R, "Resistance")
        if signalType.casefold() != "voltage" or resistance <= 0:
            raise ValueError("Specify voltage with positive resistance, or power")
        return 20 * np.log10(abs(data)) - 10 * np.log10(resistance)


def rectpuls(t, w=1):
    """Sample a unit-height rectangular pulse on the interval [-w/2, w/2).

    Example: rectpuls([-.5, 0, .5])
    """
    values = _real_values(t)
    half = _real_scalar(w, "Width") / 2
    if half <= 0:
        raise ValueError("Pulse width must be positive")
    return ((values >= -half) & (values < half)).astype(values.dtype)


def tripuls(t, w=1, s=0):
    """Sample a triangular pulse of width w and peak position s*w/2.

    Example: tripuls([-.5, -.25, 0, .25, .5])
    """
    values = _real_values(t)
    half = _real_scalar(w, "Width") / 2
    skew = _real_scalar(s, "Skew")
    if half <= 0 or abs(skew) > 1:
        raise ValueError("Supply a positive width and skew in [-1, 1]")
    peak = half * skew
    if skew == -1:
        response = (half - values) / (2 * half)
    elif skew == 1:
        response = (values + half) / (2 * half)
    else:
        response = np.minimum((values + half) / (peak + half), (half - values) / (half - peak))
    return np.where((values >= -half) & (values < half), response, 0)


def xcorr2(a, b=None):
    """Return the full two-dimensional cross-correlation of a with b or itself.

    The second input is complex conjugated by the correlation.

    Example: xcorr2([[1, 2], [3, 4]])
    """
    from scipy.signal import correlate2d

    first = np.atleast_2d(_numeric(a, "First signal"))
    second = first if b is None else np.atleast_2d(_numeric(b, "Second signal"))
    if first.ndim != 2 or second.ndim != 2 or first.size == 0 or second.size == 0:
        raise ValueError("Supply nonempty matrices")
    dtype = np.result_type(first, second, np.float64)
    return correlate2d(first.astype(dtype), second.astype(dtype), mode="full")


def medfilt1(x, n=3, blksz=None, dim=None, nanflag="includenan", padding="zeropad"):
    """Apply a sliding median along a 1-based dimension.

    Supports even widths, 'omitnan', and 'truncate' at the boundaries.

    Example: medfilt1([1, 2, 100, 3, 4], 3)
    """
    original, data, axis = _working_array(_real_values(x), dim)
    width = _integer(n, 1, "Window length")
    if nanflag not in ("includenan", "omitnan") or padding not in ("zeropad", "truncate"):
        raise ValueError("Invalid missing value or padding mode")
    if axis >= data.ndim or not data.size:
        return original.copy()
    offsets = [(0, 0)] * data.ndim
    offsets[axis] = (width // 2, (width - 1) // 2)
    padded = np.pad(data, offsets, constant_values=np.nan if padding == "truncate" else 0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=axis)
    if nanflag == "omitnan" or padding == "truncate":
        with catch_warnings():
            filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            result = np.nanmedian(windows, axis=-1)
        if nanflag == "includenan":
            masks = np.pad(np.isnan(data), offsets, constant_values=False)
            invalid = np.lib.stride_tricks.sliding_window_view(masks, width, axis=axis)
            result[np.any(invalid, axis=-1)] = np.nan
    else:
        result = np.median(windows, axis=-1)
    return result.reshape(original.shape)[()]
