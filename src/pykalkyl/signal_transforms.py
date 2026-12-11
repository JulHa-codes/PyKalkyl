"""Cosine transforms, periodic waveforms and signal measurements."""

import numpy as np

from .catalog import _integer, _working_array
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _numeric
from .signal_filters import _restore_samples, _sample_axis
from .signal_iir import _positive


def _real_signal(x, label, *, finite=True):
    values = _numeric(x, label)
    if np.iscomplexobj(values) or (finite and not np.isfinite(values).all()):
        requirement = "finite and real" if finite else "real"
        raise ValueError(f"{label} must be {requirement}")
    return values.astype(_arithmetic_dtype(_is_single(values), values), copy=False)


def _cosine_transform(transform, x, n, dim, Type):
    kind = _integer(Type, 1, "DCT type")
    if kind > 4:
        raise ValueError("DCT type must be 1, 2, 3, or 4")
    original, working, axis = _sample_axis(x, dim)
    length = working.shape[axis] if n is None or np.size(n) == 0 else _integer(n, 0, "Transform length")
    dtype = _arithmetic_dtype(_is_single(original), original)
    data = working.astype(dtype, copy=False)
    if length == 0:
        result = np.take(data, [], axis=axis)
    elif kind == 1 and length == 1:
        raise ValueError("A Type I cosine transform requires at least two samples")
    else:
        result = transform(data, n=length, axis=axis, type=kind, norm="ortho")
    return _restore_samples(result, original, axis)


def dct(x, n=None, dim=None, *, Type=2):
    """Compute the orthonormal discrete cosine transform.

    The default is Type II along the first nonsingleton dimension. Choose
    Type 1 through 4, a transform length n, and a 1-based dimension dim.

    Example: c = dct([1, 2, 3, 4])
    """
    from scipy.fft import dct as transform

    return _cosine_transform(transform, x, n, dim, Type)


def idct(x, n=None, dim=None, *, Type=2):
    """Invert an orthonormal discrete cosine transform of the specified type.

    Choose Type 1 through 4, optional length n, and 1-based dimension dim.
    Type II is the default.

    Example: x = idct(dct([1, 2, 3, 4]))
    """
    from scipy.fft import idct as transform

    return _cosine_transform(transform, x, n, dim, Type)


def gauspuls(t, fc=1000, bw=0.5, bwr=-6, tpe=-60, *, nargout=1):
    """Evaluate a Gaussian-modulated pulse or find its trailing cutoff time.

    fc is the carrier in Hz, bw is fractional bandwidth and bwr is the
    negative bandwidth reference in dB. Use nargout 2 or 3 for the
    quadrature component and envelope. Use t='cutoff' with tpe in dB.

    Example: yi, yq, ye = gauspuls(linspace(-0.002, 0.002, 9), nargout=3)
    """
    from scipy.signal import gausspulse

    count = _integer(nargout, 1, "Output count")
    if count > 3:
        raise ValueError("Output count must be 1, 2, or 3")
    carrier = _positive(fc, "Carrier frequency")
    width = _positive(bw, "Fractional bandwidth")
    reference = _real_scalar(bwr, "Bandwidth reference")
    threshold = _real_scalar(tpe, "Envelope threshold")
    if reference >= 0 or threshold >= 0:
        raise ValueError("Bandwidth reference and envelope threshold must be negative")
    if isinstance(t, str):
        if t != "cutoff" or count != 1:
            raise ValueError("Use 'cutoff' with one output")
        return gausspulse(t, carrier, width, reference, threshold)
    time = _real_signal(t, "Time")
    return gausspulse(time, carrier, width, reference, threshold,
                      retquad=count >= 2, retenv=count == 3)


def sawtooth(t, xmax=1):
    """Generate a 2π-periodic sawtooth with its peak at fraction xmax.

    Use xmax=0.5 for a triangle and xmax=0 for a descending sawtooth.

    Example: sawtooth([0, 1, 2, 3], 0.5)
    """
    from scipy.signal import sawtooth as wave

    width = _real_scalar(xmax, "Peak location")
    if not 0 <= width <= 1:
        raise ValueError("Peak location must be between zero and one")
    values = _real_signal(t, "Time")
    return wave(values, width).astype(values.dtype, copy=False)


def square(t, duty=50):
    """Generate a 2π-periodic square wave at phase t in radians.

    duty is the percentage of each period where the wave equals +1.

    Example: square([0, 1, 2, 3, 4], 25)
    """
    from scipy.signal import square as wave

    percent = _real_scalar(duty, "Duty cycle")
    if not 0 <= percent <= 100:
        raise ValueError("Duty cycle must be between zero and 100 percent")
    values = _real_signal(t, "Time")
    return wave(values, percent / 100).astype(values.dtype, copy=False)


def diric(x, n):
    """Evaluate the normalized Dirichlet kernel of positive integer order n.

    The sinusoidal ratio uses its limiting value at multiples of 2π.

    Example: diric([0, 1, 2, 3], 4)
    """
    from scipy.special import diric as kernel

    order = _integer(n, 1, "Kernel order")
    values = _real_signal(x, "Phase")
    return np.asarray(kernel(values, order), dtype=values.dtype)


def sinc(x):
    """Evaluate sin(πx)/(πx) on real or complex values.

    Return one at zero and exact zeros at nonzero real integer arguments.

    Example: sinc([0, 0.5, 1, 2])
    """
    values = _numeric(x, "Input")
    dtype = _arithmetic_dtype(_is_single(values), values)
    values = values.astype(dtype, copy=False)
    with np.errstate(invalid="ignore", over="ignore"):
        result = np.sinc(values)
        real = values.real
        integer = np.isfinite(real) & (real != 0) & (real == np.trunc(real)) & (values.imag == 0)
    return np.where(integer, 0, result).astype(dtype, copy=False)


def hampel(x, k=3, nsigma=3, *, nargout=1):
    """Replace outliers with their local medians using the Hampel identifier.

    Analyze columns or a row vector in windows with k neighbors on each
    side. Endpoints use available samples. Set nargout to 2 through 4 to
    include the outlier mask, local median and scaled median deviation.

    Example: y, outliers = hampel([1, 1, 20, 1, 1], 2, nargout=2)
    """
    radius = _integer(k, 0, "Neighbor count")
    threshold = _real_scalar(nsigma, "Standard deviation threshold")
    count = _integer(nargout, 1, "Output count")
    if count > 4 or threshold < 0:
        raise ValueError("Supply a nonnegative threshold and an output count from 1 to 4")
    original, working, axis = _sample_axis(_real_signal(x, "Signal"))
    if working.ndim != 2:
        raise ValueError("Hampel filtering accepts vectors and matrices")
    samples = np.moveaxis(working, axis, 0)
    medians = np.empty_like(samples)
    scales = np.empty_like(samples)
    if samples.size:
        radius = min(radius, len(samples) - 1)
        for column in range(samples.shape[1]):
            padded = np.pad(samples[:, column], radius, constant_values=np.nan)
            frames = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
            block = max(1, 1_000_000 // frames.shape[1])
            for start in range(0, len(frames), block):
                take = slice(start, start + block)
                window = frames[take]
                local = np.nanmedian(window, axis=1)
                medians[take, column] = local
                scales[take, column] = 1.482602218505602 * np.nanmedian(abs(window - local[:, None]), axis=1)
    outliers = abs(samples - medians) > threshold * scales
    results = (np.where(outliers, medians, samples), outliers, medians, scales)
    restored = tuple(_restore_samples(np.moveaxis(result, 0, axis), original, axis)
                     for result in results[:count])
    return restored[0] if count == 1 else restored


def _moving_rms(samples, span):
    half = span // 2
    index = np.arange(len(samples))
    left = np.maximum(0, index - half)
    right = np.minimum(len(samples), index - half + span)
    scale = np.max(np.abs(samples), axis=0, initial=0)
    units = samples / np.where(scale == 0, 1, scale)
    accum = np.vstack((np.zeros(samples.shape[1]), np.cumsum(units * units, axis=0, dtype=float)))
    return scale * np.sqrt((accum[right] - accum[left]) / (right - left)[:, None])


def envelope(x, n=None, method="analytic"):
    """Compute upper and lower envelopes of a real vector or column signals.

    The default analytic envelope removes each mean before applying the
    Hilbert transform. Specify an odd FIR length for a windowed analytic
    envelope, a sliding length for method='rms', or the minimum peak
    distance for method='peak' with cubic interpolation.

    Example: upper, lower = envelope(sin(linspace(0, 6.28, 32)))
    """
    from scipy.interpolate import CubicSpline
    from scipy.signal import fftconvolve, find_peaks, hilbert

    original, working, axis = _sample_axis(_real_signal(x, "Signal"))
    if working.ndim != 2 or not working.size:
        raise ValueError("Supply a nonempty vector or matrix")
    if method not in ("analytic", "rms", "peak"):
        raise ValueError("Method must be 'analytic', 'rms', or 'peak'")
    samples = np.moveaxis(working, axis, 0)
    length = None if n is None else _integer(n, 1, "Window or peak spacing")
    if method != "analytic" and length is None:
        raise ValueError("Supply a window length or peak distance")
    if method == "analytic":
        mean = samples.mean(axis=0, keepdims=True)
        centered = samples - mean
        if length is None:
            amplitude = abs(hilbert(centered, axis=0))
        else:
            if length < 3 or length % 2 == 0:
                raise ValueError("Analytic FIR length must be an odd integer of at least three")
            offsets = np.arange(length) - length // 2
            nonzero = offsets % 2 != 0
            kernel = np.zeros(length)
            kernel[nonzero] = 2 / (np.pi * offsets[nonzero])
            kernel *= np.hamming(length)
            quadrature = fftconvolve(centered, kernel[:, None], mode="same", axes=0)
            amplitude = np.hypot(centered, quadrature)
        upper, lower = mean + amplitude, mean - amplitude
    elif method == "rms":
        upper = _moving_rms(samples, min(length, 2 * len(samples) - 1))
        lower = -upper
    elif len(samples) == 1:
        upper, lower = samples.copy(), samples.copy()
    else:
        curves = []
        grid = np.arange(len(samples))
        for sign in (1, -1):
            fitted = np.empty_like(samples)
            for column in range(samples.shape[1]):
                points, _ = find_peaks(sign * samples[:, column], distance=length)
                knots = np.r_[0, points, len(samples) - 1]
                fitted[:, column] = CubicSpline(knots, samples[knots, column])(grid)
            curves.append(fitted)
        upper, lower = curves
    return tuple(_restore_samples(np.moveaxis(result.astype(samples.dtype, copy=False), 0, axis),
                                  original, axis)
                 for result in (upper, lower))


def rms(x, dim=None, nanflag="includemissing"):
    """Compute root mean square using squared magnitudes for complex inputs.

    Use the first nonsingleton dimension, a 1-based dimension or dimension
    vector, or 'all'. Select 'omitnan' or 'omitmissing' to drop NaNs.

    Example: rms([[3, 8], [4, 6]], 2)
    """
    flags = ("includemissing", "includenan", "omitmissing", "omitnan")
    if isinstance(dim, str) and dim in flags and nanflag == "includemissing":
        dim, nanflag = None, dim
    if nanflag not in flags:
        raise ValueError("Unknown missing-value rule")
    original, working, default_axis = _working_array(_numeric(x, "Input"), None)
    all_values = isinstance(dim, str) and dim == "all"
    if all_values:
        axes = tuple(range(working.ndim))
    elif dim is None:
        axes = (default_axis,)
    else:
        dims = np.atleast_1d(dim)
        if dims.ndim != 1 or not len(dims):
            raise ValueError("Dimensions must be a positive integer or vector")
        requested = tuple(_integer(value, 1, "Dimension") - 1 for value in dims)
        if len(set(requested)) != len(requested):
            raise ValueError("Dimensions must be distinct")
        axes = tuple(axis for axis in requested if axis < working.ndim)

    data = working.astype(_arithmetic_dtype(_is_single(working), working), copy=False)
    missing = np.isnan(data)
    infinite = ~missing & np.isinf(data)
    finite = np.where(missing | infinite, 0, data)
    maxpart = np.maximum(abs(finite.real), abs(finite.imag))
    scale = np.max(maxpart, axis=axes, keepdims=True, initial=0)
    divisor = np.where(scale != 0, scale, 1)
    squares = (finite.real / divisor)**2 + (finite.imag / divisor)**2
    sumsq = np.sum(squares, axis=axes, keepdims=True)
    valid = ~missing if nanflag in ("omitmissing", "omitnan") else np.ones(data.shape, dtype=bool)
    count = np.sum(valid, axis=axes, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = np.sqrt(sumsq / count) * scale
    result = np.where(np.any(infinite, axis=axes, keepdims=True), np.inf, result)
    if nanflag in ("includemissing", "includenan"):
        result = np.where(np.any(missing, axis=axes, keepdims=True), np.nan, result)
    result = result.astype(data.real.dtype, copy=False)
    if all_values or original.ndim == 0:
        return result.flat[0]
    if original.ndim == 1:
        return result[0, 0] if 1 in axes else result[0]
    return result


def db2mag(ydb):
    """Convert decibels to magnitude elementwise using 10**(ydb/20).

    Example: db2mag([-20, 0, 20])
    """
    values = _real_signal(ydb, "Decibels", finite=False)
    with np.errstate(over="ignore", under="ignore"):
        return np.power(10, values / 20)


def mag2db(y):
    """Convert nonnegative magnitudes to decibels.

    Compute 20*log10(y). Zero magnitude gives negative infinity.

    Example: mag2db([0.1, 1, 10])
    """
    values = _real_signal(y, "Magnitude", finite=False)
    if np.any(values < 0):
        raise ValueError("Magnitudes must be nonnegative")
    with np.errstate(divide="ignore"):
        return 20 * np.log10(values)
