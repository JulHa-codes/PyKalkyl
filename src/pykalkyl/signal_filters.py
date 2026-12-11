"""FIR and IIR filter design, filtering, and sample-rate conversion."""

from math import gcd
from warnings import warn

import numpy as np

from .catalog import _integer, _working_array
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _numeric, _vector, hamming


def _sample_axis(x, dim=None):
    original, working, axis = _working_array(_numeric(x, "Signal"), dim)
    if axis >= working.ndim:
        working = working.reshape(working.shape + (1,) * (axis + 1 - working.ndim))
    return original, working, axis


def _restore_samples(result, original, axis):
    if original.ndim == 1 and axis != 0 and result.ndim == 2:
        return result[0]
    if original.ndim == 0 and result.shape == (1, 1):
        return result[0, 0]
    return result


def _filter_bands(Wn, ftype, *, analog=False, multiband=False):
    edges = _vector(Wn, "Band edges").ravel()
    if (np.iscomplexobj(edges) or not np.isfinite(edges).all() or np.any(edges <= 0)
            or (not analog and np.any(edges >= 1)) or np.any(edges[1:] <= edges[:-1])):
        requirement = "above zero" if analog else "strictly between zero and one"
        raise ValueError(f"Band edges must be increasing real values {requirement}")
    if ftype is None:
        ftype = {1: "low", 2: "bandpass"}.get(edges.size, "DC-0")
    types = {"low": 1, "high": 1, "bandpass": 2, "stop": 2}
    if multiband:
        types.update({"DC-0": edges.size, "DC-1": edges.size})
    if not isinstance(ftype, str) or ftype not in types or edges.size != types[ftype]:
        raise ValueError("Filter type and number of band edges must agree")
    return edges.astype(np.float64, copy=False), ftype


def fir1(n, Wn, ftype=None, window=None, scaleopt="scale"):
    """Design a windowed FIR filter. Return its coefficients as a row vector.

    Supply increasing band edges as fractions of Nyquist. Filter types are
    'low', 'high', 'bandpass', 'stop', 'DC-0' and 'DC-1'. The defaults for
    one, two and more than two edges are 'low', 'bandpass' and 'DC-0'.
    An odd order is increased by one when the last band passes Nyquist.
    Use a Hamming window by default or supply one weight per coefficient.
    Use 'noscale' to skip normalization at the first passband's reference frequency.

    Example: b = fir1(24, [0.2, 0.45], 'bandpass')
    """
    order = _integer(n, 0, "Filter order")
    filter_types = ("low", "high", "bandpass", "stop", "DC-0", "DC-1")
    if ftype is not None and not isinstance(ftype, str):
        if window is not None and not isinstance(window, str):
            raise ValueError("Supply only one window")
        if isinstance(window, str):
            scaleopt = window
        window, ftype = ftype, None
    elif isinstance(ftype, str) and ftype not in filter_types and window is None:
        scaleopt, ftype = ftype, None
    if isinstance(window, str):
        scaleopt, window = window, None
    if not isinstance(scaleopt, str) or scaleopt not in ("scale", "noscale"):
        raise ValueError("Scale option must be 'scale' or 'noscale'")
    edges, ftype = _filter_bands(Wn, ftype, multiband=True)
    pass_dc = ftype in ("low", "stop", "DC-1")
    pass_nyquist = pass_dc == (edges.size % 2 == 0)
    if pass_nyquist and order % 2:
        warn("fir1 increased the odd filter order to pass the Nyquist frequency", stacklevel=2)
        order += 1

    if window is None:
        weights = hamming(order + 1).ravel()
    else:
        weights = _vector(window, "Window").ravel()
        if weights.size != order + 1 or np.iscomplexobj(weights) or not np.isfinite(weights).all():
            raise ValueError("Window must contain one finite real weight per coefficient")
    boundaries = np.r_[0, edges, 1]
    start = 0 if pass_dc else 1
    bands = zip(boundaries[start:-1:2], boundaries[start + 1::2])
    offsets = np.arange(order + 1) - order / 2
    coefficients = np.zeros(order + 1)
    for left, right in bands:
        coefficients += right * np.sinc(right * offsets) - left * np.sinc(left * offsets)
    coefficients *= weights
    if scaleopt == "scale":
        center = 0 if pass_dc else (1 if edges.size == 1 else (edges[0] + edges[1]) / 2)
        gain = np.dot(coefficients, np.cos(np.pi * offsets * center))
        if gain == 0:
            raise ValueError("Window gives a zero response at the normalization frequency")
        coefficients /= gain
    return coefficients


def _design_iir(design, n, ripples, Wn, ftype, domain, output):
    n = _integer(n, 0, "Filter order")
    if n > 500:
        raise ValueError("Filter order must be at most 500")
    if isinstance(ftype, str) and ftype == "s" and domain is None:
        domain, ftype = ftype, None
    if domain is not None and (not isinstance(domain, str) or domain != "s"):
        raise ValueError("Analog design uses domain='s'")
    if not isinstance(output, str) or output not in ("ba", "zpk", "sos"):
        raise ValueError("Output must be 'ba', 'zpk', or 'sos'")
    if domain is not None and output == "sos":
        raise ValueError("Second-order section output requires digital design")
    edges, ftype = _filter_bands(Wn, ftype, analog=domain is not None)
    loss = tuple(_real_scalar(value, name) for value, name in ripples)
    if min(loss) <= 0:
        raise ValueError("Ripple and attenuation in dB must be positive")
    cutoff = edges[0] if edges.size == 1 else edges
    return design(n, *loss, cutoff, btype=ftype, analog=domain is not None, output=output)


def cheby1(n, Rp, Wp, ftype=None, domain=None, *, output="ba"):
    """Design a Type I Chebyshev filter with passband ripple Rp dB.

    Supply one or two passband edges Wp normalized to Nyquist. Choose 'low',
    'high', 'bandpass' or 'stop'. Use 's' for analog design with edges in
    radians per unit time. Outputs are (b, a), (z, p, k) with output='zpk',
    or a digital second-order section matrix with output='sos'.

    Example: b, a = cheby1(4, 0.5, 0.3)
    """
    from scipy.signal import cheby1 as design

    return _design_iir(design, n, ((Rp, "Passband ripple"),), Wp, ftype, domain, output)


def cheby2(n, Rs, Ws, ftype=None, domain=None, *, output="ba"):
    """Design a Type II Chebyshev filter with stopband attenuation Rs dB.

    Supply one or two stopband edges Ws normalized to Nyquist. Choose 'low',
    'high', 'bandpass' or 'stop'. Use 's' for analog design with edges in
    radians per unit time. Outputs are (b, a), (z, p, k) with output='zpk',
    or a digital second-order section matrix with output='sos'.

    Example: b, a = cheby2(4, 40, 0.6, 'high')
    """
    from scipy.signal import cheby2 as design

    return _design_iir(design, n, ((Rs, "Stopband attenuation"),), Ws, ftype, domain, output)


def ellip(n, Rp, Rs, Wp, ftype=None, domain=None, *, output="ba"):
    """Design an elliptic filter with passband ripple Rp and stopband attenuation Rs in dB.

    Supply one or two passband edges Wp normalized to Nyquist. Choose 'low',
    'high', 'bandpass' or 'stop'. Use 's' for analog design with edges in
    radians per unit time. Outputs are (b, a), (z, p, k) with output='zpk',
    or a digital second-order section matrix with output='sos'.

    Example: sos = ellip(5, 0.5, 50, [0.25, 0.5], output='sos')
    """
    from scipy.signal import ellip as design

    return _design_iir(design, n, ((Rp, "Passband ripple"), (Rs, "Stopband attenuation")),
                       Wp, ftype, domain, output)


def sosfilt(sos, x, dim=None):
    """Filter a dense signal with cascaded second-order sections and zero initial state.

    Each row of sos contains [b0, b1, b2, a0, a1, a2] with nonzero a0.
    Filtering uses the first non-singleton axis by default. Set a 1-based dim
    to filter a different axis.

    Example: y = sosfilt(ellip(3, 1, 40, 0.25, output='sos'), ones(16, 1))
    """
    from scipy.signal import sosfilt as scipy_sosfilt

    coefficients = _numeric(sos, "Second-order sections")
    if coefficients.ndim == 1:
        coefficients = coefficients.reshape(1, -1)
    if (coefficients.ndim != 2 or not coefficients.shape[0] or coefficients.shape[1] != 6
            or not np.isfinite(coefficients).all() or np.any(coefficients[:, 3] == 0)):
        raise ValueError("Second-order sections need six finite coefficients per row and nonzero a0")
    original, working, axis = _working_array(_numeric(x, "Signal"), dim)
    dtype = _arithmetic_dtype(_is_single(original) or _is_single(coefficients), coefficients, original)
    coefficients = coefficients.astype(dtype, copy=False)
    coefficients = coefficients / coefficients[:, 3:4]
    samples = working.astype(dtype, copy=False)
    if axis >= working.ndim:
        result = np.prod(coefficients[:, 0]) * samples
    elif samples.size:
        result = scipy_sosfilt(coefficients, samples, axis=axis)
    else:
        result = samples.copy()
    result = result.reshape(original.shape)
    return result[()] if original.ndim == 0 else result


def filtfilt(b, a, x):
    """Apply transfer-function coefficients b and a forward and backward with zero phase.

    Filters along the first dimension, or along the length of a row
    vector. Uses steady-state initial conditions and odd reflection padding
    of three filter orders. The signal must be longer than the pad length.

    Example: y = filtfilt([0.25, 0.5, 0.25], 1, linspace(0, 1, 64))
    """
    from scipy.signal import filtfilt as scipy_filtfilt

    b = _vector(b, "Numerator").ravel()
    a = _vector(a, "Denominator").ravel()
    original, working, axis = _working_array(_numeric(x, "Signal"), None)
    if a[0] == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Supply finite coefficients with nonzero leading denominator coefficient")
    if not np.isfinite(original).all():
        raise ValueError("Input signal must contain finite values")
    if original.ndim > 2:
        axis = 0
    dtype = _arithmetic_dtype(any(map(_is_single, (b, a, original))), b, a, original)
    samples = working.astype(dtype, copy=False)
    order = max(a.size, b.size) - 1
    if order == 0:
        result = samples * dtype(b[0] / a[0]) ** 2
    else:
        if samples.shape[axis] <= 3 * order:
            raise ValueError("Signal length must be greater than three times the filter order")
        denominator = np.pad(a.astype(dtype, copy=False), (0, max(0, b.size - a.size)))
        result = scipy_filtfilt(b.astype(dtype, copy=False), denominator, samples, axis=axis,
                                padtype="odd", padlen=3 * order)
    result = result.reshape(original.shape)
    return result[()] if original.ndim == 0 else result


def _sample_factor(n, phase):
    count = _integer(n, 1, "Sampling factor")
    offset = _integer(phase, 0, "Sample phase")
    if offset >= count:
        raise ValueError("Sample phase must be smaller than the sampling factor")
    return count, offset


def upsample(x, n, phase=0):
    """Increase the sample rate by n through zero insertion.

    Samples start at the zero-based phase within the first block of n
    samples. Vectors keep their orientation and matrices use columns.

    Example: upsample([1, 2, 3], 3, 1)
    """
    return _change_sampling(x, n, phase, insert=True)


def downsample(x, n, phase=0):
    """Keep every nth sample starting at the zero-based phase.

    Vectors keep their orientation and matrices use columns. Use decimate or
    resample for rate reduction with antialias filtering.

    Example: downsample([1, 2, 3, 4, 5], 2, 1)
    """
    return _change_sampling(x, n, phase, insert=False)


def _change_sampling(x, n, phase, *, insert):
    n, phase = _sample_factor(n, phase)
    original, working, axis = _sample_axis(x)
    if original.ndim > 2:
        raise ValueError("Supply a signal vector or channel matrix")
    selection = [slice(None)] * working.ndim
    selection[axis] = slice(phase, None, n)
    selection = tuple(selection)
    if insert:
        shape = list(working.shape)
        shape[axis] *= n
        result = np.zeros(shape, dtype=working.dtype)
        result[selection] = working
    else:
        result = working[selection].copy()
    return _restore_samples(result, original, axis)


def resample(x, p, q, n=10, beta=5, *, Dimension=None, return_filter=False):
    """Resample uniformly spaced data by the ratio p/q and compensate filter delay.

    A Kaiser-windowed FIR uses 2*n*max(p,q)+1 taps after reducing p/q.
    Pass an odd symmetric coefficient vector in place of n for a custom
    filter. Use n=0 for nearest-neighbor sampling. Samples outside the
    input are assumed to be zero for filtered resampling. Dimension is
    1-based and defaults to the first non-singleton dimension. Set
    return_filter=True for (signal, coefficients).

    Example: y = resample(sin(linspace(0, 6.28, 50)), 3, 2)
    """
    from scipy.signal import firwin, resample_poly

    p = _integer(p, 1, "Upsampling factor")
    q = _integer(q, 1, "Downsampling factor")
    common = gcd(p, q)
    p, q = p // common, q // common
    original, working, axis = _sample_axis(x, Dimension)
    if not np.isfinite(working).all():
        raise ValueError("Uniform resampling requires finite samples")
    dtype = _arithmetic_dtype(_is_single(original), original)
    samples = working.astype(dtype, copy=False)
    coefficients = _numeric(n, "Neighbor count or filter coefficients")
    nearest = False
    if coefficients.ndim == 0:
        neighbors = _integer(coefficients.item(), 0, "Neighbor count")
        beta = _real_scalar(beta, "Kaiser beta")
        if beta < 0:
            raise ValueError("Kaiser beta must be nonnegative")
        nearest = neighbors == 0
        factor = max(p, q)
        coefficients = np.ones(1)
        if factor > 1 and not nearest:
            coefficients = p * firwin(2 * neighbors * factor + 1, 1 / factor, window=("kaiser", beta))
    else:
        coefficients = _vector(coefficients, "Filter coefficients").ravel()
        if (coefficients.size % 2 != 1 or not np.isfinite(coefficients).all()
                or not np.allclose(coefficients, coefficients[::-1])):
            raise ValueError("Custom filter must have odd length and finite symmetric coefficients")
        dtype = _arithmetic_dtype(_is_single(original), original, coefficients)
        samples = samples.astype(dtype, copy=False)
    coefficients = coefficients.astype(dtype, copy=False)
    length = samples.shape[axis]
    if p == q:
        result = samples.copy()
    elif not samples.size or nearest:
        times = np.arange((length * p + q - 1) // q)
        indices = np.minimum((2 * times * q + p) // (2 * p), length - 1)
        result = np.take(samples, indices, axis=axis)
    else:
        result = resample_poly(samples, p, q, axis=axis, window=coefficients / p)
    result = _restore_samples(result, original, axis)
    return (result, coefficients) if return_filter else result


def decimate(x, r, n=None, ftype="iir"):
    """Downsample a vector by r after lowpass filtering.

    The default is an order-8 Chebyshev I filter applied forward and backward
    with the output grid aligned to the last sample. Use 'fir' for an
    order-30 Hamming-windowed FIR with its grid aligned to the first sample.
    Specify n to set the order. Edge handling uses reflection (IIR) or
    linear extrapolation (FIR).

    Example: y = decimate(sin(linspace(0, 6.28, 128)), 4)
    """
    from scipy.signal import resample_poly, sosfiltfilt

    original = _vector(x, "Signal")
    if not np.isfinite(original).all():
        raise ValueError("Input signal must be finite")
    r = _integer(r, 1, "Decimation factor")
    if isinstance(n, str) and ftype == "iir":
        n, ftype = None, n
    if not isinstance(ftype, str) or ftype not in ("fir", "iir"):
        raise ValueError("Filter type must be 'fir' or 'iir'")
    order = (30 if ftype == "fir" else 8) if n is None else _integer(n, 1, "Filter order")
    dtype = _arithmetic_dtype(_is_single(original), original)
    samples = original.astype(dtype, copy=False).ravel()
    if r == 1 or samples.size == 1:
        result = samples.copy()
    elif ftype == "fir":
        coefficients = fir1(order, 1 / r).astype(dtype)
        result = resample_poly(samples, 1, r, window=coefficients, padtype="line")
    else:
        sections = cheby1(order, 0.05, 0.8 / r, output="sos")
        filtered = sosfiltfilt(sections, samples, padlen=min(3 * order, samples.size - 1))
        result = filtered[(samples.size - 1) % r::r].astype(dtype, copy=False)
    if original.ndim == 2:
        return result.reshape(-1, 1) if original.shape[1] == 1 else result.reshape(1, -1)
    return result
