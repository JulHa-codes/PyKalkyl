"""Undecimated wavelet decompositions and periodic reconstruction."""

from math import sqrt

import numpy as np

from .catalog import _integer
from .signal import _signal_channels, _vector
from .wavelet import _filter_pair, _wavelet_data
from .wavelet_image import _image_values


def _transfer(taps, size, stride, offset=0):
    response = np.zeros(size, dtype=taps.dtype)
    np.add.at(response, (stride * np.arange(len(taps)) - offset) % size, taps)
    return np.fft.fft(response)


def _apply(response, data, axis):
    shape = [1] * data.ndim
    shape[axis] = response.size
    result = np.fft.ifft(np.fft.fft(data, axis=axis) * response.reshape(shape), axis=axis)
    if not np.iscomplexobj(data):
        result = result.real
    return result.astype(data.dtype, copy=False)


def _modwt_options(wavelet, args, lev, boundary):
    if isinstance(wavelet, str) and wavelet in ("periodic", "reflection"):
        boundary, wavelet = wavelet, "sym4"
    elif np.ndim(wavelet) == 0 and not isinstance(wavelet, str):
        if lev is not None:
            raise ValueError("Supply the level only once")
        lev, wavelet = _integer(wavelet, 0, "Level"), "sym4"
    filters = None
    if not isinstance(wavelet, str) and args:
        filters, *args = args
    for option in args:
        if isinstance(option, str):
            boundary = option
        elif lev is None:
            lev = option
        else:
            raise ValueError("Supply the level only once")
    if boundary not in ("periodic", "reflection"):
        raise ValueError("Choose 'periodic' or 'reflection' boundary handling")
    pair = _filter_pair(wavelet, filters, "r")
    if (isinstance(wavelet, str) and wavelet.casefold().startswith("bior")) or any(np.iscomplexobj(f) for f in pair):
        raise ValueError("Use real orthogonal wavelet filters for MODWT")
    return tuple(np.asarray(t, dtype=float) / sqrt(2) for t in pair), lev, boundary


def _modwt_transfers(pair, size, depth):
    scaling = np.ones(size, dtype=complex)
    components = []
    for index in range(depth):
        dilation = 1 << index
        low, high = (_transfer(taps, size, dilation) for taps in pair)
        components.append(scaling * high)
        scaling = scaling * low
    return (*components, scaling)


def modwt(x, wavelet="sym4", *args, lev=None, boundary="periodic"):
    """Return maximal-overlap detail rows and the final scaling row.

    Supply an orthogonal wavelet name or real reconstruction filter pair.
    Reflection doubles the sample length. Matrix columns are independent.

    Example: wt = modwt([1, 2, 3, 4], 'haar', 2)
    """
    pair, lev, boundary = _modwt_options(wavelet, args, lev, boundary)
    _, values = _signal_channels(x)
    values = _wavelet_data(values)
    maximum = len(values).bit_length() - 1
    depth = maximum if lev is None else _integer(lev, 1, "Level")
    if not 1 <= depth <= maximum:
        raise ValueError("The MODWT level must be between 1 and floor(log2(sample count))")
    if boundary == "reflection":
        values = np.concatenate((values, values[::-1]), axis=0)
    if values.shape[1] == 1:
        values = values.ravel()
    transforms = _modwt_transfers(pair, len(values), depth)
    signal_spectrum = np.fft.fft(values, axis=0)
    spectral = np.asarray(transforms)
    if values.ndim > 1:
        spectral = spectral[..., None]
    result = np.fft.ifft(spectral * signal_spectrum, axis=1)
    return (result if np.iscomplexobj(values) else result.real).astype(values.dtype, copy=False)


def _modwt_projections(w, pair, boundary):
    coefficients = _wavelet_data(w)
    if coefficients.ndim not in (2, 3) or not coefficients.size or coefficients.shape[0] < 2:
        raise ValueError("Supply a nonempty MODWT coefficient array with detail and scaling rows")
    length = coefficients.shape[1]
    if boundary == "reflection" and length % 2:
        raise ValueError("Reflected coefficients must have twice the original sample count")
    response = np.asarray(_modwt_transfers(pair, length, len(coefficients) - 1)).conj()
    if coefficients.ndim == 3:
        response = response[..., None]
    components = np.fft.ifft(response * np.fft.fft(coefficients, axis=1), axis=1)
    if boundary == "reflection":
        components = components[:, :length // 2]
    return (components if np.iscomplexobj(coefficients) else components.real).astype(coefficients.dtype, copy=False)


def imodwt(w, wavelet="sym4", *args, lev=None, boundary="periodic"):
    """Reconstruct a signal or a coarser projection from MODWT coefficients.

    Use the same wavelet and boundary as modwt. Level zero returns the
    original resolution.

    Example: x = imodwt(modwt([1, 2, 3, 4], 'haar'), 'haar')
    """
    pair, lev, boundary = _modwt_options(wavelet, args, lev, boundary)
    components = _modwt_projections(w, pair, boundary)
    level = 0 if lev is None else _integer(lev, 0, "Reconstruction level")
    if level >= len(components) - 1:
        raise ValueError("Reconstruction level must be smaller than the number of detail rows")
    return components[level:].sum(axis=0)


def modwtmra(w, wavelet="sym4", *args, boundary="periodic"):
    """Return reconstructed detail and scaling components from MODWT rows.

    The sum across component rows reconstructs the original signal.

    Example: components = modwtmra(modwt([1, 2, 3, 4], 'haar'), 'haar')
    """
    pair, level, boundary = _modwt_options(wavelet, args, None, boundary)
    if level is not None:
        raise ValueError("modwtmra reconstructs all available levels")
    return _modwt_projections(w, pair, boundary)


def _stationary_depth(dimensions, n):
    depth = _integer(n, 1, "Level count")
    if depth >= min(dimensions).bit_length() or any(length % (1 << depth) for length in dimensions):
        raise ValueError("Every transformed dimension must be divisible by 2**n")
    return depth


def _stationary_pair(values, axis, pair, dilation):
    offset = (len(pair[0]) // 2) * dilation
    return tuple(_apply(_transfer(taps, values.shape[axis], dilation, offset), values, axis) for taps in pair)


def _stationary_synthesis(lo, hi, axis, pair, dilation):
    offset = (len(pair[0]) // 2) * dilation
    responses = [_transfer(np.conj(taps[::-1]), lo.shape[axis], dilation, offset).conj() for taps in pair]
    return .5 * (_apply(responses[0], lo, axis) + _apply(responses[1], hi, axis))


def swt(x, n, wavelet, hi_d=None, *, return_approximation=False):
    """Return undecimated periodic wavelet details and final scaling row.

    The vector length must be divisible by 2**n. Set return_approximation
    for separate matrices of all approximation rows and all detail rows.

    Example: coeffs = swt([1, 2, 3, 4], 2, 'haar')
    """
    values = _wavelet_data(_vector(x, "Signal")).ravel()
    depth = _stationary_depth((len(values),), n)
    pair = _filter_pair(wavelet, hi_d, "d")
    if any(np.iscomplexobj(taps) for taps in pair):
        values = values.astype(complex)
    approximations, details = [], []
    for level in range(depth):
        values, detail = _stationary_pair(values, 0, pair, 1 << level)
        approximations.append(values)
        details.append(detail)
    return (np.asarray(approximations), np.asarray(details)) if return_approximation else np.asarray((*details, values))


def _inverse_arguments(args, split):
    if not args:
        raise ValueError("Supply coefficient arrays and a wavelet name or synthesis filters")
    if len(args) >= split and isinstance(args[split - 1], str):
        values, wavelet = args[:split - 1], args[split - 1]
        bank = _filter_pair(wavelet, None, "r")
        if len(args) != split:
            raise ValueError("A named wavelet needs no explicit synthesis filters")
    elif isinstance(args[0], str) and len(args) == 1:
        values, bank = (), _filter_pair(args[0], None, "r")
    elif len(args) == 2:
        values, bank = (), _filter_pair(*args, "r")
    elif len(args) == split + 1:
        values, bank = args[:split - 1], _filter_pair(*args[-2:], "r")
    else:
        raise ValueError("Supply packed or separate coefficient arrays, followed by a wavelet or filter pair")
    return values, bank


def iswt(swc, *args):
    """Invert a one-dimensional stationary wavelet decomposition.

    Supply packed SWT rows or separate approximation and detail matrices.
    Follow the coefficients with a wavelet name or synthesis filter pair.

    Example: x = iswt(swt([1, 2, 3, 4], 2, 'haar'), 'haar')
    """
    separate, pair = _inverse_arguments(args, 2)
    coefficients = _wavelet_data(swc)
    if separate:
        details = _wavelet_data(separate[0])
        approximation = coefficients[-1] if coefficients.ndim == 2 else coefficients
    else:
        details, approximation = coefficients[:-1], coefficients[-1]
    if details.ndim != 2 or not details.size or approximation.shape != details.shape[1:]:
        raise ValueError("Supply a scaling row and compatible detail rows")
    depth = _stationary_depth((len(approximation),), len(details))
    for level in range(depth - 1, -1, -1):
        approximation = _stationary_synthesis(approximation, details[level], 0, pair, 1 << level)
    return approximation


def swt2(x, n, wavelet, hi_d=None, *, return_approximation=False):
    """Return stationary 2-D coefficients for a matrix or RGB image.

    Spatial dimensions must be divisible by 2**n. Packed output contains
    horizontal, vertical and diagonal levels followed by the last scaling band.

    Example: sw = swt2([[1, 2], [3, 4]], 1, 'haar')
    """
    approximation = _image_values(x)
    approximation = approximation.astype(np.complex128 if np.iscomplexobj(approximation) else float)
    depth = _stationary_depth(approximation.shape[:2], n)
    pair = _filter_pair(wavelet, hi_d, "d")
    if any(np.iscomplexobj(taps) for taps in pair):
        approximation = approximation.astype(complex)
    groups = []
    for level in range(depth):
        dilation = 1 << level
        lo, hi = _stationary_pair(approximation, 0, pair, dilation)
        approximation, vertical = _stationary_pair(lo, 1, pair, dilation)
        horizontal, diagonal = _stationary_pair(hi, 1, pair, dilation)
        groups.append((approximation, horizontal, vertical, diagonal))
    a, h, v, d = (np.stack(group, axis=-1) for group in zip(*groups))
    if return_approximation:
        return tuple(band[..., 0] if depth == 1 and approximation.ndim == 2 else band for band in (a, h, v, d))
    return np.concatenate((h, v, d, a[..., -1:]), axis=-1)


def iswt2(swc, *args):
    """Invert a packed SWT image or separate approximation and detail bands.

    Give a wavelet name or synthesis filter pair after the coefficient arrays.

    Example: x = iswt2(swt2([[1, 2], [3, 4]], 1, 'haar'), 'haar')
    """
    separate, pair = _inverse_arguments(args, 4)
    coefficients = _wavelet_data(swc)
    if separate:
        h, v, d = [_wavelet_data(band) for band in separate]
        if h.shape != v.shape or h.shape != d.shape or h.ndim not in (2, 3, 4):
            raise ValueError("Detail coefficient arrays must have equal sizes")
        if h.ndim == 2:
            h, v, d = h[..., None], v[..., None], d[..., None]
        approximation = coefficients[..., -1] if coefficients.ndim == h.ndim else coefficients
    else:
        if coefficients.ndim not in (3, 4) or coefficients.shape[-1] < 4 or coefficients.shape[-1] % 3 != 1:
            raise ValueError("Use packed image coefficients from swt2")
        h, v, d = np.split(coefficients[..., :-1], 3, axis=-1)
        approximation = coefficients[..., -1]
    if approximation.shape != h.shape[:-1]:
        raise ValueError("Approximation and detail coefficients must have matching spatial and channel sizes")
    depth = _stationary_depth(h.shape[:2], h.shape[-1])
    for level in range(depth - 1, -1, -1):
        dilation = 1 << level
        lo = _stationary_synthesis(approximation, v[..., level], 1, pair, dilation)
        hi = _stationary_synthesis(h[..., level], d[..., level], 1, pair, dilation)
        approximation = _stationary_synthesis(lo, hi, 0, pair, dilation)
    return approximation
