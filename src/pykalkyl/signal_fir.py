"""Frequency-domain FIR design and polynomial smoothing."""

import numpy as np

from .catalog import _integer
from .signal import _arithmetic_dtype, _is_single, _vector, hamming
from .signal_filters import _restore_samples, _sample_axis


def _real_vector(value, label):
    vector = _vector(value, label).ravel()
    if np.iscomplexobj(vector) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must be finite and real")
    return vector.astype(float, copy=False)


def fir2(n, f, m, npt=None, lap=None, window=None):
    """Design a windowed FIR from a linearly interpolated magnitude response.

    Use ordered normalized frequencies starting at 0 and ending at 1.
    Adjacent duplicate frequencies create steps. Optional npt sets the
    FFT half-grid length and lap controls step transition width in bins.
    The default window is Hamming with n+1 coefficients.

    Example: b = fir2(20, [0, 0.3, 0.4, 1], [1, 1, 0, 0])
    """
    order = _integer(n, 0, "Filter order")
    bands = _real_vector(f, "Frequencies")
    desired = _real_vector(m, "Magnitudes")
    if (len(bands) < 2 or len(bands) != len(desired) or bands[0] != 0 or bands[-1] != 1
            or np.any(np.diff(bands) < 0)):
        raise ValueError("Supply matching magnitude and ordered frequency vectors from 0 to 1")
    if order % 2 and desired[-1] != 0:
        raise ValueError("Odd orders require a zero response at Nyquist")
    if npt is not None and np.asarray(npt).size > 1 and lap is None and window is None:
        window, npt = npt, None
    count = max(512, 1 << (order // 2).bit_length()) if npt is None else _integer(npt, 1, "Grid length")
    if 2 * count <= order:
        raise ValueError("The grid length must exceed half the filter order")
    width = max(1, count // 25) if lap is None else _integer(lap, 1, "Transition length")
    if width >= count:
        raise ValueError("Transition length must be smaller than the grid length")
    weights = hamming(order + 1).ravel() if window is None else _real_vector(window, "Window")
    if len(weights) != order + 1:
        raise ValueError("Window must have one weight per filter coefficient")

    repeats = np.flatnonzero(np.diff(bands) == 0)
    if repeats.size and (repeats[0] == 0 or repeats[-1] == bands.size - 2
                         or np.any(np.diff(repeats) == 1)):
        raise ValueError("Frequency steps require exactly two copies of an interior frequency")
    bands = bands.copy()
    for index in repeats:
        half_width = width / (2 * count)
        transition = min(half_width, (bands[index] - bands[index - 1]) / 3,
                         (bands[index + 2] - bands[index]) / 3)
        bands[index:index + 2] += [-transition, transition]
    frequencies = np.linspace(0, 1, count + 1)
    response = np.interp(frequencies, bands, desired) * np.exp(-0.5j * np.pi * order * frequencies)
    coefficients = np.fft.irfft(response, n=2 * count)[:order + 1]
    return (coefficients + coefficients[::-1]) * (0.5 * weights)


def _design_bands(f, a, w, ftype):
    if isinstance(w, str) and ftype is None:
        w, ftype = None, w
    kind = "bandpass" if ftype is None else ftype
    if kind not in ("bandpass", "hilbert", "differentiator"):
        raise ValueError("Filter type must be 'bandpass', 'hilbert', or 'differentiator'")
    edges, desired = _real_vector(f, "Frequency edges"), _real_vector(a, "Amplitudes")
    if (len(edges) < 2 or len(edges) % 2 or len(edges) != len(desired)
            or edges[0] < 0 or edges[-1] > 1 or np.any(np.diff(edges) < 0)
            or np.any(edges[1::2] <= edges[::2])):
        raise ValueError("Supply matched amplitudes and ordered nonempty frequency bands within [0, 1]")
    weights = np.ones(len(edges) // 2) if w is None else _real_vector(w, "Weights")
    if len(weights) != len(edges) // 2 or np.any(weights <= 0):
        raise ValueError("Supply one positive weight per frequency band")
    return edges.reshape(-1, 2), desired.reshape(-1, 2), weights, kind


def _fir_basis(order, frequencies, odd):
    count = (order + 1) // 2
    offset = order / 2 - np.arange(count)
    angles = np.pi * frequencies[:, None] * offset
    if odd:
        return 2 * np.sin(angles)
    basis = 2 * np.cos(angles)
    return np.column_stack((basis, np.ones(frequencies.size))) if order % 2 == 0 else basis


def _mirror(coefficients, order, odd):
    if order % 2:
        return np.r_[coefficients, (-1 if odd else 1) * coefficients[::-1]]
    if odd:
        return np.r_[coefficients, 0, -coefficients[::-1]]
    return np.r_[coefficients, coefficients[-2::-1]]


def firls(n, f, a, w=None, ftype=None):
    """Design a least-squares linear-phase FIR with linearly varying band amplitudes.

    Use pairs of increasing normalized band edges and one weight per band.
    The optional type 'hilbert' or 'differentiator' requests odd symmetry.
    Differentiator bands with nonzero response use inverse-square weighting.

    Example: b = firls(24, [0, 0.25, 0.4, 1], [1, 1, 0, 0])
    """
    from scipy.linalg import lstsq
    from scipy.special import roots_legendre

    order = _integer(n, 0, "Filter order")
    bands, desired, weights, kind = _design_bands(f, a, w, ftype)
    odd = kind != "bandpass"
    if odd and order == 0:
        raise ValueError("Odd-symmetric filters require at least order one")
    # Gauss-Legendre nodes give a deterministic approximation to the band integrals.
    knots, measure = roots_legendre(max(32, 2 * order + 8))
    relative = (knots + 1) / 2
    width = bands[:, 1] - bands[:, 0]
    frequencies = bands[:, :1] + width[:, None] * relative
    samples = desired[:, :1] + (desired[:, 1] - desired[:, 0])[:, None] * relative
    scales = np.sqrt(weights[:, None] * width[:, None] * measure)
    if kind == "differentiator":
        scales /= np.where(np.any(desired != 0, axis=1)[:, None], frequencies, 1)
    matrix = _fir_basis(order, frequencies.ravel(), odd)
    solution = lstsq(matrix * scales.ravel()[:, None], (samples * scales).ravel())[0]
    return _mirror(solution, order, odd)


def firpm(n, f, a, w=None, ftype=None, *, lgrid=16, return_error=False):
    """Design an equiripple linear-phase FIR and optionally return the ripple.

    Supply normalized frequency bands, desired endpoint amplitudes, and
    optional positive weights per band. Use 'hilbert' or 'differentiator'
    for odd symmetry. Piecewise-linear targets use a sampled minimax solve.

    Example: b = firpm(24, [0, 0.25, 0.4, 1], [1, 1, 0, 0])
    """
    from scipy.optimize import linprog
    from scipy.signal import remez

    order = _integer(n, 1, "Filter order")
    bands, desired, weights, kind = _design_bands(f, a, w, ftype)
    density = _integer(lgrid, 16, "Frequency grid density")
    odd = kind != "bandpass"
    if not odd and order % 2 and bands[-1, 1] == 1 and desired[-1, 1] != 0:
        order += 1
    flat = kind != "differentiator" and np.all(desired[:, 0] == desired[:, 1])
    if flat:
        coefficients = remez(order + 1, bands.ravel(), desired[:, 0], weight=weights,
                             type=kind, grid_density=density, fs=2)
        if not return_error:
            return coefficients

    width = bands[:, 1] - bands[:, 0]
    grid_size = max(64, (order + 1) * density)
    point_count = np.maximum(2, np.ceil(grid_size * width / width.sum()).astype(int))
    frequency_rows = [np.linspace(*band, int(points)) for band, points in zip(bands, point_count)]
    frequency = np.concatenate(frequency_rows)
    target = np.concatenate([np.linspace(*edges, int(points))
                             for edges, points in zip(desired, point_count)])
    scale = np.repeat(weights, point_count)
    if kind == "differentiator":
        nonzero_band = np.repeat(np.any(desired != 0, axis=1), point_count)
        spacing = np.repeat(width / np.maximum(1, point_count - 1), point_count)
        scale /= np.where(nonzero_band, np.maximum(frequency, spacing), 1)
    matrix = _fir_basis(order, frequency, odd)
    if flat:
        solution = coefficients[:matrix.shape[1]]
        error = np.max(np.abs(matrix @ solution - target) * scale)
    else:
        weighted = matrix * scale[:, None]
        limits = np.column_stack((np.vstack((weighted, -weighted)), -np.ones(2 * frequency.size)))
        endpoints = np.r_[target * scale, -target * scale]
        objective = np.r_[np.zeros(matrix.shape[1]), 1]
        result = linprog(objective, A_ub=limits, b_ub=endpoints,
                         bounds=[(None, None)] * matrix.shape[1] + [(0, None)], method="highs")
        if not result.success:
            raise ValueError(f"FIR minimax design failed: {result.message}")
        coefficients = _mirror(result.x[:-1], order, odd)
        error = result.fun
    return (coefficients, float(error)) if return_error else coefficients


def _sgolay_coefficients(m, fl, w):
    from scipy.linalg import solve_triangular

    order = _integer(m, 0, "Polynomial order")
    length = _integer(fl, 1, "Frame length")
    if length % 2 == 0 or order >= length:
        raise ValueError("Frame length must be odd and greater than the polynomial order")
    weights = np.ones(length) if w is None else _real_vector(w, "Weights")
    if len(weights) != length or np.any(weights <= 0):
        raise ValueError("Supply one positive weight per frame sample")
    offsets = np.arange(length, dtype=float) - length // 2
    Vandermonde = np.vander(offsets, order + 1, increasing=True)
    scale = np.sqrt(weights / weights.max())
    q, r = np.linalg.qr(Vandermonde * scale[:, None], mode="reduced")
    coeffs = solve_triangular(r, q.T * scale)
    return Vandermonde @ coeffs, coeffs.T


def sgolay(m, fl, w=None, *, return_g=False):
    """Return a polynomial smoothing matrix for an odd-length frame.

    m is the polynomial order and fl is the frame length. Use positive
    optional weights w. Set return_g=True to include derivative kernels
    whose column j is multiplied by j! for the derivative of order j.

    Example: B, G = sgolay(2, 5, return_g=True)
    """
    smoother, derivatives = _sgolay_coefficients(m, fl, w)
    return (smoother, derivatives) if return_g else smoother


def sgolayfilt(x, m, fl, w=None, dim=None):
    """Smooth samples with a Savitzky-Golay fit and polynomial endpoints.

    Use an odd frame length greater than the polynomial order. Set dim
    to a 1-based sample dimension or use the first nonsingleton axis.

    Example: y = sgolayfilt([0, 1, 4, 9, 16, 25, 36], 2, 5)
    """
    from scipy.ndimage import correlate1d

    original, working, axis = _sample_axis(x, dim)
    smoother, _ = _sgolay_coefficients(m, fl, w)
    length = smoother.shape[0]
    if working.shape[axis] < length:
        raise ValueError("The signal dimension must contain a complete frame")
    dtype = _arithmetic_dtype(_is_single(original), original)
    data = np.moveaxis(working, axis, 0).astype(dtype, copy=False)
    half = length // 2
    result = correlate1d(data, smoother[half], axis=0)
    if half:
        result[:half] = np.tensordot(smoother[:half], data[:length], axes=1)
        result[-half:] = np.tensordot(smoother[-half:], data[-length:], axes=1)
    return _restore_samples(np.moveaxis(result, 0, axis), original, axis)
