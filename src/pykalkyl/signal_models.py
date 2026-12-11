"""Covariance AR models, filter conversions and interpolating filters."""

import numpy as np

from .catalog import _integer, _working_array
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _is_vector, _numeric, _vector
from .signal_alignment import _finite_vector, _orient
from .signal_ar import _covariance, _model_outputs, _signal_order
from .signal_filter_structure import _digital_coefficients, _gain, _sos_matrix
from .signal_prediction import _outputs


def arcov(x, p, *, nargout=1):
    """Estimate a covariance-method AR model for each column of a signal.

    Request nargout=2 for the estimated white-noise variance.

    Example: arcov([1, .5, .25, .125], 1, nargout=2)
    """
    count = _outputs(nargout, 2)
    coefficients, variance = _covariance(*_signal_order(x, p), modified=False)
    return _model_outputs(coefficients, variance, None, count)


def armcov(x, p, *, nargout=1):
    """Fit a modified-covariance AR model using forward and backward errors.

    Request nargout=2 for the estimated white-noise variance.

    Example: armcov([1, .8, .48, .1], 1, nargout=2)
    """
    count = _outputs(nargout, 2)
    coefficients, variance = _covariance(*_signal_order(x, p), modified=True)
    return _model_outputs(coefficients, variance, None, count)


def corrmtx(x, m, method="autocorrelation", *, nargout=1):
    """Return the data matrix for autocorrelation or covariance estimation.

    Methods are autocorrelation, prewindowed, postwindowed, covariance and
    modified. nargout=2 also returns the sample Gram matrix.

    Example: corrmtx([1, 2, 3, 4], 2, 'modified', nargout=2)
    """
    vector = _finite_vector(x, "Input data").ravel()
    order = _integer(m, 1, "Prediction order")
    count = _outputs(nargout, 2)
    length = len(vector)
    if order >= length:
        raise ValueError("Prediction order must be below the number of samples")
    dtype = _arithmetic_dtype(_is_single(vector), vector)
    vector = vector.astype(dtype, copy=False)
    if method in ("covariance", "modified"):
        matrix = np.lib.stride_tricks.sliding_window_view(vector, order + 1)[:, ::-1]
        if method == "modified":
            matrix = np.vstack((matrix, matrix[:, ::-1].conj()))
        matrix = matrix / np.sqrt(matrix.shape[0]).astype(matrix.real.dtype)
    elif method in ("autocorrelation", "prewindowed", "postwindowed"):
        pad = {"autocorrelation": (order, order), "prewindowed": (order, 0), "postwindowed": (0, order)}
        matrix = np.lib.stride_tricks.sliding_window_view(np.pad(vector, pad[method]), order + 1)[:, ::-1]
        matrix = matrix / np.sqrt(length).astype(matrix.real.dtype)
    else:
        raise ValueError("Use autocorrelation, prewindowed, postwindowed, covariance or modified")
    return matrix if count == 1 else (matrix, matrix.conj().T @ matrix)


def firtype(b):
    """Classify a real linear-phase FIR coefficient vector as type 1, 2, 3 or 4.

    Example: firtype([-1, 0, 1])
    """
    taps = _finite_vector(b, "FIR coefficients").ravel()
    if np.iscomplexobj(taps):
        raise ValueError("FIR coefficients must be real")
    taps = taps.astype(_arithmetic_dtype(_is_single(taps), taps))
    tolerance = 16 * np.finfo(taps.dtype).eps * np.max(np.abs(taps))
    if np.all(np.abs(taps - taps[::-1]) <= tolerance):
        return 1 if taps.size % 2 else 2
    if np.all(np.abs(taps + taps[::-1]) <= tolerance):
        return 3 if taps.size % 2 else 4
    raise ValueError("Supply symmetric or antisymmetric linear-phase FIR coefficients")


def gmonopuls(t, fc):
    """Evaluate a unit Gaussian monopulse or return its peak-to-peak duration.

    Example: gmonopuls([-.1, 0, .1], 5)
    """
    rate = _real_scalar(fc, "Center frequency")
    if rate <= 0:
        raise ValueError("Center frequency must be positive")
    if isinstance(t, str):
        if t.casefold() == "cutoff":
            return 1 / (np.pi * rate)
        raise ValueError("Use a time array or 'cutoff'")
    time = _numeric(t, "Time")
    if np.iscomplexobj(time) or not np.isfinite(time).all():
        raise ValueError("Time must be finite and real")
    with np.errstate(over="ignore", invalid="ignore"):
        z = 2 * np.pi * rate * time
        return np.where(np.isinf(z), 0, z * np.exp((1 - z**2) / 2))


def interp(x, r, n=4, Wn=.5, *, nargout=1):
    """Increase a signal's sample rate by r using least-squares FIR interpolation.

    n is the half-length in original samples and Wn is normalized passband
    cutoff. Original sample positions are preserved. nargout=2 adds taps.

    Example: interp([1, 0, -1, 0], 3, nargout=2)
    """
    from scipy.signal import upfirdn

    original = _finite_vector(x, "Signal")
    rate = _integer(r, 1, "Interpolation factor")
    half = _integer(n, 1, "Filter half-length")
    cutoff = _real_scalar(Wn, "Normalized cutoff")
    count = _outputs(nargout, 2)
    if not 0 < cutoff <= 1:
        raise ValueError("Normalized cutoff must be in (0, 1]")
    dtype = _arithmetic_dtype(_is_single(original), original)
    taps = np.zeros(2 * rate * half + 1, dtype=np.empty((), dtype=dtype).real.dtype)
    taps[rate * half] = 1
    locations = np.arange(-half, half)
    gram = np.sinc(cutoff * (locations[:, None] - locations))
    # Constrain the gain of each fractional phase to one at DC.
    unity = np.linalg.lstsq(gram, np.ones(len(locations)), rcond=None)[0]
    unity /= np.sum(unity)
    for phase in range(1, rate):
        desired = np.sinc(cutoff * (locations + phase / rate))
        weights = np.linalg.lstsq(gram, desired, rcond=None)[0]
        taps[phase:-1:rate] = weights + (1 - np.sum(weights)) * unity
    expanded = upfirdn(taps, original.astype(dtype).ravel(), up=rate)
    output = _orient(expanded[rate * half:rate * (half + original.size)], original)
    return output if count == 1 else (output, taps[:, None])


def latcfilt(k, v_or_x, x=None, *initial, zi=None, dim=None, nargout=1):
    """Filter signals with an FIR lattice, all-pole or pole-zero lattice-ladder.

    Pass k and x for FIR or k, v and x for IIR, with ladder weights in
    ascending stage order. Specify zi and dim, or 'ic', zi, dim after x.
    nargout=2 adds the backward output and nargout=3 adds final states.

    Example: latcfilt([.5, .25], 1, [1, 0, 0, 0], nargout=3)
    """
    count = _outputs(nargout, 3)
    if isinstance(x, str) and x == "ic":
        initial, x = ("ic", *initial), None
    if initial:
        if len(initial) not in (2, 3) or initial[0] != "ic" or zi is not None or dim is not None:
            raise ValueError("Use 'ic', initial states and optional dimension")
        zi = initial[1]
        dim = initial[2] if len(initial) == 3 else None
    coefficients = _numeric(k, "Lattice coefficients")
    if _is_vector(coefficients):
        coefficients = coefficients.reshape(-1, 1)
    elif coefficients.ndim != 2 or x is not None:
        raise ValueError("Use a coefficient vector or an FIR matrix with one column per channel")
    fir = x is None
    data = _numeric(v_or_x if fir else x, "Input signal")
    weights = _vector([] if fir else v_or_x, "Ladder weights", allow_empty=True).ravel()
    fir = fir or not weights.size
    state = _numeric([] if zi is None else zi, "Initial states")
    if not all(np.isfinite(value).all() for value in (coefficients, data, weights, state)):
        raise ValueError("Lattice inputs must be finite")
    order = coefficients.shape[0]
    if weights.size > order + 1:
        raise ValueError("At most one ladder weight per stage, including stage zero")
    dtype = _arithmetic_dtype(_is_single(data), data, coefficients, weights, state)
    _, work, axis = _working_array(data, dim)
    work = work.reshape(work.shape + (1,) * max(0, axis + 1 - work.ndim))
    samples = np.moveaxis(work, axis, 0)
    sample_shape = samples.shape
    channels = int(np.prod(sample_shape[1:], dtype=np.intp))
    samples = samples.reshape(len(samples), channels).astype(dtype, copy=False)
    coefficients = coefficients.astype(dtype, copy=False)
    weights = weights.astype(dtype, copy=False)
    if coefficients.shape[1] not in (1, channels):
        raise ValueError("FIR coefficient columns must match the input channels")
    if state.size == 0:
        previous = np.zeros((order, channels), dtype=dtype)
    elif state.size == 1:
        previous = np.full((order, channels), state.item(), dtype=dtype)
    elif _is_vector(state) and state.size == order:
        previous = np.broadcast_to(state.reshape(-1, 1), (order, channels)).astype(dtype, copy=True)
    elif state.shape == (order, channels):
        previous = state.astype(dtype, copy=True)
    else:
        raise ValueError("Initial-state dimensions must match lattice stages and channels")
    f_out, g_out = np.empty_like(samples), np.empty_like(samples)
    stages = np.empty((order + 1, channels), dtype=dtype)
    for i, sample in enumerate(samples):
        f = sample
        if fir:
            stages[0] = sample
            for stage, reflection in enumerate(coefficients):
                g = previous[stage]
                stages[stage + 1] = g + reflection.conj() * f
                f = f + reflection * g
        else:
            for stage in range(order - 1, -1, -1):
                g, reflection = previous[stage], coefficients[stage]
                f = f - reflection * g
                stages[stage + 1] = g + reflection.conj() * f
            stages[0] = f
            f = weights @ stages[:len(weights)]
        f_out[i], g_out[i] = f, stages[-1]
        previous[:] = stages[:-1]

    def restore(values):
        return np.moveaxis(values.reshape(sample_shape), 0, axis).reshape(data.shape)

    result = restore(f_out), restore(g_out), previous
    return result[0] if count == 1 else result[:count]


def _real_coefficients(values, label):
    vector = _finite_vector(values, label)
    if np.iscomplexobj(vector):
        raise ValueError(f"{label} must be real")
    return vector.astype(_arithmetic_dtype(_is_single(vector), vector)).ravel()


def poly2lsf(a):
    """Convert stable real prediction polynomial coefficients to sorted LSFs.

    Example: poly2lsf([1, -.3, .2])
    """
    coeff = _real_coefficients(a, "Prediction coefficients")
    if coeff[0] == 0 or np.any(np.abs(np.roots(coeff)) >= 1):
        raise ValueError("Supply a stable prediction polynomial with nonzero leading coefficient")
    order = len(coeff) - 1
    expanded = np.r_[coeff / coeff[0], 0]
    symmetric, antisymmetric = expanded + expanded[::-1], expanded - expanded[::-1]
    if order % 2:
        antisymmetric = np.polydiv(antisymmetric, [1, 0, -1])[0]
    else:
        symmetric = np.polydiv(symmetric, [1, 1])[0]
        antisymmetric = np.polydiv(antisymmetric, [1, -1])[0]
    roots = np.concatenate((np.roots(symmetric), np.roots(antisymmetric)))
    return np.sort(np.angle(roots[roots.imag > 0])).astype(coeff.dtype)


def lsf2poly(lsf):
    """Recover a prediction polynomial from increasing LSFs in (0, pi).

    Example: lsf2poly([.7, 1.5, 2.5])
    """
    frequencies = _real_coefficients(lsf, "Line spectral frequencies")
    if np.any((frequencies <= 0) | (frequencies >= np.pi)) or np.any(np.diff(frequencies) <= 0):
        raise ValueError("Line spectral frequencies must be strictly increasing in (0, pi)")
    roots = np.exp(1j * frequencies)
    even, odd = roots[::2], roots[1::2]
    symmetric = np.atleast_1d(np.poly(np.r_[even, even.conj()])).real
    antisymmetric = np.atleast_1d(np.poly(np.r_[odd, odd.conj()])).real
    if len(roots) % 2:
        antisymmetric = np.convolve(antisymmetric, [1, 0, -1])
    else:
        symmetric = np.convolve(symmetric, [1, 1])
        antisymmetric = np.convolve(antisymmetric, [1, -1])
    return ((symmetric + antisymmetric)[:-1] / 2).astype(frequencies.dtype)


def residuez(b_or_r, a_or_p, k=None, *, nargout=None):
    """Expand a discrete transfer function or combine its residues, poles and direct terms.

    Pass (b, a) to obtain (r, p, k) or (r, p, k) to obtain (b, a).

    Example: r, p, k = residuez([1, .3], [1, -.6, .08])
    """
    from scipy.signal import invresz, residuez as expand

    if k is None:
        b, a = _digital_coefficients(b_or_r, a_or_p)
        outputs = expand(b, a)
    else:
        r = _vector(b_or_r, "Residues", allow_empty=True).ravel()
        p = _vector(a_or_p, "Poles", allow_empty=True).ravel()
        direct = _vector(k, "Direct terms", allow_empty=True).ravel()
        if r.size != p.size or not all(np.isfinite(part).all() for part in (r, p, direct)):
            raise ValueError("Supply equally many finite residues and poles and finite direct terms")
        outputs = invresz(r, p, direct)
    count = len(outputs) if nargout is None else _outputs(nargout, len(outputs))
    return outputs[0] if count == 1 else outputs[:count]


def sos2cell(sos, g=1):
    """Convert a second-order-section matrix to numerator/denominator pairs.

    Nonunit gain is included as the first numerator/denominator pair.

    Example: sos2cell([[1, .2, 0, 1, -.4, 0]], 3)
    """
    matrix = _sos_matrix(sos)
    gain = _gain(g)
    sections = tuple((row[:3], row[3:]) for row in matrix)
    return sections if gain == 1 else ((gain, 1), *sections)


def cell2sos(cll, *, nargout=1):
    """Convert second-order transfer-section pairs to a six-column SOS matrix.

    An optional leading pair gives scalar numerator and denominator gains.
    With nargout=2, the gain is returned separately.

    Example: cell2sos([[3, 1], [[1, .2, 0], [1, -.4, 0]]], nargout=2)
    """
    count = _outputs(nargout, 2)
    cells = list(cll)
    gain = 1
    if cells and len(cells[0]) == 2 and all(np.ndim(value) == 0 for value in cells[0]):
        numerator, denominator = map(_gain, cells.pop(0))
        if denominator == 0:
            raise ValueError("Gain denominator must be nonzero")
        gain = numerator / denominator
    rows = []
    for cell in cells:
        if len(cell) != 2:
            raise ValueError("Each section requires numerator and denominator coefficient vectors")
        numerator, denominator = cell
        b, a = _vector(numerator, "Numerator").ravel(), _vector(denominator, "Denominator").ravel()
        if max(len(b), len(a)) > 3:
            raise ValueError("Second-order sections allow at most three coefficients per vector")
        rows.append(np.r_[np.pad(b, (0, 3 - len(b))), np.pad(a, (0, 3 - len(a)))])
    matrix = _sos_matrix(rows)
    if count == 2:
        return matrix, gain
    if np.iscomplexobj(gain) and not np.iscomplexobj(matrix):
        matrix = matrix.astype(_arithmetic_dtype(_is_single(matrix), gain))
    matrix[0, :3] *= gain
    return matrix


def tf2zpk(b, a, *, nargout=3):
    """Return the zeros, poles and gain of a digital transfer function in z^-1.

    Shorter coefficient vectors are padded on the right to a common degree.

    Example: z, p, k = tf2zpk([1, .2], [1, -.5, .04])
    """
    count = _outputs(nargout, 3)
    numerator, denominator = _digital_coefficients(b, a)
    size = max(len(numerator), len(denominator))
    numerator = np.pad(numerator, (0, size - len(numerator)))
    denominator = np.pad(denominator, (0, size - len(denominator)))
    roots = np.roots(numerator)
    nonzero = np.flatnonzero(numerator)
    gain = numerator[nonzero[0]] / denominator[0] if nonzero.size else numerator[0]
    output = roots, np.roots(denominator), gain
    return output[0] if count == 1 else output[:count]
