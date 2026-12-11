"""Rational filter identification and lattice-ladder coefficient conversions."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _vector
from .signal_transforms import _real_signal


def _coefficient_vector(values, label, *, allow_empty=False):
    result = _vector(values, label, allow_empty=allow_empty).ravel()
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must be finite")
    return result.astype(np.result_type(result, np.float64), copy=False)


def _lagged(values, count):
    padded = np.pad(values, (count - 1, 0))
    return np.lib.stride_tricks.sliding_window_view(padded, count)[:, ::-1]


def prony(h, bord, aord):
    """Fit a rational discrete-time filter to an impulse response.

    Fit the denominator to the tail of the response, then recover numerator
    coefficients from the leading lags. Returns normalized (b, a).

    Example: b, a = prony([1, .5, .25, .125], 0, 1)
    """
    h = _coefficient_vector(h, "Impulse response")
    nb, na = _integer(bord, 0, "Numerator order"), _integer(aord, 0, "Denominator order")
    if len(h) <= max(nb, na):
        h = np.pad(h, (0, max(nb, na) + 1 - len(h)))
    lags = _lagged(h, na + 1)
    tail = lags[nb + 1:]
    factors = np.linalg.lstsq(tail[:, 1:], -tail[:, 0], rcond=None)[0] if na else []
    denominator = np.r_[1, factors]
    return lags[:nb + 1] @ denominator, denominator


def stmcb(y, *args):
    """Fit a transfer model by Steiglitz-McBride repeated prefiltered regression.

    Give a measured impulse response and numerator/denominator orders, or
    output and input vectors followed by those orders. Optional positional
    arguments set the iteration count and initial denominator.

    Example: b, a = stmcb([1, .5, .25, .125, .0625], 0, 1, 4)
    """
    from scipy.signal import lfilter

    output = _coefficient_vector(y, "System output")
    input_signal = None
    if args and np.ndim(args[0]) > 0:
        input_signal, *args = args
        input_signal = _coefficient_vector(input_signal, "System input")
        if len(input_signal) != len(output):
            raise ValueError("Input and output signals must have matching lengths")
    if not 2 <= len(args) <= 4:
        raise ValueError("Supply numerator and denominator orders and optional iteration settings")
    nb, na = _integer(args[0], 0, "Numerator order"), _integer(args[1], 0, "Denominator order")
    iterations = _integer(args[2], 1, "Iteration count") if len(args) >= 3 else 5
    if len(output) < nb + na + 1:
        raise ValueError("Supply enough observations for the requested model orders")
    impulse = input_signal is None
    if impulse:
        input_signal = np.zeros_like(output)
        input_signal[0] = 1
    if len(args) == 4:
        denominator = _coefficient_vector(args[3], "Initial denominator")
        if len(denominator) != na + 1 or denominator[0] == 0:
            raise ValueError("The initial denominator must have the requested order and nonzero leading coefficient")
        denominator = denominator / denominator[0]
    elif impulse:
        _, denominator = prony(output, nb, na)
    else:
        denominator = np.r_[1., np.zeros(na)]
    for _ in range(iterations):
        input_lags = _lagged(lfilter([1], denominator, input_signal), nb + 1)
        output_lags = _lagged(lfilter([1], denominator, output), na + 1)
        design = np.column_stack((input_lags, -output_lags[:, 1:]))
        estimate = np.linalg.lstsq(design, output_lags[:, 0], rcond=None)[0]
        numerator, denominator = estimate[:nb + 1], np.r_[1., estimate[nb + 1:]]
    return numerator, denominator


def _complex_lstsq(design, target, weights, complex_coefficients):
    weighted = design * weights[:, None]
    right = target * weights
    if not complex_coefficients:
        weighted = np.vstack((weighted.real, weighted.imag))
        right = np.r_[right.real, right.imag]
    scale = np.linalg.norm(weighted, axis=0)
    scale[scale == 0] = 1
    return np.linalg.lstsq(weighted / scale, right, rcond=None)[0] / scale


def _invfreq(h, w, args, analog, complex_coefficients):
    if args and isinstance(args[0], str) and args[0] == "complex":
        complex_coefficients, args = True, args[1:]
    if not 2 <= len(args) <= 5:
        raise ValueError("Supply numerator order, denominator order, and optional weights, iteration count and tolerance")
    response = _coefficient_vector(h, "Frequency response")
    frequencies = _real_signal(_vector(w, "Frequencies"), "Frequencies").ravel()
    if len(frequencies) != len(response):
        raise ValueError("The response and frequency vectors must have equal length")
    nb, na = _integer(args[0], 0, "Numerator order"), _integer(args[1], 0, "Denominator order")
    if (1 if complex_coefficients else 2) * len(response) < nb + na + 1:
        raise ValueError("Supply enough frequency samples for the requested orders")
    weights = np.ones(frequencies.size)
    if len(args) > 2 and np.size(args[2]):
        weights = _real_signal(_vector(args[2], "Weight"), "Weight").ravel()
        if weights.shape != frequencies.shape or np.any(weights < 0) or not np.any(weights):
            raise ValueError("Supply a nonnegative weight per frequency with at least one nonzero value")
        weights = np.sqrt(weights)
    iterations = _integer(args[3], 0, "Iteration count") if len(args) > 3 else 0
    tolerance = _real_scalar(args[4], "Tolerance") if len(args) > 4 else 1e-8
    if tolerance <= 0:
        raise ValueError("Tolerance must be positive")
    variable = 1j * frequencies if analog else np.exp(-1j * frequencies)
    num_powers = np.arange(nb, -1, -1) if analog else np.arange(nb + 1)
    den_powers = np.arange(na, -1, -1) if analog else np.arange(na + 1)
    numerator = variable[:, None]**num_powers
    denominator = variable[:, None]**den_powers
    design = np.column_stack((numerator, -response[:, None] * denominator[:, 1:]))
    right = response * denominator[:, 0]
    estimate = _complex_lstsq(design, right, weights, complex_coefficients)
    for _ in range(iterations):
        current = denominator @ np.r_[1., estimate[nb + 1:]]
        updated = _complex_lstsq(design, right, weights / np.maximum(abs(current), 1e-12), complex_coefficients)
        step = np.linalg.norm(updated - estimate)
        estimate = updated
        if step <= tolerance * max(1, np.linalg.norm(estimate)):
            break
    b, a = estimate[:nb + 1], np.r_[1., estimate[nb + 1:]]
    if iterations and na:
        roots = np.roots(a)
        if analog:
            roots = -np.maximum(abs(roots.real), 1e-10) + 1j * roots.imag
        else:
            outside = abs(roots) >= 1
            roots[outside] = (1 - 1e-10) / roots[outside].conj()
        a = np.poly(roots)
        if not complex_coefficients:
            a = a.real
        magnitude = denominator @ a
        b = _complex_lstsq(numerator, response * magnitude, weights / np.maximum(abs(magnitude), 1e-12), complex_coefficients)
    return b, a


def invfreqz(h, w, *args, complex_coefficients=False):
    """Fit a discrete transfer function to complex response samples at w.

    Frequencies are radians per sample. Give numerator and denominator
    orders, optional nonnegative weights, and an optional iteration count.

    Example: b, a = invfreqz([1, 1, 1], [0, .4, .8], 0, 0)
    """
    return _invfreq(h, w, args, False, complex_coefficients)


def invfreqs(h, w, *args, complex_coefficients=False):
    """Fit a continuous transfer function to frequency-domain response samples.

    Frequencies are angular frequencies. Arguments otherwise follow invfreqz.

    Example: b, a = invfreqs([1, .5-.5j, .2-.4j], [0, 1, 2], 0, 1)
    """
    return _invfreq(h, w, args, True, complex_coefficients)


def _lattice_polynomials(k):
    stages = [np.ones(1, dtype=k.dtype)]
    for reflection in k:
        previous = stages[-1]
        stages.append(np.r_[previous, 0] + reflection * np.r_[0, previous[::-1].conj()])
    return stages


def _ladder_basis(stages):
    matrix = np.zeros((len(stages), len(stages)), dtype=stages[-1].dtype)
    for column, coefficients in enumerate(stages):
        matrix[:column + 1, column] = coefficients[::-1].conj()
    return matrix


def _reflection_coefficients(poly):
    if poly[0] == 0:
        raise ValueError("Initial polynomial coefficient must be nonzero")
    monic = poly / poly[0]
    result = np.empty(len(poly) - 1, dtype=poly.dtype)
    for index in range(len(result), 0, -1):
        k = monic[-1]
        result[index - 1] = k
        if index > 1:
            if abs(k) == 1:
                raise ValueError("Unit-modulus reflection coefficient makes the step-down recursion singular")
            monic = (monic[:-1] - k * monic[:0:-1].conj()) / (1 - abs(k)**2)
    return result


def tf2latc(b, a=None, *, return_ladder=False):
    """Convert normalized FIR or IIR transfer coefficients to lattice coefficients.

    Use 'min' or 'max' in place of a for the FIR phase convention. With
    an IIR denominator, return_ladder adds ladder coefficients as a column.

    Example: k, v = tf2latc([1, .1], [1, -.2], return_ladder=True)
    """
    from scipy.linalg import solve_triangular

    numerator = _coefficient_vector(b, "Numerator")
    if a is None or isinstance(a, str):
        if a not in (None, "min", "max") or return_ladder:
            raise ValueError("Select 'min' or 'max' for FIR, or supply an IIR denominator for ladder output")
        if a == "max":
            numerator = numerator[::-1].conj()
        return _reflection_coefficients(numerator)[:, None]
    denominator = _coefficient_vector(a, "Denominator")
    length = max(len(numerator), len(denominator))
    padded = np.pad(denominator, (0, length - len(denominator)))
    k = _reflection_coefficients(padded)
    if not return_ladder:
        return k[:, None]
    numerator = np.pad(numerator / denominator[0], (0, length - len(numerator)))
    v = solve_triangular(_ladder_basis(_lattice_polynomials(k)), numerator)
    return k[:, None], v[:, None]


def latc2tf(k, v="min"):
    """Reconstruct FIR or rational transfer coefficients from lattice stages.

    Choose FIR phase type 'min', 'max', or 'fir', or IIR 'allpole' or
    'allpass'. A coefficient vector v reconstructs a lattice-ladder IIR.

    Example: b, a = latc2tf(*tf2latc([1, .1], [1, -.2], return_ladder=True))
    """
    coefficients = _coefficient_vector(k, "Lattice coefficients", allow_empty=True)
    stages = _lattice_polynomials(coefficients)
    denominator = stages[-1]
    if isinstance(v, str):
        if v in ("min", "fir"):
            return denominator
        if v == "max":
            return denominator[::-1].conj().copy()
        if v == "allpole":
            return np.ones(1, dtype=denominator.dtype), denominator
        if v == "allpass":
            return denominator[::-1].conj().copy(), denominator
        raise ValueError("Choose 'min', 'max', 'fir', 'allpole' or 'allpass'")
    ladder = _coefficient_vector(v, "Ladder coefficients")
    if len(ladder) != len(stages):
        raise ValueError("There must be one more ladder coefficient than lattice coefficients")
    return _ladder_basis(stages) @ ladder, denominator
