"""Prediction filter representations and digital/analog filter analysis."""

from warnings import catch_warnings, filterwarnings

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _signal_channels, _vector
from .signal_ar import levinson
from .signal_matrix_transforms import _real_values


def _outputs(nargout, maximum):
    count = _integer(nargout, 1, "Output count")
    if count > maximum:
        raise ValueError(f"Request up to {maximum} outputs")
    return count


def _coefficients(values, label):
    data = _vector(values, label).ravel()
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must be finite")
    return data.astype(np.result_type(data, np.float64), copy=False)


def _trimmed(values, label):
    data = np.trim_zeros(_coefficients(values, label), "b")
    return data if data.size else np.array([0.])


def eqtflength(num, den, *, nargout=2):
    """Trim trailing zeros and pad the shorter transfer function coefficient vector.

    Use nargout=4 to obtain both orders before padding.

    Example: eqtflength([1, 2, 0], [1, .5, .25, 0], nargout=4)
    """
    count = _outputs(nargout, 4)
    b, a = _trimmed(num, "Numerator"), _trimmed(den, "Denominator")
    n, m = len(b) - 1, len(a) - 1
    length = max(len(b), len(a))
    result = (np.pad(b, (0, length - len(b))), np.pad(a, (0, length - len(a))), n, m)
    return result[0] if count == 1 else result[:count]


def _realization(numerator, denominator):
    from scipy.linalg import companion

    b, a = eqtflength(numerator, denominator)
    b, a = b / a[0], a / a[0]
    if len(a) == 1:
        return np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), b.reshape(1, 1)
    return (companion(a), np.eye(len(a) - 1, 1),
            (b[1:] - b[0] * a[1:])[None, :], b[:1].reshape(1, 1))


def filternorm(b, a, pnorm=2, tol=1e-8):
    """Compute the L2 or approximate peak-frequency norm of a stable digital filter.

    L2 uses an exact state-space energy calculation for IIR coefficients.

    Example: filternorm([1, 1], [1])
    """
    from scipy.linalg import solve_discrete_lyapunov
    from scipy.optimize import minimize_scalar
    from scipy.signal import freqz

    numerator, denominator = _trimmed(b, "Numerator"), _trimmed(a, "Denominator")
    if denominator[0] == 0 or np.any(abs(np.roots(denominator)) >= 1):
        raise ValueError("Supply a stable denominator with nonzero leading coefficient")
    tolerance = _real_scalar(tol, "Tolerance")
    if tolerance <= 0:
        raise ValueError("Tolerance must be positive")
    if pnorm == 2:
        if len(denominator) == 1:
            return np.linalg.norm(numerator / denominator[0])
        state, input_vector, output, direct = _realization(numerator, denominator)
        gramian = solve_discrete_lyapunov(state, input_vector @ input_vector.T)
        energy = (output @ gramian @ output.conj().T + abs(direct)**2).item().real
        return np.sqrt(max(0, energy))
    if pnorm != np.inf:
        raise ValueError("Choose norm 2 or Inf")
    bins = max(2048, 32 * max(len(numerator), len(denominator)))
    frequencies, response = freqz(numerator, denominator, worN=bins, whole=True)
    values = abs(response)
    if np.ptp(values) <= np.finfo(float).eps * max(1, values.max()):
        return values.max()
    peaks = np.flatnonzero((values >= np.roll(values, 1)) & (values > np.roll(values, -1)))
    step = 2 * np.pi / bins

    def magnitude(w):
        return abs(freqz(numerator, denominator, worN=[w])[1][0])

    maximum = values.max()
    for index in peaks:
        frequency = frequencies[index]
        optimum = minimize_scalar(lambda w: -magnitude(w), bounds=(frequency - step, frequency + step),
                                  method="bounded", options={"xatol": tolerance})
        maximum = max(maximum, -optimum.fun)
    return maximum


def freqs(b, a, w, *, nargout=1):
    """Evaluate an analog transfer function at explicit angular frequencies in rad/s.

    Request nargout=2 with a scalar point count to generate a frequency grid.
    Passing a vector evaluates and also returns that explicit grid.

    Example: freqs([1], [1, 1], [0, 1, 10])
    """
    from scipy.signal import freqs as evaluate

    count = _outputs(nargout, 2)
    numerator, denominator = _coefficients(b, "Numerator"), _coefficients(a, "Denominator")
    if not np.any(denominator):
        raise ValueError("Supply a nonzero denominator")
    if count == 2 and np.ndim(w) == 0:
        frequency, response = evaluate(numerator, denominator, worN=_integer(w, 1, "Frequency point count"))
        return response, frequency
    frequencies = _real_values(w)
    if not np.all(np.isfinite(frequencies)):
        raise ValueError("Supply finite frequencies")
    with np.errstate(divide="ignore", invalid="ignore"):
        response = np.polyval(numerator, 1j * frequencies) / np.polyval(denominator, 1j * frequencies)
    return response if count == 1 else (response, frequencies)


def gaussdesign(bt, span=3, sps=2):
    """Design symmetric unit-DC-gain Gaussian pulse shaping FIR coefficients.

    Example: gaussdesign(.3, 4, 8)
    """
    bandwidth = _real_scalar(bt, "Bandwidth-symbol time product")
    symbols = _integer(span, 1, "Span")
    rate = _integer(sps, 1, "Samples per symbol")
    order = symbols * rate
    if bandwidth <= 0 or order % 2:
        raise ValueError("Supply positive bandwidth and an even span times samples per symbol")
    t = (np.arange(order + 1) - order / 2) / rate
    scale = 2 * np.pi / np.sqrt(np.log(2))
    with np.errstate(over="ignore"):
        result = np.exp(-.5 * (t * bandwidth * scale)**2)
    return result / result.sum()


def polyscale(a, alpha):
    """Multiply each root by alpha while retaining the leading coefficient.

    Example: polyscale([1, -5, 6], 2)
    """
    data = _coefficients(a, "Polynomial")
    factor = _real_scalar(alpha, "Scale")
    return data * factor**np.arange(len(data))


def polystab(a):
    """Reflect roots outside the unit disk to their reciprocal conjugates.

    Example: polystab([1, -3.5, 1.5])
    """
    from numpy.polynomial.polynomial import polyfromroots

    data = _coefficients(a, "Polynomial")
    first = np.flatnonzero(data)
    if not first.size:
        return data
    offset = first[0]
    roots = np.roots(data[offset:])
    outside = abs(roots) > 1
    if not np.any(outside):
        return data
    roots[outside] = 1 / roots[outside].conj()
    result = data[offset] * polyfromroots(roots)[::-1]
    return np.pad(result.real if not np.iscomplexobj(data) else result, (offset, 0))


def ac2poly(r, *, nargout=1):
    """Convert input autocorrelation columns to prediction polynomials and optional errors.

    Example: ac2poly([1, .4, .16], nargout=2)
    """
    return levinson(r, nargout=_outputs(nargout, 2))


def ac2rc(r, *, nargout=1):
    """Convert autocorrelation to reflection coefficients and optionally zero lag.

    Example: ac2rc([1, .4, .16], nargout=2)
    """
    _, values = _signal_channels(r)
    _, _, k = levinson(r, nargout=3)
    count = _outputs(nargout, 2)
    if k.shape[1] == 1:
        k = k[:, 0]
    lag0 = values[0, 0].real if values.shape[1] == 1 else values[0:1].real
    return k if count == 1 else (k, lag0)


def schurrc(r, *, nargout=1):
    """Return autocorrelation reflection coefficients and optional prediction error.

    Example: schurrc([1, .4, .16], nargout=2)
    """
    _, error, k = levinson(_coefficients(r, "Correlation"), nargout=3)
    return k[:, 0] if _outputs(nargout, 2) == 1 else (k[:, 0], error)


def _lattice(values):
    if np.size(values) == 0:
        return np.empty(0)
    k = _coefficients(values, "Reflection coefficients")
    if np.any(abs(k) >= 1):
        raise ValueError("The magnitude of each reflection coefficient must be less than one")
    return k


def _step_up(polynomial, reflection):
    return np.r_[1, polynomial[1:] + reflection * polynomial[:0:-1].conj(), reflection]


def rc2poly(k, r0=None, *, nargout=1):
    """Convert lattice reflection coefficients to a prediction polynomial and optional final error.

    Example: rc2poly([-.4, .1], 1, nargout=2)
    """
    reflections = _lattice(k)
    coefficients = np.array([1.])
    for reflection in reflections:
        coefficients = _step_up(coefficients, reflection)
    if _outputs(nargout, 2) == 1:
        return coefficients
    variance = _real_scalar(r0, "Zero-lag autocorrelation")
    if variance < 0:
        raise ValueError("Zero-lag autocorrelation must be nonnegative")
    return coefficients, variance * np.prod(1 - abs(reflections)**2)


def poly2rc(a, eFinal=None, *, nargout=1):
    """Recover stable lattice reflection coefficients and optionally zero-lag correlation.

    Example: poly2rc([1, -.4], .84, nargout=2)
    """
    coefficients = _coefficients(a, "Prediction polynomial")
    if coefficients[0] == 0:
        raise ValueError("The prediction polynomial needs a nonzero leading coefficient")
    coefficients = coefficients / coefficients[0]
    reflections = np.empty(len(coefficients) - 1, dtype=coefficients.dtype)
    for last in range(len(reflections), 0, -1):
        k = coefficients[last]
        if abs(k) >= 1:
            raise ValueError("The prediction polynomial must be strictly stable")
        reflections[last - 1] = k
        middle = (coefficients[1:last] - k * coefficients[last - 1:0:-1].conj()) / (1 - abs(k)**2)
        coefficients = np.r_[1, middle]
    if _outputs(nargout, 2) == 1:
        return reflections
    error = _real_scalar(eFinal, "Final error power")
    if error < 0:
        raise ValueError("Final error power must be nonnegative")
    return reflections, error / np.prod(1 - abs(reflections)**2)


def rc2ac(k, r0):
    """Reconstruct a column of autocorrelation lags from stable lattice parameters.

    Example: rc2ac([-.4, .1], 1)
    """
    reflections = _lattice(k)
    power = _real_scalar(r0, "Zero-lag autocorrelation")
    if power < 0:
        raise ValueError("Zero-lag autocorrelation must be nonnegative")
    correlation = np.empty(len(reflections) + 1, dtype=reflections.dtype)
    correlation[0] = power
    coefficients = np.array([1.])
    for index, reflection in enumerate(reflections, 1):
        correlation[index] = -reflection * power - coefficients[1:] @ correlation[index - 1:0:-1]
        coefficients = _step_up(coefficients, reflection)
        power *= 1 - abs(reflection)**2
    return correlation[:, None]


def rlevinson(a, eFinal):
    """Recover the autocorrelation column from a stable prediction polynomial and final error.

    Example: rlevinson([1, -.4], .84)
    """
    reflections, r0 = poly2rc(a, eFinal, nargout=2)
    return rc2ac(reflections, r0)


def poly2ac(a, eFinal):
    """Convert prediction filter polynomial and final error power to autocorrelation.

    Example: poly2ac([1, -.4], .84)
    """
    return rlevinson(a, eFinal)


def rc2lar(k):
    """Convert real reflection coefficients to log area ratios.

    Example: rc2lar([-.4, .1])
    """
    data = _real_values(k)
    if np.any(abs(data) > 1):
        raise ValueError("Reflection coefficients must lie in [-1, 1]")
    with np.errstate(divide="ignore"):
        return 2 * np.arctanh(data)


def lar2rc(g):
    """Convert log area ratios to reflection coefficients.

    Example: lar2rc([-.5, .4])
    """
    return np.tanh(_real_values(g) / 2)


def rc2is(k):
    """Convert real reflection coefficients to normalized inverse-sine parameters.

    Example: rc2is([-.4, .1])
    """
    data = _real_values(k)
    if np.any(abs(data) > 1):
        raise ValueError("Reflection coefficients must lie in [-1, 1]")
    return np.arcsin(data) * (2 / np.pi)


def is2rc(isin):
    """Convert normalized inverse-sine parameters to reflection coefficients.

    Example: is2rc([-.5, 0, .5])
    """
    return np.sin(_real_values(isin) * (np.pi / 2))


def ss2sos(A, B, C, D, iu=1, *, nargout=1):
    """Convert a real, single-output digital realization to second-order sections.

    Select the 1-based input channel and request nargout=2 to separate the gain.

    Example: ss2sos([[.5]], [[1]], [[1]], [[0]], nargout=2)
    """
    from scipy.signal import BadCoefficients, ss2zpk, zpk2sos

    matrices = [np.atleast_2d(_real_values(x)) for x in (A, B, C, D)]
    if matrices[2].shape[0] != 1 or not all(np.all(np.isfinite(x)) for x in matrices):
        raise ValueError("Supply finite matrices with a single output")
    channel = _integer(iu, 1, "Input index") - 1
    if channel >= matrices[1].shape[1]:
        raise ValueError("Input index exceeds the number of inputs")
    with catch_warnings():
        filterwarnings("ignore", category=BadCoefficients)
        zeros, poles, gain = ss2zpk(*matrices, input=channel)
    # A strictly proper realization has leading zero numerator coefficients.
    # Include those digital delays explicitly because ZPK omits them.
    sections = zpk2sos(zeros if gain != 0 else [], poles, 1, pairing="minimal")
    result = np.zeros_like(sections)
    for index, section in enumerate(sections):
        first = np.flatnonzero(section[3:])[0]
        result[index, :3-first] = section[first:3]
        result[index, 3:6-first] = section[3+first:]
    sections = result
    if _outputs(nargout, 2) == 2:
        return sections, gain
    sections[0, :3] *= gain
    return sections


def sos2ss(sos, g=1):
    """Convert digital second-order sections and an optional gain to (A, B, C, D).

    Coefficients use descending powers of z, including leading numerator zeros.

    Example: sos2ss([[0, 1, 0, 1, -.5, 0]], 2)
    """
    sections = np.asarray(sos)
    if (sections.ndim != 2 or sections.shape[1] != 6 or not len(sections)
            or sections.dtype.kind not in "iuf" or not np.all(np.isfinite(sections))
            or np.any(sections[:, 3] == 0)):
        raise ValueError("Supply real sections with six coefficients and nonzero leading denominators")
    gain = _real_scalar(g, "Gain")
    numerator, denominator = np.array([gain]), np.ones(1)
    for row in sections:
        numerator = np.convolve(numerator, row[:3])
        denominator = np.convolve(denominator, row[3:])
    return _realization(numerator, denominator)
