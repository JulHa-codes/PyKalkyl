"""Second-order section conversions and digital filter properties."""

import numpy as np

from .signal import _arithmetic_dtype, _is_single, _numeric, _vector
from .signal_iir import _positive


def _sos_matrix(sos):
    sections = _numeric(sos, "Second-order sections")
    if sections.ndim == 1:
        sections = sections.reshape(1, -1)
    if (sections.ndim != 2 or not sections.shape[0] or sections.shape[1] != 6
            or not np.isfinite(sections).all() or np.any(sections[:, 3] == 0)):
        raise ValueError("Each section needs six finite coefficients and a nonzero a0")
    dtype = _arithmetic_dtype(_is_single(sections), sections)
    sections = sections.astype(dtype, copy=False)
    return sections / sections[:, 3:4]


def _gain(g):
    value = _numeric(g, "Gain")
    if value.ndim != 0 or not np.isfinite(value):
        raise ValueError("Gain must be a finite scalar")
    return value.item()


def _cascaded_roots(zeros, poles, gain, order, return_gain):
    from scipy.signal import zpk2sos

    if order not in ("up", "down"):
        raise ValueError("Section order must be 'up' or 'down'")
    if not isinstance(return_gain, (bool, np.bool_)):
        raise ValueError("return_gain must be logical")
    if np.iscomplexobj(gain):
        raise ValueError("Second-order section design requires a real gain")
    sections = zpk2sos(zeros, poles, 1, pairing="keep_odd")
    if order == "down":
        sections = sections[::-1].copy()
    if return_gain:
        return sections, gain
    sections[0, :3] *= gain
    return sections


def zp2sos(z, p, k, order="up", *, return_gain=False):
    """Convert conjugate-paired roots and real gain to digital biquad sections.

    Each row is [b0, b1, b2, a0, a1, a2]. The pairing balances unequal
    degrees with roots at zero. Choose 'down' to reverse the section order.
    Set return_gain=True to return overall gain separately.

    Example: sections = zp2sos([-1, -1], [0.2, 0.5], 0.1)
    """
    zeros = _vector(z, "Zeros", allow_empty=True).ravel()
    poles = _vector(p, "Poles", allow_empty=True).ravel()
    if not np.isfinite(zeros).all() or not np.isfinite(poles).all():
        raise ValueError("Zeros and poles must be finite")
    return _cascaded_roots(zeros, poles, _gain(k), order, return_gain)


def _trim_trailing(values):
    trimmed = np.trim_zeros(values, "b")
    return trimmed if trimmed.size else values[:1]


def _digital_coefficients(b, a, *, allow_sos=False):
    if a is None and allow_sos:
        return sos2tf(b)
    numerator = _vector(b, "Numerator").ravel()
    denominator = _vector(a, "Denominator").ravel()
    if not np.isfinite(numerator).all() or not np.isfinite(denominator).all() or denominator[0] == 0:
        raise ValueError("Coefficients must be finite with a nonzero a0")
    return numerator, denominator


def tf2sos(b, a, order="up", *, return_gain=False):
    """Convert real numerator and denominator coefficients into digital sections.

    The representation preserves leading numerator zeros as integer sample
    delays. Use return_gain=True for an additional scalar gain.

    Example: sections = tf2sos([1, 2, 1], [1, -0.5, 0.1])
    """
    numerator, denominator = _digital_coefficients(b, a)
    if np.iscomplexobj(numerator) or np.iscomplexobj(denominator):
        raise ValueError("Section design requires real coefficients")
    numerator = _trim_trailing(numerator)
    denominator = _trim_trailing(denominator)
    effective = np.trim_zeros(numerator, "f")
    delay = numerator.size - effective.size if effective.size else 0
    if not effective.size:
        effective = np.zeros(1)
    degree = max(effective.size, denominator.size)
    zeros = np.roots(np.pad(effective, (0, degree - effective.size)))
    poles = np.roots(np.pad(denominator, (0, degree - denominator.size)))
    gain = float(effective[0]) / float(denominator[0])
    sections, separate_gain = _cascaded_roots(zeros, poles, gain, order, True)
    if not isinstance(return_gain, (bool, np.bool_)):
        raise ValueError("return_gain must be logical")
    if delay:
        delays = np.tile([0., 0., 1., 1., 0., 0.], (delay // 2 + delay % 2, 1))
        if delay % 2:
            delays[-1, :3] = [0, 1, 0]
        sections = np.vstack((sections, delays))
    if return_gain:
        return sections, separate_gain
    sections[0, :3] *= separate_gain
    return sections


def sos2tf(sos, g=1):
    """Convolve the numerator and denominator of each normalized digital section.

    Omit trailing zero coefficients. An optional overall gain scales the result.

    Example: b, a = sos2tf([[1, 1, 0, 1, -0.5, 0]])
    """
    sections = _sos_matrix(sos)
    numerator = np.array([_gain(g)])
    denominator = np.ones(1)
    for row in sections:
        numerator = np.convolve(numerator, _trim_trailing(row[:3]))
        denominator = np.convolve(denominator, _trim_trailing(row[3:]))
    return _trim_trailing(numerator), _trim_trailing(denominator)


def sos2zp(sos, g=1):
    """Convert digital second-order sections to zero and pole columns and gain.

    Remove common trailing zero padding in each section. Preserve poles at
    zero that encode a sample delay. An optional scalar g scales the gain.

    Example: z, p, k = sos2zp([[1, 1, 0, 1, -0.5, 0]], 2)
    """
    zeros, poles = [], []
    gain = _gain(g)
    for row in _sos_matrix(sos):
        numerator, denominator = row[:3], row[3:]
        length = max(_trim_trailing(numerator).size, _trim_trailing(denominator).size)
        numerator = np.trim_zeros(numerator[:length], "f")
        poles.extend(np.roots(denominator[:length]))
        if numerator.size:
            zeros.extend(np.roots(numerator))
            gain *= numerator[0]
        else:
            gain = 0
    return np.asarray(zeros).reshape(-1, 1), np.asarray(poles).reshape(-1, 1), gain


def filtic(b, a, y, x=None):
    """Compute the direct-form II transposed filter delay state from past samples.

    Histories start with the most recent output y and input x. Missing
    samples and the optional input history are treated as zero.

    Example: zi = filtic([1, 0.5], [1, -0.2], [4], [3])
    """
    from scipy.signal import lfiltic

    numerator, denominator = _digital_coefficients(b, a)
    outputs = _vector(y, "Output history", allow_empty=True).ravel()
    inputs = None if x is None else _vector(x, "Input history", allow_empty=True).ravel()
    return lfiltic(numerator, denominator, outputs, inputs).reshape(-1, 1)


def filtord(b, a=None):
    """Return the order of a digital filter in coefficient or section form.

    For two vectors, take the greater effective numerator or denominator
    degree. For a single section matrix, add the orders of its sections.

    Example: filtord([1, 2, 1], [1, -0.5])
    """
    if a is None:
        return sum(max(_trim_trailing(row[:3]).size, _trim_trailing(row[3:]).size) - 1
                   for row in _sos_matrix(b))
    numerator, denominator = _digital_coefficients(b, a)
    return max(_trim_trailing(numerator).size, _trim_trailing(denominator).size) - 1


def _phase_coefficients(b, a, tol):
    numerator, denominator = _digital_coefficients(b, a, allow_sos=True)
    if tol is None:
        single = _is_single(numerator) and _is_single(denominator)
        tol = np.finfo(np.float32 if single else np.float64).eps ** (2 / 3)
    else:
        tol = _positive(tol, "Tolerance")
    return _trim_trailing(numerator), _trim_trailing(denominator), tol


def islinphase(b, a=None, tol=None):
    """Test whether a digital FIR has linear phase.

    Supply b and a or a section matrix. Compare the nonzero support to
    its conjugate reversal, allowing a constant phase and pure delay.

    Example: islinphase([1, 2, 1], 1)
    """
    numerator, denominator, tolerance = _phase_coefficients(b, a, tol)
    if denominator.size != 1:
        return False
    support = np.trim_zeros(numerator, "f")
    if not support.size:
        return True
    support = support / np.max(np.abs(support))
    endpoint = support[0] / np.conj(support[-1])
    phase = endpoint / abs(endpoint)
    return bool(np.allclose(support, phase * np.conj(support[::-1]), rtol=0, atol=tolerance))


def isminphase(b, a=None, tol=None):
    """Test for a digital filter with no delay and roots within the unit circle.

    Accepts coefficient vectors or a section matrix. Roots on the circle
    are included within the specified tolerance.

    Example: isminphase([1, -0.5], 1)
    """
    numerator, denominator, tolerance = _phase_coefficients(b, a, tol)
    radius = 1 + tolerance
    return bool(numerator[0] != 0 and np.all(np.abs(np.roots(numerator)) <= radius)
                and np.all(np.abs(np.roots(denominator)) <= radius))


def ismaxphase(b, a=None, tol=None):
    """Test whether a stable digital filter has zeros on or outside the unit circle.

    Supply coefficient vectors or a section matrix. The root test uses
    the specified tolerance and permits a leading sample delay.

    Example: ismaxphase([1, -2], 1)
    """
    numerator, denominator, tolerance = _phase_coefficients(b, a, tol)
    return bool(np.any(numerator) and np.all(np.abs(np.roots(numerator)) >= 1 - tolerance)
                and np.all(np.abs(np.roots(denominator)) <= 1 + tolerance))


def isallpass(b, a=None, tol=None):
    """Test for unit magnitude using the coefficient autocorrelation identity.

    Supply numerator and denominator vectors or a section matrix.
    Accepts real or complex coefficients and includes integer delays.

    Example: isallpass([-0.5, 1], [1, -0.5])
    """
    numerator, denominator, tolerance = _phase_coefficients(b, a, tol)
    length = max(numerator.size, denominator.size)
    scale = np.max(np.abs(denominator))
    left = np.pad(numerator / scale, (0, length - numerator.size))
    right = np.pad(denominator / scale, (0, length - denominator.size))
    return bool(np.allclose(np.correlate(left, left, "full"), np.correlate(right, right, "full"),
                            atol=tolerance, rtol=tolerance))
