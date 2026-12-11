"""IIR order selection, analog prototypes and frequency substitutions."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _vector


def _positive(value, label):
    number = _real_scalar(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def _order_edges(value, label, analog):
    edges = _vector(value, label).ravel()
    if (edges.size not in (1, 2) or np.iscomplexobj(edges) or not np.isfinite(edges).all()
            or np.any(edges <= 0) or (not analog and np.any(edges >= 1))
            or (edges.size == 2 and edges[0] >= edges[1])):
        raise ValueError(f"{label} must contain one valid frequency or two increasing valid frequencies")
    return edges.astype(float, copy=False)


def _select_order(design, Wp, Ws, Rp, Rs, domain):
    if not (domain is None or isinstance(domain, str) and domain == "s"):
        raise ValueError("Use 's' for analog filter design")
    analog = domain == "s"
    passband = _order_edges(Wp, "Passband edges", analog)
    stopband = _order_edges(Ws, "Stopband edges", analog)
    if passband.size != stopband.size:
        raise ValueError("Passband and stopband must use the same number of edges")
    if passband.size == 1:
        if passband.item() == stopband.item():
            raise ValueError("Passband and stopband edges must differ")
    elif not (stopband[0] < passband[0] < passband[1] < stopband[1]
              or passband[0] < stopband[0] < stopband[1] < passband[1]):
        raise ValueError("For two-edge designs one frequency interval must strictly contain the other")

    ripple = _positive(Rp, "Passband ripple")
    attenuation = _positive(Rs, "Stopband attenuation")
    if ripple >= attenuation:
        raise ValueError("Stopband attenuation must be larger than passband ripple")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            order, cutoff = design(passband, stopband, ripple, attenuation, analog=analog)
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("The filter specifications exceed the numerical range") from error
    return int(order), cutoff


def buttord(Wp, Ws, Rp, Rs, domain=None):
    """Find the minimum Butterworth order and design cutoff.

    Use digital edges between zero and one as fractions of Nyquist, or
    domain='s' for finite positive analog edges in radians per second.
    Wp and Ws are scalars for lowpass or highpass or pairs for band designs.
    Rp and Rs are passband loss and stopband attenuation in dB.

    Example: buttord(0.2, 0.3, 1, 40)
    """
    from scipy.signal import buttord as select

    return _select_order(select, Wp, Ws, Rp, Rs, domain)


def cheb1ord(Wp, Ws, Rp, Rs, domain=None):
    """Find the minimum Chebyshev Type I order and design passband edges.

    Supply one or two edges as fractions of Nyquist, or use domain='s'
    for finite positive analog frequencies in radians per second.
    Rp and Rs are passband ripple and stopband attenuation in dB.

    Example: cheb1ord(0.2, 0.3, 1, 40)
    """
    from scipy.signal import cheb1ord as select

    return _select_order(select, Wp, Ws, Rp, Rs, domain)


def cheb2ord(Wp, Ws, Rp, Rs, domain=None):
    """Find the minimum Chebyshev Type II order and design stopband edges.

    Supply one or two edges as fractions of Nyquist, or use domain='s'
    for finite positive analog frequencies in radians per second.
    Rp and Rs are passband loss and stopband attenuation in dB.

    Example: cheb2ord(0.2, 0.3, 1, 40)
    """
    from scipy.signal import cheb2ord as select

    return _select_order(select, Wp, Ws, Rp, Rs, domain)


def ellipord(Wp, Ws, Rp, Rs, domain=None):
    """Find the minimum elliptic filter order and design cutoff.

    Supply one or two edges as fractions of Nyquist, or use domain='s'
    for finite positive analog frequencies in radians per second.
    Rp and Rs are passband ripple and stopband attenuation in dB.

    Example: ellipord(0.2, 0.3, 1, 40)
    """
    from scipy.signal import ellipord as select

    return _select_order(select, Wp, Ws, Rp, Rs, domain)


def _prototype_order(n, maximum=500):
    order = _integer(n, 1, "Filter order")
    if order > maximum:
        raise ValueError(f"Filter order must be at most {maximum}")
    return order


def _columns(response):
    zeros, poles, gain = response
    return zeros.reshape(-1, 1), poles.reshape(-1, 1), gain


def buttap(n):
    """Return the Butterworth lowpass prototype as (zeros, poles, gain).

    The analog cutoff is 1 rad/s. Roots are column vectors with no finite zeros.

    Example: buttap(4)
    """
    from scipy.signal import buttap as prototype

    return _columns(prototype(_prototype_order(n)))


def cheb1ap(n, Rp):
    """Return the analog Chebyshev Type I prototype as (zeros, poles, gain).

    The passband edge is 1 rad/s and Rp is the positive passband ripple in dB.

    Example: cheb1ap(4, 1)
    """
    from scipy.signal import cheb1ap as prototype

    return _columns(prototype(_prototype_order(n), _positive(Rp, "Passband ripple")))


def cheb2ap(n, Rs):
    """Return the analog Chebyshev Type II prototype as (zeros, poles, gain).

    The stopband edge is 1 rad/s and Rs is the positive stopband attenuation in dB.

    Example: cheb2ap(4, 40)
    """
    from scipy.signal import cheb2ap as prototype

    return _columns(prototype(_prototype_order(n), _positive(Rs, "Stopband attenuation")))


def ellipap(n, Rp, Rs):
    """Return the analog elliptic lowpass prototype as (zeros, poles, gain).

    The passband edge is 1 rad/s. Specify ripple Rp and attenuation Rs in dB.

    Example: ellipap(4, 1, 40)
    """
    from scipy.signal import ellipap as prototype

    ripple, attenuation = _positive(Rp, "Passband ripple"), _positive(Rs, "Stopband attenuation")
    if attenuation <= ripple:
        raise ValueError("Stopband attenuation must be larger than passband ripple")
    return _columns(prototype(_prototype_order(n), ripple, attenuation))


def besselap(n):
    """Return a phase-normalized analog Bessel prototype as (zeros, poles, gain).

    The filter order is at most 25. Roots are returned as columns.

    Example: besselap(4)
    """
    from scipy.signal import besselap as prototype

    return _columns(prototype(_prototype_order(n, 25), norm="phase"))


def besself(n, Wo, *, output="ba"):
    """Design a phase-normalized analog Bessel lowpass at Wo radians per second.

    Return transfer-function coefficients by default. Use output='zpk' for
    three zero-pole-gain results or output='ss' for four state-space matrices.

    Example: b, a = besself(4, 100)
    """
    from scipy.signal import bessel, tf2ss

    if output not in ("ba", "zpk", "ss"):
        raise ValueError("Output must be 'ba', 'zpk', or 'ss'")
    order = _prototype_order(n, 25)
    cutoff = _positive(Wo, "Cutoff")
    if output == "zpk":
        return _columns(bessel(order, cutoff, analog=True, output="zpk", norm="phase"))
    coefficients = bessel(order, cutoff, analog=True, output="ba", norm="phase")
    return tf2ss(*coefficients) if output == "ss" else coefficients


def _analog_coefficients(b, a):
    numerator, denominator = _vector(b, "Numerator").ravel(), _vector(a, "Denominator").ravel()
    if not np.isfinite(numerator).all() or not np.isfinite(denominator).all() or not np.any(denominator):
        raise ValueError("Filter coefficients must be finite with a nonzero denominator")
    numerator = np.trim_zeros(numerator, "f")
    denominator = np.trim_zeros(denominator, "f")
    return numerator if numerator.size else np.zeros(1), denominator


def _polynomial_roots(b, a):
    numerator, denominator = _analog_coefficients(b, a)
    return np.roots(numerator), np.roots(denominator), numerator[0] / denominator[0]


def _sample_rate(fs, fp):
    rate = _positive(fs, "Sample rate")
    if fp is None:
        return rate
    match = _real_scalar(fp, "Match frequency")
    if not 0 <= match < rate / 2:
        raise ValueError("Match frequency must be at least zero and below Nyquist")
    if match == 0:
        return rate
    return np.pi * match / np.tan(np.pi * match / rate)


def bilinear(*coefficients, fp=None):
    """Convert an analog filter to digital form by the bilinear substitution.

    Use (b, a, fs) or (z, p, k, fs) for coefficient or zero-pole-gain form.
    Supply optional keyword fp in Hz to prewarp the specified match frequency.

    Example: b, a = bilinear([1], [1, 1], 10)
    """
    from scipy.signal import bilinear_zpk, zpk2tf

    output_zpk = len(coefficients) == 4
    if len(coefficients) == 3:
        b, a, fs = coefficients
        zeros, poles, gain = _polynomial_roots(b, a)
    elif output_zpk:
        z, p, k, fs = coefficients
        zeros, poles = _vector(z, "Zeros", allow_empty=True).ravel(), _vector(p, "Poles", allow_empty=True).ravel()
        gain = _real_scalar(k, "Gain")
        if not np.isfinite(zeros).all() or not np.isfinite(poles).all():
            raise ValueError("Zeros and poles must be finite")
    else:
        raise TypeError("Supply (b, a, fs) or (z, p, k, fs)")

    result = bilinear_zpk(zeros, poles, gain, fs=_sample_rate(fs, fp))
    return _columns(result) if output_zpk else zpk2tf(*result)


def impinvar(b, a, fs=1):
    """Sample a strictly proper analog impulse response and scale it by 1/fs.

    Return digital numerator and denominator coefficients. A state-space
    realization supports repeated poles without a pole-merging tolerance.

    Example: b, a = impinvar([1], [1, 3, 2], 20)
    """
    from scipy.signal import cont2discrete, ss2tf, tf2ss

    numerator, denominator = _analog_coefficients(b, a)
    period = 1 / _positive(fs, "Sample rate")
    if not np.any(numerator):
        return np.zeros(1), np.ones(1)
    if numerator.size >= denominator.size:
        raise ValueError("Impulse invariance requires a strictly proper analog filter")
    state = tf2ss(numerator, denominator)
    matrices = cont2discrete(state, period, method="impulse")[:4]
    digital_b, digital_a = ss2tf(*matrices)
    return digital_b[0], digital_a


def _analog_transform(convert, b, a, Wo, Bw=None):
    from scipy.signal import zpk2tf

    arguments = {"wo": _positive(Wo, "Cutoff or center frequency")}
    if Bw is not None:
        arguments["bw"] = _positive(Bw, "Bandwidth")
    return zpk2tf(*convert(*_polynomial_roots(b, a), **arguments))


def lp2lp(b, a, Wo):
    """Transform a unity-cutoff analog lowpass to cutoff Wo radians per second.

    Input and output are numerator and denominator coefficient vectors.

    Example: b, a = lp2lp([1], [1, 1], 10)
    """
    from scipy.signal import lp2lp_zpk as convert

    return _analog_transform(convert, b, a, Wo)


def lp2hp(b, a, Wo):
    """Transform a unity-cutoff analog lowpass to an analog highpass at Wo.

    Wo is an angular frequency in radians per second. Supply coefficients.

    Example: b, a = lp2hp([1], [1, 1], 10)
    """
    from scipy.signal import lp2hp_zpk as convert

    return _analog_transform(convert, b, a, Wo)


def lp2bp(b, a, Wo, Bw):
    """Transform unity-cutoff analog lowpass coefficients to a bandpass.

    Supply the center frequency Wo and bandwidth Bw in radians per second.

    Example: b, a = lp2bp([1], [1, 1], 10, 2)
    """
    from scipy.signal import lp2bp_zpk as convert

    return _analog_transform(convert, b, a, Wo, Bw)


def lp2bs(b, a, Wo, Bw):
    """Transform unity-cutoff analog lowpass coefficients to a bandstop.

    Supply the center frequency Wo and bandwidth Bw in radians per second.

    Example: b, a = lp2bs([1], [1, 1], 10, 2)
    """
    from scipy.signal import lp2bs_zpk as convert

    return _analog_transform(convert, b, a, Wo, Bw)
