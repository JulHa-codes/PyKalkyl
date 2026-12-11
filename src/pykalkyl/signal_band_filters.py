"""Lowpass, highpass and band filters with phase compensation."""

from math import ceil

import numpy as np

from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _signal_channels, _vector
from .signal_filters import _filter_bands
from .signal_transforms import _real_signal


def _kaiser_design(deviation, width):
    from scipy.signal import kaiser_beta

    attenuation = -20 * np.log10(deviation)
    order = max(0, ceil((attenuation - 7.95) / (2.285 * np.pi * width)))
    return order, float(kaiser_beta(attenuation))


def kaiserord(f, a, dev, fs=2):
    """Estimate (order, cutoffs, beta, type) for an alternating-band Kaiser FIR.

    Give the paired transition edges, desired gains of 0 or 1 by band,
    and positive absolute deviations. Cutoffs are normalized to Nyquist.

    Example: n, wn, beta, kind = kaiserord([0.2, 0.3], [1, 0], [.01, .001])
    """
    edges = _real_signal(_vector(f, "Transition frequencies"), "Transition frequencies").ravel()
    gains = _real_signal(_vector(a, "Band gains"), "Band gains").ravel()
    deviations = _real_signal(_vector(dev, "Deviations"), "Deviations").ravel()
    nyquist = _real_scalar(fs, "Sample rate") / 2
    if (nyquist <= 0 or np.any(edges <= 0) or np.any(edges >= nyquist)
            or np.any(np.diff(edges) <= 0) or len(edges) != 2 * (len(gains) - 1)
            or len(gains) < 2 or len(deviations) != len(gains)):
        raise ValueError("Give ordered transition pairs inside Nyquist and one deviation per band")
    if not np.isin(gains, [0, 1]).all() or np.any(np.diff(gains) == 0) or np.any(deviations <= 0):
        raise ValueError("Gains must alternate between 0 and 1 and deviations must be positive")
    transitions = edges.reshape(-1, 2) / nyquist
    width = np.min(transitions[:, 1] - transitions[:, 0])
    order, beta = _kaiser_design(np.min(deviations), width)
    order += bool(gains[-1] and order % 2)
    if len(gains) == 2:
        kind = "low" if gains[0] else "high"
    elif len(gains) == 3:
        kind = "stop" if gains[0] else "bandpass"
    else:
        kind = "DC-1" if gains[0] else "DC-0"
    cutoffs = transitions.mean(axis=1)
    return order, cutoffs[0] if cutoffs.size == 1 else cutoffs, beta, kind


def _transition_edges(edges, kind, steepness):
    if kind == "low":
        room = 1 - edges
        signs = 1
    elif kind == "high":
        room = edges
        signs = -1
    elif kind == "bandpass":
        room = np.array([edges[0], 1 - edges[1]])
        signs = np.array([-1, 1])
    else:
        room = np.repeat((edges[1] - edges[0]) / 2, 2)
        signs = np.array([1, -1])

    scalar = steepness is not None and np.size(steepness) == 1
    if steepness is None:
        steepness = np.full(edges.size, .85)
    else:
        steepness = _real_signal(_vector(steepness, "Steepness"), "Steepness").ravel()
        if len(steepness) not in (1, edges.size) or np.any((steepness < 0.5) | (steepness > 1)):
            raise ValueError("Supply a steepness in [0.5, 1] or one per transition")
    widths = (0.99 - 0.98 * steepness) * room
    if scalar:
        widths = np.min(widths)
    return edges + signs * widths


def _band_filter(x, cutoff, fs, kind, steepness, attenuation, impulse_response, return_filter):
    from scipy.signal import ellip, ellipord, firwin, oaconvolve, sosfiltfilt

    original, values = _signal_channels(x)
    nyquist = 1 if fs is None else _real_scalar(fs, "Sample rate") / 2
    if nyquist <= 0:
        raise ValueError("Sample rate must be positive")
    edges = _real_signal(_vector(cutoff, "Passband frequencies"), "Passband frequencies").ravel() / nyquist
    edges, _ = _filter_bands(edges, kind)
    stop = _transition_edges(edges, kind, steepness)
    attenuation = _real_scalar(attenuation, "Stopband attenuation")
    if attenuation <= 0 or impulse_response not in ("auto", "fir", "iir"):
        raise ValueError("Use positive stopband attenuation and 'auto', 'fir', or 'iir' response")
    dtype = _arithmetic_dtype(_is_single(values), values)
    values = values.astype(dtype, copy=False)
    # The Kaiser transition is centered between its passband and stopband edges.
    deviation = min(10**(-attenuation / 20), (10**(.1 / 20) - 1) / (10**(.1 / 20) + 1))
    order, beta = _kaiser_design(deviation / np.sqrt(2), np.min(abs(stop - edges)))
    order += order % 2
    use_fir = impulse_response == "fir" or (impulse_response == "auto" and order < len(values))
    if use_fir:
        taps = firwin(order + 1, (edges + stop) / 2, window=("kaiser", beta),
                      pass_zero={"low": "lowpass", "high": "highpass", "stop": "bandstop"}.get(kind, kind))
        delay = order // 2
        transformed = oaconvolve(values, taps.astype(values.real.dtype)[:, None], axes=0)
        transformed = transformed[delay:delay + len(values)]
        coefficients = taps
    else:
        if len(values) < 2:
            raise ValueError("IIR filtering requires at least two samples")
        # Forward-backward filtering squares the magnitude response.
        ripple, rejection = .05, max(attenuation / 2, .06)
        order, critical = ellipord(edges, stop, ripple, rejection)
        coefficients = ellip(order, ripple, rejection, critical,
                             btype="bandstop" if kind == "stop" else kind, output="sos")
        transformed = sosfiltfilt(coefficients, values, axis=0,
                                   padlen=min(len(values) - 1, 3 * (2 * len(coefficients) + 1)))
    transformed = transformed.astype(dtype, copy=False).reshape(original.shape)
    return (transformed, coefficients) if return_filter else transformed


def lowpass(x, fpass, fs=None, *, Steepness=None, StopbandAttenuation=60,
            ImpulseResponse="auto", return_filter=False):
    """Lowpass-filter a vector or the columns of a matrix with zero phase delay.

    fpass is normalized to Nyquist unless fs is supplied. Choose 'fir',
    'iir', or 'auto'. return_filter returns the FIR taps or IIR sections.

    Example: y = lowpass(sin(linspace(0, 20, 256)), .3)
    """
    return _band_filter(x, fpass, fs, "low", Steepness, StopbandAttenuation, ImpulseResponse, return_filter)


def highpass(x, fpass, fs=None, *, Steepness=None, StopbandAttenuation=60,
             ImpulseResponse="auto", return_filter=False):
    """Highpass-filter a vector or matrix columns with zero phase delay.

    Supply fpass as a fraction of Nyquist, or in hertz with sample rate fs.

    Example: y = highpass(cos(linspace(0, 400, 256)), .3)
    """
    return _band_filter(x, fpass, fs, "high", Steepness, StopbandAttenuation, ImpulseResponse, return_filter)


def bandpass(x, fpass, fs=None, *, Steepness=None, StopbandAttenuation=60,
             ImpulseResponse="auto", return_filter=False):
    """Bandpass-filter a vector or matrix columns with zero phase delay.

    Supply two increasing passband edges normalized to Nyquist or in hertz.

    Example: y = bandpass(cos(linspace(0, 230, 256)), [.2, .5])
    """
    return _band_filter(x, fpass, fs, "bandpass", Steepness, StopbandAttenuation, ImpulseResponse, return_filter)


def bandstop(x, fpass, fs=None, *, Steepness=None, StopbandAttenuation=60,
             ImpulseResponse="auto", return_filter=False):
    """Bandstop-filter a vector or matrix columns with zero phase delay.

    Supply two increasing passband edges normalized to Nyquist or in hertz.

    Example: y = bandstop(cos(linspace(0, 230, 256)), [.2, .5])
    """
    return _band_filter(x, fpass, fs, "stop", Steepness, StopbandAttenuation, ImpulseResponse, return_filter)
