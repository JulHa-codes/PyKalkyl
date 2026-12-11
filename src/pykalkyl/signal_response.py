"""Time and phase responses of discrete-time filter coefficients."""

from math import ceil, log

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _vector, filter, freqz
from .signal_filter_structure import _sos_matrix


def _response_filter(b, a):
    if a is None and np.ndim(b) == 2 and np.shape(b)[1] == 6 and np.shape(b)[0] > 1:
        return _sos_matrix(b), None
    num = _vector(b, "Numerator").ravel()
    den = _vector(1 if a is None else a, "Denominator").ravel()
    if not np.isfinite(num).all() or not np.isfinite(den).all() or den[0] == 0:
        raise ValueError("Coefficients must be finite with a nonzero leading denominator")
    return num, den


def _response_length(num, den, tolerance):
    tolerance = _real_scalar(tolerance, "Tolerance")
    if not 0 < tolerance < 1:
        raise ValueError("Tolerance must be between zero and one")
    if den is None:
        from .signal_filter_structure import sos2tf

        # Find section poles directly to avoid forming high-order denominators.
        poles = np.concatenate([np.roots(row[3:]) for row in num])
        bound = (2 * len(num) + 1 if np.any(poles != 0)
                 else len(np.trim_zeros(sos2tf(num)[0], "b")))
    else:
        poles = np.roots(den)
        bound = len(num)
    radii = abs(poles)
    radius = np.max(radii, initial=0.)
    unit = np.isclose(radii, 1., rtol=1e-10, atol=1e-12)
    if radius > 1 and not np.isclose(radius, 1., rtol=1e-10, atol=1e-12):
        return max(bound, ceil(log(1e6) / log(radius)))
    stable = radii[~unit]
    decaying = np.max(stable, initial=0.)
    decay = ceil(log(tolerance) / log(decaying)) if 0 < decaying < 1 else 0
    oscillations = abs(np.angle(poles[unit]))
    oscillations = oscillations[oscillations > 0]
    # A pure integrator has neither an oscillation period nor decaying terms.
    oscillatory = ceil(10 * np.pi / np.min(oscillations)) if oscillations.size else (100 if np.any(unit) else 0)
    return max(1, bound, decay, oscillatory)


def impzlength(b, a=None, tol=5e-5):
    """Estimate the impulse response length from digital filter coefficients.

    Accepts numerator/denominator vectors or a matrix of second-order sections.

    Example: impzlength([1], [1, -.5])
    """
    num, den = _response_filter(b, a)
    return _response_length(num, den, tol)


def _time_response(b, a, n, fs, step):
    from .signal_filters import sosfilt

    num, den = _response_filter(b, a)
    spec = _vector([] if n is None else n, "Sample count or indices", allow_empty=True).ravel()
    if spec.size < 2:
        length = _response_length(num, den, 5e-5) if not spec.size else _integer(spec.item(), 1, "Sample count")
        indices = np.arange(length)
    else:
        indices = np.array([_integer(v, 0, "Sample index") for v in spec])
        length = int(indices.max()) + 1
    rate = 1. if fs is None else _real_scalar(fs, "Sample rate")
    if rate <= 0:
        raise ValueError("Sample rate must be positive")
    single = _is_single(num) or (den is not None and _is_single(den))
    dtype = _arithmetic_dtype(single, num, den)
    signal = np.ones(length, dtype=dtype) if step else np.zeros(length, dtype=dtype)
    signal[0] = 1
    y = sosfilt(num, signal) if den is None else filter(num, den, signal)
    return y[indices, None], indices[:, None] / rate


def impz(b, a=None, n=None, fs=None):
    """Return (impulse response, times) as columns for a digital filter.

    Supply transfer coefficients or a second-order section matrix. Specify
    the sample count, a vector of zero-based indices or a sample rate.

    Example: h, t = impz(1, [1, -.5], 6, 10)
    """
    return _time_response(b, a, n, fs, False)


def stepz(b, a=None, n=None, fs=None):
    """Return (unit-step response, times) as columns for a digital filter.

    Arguments follow impz. Without a sample rate, times are sample indices.

    Example: y, t = stepz([1, .5], 1, 4)
    """
    return _time_response(b, a, n, fs, True)


def _frequency_response(b, a, n, range_or_fs, fs):
    from scipy.signal import freqz_sos

    num, den = _response_filter(b, a)
    if range_or_fs is not None and not isinstance(range_or_fs, str):
        if fs is not None:
            raise ValueError("Supply only one sample rate")
        fs, range_or_fs = range_or_fs, None
    rate = 2 * np.pi if fs is None else _real_scalar(fs, "Sample rate")
    if rate <= 0 or range_or_fs not in (None, "whole"):
        raise ValueError("Use a positive sample rate and optionally 'whole'")
    spec = _vector([] if n is None else n, "Frequency count or vector", allow_empty=True)
    explicit = spec.size > 1
    if explicit and (np.iscomplexobj(spec) or not np.isfinite(spec).all() or range_or_fs is not None):
        raise ValueError("Supply real finite frequencies without 'whole'")
    if den is not None:
        result = freqz(num, den, spec, range_or_fs, rate)
        response, frequencies = (result.ravel(), spec.ravel()) if explicit else result
    else:
        points = spec.ravel() if explicit else _integer(spec.item(), 2, "Frequency count") if spec.size else 512
        frequencies, response = freqz_sos(num, worN=points, fs=rate, whole=range_or_fs == "whole")
    return response, frequencies, 2 * np.pi * frequencies / rate, spec.shape if explicit else None, num, den


def _frequency_outputs(response, frequencies, shape, extra=None):
    if shape is not None:
        return response.reshape(shape) if extra is None else (response.reshape(shape), extra.reshape(shape))
    result = (response.reshape(-1, 1), frequencies.reshape(-1, 1))
    return result if extra is None else (*result, extra.reshape(-1, 1))


def phasez(b, a=None, n=512, range_or_fs=None, fs=None):
    """Return unwrapped phase (radians) and frequencies for a digital filter.

    The default grid spans the upper unit semicircle. 'whole' spans the
    full circle. With an explicit frequency vector, return only the phase.

    Example: phi, w = phasez([0, 1], 1, 8)
    """
    h, f, _, shape, _, _ = _frequency_response(b, a, n, range_or_fs, fs)
    return _frequency_outputs(np.unwrap(np.angle(h)), f, shape)


def phasedelay(b, a=None, n=512, range_or_fs=None, fs=None):
    """Return phase delay in samples at each frequency, using phasez grid options.

    DC uses the analytic limiting delay when the DC response is positive.

    Example: delay, w = phasedelay([0, 1], 1, 8)
    """
    h, f, omega, shape, num, den = _frequency_response(b, a, n, range_or_fs, fs)
    phase = np.unwrap(np.angle(h))
    with np.errstate(divide="ignore", invalid="ignore"):
        delay = -phase / omega
    zero = (omega == 0) & (phase == 0)
    if np.any(zero):
        def moment(row):
            return np.dot(row, np.arange(len(row))) / np.sum(row)

        with np.errstate(divide="ignore", invalid="ignore"):
            if den is None:
                dc = sum(moment(row[:3]) - moment(row[3:]) for row in num)
            else:
                dc = moment(num) - moment(den)
        delay[zero] = np.real(dc)
    return _frequency_outputs(delay, f, shape)


def zerophase(b, a=None, n=512, range_or_fs=None, fs=None, *, return_phase=False):
    """Return signed zero-phase amplitude and a frequency grid.

    With an explicit frequency vector, return the signed amplitude only.
    Use return_phase=True to also receive the continuous phase component.

    Example: hr, w, phi = zerophase([1, 0, 1], 1, 32, return_phase=True)
    """
    h, f, _, shape, _, _ = _frequency_response(b, a, n, range_or_fs, fs)
    phase = np.unwrap(np.angle(h), period=np.pi)
    phase -= np.round(phase[0] / np.pi) * np.pi
    amplitude = np.real(h * np.exp(-1j * phase))
    return _frequency_outputs(amplitude, f, shape, phase if return_phase else None)
