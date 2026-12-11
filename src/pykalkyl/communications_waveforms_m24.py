"""Analog carrier modulation, channel simulation, and constellation utilities."""

import numpy as np
from scipy import signal

from .catalog import _integer
from .noise import _real_scalar
from .signal_response import _response_filter


def _samples(values, *, complex_ok=False, max_dim=3):
    data = np.asarray(values)
    kinds = "biufc" if complex_ok else "biuf"
    if data.dtype.kind not in kinds or data.ndim > max_dim or not data.size or not np.isfinite(data).all():
        raise ValueError("Supply a nonempty finite numeric signal of the supported rank")
    dtype = data.dtype if data.dtype in (np.float32, np.complex64) else np.result_type(data, np.float64)
    return data.astype(dtype, copy=False)


def _sample_axis(data):
    return 1 if data.ndim == 2 and data.shape[0] == 1 else 0


def _positive(value, name):
    result = _real_scalar(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _carrier(values, fc, fs, phase):
    data = np.atleast_1d(_samples(values))
    axis = _sample_axis(data)
    fs = _positive(fs, "Sampling frequency")
    fc = _positive(fc, "Carrier frequency")
    if 2 * fc > fs:
        raise ValueError("Carrier frequency must not exceed half the sampling frequency")
    shape = [1] * data.ndim
    shape[axis] = data.shape[axis]
    time = np.arange(data.shape[axis], dtype=float).reshape(shape) / fs
    return data, axis, 2 * np.pi * fc * time + _real_scalar(phase, "Initial phase")


def ammod(x, Fc, Fs, ini_phase=0, carramp=0):
    """Modulate a real baseband signal using suppressed or transmitted carrier AM.

    Example: ammod([0, 1, 0, -1], 2, 8, 0, 2)
    """
    data, _, carrier = _carrier(x, Fc, Fs, ini_phase)
    result = (data + _real_scalar(carramp, "Carrier amplitude")) * np.cos(carrier)
    return result.astype(data.dtype, copy=False).reshape(np.shape(x))


def amdemod(y, Fc, Fs, ini_phase=0, carramp=0, num=None, den=None):
    """Coherently demodulate real AM and remove the specified carrier amplitude.

    The baseband mixer uses zero-phase lowpass filtering. Supply both transfer
    function vectors to override the default Butterworth filter.

    Example: amdemod(ammod([0, 1, 0, -1] * 8, 2, 16), 2, 16)
    """
    data, axis, carrier = _carrier(y, Fc, Fs, ini_phase)
    mixed = 2 * data * np.cos(carrier)
    if (num is None) != (den is None):
        raise ValueError("Supply both lowpass numerator and denominator")
    if num is None:
        cutoff = Fc * 2 / Fs
        if cutoff >= 1:
            raise ValueError("Default lowpass filtering requires Fc below Nyquist")
        b, a = signal.butter(5, cutoff)
    else:
        b, a = _response_filter(num, den)
    pad = min(3 * max(len(b), len(a)), data.shape[axis] - 1)
    result = signal.filtfilt(b, a, mixed, axis=axis, padlen=pad) - _real_scalar(carramp, "Carrier amplitude")
    return result.astype(data.dtype, copy=False).reshape(np.shape(y))


def _freqdev(value, fc):
    rate = _positive(value, "Frequency deviation")
    if rate >= fc:
        raise ValueError("Frequency deviation must be smaller than the carrier frequency")
    return rate


def fmmod(x, Fc, Fs, freqdev, ini_phase=0):
    """Apply FM by accumulating the instantaneous frequency deviation.

    Example: fmmod([0, 0.5, 1, 0], 4, 32, 1)
    """
    data, axis, carrier = _carrier(x, Fc, Fs, ini_phase)
    phase = 2 * np.pi * _freqdev(freqdev, Fc) / Fs * np.cumsum(data, axis=axis)
    return np.cos(carrier + phase).astype(data.dtype, copy=False).reshape(np.shape(x))


def _baseband_phase(y, fc, fs, phase):
    data, axis, carrier = _carrier(y, fc, fs, phase)
    analytic = signal.hilbert(data, axis=axis)
    return data, axis, np.unwrap(np.angle(analytic * np.exp(-1j * carrier)), axis=axis)


def fmdemod(y, Fc, Fs, freqdev, ini_phase=0):
    """Recover FM baseband via the phase difference of the analytic signal.

    The first sample repeats the first estimable difference.

    Example: fmdemod(fmmod([0, 0.5, 0, -0.5] * 8, 6, 32, 1), 6, 32, 1)
    """
    deviation = _freqdev(freqdev, Fc)
    data, axis, phase = _baseband_phase(y, Fc, Fs, ini_phase)
    if data.shape[axis] < 2:
        raise ValueError("FM demodulation requires at least two time samples")
    diff = np.diff(phase, axis=axis) * (Fs / (2 * np.pi * deviation))
    result = np.concatenate((np.take(diff, [0], axis=axis), diff), axis=axis)
    return result.astype(data.dtype, copy=False).reshape(np.shape(y))


def pmmod(x, Fc, Fs, phasedev, ini_phase=0):
    """Apply phase modulation with a deviation specified in radians.

    Example: pmmod([0, 0.5, 1, 0], 4, 32, 0.5)
    """
    data, _, carrier = _carrier(x, Fc, Fs, ini_phase)
    result = np.cos(carrier + _positive(phasedev, "Phase deviation") * data)
    return result.astype(data.dtype, copy=False).reshape(np.shape(x))


def pmdemod(y, Fc, Fs, phasedev, ini_phase=0):
    """Recover PM baseband from the unwrapped phase of a real carrier signal.

    Example: pmdemod(pmmod([0, 0.1, 0, -0.1] * 8, 6, 32, 0.5), 6, 32, 0.5)
    """
    data, _, phase = _baseband_phase(y, Fc, Fs, ini_phase)
    result = phase / _positive(phasedev, "Phase deviation")
    return result.astype(data.dtype, copy=False).reshape(np.shape(y))


def _rng(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))


def _probability_rows(values, default, label):
    data = np.asarray(default if values is None else values)
    if data.dtype.kind not in "biufc":
        raise ValueError(f"{label} values must be numeric")
    if data.ndim <= 1 or data.ndim == 2 and data.shape[0] == 1:
        choices, probabilities = data.reshape(-1), None
    elif data.ndim == 2 and data.shape[0] == 2:
        choices = data[0]
        probabilities = data[1]
        if (np.any(probabilities.imag != 0) or not np.isfinite(probabilities).all()
                or np.any(probabilities.real < 0) or not np.isclose(probabilities.real.sum(), 1)):
            raise ValueError(f"{label} probabilities must be real, nonnegative, and sum to one")
        probabilities = probabilities.real.astype(float)
        probabilities /= probabilities.sum()
    else:
        raise ValueError(f"{label} must be a row vector or a two-row value/probability matrix")
    if not choices.size or choices.dtype.kind not in "biufc" or not np.isfinite(choices).all():
        raise ValueError(f"{label} values must be finite numeric values")
    return choices, probabilities


def bsc(data, probability, seed=None, *, return_errors=False):
    """Flip independent bits with the given probability and optional local seed.

    Example: bsc([1, 0, 1, 0], 0.5, 7, return_errors=True)
    """
    bits = np.asarray(data)
    p = _real_scalar(probability, "Error probability")
    if bits.dtype.kind not in "biuf" or not np.isin(bits, [0, 1]).all():
        raise ValueError("Data must contain binary values")
    if not 0 <= p <= 1:
        raise ValueError("Probability must be between zero and one")
    errors = _rng(seed).random(bits.shape) < p
    result = np.logical_xor(bits, errors).astype(bits.dtype)
    return (result, errors) if return_errors else result


def wgn(m, n, power, *options, imp=1, seed=None, powertype="dBW", outputtype="real"):
    """Generate Gaussian noise in volts for a load and power in dBW, dBm, or watts.

    Example: wgn(4, 2, -6, 50, 12, "dBW", "complex")
    """
    shape = (_integer(m, 1, "Row count"), _integer(n, 1, "Column count"))
    numeric, strings = [], []
    for option in options:
        if isinstance(option, str):
            strings.append(option.lower())
        elif strings:
            raise ValueError("Supply impedance and seed before power and output modes")
        else:
            numeric.append(option)
    if len(numeric) > 2:
        raise ValueError("Supply at most an impedance and a seed")
    if numeric:
        imp = numeric[0]
    if len(numeric) == 2:
        seed = numeric[1]
    seen = set()
    for mode in strings:
        if mode in {"dbw", "dbm", "linear"} and "power" not in seen:
            powertype = mode
            seen.add("power")
        elif mode in {"real", "complex"} and "output" not in seen:
            outputtype = mode
            seen.add("output")
        else:
            raise ValueError("Supply one power unit and one output mode")
    units, output = str(powertype).lower(), str(outputtype).lower()
    level = _real_scalar(power, "Power")
    if units not in {"linear", "dbw", "dbm"} or output not in {"real", "complex"}:
        raise ValueError("Invalid power or output mode")
    if units != "linear":
        level = 10 ** ((level - (30 if units == "dbm" else 0)) / 10)
    if level < 0:
        raise ValueError("Linear power must be nonnegative")
    variance = level * _positive(imp, "Load impedance")
    rng = _rng(seed)
    draws = rng.standard_normal(shape)
    if output == "complex":
        draws = draws + 1j * rng.standard_normal(shape)
        variance /= 2
    return np.sqrt(variance) * draws


def randsrc(m=None, n=None, alphabet=None, seed=None):
    """Draw a random bipolar value or matrix, with optional alphabet and probabilities.

    Example: randsrc(3, 4, [[-1, 1], [0.2, 0.8]], 8)
    """
    if m is None:
        if n is not None or alphabet is not None:
            raise ValueError("Specify matrix dimensions when using a custom alphabet")
        return int(_rng(seed).choice([-1, 1]))
    m = _integer(m, 1, "Row count")
    shape = (m, m if n is None else _integer(n, 1, "Column count"))
    values, p = _probability_rows(alphabet, [-1, 1], "Alphabet")
    return _rng(seed).choice(values, size=shape, p=p)


def randerr(m, n=None, errors=1, seed=None):
    """Generate independent rows containing a specified random count of bit errors.

    Example: randerr(3, 8, [1, 2], 12)
    """
    m = _integer(m, 1, "Row count")
    n = m if n is None else _integer(n, 1, "Column count")
    counts, p = _probability_rows(errors, [1], "Error counts")
    counts = np.array([_integer(v, 0, "Error count") for v in counts])
    if np.any(counts > n):
        raise ValueError("Error count cannot exceed the row length")
    rng = _rng(seed)
    data = np.zeros((m, n), dtype=np.int8)
    for row, count in zip(data, rng.choice(counts, size=m, p=p)):
        row[rng.choice(n, size=count, replace=False)] = 1
    return data


def modnorm(refconst, type, power):
    """Return a PAM or QAM amplitude scale for target average or peak power.

    Example: modnorm([-3, -1, 1, 3], "avpow", 1)
    """
    values = abs(_samples(refconst, complex_ok=True)) ** 2
    level = _real_scalar(power, "Target power")
    mode = str(type).lower()
    if level < 0 or mode not in {"avpow", "peakpow"}:
        raise ValueError("Supply nonnegative power and normalization type avpow or peakpow")
    reference = values.mean() if mode == "avpow" else values.max()
    if reference == 0:
        raise ValueError("Reference constellation has zero power")
    return float(np.sqrt(level / reference))


def frequencyOffset(X, samplerate, offset):
    """Shift an array of baseband channels by scalar or per-channel frequencies in Hz.

    Example: frequencyOffset([[1, 1], [1, 1], [1, 1]], 8, [1, -2])
    """
    data = np.atleast_1d(_samples(X, complex_ok=True))
    rate = _positive(samplerate, "Sampling rate")
    offsets = _samples(offset).squeeze()
    if offsets.ndim > 1 or offsets.size != 1 and (data.ndim < 2 or offsets.size != data.shape[1]):
        raise ValueError("Supply a scalar offset or one value per channel")
    time = np.arange(data.shape[0]).reshape((-1,) + (1,) * (data.ndim - 1)) / rate
    if offsets.ndim:
        offsets = offsets.reshape((1, -1) + (1,) * (data.ndim - 2))
    result = data * np.exp(2j * np.pi * time * offsets)
    dtype = np.complex64 if data.dtype in (np.float32, np.complex64) else np.complex128
    return result.astype(dtype, copy=False).reshape(np.shape(X))


def zadoffChuSeq(R, N):
    """Generate an odd-length column vector of root Zadoff–Chu phases.

    Example: zadoffChuSeq(3, 11)
    """
    root, length = _integer(R, 1, "Root"), _integer(N, 1, "Length")
    if length % 2 != 1:
        raise ValueError("Sequence length must be odd")
    n = np.arange(length, dtype=float)
    return np.exp(-1j * np.pi * (root % length) * n * (n + 1) / length)[:, None]


def quantiz(sig, partition, codebook=None, *, return_distortion=False):
    """Quantize a real signal with upper-inclusive thresholds and zero-based levels.

    Example: quantiz([0, 0.5, 1, 2], [0.5, 1.5], [0, 1, 2], return_distortion=True)
    """
    data = _samples(sig)
    raw = np.asarray(partition)
    bounds = _samples(raw).reshape(-1) if raw.size else np.array([])
    if np.any(np.diff(bounds) <= 0):
        raise ValueError("Partition thresholds must be strictly increasing")
    indices = np.searchsorted(bounds, data, side="left")
    if codebook is None:
        if return_distortion:
            raise ValueError("Supply a codebook to compute distortion")
        return indices
    codes = _samples(codebook).reshape(-1)
    if codes.size != bounds.size + 1:
        raise ValueError("Codebook requires one value per interval")
    output = codes[indices]
    if return_distortion:
        return indices, output, float(np.mean((data - output) ** 2))
    return indices, output


def _iq_gains(amplitude, phase):
    amplitude = _samples(amplitude)
    phase = _samples(phase)
    gain = 10 ** (amplitude / 40)
    shift = np.deg2rad(phase) / 2
    return gain * np.exp(-1j * shift), np.exp(1j * shift) / gain


def iqimbal(x, A, P=0):
    """Apply channel-wise gain imbalance in dB and phase imbalance in degrees.

    Example: iqimbal([1 + 1j, -1 + 2j], 2, 15)
    """
    data = _samples(x, complex_ok=True, max_dim=2)
    amplitude, phase = [_samples(v).squeeze() for v in (A, P)]
    channels = data.shape[1] if data.ndim == 2 else 1
    if any(v.ndim > 1 or v.size not in (1, channels) for v in (amplitude, phase)):
        raise ValueError("Supply scalar imbalances or one value for each channel")
    g_i, g_q = _iq_gains(amplitude, phase)
    dtype = np.complex64 if data.dtype in (np.float32, np.complex64) else np.complex128
    return (data.real * g_i + 1j * data.imag * g_q).astype(dtype, copy=False)


def iqimbal2coef(A, P):
    """Get the widely linear compensator coefficient from gain and phase imbalance.

    Example: iqimbal2coef(2, 15)
    """
    g_i, g_q = _iq_gains(A, P)
    return -(g_i - g_q) / np.conj(g_i + g_q)


def iqcoef2imbal(C):
    """Recover the gain ratio in dB and phase skew in degrees from compensation.

    Example: iqcoef2imbal(-0.1126 + 0.1334j)
    """
    coef = _samples(C, complex_ok=True)
    denominator = 1 - abs(coef) ** 2
    if np.any(denominator <= 0):
        raise ValueError("Compensator coefficient magnitude must be below one")
    power = 1 + abs(coef) ** 2
    phase = np.arcsin(np.clip(2 * coef.imag / power, -1, 1))
    imbalance = np.clip(-2 * coef.real / (power * np.cos(phase)), -1, 1)
    amplitude = 20 / np.log(10) * np.arctanh(imbalance)
    return amplitude, np.rad2deg(phase)


def noisebw(num, den, N, Fs):
    """Compute two-sided equivalent noise bandwidth from a finite impulse response trace.

    Example: noisebw([0.5, 0.5], [1], 16, 8)
    """
    b, a = _response_filter(num, den)
    impulse = np.zeros(_integer(N, 1, "Impulse-response sample count"))
    impulse[0] = 1
    response = signal.lfilter(b, a, impulse)
    power = np.vdot(response, response).real
    dc = abs(response.sum()) ** 2
    fs = _positive(Fs, "Sampling rate")
    return float(np.divide(fs * power, dc)) if dc else (np.inf if power else np.nan)
