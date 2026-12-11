"""Rotating-machinery helpers: tachometer pulses, order analysis, synchronous averaging and gear metrics."""

import numpy as np

from .signal_util_m34 import hann, positive, rate, scalar, vec, whole


def tachorpm(tach, fs, *, PulsesPerRev=1, Threshold=None):
    """Rotational speed from a tachometer pulse train; returns (rpm, t).

    Rising crossings of the threshold (default: halfway between the extremes) are located by linear
    interpolation; rpm = 60/(PulsesPerRev * pulse spacing) is reported at the time of the later
    pulse of each pair.

    Example: rpm, t = tachorpm(((mod(linspace(0, 99, 1000), 5) < 1)) * 1.0, 10)
    """
    v = vec(tach, "tach")
    fs = rate(fs)
    ppr = whole(PulsesPerRev, 1, "PulsesPerRev")
    level = 0.5 * (v.min() + v.max()) if Threshold is None else scalar(Threshold, "Threshold")
    if v.max() <= level or v.min() >= level:
        raise ValueError("The tachometer signal never crosses the threshold")
    idx = np.nonzero((v[:-1] < level) & (v[1:] >= level))[0]
    if idx.size < 2:
        raise ValueError("At least two pulses are required")
    times = (idx + (level - v[idx]) / (v[idx + 1] - v[idx])) / fs
    return 60 / (ppr * np.diff(times)), times[1:]


def _speed(rpm, n):
    r = np.atleast_1d(vec(rpm, "rpm"))
    if r.size == 1:
        r = np.full(n, r[0])
    if r.size != n:
        raise ValueError("rpm must be a scalar or have one value per sample")
    if np.any(r <= 0):
        raise ValueError("rpm must be positive")
    return r


def _angle_resample(v, fs, rpm, spr):
    r = _speed(rpm, v.size)
    revs = np.concatenate(([0.0], np.cumsum((r[:-1] + r[1:]) / 2 / 60 / fs)))
    grid = np.arange(0, int(np.floor(revs[-1] * spr)) + 1) / spr
    return np.interp(grid, revs, v), grid


def orderspectrum(x, fs, rpm, *, MaxOrder=None):
    """Power spectrum over rotation order; returns (p, order).

    The signal is resampled at equal shaft-angle steps (2*MaxOrder samples per revolution; default
    MaxOrder = Nyquist order at the highest speed), Hann windowed and transformed. p is one-sided
    with window gain removed, so a tone of amplitude A at an order bin gives A^2/2.

    Example: p, order = orderspectrum(sin(2*pi()*3*20*linspace(0, 0.999, 2000)), 2000, 1200)
    """
    v = vec(x, "x")
    fs = rate(fs)
    r = _speed(rpm, v.size)
    mo = fs * 60 / (2 * r.max()) if MaxOrder is None else positive(MaxOrder, "MaxOrder")
    spr = 2 * mo
    xr, grid = _angle_resample(v, fs, r, spr)
    if xr.size < 8:
        raise ValueError("The record covers too few revolutions")
    win = hann(xr.size)
    spec = np.abs(np.fft.rfft(xr * win)) ** 2 / np.sum(win) ** 2
    spec[1:(-1 if xr.size % 2 == 0 else None)] *= 2
    return spec, np.arange(spec.size) * spr / xr.size


def tsa(x, fs, rpm, *, NumRotations=None, SamplesPerRevolution=None):
    """Time synchronous average over shaft rotations; returns (y, t).

    The record is resampled to equal angle steps (default round(60*fs/mean(rpm)) points per
    revolution) and the complete revolutions (at most NumRotations) are averaged. t is the time of
    one revolution at the mean speed.

    Example: y, t = tsa(sin(2*pi()*10*linspace(0, 0.999, 1000)), 1000, 600)
    """
    v = vec(x, "x")
    fs = rate(fs)
    r = _speed(rpm, v.size)
    spr = int(round(60 * fs / r.mean())) if SamplesPerRevolution is None else whole(SamplesPerRevolution, 4, "SamplesPerRevolution")
    xr, _ = _angle_resample(v, fs, r, spr)
    count = xr.size // spr
    if NumRotations is not None:
        count = min(count, whole(NumRotations, 1, "NumRotations"))
    if count < 1:
        raise ValueError("The record does not contain a complete revolution")
    y = xr[:count * spr].reshape(count, spr).mean(axis=0)
    return y, np.arange(spr) / spr * 60 / r.mean()


def _order_bins(orders, spr, sidebands):
    o = np.atleast_1d(np.asarray(orders, dtype=float)).ravel()
    if o.size == 0 or np.any(o < 1) or np.any(o != np.round(o)):
        raise ValueError("orderList must contain positive integer orders")
    half = spr // 2
    mask = np.zeros(half + 1, bool)
    for k in o.astype(int):
        for b in range(k, half + 1, k):
            mask[b] = True
            if sidebands:
                mask[max(b - 1, 0)] = True
                mask[min(b + 1, half)] = True
    return mask


def _tsa_parts(x, fs, rpm, orders, sidebands):
    y, t = tsa(x, fs, rpm)
    spec = np.fft.rfft(y)
    mask = _order_bins(orders, y.size, sidebands)
    return y, t, spec, mask


def tsaregular(x, fs, rpm, orderList):
    """Regular part of the synchronous average: harmonics of the listed orders; returns (y, t).

    orderList holds positive integer orders per revolution (for instance the gear mesh orders;
    include 1 for the shaft). The signal is the part of the synchronous average that lies on
    those orders and their multiples.

    Example: y, t = tsaregular(sin(2*pi()*10*linspace(0, 0.999, 1000)) + 0.2*sin(2*pi()*7*linspace(0, 0.999, 1000)), 1000, 600, [10])
    """
    y, t, spec, mask = _tsa_parts(x, fs, rpm, orderList, False)
    keep = np.zeros_like(spec)
    keep[mask] = spec[mask]
    return np.fft.irfft(keep, y.size), t


def tsaresidual(x, fs, rpm, orderList):
    """Synchronous average minus its regular part (see tsaregular); returns (y, t).

    Example: y, t = tsaresidual(sin(2*pi()*10*linspace(0, 0.999, 1000)) + 0.2*sin(2*pi()*7*linspace(0, 0.999, 1000)), 1000, 600, [10])
    """
    y, t, spec, mask = _tsa_parts(x, fs, rpm, orderList, False)
    rest = spec.copy()
    rest[mask] = 0
    return np.fft.irfft(rest, y.size), t


def tsadifference(x, fs, rpm, orderList):
    """Synchronous average without the regular part and its first-order sidebands; returns (y, t).

    The bins one order below and above every harmonic of the listed orders are removed together
    with the harmonics themselves.

    Example: y, t = tsadifference(sin(2*pi()*10*linspace(0, 0.999, 1000)) + 0.2*sin(2*pi()*11*linspace(0, 0.999, 1000)), 1000, 600, [10])
    """
    y, t, spec, mask = _tsa_parts(x, fs, rpm, orderList, True)
    rest = spec.copy()
    rest[mask] = 0
    return np.fft.irfft(rest, y.size), t


def gearConditionMetrics(x, regular, difference):
    """Condition indicators of a synchronous-average gear signal; returns a dict.

    x is the averaged signal, regular its regular part and difference the difference signal (equal
    length). Keys: RMS and Kurtosis and CrestFactor of x, FM4 (kurtosis of the difference),
    M6A, M8A (normalised sixth and eighth moments of the difference) and ER (RMS of the difference
    over RMS of the regular part). Moments use N^(p/2-1) sum d^p / (sum d^2)^(p/2) with d minus its mean.

    Example: m = gearConditionMetrics(sin(linspace(0, 62.8, 400)), sin(linspace(0, 62.8, 400)), 0.1*cos(linspace(0, 125.6, 400)))
    """
    a, r, d = vec(x, "x"), vec(regular, "regular"), vec(difference, "difference")
    if not a.size == r.size == d.size:
        raise ValueError("x, regular and difference must have the same length")
    n = a.size

    def moment(s, p):
        c = s - s.mean()
        den = np.sum(c ** 2) ** (p / 2)
        if den == 0:
            raise ValueError("A signal without variation has no normalised moment")
        return n ** (p / 2 - 1) * np.sum(c ** p) / den

    rms = lambda s: float(np.sqrt(np.mean(s ** 2)))
    if rms(r) == 0:
        raise ValueError("regular must not be zero")
    return {"RMS": rms(a), "Kurtosis": moment(a, 4), "CrestFactor": float(np.max(np.abs(a)) / rms(a)),
            "FM4": moment(d, 4), "M6A": moment(d, 6), "M8A": moment(d, 8), "ER": rms(d) / rms(r)}
