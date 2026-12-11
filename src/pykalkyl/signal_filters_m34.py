"""Filter design and filtering helpers: cascaded sections, IIR/FIR design, weighting, crossover, octave and dynamics."""

import numpy as np
from scipy import signal as _sig
from scipy import special as _sp

from .signal_util_m34 import positive, rate, scalar, vec, whole


# ---------------------------------------------------------------- cascaded sections

def _sections(n, d, label="sections"):
    n = np.atleast_2d(np.asarray(n, dtype=float))
    d = np.atleast_2d(np.asarray(d, dtype=float))
    if n.ndim != 2 or d.ndim != 2 or n.shape != d.shape or n.shape[1] != 3 or n.shape[0] < 1:
        raise ValueError(f"Numerator and denominator {label} must be matching L-by-3 matrices")
    if not (np.isfinite(n).all() and np.isfinite(d).all()) or np.any(d[:, 0] == 0):
        raise ValueError("Section values must be finite with a nonzero leading denominator coefficient")
    return n / d[:, :1], d / d[:, :1]


def sos2ctf(sos):
    """Split a second-order-section matrix into numerator and denominator section matrices; returns (n, d).

    Each row of sos is [b0 b1 b2 a0 a1 a2]; the rows of n and d are normalised so that every
    denominator section starts with 1.

    Example: n, d = sos2ctf([[1, 2, 1, 1, -0.5, 0.2], [1, 0, -1, 1, 0.1, 0.3]])
    """
    s = np.atleast_2d(np.asarray(sos, dtype=float))
    if s.ndim != 2 or s.shape[1] != 6 or s.shape[0] < 1:
        raise ValueError("sos must be an L-by-6 matrix")
    return _sections(s[:, :3], s[:, 3:])


def zp2ctf(z, p, k=1.0):
    """Zeros, poles and gain to cascaded numerator/denominator sections; returns (n, d).

    Complex-conjugate pairs share a section; the overall gain is folded into the numerators.

    Example: n, d = zp2ctf([-1, -1, 0.5], [0.3, 0.6, 0.9], 2.0)
    """
    z = np.atleast_1d(np.asarray(z, dtype=complex)).ravel()
    p = np.atleast_1d(np.asarray(p, dtype=complex)).ravel()
    sos = _sig.zpk2sos(z, p, scalar(k, "k"))
    return _sections(sos[:, :3], sos[:, 3:])


def ctf2zp(n, d):
    """Zeros, poles and gain of a cascade of numerator/denominator sections; returns (z, p, k).

    n and d are L-by-3 matrices of section coefficients in powers of z^-1.

    Example: z, p, k = ctf2zp([[1, 2, 1], [1, 0, -1]], [[1, -0.5, 0.2], [1, 0.1, 0.3]])
    """
    nn, dd = _sections(n, d)
    return _sig.sos2zpk(np.hstack([nn, dd]))


def ctffilt(n, d, x):
    """Filter a vector through a cascade of numerator/denominator sections.

    The result equals running the sections one after the other.

    Example: y = ctffilt([[1, 2, 1]], [[1, -0.5, 0.2]], [1, 0, 0, 0, 0])
    """
    nn, dd = _sections(n, d)
    return _sig.sosfilt(np.hstack([nn, dd]), vec(x, "x"))


# ---------------------------------------------------------------- IIR / FIR design

def _half_roots(q, order):
    """Roots of a symmetric Laurent polynomial that lie inside the unit circle, with multiple
    unit-circle roots (numerically split into a cloud) collapsed to half their multiplicity."""
    roots = np.roots(q)
    near = np.abs(np.abs(roots) - 1) < 0.06
    cand, rest = roots[near], list(roots[~near])
    collapsed = []
    if cand.size >= 4:
        cand = cand[np.argsort(np.angle(cand))]
        ang = np.angle(cand)
        start = 0
        for i in range(1, cand.size + 1):
            if i == cand.size or ang[i] - ang[i - 1] > 0.06:
                part = cand[start:i]
                if part.size >= 4:
                    collapsed += [np.exp(1j * ang[start:i].mean())] * (part.size // 2)
                else:
                    rest += list(part)
                start = i
    else:
        rest += list(cand)
    rest = np.array(rest, dtype=complex)
    rest = rest[np.argsort(np.abs(rest), kind="stable")][:order - len(collapsed)]
    return np.concatenate((rest, np.array(collapsed, dtype=complex)))


def yulewalk(n, f, m):
    """IIR filter whose magnitude approximates a piecewise-linear target; returns (b, a).

    f lists increasing frequencies from 0 to 1 (Nyquist=1), m the desired magnitudes. The
    denominator comes from modified Yule-Walker equations on the target autocorrelation, the
    numerator from spectral factorisation (roots reflected into the unit circle if needed).

    Example: b, a = yulewalk(8, [0, 0.4, 0.5, 1], [1, 1, 0, 0])
    """
    order = whole(n, 1, "n")
    fv, mv = vec(f, "f"), vec(m, "m")
    if fv.size != mv.size or fv.size < 2 or fv[0] != 0 or fv[-1] != 1 or np.any(np.diff(fv) < 0) or np.any(mv < 0):
        raise ValueError("f must rise from 0 to 1 and m must be nonnegative with the same length")
    fv = fv.copy()
    for i in range(1, fv.size):
        if fv[i] <= fv[i - 1] and i < fv.size - 1:
            fv[i] = fv[i - 1] + 1e-6
    npt = 1024
    grid = np.linspace(0, 1, npt)
    target = np.interp(grid, fv, mv) ** 2
    full = np.concatenate((target, target[-2:0:-1]))
    r = np.fft.ifft(full).real
    rows = min(4 * order, r.size // 4)
    k = np.arange(order + 1, order + 1 + rows)
    lhs = r[np.abs(k[:, None] - np.arange(1, order + 1)[None, :])]
    a_tail = np.linalg.lstsq(lhs, -r[k], rcond=None)[0]
    a = np.concatenate(([1.0], a_tail))
    roots = np.roots(a)
    if np.any(np.abs(roots) >= 1):
        roots = np.where(np.abs(roots) >= 1, 1 / np.conj(roots), roots)
        a = np.real(np.poly(roots))
    reach = 3 * order + 2
    sym = np.concatenate((r[reach:0:-1], r[:reach + 1]))
    q_full = np.convolve(sym, np.convolve(a, a[::-1]))
    centre = reach + order
    q = q_full[centre - order:centre + order + 1]
    broots = _half_roots(q, order)
    poly = np.real(np.poly(broots))
    w = np.linspace(0, np.pi, 128)
    lag = np.arange(-order, order + 1)
    qw = np.real(np.exp(-1j * w[:, None] * lag[None, :]) @ q)
    pw = np.abs(np.exp(-1j * w[:, None] * np.arange(order + 1)[None, :]) @ poly) ** 2
    gain2 = np.sum(qw * pw) / np.sum(pw ** 2)
    if gain2 <= 0:
        raise ValueError("Target magnitude cannot be realised at this order")
    return np.sqrt(gain2) * poly, a


def _elliptic_halfband_attenuation(order, wp):
    k = np.tan(np.pi * wp / 2) ** 2
    big_k = _sp.ellipk(k * k)
    u = (2 * np.arange(1, (order - 1) // 2 + 1) - 1) * big_k / order
    sn = _sp.ellipj(u, k * k)[0]
    k1 = k ** order * np.prod(sn ** 4)
    return 10 * np.log10(1 + k1), 10 * np.log10(1 + 1 / k1)


def designHalfbandIIR(*, TransitionWidth, StopbandAttenuation=None, Order=None, SampleRate=None):
    """Elliptic halfband lowpass; returns (b, a) of odd order with power-complementary responses.

    TransitionWidth is the gap between passband and stopband edge (Nyquist=1 unless SampleRate
    is given). Give either Order (odd) or StopbandAttenuation in dB (the smallest odd order that
    reaches it is used). Passband ripple follows from the halfband symmetry.

    Example: b, a = designHalfbandIIR(TransitionWidth=0.2, StopbandAttenuation=60)
    """
    tw = positive(TransitionWidth, "TransitionWidth")
    if SampleRate is not None:
        tw = tw / (rate(SampleRate, "SampleRate") / 2)
    if tw >= 1:
        raise ValueError("TransitionWidth must be smaller than the Nyquist frequency")
    if (Order is None) == (StopbandAttenuation is None):
        raise ValueError("Give exactly one of Order and StopbandAttenuation")
    wp = 0.5 - tw / 2
    if Order is not None:
        order = whole(Order, 3, "Order")
        if order % 2 == 0:
            raise ValueError("Order must be odd")
    else:
        target = positive(StopbandAttenuation, "StopbandAttenuation")
        order = 3
        while _elliptic_halfband_attenuation(order, wp)[1] < target:
            order += 2
            if order > 41:
                raise ValueError("StopbandAttenuation is too large for this TransitionWidth")
    rp, rs = _elliptic_halfband_attenuation(order, wp)
    b, a = _sig.ellip(order, rp, rs, wp, output="ba")
    return b, a


def designMultirateFIR(InterpolationFactor, DecimationFactor=1, HalfPolyphaseLength=12, StopbandAttenuation=80):
    """Kaiser-window lowpass for rational sample-rate change by L/M; returns the taps.

    The cutoff is 1/max(L, M) of the Nyquist frequency of the interpolated rate, the length is
    2*HalfPolyphaseLength*max(L, M)+1, and the passband gain equals L.

    Example: h = designMultirateFIR(3, 2, 8, 60)
    """
    up = whole(InterpolationFactor, 1, "InterpolationFactor")
    down = whole(DecimationFactor, 1, "DecimationFactor")
    half = whole(HalfPolyphaseLength, 1, "HalfPolyphaseLength")
    att = positive(StopbandAttenuation, "StopbandAttenuation")
    big = max(up, down)
    if big == 1:
        return np.array([1.0])
    taps = 2 * half * big + 1
    return up * _sig.firwin(taps, 1.0 / big, window=("kaiser", _sig.kaiser_beta(att)))


def designFracDelayFIR(FD, Order=3):
    """Lagrange fractional-delay FIR of the given order; returns Order+1 taps.

    The total delay is floor(Order/2)+FD samples, so FD in [0, 1) keeps it near the middle of
    the filter. Polynomials up to degree Order are delayed exactly.

    Example: h = designFracDelayFIR(0.3, 3)
    """
    fd = scalar(FD, "FD")
    n = whole(Order, 1, "Order")
    delay = n // 2 + fd
    k = np.arange(n + 1)
    h = np.ones(n + 1)
    for i in k:
        for m in k:
            if m != i:
                h[i] *= (delay - m) / (i - m)
    return h


def firlp2hp(b):
    """Highpass FIR from a lowpass FIR by the substitution z -> -z (alternating tap signs).

    The response is mirrored about a quarter of the sampling rate.

    Example: h = firlp2hp([0.25, 0.5, 0.25])
    """
    v = vec(b, "b")
    return v * (-1.0) ** np.arange(v.size)


def iirpowcomp(b, a=1.0):
    """Power-complementary partner of an IIR filter; returns (b, a, bc) with |b/a|^2+|bc/a|^2=1.

    The partner shares the denominator. The input magnitude must not exceed 1 anywhere on the
    unit circle; the partner's numerator is obtained by spectral factorisation.

    Example: b, a = butter(2, 0.3); b2, a2, bc = iirpowcomp(b, a)
    """
    bb, aa = vec(b, "b"), vec(a, "a")
    order = max(bb.size, aa.size) - 1
    if order < 1 or aa[0] == 0:
        raise ValueError("a must start with a nonzero value and the filter order must be at least 1")
    bb = np.concatenate((bb, np.zeros(order + 1 - bb.size)))
    aa = np.concatenate((aa, np.zeros(order + 1 - aa.size)))
    w = np.linspace(0, np.pi, 4096)
    e = np.exp(-1j * w[:, None] * np.arange(order + 1)[None, :])
    peak = np.max(np.abs(e @ bb) / np.abs(e @ aa))
    if peak > 1 + 1e-6:
        raise ValueError("The magnitude response must not exceed 1")
    q = np.convolve(aa, aa[::-1]) - np.convolve(bb, bb[::-1])
    roots = _half_roots(q, order)
    poly = np.real(np.poly(roots))
    lag = np.arange(-order, order + 1)
    qw = np.real(np.exp(-1j * w[:, None] * lag[None, :]) @ q)
    pw = np.abs(e @ poly) ** 2
    gain2 = np.sum(qw * pw) / np.sum(pw ** 2)
    if gain2 < 0:
        raise ValueError("No power-complementary partner exists")
    return bb, aa, np.sqrt(gain2) * poly


# ---------------------------------------------------------------- weighting, crossover, equalisers

_A_POLES = (20.598997, 20.598997, 107.65265, 737.86223, 12194.217, 12194.217)


def weightingFilter(Weighting, fs):
    """Second-order sections of a standard frequency weighting; returns an L-by-6 matrix.

    Weighting is 'A-weighting', 'B-weighting', 'C-weighting' (bilinear transform of the analogue
    curves, 0 dB at 1 kHz) or 'K-weighting' (two-stage shelf plus highpass for loudness).

    Example: sos = weightingFilter('A-weighting', 48000)
    """
    kind = str(Weighting).lower().replace(" ", "")
    fs = rate(fs)
    if kind in ("k-weighting", "k"):
        vh = 10 ** (3.999843853973347 / 20)
        vb = vh ** 0.4996667741545416
        k = np.tan(np.pi * 1681.974450955533 / fs)
        q = 0.7071752369554196
        a0 = 1 + k / q + k * k
        s1 = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
              1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
        k = np.tan(np.pi * 38.13547087602444 / fs)
        q = 0.5003270373238773
        a0 = 1 + k / q + k * k
        s2 = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
        return np.array([s1, s2])
    poles_hz = {"a-weighting": _A_POLES,
                "b-weighting": (20.598997, 20.598997, 158.48932, 12194.217, 12194.217),
                "c-weighting": (20.598997, 20.598997, 12194.217, 12194.217)}
    zeros_count = {"a-weighting": 4, "b-weighting": 3, "c-weighting": 2}
    if kind not in poles_hz:
        raise ValueError("Weighting must be 'A-weighting', 'B-weighting', 'C-weighting' or 'K-weighting'")
    if fs < 20000:
        raise ValueError("fs must be at least 20 kHz for the analogue-derived weightings")
    p = -2 * np.pi * np.array(poles_hz[kind])
    z = np.zeros(zeros_count[kind])
    zd, pd, kd = _sig.bilinear_zpk(z, p, 1.0, fs)
    sos = _sig.zpk2sos(zd, pd, kd)
    w = 2 * np.pi * 1000 / fs
    h = 1.0
    for s in sos:
        zinv = np.exp(-1j * w)
        h *= (s[0] + s[1] * zinv + s[2] * zinv ** 2) / (s[3] + s[4] * zinv + s[5] * zinv ** 2)
    sos[0, :3] /= abs(h)
    return sos


def crossoverFilter(x, fs, frequencies, *, CrossoverSlope=24):
    """Split a signal into bands with Linkwitz-Riley crossovers; returns an N-by-(bands) matrix.

    frequencies are the increasing crossover points in Hz; CrossoverSlope is 24, 48 or 72 dB per
    octave. Lower bands pass through allpass compensation so the bands add up to a flat magnitude.

    Example: y = crossoverFilter(sin(linspace(0, 200, 2000)), 8000, [500, 2000])
    """
    v = vec(x, "x")
    fs = rate(fs)
    fr = np.atleast_1d(vec(frequencies, "frequencies"))
    if np.any(fr <= 0) or np.any(fr >= fs / 2) or np.any(np.diff(fr) <= 0):
        raise ValueError("frequencies must increase and lie strictly between 0 and fs/2")
    slope = scalar(CrossoverSlope, "CrossoverSlope")
    if slope not in (24, 48, 72):
        raise ValueError("CrossoverSlope must be 24, 48 or 72")
    m = int(slope // 12)

    def lr(f, kind):
        sos = _sig.butter(m, f, btype=kind, fs=fs, output="sos")
        return np.vstack([sos, sos])

    bands = []
    rest = v
    for j, f in enumerate(fr):
        low = _sig.sosfilt(lr(f, "low"), rest)
        high = _sig.sosfilt(lr(f, "high"), rest)
        for i in range(len(bands)):
            bands[i] = _sig.sosfilt(lr(f, "low"), bands[i]) + _sig.sosfilt(lr(f, "high"), bands[i])
        bands.append(low)
        rest = high
    bands.append(rest)
    return np.column_stack(bands)


# ---------------------------------------------------------------- octave and gammatone banks

def _octave_centres(bands):
    return lambda k: 1000 * 10 ** (0.3 * (k / bands if bands % 2 else (2 * k + 1) / (2 * bands)))


def _band_sos(fc, fs, bands, order):
    lo, hi = fc * 10 ** (-0.3 / (2 * bands)), fc * 10 ** (0.3 / (2 * bands))
    if hi >= fs / 2:
        raise ValueError("The upper band edge must stay below fs/2")
    return _sig.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


def octaveFilter(x, fs, CenterFrequency, *, BandsPerOctave=1, FilterOrder=2):
    """Filter a signal with one octave or fractional-octave Butterworth bandpass.

    Band edges are CenterFrequency*10^(+-0.3/(2*BandsPerOctave)); FilterOrder is the order per band edge (the
    bandpass has twice as many poles). No zero-phase processing is applied.

    Example: y = octaveFilter(sin(linspace(0, 600, 4800)), 8000, 1000)
    """
    bands = whole(BandsPerOctave, 1, "BandsPerOctave")
    order = whole(FilterOrder, 1, "FilterOrder")
    fc = positive(CenterFrequency, "CenterFrequency")
    return _sig.sosfilt(_band_sos(fc, rate(fs), bands, order), vec(x, "x"))


def _octave_grid(fs, bands, frange):
    lo, hi = (20.0, min(20000.0, fs / 2)) if frange is None else tuple(vec(frange, "FrequencyRange")[:2])
    if not 0 < lo < hi:
        raise ValueError("FrequencyRange must be increasing and positive")
    centre = _octave_centres(bands)
    cf = []
    for k in range(-60 * bands, 60 * bands):
        f = centre(k)
        if lo <= f <= hi and f * 10 ** (0.3 / (2 * bands)) < fs / 2:
            cf.append(f)
    if not cf:
        raise ValueError("No band fits into FrequencyRange")
    return np.array(cf)


def octaveFilterBank(x, fs, *, BandsPerOctave=1, FrequencyRange=None, FilterOrder=2):
    """Octave or fractional-octave filter bank; returns (y, cf) with one column of y per band.

    Centre frequencies follow the base-10 grid around 1 kHz inside FrequencyRange (default
    20 Hz to min(20 kHz, fs/2)); only bands whose upper edge is below fs/2 are used.

    Example: y, cf = octaveFilterBank(sin(linspace(0, 600, 4800)), 8000)
    """
    fs = rate(fs)
    bands = whole(BandsPerOctave, 1, "BandsPerOctave")
    order = whole(FilterOrder, 1, "FilterOrder")
    v = vec(x, "x")
    cf = _octave_grid(fs, bands, FrequencyRange)
    y = np.column_stack([_sig.sosfilt(_band_sos(f, fs, bands, order), v) for f in cf])
    return y, cf


def gammatoneFilterBank(x, fs, *, FrequencyRange=None, NumFilters=16):
    """Fourth-order gammatone filter bank on an ERB-rate grid; returns (y, cf).

    Centres are equally spaced on the ERB-rate scale between the two FrequencyRange limits
    (default 50 Hz to 0.9*fs/2). y has one column per filter.

    Example: y, cf = gammatoneFilterBank(sin(linspace(0, 600, 4000)), 8000, NumFilters=6)
    """
    fs = rate(fs)
    v = vec(x, "x")
    n = whole(NumFilters, 1, "NumFilters")
    lo, hi = (50.0, 0.9 * fs / 2) if FrequencyRange is None else tuple(vec(FrequencyRange, "FrequencyRange")[:2])
    if not 0 < lo < hi < fs / 2:
        raise ValueError("FrequencyRange must satisfy 0 < low < high < fs/2")
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    cf = inv(np.linspace(erb(lo), erb(hi), n)) if n > 1 else np.array([lo])
    cols = []
    for f in cf:
        b, a = _sig.gammatone(f, "iir", fs=fs)
        cols.append(_sig.lfilter(b, a, v))
    return np.column_stack(cols), cf


# ---------------------------------------------------------------- dynamics processors

def _level_db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def _smooth(target, fs, attack, release, rising_is_attack):
    out = np.empty_like(target)
    a_att, a_rel = np.exp(-1 / (max(attack, 1e-9) * fs)), np.exp(-1 / (max(release, 1e-9) * fs))
    prev = 0.0
    for i, t in enumerate(target):
        use_attack = (t > prev) if rising_is_attack else (t < prev)
        c = a_att if use_attack else a_rel
        prev = c * prev + (1 - c) * t
        out[i] = prev
    return out


def _dyn_args(x, fs, thr, knee, attack, release, makeup):
    v = vec(x, "x")
    fs = rate(fs)
    t = scalar(thr, "Threshold")
    w = scalar(knee, "KneeWidth")
    if w < 0:
        raise ValueError("KneeWidth must not be negative")
    at, rt = scalar(attack, "AttackTime"), scalar(release, "ReleaseTime")
    if at < 0 or rt < 0:
        raise ValueError("AttackTime and ReleaseTime must not be negative")
    return v, fs, t, w, at, rt, scalar(makeup, "MakeUpGain")


def _compress(x, fs, thr, ratio, knee, attack, release, makeup):
    v, fs, t, w, at, rt, mk = _dyn_args(x, fs, thr, knee, attack, release, makeup)
    r = float(ratio)
    if not r >= 1:
        raise ValueError("Ratio must be at least 1")
    over = _level_db(v) - t
    slope = 1 / r - 1
    if w > 0:
        gain = np.where(over > w / 2, slope * over, np.where(over >= -w / 2, slope * (over + w / 2) ** 2 / (2 * w), 0.0))
    else:
        gain = np.where(over > 0, slope * over, 0.0)
    g = _smooth(gain, fs, at, rt, rising_is_attack=False) + mk
    return v * 10 ** (g / 20), g


def compressor(x, fs, *, Threshold=-10, Ratio=5, KneeWidth=0, AttackTime=0.05, ReleaseTime=0.2, MakeUpGain=0):
    """Feed-forward dynamic range compressor; returns (y, g) with the applied gain g in dB.

    Levels above Threshold (dB re full scale) are reduced by 1/Ratio, with an optional quadratic
    soft knee of KneeWidth dB. Gain reduction is smoothed by one-pole attack/release filters
    (times in seconds); MakeUpGain (dB) is added afterwards.

    Example: y, g = compressor(0.5*ones(1, 2000), 8000, Threshold=-20, Ratio=4, AttackTime=0.005)
    """
    return _compress(x, fs, Threshold, scalar(Ratio, "Ratio"), KneeWidth, AttackTime, ReleaseTime, MakeUpGain)


def limiter(x, fs, *, Threshold=-10, KneeWidth=0, AttackTime=0.005, ReleaseTime=0.05, MakeUpGain=0):
    """Peak limiter (compressor with infinite ratio); returns (y, g) with gain g in dB.

    Levels above Threshold are pulled back to it after the attack/release smoothing.

    Example: y, g = limiter(ones(1, 2000), 8000, Threshold=-10, AttackTime=0.002)
    """
    return _compress(x, fs, Threshold, np.inf, KneeWidth, AttackTime, ReleaseTime, MakeUpGain)


def noiseGate(x, fs, *, Threshold=-40, HysteresisWidth=0, AttackTime=0.01, ReleaseTime=0.1, HoldTime=0.0):
    """Noise gate; returns (y, g) with linear gain g between 0 and 1.

    The level is a peak envelope (20 ms decay). The gate opens above Threshold (dB), closes below
    Threshold-HysteresisWidth after HoldTime seconds, and its gain ramps with one-pole
    attack/release times.

    Example: y, g = noiseGate(0.001*ones(1, 4000), 8000, Threshold=-30, ReleaseTime=0.005)
    """
    v, fs, t, h, at, rt, _ = _dyn_args(x, fs, Threshold, HysteresisWidth, AttackTime, ReleaseTime, 0)
    hold = scalar(HoldTime, "HoldTime")
    if hold < 0:
        raise ValueError("HoldTime must not be negative")
    decay = np.exp(-1 / (0.02 * fs))
    env = np.empty(v.size)
    prev = 0.0
    for i, s in enumerate(np.abs(v)):
        prev = max(s, prev * decay)
        env[i] = prev
    lvl = 20 * np.log10(np.maximum(env, 1e-12))
    hold_n = int(round(hold * fs))
    state, counter = False, 0
    target = np.empty(v.size)
    for i, level in enumerate(lvl):
        if level > t:
            state, counter = True, hold_n
        elif level < t - h and state:
            if counter > 0:
                counter -= 1
            else:
                state = False
        target[i] = 1.0 if state else 0.0
    g = _smooth(target, fs, at, rt, rising_is_attack=True)
    return v * g, g
