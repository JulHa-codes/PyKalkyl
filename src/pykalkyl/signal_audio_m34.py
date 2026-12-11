"""Audio features, level and loudness measurement, pitch, time/pitch modification and acoustic helpers."""

import itertools
from math import factorial

import numpy as np
from scipy import fft as _fft
from scipy import signal as _sig
from scipy import special as _sp

from .audio_features import _triangles
from .signal_filters_m34 import weightingFilter
from .signal_util_m34 import hann, positive, rate, scalar, vec, whole, real_matrix


# ---------------------------------------------------------------- auditory scales and cepstra

_SCALES = {
    "mel": (lambda f: 2595 * np.log10(1 + f / 700), lambda m: 700 * (10 ** (m / 2595) - 1)),
    "bark": (lambda f: 26.81 * f / (1960 + f) - 0.53, lambda z: 1960 * (z + 0.53) / (26.28 - z)),
    "erb": (lambda f: 21.4 * np.log10(1 + 0.00437 * f), lambda e: (10 ** (e / 21.4) - 1) / 0.00437),
    "log": (lambda f: np.log10(f), lambda s: 10 ** s),
}


def designAuditoryFilterBank(fs, *, FFTLength=1024, FrequencyScale="mel", NumBands=32, FrequencyRange=None,
                             Normalization="bandwidth"):
    """Spectral weighting matrix on an auditory frequency scale; returns (fb, cf).

    fb has size (NumBands, FFTLength//2+1) and multiplies one-sided power spectra. FrequencyScale
    'mel', 'bark' or 'log' gives triangles whose corners are equally spaced on that scale
    (cf are the peaks); 'erb' gives gammatone-shaped magnitudes (1+((f-fc)/b)^2)^-2 with
    b = 1.019*ERB(fc) at equally spaced ERB-rate centres. Normalization 'none' (peak 1),
    'bandwidth' (divided by the triangle width, or the ERB) or 'area' (unit area).

    Example: fb, cf = designAuditoryFilterBank(16000, FFTLength=512, NumBands=20)
    """
    fs = rate(fs)
    nfft = whole(FFTLength, 8, "FFTLength")
    nb = whole(NumBands, 1, "NumBands")
    kind = str(FrequencyScale).lower()
    if kind not in _SCALES:
        raise ValueError("FrequencyScale must be 'mel', 'bark', 'erb' or 'log'")
    norm = str(Normalization).lower()
    if norm not in ("none", "bandwidth", "area"):
        raise ValueError("Normalization must be 'none', 'bandwidth' or 'area'")
    default_lo = 20.0 if kind == "log" else 0.0
    lo, hi = (default_lo, fs / 2) if FrequencyRange is None else tuple(vec(FrequencyRange, "FrequencyRange")[:2])
    if not (0 <= lo < hi <= fs / 2) or (kind == "log" and lo <= 0):
        raise ValueError("FrequencyRange must satisfy 0 <= low < high <= fs/2 (low > 0 for 'log')")
    to_scale, from_scale = _SCALES[kind]
    f = np.arange(nfft // 2 + 1) * fs / nfft
    if kind == "erb":
        cf = from_scale(np.linspace(to_scale(lo), to_scale(hi), nb))
        erb = 24.7 * (4.37 * cf / 1000 + 1)
        b = 1.019 * erb
        fb = (1 + ((f[None, :] - cf[:, None]) / b[:, None]) ** 2) ** -2
        if norm == "bandwidth":
            fb = fb / erb[:, None]
        elif norm == "area":
            fb = fb / np.trapezoid(fb, f, axis=1)[:, None]
        return fb, cf
    edges = from_scale(np.linspace(to_scale(lo), to_scale(hi), nb + 2))
    if kind != "log":
        edges[0] = max(edges[0], 0.0)
    return _triangles(f, edges, norm), edges[1:-1]


def _delta_rows(m, length):
    width = length // 2
    weights = np.arange(-width, width + 1, dtype=float)
    padded = np.pad(m, ((width, width), (0, 0)), mode="edge")
    out = np.zeros_like(m)
    for k, w in enumerate(weights):
        out += w * padded[k:k + m.shape[0]]
    return out / (weights @ weights)


def _cepstrum(bands, ncoef, rectification, delta_len):
    if rectification == "log":
        floor = np.maximum(np.finfo(float).tiny, np.finfo(float).eps * bands.max(axis=1, keepdims=True))
        rect = np.log(np.maximum(bands, floor))
    elif rectification == "cubic-root":
        rect = np.cbrt(bands)
    else:
        raise ValueError("Rectification must be 'log' or 'cubic-root'")
    coef = _fft.dct(rect, type=2, norm="ortho", axis=1)[:, :ncoef]
    d = _delta_rows(coef, delta_len)
    return coef, d, _delta_rows(d, delta_len)


def _delta_length(value):
    n = whole(value, 3, "DeltaWindowLength")
    if n % 2 == 0:
        raise ValueError("DeltaWindowLength must be odd")
    return n


def cepstralCoefficients(x, *, NumCoeffs=13, Rectification="log", DeltaWindowLength=9):
    """Cepstral coefficients of band energies; returns (coeffs, delta, deltaDelta).

    x is a bands-by-frames matrix (a vector counts as one frame) of nonnegative energies. After
    log (or cube-root) compression a type-II orthonormal DCT over the bands is taken and the first
    NumCoeffs values are kept (frames-by-coefficients). Deltas use a regression window of
    DeltaWindowLength frames with edge replication.

    Example: c, d, dd = cepstralCoefficients([[1, 2, 3], [4, 5, 6], [2, 2, 2], [1, 3, 5]], NumCoeffs=3)
    """
    m = real_matrix(x, "x")
    m = m.reshape(-1, 1) if m.ndim == 1 else m
    if np.any(m < 0):
        raise ValueError("x must contain nonnegative energies")
    n = whole(NumCoeffs, 1, "NumCoeffs")
    if n > m.shape[0]:
        raise ValueError("NumCoeffs must not exceed the number of bands")
    return _cepstrum(m.T, n, Rectification, _delta_length(DeltaWindowLength))


def gtcc(x, fs, *, Window=None, OverlapLength=None, NumCoeffs=13, FFTLength=None, NumBands=32,
         FrequencyRange=None, DeltaWindowLength=9, LogEnergy="append"):
    """Gammatone cepstral coefficients per frame; returns (coeffs, delta, deltaDelta, loc).

    Frames (Hann, default 30 ms with 20 ms overlap) give power spectra that are weighted by an ERB
    gammatone bank (NumBands bands, default range 50 Hz to fs/2), log-compressed and transformed
    by an orthonormal DCT. LogEnergy 'append' puts the frame log energy in front, 'replace' uses
    it instead of the first coefficient, 'ignore' drops it. loc holds the 1-based end sample of
    every frame.

    Example: c, d, dd, loc = gtcc(sin(linspace(0, 400, 4000)), 8000, NumCoeffs=6, NumBands=16)
    """
    v = vec(x, "x")
    fs = rate(fs)
    if Window is None:
        win = hann(int(round(0.03 * fs)))
    elif np.asarray(Window).size == 1:
        win = hann(whole(Window, 2, "Window"))
    else:
        win = vec(Window, "Window")
    ov = int(round(0.02 * fs)) if OverlapLength is None else whole(OverlapLength, 0, "OverlapLength")
    if ov >= win.size or v.size < win.size:
        raise ValueError("OverlapLength must be smaller than the window and x at least one window long")
    hop = win.size - ov
    nfft = win.size if FFTLength is None else whole(FFTLength, win.size, "FFTLength")
    ncoef = whole(NumCoeffs, 1, "NumCoeffs")
    mode = str(LogEnergy).lower()
    if mode not in ("append", "replace", "ignore"):
        raise ValueError("LogEnergy must be 'append', 'replace' or 'ignore'")
    starts = np.arange(0, v.size - win.size + 1, hop)
    frames = v[starts[:, None] + np.arange(win.size)[None, :]] * win
    power = np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2
    bank, _ = designAuditoryFilterBank(fs, FFTLength=nfft, FrequencyScale="erb", NumBands=whole(NumBands, 2, "NumBands"),
                                       FrequencyRange=[50.0, fs / 2] if FrequencyRange is None else FrequencyRange,
                                       Normalization="area")
    if ncoef > bank.shape[0]:
        raise ValueError("NumCoeffs must not exceed NumBands")
    coef, delta, dd = _cepstrum(power @ bank.T, ncoef, "log", _delta_length(DeltaWindowLength))
    if mode != "ignore":
        energy = np.log(np.maximum(np.sum(frames ** 2, axis=1), np.finfo(float).tiny))[:, None]
        coef = np.concatenate((energy, coef[:, 1 if mode == "replace" else 0:]), axis=1)
        delta = _delta_rows(coef, _delta_length(DeltaWindowLength))
        dd = _delta_rows(delta, _delta_length(DeltaWindowLength))
    return coef, delta, dd, starts + win.size


def acousticSharpness(specificLoudness, *, Method="zwicker"):
    """Sharpness in acum from a specific-loudness distribution over the Bark axis.

    specificLoudness holds values on equally spaced Bark bands (band k sits at (k+1)*24/count Bark;
    a matrix gives one column per time frame). S = 0.11 * sum(N' g z dz)/sum(N' dz) with the
    weighting g of 'zwicker' (1 up to 15.8 Bark, then exponential growth), 'vonbismarck' (1 up to
    15 Bark) or 'aures' (loudness dependent).

    Example: s = acousticSharpness([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    """
    n = real_matrix(specificLoudness, "specificLoudness")
    if np.any(n < 0):
        raise ValueError("specificLoudness must be nonnegative")
    single = n.ndim == 1
    n = n.reshape(-1, 1) if single else n
    if n.shape[0] < 2:
        raise ValueError("At least two Bark bands are required")
    dz = 24.0 / n.shape[0]
    z = (np.arange(n.shape[0]) + 1) * dz
    method = str(Method).lower()
    total = n.sum(axis=0) * dz
    if method == "zwicker":
        g = np.where(z < 15.8, 1.0, 0.15 * np.exp(0.42 * (z - 15.8)) + 0.85)[:, None] * np.ones((1, n.shape[1]))
    elif method == "vonbismarck":
        g = np.where(z < 15, 1.0, 0.2 * np.exp(0.308 * (z - 15)) + 0.8)[:, None] * np.ones((1, n.shape[1]))
    elif method == "aures":
        with np.errstate(divide="ignore", invalid="ignore"):
            g = 0.078 * (np.exp(0.171 * z)[:, None] / z[:, None]) * (total / np.log(0.05 * total + 1))[None, :]
        g = np.nan_to_num(g)
    else:
        raise ValueError("Method must be 'zwicker', 'vonbismarck' or 'aures'")
    num = (n * g * z[:, None]).sum(axis=0) * dz
    out = np.divide(0.11 * num, total, out=np.zeros_like(total), where=total > 0)
    return float(out[0]) if single else out


# ---------------------------------------------------------------- level and loudness

def splMeter(x, fs, *, FrequencyWeighting="A", TimeWeighting="fast"):
    """Sound pressure level meter for a pressure signal in Pa; returns (Lt, Leq, Lpeak, Lmax) in dB.

    The signal is weighted ('A', 'C' or 'Z' = none), squared and averaged with an exponential
    time constant ('fast' 0.125 s, 'slow' 1 s) to give Lt per sample (reference 20 uPa); Leq is the
    equivalent level of the weighted signal, Lpeak the peak level, Lmax the maximum of Lt.

    Example: lt, leq, lpk, lmax = splMeter(sin(2*pi()*1000*linspace(0, 0.499, 24000)), 48000)
    """
    v = vec(x, "x")
    fs = rate(fs)
    fw = str(FrequencyWeighting).upper()
    if fw == "Z":
        w = v
    elif fw in ("A", "C"):
        w = _sig.sosfilt(weightingFilter(fw + "-weighting", fs), v)
    else:
        raise ValueError("FrequencyWeighting must be 'A', 'C' or 'Z'")
    tau = {"fast": 0.125, "slow": 1.0}.get(str(TimeWeighting).lower())
    if tau is None:
        raise ValueError("TimeWeighting must be 'fast' or 'slow'")
    a = np.exp(-1 / (tau * fs))
    ms = _sig.lfilter([1 - a], [1, -a], w ** 2)
    p0 = 20e-6
    tiny = 1e-300
    lt = 10 * np.log10(np.maximum(ms, tiny) / p0 ** 2)
    return (lt, 10 * np.log10(max(np.mean(w ** 2), tiny) / p0 ** 2),
            20 * np.log10(max(np.max(np.abs(w)), tiny) / p0), float(lt.max()))


def _blocks(power, size, hop):
    starts = np.arange(0, power.shape[0] - size + 1, hop)
    cum = np.vstack([np.zeros((1, power.shape[1])), np.cumsum(power, axis=0)])
    return (cum[starts + size] - cum[starts]) / size


def loudnessMeter(x, fs, *, ChannelWeights=None):
    """Programme loudness in LUFS and LU; returns (momentary, shortterm, integrated, range, peak).

    K-weighted mean squares are summed over channels (columns, optional ChannelWeights, default
    all 1) and mapped with -0.691+10*log10(.). momentary uses 400 ms blocks, shortterm 3 s blocks,
    both every 100 ms. integrated applies the -70 LUFS absolute gate and a gate 10 LU below the
    gated mean; range is the 10th to 95th percentile spread of short-term values after the -70 and
    -20 LU gates (0 when shorter than 3 s). peak is the 4x oversampled peak in dB.

    Example: m, s, i, r, p = loudnessMeter(0.1*sin(2*pi()*997*linspace(0, 4.999, 240000)), 48000)
    """
    d = real_matrix(x, "x")
    d = d.reshape(-1, 1) if d.ndim == 1 else d
    fs = rate(fs)
    gains = np.ones(d.shape[1]) if ChannelWeights is None else vec(ChannelWeights, "ChannelWeights")
    if gains.size != d.shape[1]:
        raise ValueError("ChannelWeights needs one entry per channel")
    size, hop = int(round(0.4 * fs)), int(round(0.1 * fs))
    if d.shape[0] < size:
        raise ValueError("x must be at least 400 ms long")
    sos = weightingFilter("K-weighting", fs)
    weighted = _sig.sosfilt(sos, d, axis=0)
    power = weighted ** 2
    mom = _blocks(power, size, hop) @ gains
    lufs = lambda e: -0.691 + 10 * np.log10(np.maximum(e, 1e-300))
    momentary = lufs(mom)
    big = int(round(3 * fs))
    short_e = _blocks(power, big, hop) @ gains if d.shape[0] >= big else np.zeros(0)
    shortterm = lufs(short_e)
    keep = momentary > -70
    if keep.any():
        rel = lufs(mom[keep].mean()) - 10
        keep &= momentary > rel
    integrated = float(lufs(mom[keep].mean())) if keep.any() else -np.inf
    lra = 0.0
    if shortterm.size:
        k = shortterm > -70
        if k.any():
            k &= shortterm > lufs(short_e[k].mean()) - 20
            if k.any():
                lra = float(np.percentile(shortterm[k], 95) - np.percentile(shortterm[k], 10))
    over = _sig.resample_poly(d, 4, 1, axis=0)
    peak = 20 * np.log10(max(np.max(np.abs(over)), 1e-300))
    return momentary, shortterm, integrated, lra, float(peak)


# ---------------------------------------------------------------- pitch

def _ncf(frame, lags):
    n = frame.size
    cum = np.concatenate(([0.0], np.cumsum(frame ** 2)))
    out = np.zeros(lags.size)
    for i, tau in enumerate(lags):
        a, b = frame[:n - tau], frame[tau:]
        den = np.sqrt((cum[n - tau]) * (cum[n] - cum[tau]))
        out[i] = np.dot(a, b) / den if den > 0 else 0.0
    return out


def _pitch_frames(x, fs, win_len, overlap):
    v = vec(x, "x")
    fs = rate(fs)
    n = int(round(0.052 * fs)) if win_len is None else whole(win_len, 8, "WindowLength")
    ov = int(round(0.042 * fs)) if overlap is None else whole(overlap, 0, "OverlapLength")
    if ov >= n or v.size < n:
        raise ValueError("OverlapLength must be smaller than the window and x at least one window long")
    starts = np.arange(0, v.size - n + 1, n - ov)
    return v, fs, n, starts


def _pitch_range(Range, fs, n):
    lim = vec(Range, "Range")
    if lim.size != 2 or not 0 < lim[0] < lim[1] < fs / 2:
        raise ValueError("Range must be [low, high] in Hz below fs/2")
    lags = np.arange(int(np.floor(fs / lim[1])), int(np.ceil(fs / lim[0])) + 1)
    if lags.size < 3:
        raise ValueError("Range is too narrow for this sampling rate")
    if lags[-1] >= n - 1:
        raise ValueError("The window is too short for the lowest frequency in Range")
    return lags


def _first_strong_peak(vals):
    """Smallest-lag local maximum within 10 percent of the global maximum."""
    top = vals.max()
    inner = np.nonzero((vals[1:-1] >= vals[:-2]) & (vals[1:-1] > vals[2:]) & (vals[1:-1] >= 0.9 * top))[0] + 1
    return int(inner[0]) if inner.size else int(np.argmax(vals))


def _refine(values, k):
    if 0 < k < values.size - 1:
        a, b, c = values[k - 1], values[k], values[k + 1]
        den = a - 2 * b + c
        if den != 0:
            return k + 0.5 * (a - c) / den
    return float(k)


def pitch(x, fs, *, Method="NCF", Range=(50, 400), WindowLength=None, OverlapLength=None, MedianFilterLength=1):
    """Frame-wise fundamental frequency estimate; returns (f0, loc).

    Method 'NCF' maximises the normalised autocorrelation over the lags of Range (Hz); 'CEP'
    picks the real-cepstrum peak in the same quefrency range. Frames default to 52 ms with 42 ms
    overlap; parabolic interpolation refines the lag; silent frames give 0. MedianFilterLength
    (odd) smooths f0 over frames. loc is the 1-based end sample of each frame.

    Example: f0, loc = pitch(sin(2*pi()*200*linspace(0, 0.499, 4000)), 8000)
    """
    v, fs, n, starts = _pitch_frames(x, fs, WindowLength, OverlapLength)
    method = str(Method).upper()
    if method not in ("NCF", "CEP"):
        raise ValueError("Method must be 'NCF' or 'CEP'")
    lags = _pitch_range(Range, fs, n)
    med = whole(MedianFilterLength, 1, "MedianFilterLength")
    if med % 2 == 0:
        raise ValueError("MedianFilterLength must be odd")
    f0 = np.zeros(starts.size)
    win = np.hamming(n)
    for i, s in enumerate(starts):
        frame = v[s:s + n]
        if not np.any(frame):
            continue
        if method == "NCF":
            vals = _ncf(frame - frame.mean(), lags)
        else:
            spec = np.abs(np.fft.rfft(frame * win, 2 * n))
            cep = np.fft.irfft(np.log(np.maximum(spec, 1e-12)))
            vals = cep[lags]
        k = _first_strong_peak(vals)
        f0[i] = fs / (lags[0] + _refine(vals, k))
    if med > 1:
        f0 = _sig.medfilt(f0, med)
    return f0, starts + n


def harmonicRatio(x, fs, *, Window=None, OverlapLength=None, Range=(50, 400)):
    """Frame-wise harmonic ratio (peak of the normalised autocorrelation); returns (hr, loc).

    Lags between fs/Range[1] and fs/Range[0] are searched; 1 means perfectly periodic, values near
    0 noise. Frames default to 52 ms with 42 ms overlap; silent frames give 0.

    Example: hr, loc = harmonicRatio(sin(2*pi()*200*linspace(0, 0.499, 4000)), 8000)
    """
    v, fs, n, starts = _pitch_frames(x, fs, Window, OverlapLength)
    lags = _pitch_range(Range, fs, n)
    hr = np.array([_ncf(v[s:s + n] - v[s:s + n].mean(), lags).max() if np.any(v[s:s + n]) else 0.0 for s in starts])
    return hr, starts + n


# ---------------------------------------------------------------- processing and measures

def mnru(x, Q, *, seed=None):
    """Signal with multiplicative noise at a given ratio; returns y = x + x*n*10^(-Q/20).

    n is white Gaussian noise of unit variance, so the signal-to-distortion ratio is about Q dB.
    seed makes the noise reproducible.

    Example: y = mnru(sin(linspace(0, 100, 2000)), 20, seed=1)
    """
    v = vec(x, "x")
    q = scalar(Q, "Q")
    noise = np.random.default_rng(seed).standard_normal(v.size)
    return v + v * noise * 10 ** (-q / 20)


def rt60(h, fs, *, Range=(-5, -25)):
    """Reverberation time from an impulse response by backward integration; returns (rt60, edc).

    The Schroeder energy decay curve (dB) is fitted by a line between the first crossings of the
    two Range levels (default -5 and -25 dB) and extrapolated to -60 dB. edc is the decay curve.

    Example: t, edc = rt60(exp(-linspace(0, 1, 8000)*30)*cos(linspace(0, 1500, 8000)), 8000)
    """
    v = vec(h, "h")
    fs = rate(fs)
    hi, lo = scalar(Range[0], "Range"), scalar(Range[1], "Range")
    if not 0 > hi > lo:
        raise ValueError("Range must be two decreasing negative dB levels")
    energy = np.cumsum(v[::-1] ** 2)[::-1]
    if energy[0] <= 0:
        raise ValueError("h has no energy")
    edc = 10 * np.log10(np.maximum(energy / energy[0], 1e-300))
    i0 = np.nonzero(edc <= hi)[0]
    i1 = np.nonzero(edc <= lo)[0]
    if i0.size == 0 or i1.size == 0 or i1[0] - i0[0] < 2:
        raise ValueError("The decay does not span the requested range")
    idx = np.arange(i0[0], i1[0] + 1)
    slope = np.polyfit(idx / fs, edc[idx], 1)[0]
    return -60 / slope, edc


def stretchAudio(x, factor, *, WindowLength=1024):
    """Time-stretch a signal with a phase vocoder; the output has about factor*len(x) samples.

    Factors above 1 lengthen (slow down) the signal without changing its pitch. A Hann window of
    WindowLength samples with 75 percent analysis overlap is used.

    Example: y = stretchAudio(sin(2*pi()*0.05*linspace(0, 3999, 4000)), 1.5, WindowLength=256)
    """
    v = vec(x, "x")
    r = positive(factor, "factor")
    n = whole(WindowLength, 16, "WindowLength")
    ha = n // 4
    hs = max(1, int(round(ha * r)))
    win = hann(n)
    padded = np.concatenate((v, np.zeros(n)))
    starts = np.arange(0, padded.size - n + 1, ha)
    spec = np.fft.rfft(padded[starts[:, None] + np.arange(n)[None, :]] * win, axis=1)
    omega = 2 * np.pi * np.arange(n // 2 + 1) / n
    mag, ph = np.abs(spec), np.angle(spec)
    out = np.zeros((starts.size - 1) * hs + n)
    norm = np.zeros_like(out)
    syn = ph[0].copy()
    bins = np.arange(mag.shape[1])
    for m in range(starts.size):
        if m > 0:
            dphi = ph[m] - ph[m - 1] - omega * ha
            dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
            step = syn + (omega + dphi / ha) * hs
            m_ = mag[m]
            peaks = np.nonzero((m_[1:-1] > m_[:-2]) & (m_[1:-1] >= m_[2:]))[0] + 1
            if peaks.size:
                # identity phase locking: bins follow the nearest spectral peak
                edges = (peaks[:-1] + peaks[1:]) / 2
                owner = peaks[np.searchsorted(edges, bins)]
                syn = step[owner] + (ph[m] - ph[m][owner])
            else:
                syn = step
        frame = np.fft.irfft(mag[m] * np.exp(1j * syn), n) * win
        out[m * hs:m * hs + n] += frame
        norm[m * hs:m * hs + n] += win ** 2
    out = out / np.maximum(norm, 1e-8)
    length = int(round(v.size * r))
    return out[:length] if out.size >= length else np.pad(out, (0, length - out.size))


def shiftPitch(x, nsemitones, *, WindowLength=1024):
    """Shift the pitch by nsemitones without changing the duration (stretch plus resampling).

    The signal is stretched by r = 2^(nsemitones/12) with the phase vocoder and then resampled back
    to its original length, so all frequencies are multiplied by r.

    Example: y = shiftPitch(sin(2*pi()*0.05*linspace(0, 3999, 4000)), 5, WindowLength=256)
    """
    v = vec(x, "x")
    r = 2 ** (scalar(nsemitones, "nsemitones") / 12)
    return _sig.resample(stretchAudio(v, r, WindowLength=WindowLength), v.size)


def permutationInvariantSISNR(estimate, reference):
    """Best scale-invariant SNR over source permutations; returns (value, perm).

    estimate and reference are N-by-sources matrices. For each assignment the mean-removed SI-SNR
    10*log10(|a*ref|^2/|est-a*ref|^2) is averaged over sources; value is the highest average and
    perm (0-based) tells which estimate column belongs to each reference column.

    Example: v, perm = permutationInvariantSISNR([[1, 0.1], [0, 1], [2, 0.3], [0, 0.9]], [[0.1, 1], [1, 0], [0.3, 2], [0.9, 0]])
    """
    e, r = real_matrix(estimate, "estimate"), real_matrix(reference, "reference")
    e = e.reshape(-1, 1) if e.ndim == 1 else e
    r = r.reshape(-1, 1) if r.ndim == 1 else r
    if e.shape != r.shape or e.shape[1] > 8:
        raise ValueError("estimate and reference must be matrices of equal size with at most 8 sources")
    e, r = e - e.mean(axis=0), r - r.mean(axis=0)

    def si(a, b):
        scale = np.dot(a, b) / max(np.dot(b, b), 1e-300)
        target = scale * b
        return 10 * np.log10(max(np.dot(target, target), 1e-300) / max(np.sum((a - target) ** 2), 1e-300))

    best, perm = -np.inf, None
    for p in itertools.permutations(range(e.shape[1])):
        val = np.mean([si(e[:, p[k]], r[:, k]) for k in range(e.shape[1])])
        if val > best:
            best, perm = val, p
    return float(best), np.array(perm)


def underwaterSoundSpeed(T, S, D):
    """Speed of sound in sea water (m/s) from temperature (deg C), salinity (ppt) and depth (m).

    Nine-term empirical formula c = 1448.96 + 4.591 T - 0.05304 T^2 + 2.374e-4 T^3 + 1.340 (S-35) +
    0.01630 D + 1.675e-7 D^2 - 0.01025 T (S-35) - 7.139e-13 T D^3; inputs broadcast.

    Example: c = underwaterSoundSpeed(25, 35, 1000)
    """
    t, s, d = (np.asarray(a, dtype=float) for a in (T, S, D))
    if not (np.isfinite(t).all() and np.isfinite(s).all() and np.isfinite(d).all()):
        raise ValueError("T, S and D must be finite")
    c = (1448.96 + 4.591 * t - 5.304e-2 * t ** 2 + 2.374e-4 * t ** 3 + 1.340 * (s - 35) + 1.630e-2 * d
         + 1.675e-7 * d ** 2 - 1.025e-2 * t * (s - 35) - 7.139e-13 * t * d ** 3)
    return float(c) if c.ndim == 0 else c


# ---------------------------------------------------------------- ambisonics and layouts

def ambisonicEncoderMatrix(order, azimuth, elevation, *, Normalization="SN3D"):
    """Real spherical-harmonic encoding matrix in ACN order; returns ((order+1)^2, sources).

    azimuth (counter-clockwise from the front) and elevation (up from the horizontal plane) are in
    degrees, one pair per source direction. Normalization is 'SN3D' or 'N3D' (SN3D times
    sqrt(2l+1)). For order 1 and SN3D the rows are 1, sin(az)cos(el), sin(el), cos(az)cos(el).

    Example: y = ambisonicEncoderMatrix(1, [0, 90], [0, 0])
    """
    n = whole(order, 0, "order")
    az = np.atleast_1d(np.radians(vec(azimuth, "azimuth")))
    el = np.atleast_1d(np.radians(vec(elevation, "elevation")))
    if az.size != el.size:
        raise ValueError("azimuth and elevation must have the same length")
    norm = str(Normalization).upper()
    if norm not in ("SN3D", "N3D"):
        raise ValueError("Normalization must be 'SN3D' or 'N3D'")
    out = np.zeros(((n + 1) ** 2, az.size))
    for l in range(n + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            legendre = (-1) ** am * _sp.lpmv(am, l, np.sin(el))
            nrm = np.sqrt((2 - (m == 0)) * factorial(l - am) / factorial(l + am))
            if norm == "N3D":
                nrm *= np.sqrt(2 * l + 1)
            ang = np.cos(am * az) if m >= 0 else np.sin(am * az)
            out[l * l + l + m] = nrm * legendre * ang
    return out


def ambisonicDecoderMatrix(order, azimuth, elevation, *, Normalization="SN3D", Method="pseudoinverse"):
    """Decoder from ambisonic channels to loudspeakers; returns (speakers, (order+1)^2).

    Method 'pseudoinverse' is the least-squares (mode-matching) decoder, which re-encodes to the
    identity when there are enough well-spread speakers; 'sampling' uses the transposed encoder
    divided by the speaker count (right for uniform layouts with N3D normalisation).

    Example: d = ambisonicDecoderMatrix(1, [0, 90, 180, 270], [0, 0, 0, 0])
    """
    enc = ambisonicEncoderMatrix(order, azimuth, elevation, Normalization=Normalization)
    method = str(Method).lower()
    if method == "pseudoinverse":
        return np.linalg.pinv(enc)
    if method == "sampling":
        return enc.T / enc.shape[1]
    raise ValueError("Method must be 'pseudoinverse' or 'sampling'")


def platonicSolidLoudspeakerLayout(name):
    """Vertex directions of a regular polyhedron; returns (azimuth, elevation) in degrees.

    name is 'tetrahedron', 'octahedron', 'cube' (or 'hexahedron'), 'icosahedron' or 'dodecahedron'.

    Example: az, el = platonicSolidLoudspeakerLayout('octahedron')
    """
    key = str(name).lower()
    phi = (1 + np.sqrt(5)) / 2
    signs = np.array(list(itertools.product((1, -1), repeat=3)), dtype=float)
    cyc = lambda a, b: np.array([p for sa in (1, -1) for sb in (1, -1)
                                 for p in ((0, sa * a, sb * b), (sa * a, sb * b, 0), (sb * b, 0, sa * a))], dtype=float)
    if key == "tetrahedron":
        pts = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    elif key == "octahedron":
        pts = np.vstack([np.eye(3), -np.eye(3)])
    elif key in ("cube", "hexahedron"):
        pts = signs
    elif key == "icosahedron":
        pts = cyc(1, phi)
    elif key == "dodecahedron":
        pts = np.vstack([signs, cyc(1 / phi, phi)])
    else:
        raise ValueError("name must be 'tetrahedron', 'octahedron', 'cube', 'icosahedron' or 'dodecahedron'")
    r = np.linalg.norm(pts, axis=1)
    return np.degrees(np.arctan2(pts[:, 1], pts[:, 0])), np.degrees(np.arcsin(pts[:, 2] / r))
