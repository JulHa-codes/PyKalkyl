"""Spectral estimation, time-frequency analysis and shock/response measures."""

import numpy as np
from scipy import signal as _sig

from .signal_util_m34 import (hann, overlap_hop, positive, power_spectrogram, rate, resolve_window, scalar,
                              stft_frames, vec, whole, columns)


def _kaiser_enbw_bins(beta, n=2048):
    w = _sig.windows.kaiser(n, beta, sym=False)
    return n * np.sum(w ** 2) / np.sum(w) ** 2


def pspectrum(x, fs=1.0, *, Type="power", FrequencyResolution=None, Leakage=0.5, OverlapPercent=None,
              FrequencyLimits=None, TimeResolution=None):
    """Windowed power spectrum or spectrogram of a real signal; returns (p, f) or (p, f, t).

    Type 'power' averages Kaiser-windowed segments; a tone of amplitude A gives A^2/2 at its bin
    centre (one-sided, window gain removed). Leakage in [0, 1] sets the Kaiser shape parameter to
    40*(1-Leakage) (1 means rectangular). FrequencyResolution (Hz) sets the segment length via the
    window's noise bandwidth; the default is one segment over the whole signal. Type
    'spectrogram' uses TimeResolution (s) as segment length (default one eighth of the signal).

    Example: p, f = pspectrum(sin(2*pi()*100*linspace(0, 0.999, 1000)), 1000)
    """
    v = vec(x, "x")
    fs = rate(fs)
    kind = str(Type).lower()
    if kind not in ("power", "spectrogram"):
        raise ValueError("Type must be 'power' or 'spectrogram'")
    leak = scalar(Leakage, "Leakage")
    if not 0 <= leak <= 1:
        raise ValueError("Leakage must lie in [0, 1]")
    beta = 40 * (1 - leak)
    if kind == "power":
        if FrequencyResolution is None:
            n = v.size
        else:
            n = int(np.ceil(_kaiser_enbw_bins(beta) * fs / positive(FrequencyResolution, "FrequencyResolution")))
    else:
        n = max(8, v.size // 8) if TimeResolution is None else int(round(positive(TimeResolution, "TimeResolution") * fs))
    n = min(max(n, 4), v.size)
    pct = 50.0 if OverlapPercent is None else scalar(OverlapPercent, "OverlapPercent")
    if not 0 <= pct < 100:
        raise ValueError("OverlapPercent must lie in [0, 100)")
    hop = max(1, int(round(n * (1 - pct / 100))))
    win = _sig.windows.kaiser(n, beta, sym=False)
    spec, starts = stft_frames(v, win, hop)
    p = np.abs(spec) ** 2 / np.sum(win) ** 2
    p[1:(-1 if n % 2 == 0 else None)] *= 2
    f = np.arange(n // 2 + 1) * fs / n
    if kind == "power":
        p = p.mean(axis=1)
    mask = np.ones(f.size, bool)
    if FrequencyLimits is not None:
        lim = vec(FrequencyLimits, "FrequencyLimits")
        if lim.size != 2 or lim[0] >= lim[1]:
            raise ValueError("FrequencyLimits must be [low, high] with low < high")
        mask = (f >= lim[0]) & (f <= lim[1])
        if not mask.any():
            raise ValueError("FrequencyLimits contain no frequency bin")
    if kind == "power":
        return p[mask], f[mask]
    return p[mask], f[mask], (starts + n / 2) / fs


def poctave(x, fs, *, BandsPerOctave=1, FrequencyLimits=None):
    """Power in octave or fractional-octave bands from the periodogram; returns (p, cf).

    Centres are 1000*2^(k/BandsPerOctave) Hz, band edges lie half a band step either side, and
    each band sums the one-sided power of the FFT bins in it (so the bands add up to the mean
    square value). Default limits are 2*fs/N to fs/2.

    Example: p, cf = poctave(sin(2*pi()*1000*linspace(0, 0.999, 8000)), 8000)
    """
    v = vec(x, "x")
    fs = rate(fs)
    b = whole(BandsPerOctave, 1, "BandsPerOctave")
    lo, hi = (2 * fs / v.size, fs / 2) if FrequencyLimits is None else tuple(vec(FrequencyLimits, "FrequencyLimits")[:2])
    if not 0 < lo < hi:
        raise ValueError("FrequencyLimits must be increasing and positive")
    spec = np.abs(np.fft.rfft(v)) ** 2 / v.size ** 2
    spec[1:(-1 if v.size % 2 == 0 else None)] *= 2
    f = np.arange(spec.size) * fs / v.size
    ks = np.arange(-40 * b, 40 * b + 1)
    centres = 1000 * 2.0 ** (ks / b)
    centres = centres[(centres >= lo) & (centres <= hi)]
    if centres.size == 0:
        raise ValueError("No band centre falls inside FrequencyLimits")
    step = 2.0 ** (1 / (2 * b))
    power = np.array([spec[(f >= c / step) & (f < c * step)].sum() for c in centres])
    return power, centres


def xspectrogram(x, y, window=None, noverlap=None, nfft=None, fs=1.0):
    """Cross-spectrogram of two equally long signals; returns (s, f, t) with complex one-sided density.

    s = X*conj(Y) per segment, scaled by 1/(fs*sum(window^2)) and doubled except at DC/Nyquist;
    for x equal to y it is the power spectral density spectrogram. Default window is Hamming.

    Example: s, f, t = xspectrogram(sin(linspace(0, 60, 512)), cos(linspace(0, 60, 512)), 64, 32, 64, 100)
    """
    a, b = vec(x, "x"), vec(y, "y")
    if a.size != b.size:
        raise ValueError("x and y must have the same length")
    fs = rate(fs)
    win = resolve_window(window, min(a.size, max(8, int(a.size / 4.5))))
    hop = overlap_hop(win.size, noverlap)
    n = win.size if nfft is None else whole(nfft, win.size, "nfft")
    sa, starts = stft_frames(a, win, hop, n)
    sb, _ = stft_frames(b, win, hop, n)
    s = sa * np.conj(sb) / (fs * np.sum(win ** 2))
    s[1:(-1 if n % 2 == 0 else None)] *= 2
    return s, np.arange(n // 2 + 1) * fs / n, (starts + win.size / 2) / fs


def modalfrf(x, y, fs, window=None, noverlap=None, *, Estimator="H1"):
    """Frequency response estimate between input and output records; returns (frf, f).

    x and y are N or N-by-channels records. Welch-averaged cross spectra (Hann window by
    default) give H1 = Syx/Sxx or H2 = Syy/Syx (same number of inputs and outputs). frf has size
    (bins, outputs, inputs), squeezed to a vector for one input and one output.

    Example: h, f = modalfrf(sin(linspace(0, 300, 4096)) + cos(linspace(0, 77, 4096)), cos(linspace(0, 300, 4096)), 100, 256)
    """
    xi, yo = columns(x, "x"), columns(y, "y")
    if xi.shape[0] != yo.shape[0]:
        raise ValueError("x and y must have the same number of samples")
    fs = rate(fs)
    est = str(Estimator).upper()
    if est not in ("H1", "H2"):
        raise ValueError("Estimator must be 'H1' or 'H2'")
    if window is None:
        win = hann(max(16, xi.shape[0] // 8))
    else:
        win = resolve_window(window, 256)
        if np.asarray(window).size == 1:
            win = hann(win.size)
    hop = overlap_hop(win.size, noverlap)
    nin, nout = xi.shape[1], yo.shape[1]
    X = np.stack([stft_frames(xi[:, k], win, hop)[0] for k in range(nin)], axis=1)
    Y = np.stack([stft_frames(yo[:, k], win, hop)[0] for k in range(nout)], axis=1)
    sxx = np.einsum("fit,fjt->fij", X, np.conj(X))
    syx = np.einsum("fot,fjt->foj", Y, np.conj(X))
    if est == "H1":
        frf = np.linalg.solve(np.swapaxes(sxx, 1, 2), np.swapaxes(syx, 1, 2)).swapaxes(1, 2)
    else:
        if nin != nout:
            raise ValueError("H2 needs as many outputs as inputs")
        syy = np.einsum("fot,fpt->fop", Y, np.conj(Y))
        frf = syy @ np.linalg.inv(np.conj(np.swapaxes(syx, 1, 2)))
    f = np.arange(win.size // 2 + 1) * fs / win.size
    return (frf[:, 0, 0] if nin == 1 and nout == 1 else frf), f


def _fsst_core(v, fs, win, nfft):
    m = win.size // 2
    if win.size % 2 == 0:
        raise ValueError("The window length must be odd")
    pad = np.pad(v, m)
    frames = np.lib.stride_tricks.sliding_window_view(pad, win.size)
    dwin = np.gradient(win) * fs

    def transform(w):
        buf = np.zeros((v.size, nfft))
        fr = frames * w
        buf[:, :m + 1] = fr[:, m:]
        buf[:, nfft - m:] = fr[:, :m]
        return np.fft.rfft(buf, axis=1)

    return transform(win), transform(dwin)


def _fsst_window(window):
    if window is None:
        return _sig.windows.kaiser(255, 10.0)
    arr = np.asarray(window)
    if arr.size == 1:
        n = whole(window, 3, "Window length")
        return _sig.windows.kaiser(n if n % 2 else n + 1, 10.0)
    return vec(window, "Window")


def fsst(x, fs=1.0, window=None):
    """Short-time Fourier synchrosqueezed transform of a real signal; returns (sst, f).

    The short-time spectrum (full overlap, Kaiser window of odd length, default 255 samples,
    beta 10) is reassigned in frequency using the derivative-window ratio and summed into the
    nearest bin. sst has size (bins, samples); f runs from 0 to fs/2.

    Example: s, f = fsst(sin(2*pi()*0.1*linspace(0, 199, 200)), 1, 63)
    """
    v = vec(x, "x")
    fs = rate(fs)
    win = _fsst_window(window)
    nfft = 2 * (1 << int(np.ceil(np.log2(win.size))))
    xg, xd = _fsst_core(v, fs, win, nfft)
    freqs = np.arange(nfft // 2 + 1) * fs / nfft
    with np.errstate(divide="ignore", invalid="ignore"):
        inst = freqs[None, :] - np.imag(xd / xg) / (2 * np.pi)
    keep = np.abs(xg) > 1e-6 * np.abs(xg).max()
    idx = np.rint(inst * nfft / fs).astype(int)
    keep &= (idx >= 0) & (idx <= nfft // 2)
    out = np.zeros((nfft // 2 + 1, v.size), dtype=complex)
    rows, cols = np.nonzero(keep)
    np.add.at(out, (idx[rows, cols], rows), xg[rows, cols])
    return out, freqs


def ifsst(sst, window=None):
    """Invert a synchrosqueezed transform from fsst (same window); returns the real signal.

    The one-sided spectrum of every time slice is summed (inverse FFT at lag zero) and divided
    by the window centre value.

    Example: x = ifsst(fsst(sin(2*pi()*0.1*linspace(0, 199, 200)), 1, 63)[0], 63)
    """
    s = np.asarray(sst, dtype=complex)
    if s.ndim != 2 or s.shape[0] < 3 or not np.isfinite(s).all():
        raise ValueError("sst must be a finite bins-by-samples matrix")
    win = _fsst_window(window)
    nfft = 2 * (s.shape[0] - 1)
    return np.fft.irfft(s, nfft, axis=0)[0] / win[win.size // 2]


def hht(imf, fs):
    """Hilbert spectrum of intrinsic mode functions; returns (hs, f, t, imfinsf, imfinse).

    imf holds one mode per column. Instantaneous frequency comes from the analytic-signal phase
    derivative, instantaneous energy from its squared magnitude. hs has size (128 bins from 0
    to fs/2, samples) and accumulates the energy of every mode in its frequency bin.

    Example: hs, f, t, fi, en = hht(sin(2*pi()*0.1*linspace(0, 255, 256)), 1)
    """
    m = columns(imf, "imf")
    fs = rate(fs)
    if m.shape[0] < 4:
        raise ValueError("imf needs at least 4 samples")
    z = _sig.hilbert(m, axis=0)
    phase = np.unwrap(np.angle(z), axis=0)
    inst_f = np.gradient(phase, axis=0) * fs / (2 * np.pi)
    inst_e = np.abs(z) ** 2
    bins = 128
    width = fs / 2 / bins
    idx = np.floor(inst_f / width).astype(int)
    hs = np.zeros((bins, m.shape[0]))
    for k in range(m.shape[1]):
        ok = (idx[:, k] >= 0) & (idx[:, k] < bins)
        np.add.at(hs, (idx[ok, k], np.nonzero(ok)[0]), inst_e[ok, k])
    return hs, (np.arange(bins) + 0.5) * width, np.arange(m.shape[0]) / fs, inst_f, inst_e


def _tf_power(x, fs, window, overlap, fft_length):
    v = vec(x, "x")
    fs = rate(fs)
    p, f, t = power_spectrogram(v, fs, window, overlap, fft_length)
    return p, f, t


def tfmoment(x, fs, TimeOrder=1, FrequencyOrder=1, *, Window=None, OverlapLength=None, FFTLength=None):
    """Joint time-frequency moment <t^p f^q> of the normalised spectrogram; returns a scalar.

    The spectrogram power is divided by its total, then weighted by t^p f^q (seconds, Hz).

    Example: m = tfmoment(sin(2*pi()*50*linspace(0, 0.999, 1000)), 1000, 1, 1)
    """
    p, f, t = _tf_power(x, fs, Window, OverlapLength, FFTLength)
    total = p.sum()
    if total <= 0:
        raise ValueError("The signal has no energy")
    return float(np.sum(p * (f[:, None] ** scalar(FrequencyOrder, "FrequencyOrder")) *
                        (t[None, :] ** scalar(TimeOrder, "TimeOrder"))) / total)


def tfsmoment(x, fs, order=1, *, Window=None, OverlapLength=None, FFTLength=None):
    """Conditional spectral moment <f^n> at every time frame; returns (m, t).

    Frames without energy give 0.

    Example: m, t = tfsmoment(sin(2*pi()*50*linspace(0, 0.999, 1000)), 1000, 1)
    """
    p, f, t = _tf_power(x, fs, Window, OverlapLength, FFTLength)
    den = p.sum(axis=0)
    num = (p * f[:, None] ** scalar(order, "order")).sum(axis=0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0), t


def tftmoment(x, fs, order=1, *, Window=None, OverlapLength=None, FFTLength=None):
    """Conditional temporal moment <t^n> at every frequency bin; returns (m, f).

    Bins without energy give 0.

    Example: m, f = tftmoment(sin(2*pi()*50*linspace(0, 0.999, 1000)), 1000, 1)
    """
    p, f, t = _tf_power(x, fs, Window, OverlapLength, FFTLength)
    den = p.sum(axis=1)
    num = (p * t[None, :] ** scalar(order, "order")).sum(axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0), f


def srs(x, fs, fn, Q=10):
    """Shock response spectrum of an acceleration record; returns (maximax, pos, neg).

    A base-excited single-degree-of-freedom system with quality factor Q (damping 1/(2Q)) is
    simulated for each natural frequency in fn (Hz) with a ramp-invariant discretisation.
    pos/neg are the largest positive/negative absolute-acceleration responses and maximax the
    larger magnitude. Append zeros to x to capture the residual response.

    Example: mx, pos, neg = srs(sin(2*pi()*50*linspace(0, 0.099, 1000)), 10000, [25, 50, 100])
    """
    v = vec(x, "x")
    fs = rate(fs)
    fns = np.atleast_1d(vec(fn, "fn"))
    q = positive(Q, "Q")
    if np.any(fns <= 0) or np.any(fns >= fs / 2):
        raise ValueError("Natural frequencies must lie between 0 and fs/2")
    zeta = 1 / (2 * q)
    pos, neg = np.empty(fns.size), np.empty(fns.size)
    for i, f in enumerate(fns):
        w = 2 * np.pi * f
        num, den, _ = _sig.cont2discrete(([2 * zeta * w, w * w], [1, 2 * zeta * w, w * w]), 1 / fs, method="foh")
        y = _sig.lfilter(np.ravel(num), den, v)
        pos[i], neg[i] = y.max(), y.min()
    return np.maximum(pos, -neg), pos, neg


def toi(x, fs, *, Width=3):
    """Output third-order intercept (dB) of a two-tone record; returns (oip3, fundamentals, im3).

    The two strongest spectral lines are taken as the tones f1<f2; powers (dB, amplitude^2/2) are
    summed over +-Width bins around f1, f2 and the products 2*f1-f2, 2*f2-f1 using a
    Blackman-Harris window. OIP3 = Pfund + (Pfund - Pim3)/2 with the mean levels.

    Example: u = sin(2*pi()*0.1*linspace(0, 4095, 4096)) + sin(2*pi()*0.125*linspace(0, 4095, 4096)); oip3, pf, pi3 = toi(0.1*u + 0.0001*u**3, 1)
    """
    v = vec(x, "x")
    fs = rate(fs)
    wd = whole(Width, 1, "Width")
    win = _sig.windows.blackmanharris(v.size, sym=False)
    spec = np.abs(np.fft.rfft(v * win)) ** 2
    pw = 2 * spec / (v.size * np.sum(win ** 2))
    peaks = _sig.find_peaks(pw, distance=2 * wd + 1)[0]
    if peaks.size < 2:
        raise ValueError("Two spectral tones are required")
    top = np.sort(peaks[np.argsort(pw[peaks])[-2:]])
    k1, k2 = int(top[0]), int(top[1])

    def band(k):
        if k - wd < 0 or k + wd >= pw.size:
            raise ValueError("A third-order product falls outside the spectrum")
        return pw[k - wd:k + wd + 1].sum()

    fund = np.array([band(k1), band(k2)])
    im = np.array([band(2 * k1 - k2), band(2 * k2 - k1)])
    if np.any(im <= 0) or np.any(fund <= 0):
        raise ValueError("A tone or intermodulation product has no power")
    pf, pim = 10 * np.log10(fund), 10 * np.log10(im)
    return pf.mean() + (pf.mean() - pim.mean()) / 2, pf, pim


def settlingtime(x, Fs=1.0, *, FinalValue=None, PercentSettlingThreshold=2):
    """Settling time of a step-like response; returns (t, lower, upper, final).

    The initial level is the first sample, the final level the median of the last 10 percent
    (or FinalValue). The response has settled when it stays within +-threshold percent of
    |final - initial| around the final level; t is measured from the first sample in seconds.

    Example: t, lo, up, fin = settlingtime(1 - exp(-linspace(0, 999, 1000)/50), 1)
    """
    v = vec(x, "x")
    fs = rate(Fs, "Fs")
    pct = positive(PercentSettlingThreshold, "PercentSettlingThreshold")
    final = float(np.median(v[-max(1, v.size // 10):])) if FinalValue is None else scalar(FinalValue, "FinalValue")
    tol = pct / 100 * abs(final - v[0])
    if tol == 0:
        raise ValueError("The response has no step between its initial and final level")
    outside = np.nonzero(np.abs(v - final) > tol)[0]
    if outside.size and outside[-1] == v.size - 1:
        raise ValueError("The response does not settle within the record")
    t = 0.0 if outside.size == 0 else (outside[-1] + 1) / fs
    return t, final - tol, final + tol, final


def findsignal(data, signal, *, Normalization="none", MaxNumSegments=1, TimeAlignment="fixed"):
    """Locate the best matches of a pattern inside a longer record; returns (istart, istop, dist).

    Sliding Euclidean distance (TimeAlignment 'fixed'). Normalization 'none', 'center' (remove
    the mean of each window) or 'zscore' (also scale to unit deviation). Up to MaxNumSegments
    non-overlapping matches are returned best first with 0-based inclusive indices.

    Example: i0, i1, d = findsignal([0, 0, 1, 2, 3, 0, 0], [1, 2, 3])
    """
    d = vec(data, "data")
    p = vec(signal, "signal")
    m = p.size
    if m > d.size:
        raise ValueError("signal must not be longer than data")
    if str(TimeAlignment).lower() != "fixed":
        raise ValueError("Only TimeAlignment 'fixed' is supported")
    norm = str(Normalization).lower()
    if norm not in ("none", "center", "zscore"):
        raise ValueError("Normalization must be 'none', 'center' or 'zscore'")
    count = whole(MaxNumSegments, 1, "MaxNumSegments")
    win = np.lib.stride_tricks.sliding_window_view(d, m)
    pat = p.copy()
    if norm != "none":
        win = win - win.mean(axis=1, keepdims=True)
        pat = pat - pat.mean()
    if norm == "zscore":
        sd = win.std(axis=1, keepdims=True)
        win = win / np.where(sd > 0, sd, 1)
        pat = pat / (pat.std() or 1)
    dist = np.sqrt(((win - pat) ** 2).sum(axis=1))
    work = dist.copy()
    starts, dists = [], []
    for _ in range(count):
        if not np.isfinite(work).any():
            break
        s = int(np.argmin(work))
        starts.append(s)
        dists.append(dist[s])
        work[max(0, s - m + 1):s + m] = np.inf
    st = np.array(starts)
    return st, st + m - 1, np.array(dists)


def cqt(x, fs, *, BinsPerOctave=12, FrequencyLimits=None, HopSize=None):
    """Constant-Q transform by direct kernels; returns (c, f, t).

    Bin k has centre f_k = fmin*2^(k/BinsPerOctave) and a Hann window of Q*fs/f_k samples with
    Q=1/(2^(1/B)-1). Coefficients are normalised by the window sum, so a tone of amplitude A at a
    bin centre gives about A/2. Default limits are fs/64 up to fs/2 (bins below Nyquist).
    c has size (bins, frames); frames are centred every HopSize samples.

    Example: c, f, t = cqt(sin(2*pi()*250*linspace(0, 0.999, 8000)), 8000, BinsPerOctave=12, FrequencyLimits=[125, 1000])
    """
    v = vec(x, "x")
    fs = rate(fs)
    b = whole(BinsPerOctave, 1, "BinsPerOctave")
    lo, hi = (fs / 64, fs / 2.1) if FrequencyLimits is None else tuple(vec(FrequencyLimits, "FrequencyLimits")[:2])
    if not 0 < lo < hi < fs / 2:
        raise ValueError("FrequencyLimits must satisfy 0 < low < high < fs/2")
    nb = int(np.floor(b * np.log2(hi / lo))) + 1
    f = lo * 2.0 ** (np.arange(nb) / b)
    q = 1 / (2.0 ** (1 / b) - 1)
    lens = np.ceil(q * fs / f).astype(int)
    if lens.max() > v.size:
        raise ValueError("The signal is shorter than the longest analysis window")
    hop = max(1, lens.min() // 2) if HopSize is None else whole(HopSize, 1, "HopSize")
    centres = np.arange(0, v.size, hop)
    pad = lens.max() // 2 + 1
    xp = np.pad(v, pad)
    out = np.zeros((nb, centres.size), dtype=complex)
    for k in range(nb):
        n = lens[k]
        w = hann(n)
        t = (np.arange(n) - n / 2) / fs
        kern = w * np.exp(-2j * np.pi * f[k] * t) / np.sum(w)
        idx = centres[:, None] + pad - n // 2 + np.arange(n)[None, :]
        out[k] = xp[idx] @ kern
    return out, f, centres / fs

