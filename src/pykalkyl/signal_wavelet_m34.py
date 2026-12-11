"""Continuous and discrete wavelet tools: CWT family, synchrosqueezing, lifting, packet trees, sparse coding."""

import numpy as np
from scipy import ndimage as _ndi
from scipy import optimize as _opt

from .signal_analysis_m32 import _analyse, _orthogonal_pair, _synthesise
from .signal_util_m34 import gray_decode, positive, rate, scalar, vec, whole


# ---------------------------------------------------------------- analytic mother wavelets

def _mother(name, tb=60, params=None):
    """Return (psi_hat(w), peak_frequency); psi_hat is zero for w <= 0 and has a peak value of 2."""
    kind = str(name).lower()
    if kind == "amor":
        peak = 6.0
        return (lambda w: np.where(w > 0, 2 * np.exp(-(w - peak) ** 2 / 2), 0.0)), peak
    if kind == "bump":
        mu, sig = 5.0, 0.6

        def bump(w):
            u = (w - mu) / sig
            inside = np.abs(u) < 1
            out = np.zeros_like(w, dtype=float)
            out[inside] = 2 * np.exp(1 - 1 / (1 - u[inside] ** 2))
            return out

        return bump, mu
    if kind == "morse":
        if params is None:
            gamma, p2 = 3.0, positive(tb, "TimeBandwidth")
        else:
            gp = vec(params, "WaveletParameters")
            if gp.size != 2 or gp[0] <= 0 or gp[1] <= 0:
                raise ValueError("WaveletParameters must be [gamma, timebandwidth] with positive entries")
            gamma, p2 = float(gp[0]), float(gp[1])
        beta = p2 / gamma
        peak = (beta / gamma) ** (1 / gamma)

        def morse(w):
            out = np.zeros_like(w, dtype=float)
            pos = w > 0
            out[pos] = 2 * np.exp(beta * np.log(w[pos] / peak) + beta / gamma - w[pos] ** gamma)
            return out

        return morse, peak
    raise ValueError("Wavelet must be 'morse', 'amor' or 'bump'")


def _mother_stats(psi, peak):
    """Upper cutoff frequency (10 percent point), time spread and the integral of psi/u."""
    w = np.linspace(1e-4, 60, 120000)
    p = psi(w)
    above = np.nonzero((w > peak) & (p / p.max() <= 0.1))[0]
    w_cut = w[above[0]]
    spread = np.sqrt(np.sum(np.gradient(p, w) ** 2) / np.sum(p ** 2))
    return w_cut, spread, np.trapezoid(p / w, w)


def cwtfreqbounds(N, fs=None, *, Wavelet="morse", TimeBandwidth=60, WaveletParameters=None, CutOff=10):
    """Smallest and largest usable analysis frequency of a CWT for N samples; returns (fmin, fmax).

    fmax is where the scaled wavelet spectrum at the Nyquist frequency has fallen to CutOff percent
    of its peak (10 by default); fmin is where the wavelet's +-2 standard deviation time span just
    fits into N samples. Units are Hz for sampling rate fs, else cycles per sample.

    Example: fmin, fmax = cwtfreqbounds(1024, 1000)
    """
    n = whole(N, 2, "N")
    fs = 1.0 if fs is None else rate(fs)
    psi, peak = _mother(Wavelet, TimeBandwidth, WaveletParameters)
    cut = scalar(CutOff, "CutOff")
    if not 0 < cut < 100:
        raise ValueError("CutOff must lie between 0 and 100")
    w = np.linspace(1e-4, 60, 120000)
    p = psi(w)
    idx = np.nonzero((w > peak) & (p / p.max() <= cut / 100))[0]
    w_cut = w[idx[0]]
    spread = _mother_stats(psi, peak)[1]
    fmax = peak / (2 * w_cut) * fs
    fmin = peak * 4 * spread / (2 * np.pi * n) * fs
    if fmin >= fmax:
        raise ValueError("The signal is too short for this wavelet")
    return fmin, fmax


def _cwt_core(v, fs, psi, peak, spread, voices, flim, derivative=False):
    n = v.size
    pad = n // 2
    xe = np.pad(v, pad, mode="symmetric")
    ne = xe.size
    spec = np.fft.fft(xe)
    k = np.arange(ne)
    w = 2 * np.pi * np.where(k <= ne // 2, k, 0) / ne
    w[0] = 0
    lo, hi = flim
    nf = int(np.floor(voices * np.log2(hi / lo) + 1e-9)) + 1
    freqs = hi * 2.0 ** (-np.arange(nf) / voices)
    scales = peak * fs / (2 * np.pi * freqs)
    coef = np.empty((nf, n), dtype=complex)
    dcoef = np.empty((nf, n), dtype=complex) if derivative else None
    for j, s in enumerate(scales):
        filt = psi(s * w)
        coef[j] = np.fft.ifft(spec * filt)[pad:pad + n]
        if derivative:
            dcoef[j] = np.fft.ifft(spec * filt * 1j * w)[pad:pad + n]
    return coef, dcoef, freqs, scales


def _limits(n, fs, frequency_limits, wavelet, tb, params, psi=None, peak=None):
    if frequency_limits is None:
        return cwtfreqbounds(n, fs, Wavelet=wavelet, TimeBandwidth=tb, WaveletParameters=params)
    lim = vec(frequency_limits, "FrequencyLimits")
    if lim.size != 2 or not 0 < lim[0] < lim[1] <= fs / 2:
        raise ValueError("FrequencyLimits must be [low, high] with 0 < low < high <= fs/2")
    return float(lim[0]), float(lim[1])


def _coi(n, fs, peak, spread, fmax):
    d = np.minimum(np.arange(n), n - 1 - np.arange(n)) + 1.0
    return np.minimum(peak * np.sqrt(2) * spread * fs / (2 * np.pi * d), fmax)


def cwt(x, fs=None, *, Wavelet="morse", VoicesPerOctave=10, FrequencyLimits=None, TimeBandwidth=60,
        WaveletParameters=None):
    """Continuous wavelet transform of a real signal with an analytic wavelet; returns (wt, f, coi).

    Wavelet is 'morse' (gamma 3, time-bandwidth 60 unless changed), 'amor' (Morlet, centre 6 rad)
    or 'bump'. The wavelets have peak value 2 in the frequency domain, so a unit sinusoid gives
    |wt| close to 1 at its frequency. Frequencies f (Hz for fs, else cycles/sample) fall from high
    to low on a logarithmic grid; the signal is mirrored at both ends before filtering. coi is the
    cone-of-influence frequency per sample (coefficients below it are edge affected).

    Example: wt, f, coi = cwt(sin(2*pi()*0.05*linspace(0, 511, 512)), 1, VoicesPerOctave=8)
    """
    v = vec(x, "x")
    if v.size < 8:
        raise ValueError("x needs at least 8 samples")
    fsr = 1.0 if fs is None else rate(fs)
    voices = whole(VoicesPerOctave, 1, "VoicesPerOctave")
    psi, peak = _mother(Wavelet, TimeBandwidth, WaveletParameters)
    spread = _mother_stats(psi, peak)[1]
    flim = _limits(v.size, fsr, FrequencyLimits, Wavelet, TimeBandwidth, WaveletParameters)
    coef, _, freqs, _ = _cwt_core(v, fsr, psi, peak, spread, voices, flim)
    return coef, freqs, _coi(v.size, fsr, peak, spread, freqs[0])


def _inverse_weights(f, fs, peak):
    scales = peak * fs / (2 * np.pi * np.asarray(f, dtype=float))
    return np.gradient(np.log(scales))


def icwt(wt, f, fs=None, *, Wavelet="morse", TimeBandwidth=60, WaveletParameters=None):
    """Inverse CWT by summing the real part over scales; returns the signal.

    f and the wavelet settings must be those of the forward transform (f from cwt). The result
    is exact up to the discretisation of the scale axis.

    Example: x = icwt(*cwt(sin(2*pi()*0.05*linspace(0, 511, 512)), 1, VoicesPerOctave=8)[:2], 1)
    """
    w = np.asarray(wt, dtype=complex)
    fv = vec(f, "f")
    if w.ndim != 2 or w.shape[0] != fv.size or fv.size < 2 or np.any(fv <= 0) or not np.isfinite(w).all():
        raise ValueError("wt must be a finite matrix with one row per frequency in f")
    fsr = 1.0 if fs is None else rate(fs)
    psi, peak = _mother(Wavelet, TimeBandwidth, WaveletParameters)
    c_delta = _mother_stats(psi, peak)[2]
    dls = _inverse_weights(fv, fsr, peak)
    return 2 * (w.real * dls[:, None]).sum(axis=0) / c_delta


def wcoherence(x, y, fs=None, *, VoicesPerOctave=12, NumScalesToSmooth=None):
    """Wavelet coherence and cross-spectrum of two equal-length signals; returns (wcoh, wcs, f, coi).

    Analytic Morlet transforms are formed, the cross spectrum Wx*conj(Wy) and both auto spectra
    (all divided by scale) are smoothed in time with a Gaussian of width equal to the scale and
    over NumScalesToSmooth neighbouring scales (default round(0.6*voices)); wcoh is the squared
    modulus of the smoothed cross spectrum over the product of smoothed auto spectra, in [0, 1].

    Example: wc, wcs, f, coi = wcoherence(sin(0.4*linspace(0, 255, 256)), sin(0.4*linspace(0, 255, 256) + 0.5))
    """
    a, b = vec(x, "x"), vec(y, "y")
    if a.size != b.size or a.size < 16:
        raise ValueError("x and y must have the same length (at least 16 samples)")
    fsr = 1.0 if fs is None else rate(fs)
    voices = whole(VoicesPerOctave, 1, "VoicesPerOctave")
    width = max(1, int(round(0.6 * voices))) if NumScalesToSmooth is None else whole(NumScalesToSmooth, 1, "NumScalesToSmooth")
    psi, peak = _mother("amor")
    spread = _mother_stats(psi, peak)[1]
    flim = cwtfreqbounds(a.size, fsr, Wavelet="amor")
    wx, _, freqs, scales = _cwt_core(a, fsr, psi, peak, spread, voices, flim)
    wy = _cwt_core(b, fsr, psi, peak, spread, voices, flim)[0]

    def smooth(m):
        out = np.empty_like(m)
        for j, s in enumerate(scales):
            out[j] = _ndi.gaussian_filter1d(m[j].real, s, mode="nearest") + 1j * _ndi.gaussian_filter1d(m[j].imag, s, mode="nearest")
        return _ndi.uniform_filter1d(out.real, width, axis=0, mode="nearest") + 1j * _ndi.uniform_filter1d(out.imag, width, axis=0, mode="nearest")

    inv = (1 / scales)[:, None]
    cross = smooth(wx * np.conj(wy) * inv)
    sx = smooth((np.abs(wx) ** 2 * inv).astype(complex)).real
    sy = smooth((np.abs(wy) ** 2 * inv).astype(complex)).real
    den = sx * sy
    wcoh = np.divide(np.abs(cross) ** 2, den, out=np.zeros(den.shape), where=den > 0)
    return np.clip(wcoh, 0, 1), wx * np.conj(wy), freqs, _coi(a.size, fsr, peak, spread, freqs[0])


def wsst(x, fs=None, *, Wavelet="amor", VoicesPerOctave=32):
    """Wavelet synchrosqueezed transform; returns (sst, f).

    The CWT is computed with its time derivative (via the FFT); the instantaneous frequency
    Im(dW/dt / W) of every coefficient reassigns it to the nearest bin of the same logarithmic
    frequency grid, which sharpens ridges. sst has size (bins, samples); f falls from high to low.

    Example: s, f = wsst(sin(2*pi()*0.05*linspace(0, 399, 400)), 1)
    """
    v = vec(x, "x")
    if v.size < 8:
        raise ValueError("x needs at least 8 samples")
    fsr = 1.0 if fs is None else rate(fs)
    voices = whole(VoicesPerOctave, 1, "VoicesPerOctave")
    psi, peak = _mother(Wavelet)
    spread = _mother_stats(psi, peak)[1]
    flim = cwtfreqbounds(v.size, fsr, Wavelet=Wavelet)
    coef, dcoef, freqs, _ = _cwt_core(v, fsr, psi, peak, spread, voices, flim, derivative=True)
    keep = np.abs(coef) > 1e-8 * np.abs(coef).max()
    with np.errstate(divide="ignore", invalid="ignore"):
        inst = np.imag(dcoef / coef) / (2 * np.pi) * fsr
    ok = keep & (inst > 0)
    idx = np.zeros(coef.shape, dtype=int)
    idx[ok] = np.rint(-voices * np.log2(inst[ok] / freqs[0])).astype(int)
    ok &= (idx >= 0) & (idx < freqs.size)
    out = np.zeros(coef.shape, dtype=complex)
    rows, cols = np.nonzero(ok)
    np.add.at(out, (idx[rows, cols], cols), coef[rows, cols])
    return out, freqs


def iwsst(sst, f, fs=None, *, Wavelet="amor"):
    """Invert a synchrosqueezed transform from wsst; returns the real signal.

    Uses the same summation as icwt (the squeezing only moves coefficients between rows).

    Example: x = iwsst(*wsst(sin(2*pi()*0.05*linspace(0, 399, 400)), 1), 1)
    """
    return icwt(sst, f, fs, Wavelet=Wavelet)


# ---------------------------------------------------------------- lifting transforms

_SQ3 = np.sqrt(3.0)
_CDF97 = (-1.586134342059924, -0.052980118572961, 0.882911075530934, 0.443506852043971)
_ZETA = 1.149604398860241


def _lift_forward(x, name):
    e, o = x[0::2].copy(), x[1::2].copy()
    if name == "haar":
        d = o - e
        s = e + d / 2
        return s * np.sqrt(2), d / np.sqrt(2)
    if name == "db2":
        s1 = e + _SQ3 * o
        d1 = o - _SQ3 / 4 * s1 - (_SQ3 - 2) / 4 * np.roll(s1, 1)
        s2 = s1 - np.roll(d1, -1)
        return (_SQ3 - 1) / np.sqrt(2) * s2, (_SQ3 + 1) / np.sqrt(2) * d1
    if name == "bior2.2":
        d = o - 0.5 * (e + np.roll(e, -1))
        s = e + 0.25 * (d + np.roll(d, 1))
        return s * np.sqrt(2), d / np.sqrt(2)
    a, b, g, dl = _CDF97
    o = o + a * (e + np.roll(e, -1))
    e = e + b * (o + np.roll(o, 1))
    o = o + g * (e + np.roll(e, -1))
    e = e + dl * (o + np.roll(o, 1))
    return e * _ZETA, o / _ZETA


def _lift_inverse(s, d, name):
    if name == "haar":
        s, d = s / np.sqrt(2), d * np.sqrt(2)
        e = s - d / 2
        o = d + e
    elif name == "db2":
        s2 = s * np.sqrt(2) / (_SQ3 - 1)
        d1 = d * np.sqrt(2) / (_SQ3 + 1)
        s1 = s2 + np.roll(d1, -1)
        o = d1 + _SQ3 / 4 * s1 + (_SQ3 - 2) / 4 * np.roll(s1, 1)
        e = s1 - _SQ3 * o
    elif name == "bior2.2":
        s, d = s / np.sqrt(2), d * np.sqrt(2)
        e = s - 0.25 * (d + np.roll(d, 1))
        o = d + 0.5 * (e + np.roll(e, -1))
    else:
        a, b, g, dl = _CDF97
        e, o = s / _ZETA, d * _ZETA
        e = e - dl * (o + np.roll(o, 1))
        o = o - g * (e + np.roll(e, -1))
        e = e - b * (o + np.roll(o, 1))
        o = o - a * (e + np.roll(e, -1))
    out = np.empty(2 * e.size)
    out[0::2], out[1::2] = e, o
    return out


def _lift_name(w):
    name = str(w).lower()
    if name == "db1":
        name = "haar"
    if name not in ("haar", "db2", "bior2.2", "bior4.4"):
        raise ValueError("Wavelet must be 'haar', 'db2', 'bior2.2' or 'bior4.4'")
    return name


def lwt(x, *, Wavelet="haar", Level=1):
    """Lifting wavelet transform with periodic boundaries; returns (a, d).

    a is the final approximation, d a list of detail vectors from the finest to the coarsest
    level. Wavelets: 'haar', 'db2', 'bior2.2' (5/3) and 'bior4.4' (9/7), scaled so that the
    approximation of a constant keeps sqrt(2) gain per level. x must have a length divisible
    by 2^Level.

    Example: a, d = lwt([1, 3, 2, 5, 4, 4, 7, 1], Wavelet='haar', Level=2)
    """
    v = vec(x, "x")
    name = _lift_name(Wavelet)
    lev = whole(Level, 1, "Level")
    if v.size % (2 ** lev):
        raise ValueError("The length of x must be divisible by 2^Level")
    details = []
    cur = v
    for _ in range(lev):
        cur, d = _lift_forward(cur, name)
        details.append(d)
    return cur, details


def ilwt(a, d, *, Wavelet="haar"):
    """Inverse of lwt; a is the approximation and d the list of details (finest first).

    Example: x = ilwt(*lwt([1, 3, 2, 5, 4, 4, 7, 1], Wavelet='db2', Level=2), Wavelet='db2')
    """
    name = _lift_name(Wavelet)
    cur = vec(a, "a")
    if isinstance(d, np.ndarray) and d.ndim == 1:
        d = [d]
    for det in reversed(list(d)):
        dv = vec(det, "d")
        if dv.size != cur.size:
            raise ValueError("Each detail vector must match the size of the next coarser approximation")
        cur = _lift_inverse(cur, dv, name)
    return cur


# ---------------------------------------------------------------- wavelet packet trees

def _cost(arr, entropy, param):
    s2 = arr ** 2
    if entropy == "shannon":
        pos = s2[s2 > 0]
        return float(-np.sum(pos * np.log(pos)))
    if entropy == "log energy":
        pos = s2[s2 > 0]
        return float(np.sum(np.log(pos)))
    if entropy == "threshold":
        return float(np.sum(np.abs(arr) > param))
    return float(np.sum(np.abs(arr) ** param))


def _entropy_args(entropy, param):
    kind = str(entropy).lower()
    if kind not in ("shannon", "log energy", "threshold", "norm"):
        raise ValueError("entropy must be 'shannon', 'log energy', 'threshold' or 'norm'")
    if kind == "threshold" and param is None:
        raise ValueError("The 'threshold' entropy needs a parameter")
    p = 1.0 if param is None else scalar(param, "param")
    if kind == "norm" and p <= 0:
        raise ValueError("param must be positive for the 'norm' entropy")
    return kind, p


def _tree(tree):
    if not isinstance(tree, dict) or not {"wavelet", "level", "nodes", "leaves"} <= tree.keys():
        raise ValueError("tree must be a dict created by wpdec")
    return tree


def _node(tree, node):
    k = whole(node, 0, "node")
    if str(k) not in tree["nodes"]:
        raise ValueError("node is not part of the tree")
    return k


def wpdec(x, level, wname="sym4", entropy="shannon", param=None):
    """Full wavelet packet decomposition (periodised, orthogonal wavelets); returns a tree dict.

    Nodes are numbered like a binary heap (root 0, children 2k+1 = lowpass, 2k+2 = highpass) and
    stored as strings in tree['nodes']; tree['leaves'] lists the terminal nodes (initially the
    deepest level). The length of x must be divisible by 2^level.

    Example: t = wpdec(linspace(0, 15, 16), 2, 'db2')
    """
    v = vec(x, "x")
    lev = whole(level, 1, "level")
    if v.size % (2 ** lev):
        raise ValueError("The length of x must be divisible by 2^level")
    kind, p = _entropy_args(entropy, param)
    lo, hi = _orthogonal_pair(wname)
    nodes = {"0": v}
    for k in range(2 ** lev - 1):
        nodes[str(2 * k + 1)] = _analyse(nodes[str(k)], lo)
        nodes[str(2 * k + 2)] = _analyse(nodes[str(k)], hi)
    return {"wavelet": str(wname), "level": lev, "entropy": kind, "param": p, "length": v.size, "nodes": nodes,
            "leaves": list(range(2 ** lev - 1, 2 ** (lev + 1) - 1))}


def wpcoef(tree, node=0):
    """Coefficients stored at a node of a packet tree from wpdec.

    Example: c = wpcoef(wpdec(linspace(0, 15, 16), 2, 'db2'), 3)
    """
    t = _tree(tree)
    return np.asarray(t["nodes"][str(_node(t, node))], dtype=float)


def wprcoef(tree, node=0):
    """Signal component that a single node contributes (all other nodes set to zero).

    Example: r = wprcoef(wpdec(linspace(0, 15, 16), 2, 'db2'), 3)
    """
    t = _tree(tree)
    k = _node(t, node)
    lo, hi = _orthogonal_pair(t["wavelet"])
    cur = np.asarray(t["nodes"][str(k)], dtype=float)
    while k > 0:
        cur = _synthesise(cur, hi if k % 2 == 0 else lo, 2 * cur.size)
        k = (k - 1) // 2
    return cur


def wprec(tree):
    """Reconstruct the signal from the terminal nodes (tree['leaves']) of a packet tree.

    Example: x = wprec(wpdec(linspace(0, 15, 16), 2, 'db2'))
    """
    t = _tree(tree)
    lo, hi = _orthogonal_pair(t["wavelet"])
    leaves = {int(k) for k in t["leaves"]}

    def rec(k):
        if k in leaves:
            return np.asarray(t["nodes"][str(k)], dtype=float)
        if str(2 * k + 1) not in t["nodes"]:
            raise ValueError("leaves do not cover the tree")
        a, b = rec(2 * k + 1), rec(2 * k + 2)
        return _synthesise(a, lo, 2 * a.size) + _synthesise(b, hi, 2 * b.size)

    return rec(0)


def besttree(tree, entropy=None, param=None):
    """Best-basis selection: returns a copy of the tree with leaves chosen by minimum entropy cost.

    Entropy is 'shannon' (-sum s^2 log s^2), 'log energy', 'threshold' (count above param) or
    'norm' (sum |s|^param); defaults come from the tree. Bottom-up, a node is kept when its cost
    does not exceed the summed best cost of its children.

    Example: b = besttree(wpdec(linspace(0, 15, 16), 3, 'db2'))
    """
    t = _tree(tree)
    kind, p = _entropy_args(t["entropy"] if entropy is None else entropy, t.get("param") if param is None else param)
    last = 2 ** (t["level"] + 1) - 2
    best = {}
    keep = {}
    for k in range(last, -1, -1):
        own = _cost(np.asarray(t["nodes"][str(k)], dtype=float), kind, p)
        if 2 * k + 1 > last:
            best[k], keep[k] = own, True
        else:
            child = best[2 * k + 1] + best[2 * k + 2]
            keep[k] = own <= child
            best[k] = own if keep[k] else child
    leaves = []

    def walk(k):
        if keep[k]:
            leaves.append(k)
        else:
            walk(2 * k + 1)
            walk(2 * k + 2)

    walk(0)
    out = dict(t)
    out["leaves"], out["entropy"], out["param"] = leaves, kind, p
    out["cost"] = float(best[0])
    return out


def wdecenergy(c, l):
    """Energy distribution of a wavedec result; returns (E, PEC, PECFD).

    c and l are the coefficient vector and bookkeeping vector from wavedec (approximation first,
    then details coarse to fine, last entry the signal length). E is the total energy, PEC the
    percentage per part (approximation first) and PECFD the percentage among the details only.

    Example: e, pec, pecfd = wdecenergy([4, 3, 2, 1, 1, 0.5, 0.5], [1, 1, 2, 3, 7])
    """
    cv = vec(c, "c")
    lv = np.asarray(l)
    if lv.ndim != 1 or lv.size < 3 or np.any(lv < 1) or lv[:-1].sum() != cv.size:
        raise ValueError("l must be the bookkeeping vector matching c")
    sizes = lv[:-1].astype(int)
    edges = np.concatenate(([0], np.cumsum(sizes)))
    parts = np.array([np.sum(cv[edges[i]:edges[i + 1]] ** 2) for i in range(sizes.size)])
    total = parts.sum()
    if total == 0:
        raise ValueError("The coefficients carry no energy")
    detail = parts[1:]
    return total, 100 * parts / total, (100 * detail / detail.sum() if detail.sum() > 0 else np.zeros_like(detail))


def wfbmesti(x, *, Wavelet="db2"):
    """Hurst index estimate of a fractional Brownian motion path; returns (H, variances).

    Detail coefficients are computed level by level without boundary extension. The slope of
    log2(mean detail energy) against the level equals 2H+1; it is fitted by weighted least
    squares (weights = square roots of the coefficient counts), leaving out the finest level whose
    discretisation bias is largest. variances lists the mean energy of all levels. Estimates of short
    records are biased towards smaller values by about 0.05.

    Example: h, v = wfbmesti(wfbm(0.7, 1024, seed=1), Wavelet='db1')
    """
    v = vec(x, "x")
    lo, hi = _orthogonal_pair(Wavelet)
    cur = v
    levels, counts, energies = [], [], []
    j = 1
    while cur.size >= 2 * lo.size + 16:
        d = np.correlate(cur, hi, "valid")[::2]
        cur = np.correlate(cur, lo, "valid")[::2]
        levels.append(j)
        counts.append(d.size)
        energies.append(np.mean(d ** 2))
        j += 1
    if len(levels) < 4 or min(energies) <= 0:
        raise ValueError("The signal is too short or degenerate for the estimate")
    w = np.sqrt(np.array(counts, dtype=float))[1:]
    slope = np.polyfit(levels[1:], np.log2(energies[1:]), 1, w=w)[0]
    return (slope - 1) / 2, np.array(energies)


# ---------------------------------------------------------------- sparse coding

def matchingPursuit(D, x, *, MaxIterations=None, ResidualTolerance=1e-8):
    """Greedy matching pursuit over a dictionary with atoms in columns; returns (coef, residual).

    Each step picks the atom with the largest normalised correlation with the residual and
    subtracts its projection; coef has one entry per atom (for the atoms as given). Iterations
    stop at MaxIterations (default number of atoms) or when the residual norm falls below
    ResidualTolerance times the norm of x.

    Example: c, r = matchingPursuit([[1, 0, 0.6], [0, 1, 0.8]], [0.6, 0.8], MaxIterations=2)
    """
    dm = np.asarray(D, dtype=float)
    xv = vec(x, "x")
    if dm.ndim != 2 or dm.shape[0] != xv.size or not np.isfinite(dm).all():
        raise ValueError("D must be a finite matrix with as many rows as x has samples")
    norms = np.linalg.norm(dm, axis=0)
    if np.any(norms == 0):
        raise ValueError("D must not contain zero atoms")
    iters = dm.shape[1] if MaxIterations is None else whole(MaxIterations, 1, "MaxIterations")
    tol = scalar(ResidualTolerance, "ResidualTolerance") * np.linalg.norm(xv)
    coef = np.zeros(dm.shape[1])
    res = xv.copy()
    for _ in range(iters):
        if np.linalg.norm(res) <= tol:
            break
        corr = dm.T @ res / norms
        k = int(np.argmax(np.abs(corr)))
        step = corr[k] / norms[k]
        coef[k] += step
        res = res - step * dm[:, k]
    return coef, res


def basisPursuit(D, x):
    """Minimum-L1 coefficient vector c with D c = x (linear programming); returns c.

    Example: c = basisPursuit([[1, 0, 1], [0, 1, 1]], [1, 1])
    """
    dm = np.asarray(D, dtype=float)
    xv = vec(x, "x")
    if dm.ndim != 2 or dm.shape[0] != xv.size or not np.isfinite(dm).all():
        raise ValueError("D must be a finite matrix with as many rows as x has samples")
    n = dm.shape[1]
    res = _opt.linprog(np.ones(2 * n), A_eq=np.hstack([dm, -dm]), b_eq=xv, bounds=(0, None), method="highs")
    if res.status != 0:
        raise ValueError("x is not representable with this dictionary")
    return res.x[:n] - res.x[n:]


# ---------------------------------------------------------------- maximal-overlap packets

def modwpt(x, wname="sym4", level=3):
    """Maximal-overlap wavelet packet transform (orthogonal wavelets); returns (wpt, packetlevel, cfreq).

    wpt has one row per packet of the last level (natural order, 2^level rows) and N columns.
    At level j the rescaled filters are dilated by 2^(j-1) and applied circularly without
    downsampling. cfreq lists each row's centre frequency in cycles per sample.

    Example: w, lev, cf = modwpt(sin(0.8*linspace(0, 63, 64)), 'db2', 2)
    """
    v = vec(x, "x")
    lev = whole(level, 1, "level")
    lo, hi = _orthogonal_pair(wname)
    lo, hi = lo / np.sqrt(2), hi / np.sqrt(2)
    n = v.size
    if lev > 10 or 2 ** lev > n:
        raise ValueError("level is too large for this signal")
    nodes = [v]
    for j in range(1, lev + 1):
        step = 2 ** (j - 1)
        out = []
        for a in nodes:
            for g in (lo, hi):
                idx = (np.arange(n)[:, None] + step * np.arange(g.size)[None, :]) % n
                out.append((a[idx] * g).sum(axis=1))
        nodes = out
    rank = np.array([gray_decode(k) for k in range(2 ** lev)])
    return np.array(nodes), np.full(2 ** lev, lev), (rank + 0.5) / 2 ** (lev + 1)


def imodwpt(wpt, wname="sym4"):
    """Inverse of modwpt for a packet matrix with 2^level rows in natural order; returns the signal.

    Example: x = imodwpt(modwpt(sin(0.8*linspace(0, 63, 64)), 'db2', 2)[0], 'db2')
    """
    m = np.asarray(wpt, dtype=float)
    if m.ndim != 2 or m.shape[0] < 2 or m.shape[0] & (m.shape[0] - 1) or not np.isfinite(m).all():
        raise ValueError("wpt must be a finite matrix with a power-of-two number of rows (at least 2)")
    lo, hi = _orthogonal_pair(wname)
    lo, hi = lo / np.sqrt(2), hi / np.sqrt(2)
    n = m.shape[1]
    nodes = [row for row in m]
    lev = int(np.log2(m.shape[0]))
    for j in range(lev, 0, -1):
        step = 2 ** (j - 1)
        merged = []
        for i in range(len(nodes) // 2):
            acc = np.zeros(n)
            for child, g in ((nodes[2 * i], lo), (nodes[2 * i + 1], hi)):
                for l, gl in enumerate(g):
                    acc += gl * np.roll(child, step * l)
            merged.append(acc)
        nodes = merged
    return nodes[0]
