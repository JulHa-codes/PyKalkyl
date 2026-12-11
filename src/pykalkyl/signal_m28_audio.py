"""M28 audio and DSP-filter commands: windows, MDCT, loudness, allpass mappings."""

import numpy as np
from scipy import signal as _sig

from .signal_m28_util import _outputs, _real_vector, _scalar, _whole


# ----------------------------------------------------------------------------- allpass mappings

def _poly_power(p, k):
    out = np.array([1.0])
    for _ in range(k):
        out = np.convolve(out, p)
    return out


def _substitute(b, a, p, q):
    b, a = np.atleast_1d(np.asarray(b, dtype=float)).ravel(), np.atleast_1d(np.asarray(a, dtype=float)).ravel()
    if b.size == 0 or a.size == 0 or a[0] == 0:
        raise ValueError("b and a must be nonempty row vectors with a[0] != 0")
    order = max(b.size, a.size) - 1
    b, a = np.pad(b, (0, order + 1 - b.size)), np.pad(a, (0, order + 1 - a.size))
    num = np.zeros(order * (max(p.size, q.size) - 1) + 1)
    den = np.zeros_like(num)
    for k in range(order + 1):
        term = np.convolve(_poly_power(p, k), _poly_power(q, order - k))
        num[:term.size] += b[k] * term
        den[:term.size] += a[k] * term
    scale = den[0]
    return num / scale, den / scale


def _freq(value, name):
    v = _scalar(value, name)
    if not 0 < v < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1 (normalized to Nyquist)")
    return v


def _pair(wt):
    w = np.asarray(wt, dtype=float).ravel()
    if w.size != 2 or not 0 < w[0] < w[1] < 1:
        raise ValueError("wt must be [w1 w2] with 0 < w1 < w2 < 1")
    return float(w[0]), float(w[1])


def _mapped(b, a, p, q, nargout):
    num, den = _substitute(b, a, p, q)
    return _outputs(nargout, num.reshape(1, -1), den.reshape(1, -1), p.reshape(1, -1), q.reshape(1, -1))


def iirlp2lp(b, a, wo, wt, *, nargout=2):
    """Lowpass-to-lowpass allpass frequency transformation of an IIR prototype.

    Moves the prototype frequency wo to wt (both normalized to Nyquist). Returns [num, den,
    allpassNum, allpassDen] with allpass coefficients in ascending powers of 1/z.

    Example: iirlp2lp([0.0675, 0.1349, 0.0675], [1, -1.143, 0.4128], 0.25, 0.5, nargout=2)
    """
    wo, wt = _freq(wo, "wo"), _freq(wt, "wt")
    al = np.sin(np.pi * (wo - wt) / 2) / np.sin(np.pi * (wo + wt) / 2)
    return _mapped(b, a, np.array([-al, 1.0]), np.array([1.0, -al]), nargout)


def iirlp2hp(b, a, wo, wt, *, nargout=2):
    """Lowpass-to-highpass allpass frequency transformation of an IIR prototype.

    The prototype frequency wo maps to wt; returns [num, den, allpassNum, allpassDen].

    Example: iirlp2hp([0.0675, 0.1349, 0.0675], [1, -1.143, 0.4128], 0.25, 0.5, nargout=2)
    """
    wo, wt = _freq(wo, "wo"), _freq(wt, "wt")
    al = -np.cos(np.pi * (wt + wo) / 2) / np.cos(np.pi * (wt - wo) / 2)
    return _mapped(b, a, np.array([-al, -1.0]), np.array([1.0, al]), nargout)


def iirlp2bp(b, a, wo, wt, *, nargout=2):
    """Lowpass-to-bandpass allpass frequency transformation of an IIR prototype.

    The prototype frequency wo maps to the band edges wt = [w1 w2]; returns [num, den,
    allpassNum, allpassDen] (second-order mapping filter).

    Example: iirlp2bp([0.0675, 0.1349, 0.0675], [1, -1.143, 0.4128], 0.25, [0.3, 0.6], nargout=2)
    """
    wo = _freq(wo, "wo")
    w1, w2 = _pair(wt)
    al = np.cos(np.pi * (w2 + w1) / 2) / np.cos(np.pi * (w2 - w1) / 2)
    k = np.tan(np.pi * wo / 2) / np.tan(np.pi * (w2 - w1) / 2)
    a1, a2 = 2 * al * k / (k + 1), (k - 1) / (k + 1)
    return _mapped(b, a, np.array([-a2, a1, -1.0]), np.array([1.0, -a1, a2]), nargout)


def iirlp2bs(b, a, wo, wt, *, nargout=2):
    """Lowpass-to-bandstop allpass frequency transformation of an IIR prototype.

    The prototype frequency wo maps to the band edges wt = [w1 w2]; returns [num, den,
    allpassNum, allpassDen] (second-order mapping filter).

    Example: iirlp2bs([0.0675, 0.1349, 0.0675], [1, -1.143, 0.4128], 0.25, [0.3, 0.6], nargout=2)
    """
    wo = _freq(wo, "wo")
    w1, w2 = _pair(wt)
    al = np.cos(np.pi * (w2 + w1) / 2) / np.cos(np.pi * (w2 - w1) / 2)
    k = np.tan(np.pi * wo / 2) * np.tan(np.pi * (w2 - w1) / 2)
    a1, a2 = 2 * al / (1 + k), (1 - k) / (1 + k)
    return _mapped(b, a, np.array([a2, -a1, 1.0]), np.array([1.0, -a1, a2]), nargout)


def ca2tf(d1, d2, beta=None, *, nargout=2):
    """Transfer function of a coupled-allpass filter from the allpass denominators.

    Real case H = (H1 + H2)/2, G = (H1 - H2)/2 with Hi = flip(di)/di; with unit-modulus complex
    beta, H = (-conj(beta)*H1 + beta*H2)/2 and G = (-conj(beta)*H1 - beta*H2)/(2j), so that
    |H|^2 + |G|^2 = 1. Returns [b, a, bp].

    Example: ca2tf([1, -0.5], [1, 0.2], nargout=3)
    """
    first = np.atleast_1d(np.asarray(d1)).ravel()
    second = np.atleast_1d(np.asarray(d2)).ravel()
    if first.size == 0 or second.size == 0 or first[0] == 0 or second[0] == 0:
        raise ValueError("d1 and d2 must be nonempty with nonzero first coefficient")
    if beta is None:
        if np.iscomplexobj(first) or np.iscomplexobj(second):
            raise ValueError("Complex denominators need beta")
        n1, n2 = np.convolve(first[::-1], second), np.convolve(first, second[::-1])
        b, bp = (n1 + n2) / 2, (n1 - n2) / 2
    else:
        z = np.asarray(beta).ravel()
        if z.size != 1 or not np.isclose(abs(z[0]), 1.0):
            raise ValueError("beta must be a scalar of magnitude 1")
        z = complex(z[0])
        n1 = np.convolve(first[::-1].conj(), second)
        n2 = np.convolve(first, second[::-1].conj())
        b = (-np.conj(z) * n1 + z * n2) / 2
        bp = (-np.conj(z) * n1 - z * n2) / (2j)
    return _outputs(nargout, b.reshape(1, -1), np.convolve(first, second).reshape(1, -1), bp.reshape(1, -1))


# ----------------------------------------------------------------------------- windows / transforms

def kbdwin(n, alpha=4):
    """Kaiser-Bessel-derived window of even length n (Princen-Bradley compliant).

    alpha is the Kaiser beta/pi (default 4).

    Example: kbdwin(8, 4)
    """
    n = _whole(n, 2, "n")
    if n % 2:
        raise ValueError("n must be even")
    alpha = _scalar(alpha, "alpha")
    kaiser = _sig.windows.kaiser(n // 2 + 1, np.pi * alpha, sym=True)
    half = np.sqrt(np.cumsum(kaiser[:n // 2]) / np.sum(kaiser))
    return np.concatenate((half, half[::-1])).reshape(-1, 1)


def _mdct_matrix(hop):
    k, n = np.arange(hop)[:, None], np.arange(2 * hop)[None, :]
    return np.cos(np.pi / hop * (n + 0.5 + hop / 2) * (k + 0.5))


def _window(win):
    w = _real_vector(win, "win")
    if w.size < 2 or w.size % 2:
        raise ValueError("win must have even length")
    return w


def mdct(x, win, *, PadInput=True):
    """Modified discrete cosine transform with 50 percent overlapping frames.

    Y(k) = sum_n w(n) x(n) cos(pi/M (n + 1/2 + M/2)(k + 1/2)), M = numel(win)/2. Columns of x
    are channels; output is M-by-frames[-by-channels]. PadInput (default true) zero-pads M samples
    at both ends and to a whole number of hops at the back.

    Example: mdct(linspace(0, 15, 16), kbdwin(8, 4))
    """
    w = _window(win)
    hop = w.size // 2
    data = np.asarray(x, dtype=float)
    if data.ndim == 1 or (data.ndim == 2 and data.shape[0] == 1):
        data = data.reshape(-1, 1)
    if data.ndim != 2 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError("x must be a nonempty finite vector or matrix")
    if PadInput:
        data = np.vstack((np.zeros((hop, data.shape[1])), data))
        data = np.vstack((data, np.zeros((hop, data.shape[1]))))
    extra = (-data.shape[0]) % hop
    data = np.vstack((data, np.zeros((extra, data.shape[1]))))
    frames = (data.shape[0] - hop) // hop - 1 + 1 if data.shape[0] >= 2 * hop else 0
    if frames < 1:
        raise ValueError("x is too short for this window")
    matrix = _mdct_matrix(hop)
    out = np.empty((hop, frames, data.shape[1]))
    for f in range(frames):
        seg = data[f * hop:f * hop + 2 * hop] * w[:, None]
        out[:, f, :] = matrix @ seg
    return out[:, :, 0] if out.shape[2] == 1 else out


def imdct(y, win):
    """Inverse MDCT by windowed overlap-add (time-domain alias cancellation).

    Undoes mdct(x, win) with default padding by removing the M leading and trailing padding
    samples; reconstructs x exactly (plus trailing zero pad) when w(n)^2 + w(n+M)^2 = 1.

    Example: imdct(mdct(linspace(0, 15, 16), kbdwin(8, 4)), kbdwin(8, 4))
    """
    w = _window(win)
    hop = w.size // 2
    coefficients = np.asarray(y, dtype=float)
    if coefficients.ndim == 2:
        coefficients = coefficients[:, :, None]
    if coefficients.ndim != 3 or coefficients.shape[0] != hop:
        raise ValueError("y must have numel(win)/2 rows")
    frames = coefficients.shape[1]
    matrix = _mdct_matrix(hop)
    out = np.zeros(((frames + 1) * hop, coefficients.shape[2]))
    for f in range(frames):
        out[f * hop:f * hop + 2 * hop] += (matrix.T @ coefficients[:, f, :]) * w[:, None] * (2 / hop)
    out = out[hop:-hop] if frames > 1 else out[hop:]
    return out[:, 0:1] if out.shape[1] == 1 else out


def pinknoise(n, m=1, *, seed=None):
    """Pink (1/f power) Gaussian noise, n samples by m channels, unit variance.

    Spectrally shaped white noise (exact 1/f power slope, zero mean); the optional seed makes the
    output reproducible.

    Example: pinknoise(8, 2, seed=1)
    """
    n, m = _whole(n, 2, "n"), _whole(m, 1, "m")
    rng = np.random.default_rng(None if seed is None else _whole(seed, 0, "seed"))
    white = np.fft.rfft(rng.standard_normal((n, m)), axis=0)
    shape = np.ones(white.shape[0])
    shape[1:] = 1 / np.sqrt(np.arange(1, white.shape[0]))
    shape[0] = 0
    out = np.fft.irfft(white * shape[:, None], n=n, axis=0)
    return out / np.std(out, axis=0, keepdims=True)


_MLS_TAPS = {2: (2, 1), 3: (3, 2), 4: (4, 3), 5: (5, 3), 6: (6, 5), 7: (7, 6), 8: (8, 6, 5, 4), 9: (9, 5),
             10: (10, 7), 11: (11, 9), 12: (12, 11, 10, 4), 13: (13, 12, 11, 8), 14: (14, 13, 12, 2),
             15: (15, 14), 16: (16, 15, 13, 4), 17: (17, 14), 18: (18, 11), 19: (19, 18, 17, 14),
             20: (20, 17)}


def mls(L=32767, *, ExcitationLevel=0):
    """Maximum length sequence excitation as a +/- amplitude column vector.

    The length is the smallest 2^k - 1 >= L (3 <= k <= 20 here). Amplitude is
    10^(ExcitationLevel/20) with ExcitationLevel in [-42, 0] dB (default 0 dB).

    Example: mls(7)
    """
    L = _whole(L, 3, "L")
    order = max(2, int(np.ceil(np.log2(L + 1))))
    if order > 20:
        raise ValueError("Requested length too large (max 2^20 - 1)")
    level = _scalar(ExcitationLevel, "ExcitationLevel")
    if not -42 <= level <= 0:
        raise ValueError("ExcitationLevel must be in [-42, 0] dB")
    taps = _MLS_TAPS[order]
    state = [1] * order
    bits = np.empty(2**order - 1)
    for i in range(bits.size):
        bits[i] = state[-1]
        feedback = 0
        for t in taps:
            feedback ^= state[t - 1]
        state = [feedback] + state[:-1]
    return (10 ** (level / 20) * (2 * bits - 1)).reshape(-1, 1)


# ----------------------------------------------------------------------------- loudness

def _k_weighting(fs):
    shelf_gain, shelf_q, shelf_fc = 3.999843853973347, 0.7071752369554196, 1681.9744509555319
    hp_q, hp_fc = 0.5003270373238773, 38.13547087613982
    k = np.tan(np.pi * shelf_fc / fs)
    vh = 10 ** (shelf_gain / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / shelf_q + k**2
    shelf = (np.array([vh + vb * k / shelf_q + k**2, 2 * (k**2 - vh), vh - vb * k / shelf_q + k**2]) / a0,
             np.array([1, 2 * (k**2 - 1) / a0, (1 - k / shelf_q + k**2) / a0]))
    k = np.tan(np.pi * hp_fc / fs)
    a0 = 1 + k / hp_q + k**2
    high = (np.array([1.0, -2.0, 1.0]), np.array([1, 2 * (k**2 - 1) / a0, (1 - k / hp_q + k**2) / a0]))
    return shelf, high


def _gated(power, absolute_gate, relative_offset):
    loud = -0.691 + 10 * np.log10(np.maximum(power, 1e-300))
    keep = loud > absolute_gate
    if not keep.any():
        return loud, keep
    rel = -0.691 + 10 * np.log10(np.mean(power[keep])) + relative_offset
    return loud, keep & (loud > rel)


def integratedLoudness(x, fs, ChannelWeights=None, *, nargout=1):
    """Integrated loudness in LUFS (ITU-R BS.1770-4) and loudness range (EBU R128).

    K-weighting, 400 ms blocks with 75 percent overlap, -70 LUFS absolute gate and -10 LU
    relative gate. Columns are channels with weights ChannelWeights (default all 1). Second
    output is the loudness range in LU from 3 s short-term blocks (-20 LU relative gate).

    Example: integratedLoudness(0.1*sin(linspace(0, 3000, 48000)), 48000)
    """
    data = np.asarray(x, dtype=float)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("x must be a finite vector or matrix")
    rate = _scalar(fs, "fs")
    if rate <= 0:
        raise ValueError("fs must be positive")
    weights = np.ones(data.shape[1]) if ChannelWeights is None else np.asarray(ChannelWeights, dtype=float).ravel()
    if weights.size != data.shape[1] or np.any(weights < 0):
        raise ValueError("ChannelWeights needs one nonnegative weight per channel")
    for b, a in _k_weighting(rate):
        data = _sig.lfilter(b, a, data, axis=0)

    def block_powers(seconds, hop_seconds):
        size, hop = int(round(seconds * rate)), int(round(hop_seconds * rate))
        if data.shape[0] < size:
            return np.array([])
        starts = np.arange(0, data.shape[0] - size + 1, hop)
        return np.array([np.sum(weights * np.mean(data[s:s + size] ** 2, axis=0)) for s in starts])

    momentary = block_powers(0.4, 0.1)
    if momentary.size == 0:
        loudness = float("-inf")
    else:
        _, keep = _gated(momentary, -70.0, -10.0)
        loudness = float(-0.691 + 10 * np.log10(np.mean(momentary[keep]))) if keep.any() else float("-inf")
    short = block_powers(3.0, 1.0)
    lra = float("nan")
    if short.size:
        loud, keep = _gated(short, -70.0, -20.0)
        if keep.any():
            lra = float(np.percentile(loud[keep], 95) - np.percentile(loud[keep], 10))
    return _outputs(nargout, loudness, lra)
