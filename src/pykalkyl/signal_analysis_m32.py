"""Spectra, ridges, peak refinement, oscillators and wavelet packet helpers."""

import numpy as np
from scipy import signal as _sig

from .signal_m28_util import _real_vector, _scalar, _whole


def envspectrum(x, fs, *, Band=None):
    """Spectrum of the Hilbert envelope; returns (es, f) with one-sided amplitudes 2|X|/N (DC unscaled).

    The envelope mean is removed first. Band=[f1, f2] (Hz) first restricts x to that band
    by an FFT mask; without it the whole signal is used.

    Example: es, f = envspectrum(sin(2*pi()*50*linspace(0, 0.511, 512))*(1+0.5*cos(2*pi()*10*linspace(0, 0.511, 512))), 1000)
    """
    v = _real_vector(x, "x")
    fs = _scalar(fs, "fs")
    if fs <= 0 or v.size < 4:
        raise ValueError("fs must be positive and x needs at least 4 samples")
    if Band is not None:
        lo, hi = _real_vector(Band, "Band")[:2] if np.size(Band) == 2 else (None, None)
        if lo is None or not 0 <= lo < hi <= fs / 2:
            raise ValueError("Band must be [f1, f2] with 0 <= f1 < f2 <= fs/2")
        spec = np.fft.rfft(v)
        freqs = np.fft.rfftfreq(v.size, 1 / fs)
        spec[(freqs < lo) | (freqs > hi)] = 0
        v = np.fft.irfft(spec, v.size)
    env = np.abs(_sig.hilbert(v))
    env = env - env.mean()
    es = np.abs(np.fft.rfft(env)) * 2 / env.size
    es[0] /= 2
    return es, np.fft.rfftfreq(env.size, 1 / fs)


def refinepeaks(y, ind, x=None):
    """Parabolic refinement of peaks; returns (refined values, refined positions).

    ind holds 1-based sample indices of local peaks in y; x gives (uniform) sample positions
    (default 1..N). Peaks on the first or last sample are returned unchanged.

    Example: yp, xp = refinepeaks([0, 1, 1.5, 1, 0], [3])
    """
    v = _real_vector(y, "y")
    idx = _real_vector(ind, "ind")
    if np.any(idx != np.round(idx)) or np.any(idx < 1) or np.any(idx > v.size):
        raise ValueError("ind must hold 1-based integer indices inside y")
    pos = np.arange(1.0, v.size + 1) if x is None else _real_vector(x, "x")
    if pos.size != v.size:
        raise ValueError("x and y must have the same length")
    if pos.size > 1 and not np.allclose(np.diff(pos), np.diff(pos)[0]):
        raise ValueError("x must be uniformly spaced")
    step = pos[1] - pos[0] if pos.size > 1 else 1.0
    out_y, out_x = [], []
    for i in idx.astype(int) - 1:
        if i == 0 or i == v.size - 1:
            out_y.append(v[i]); out_x.append(pos[i]); continue
        left, mid, right = v[i - 1], v[i], v[i + 1]
        den = left - 2 * mid + right
        shift = 0.0 if den == 0 else 0.5 * (left - right) / den
        out_y.append(mid - 0.25 * (left - right) * shift)
        out_x.append(pos[i] + shift * step)
    return np.array(out_y), np.array(out_x)


def tfridge(tfm, f, penalty=0.0):
    """Ridge of a time-frequency magnitude matrix (rows = frequencies); returns (fridge, iridge).

    iridge holds 1-based row indices. penalty = 0 picks the column maximum; otherwise a
    dynamic programme minimises -log(power) + penalty*(frequency jump)^2.

    Example: fr, ir = tfridge([[1, 0.1, 0.1], [0.2, 1, 0.9], [0.1, 0.2, 0.3]], [0, 1, 2])
    """
    m = np.asarray(tfm)
    if m.ndim != 2 or m.dtype.kind not in "biufc" or not np.isfinite(m).all():
        raise ValueError("tfm must be a finite numeric matrix")
    freqs = _real_vector(f, "f")
    if freqs.size != m.shape[0]:
        raise ValueError("f must have one entry per row of tfm")
    pen = _scalar(penalty, "penalty")
    if pen < 0:
        raise ValueError("penalty must be nonnegative")
    power = np.abs(m) ** 2
    if pen == 0:
        idx = power.argmax(axis=0)
    else:
        cost = -np.log(power + 1e-300)
        jump = pen * (freqs[:, None] - freqs[None, :]) ** 2
        total = cost[:, 0].copy()
        back = np.zeros(m.shape, dtype=int)
        for t in range(1, m.shape[1]):
            step = total[None, :] + jump
            back[:, t] = step.argmin(axis=1)
            total = step.min(axis=1) + cost[:, t]
        idx = np.zeros(m.shape[1], dtype=int)
        idx[-1] = total.argmin()
        for t in range(m.shape[1] - 1, 0, -1):
            idx[t - 1] = back[idx[t], t]
    return freqs[idx], idx + 1


def vco(x, fcr, fs):
    """Voltage-controlled oscillator: cosine whose frequency follows x in [-1, 1].

    fcr = [fmin, fmax] (Hz) maps x=-1 to fmin and x=+1 to fmax; the phase is the running sum
    of the instantaneous frequency (2*pi/fs per sample), so y starts at cos of the first step.

    Example: y = vco(linspace(-1, 1, 100), [10, 40], 200)
    """
    v = _real_vector(x, "x")
    if np.any(np.abs(v) > 1):
        raise ValueError("x must lie in [-1, 1]")
    rng = _real_vector(fcr, "fcr")
    fs = _scalar(fs, "fs")
    if rng.size != 2 or rng[0] < 0 or rng[1] <= rng[0] or rng[1] >= fs / 2 or fs <= 0:
        raise ValueError("fcr must be [fmin, fmax] with 0 <= fmin < fmax < fs/2")
    freq = rng[0] + (v + 1) / 2 * (rng[1] - rng[0])
    return np.cos(2 * np.pi * np.cumsum(freq) / fs)


def isdouble(x):
    """True when x is a double-precision real or complex numeric value (Python floats count as double).

    Example: isdouble(zeros(3))
    """
    a = np.asarray(x)
    return bool(a.dtype in (np.float64, np.complex128))


def issingle(x):
    """True when x is a single-precision numeric array.

    Example: issingle(single(zeros(3)))
    """
    return bool(np.asarray(x).dtype in (np.float32, np.complex64))


# ------------------------------------------------------------------ wavelet packets / fractional Brownian motion

def _orthogonal_pair(wname):
    from .wavelet import _wavelet_bank
    lo = np.asarray(_wavelet_bank(wname)[2], dtype=float)
    if str(wname).lower().startswith("bior"):
        raise ValueError("Only orthogonal wavelets are supported")
    hi = lo[::-1] * (-1.0) ** np.arange(lo.size)
    return lo, hi


def _analyse(x, g):
    n = x.size
    idx = (2 * np.arange(n // 2)[:, None] + np.arange(g.size)[None, :]) % n
    return (x[idx] * g).sum(axis=1)


def _synthesise(c, g, n):
    out = np.zeros(n)
    idx = (2 * np.arange(n // 2)[:, None] + np.arange(g.size)[None, :]) % n
    np.add.at(out, idx, c[:, None] * g)
    return out


def dwpt(x, wname="sym4", level=None):
    """Orthogonal periodised wavelet packet transform; returns a (2**level)-by-(N/2**level) matrix.

    Row i is packet i of the last level in natural (Paley) order. N must be divisible by
    2**level (default: the deepest level keeping at least 2 samples per packet).

    Example: w = dwpt(linspace(0, 15, 16), 'db2', 2)
    """
    v = _real_vector(x, "x")
    deepest = int(np.floor(np.log2(v.size / 2))) if v.size >= 2 else 0
    lev = deepest if level is None else _whole(level, 1, "level")
    if lev < 1 or v.size % (2 ** lev) or v.size // 2 ** lev < 1:
        raise ValueError("The signal length must be divisible by 2**level")
    lo, hi = _orthogonal_pair(wname)
    nodes = [v]
    for _ in range(lev):
        nodes = [c for node in nodes for c in (_analyse(node, lo), _analyse(node, hi))]
    return np.array(nodes)


def idwpt(wpt, wname="sym4"):
    """Inverse of dwpt for a packet matrix (rows in natural order); returns the signal.

    Example: idwpt(dwpt(linspace(0, 15, 16), 'db2', 2), 'db2')
    """
    m = np.asarray(wpt, dtype=float)
    if m.ndim != 2 or not np.isfinite(m).all() or m.shape[0] & (m.shape[0] - 1) or m.shape[0] < 2:
        raise ValueError("wpt must be a finite matrix with a power-of-two number of rows (>= 2)")
    lo, hi = _orthogonal_pair(wname)
    nodes = [row for row in m]
    while len(nodes) > 1:
        nodes = [_synthesise(nodes[2 * i], lo, 2 * nodes[0].size) + _synthesise(nodes[2 * i + 1], hi, 2 * nodes[0].size)
                 for i in range(len(nodes) // 2)]
    return nodes[0]


def wfbm(H, length, *, seed=None):
    """Fractional Brownian motion sample path (circulant-embedding synthesis) with Hurst index H in (0, 1).

    Returns length points on [0, 1] starting at 0; seed makes the draw reproducible.

    Example: w = wfbm(0.7, 128, seed=1)
    """
    h = _scalar(H, "H")
    if not 0 < h < 1:
        raise ValueError("H must lie in (0, 1)")
    n = _whole(length, 2, "length")
    k = np.arange(n)
    gamma = 0.5 * (np.abs(k + 1) ** (2 * h) - 2 * np.abs(k) ** (2 * h) + np.abs(k - 1) ** (2 * h))
    row = np.concatenate((gamma, gamma[-2:0:-1]))
    eig = np.maximum(np.fft.fft(row).real, 0.0)
    m = row.size
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    noise = np.fft.fft(np.sqrt(eig / m) * z).real[:n - 1]
    return np.concatenate(([0.0], np.cumsum(noise))) * (n - 1) ** (-h)


def modwtcorr(wx, wy):
    """Level-wise wavelet correlation of two MODWT coefficient matrices (rows = levels); returns one value per row.

    Boundary coefficients are not excluded: every column enters the sums.

    Example: modwtcorr([[1, -1, 2], [0, 1, 1]], [[1, -1, 1], [1, 1, 0]])
    """
    a, b = np.atleast_2d(np.asarray(wx, dtype=float)), np.atleast_2d(np.asarray(wy, dtype=float))
    if a.shape != b.shape or a.ndim != 2 or a.size == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("wx and wy must be finite matrices of equal shape")
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    if np.any(den == 0):
        raise ValueError("A level has zero energy")
    return (a * b).sum(1) / den
