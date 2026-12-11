"""M28 signal, wavelet, DSP-filter and audio commands (numpy/scipy only)."""

import numpy as np
from scipy import signal as _sig
from scipy import special as _special
from scipy import stats as _stats
from scipy.interpolate import CubicSpline

from .signal_m28_audio import (ca2tf, iirlp2bp, iirlp2bs, iirlp2hp, iirlp2lp, imdct,
                               integratedLoudness, kbdwin, mdct, mls, pinknoise)
from .signal_m28_wavelet import (biorwavf, ddencmp, depo2ind, ind2depo, measerr, modwtvar,
                                 rbiowavf, wdencmp, wdenoise)
from .signal_m28_util import _outputs, _real_vector, _scalar, _whole


# --------------------------------------------------------------------------- measurement

def marcumq(a, b, m=1):
    """Generalized Marcum Q function Q_m(a, b).

    Computed from the noncentral chi-square survival function; a, b >= 0 and m a positive integer.

    Example: marcumq(1, 2, 1)
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = _whole(m, 1, "m")
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("a and b must be nonnegative")
    result = _stats.ncx2.sf(b**2, 2 * m, a**2)
    return float(result) if np.ndim(result) == 0 else np.asarray(result)


def cusum(x, *args, nargout=2):
    """Cumulative sum control chart for detecting small mean shifts.

    Call cusum(x, climit, mshift, tmean, tdev, "all"); defaults 5, 1, mean(x[:25]), std(x[:25]).
    Returns 1-based out-of-control indices (first one only unless "all") of the upper and lower
    sums; nargout=4 also returns the sums.

    Example: cusum([0.1, -0.2, 0.0, 0.3, 4.0, 5.0, 6.0, 7.0], 5, 1, 0, 1, nargout=4)
    """
    data = _real_vector(x, "x")
    args = list(args)
    every = bool(args) and isinstance(args[-1], str)
    if every:
        if args.pop().lower() != "all":
            raise ValueError('The only text option is "all"')
    if len(args) > 4:
        raise ValueError("More arguments were supplied than this command accepts")
    args += [None] * (4 - len(args))
    climit, mshift, tmean, tdev = args
    head = data[:25]
    blank = lambda v: v is None or np.size(v) == 0
    center = float(np.mean(head)) if blank(tmean) else _scalar(tmean, "tmean")
    if blank(tdev):
        spread = float(np.std(head, ddof=1)) if head.size > 1 else 0.0
    else:
        spread = _scalar(tdev, "tdev")
    limit = 5.0 if blank(climit) else _scalar(climit, "climit")
    shift = 1.0 if blank(mshift) else _scalar(mshift, "mshift")
    upper, lower = np.zeros(data.size), np.zeros(data.size)
    for i in range(1, data.size):
        upper[i] = max(0.0, upper[i - 1] + data[i] - center - shift * spread / 2)
        lower[i] = min(0.0, lower[i - 1] + data[i] - center + shift * spread / 2)
    iu = np.flatnonzero(upper > limit * spread) + 1
    il = np.flatnonzero(lower < -limit * spread) + 1
    if not every:
        iu, il = iu[:1], il[:1]
    return _outputs(nargout, iu, il, upper, lower)


def findchangepts(x, *, Statistic="mean", MaxNumChanges=None, MinThreshold=None, MinDistance=1, nargout=1):
    """Find abrupt changes in the mean, rms, std or linear trend of a signal.

    Optimal partitioning by dynamic programming; returns 1-based indices of the first sample of
    each new segment and optionally the residual error. Default finds a single change.

    Example: findchangepts([0, 0, 0, 0, 5, 5, 5, 5, 5], Statistic="mean")
    """
    data = _real_vector(x, "x")
    stat = str(Statistic).lower()
    if stat not in ("mean", "rms", "std", "linear"):
        raise ValueError("Statistic must be 'mean', 'rms', 'std' or 'linear'")
    if MaxNumChanges is not None and MinThreshold is not None:
        raise ValueError("Specify only one of MaxNumChanges and MinThreshold")
    n = data.size
    minseg = max(_whole(MinDistance, 1, "MinDistance"), {"mean": 1, "rms": 1, "std": 2, "linear": 2}[stat])
    t = np.arange(n, dtype=float)
    pad = lambda v: np.concatenate(([0.0], np.cumsum(v)))
    s_y, s_yy, s_t, s_tt, s_ty = pad(data), pad(data**2), pad(t), pad(t**2), pad(t * data)

    def cost(starts, end):
        starts = np.asarray(starts)
        k = (end - starts).astype(float)
        sy, syy = s_y[end] - s_y[starts], s_yy[end] - s_yy[starts]
        if stat == "mean":
            return syy - sy**2 / k
        if stat == "rms":
            return k * np.log(np.maximum(syy / k, 1e-300))
        if stat == "std":
            return k * np.log(np.maximum((syy - sy**2 / k) / k, 1e-300))
        st, stt, sty = s_t[end] - s_t[starts], s_tt[end] - s_tt[starts], s_ty[end] - s_ty[starts]
        sxx, sxy = stt - st**2 / k, sty - st * sy / k
        return syy - sy**2 / k - np.where(sxx > 0, sxy**2 / np.where(sxx > 0, sxx, 1), 0.0)

    if n < 2 * minseg:
        raise ValueError("Signal too short for the requested minimum segment length")
    inf = np.inf
    if MinThreshold is not None:
        penalty = _scalar(MinThreshold, "MinThreshold")
        best, prev = np.full(n + 1, inf), np.zeros(n + 1, dtype=int)
        best[0] = -penalty
        for j in range(minseg, n + 1):
            starts = np.arange(0, j - minseg + 1)
            ok = np.isfinite(best[starts])
            starts = starts[ok]
            if starts.size == 0:
                continue
            values = best[starts] + cost(starts, j) + penalty
            k = int(np.argmin(values))
            best[j], prev[j] = values[k], starts[k]
        cuts, j = [], n
        while j > 0:
            j = prev[j]
            if j > 0:
                cuts.append(j)
        cuts = sorted(cuts)
    else:
        changes = 1 if MaxNumChanges is None else _whole(MaxNumChanges, 1, "MaxNumChanges")
        changes = min(changes, n // minseg - 1)
        table = np.full((changes + 1, n + 1), inf)
        back = np.zeros((changes + 1, n + 1), dtype=int)
        for j in range(minseg, n + 1):
            table[0, j] = cost(np.array([0]), j)[0]
        for m in range(1, changes + 1):
            for j in range((m + 1) * minseg, n + 1):
                starts = np.arange(m * minseg, j - minseg + 1)
                values = table[m - 1, starts] + cost(starts, j)
                k = int(np.argmin(values))
                table[m, j], back[m, j] = values[k], starts[k]
        cuts, j = [], n
        for m in range(changes, 0, -1):
            j = back[m, j]
            cuts.append(j)
        cuts = sorted(cuts)
    edges = [0, *cuts, n]
    residual = float(sum(cost(np.array([a]), b)[0] for a, b in zip(edges, edges[1:])))
    return _outputs(nargout, np.array(cuts, dtype=int) + 1, residual)


# --------------------------------------------------------------------------- subspace spectra

def _subspace(x, p, nwin, corr):
    if corr:
        r = np.asarray(x, dtype=complex)
        if r.ndim != 2 or r.shape[0] != r.shape[1]:
            raise ValueError("With 'corr' the first argument must be a square correlation matrix")
        real, m = bool(np.isrealobj(x)), r.shape[0]
    else:
        data = np.asarray(x)
        if data.ndim == 2 and 1 not in data.shape:
            raise ValueError("x must be a vector")
        data = data.ravel()
        real = bool(np.isrealobj(data))
    pv = np.atleast_1d(np.asarray(p, dtype=float))
    if pv.size not in (1, 2) or pv[0] < 1 or pv[0] != int(pv[0]):
        raise ValueError("p must be a positive integer or [p threshold]")
    order, thresh = int(pv[0]), (pv[1] if pv.size == 2 else None)
    if not corr:
        m = 2 * order if nwin is None else _whole(nwin, 2, "nwin")
        if data.size < m + 1:
            raise ValueError("x is too short for the window length")
        windows = np.lib.stride_tricks.sliding_window_view(data.astype(complex), m)
        r = windows.T @ windows.conj() / windows.shape[0]
    if order >= m:
        raise ValueError("p must be smaller than the correlation matrix size")
    flip = np.eye(m)[::-1]
    r = (r + flip @ r.conj() @ flip) / 2  # forward-backward averaging
    values, vectors = np.linalg.eigh((r + r.conj().T) / 2)
    dim = order
    if thresh is not None:
        dim = min(order, int(np.sum(values > thresh * values[0])))
        dim = min(dim, m - 1)
    return values, vectors, dim, m, real


def _pseudo(x, p, nfft, Fs, nwin, corr, range_, weighted):
    values, vectors, dim, m, real = _subspace(x, p, nwin, corr)
    nfft = _whole(nfft, 2, "nfft")
    whole = (not real) if range_ is None else {"half": False, "whole": True}.get(range_)
    if whole is None:
        raise ValueError("range must be 'half' or 'whole'")
    count = nfft if whole else nfft // 2 + 1
    w = 2 * np.pi * np.arange(count) / nfft
    steering = np.exp(1j * np.outer(np.arange(m), w))
    noise = vectors[:, :m - dim]
    weights = 1 / np.maximum(values[:m - dim], 1e-10 * values[-1]) if weighted else np.ones(m - dim)
    proj = np.abs(noise.conj().T @ steering) ** 2
    spectrum = 1 / (weights @ proj)
    grid = w if Fs is None else w * _scalar(Fs, "Fs") / (2 * np.pi)
    return spectrum.reshape(-1, 1), grid.reshape(-1, 1)


def pmusic(x, p, nfft=256, Fs=None, nwin=None, *, corr=False, range=None, nargout=2):
    """MUSIC pseudospectrum of a signal (or correlation matrix with corr=True).

    p is the signal subspace dimension (2 per real sinusoid) or [p, threshold]; the covariance
    window length defaults to 2*p and uses forward-backward averaging.

    Example: pmusic(sin(linspace(0, 20, 64)), 2, 128, nargout=2)
    """
    return _outputs(nargout, *_pseudo(x, p, nfft, Fs, nwin, corr, range, False))


def peig(x, p, nfft=256, Fs=None, nwin=None, *, corr=False, range=None, nargout=2):
    """Eigenvector-method pseudospectrum (noise vectors weighted by 1/eigenvalue).

    Same call forms and defaults as pmusic.

    Example: peig(sin(linspace(0, 20, 64)), 2, 128, nargout=2)
    """
    return _outputs(nargout, *_pseudo(x, p, nfft, Fs, nwin, corr, range, True))


def _roots_method(x, p, Fs, nwin, corr, weighted):
    values, vectors, dim, m, real = _subspace(x, p, nwin, corr)
    noise = vectors[:, :m - dim]
    weights = 1 / np.maximum(values[:m - dim], 1e-10 * values[-1]) if weighted else np.ones(m - dim)
    projector = (noise * weights) @ noise.conj().T
    coefficients = [np.trace(projector, offset=lag) for lag in range(m - 1, -m, -1)]
    zeros = np.roots(coefficients)
    wanted = dim // 2 if real else dim
    if real and dim % 2:
        raise ValueError("p must be even for real input")
    accepted = []
    for z in zeros[np.argsort(np.abs(1 - np.abs(zeros)))]:
        a = float(np.angle(z))
        if real and a <= 0:
            continue
        if all(abs(np.angle(np.exp(1j * (a - b)))) > 1e-4 for b in accepted):
            accepted.append(a)
        if len(accepted) == wanted:
            break
    angles = np.sort(np.array(accepted))
    # least-squares powers from the signal part of the correlation matrix
    sigma = float(np.mean(values[:m - dim]))
    idx = np.arange(m)
    sample = np.asarray(x, dtype=complex) if corr else None
    if corr:
        target = sample - sigma * np.eye(m)
    else:
        win = np.lib.stride_tricks.sliding_window_view(np.asarray(x).ravel().astype(complex), m)
        target = win.T @ win.conj() / win.shape[0] - sigma * np.eye(m)
    columns = []
    for a in angles:
        e = np.exp(1j * a * idx)
        pattern = (np.outer(e, e.conj()) + np.outer(e.conj(), e)) / 2 if real else np.outer(e, e.conj())
        columns.append(np.concatenate((pattern.real.ravel(), pattern.imag.ravel())))
    goal = np.concatenate((target.real.ravel(), target.imag.ravel()))
    power = np.linalg.lstsq(np.array(columns).T, goal, rcond=None)[0] if columns else np.array([])
    scale = 1.0 if Fs is None else _scalar(Fs, "Fs") / (2 * np.pi)
    return (angles * scale).reshape(-1, 1), np.maximum(power, 0).reshape(-1, 1)


def rootmusic(x, p, Fs=None, nwin=None, *, corr=False, nargout=2):
    """Frequencies and powers of sinusoids by the root-MUSIC method.

    Returns radians/sample (Hz with Fs); for real input only positive frequencies (p/2 of them)
    and the mean-square power of each sinusoid, from a least-squares fit.

    Example: rootmusic(sin(linspace(0, 20, 64)), 2, nargout=2)
    """
    return _outputs(nargout, *_roots_method(x, p, Fs, nwin, corr, False))


def rooteig(x, p, Fs=None, nwin=None, *, corr=False, nargout=2):
    """Frequencies and powers of sinusoids by the root eigenvector method.

    Like rootmusic with noise vectors weighted by 1/eigenvalue.

    Example: rooteig(sin(linspace(0, 20, 64)), 2, nargout=2)
    """
    return _outputs(nargout, *_roots_method(x, p, Fs, nwin, corr, True))


# --------------------------------------------------------------------------- fatigue / modulation

def rainflow(x, fs=None, *, nargout=1):
    """Rainflow cycle counting (ASTM E1049 three-point method).

    Returns rows [Count Range Mean Start End] with half cycles counted 0.5; Start/End are
    1-based sample indices (times when fs is given).

    Example: rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2])
    """
    data = _real_vector(x, "x")
    if data.size < 2:
        return np.zeros((0, 5))
    keep = [0]
    for i in range(1, data.size):
        if data[i] != data[keep[-1]]:
            if len(keep) >= 2 and (data[keep[-1]] - data[keep[-2]]) * (data[i] - data[keep[-1]]) > 0:
                keep[-1] = i
            else:
                keep.append(i)
    rows, stack = [], []

    def record(count, a, b):
        rows.append((count, abs(data[b] - data[a]), (data[a] + data[b]) / 2, a, b))

    for index in keep:
        stack.append(index)
        while len(stack) >= 3:
            x_, y_ = abs(data[stack[-1]] - data[stack[-2]]), abs(data[stack[-2]] - data[stack[-3]])
            if x_ < y_:
                break
            if len(stack) == 3:
                record(0.5, stack[0], stack[1])
                stack.pop(0)
            else:
                record(1.0, stack[-3], stack[-2])
                del stack[-3:-1]
    for a, b in zip(stack, stack[1:]):
        record(0.5, a, b)
    table = np.array(rows, dtype=float).reshape(-1, 5)
    if fs is None:
        table[:, 3:] += 1
    else:
        table[:, 3:] /= _scalar(fs, "fs")
    return table


def _carrier(x, fc, fs):
    data = np.asarray(x, dtype=float)
    if data.ndim == 2 and data.shape[0] == 1:
        data = data.ravel()
    if data.ndim > 2 or not data.size:
        raise ValueError("x must be a nonempty vector or matrix")
    fs, fc = _scalar(fs, "fs"), _scalar(fc, "fc")
    if fc <= 0 or fs <= 0 or fc >= fs / 2:
        raise ValueError("Need 0 < fc < fs/2")
    t = np.arange(data.shape[0]) / fs
    return data, fc, fs, (t if data.ndim == 1 else t[:, None]), t


def modulate(x, fc, fs, method="am", opt=None, *, nargout=1):
    """Modulate a message signal with a carrier.

    Methods: 'am'/'amdsb-sc', 'amdsb-tc', 'amssb', 'fm', 'pm', 'qam' (opt is the second message).
    Optional second output is the time vector.

    Example: modulate(sin(linspace(0, 12, 100)), 0.25, 1, 'am')
    """
    data, fc, fs, tt, t = _carrier(x, fc, fs)
    method = str(method).lower()
    carrier, quad = np.cos(2 * np.pi * fc * tt), np.sin(2 * np.pi * fc * tt)
    if method in ("am", "amdsb-sc"):
        y = data * carrier
    elif method == "amdsb-tc":
        offset = min(float(np.min(data)), 0.0) if opt is None else _scalar(opt, "opt")
        y = (data - offset) * carrier
    elif method == "amssb":
        y = data * carrier + np.imag(_sig.hilbert(data, axis=0)) * quad
    elif method == "fm":
        k = (fc / fs) * 2 * np.pi / np.max(np.abs(data)) if opt is None else _scalar(opt, "opt")
        y = np.cos(2 * np.pi * fc * tt + k * np.cumsum(data, axis=0))
    elif method == "pm":
        k = (np.pi / 2) / np.max(np.abs(data)) if opt is None else _scalar(opt, "opt")
        y = np.cos(2 * np.pi * fc * tt + k * data)
    elif method == "qam":
        second = np.asarray(opt, dtype=float)
        if second.shape != data.shape and second.ravel().shape != data.shape:
            raise ValueError("qam needs a second message the same size as x in opt")
        y = data * carrier + second.reshape(data.shape) * quad
    else:
        raise ValueError("Unsupported method; use am, amdsb-sc, amdsb-tc, amssb, fm, pm or qam")
    return _outputs(nargout, y, t)


def demod(y, fc, fs, method="am", opt=None, *, nargout=1):
    """Demodulate a modulated signal (inverse of modulate).

    amdsb-tc adds back opt (default 0). AM variants use a 5th-order Butterworth low-pass of cutoff fc with zero phase; fm/pm default to
    unit-peak message scaling. qam returns both messages when nargout=2.

    Example: demod(modulate(sin(linspace(0, 12, 200)), 0.25, 1, 'am'), 0.25, 1, 'am')
    """
    data, fc, fs, tt, _ = _carrier(y, fc, fs)
    method = str(method).lower()
    b, a = _sig.butter(5, 2 * fc / fs)
    lpf = lambda v: _sig.filtfilt(b, a, v, axis=0)
    carrier, quad = np.cos(2 * np.pi * fc * tt), np.sin(2 * np.pi * fc * tt)
    if method in ("am", "amdsb-sc", "amssb"):
        return lpf(2 * data * carrier)
    if method == "amdsb-tc":
        offset = 0.0 if opt is None else _scalar(opt, "opt")
        return lpf(2 * data * carrier) + offset
    if method == "qam":
        first, second = lpf(2 * data * carrier), lpf(2 * data * quad)
        return first if nargout == 1 else (first, second)
    z = _sig.hilbert(data, axis=0) * np.exp(-2j * np.pi * fc * tt)
    phase = np.unwrap(np.angle(z), axis=0)
    if method == "pm":
        k = np.pi / 2 if opt is None else _scalar(opt, "opt")
        return phase / k
    if method == "fm":
        k = (fc / fs) * 2 * np.pi if opt is None else _scalar(opt, "opt")
        return np.diff(phase, axis=0, prepend=phase[:1]) / k
    raise ValueError("Unsupported method; use am, amdsb-sc, amdsb-tc, amssb, fm, pm or qam")


# --------------------------------------------------------------------------- time-frequency

def _wigner(x, y, fs, label):
    first = np.asarray(x).ravel()
    second = np.asarray(y).ravel()
    n = first.size
    if n < 4 or n > 4096 or second.size != n:
        raise ValueError(f"{label} needs equal-length inputs with 4 to 4096 samples")
    first = _sig.hilbert(first) if np.isrealobj(first) else first
    second = _sig.hilbert(second) if np.isrealobj(second) else second
    half = (n - 1) // 2
    lagged = np.zeros((n, n), dtype=complex)
    for i in range(n):
        reach = min(i, n - 1 - i, half)
        taus = np.arange(-reach, reach + 1)
        lagged[taus % n, i] = first[i + taus] * second[i - taus].conj()
    wd = np.fft.fft(lagged, axis=0)
    fs = 1.0 if fs is None else _scalar(fs, "fs")
    return wd, np.arange(n) / (2 * n) * fs, np.arange(n) / fs


def wvd(x, fs=None, *, nargout=1):
    """Wigner-Ville distribution (rectangular lag window, analytic signal for real input).

    Returns an N-by-N matrix, frequencies in [0, fs/2) (cycles/sample when fs is omitted) and times.

    Example: wvd(cos(linspace(0, 20, 32)), nargout=3)
    """
    wd, f, t = _wigner(x, x, fs, "wvd")
    return _outputs(nargout, wd.real, f, t)


def xwvd(x, y, fs=None, *, nargout=1):
    """Cross Wigner-Ville distribution of two equal-length signals.

    Complex N-by-N output; frequency and time vectors as in wvd.

    Example: xwvd(cos(linspace(0, 20, 32)), sin(linspace(0, 20, 32)), nargout=3)
    """
    return _outputs(nargout, *_wigner(x, y, fs, "xwvd"))


# --------------------------------------------------------------------------- filter design helpers

def firpmord(f, a, dev, fs=2, *, nargout=4):
    """Estimate the order of a Parks-McClellan FIR design (Kaiser/Herrmann formula).

    Returns [n, fo, ao, w] for firpm. The order is the usual estimate and should be verified.

    Example: firpmord([1500, 2000], [1, 0], [0.01, 0.001], 8000, nargout=4)
    """
    edges = _real_vector(f, "f")
    amps, devs = _real_vector(a, "a"), _real_vector(dev, "dev")
    fs = _scalar(fs, "fs")
    if edges.size != 2 * (amps.size - 1) or devs.size != amps.size or amps.size < 2:
        raise ValueError("Need len(f) = 2*(len(a)-1) and len(dev) = len(a)")
    if np.any(np.diff(edges) < 0) or np.any(devs <= 0):
        raise ValueError("f must be nondecreasing and dev positive")
    rel = np.where(amps > 0, devs / np.where(amps > 0, amps, 1), devs)
    nyquist = fs / 2

    def order(df, d1, d2):
        l1, l2 = np.log10(d1), np.log10(d2)
        dinf = (5.309e-3 * l1**2 + 7.114e-2 * l1 - 4.761e-1) * l2 + (-2.66e-3 * l1**2 - 5.941e-1 * l1 - 4.278e-1)
        g = 11.01217 + 0.51244 * (l1 - l2)
        return dinf / df - g * df + 1

    sizes = []
    for i in range(amps.size - 1):
        df = (edges[2 * i + 1] - edges[2 * i]) / fs
        if df <= 0:
            raise ValueError("Transition bands must have positive width")
        d1, d2 = (rel[i], rel[i + 1]) if amps[i] >= amps[i + 1] else (rel[i + 1], rel[i])
        sizes.append(order(df, d1, d2))
    n = max(1, int(np.ceil(max(sizes))))
    if amps[-1] != 0 and n % 2:
        n += 1
    fo = np.concatenate(([0.0], edges / nyquist, [1.0]))
    ao = np.repeat(amps, 2)
    w = rel.max() / rel
    return _outputs(nargout, n, fo, ao, w)


def intfilt(r, l, alpha, *, nargout=1):
    """Interpolation FIR filter, Lagrange form: intfilt(r, l, 'lagrange').

    Interpolates by r using l original samples on each side; length 2*r*l-1 and unit gain at the
    original samples.

    Example: intfilt(2, 1, 'lagrange')
    """
    if not isinstance(alpha, str) or alpha.lower() != "lagrange":
        raise ValueError("Only the 'lagrange' interpolation filter is supported")
    r, l = _whole(r, 1, "r"), _whole(l, 1, "l")
    taps = np.arange(-(r * l - 1), r * l)
    h = np.zeros(taps.size)
    for k, tap in enumerate(taps):
        x = abs(tap) / r
        m = int(np.floor(x))
        nodes = np.arange(m - l + 1, m + l + 1)
        if 0 not in nodes:
            continue
        value = 1.0
        for node in nodes:
            if node != 0:
                value *= (x - node) / (0 - node)
        h[k] = value
    return h.reshape(1, -1)


# --------------------------------------------------------------------------- decomposition

def fillgaps(x, maxlen=None, order=None):
    """Fill NaN gaps by forward/backward autoregressive extrapolation.

    Each gap is bridged from up to maxlen valid samples per side with an AR(order) least-squares
    model (defaults: maxlen = 3 * longest gap but at least 8, order = maxlen/3) and blended with
    linearly varying weights.

    Example: fillgaps([1, 2, 3, float('nan'), 5, 6, 7, 8, 9, 10], 6, 2)
    """
    data = _real_vector(x, "x", allow_nan=True)
    out = data.copy()
    mask = np.isnan(data)
    if not mask.any():
        return out.reshape(np.shape(x)) if np.ndim(x) else out
    if mask.all():
        raise ValueError("x has no valid samples")
    runs, i = [], 0
    while i < data.size:
        if mask[i]:
            j = i
            while j < data.size and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    longest = max(b - a for a, b in runs)
    length = max(3 * longest, 8) if maxlen is None else _whole(maxlen, 2, "maxlen")
    p = max(1, length // 3) if order is None else _whole(order, 1, "order")

    def fit(segment):
        segment = segment - segment.mean()
        if segment.size <= p + 1:
            return None
        rows = np.array([segment[k:k + p] for k in range(segment.size - p)])
        back = np.array([segment[k + 1:k + p + 1] for k in range(segment.size - p)])
        design = np.vstack((rows, back[:, ::-1]))
        target = np.concatenate((segment[p:], segment[:segment.size - p]))
        return np.linalg.lstsq(design, target, rcond=None)[0]

    def extend(segment, coefficients, count):
        mean, work = segment.mean(), list(segment - segment.mean())
        for _ in range(count):
            work.append(float(np.dot(coefficients, work[-p:])))
        return np.array(work[len(segment):]) + mean

    for a, b in runs:
        gap = b - a
        left = data[max(0, a - length):a]
        right = data[b:b + length]
        left, right = left[~np.isnan(left)], right[~np.isnan(right)]
        forward = backward = None
        if left.size > p + 1:
            c = fit(left)
            forward = extend(left, c, gap)
        if right.size > p + 1:
            c = fit(right[::-1])
            backward = extend(right[::-1], c, gap)[::-1]
        if forward is None and backward is None:
            raise ValueError("Not enough valid samples around a gap")
        if forward is None:
            out[a:b] = backward
        elif backward is None:
            out[a:b] = forward
        else:
            weight = 1 - (np.arange(gap) + 1) / (gap + 1)
            out[a:b] = weight * forward + (1 - weight) * backward
    return out.reshape(np.shape(x)) if np.ndim(x) else out


def _extrema_indices(h):
    d = np.diff(h)
    sign = np.sign(d)
    for i in range(1, sign.size):  # propagate over plateaus
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    turn = np.flatnonzero(sign[:-1] * sign[1:] < 0) + 1
    return turn[sign[turn - 1] > 0], turn[sign[turn - 1] < 0]


def _envelope(h, idx):
    pts = np.unique(np.concatenate(([0], idx, [h.size - 1])))
    if pts.size >= 4:
        return CubicSpline(pts, h[pts])(np.arange(h.size))
    return np.interp(np.arange(h.size), pts, h[pts])


def emd(x, *, SiftRelativeTolerance=0.2, SiftMaxIterations=100, MaxNumIMF=10, MaxEnergyRatio=20,
        nargout=2):
    """Empirical mode decomposition by sifting with cubic-spline envelopes.

    Returns [imf, residual, info]; imf has one column per IMF and sum(imf, axis=1) + residual
    reproduces x exactly. Decomposition stops at MaxNumIMF, a monotonic residual, or when the
    signal-to-residual energy ratio exceeds MaxEnergyRatio dB.

    Example: emd(sin(linspace(0, 60, 200)) + sin(linspace(0, 6, 200)), nargout=3)
    """
    data = _real_vector(x, "x")
    tol = _scalar(SiftRelativeTolerance, "SiftRelativeTolerance")
    limit, count = _whole(SiftMaxIterations, 1, "SiftMaxIterations"), _whole(MaxNumIMF, 1, "MaxNumIMF")
    ratio = _scalar(MaxEnergyRatio, "MaxEnergyRatio")
    residual, imfs, iters, ext, zc = data.copy(), [], [], [], []
    energy = float(np.sum(data**2))
    for _ in range(count):
        maxima, minima = _extrema_indices(residual)
        if maxima.size + minima.size < 3 or maxima.size < 2 and minima.size < 2:
            break
        h, used = residual.copy(), 0
        for used in range(1, limit + 1):
            maxima, minima = _extrema_indices(h)
            if maxima.size < 2 or minima.size < 2:
                break
            mean = (_envelope(h, maxima) + _envelope(h, minima)) / 2
            new = h - mean
            change = np.sum((h - new) ** 2) / max(np.sum(h**2), 1e-300)
            h = new
            if change < tol:
                break
        imfs.append(h)
        iters.append(used)
        ext.append(int(_extrema_indices(h)[0].size + _extrema_indices(h)[1].size))
        zc.append(int(np.sum(h[:-1] * h[1:] < 0)))
        residual = residual - h
        left = float(np.sum(residual**2))
        if left == 0 or (energy > 0 and 10 * np.log10(energy / left) >= ratio):
            break
    imf = np.array(imfs).T if imfs else np.zeros((data.size, 0))
    info = {"NumIMF": len(imfs), "NumExtrema": ext, "NumZerocrossings": zc, "NumSifting": iters,
            "RelativeTolerance": tol}
    return _outputs(nargout, imf, residual.reshape(-1, 1), info)


def vmd(x, *, NumIMFs=5, PenaltyFactor=1000, MaxIterations=500, AbsoluteTolerance=1e-6, nargout=2):
    """Variational mode decomposition (Dragomiretskiy-Zosso ADMM with mirror extension).

    Returns [imf, residual, info]; info holds normalized CenterFrequencies (cycles/sample) and
    NumIterations. Modes are ordered by increasing center frequency and initialized on a uniform grid.

    Example: vmd(sin(linspace(0, 60, 256)) + sin(linspace(0, 15, 256)), NumIMFs=2, nargout=3)
    """
    data = _real_vector(x, "x")
    k = _whole(NumIMFs, 1, "NumIMFs")
    alpha = _scalar(PenaltyFactor, "PenaltyFactor")
    iterations, tolerance = _whole(MaxIterations, 1, "MaxIterations"), _scalar(AbsoluteTolerance, "AbsoluteTolerance")
    n = data.size
    if n < 8:
        raise ValueError("x needs at least 8 samples")
    h = n // 2
    mirrored = np.concatenate((data[:h][::-1], data, data[-h:][::-1]))
    size = mirrored.size
    freqs = (np.arange(1, size + 1) / size) - 0.5 - 1 / size
    spectrum = np.fft.fftshift(np.fft.fft(mirrored))
    spectrum[:size // 2] = 0
    omega = np.arange(k) * (0.5 / k)
    modes = np.zeros((k, size), dtype=complex)
    dual = np.zeros(size, dtype=complex)
    half = slice(size // 2, size)
    used = 0
    for used in range(1, iterations + 1):
        previous = modes.copy()
        for m in range(k):
            others = modes.sum(axis=0) - modes[m]
            modes[m] = (spectrum - others - dual / 2) / (1 + alpha * (freqs - omega[m]) ** 2)
            power = np.abs(modes[m, half]) ** 2
            omega[m] = float(np.sum(freqs[half] * power) / max(np.sum(power), 1e-300))
        dual = dual + 0.5 * (modes.sum(axis=0) - spectrum)  # dual ascent, tau = 0.5
        change = np.sum(np.abs(modes - previous) ** 2) / size
        if change < tolerance:
            break
    order = np.argsort(omega)
    full = np.zeros((k, size), dtype=complex)
    full[:, half] = modes[order][:, half]
    full[:, 1:size // 2 + 1] = np.conj(modes[order][:, half][:, ::-1])
    full[:, 0] = np.conj(full[:, -1])
    time = np.real(np.fft.ifft(np.fft.ifftshift(full, axes=1), axis=1))
    imf = time[:, h:h + n].T
    info = {"CenterFrequencies": omega[order], "NumIterations": used}
    return _outputs(nargout, imf, (data - imf.sum(axis=1)).reshape(-1, 1), info)


def numeric_signal_m28_groups():
    return {
        "Signal analysis (M28)": (
            marcumq, cusum, findchangepts, pmusic, peig, rootmusic, rooteig, rainflow, modulate,
            demod, wvd, xwvd, firpmord, intfilt, fillgaps, emd, vmd,
        ),
        "Wavelets (M28)": (
            biorwavf, rbiowavf, ddencmp, wdencmp, wdenoise, modwtvar, measerr, depo2ind, ind2depo,
        ),
        "Filter design (M28)": (iirlp2lp, iirlp2hp, iirlp2bp, iirlp2bs, ca2tf),
        "Audio (M28)": (kbdwin, mdct, imdct, pinknoise, mls, integratedLoudness),
    }
