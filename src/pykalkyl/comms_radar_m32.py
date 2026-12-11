"""M32 radar, sonar, detection-theory and array-processing commands (pure numpy/scipy)."""

import math

import numpy as np
from scipy import special, stats

from .comms_util_m28 import number, positive, real, ret, scalar
from .statistical_learning import _outputs

_BOLTZMANN = 1.380649e-23
_C = 299792458.0


def _db(x):
    return 10.0 ** (np.asarray(x, float) / 10.0)


def _gains(gain):
    g = real(gain, "Gain").reshape(-1)
    if g.size == 1:
        return _db(g[0]), _db(g[0])
    if g.size == 2:
        return _db(g[0]), _db(g[1])
    raise ValueError("Gain must be a scalar or a [transmit receive] pair")


def _radar_const(lam, pt, tau, rcs, gain, loss, ts):
    lam, pt, tau = (scalar(positive(v, n), n) for v, n in ((lam, "lambda"), (pt, "Pt"), (tau, "tau")))
    gt, gr = _gains(gain)
    sigma = positive(rcs, "RCS")
    return (pt * tau * gt * gr * lam ** 2 * sigma / ((4 * np.pi) ** 3 * _BOLTZMANN * scalar(positive(ts, "Ts"), "Ts")
                                                      * _db(scalar(loss, "Loss"))))


def radareqrng(lambda_, snr, pt, tau, rcs=1, gain=20, loss=0, ts=290, customfactor=0):
    """Maximum detection range in metres for a monostatic or bistatic (two-gain) radar link.

    snr and gain/loss/customfactor are in dB; customfactor is added to the received SNR budget.

    Example: radareqrng(0.03, 10, 1e5, 1e-6, rcs=2)
    """
    k = _radar_const(lambda_, pt, tau, rcs, gain, loss, ts)
    snr_lin = _db(real(snr, "SNR") - scalar(customfactor, "CustomFactor"))
    return ret((k / snr_lin) ** 0.25)


def radareqpow(lambda_, range_, snr, tau, rcs=1, gain=20, loss=0, ts=290, customfactor=0):
    """Peak transmit power in watts needed to reach a target at the given range with the given SNR (dB).

    Example: radareqpow(0.03, 20e3, 10, 1e-6)
    """
    r = positive(range_, "Range")
    k1 = _radar_const(lambda_, 1.0, tau, rcs, gain, loss, ts)
    snr_lin = _db(real(snr, "SNR") - scalar(customfactor, "CustomFactor"))
    return ret(snr_lin * r ** 4 / k1)


def radareqsnr(lambda_, range_, pt, tau, rcs=1, gain=20, loss=0, ts=290, customfactor=0):
    """Received SNR in dB for a target at the given range (metres).

    Example: radareqsnr(0.03, 20e3, 1e5, 1e-6)
    """
    r = positive(range_, "Range")
    k = _radar_const(lambda_, pt, tau, rcs, gain, loss, ts)
    return ret(10 * np.log10(k / r ** 4) + scalar(customfactor, "CustomFactor"))


# ---------------------------------------------------------------- detection curves

def _threshold(pfa, n):
    return special.gammainccinv(n, pfa)


def _pd(snr_lin, pfa, kind, n):
    snr_lin, pfa = np.broadcast_arrays(snr_lin, pfa)
    if kind == "nonfluctuatingcoherent":
        return 0.5 * special.erfc(special.erfcinv(2 * pfa) - np.sqrt(n * snr_lin))
    t = _threshold(pfa, n)
    if kind == "nonfluctuatingnoncoherent":
        return stats.ncx2.sf(2 * t, 2 * n, 2 * n * snr_lin)
    if kind == "swerling2":
        return special.gammaincc(n, t / (1 + snr_lin))
    if kind == "swerling1":
        if n == 1:
            return np.exp(-t / (1 + snr_lin))
        a = 1 + 1 / (n * snr_lin)
        return (1 - special.gammainc(n - 1, t) + a ** (n - 1) * special.gammainc(n - 1, t / a)
                * np.exp(-t / (1 + n * snr_lin)))
    raise ValueError("Unsupported signal type")


_KINDS = {"nonfluctuatingcoherent", "nonfluctuatingnoncoherent", "swerling1", "swerling2"}


def _kind(signaltype):
    k = str(signaltype).lower()
    if k not in _KINDS:
        raise ValueError("signaltype must be NonfluctuatingCoherent, NonfluctuatingNoncoherent, Swerling1 or Swerling2")
    return k


def _npulses(n):
    v = scalar(positive(n, "NumPulses"), "NumPulses")
    if v != int(v):
        raise ValueError("NumPulses must be a positive integer")
    return int(v)


def rocpfa(pfa, signaltype="NonfluctuatingCoherent", numpulses=1, minsnr=0, maxsnr=20, numpoints=101, *, nargout=1):
    """Detection probability versus per-pulse SNR (dB) for fixed false-alarm probabilities.

    Returns Pd (one column per pfa) and the SNR column; signal types: NonfluctuatingCoherent, NonfluctuatingNoncoherent, Swerling1, Swerling2.

    Example: pd, snr = rocpfa([1e-6, 1e-8], nargout=2)
    """
    p = np.atleast_1d(real(pfa, "Pfa")).reshape(-1)
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("Pfa must be strictly between 0 and 1")
    snr = np.linspace(scalar(minsnr, "MinSNR"), scalar(maxsnr, "MaxSNR"), int(scalar(numpoints, "NumPoints")))
    pd = _pd(_db(snr)[:, None], p[None, :], _kind(signaltype), _npulses(numpulses))
    return _outputs(nargout, pd, snr.reshape(-1, 1))


def rocsnr(snrdb, signaltype="NonfluctuatingCoherent", numpulses=1, minpfa=1e-10, maxpfa=1, numpoints=101, *, nargout=1):
    """Detection probability versus false-alarm probability (log-spaced) for fixed per-pulse SNRs in dB.

    Returns Pd (one column per SNR) and the Pfa column.

    Example: pd, pfa = rocsnr([3, 6, 9], nargout=2)
    """
    s = np.atleast_1d(real(snrdb, "SNR")).reshape(-1)
    lo, hi = scalar(positive(minpfa, "MinPfa"), "MinPfa"), scalar(positive(maxpfa, "MaxPfa"), "MaxPfa")
    if lo >= hi:
        raise ValueError("MinPfa must be smaller than MaxPfa")
    pfa = np.logspace(np.log10(lo), np.log10(hi), int(scalar(numpoints, "NumPoints")))
    pfa_in = np.clip(pfa, 0, 1 - 1e-15)
    pd = _pd(_db(s)[None, :], pfa_in[:, None], _kind(signaltype), _npulses(numpulses))
    return _outputs(nargout, pd, pfa.reshape(-1, 1))


def shnidman(pd, pfa, n=1, sw=0):
    """Required single-pulse SNR in dB from Shnidman's empirical equations, Swerling cases 0-4.

    Example: shnidman(0.9, 1e-6, 4, 1)
    """
    pd, pfa = scalar(pd, "Pd"), scalar(pfa, "Pfa")
    n = scalar(positive(n, "N"), "N")
    if not (0 < pd < 1 and 0 < pfa < 1):
        raise ValueError("Pd and Pfa must be strictly between 0 and 1")
    sw = int(scalar(sw, "Sw"))
    if sw == 5:
        sw = 0
    if sw not in (0, 1, 2, 3, 4):
        raise ValueError("Sw must be 0, 1, 2, 3 or 4")
    alpha = 0.25 if n >= 40 else 0.0
    eta = (math.sqrt(-0.8 * math.log(4 * pfa * (1 - pfa)))
           + math.copysign(1, pd - 0.5) * math.sqrt(-0.8 * math.log(4 * pd * (1 - pd))))
    xinf = eta * (eta + 2 * math.sqrt(n / 2 + (alpha - 0.25)))
    if sw == 0:
        c = 0.0
    else:
        k = {1: 1.0, 2: n, 3: 2.0, 4: 2.0 * n}[sw]
        c1 = (((17.7006 * pd - 18.4496) * pd + 14.5339) * pd - 3.525) / k
        c2 = (math.exp(27.31 * pd - 25.14) + (pd - 0.8) * (0.7 * math.log(1e-5 / pfa) + (2 * n - 20) / 80)) / k
        c = c1 if pd <= 0.872 else c1 + c2
    return float(c + 10 * math.log10(xinf / n))


def npwgnthresh(pfa, numpulses=1, dettype="noncoherent", outscale="db"):
    """Detection threshold for white Gaussian noise: dB SNR value (outscale 'db') or amplitude ratio ('linear').

    dettype is 'real', 'coherent' or 'noncoherent'.

    Example: npwgnthresh(1e-6, 4, 'coherent')
    """
    p = real(pfa, "Pfa")
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("Pfa must be strictly between 0 and 1")
    n = _npulses(numpulses)
    kind, scale = str(dettype).lower(), str(outscale).lower()
    if scale not in ("db", "linear"):
        raise ValueError("outscale must be 'db' or 'linear'")
    if kind == "real":
        lin = np.sqrt(2 * n) * special.erfcinv(2 * p)
    elif kind == "coherent":
        lin = np.sqrt(n) * special.erfcinv(2 * p)
    elif kind == "noncoherent":
        lin = np.sqrt(special.gammainccinv(n, p))
    else:
        raise ValueError("dettype must be 'real', 'coherent' or 'noncoherent'")
    if scale == "db":
        if np.any(p >= 0.5):
            raise ValueError("The dB form needs Pfa below 0.5; use 'linear'")
        return ret(20 * np.log10(lin))
    return ret(lin)


def pulsint(x, method="noncoherent"):
    """Integrate pulses stored as columns: sum of samples ('coherent') or of squared magnitudes ('noncoherent').

    Example: pulsint([[1, 2], [3, 4], [5, 6]], 'coherent')
    """
    a = number(x, "x")
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError("x must be a matrix with one pulse per column")
    m = str(method).lower()
    if m == "coherent":
        return a.sum(axis=1)
    if m == "noncoherent":
        return (np.abs(a) ** 2).sum(axis=1)
    raise ValueError("method must be 'coherent' or 'noncoherent'")


# ---------------------------------------------------------------- geometry, FMCW and propagation

def az2broadside(az, el):
    """Broadside angle in degrees of the direction (az, el) in degrees, for a linear array on the y axis.

    Example: az2broadside(30, 20)
    """
    a, e = np.broadcast_arrays(real(az, "az"), real(el, "el"))
    if np.any(np.abs(e) > 90):
        raise ValueError("el must lie within [-90, 90]")
    return ret(np.degrees(np.arcsin(np.sin(np.radians(a)) * np.cos(np.radians(e)))))


def broadside2az(broad, el):
    """Azimuth in degrees corresponding to broadside angle broad at elevation el (all in degrees).

    Example: broadside2az(20, 10)
    """
    b, e = np.broadcast_arrays(real(broad, "broadang"), real(el, "el"))
    if np.any(np.abs(b) > 90) or np.any(np.abs(e) > 90):
        raise ValueError("Angles must lie within [-90, 90]")
    s = np.sin(np.radians(b)) / np.cos(np.radians(e))
    if np.any(np.abs(s) > 1 + 1e-12):
        raise ValueError("broadside angle is not reachable at this elevation")
    return ret(np.degrees(np.arcsin(np.clip(s, -1, 1))))


def azelaxes(az, el):
    """3x3 matrix (3x3xM for vectors) whose columns are the radial, azimuth and elevation unit vectors.

    Example: azelaxes(30, 10)
    """
    a, e = np.broadcast_arrays(np.atleast_1d(real(az, "az")), np.atleast_1d(real(el, "el")))
    if a.ndim != 1 or np.any(np.abs(a) > 180) or np.any(np.abs(e) > 90):
        raise ValueError("az must lie in [-180, 180], el in [-90, 90], both scalars or vectors")
    a, e = np.radians(a), np.radians(e)
    z = np.zeros_like(a)
    m = np.array([[np.cos(e) * np.cos(a), -np.sin(a), -np.sin(e) * np.cos(a)],
                  [np.cos(e) * np.sin(a), np.cos(a), -np.sin(e) * np.sin(a)],
                  [np.sin(e), z, np.cos(e)]])
    return m[:, :, 0] if a.size == 1 else m


def stretchfreq2rng(freq, slope, refrng, v=_C):
    """Range in metres from the stretch-processing beat frequency, refrng + v*freq/(2*slope).

    Example: stretchfreq2rng(1e5, 1e12, 5000)
    """
    s = scalar(slope, "slope")
    if s == 0:
        raise ValueError("slope must be nonzero")
    return ret(scalar(refrng, "refrng") + scalar(positive(v, "v"), "v") * real(freq, "freq") / (2 * s))


def rdcoupling(fd, slope, c=_C):
    """Range offset in metres caused by Doppler shift fd on a linear FM sweep: -c*fd/(2*slope).

    Example: rdcoupling(1000, 1e12)
    """
    s = scalar(slope, "slope")
    if s == 0:
        raise ValueError("slope must be nonzero")
    return ret(-scalar(positive(c, "c"), "c") * real(fd, "fd") / (2 * s))


def dechirp(x, xref):
    """Mix a received signal with a reference sweep: xref .* conj(x), per column of x.

    Example: dechirp([1+1j, 2, 3j], [1, 1j, 2])
    """
    a, r = number(x, "x"), number(xref, "xref").reshape(-1)
    one = a.ndim == 1
    a = a.reshape(-1, 1) if one else a
    if a.ndim != 2 or a.shape[0] != r.size:
        raise ValueError("xref must have one sample per row of x")
    out = r[:, None] * np.conj(a)
    return out[:, 0] if one else out


def friisrxpow(lambda_, r, pt, gain=0, loss=0, pathlossexp=2):
    """Received power in watts from the Friis relation; gain in dBi (per link, or a 2-row [tx; rx] matrix), loss in dB.

    Example: friisrxpow(0.69, 10e3, 0.5, gain=[[3], [5]])
    """
    lam, rr, p = (positive(v, n) for v, n in ((lambda_, "lambda"), (r, "R"), (pt, "Pt")))
    g = real(gain, "Gain")
    if g.ndim == 2 and g.shape[0] == 2:
        gt, gr = g[0], g[1]
    elif g.ndim <= 1:
        gt = gr = g
    else:
        raise ValueError("Gain must be a vector or a 2-row matrix")
    n = scalar(positive(pathlossexp, "PathLossExponent"), "PathLossExponent")
    return ret(p * _db(gt) * _db(gr) * lam ** 2 / ((4 * np.pi) ** 2 * rr ** n) / _db(scalar(loss, "Loss")))


def fresneldist(aper, lambda_):
    """Fresnel distance 0.62*sqrt(D^3/lambda) in metres for aperture D and wavelength lambda (metres).

    Example: fresneldist(2, 0.03)
    """
    return ret(0.62 * np.sqrt(positive(aper, "aper") ** 3 / positive(lambda_, "lambda")))


def sonareqsnr(sl, nl, di, tl, ts=None):
    """Sonar-equation SNR in dB; passive without ts, active (round-trip loss, one-way tl given) with ts.

    Example: sonareqsnr(130, 45, 25, 60, 25)
    """
    base = scalar(sl, "SL") - scalar(nl, "NL") + scalar(di, "DI")
    t = scalar(positive(tl, "TL"), "TL")
    return base - t if ts is None else base - 2 * t + scalar(ts, "TS")


def sonareqtl(sl, snr, nl, di, ts=None):
    """One-way transmission loss in dB that yields the requested sonar SNR; active form when ts is given.

    Example: sonareqtl(130, 15, 45, 25, 25)
    """
    base = scalar(sl, "SL") - scalar(snr, "SNR") - scalar(nl, "NL") + scalar(di, "DI")
    return base if ts is None else (base + scalar(ts, "TS")) / 2


def sonareqsl(snr, nl, di, tl, ts=None):
    """Source level in dB needed for the requested SNR; passive without ts, active with ts.

    Example: sonareqsl(15, 45, 25, 60, 25)
    """
    base = scalar(snr, "SNR") + scalar(nl, "NL") - scalar(di, "DI")
    t = scalar(positive(tl, "TL"), "TL")
    return base + t if ts is None else base + 2 * t - scalar(ts, "TS")


def dopsteeringvec(dopplerfreq, numpulses, prf=1):
    """Slow-time steering matrix exp(j*2*pi*fd*n/prf), n = 0..numpulses-1, one column per Doppler value.

    Example: dopsteeringvec(200, 4, 1000)
    """
    fd = np.atleast_1d(real(dopplerfreq, "dopplerfreq")).reshape(-1)
    n = _npulses(numpulses)
    p = scalar(positive(prf, "PRF"), "PRF")
    if np.any(np.abs(fd) > p / 2):
        raise ValueError("Doppler frequencies must not exceed half the PRF")
    return np.exp(2j * np.pi * np.arange(n)[:, None] * fd[None, :] / p)


def delayseq(data, delay, fs=None):
    """Shift each column by delay samples (seconds when fs is given); positive delays, same length, zero fill, linear interpolation.

    Example: delayseq([1, 2, 3, 4], 1)
    """
    x = number(data, "data")
    one = x.ndim == 1
    x = x.reshape(-1, 1) if one else x
    d = real(delay, "delay").reshape(-1)
    if fs is not None:
        d = d * scalar(positive(fs, "fs"), "fs")
    if d.size == 1:
        d = np.full(x.shape[1], d[0])
    if d.size != x.shape[1]:
        raise ValueError("delay must be a scalar or have one entry per column")
    n = x.shape[0]
    grid = np.arange(-1, n + 1)
    out = np.zeros(x.shape, dtype=complex if np.iscomplexobj(x) else float)
    for j in range(x.shape[1]):
        t = np.arange(n) - d[j]
        padded = np.concatenate([[0], x[:, j], [0]])
        out[:, j] = np.interp(t, grid, padded.real, left=0.0, right=0.0)
        if np.iscomplexobj(x):
            out[:, j] = out[:, j] + 1j * np.interp(t, grid, padded.imag, left=0.0, right=0.0)
    return out[:, 0] if one else out


def cylinder2strip(r):
    """Width of the flat strip electrically equivalent to a round wire of radius r: 4*r.

    Example: cylinder2strip(0.02)
    """
    return ret(4 * positive(r, "r"))


def strip2cylinder(w):
    """Radius of the round wire equivalent to a strip of width w: w/4.

    Example: strip2cylinder(0.08)
    """
    return ret(positive(w, "w") / 4)


def helixpitch2spacing(a, r):
    """Turn spacing 2*pi*r*tan(a) of a helix with pitch angle a (degrees) and radius r (metres).

    Example: helixpitch2spacing(12, 0.02)
    """
    ang = real(a, "a")
    if np.any((ang <= 0) | (ang >= 90)):
        raise ValueError("Pitch angle must lie strictly between 0 and 90 degrees")
    return ret(2 * np.pi * positive(r, "r") * np.tan(np.radians(ang)))


# ---------------------------------------------------------------- number theory helpers

def crt(res, div):
    """Smallest nonnegative integer x with mod(x, div(k)) == res(k) (moduli may share factors if consistent).

    Example: crt([2, 3, 6], [9, 10, 11])
    """
    r, m = real(res, "res").reshape(-1), real(div, "div").reshape(-1)
    if r.size != m.size or r.size == 0:
        raise ValueError("res and div must be vectors of equal nonzero length")
    if np.any(r != np.round(r)) or np.any(m != np.round(m)) or np.any(r < 0) or np.any(m < 1):
        raise ValueError("res must be nonnegative integers and div positive integers")
    x, mod = 0, 1
    for ri, mi in zip(r.astype(int).tolist(), m.astype(int).tolist()):
        g = math.gcd(mod, mi)
        if (ri - x) % g:
            raise ValueError("The congruences are inconsistent")
        step = ((ri - x) // g * pow(mod // g, -1, mi // g)) % (mi // g) if mi // g > 1 else 0
        x += mod * step
        mod = mod * mi // g
        x %= mod
    return int(x)


def iscoprime(x, *, nargout=1):
    """Test positive integers: overall gcd equal to 1, all pairwise coprime, pair indices (1-based) and pair gcds.

    Example: iscp, ispcp = iscoprime([9, 15, 25], nargout=2)
    """
    v = real(x, "x").reshape(-1)
    if v.size < 2 or np.any(v != np.round(v)) or np.any(v < 1):
        raise ValueError("x must hold at least two positive integers")
    v = v.astype(int)
    pairs = [(i, j) for i in range(v.size) for j in range(i + 1, v.size)]
    pg = np.array([math.gcd(int(v[i]), int(v[j])) for i, j in pairs])
    overall = int(np.gcd.reduce(v)) == 1
    return _outputs(nargout, overall, bool(np.all(pg == 1)),
                    np.array(pairs).T + 1, pg)


# ---------------------------------------------------------------- array processing on covariance matrices

def _cov(r, label="R"):
    a = number(r, label)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"{label} must be a square matrix")
    return (a + a.conj().T) / 2


def _nsig(nsig, n):
    k = scalar(positive(nsig, "nsig"), "nsig")
    if k != int(k) or k >= n:
        raise ValueError("nsig must be a positive integer smaller than the number of elements")
    return int(k)


def spsmooth(r, l, option=None):
    """Spatial smoothing of an N-by-N covariance with L overlapping subarrays; 'fb' adds forward-backward averaging.

    Example: spsmooth([[2, 1, 0], [1, 2, 1], [0, 1, 2]], 2)
    """
    a = number(r, "R")
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("R must be a square matrix")
    n = a.shape[0]
    k = scalar(positive(l, "L"), "L")
    if k != int(k) or k >= n:
        raise ValueError("L must be a positive integer smaller than the matrix size")
    k = int(k)
    m = n - k + 1
    out = sum(a[i:i + m, i:i + m] for i in range(k)) / k
    if option is not None:
        if str(option).lower() != "fb":
            raise ValueError("Unknown option; use 'fb'")
        out = (out + np.fliplr(np.flipud(out.conj()))) / 2
    return out


def rootmusicdoa(r, nsig, spacing=0.5):
    """Root-MUSIC arrival angles in degrees (ascending) for a uniform linear array; spacing in wavelengths.

    Example: rootmusicdoa(steervec([0, .5, 1, 1.5], [20, -30]) @ steervec([0, .5, 1, 1.5], [20, -30]).conj().T + .01 * eye(4), 2)
    """
    a = _cov(r)
    n = a.shape[0]
    k = _nsig(nsig, n)
    d = scalar(positive(spacing, "ElementSpacing"), "ElementSpacing")
    w, v = np.linalg.eigh(a)
    en = v[:, : n - k]
    c = en @ en.conj().T
    coeff = np.array([np.trace(c, offset=j - (n - 1)) for j in range(2 * n - 1)])
    roots = np.roots(coeff[::-1])
    roots = roots[np.abs(roots) <= 1 + 1e-6]
    roots = roots[np.argsort(np.abs(np.abs(roots) - 1))]
    picked = []
    for z in roots:
        if all(abs(np.angle(z * np.conj(q))) > 1e-4 for q in picked):
            picked.append(z)
        if len(picked) == k:
            break
    roots = np.array(picked)
    if roots.size < k:
        raise ValueError("Could not locate enough roots inside the unit circle")
    s = np.angle(roots) / (2 * np.pi * d)
    if np.any(np.abs(s) > 1):
        s = np.clip(s, -1, 1)
    return np.sort(np.degrees(np.arcsin(s)))


def espritdoa(r, nsig, spacing=0.5):
    """Total-least-squares ESPRIT arrival angles in degrees (ascending) for a uniform linear array.

    Example: espritdoa(steervec([0, .5, 1, 1.5], [20, -30]) @ steervec([0, .5, 1, 1.5], [20, -30]).conj().T + .01 * eye(4), 2)
    """
    a = _cov(r)
    n = a.shape[0]
    k = _nsig(nsig, n)
    if n < 2:
        raise ValueError("R needs at least two elements")
    d = scalar(positive(spacing, "ElementSpacing"), "ElementSpacing")
    w, v = np.linalg.eigh(a)
    es = v[:, n - k:]
    e12 = np.hstack([es[:-1], es[1:]])
    u, s, vh = np.linalg.svd(e12, full_matrices=True)
    vv = vh.conj().T
    noise = vv[:, k:]
    psi = -noise[:k] @ np.linalg.inv(noise[k:])
    phi = np.linalg.eigvals(psi)
    sn = np.clip(np.angle(phi) / (2 * np.pi * d), -1, 1)
    return np.sort(np.degrees(np.arcsin(sn)))


def _order_test(x, fb, penalty):
    a = number(x, "X")
    if a.ndim != 2:
        raise ValueError("X must be a snapshot matrix with one time sample per row")
    kk, n = a.shape
    if kk < n:
        raise ValueError("Need at least as many snapshots as sensors")
    s = a.conj().T @ a / kk
    use_fb = fb is not None
    if use_fb:
        if str(fb).lower() != "fb":
            raise ValueError("Unknown option; use 'fb'")
        s = s + np.fliplr(np.flipud(s.conj()))
    lam = np.sort(np.linalg.eigvalsh(s))[::-1]
    lam = np.maximum(lam, np.finfo(float).tiny)
    cost = []
    for d in range(n):
        tail = lam[d:]
        ld = kk * (n - d) * (np.log(tail.mean()) - np.mean(np.log(tail)))
        cost.append(ld + penalty(d, n, kk, use_fb))
    return int(np.argmin(cost))


def mdltest(x, fb=None):
    """Number of signals from the minimum-description-length test on snapshots (rows) of an array; 'fb' optional.

    Example: mdltest(eye(3))
    """
    return _order_test(x, fb, lambda d, n, k, f: (0.25 * d * (2 * n - d + 1) if f else 0.5 * (d * (2 * n - d) + 1)) * np.log(k))


def aictest(x, fb=None):
    """Number of signals from the Akaike information criterion on snapshots (rows) of an array; 'fb' optional.

    Example: aictest(eye(3))
    """
    return _order_test(x, fb, lambda d, n, k, f: 0.5 * d * (2 * n - d + 1) if f else d * (2 * n - d))


# ---------------------------------------------------------------- motion models

def _states(state, size, label):
    a = real(state, label)
    one = a.ndim == 1
    a = a.reshape(-1, 1) if one else a
    if a.ndim != 2 or a.shape[0] not in size:
        raise ValueError(f"{label} must have {' or '.join(map(str, size))} rows")
    return a, one


def _block_f(n, per, dt):
    dt = scalar(dt, "dt")
    f = np.eye(per)
    for i in range(per):
        for j in range(i, per):
            f[i, j] = dt ** (j - i) / math.factorial(j - i)
    return np.kron(np.eye(n // per), f)


def constvel(state, dt=1):
    """Propagate constant-velocity states [x; vx; y; vy; (z; vz)] (columns) forward by dt.

    Example: constvel([0, 1, 0, 2], 3)
    """
    a, one = _states(state, (2, 4, 6), "state")
    out = _block_f(a.shape[0], 2, dt) @ a
    return out[:, 0] if one else out


def constveljac(state, dt=1):
    """State-transition Jacobian (matrix) of the constant-velocity model for the given state size.

    Example: constveljac([0, 1, 0, 2], 3)
    """
    a, _ = _states(state, (2, 4, 6), "state")
    return _block_f(a.shape[0], 2, dt)


def constacc(state, dt=1):
    """Propagate constant-acceleration states [x; vx; ax; y; vy; ay; (z; vz; az)] forward by dt.

    Example: constacc([0, 1, 2], 2)
    """
    a, one = _states(state, (3, 6, 9), "state")
    out = _block_f(a.shape[0], 3, dt) @ a
    return out[:, 0] if one else out


def constaccjac(state, dt=1):
    """State-transition Jacobian (matrix) of the constant-acceleration model.

    Example: constaccjac([0, 1, 2], 2)
    """
    a, _ = _states(state, (3, 6, 9), "state")
    return _block_f(a.shape[0], 3, dt)


def constturn(state, dt=1):
    """Propagate coordinated-turn states [x; vx; y; vy; w; (z; vz)] by dt, turn rate w in degrees per second.

    Example: constturn([0, 10, 0, 0, 90], 1)
    """
    a, one = _states(state, (5, 7), "state")
    dt = scalar(dt, "dt")
    x, vx, y, vy, w = a[:5]
    wr = np.radians(w)
    wd = wr * dt
    small = np.abs(wr) < 1e-9
    safe = np.where(small, 1.0, wr)
    s, c = np.sin(wd), np.cos(wd)
    nx = np.where(small, x + vx * dt, x + (vx * s - vy * (1 - c)) / safe)
    ny = np.where(small, y + vy * dt, y + (vx * (1 - c) + vy * s) / safe)
    rows = [nx, vx * c - vy * s, ny, vx * s + vy * c, w]
    if a.shape[0] == 7:
        rows += [a[5] + a[6] * dt, a[6]]
    out = np.array(rows)
    return out[:, 0] if one else out


def numeric_radar_m32_groups():
    return {
        "Radar equation": (radareqrng, radareqpow, radareqsnr, friisrxpow, fresneldist),
        "Detection": (rocpfa, rocsnr, shnidman, npwgnthresh, pulsint),
        "FMCW and geometry": (az2broadside, broadside2az, azelaxes, stretchfreq2rng, rdcoupling, dechirp,
                              dopsteeringvec, delayseq),
        "Sonar": (sonareqsnr, sonareqtl, sonareqsl),
        "Antenna formulas": (cylinder2strip, strip2cylinder, helixpitch2spacing),
        "Array processing": (spsmooth, rootmusicdoa, espritdoa, mdltest, aictest, crt, iscoprime),
        "Motion models": (constvel, constveljac, constacc, constaccjac, constturn),
    }
