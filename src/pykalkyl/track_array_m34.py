"""M34 array and signal commands: beamforming weights, tapers, ambiguity function, direction finding, polarization."""

import math

import numpy as np
from scipy import signal as _sig
from scipy import special

from .comms_util_m28 import number, positive, real, scalar
from .statistical_learning import _outputs

_C = 299792458.0


def _sq(a):
    a = np.asarray(a)
    return a.item() if a.size == 1 else a


# ---------------------------------------------------------------- geometry helpers

def _positions(pos):
    p = real(pos, "pos")
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.ndim != 2 or p.shape[0] not in (1, 2, 3) or p.shape[1] == 0:
        raise ValueError("pos must have 1, 2 or 3 rows (y; y,z; or x,y,z) and at least one column")
    zeros = np.zeros((1, p.shape[1]))
    if p.shape[0] == 1:
        return np.vstack((zeros, p, zeros))
    if p.shape[0] == 2:
        return np.vstack((zeros, p))
    return p


def _directions(ang, name="ang"):
    a = real(ang, name)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2 or a.shape[0] not in (1, 2) or a.shape[1] == 0:
        raise ValueError(f"{name} must be 1-by-M azimuths or 2-by-M azimuth/elevation pairs")
    if a.shape[0] == 1:
        a = np.vstack((a, np.zeros_like(a)))
    if np.any(np.abs(a[0]) > 180) or np.any(np.abs(a[1]) > 90):
        raise ValueError(f"{name} azimuths must lie in [-180, 180] and elevations in [-90, 90]")
    az, el = np.radians(a)
    return np.vstack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))


def _steer(pos, ang):
    return np.exp(2j * np.pi * (_positions(pos).T @ _directions(ang)))


def _quantize(w, nqbits):
    nq = scalar(nqbits, "nqbits")
    if nq != int(nq) or nq < 0:
        raise ValueError("nqbits must be a nonnegative integer")
    if nq == 0:
        return w
    step = 2 * np.pi / 2 ** int(nq)
    return np.abs(w) * np.exp(1j * np.round(np.angle(w) / step) * step)


def _cov(c, size=None):
    m = number(c, "cov").astype(complex)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("cov must be a square matrix")
    if size is not None and m.shape[0] != size:
        raise ValueError("cov must have one row per sensor")
    return m


# ---------------------------------------------------------------- beamforming weights

def cbfweights(pos, ang, nqbits=0):
    """Conventional (delay-and-sum) beamformer weights: the steering vector of each direction divided by the element count.

    pos holds sensor positions in wavelengths (1-by-N along y, 2-by-N in the yz plane or 3-by-N); ang gives azimuths or
    azimuth/elevation columns in degrees. nqbits quantizes the weight phase to 2^nqbits levels. Returns an N-by-M matrix.

    Example: cbfweights([0, 0.5, 1, 1.5], [0, 30])
    """
    a = _steer(pos, ang)
    return _quantize(a / a.shape[0], nqbits)


def mvdrweights(pos, ang, cov, nqbits=0):
    """Minimum-variance distortionless-response weights S^-1 a / (a^H S^-1 a) for each direction of ang.

    cov is the N-by-N sensor covariance; positions in wavelengths and angles in degrees. nqbits quantizes the steering-vector
    phase before the weights are formed. Returns an N-by-M matrix.

    Example: mvdrweights([0, 0.5, 1, 1.5], [10], [[2, 0.5, 0, 0], [0.5, 2, 0.5, 0], [0, 0.5, 2, 0.5], [0, 0, 0.5, 2]])
    """
    a = _steer(pos, ang)
    s = _cov(cov, a.shape[0])
    a = _quantize(a, nqbits)
    sa = np.linalg.solve(s, a)
    return sa / np.sum(a.conj() * sa, axis=0)


def lcmvweights(constr, resp, cov):
    """Linearly constrained minimum-variance weights w = S^-1 C (C^H S^-1 C)^-1 R satisfying C^H w = R.

    constr is N-by-K (K <= N), resp the K desired responses and cov the N-by-N covariance. Returns a length-N vector.

    Example: lcmvweights([[1, 1], [1, -1], [1, 1j], [1, 0]], [1, 0], [[3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 3, 0], [0, 0, 0, 3]])
    """
    c = number(constr, "constr").astype(complex)
    if c.ndim == 1:
        c = c.reshape(-1, 1)
    r = number(resp, "resp").astype(complex).reshape(-1)
    s = _cov(cov, c.shape[0])
    if c.ndim != 2 or c.shape[1] > c.shape[0] or r.size != c.shape[1]:
        raise ValueError("constr must be N-by-K with K <= N and resp must have K entries")
    sc = np.linalg.solve(s, c)
    return sc @ np.linalg.solve(c.conj().T @ sc, r)


def slcweights(wd, C):
    """Sidelobe-cancelling weights: the part of the desired weights wd orthogonal to the constraint columns of C.

    wc = wd - C (C^H C)^-1 C^H wd, so the result has zero response for every column of C.

    Example: slcweights([0, 0, 1, 0], [[1], [1j], [-1], [-1j]])
    """
    w = number(wd, "wd").astype(complex).reshape(-1)
    c = number(C, "C").astype(complex)
    c = c.reshape(-1, 1) if c.ndim == 1 else c
    if c.ndim != 2 or c.shape[0] != w.size:
        raise ValueError("C must have one row per element of wd")
    return w - c @ np.linalg.solve(c.conj().T @ c, c.conj().T @ w)


def nullweights(pos, angd, angn):
    """Weights with unit response toward angd and exact nulls toward every direction in angn.

    The conventional steering vector for angd is projected away from the null directions and rescaled for unit gain
    in the desired direction. Positions in wavelengths, angles in degrees; returns a length-N vector.

    Example: nullweights([0, 0.5, 1, 1.5, 2, 2.5], 0, [-40, 35])
    """
    ad = _steer(pos, angd)
    if ad.shape[1] != 1:
        raise ValueError("angd must describe a single direction")
    an = _steer(pos, angn)
    if an.shape[1] >= an.shape[0]:
        raise ValueError("The number of null directions must be smaller than the number of sensors")
    w = slcweights(ad[:, 0], an)
    gain = np.vdot(w, ad[:, 0])
    if abs(gain) < 1e-12:
        raise ValueError("A null direction coincides with the desired direction")
    return w / np.conj(gain)


def sensorcov(pos, ang, ncov=0, scov=1):
    """Sensor covariance matrix A S A^H + N of plane waves arriving from the directions ang.

    ncov is a noise power (scalar), per-sensor powers (vector) or a full N-by-N matrix; scov is a common power, per-signal
    powers or an M-by-M signal covariance. Positions in wavelengths, angles in degrees.

    Example: sensorcov([0, 0.5, 1], [30, 60], 0.1)
    """
    a = _steer(pos, ang)
    n, m = a.shape
    sc = np.asarray(number(scov, "scov"))
    if sc.ndim == 2:
        if sc.shape != (m, m):
            raise ValueError("scov must be M-by-M for M directions")
        sig = sc.astype(complex)
    else:
        v = sc.reshape(-1)
        if v.size not in (1, m) or np.any(v.real < 0):
            raise ValueError("scov must be a nonnegative scalar, M powers or an M-by-M matrix")
        sig = np.diag(np.broadcast_to(v, (m,))).astype(complex)
    nc = np.asarray(number(ncov, "ncov"))
    if nc.ndim == 2:
        if nc.shape != (n, n):
            raise ValueError("ncov must be N-by-N")
        noise = nc.astype(complex)
    else:
        v = nc.reshape(-1)
        if v.size not in (1, n) or np.any(v.real < 0):
            raise ValueError("ncov must be a nonnegative scalar, N powers or an N-by-N matrix")
        noise = np.diag(np.broadcast_to(v, (n,))).astype(complex)
    return a @ sig @ a.conj().T + noise


def whiteningmat(Ncov, *, OutputNoisePower=1):
    """Whitening matrix W with W Ncov W^H = P I, built from the Cholesky factor of the noise covariance.

    Ncov must be Hermitian positive definite; P is OutputNoisePower (default 1).

    Example: whiteningmat([[2, 0.5], [0.5, 1]])
    """
    m = number(Ncov, "Ncov")
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("Ncov must be a square matrix")
    p = scalar(positive(OutputNoisePower, "OutputNoisePower"), "OutputNoisePower")
    if not np.allclose(m, m.conj().T):
        raise ValueError("Ncov must be Hermitian")
    try:
        chol = np.linalg.cholesky(m)
    except np.linalg.LinAlgError:
        raise ValueError("Ncov must be positive definite") from None
    out = math.sqrt(p) * np.linalg.inv(chol)
    return out.real if np.isrealobj(m) else out


def taylortaperc(pos, diam, nbar=4, sll=-30, cpos=None):
    """Taylor taper weights for element positions on a circular aperture (rings of nearly equal sidelobes).

    pos is 2-by-N or 3-by-N in metres, diam the aperture diameter, nbar the number of near-in equal sidelobes and sll the
    sidelobe level in dB (negative). The taper is normalized to 1 at the centre; elements must lie within the aperture
    radius around cpos (default: centroid). Returns a length-N vector.

    Example: taylortaperc([[0, 0.1, -0.1, 0], [0, 0, 0, 0.1]], 0.5, 4, -30)
    """
    p = real(pos, "pos")
    if p.ndim != 2 or p.shape[0] not in (2, 3):
        raise ValueError("pos must be 2-by-N or 3-by-N")
    d = scalar(positive(diam, "diam"), "diam")
    n = scalar(positive(nbar, "nbar"), "nbar")
    if n != int(n):
        raise ValueError("nbar must be a positive integer")
    n = int(n)
    level = scalar(sll, "sll")
    if level >= 0:
        raise ValueError("sll must be negative")
    if cpos is None:
        centre = p.mean(axis=1, keepdims=True)
    else:
        centre = real(cpos, "cpos").reshape(-1, 1)
        if centre.shape[0] != p.shape[0]:
            raise ValueError("cpos must have as many entries as pos has rows")
    rho = np.linalg.norm(p - centre, axis=0) / (d / 2)
    if np.any(rho > 1 + 1e-9):
        raise ValueError("All elements must lie within the aperture diameter")
    zeros = special.jn_zeros(1, n)
    a = math.acosh(10 ** (-level / 20)) / math.pi
    sigma_n = zeros[n - 1] / math.sqrt(a ** 2 + (n - 0.5) ** 2)
    nulls = sigma_n * np.sqrt(a ** 2 + (np.arange(1, n) - 0.5) ** 2)
    coefficient = np.zeros(n - 1)
    for m in range(1, n):
        num = np.prod(1 - zeros[m - 1] ** 2 / nulls ** 2)
        others = [k for k in range(1, n) if k != m]
        den = np.prod(1 - zeros[m - 1] ** 2 / zeros[np.array(others) - 1] ** 2) if others else 1.0
        coefficient[m - 1] = -num / den / special.j0(zeros[m - 1])
    g = np.ones_like(rho)
    centre_value = 1.0 + coefficient.sum()
    for m in range(1, n):
        g = g + coefficient[m - 1] * special.j0(zeros[m - 1] * np.minimum(rho, 1.0))
    return g / centre_value


def noisefigure(nf, g, reftemp=290, *, nargout=1):
    """Cascaded noise figure (dB), total gain (dB) and noise temperature (K) of receiver stages (Friis formula).

    nf and g list the stage noise figures and gains in dB; the temperature output is reftemp times the cascaded noise
    factor. Outputs: cnf, cg, ctemp.

    Example: noisefigure([1.0, 0.5, 5.0], [15.0, -0.5, -7.0], 300, nargout=3)
    """
    f = np.atleast_1d(real(nf, "nf")).reshape(-1)
    gain = np.atleast_1d(real(g, "g")).reshape(-1)
    if f.size != gain.size or f.size == 0:
        raise ValueError("nf and g must be nonempty vectors of equal length")
    if np.any(f < 0):
        raise ValueError("nf must be nonnegative")
    t = scalar(reftemp, "reftemp")
    if t < 0:
        raise ValueError("reftemp must be nonnegative")
    fl = 10 ** (f / 10)
    gl = 10 ** (gain / 10)
    before = np.concatenate(([1.0], np.cumprod(gl)[:-1]))
    total = fl[0] + np.sum((fl[1:] - 1) / before[1:])
    return _outputs(nargout, float(10 * np.log10(total)), float(gain.sum()), float(t * total))


# ---------------------------------------------------------------- aperture formulas

def ap2beamwidth(d, lambda_, azb=1):
    """Half-power beamwidth (degrees) of an unweighted rectangular aperture: 180*azb*lambda/(pi*d); rows follow d.

    Example: ap2beamwidth(2, 0.02, 1.5)
    """
    dd = np.atleast_1d(positive(d, "d")).reshape(-1)
    lam = np.atleast_1d(positive(lambda_, "lambda")).reshape(-1)
    b = scalar(positive(azb, "azb"), "azb")
    return _sq(180 * b * lam[None, :] / (np.pi * dd[:, None]))


def beamwidth2ap(hpbw, lambda_, azb=1):
    """Aperture length (m) giving the half-power beamwidth hpbw (degrees): 180*azb*lambda/(pi*hpbw).

    Rows follow hpbw, columns follow lambda.

    Example: beamwidth2ap(1, 0.02)
    """
    bw = np.atleast_1d(positive(hpbw, "hpbw")).reshape(-1)
    lam = np.atleast_1d(positive(lambda_, "lambda")).reshape(-1)
    b = scalar(positive(azb, "azb"), "azb")
    return _sq(180 * b * lam[None, :] / (np.pi * bw[:, None]))


def beamwidth2gain(hpbw, at="IdealRectangular"):
    """Antenna gain (dBi) from half-power beamwidths in degrees for an ideal rectangular or a uniformly lit rectangular aperture.

    hpbw is a row of beamwidths (equal in both planes) or a 2-row matrix [azimuth; elevation]. IdealRectangular uses
    4*pi/(theta_az*theta_el); UniformRectangular uses 4*pi*0.886^2/(theta_az*theta_el).

    Example: beamwidth2gain([[1.4], [5]], 'UniformRectangular')
    """
    b = np.atleast_2d(positive(hpbw, "hpbw"))
    if b.shape[0] == 1:
        b = np.vstack((b, b))
    if b.shape[0] != 2:
        raise ValueError("hpbw must be a row vector or a two-row matrix")
    kind = str(at).lower()
    factors = {"idealrectangular": 1.0, "uniformrectangular": 0.886 ** 2}
    if kind not in factors:
        raise ValueError("at must be 'IdealRectangular' or 'UniformRectangular'")
    th = np.radians(b)
    return _sq(10 * np.log10(4 * np.pi * factors[kind] / (th[0] * th[1])))


# ---------------------------------------------------------------- waveform analysis

def ambgfun(x, Fs, PRF, *, Cut="2D", CutValue=0, nargout=1):
    """Normalized ambiguity function magnitude of a pulse x sampled at Fs (Hz); PRF in Hz limits the delay span.

    Cut is '2D' (Doppler rows, delay columns, FFT length the next power of two >= 2N-1), 'Delay' (delay held at CutValue in s)
    or 'Doppler' (Doppler held at CutValue in Hz). Outputs: afmag, then delay (s) and Doppler (Hz) axes.

    Example: ambgfun([1, 1, 1, 1, 1, 1, 1, 1], 1000, 10)
    """
    s = number(x, "x").astype(complex).reshape(-1)
    fs = scalar(positive(Fs, "Fs"), "Fs")
    scalar(positive(PRF, "PRF"), "PRF")
    n = s.size
    if n < 1 or not np.any(s):
        raise ValueError("x must be a nonempty, nonzero vector")
    energy = float(np.sum(np.abs(s) ** 2))
    lags = np.arange(-(n - 1), n)
    delay = lags / fs
    kind = str(Cut).lower()
    if kind not in ("2d", "delay", "doppler"):
        raise ValueError("Cut must be '2D', 'Delay' or 'Doppler'")
    if kind == "2d" and not np.isscalar(CutValue) and np.size(CutValue) != 1:
        raise ValueError("CutValue is only used with Cut='Delay' or 'Doppler'")
    idx = np.arange(n)

    def product(k):
        shifted = np.zeros(n, complex)
        if k >= 0:
            shifted[k:] = np.conj(s[: n - k])
        else:
            shifted[: n + k] = np.conj(s[-k:])
        return s * shifted

    if kind == "2d":
        m = 1 << int(np.ceil(np.log2(2 * n - 1)))
        out = np.empty((m, lags.size))
        for j, k in enumerate(lags):
            out[:, j] = np.abs(np.fft.ifft(product(int(k)), m) * m) / energy
        doppler = (np.arange(m) - m // 2) * fs / m
        out = np.fft.fftshift(out, axes=0)
        return _outputs(nargout, out, delay, doppler)
    if kind == "delay":
        values = np.atleast_1d(real(CutValue, "CutValue")).reshape(-1)
        span = n / fs
        if np.any(np.abs(values) > span):
            raise ValueError("CutValue must lie within the pulse duration")
        m = 1 << int(np.ceil(np.log2(2 * n - 1)))
        doppler = (np.arange(m) - m // 2) * fs / m
        cols = []
        for v in values:
            k = int(round(v * fs))
            cols.append(np.fft.fftshift(np.abs(np.fft.ifft(product(k), m) * m)) / energy)
        return _outputs(nargout, np.array(cols).T, doppler)
    values = np.atleast_1d(real(CutValue, "CutValue")).reshape(-1)
    if np.any(np.abs(values) > fs / 2):
        raise ValueError("CutValue must lie within +/- Fs/2")
    rows = []
    for fd in values:
        phase = np.exp(2j * np.pi * fd * idx / fs)
        rows.append([abs(np.sum(product(int(k)) * phase)) / energy for k in lags])
    return _outputs(nargout, np.array(rows), delay)


def gccphat(sig, refsig, fs=1, *, nargout=1):
    """Time delay (s) of each column of sig relative to refsig by phase-transform generalized cross-correlation.

    The cross spectrum is whitened to unit magnitude and transformed back; the delay is the lag of the largest magnitude
    (positive when sig lags). Outputs: tau (per channel), the correlation matrix R and the lag axis in seconds.

    Example: gccphat([0, 0, 1, 0.5, -1, 0, 0, 0], [1, 0.5, -1, 0, 0, 0, 0, 0], 1)
    """
    x = number(sig, "sig").astype(complex)
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    r = number(refsig, "refsig").astype(complex)
    r = r.reshape(-1, 1) if r.ndim == 1 else r
    rate = scalar(positive(fs, "fs"), "fs")
    n = x.shape[0]
    if x.ndim != 2 or r.shape[0] != n or r.shape[1] not in (1, x.shape[1]) or n < 2:
        raise ValueError("sig and refsig must have the same length; refsig has one column or one per channel")
    nfft = 1 << int(np.ceil(np.log2(2 * n - 1)))
    cross = np.fft.fft(x, nfft, axis=0) * np.conj(np.fft.fft(r, nfft, axis=0))
    mag = np.abs(cross)
    cross = np.where(mag > 1e-12 * max(mag.max(), 1e-300), cross / np.where(mag == 0, 1, mag), 0)
    corr = np.fft.ifft(cross, axis=0)
    full = np.vstack((corr[-(n - 1):], corr[:n]))
    lag = np.arange(-(n - 1), n) / rate
    tau = lag[np.argmax(np.abs(full), axis=0)]
    return _outputs(nargout, tau, full, lag)


def musicdoa(covmat, nsig, *, ScanAngles=None, ElementSpacing=0.5, nargout=1):
    """MUSIC arrival angles (degrees) for a uniform linear array; strongest spectrum peaks first.

    covmat is the Hermitian covariance, nsig the number of sources, ScanAngles the search grid (default -90:90) and
    ElementSpacing the spacing in wavelengths. Outputs: doas, spec, specang.

    Example: musicdoa(sensorcov([0, 0.5, 1, 1.5, 2, 2.5], [-20, 35], 0.01), 2)
    """
    c = _cov(covmat)
    n = c.shape[0]
    k = scalar(nsig, "nsig")
    if k != int(k) or not 1 <= k < n:
        raise ValueError("nsig must be an integer between 1 and the number of sensors minus one")
    k = int(k)
    d = scalar(positive(ElementSpacing, "ElementSpacing"), "ElementSpacing")
    grid = np.arange(-90.0, 91.0) if ScanAngles is None else np.atleast_1d(real(ScanAngles, "ScanAngles")).reshape(-1)
    if grid.size < 3 or np.any(np.diff(grid) <= 0) or np.any(np.abs(grid) > 90):
        raise ValueError("ScanAngles must be increasing and lie within [-90, 90]")
    _, vec = np.linalg.eigh((c + c.conj().T) / 2)
    noise = vec[:, : n - k]
    a = np.exp(2j * np.pi * d * np.outer(np.arange(n), np.sin(np.radians(grid))))
    spec = 1.0 / np.maximum(np.sum(np.abs(noise.conj().T @ a) ** 2, axis=0), 1e-300)
    peaks, _ = _sig.find_peaks(spec)
    if peaks.size < k:
        raise ValueError("Fewer spectrum peaks than requested signals")
    best = peaks[np.argsort(spec[peaks])[::-1][:k]]
    return _outputs(nargout, grid[best], spec, grid)


def radialspeed(Pos, V, RefPos=None, RefV=None):
    """Closing speed (m/s) of platforms along the line of sight to a reference; positive when they approach.

    Pos and V are 3-by-N columns of positions (m) and velocities (m/s); RefPos and RefV default to the origin at rest.

    Example: radialspeed([[20], [20], [0]], [[10], [10], [0]], [1, 1, 0])
    """
    p = real(Pos, "Pos")
    v = real(V, "V")
    p = p.reshape(3, 1) if p.ndim == 1 else p
    v = v.reshape(3, 1) if v.ndim == 1 else v
    if p.ndim != 2 or p.shape[0] != 3 or v.shape != p.shape:
        raise ValueError("Pos and V must be 3-by-N matrices of equal size")
    rp = np.zeros(3) if RefPos is None else real(RefPos, "RefPos").reshape(-1)
    rv = np.zeros(3) if RefV is None else real(RefV, "RefV").reshape(-1)
    if rp.size != 3 or rv.size != 3:
        raise ValueError("RefPos and RefV must have three entries")
    rel = p - rp[:, None]
    dist = np.linalg.norm(rel, axis=0)
    if np.any(dist == 0):
        raise ValueError("A platform coincides with the reference position")
    return _sq(-np.sum((v - rv[:, None]) * rel, axis=0) / dist)


# ---------------------------------------------------------------- polarization

def _jones(fv, name="fv"):
    """Return (2-by-N complex matrix, ratio flag)."""
    a = np.asarray(fv)
    if a.dtype.kind not in "biufc" or np.any(np.isnan(a)):
        raise ValueError(f"{name} must contain numbers (Inf is allowed for ratios)")
    a = a.astype(complex)
    if a.ndim == 1:
        if a.size == 2:
            return a.reshape(2, 1), False
        return a.reshape(1, -1), True
    if a.ndim == 2 and a.shape[0] == 2:
        return a, False
    if a.ndim == 2 and a.shape[0] == 1:
        return a, True
    raise ValueError(f"{name} must be a 2-by-N matrix, a length-2 vector or a row of ratios")


def _ratio_to_vec(p):
    p = np.asarray(p, complex).reshape(-1)
    vec = np.empty((2, p.size), complex)
    inf = ~np.isfinite(p)
    vec[0] = np.where(inf, 0, 1)
    vec[1] = np.where(inf, 1, p)
    return vec


def _fields(fv):
    m, ratio = _jones(fv)
    vec = _ratio_to_vec(m) if ratio else m
    if np.any(np.all(vec == 0, axis=0)):
        raise ValueError("Both field components of a column cannot be zero")
    return vec


def polratio(fv):
    """Polarization ratio Ev/Eh of each [Eh; Ev] column (Inf when Eh = 0).

    Example: polratio([[2, 1j], [1j, 1]])
    """
    m, ratio = _jones(fv)
    if ratio:
        raise ValueError("fv must be a 2-by-N matrix of [Eh; Ev] columns")
    if np.any(np.all(m == 0, axis=0)):
        raise ValueError("Both field components of a column cannot be zero")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(m[0] == 0, np.inf, m[1] / np.where(m[0] == 0, 1, m[0]))
    return _sq(out)


def pol2circpol(fv):
    """Convert linear components [Eh; Ev] to circular components [El; Er] = [(Eh - jEv); (Eh + jEv)]/sqrt(2).

    A row of Ev/Eh ratios is converted to Er/El ratios instead.

    Example: pol2circpol([2, 2])
    """
    m, ratio = _jones(fv)
    if ratio:
        p = m.reshape(-1)
        inf = ~np.isfinite(p)
        safe = np.where(inf, 0, p)
        return _sq(np.where(inf, -1.0 + 0j, (1 + 1j * safe) / (1 - 1j * safe)).reshape(1, -1))
    out = np.vstack((m[0] - 1j * m[1], m[0] + 1j * m[1])) / math.sqrt(2)
    return out.reshape(-1) if np.asarray(fv).ndim == 1 else out


def circpol2pol(cfv):
    """Convert circular components [El; Er] to linear [Eh; Ev] = [(El + Er); j(El - Er)]/sqrt(2); a row of ratios Er/El gives Ev/Eh.

    Example: circpol2pol([1, 1])
    """
    m, ratio = _jones(cfv, "cfv")
    if ratio:
        q = m.reshape(-1)
        inf = ~np.isfinite(q)
        safe = np.where(inf, 0, q)
        res = np.where(inf, -1j, 1j * (1 - safe) / (1 + safe))
        return _sq(res.reshape(1, -1))
    out = np.vstack((m[0] + m[1], 1j * (m[0] - m[1]))) / math.sqrt(2)
    return out.reshape(-1) if np.asarray(cfv).ndim == 1 else out


def stokes(fv):
    """Stokes parameters [S0; S1; S2; S3] of each field column [Eh; Ev] (or of Ev/Eh ratios, amplitude normalised).

    S0 = |Eh|^2+|Ev|^2, S1 = |Eh|^2-|Ev|^2, S2 = 2 Re(conj(Eh) Ev), S3 = 2 Im(conj(Eh) Ev).

    Example: stokes([[0.7071, 1], [0.7071j, 1]])
    """
    v = _fields(fv)
    cross = np.conj(v[0]) * v[1]
    out = np.vstack((np.abs(v[0]) ** 2 + np.abs(v[1]) ** 2, np.abs(v[0]) ** 2 - np.abs(v[1]) ** 2,
                     2 * cross.real, 2 * cross.imag))
    return out[:, 0] if np.asarray(fv).ndim == 1 and np.asarray(fv).size == 2 else out


def polellip(fv, *, nargout=1):
    """Polarization ellipse parameters: tilt tau and ellipticity epsilon (degrees), signed axial ratio and sense text.

    Positive epsilon (S3 > 0) is reported as left-handed with a negative axial ratio, as in stokes(). Outputs: tau,
    epsilon, ar, rs.

    Example: polellip([[2], [1]])
    """
    v = _fields(fv)
    cross = np.conj(v[0]) * v[1]
    s0 = np.abs(v[0]) ** 2 + np.abs(v[1]) ** 2
    s1 = np.abs(v[0]) ** 2 - np.abs(v[1]) ** 2
    s2, s3 = 2 * cross.real, 2 * cross.imag
    tau = 0.5 * np.degrees(np.arctan2(s2, s1))
    eps = 0.5 * np.degrees(np.arcsin(np.clip(s3 / s0, -1, 1)))
    if True:
        ar = np.where(np.abs(eps) < 1e-9, np.inf, -np.sign(eps) / np.tan(np.radians(np.maximum(np.abs(eps), 1e-12))))
    sense = []
    for e, a in zip(eps, ar):
        if abs(e) < 1e-9:
            sense.append("Linear")
        elif abs(abs(e) - 45) < 1e-9:
            sense.append("Left Circular" if e > 0 else "Right Circular")
        else:
            sense.append("Left Elliptical" if e > 0 else "Right Elliptical")
    tau = np.where(np.abs(tau) < 1e-12, 0.0, tau)
    return _outputs(nargout, _sq(tau), _sq(eps), _sq(ar), sense)


def polloss(fv_tr, fv_rcv):
    """Polarization mismatch loss (dB) between a transmitted field and a receive polarization, both [Eh; Ev] in one frame.

    -10*log10(|<P, E>|^2 / (|E|^2 |P|^2)); infinite for orthogonal polarizations.

    Example: polloss([1, 1], [1, 0])
    """
    e = _fields(fv_tr)
    p = _fields(fv_rcv)
    if e.shape[1] != 1 or p.shape[1] != 1:
        raise ValueError("fv_tr and fv_rcv must each be a single [Eh; Ev] field")
    rho = abs(np.vdot(p[:, 0], e[:, 0])) ** 2 / (np.linalg.norm(e) ** 2 * np.linalg.norm(p) ** 2)
    return float(np.inf if rho <= 1e-300 else -10 * math.log10(rho))
