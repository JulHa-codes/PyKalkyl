"""M34 radar commands: search/imaging range equations, losses, detection helpers and propagation geometry."""

import math

import numpy as np
from scipy import optimize, special, stats

from .comms_radar_m32 import shnidman
from .comms_util_m28 import positive, real, ret, scalar
from .statistical_learning import _outputs

_K = 1.380649e-23
_C = 299792458.0
_EARTH = 6371000.0


def _lin(db):
    return 10.0 ** (np.asarray(db, float) / 10.0)


def _vec(value, name):
    return np.atleast_1d(real(value, name)).reshape(-1)


def _pos_vec(value, name):
    return np.atleast_1d(positive(value, name)).reshape(-1)


def _unit(unitstr):
    factors = {"m": 1.0, "km": 1e3, "mi": 1609.344, "nmi": 1852.0}
    key = str(unitstr).lower()
    if key not in factors:
        raise ValueError("unitstr must be 'm', 'km', 'mi' or 'nmi'")
    return factors[key]


def _sq(a):
    a = np.asarray(a)
    return a.item() if a.size == 1 else a


def _col(a):
    return np.asarray(a, float).reshape(-1)


# ---------------------------------------------------------------- search radar equation

def _search_db(omega, tsearch, rcs, ts, loss, atm, prop, custom):
    om = scalar(positive(omega, "omega"), "omega")
    ts_s = scalar(positive(tsearch, "tsearch"), "tsearch")
    sig = _pos_vec(rcs, "RCS")
    tsys = scalar(positive(ts, "Ts"), "Ts")
    # decibel value of the factor  t_s * sigma * F^2 * Fc / (4 pi k Ts La^2 L Omega)  (without range and power-aperture terms)
    base = (10 * np.log10(ts_s * sig / (4 * np.pi * _K * tsys * om))
            + 2 * scalar(prop, "PropagationFactor") - 2 * scalar(atm, "AtmosphericLoss")
            - scalar(loss, "Loss") + scalar(custom, "CustomFactor"))
    return base


def radareqsearchsnr(range_, pap, omega, tsearch, *, RCS=1, Ts=290, Loss=0, AtmosphericLoss=0,
                     PropagationFactor=0, CustomFactor=0):
    """SNR (dB) of a volume-search radar from range (m), power-aperture product (W m^2), search solid angle (sr) and search time (s).

    The decibel terms Loss, AtmosphericLoss (one way, counted twice), PropagationFactor (one way, counted twice) and
    CustomFactor are applied to the classical search equation; returns a vector of SNR values.

    Example: radareqsearchsnr(100e3, 100, 0.2*3.141592653589793, 4)
    """
    r = _pos_vec(range_, "range")
    p = _pos_vec(pap, "pap")
    base = _search_db(omega, tsearch, RCS, Ts, Loss, AtmosphericLoss, PropagationFactor, CustomFactor)
    r, p = np.broadcast_arrays(r, p)
    return _col(10 * np.log10(p) + base - 40 * np.log10(r))


def radareqsearchrng(snr, pap, omega, tsearch, *, RCS=1, Ts=290, Loss=0, CustomFactor=0, unitstr="m"):
    """Largest detection range of a volume-search radar for required SNR (dB), power-aperture product, solid angle and search time.

    Result is in metres unless unitstr is 'km', 'mi' or 'nmi'.

    Example: radareqsearchrng(20, 105, 0.2*3.141592653589793, 4)
    """
    s = _vec(snr, "snr")
    p = _pos_vec(pap, "pap")
    base = _search_db(omega, tsearch, RCS, Ts, Loss, 0, 0, CustomFactor)
    s, p = np.broadcast_arrays(s, p)
    return _col(10 ** ((10 * np.log10(p) + base - s) / 40) / _unit(unitstr))


def radareqsearchpap(range_, snr, omega, tsearch, *, RCS=1, Ts=290, Loss=0, AtmosphericLoss=0,
                     PropagationFactor=0, CustomFactor=0):
    """Power-aperture product (W m^2) a volume-search radar needs for range (m) and required SNR (dB).

    Inverse of radareqsearchsnr with the same loss conventions.

    Example: radareqsearchpap(100e3, 20, 0.2*3.141592653589793, 4)
    """
    r = _pos_vec(range_, "range")
    s = _vec(snr, "snr")
    base = _search_db(omega, tsearch, RCS, Ts, Loss, AtmosphericLoss, PropagationFactor, CustomFactor)
    r, s = np.broadcast_arrays(r, s)
    return _col(10 ** ((s + 40 * np.log10(r) - base) / 10))


def solidangle(az, el):
    """Solid angle (sr) of azimuth/elevation sectors; az and el are 2-by-K limit pairs in degrees.

    The azimuth sweep runs counter-clockwise from the first to the second limit; a lone 2-vector applies to all columns of the other argument.

    Example: solidangle([0, 65], [[-15, 20, 15], [5, 30, 80]])
    """
    a = real(az, "az")
    e = real(el, "el")
    a = a.reshape(2, -1) if a.ndim == 1 else a
    e = e.reshape(2, -1) if e.ndim == 1 else e
    if a.ndim != 2 or e.ndim != 2 or a.shape[0] != 2 or e.shape[0] != 2:
        raise ValueError("az and el must have two rows")
    if a.shape[1] != e.shape[1] and 1 not in (a.shape[1], e.shape[1]):
        raise ValueError("az and el must have equal column counts or one must be a single pair")
    if np.any(np.abs(a) > 180) or np.any(np.abs(e) > 90):
        raise ValueError("az must lie in [-180, 180] and el in [-90, 90]")
    sweep = np.radians((a[1] - a[0]) % 360.0)
    sweep = np.where((a[1] - a[0]) == 360, 2 * np.pi, sweep)
    out = sweep * (np.sin(np.radians(e[1])) - np.sin(np.radians(e[0])))
    return _sq(out)


def beamloss(is2d=False):
    """Beam-shape loss in dB for densely spaced Gaussian-beam dwells: 1.2338 dB (one angle) or 2.4677 dB (two angles).

    Example: beamloss(True)
    """
    if np.asarray(is2d).size != 1:
        raise ValueError("is2d must be a logical scalar")
    two = bool(np.asarray(is2d).item())
    value = 8 * math.log(2) / math.pi
    return float(10 * math.log10(value if two else math.sqrt(value)))


def matchinggain(pw, bw, lr=0):
    """Matched-filter SNR gain in dB, 10*log10(pw*bw) minus a window loss lr (dB); rows follow pw, columns follow bw.

    Example: matchinggain(100e-6, 5e6, 1.3)
    """
    p = _pos_vec(pw, "pw")
    b = _pos_vec(bw, "bw")
    loss = scalar(lr, "lr")
    if loss < 0:
        raise ValueError("lr must be nonnegative")
    out = 10 * np.log10(np.outer(p, b)) - loss
    return _sq(out)


def stcfactor(R, RC, X):
    """Sensitivity-time-control factor in dB: 10*X*log10(R/RC) for R below the cutoff RC and 0 dB beyond it.

    R are ranges (m, rows), RC and X are cutoff ranges and exponents in [3, 4] (columns).

    Example: stcfactor([10e3, 50e3, 80e3], 50e3, 3)
    """
    r = _pos_vec(R, "R")
    rc = _pos_vec(RC, "RC")
    x = _pos_vec(X, "X")
    if np.any((x < 3) | (x > 4)):
        raise ValueError("X must lie in [3, 4]")
    if x.size == 1:
        x = np.full(rc.size, x[0])
    if x.size != rc.size:
        raise ValueError("RC and X must have the same length or X must be scalar")
    ratio = r[:, None] / rc[None, :]
    out = np.where(ratio < 1, 10 * x[None, :] * np.log10(np.minimum(ratio, 1.0)), 0.0)
    return _sq(out)


def beamdwellfactor(r, hpbw, scanrate):
    """Beam-dwell factor in dB (a loss, so zero or negative) of a continuously scanning Gaussian beam.

    The echo delay 2R/c, measured in beam dwell times hpbw/scanrate, shifts the receive pattern; the factor is exp(-2 ln2 d^2).
    r in m, hpbw in degrees, scanrate in degrees per second; rows follow r.

    Example: beamdwellfactor([0, 50e3, 100e3], 1, 120)
    """
    rr = _vec(r, "r")
    if np.any(rr < 0):
        raise ValueError("r must be nonnegative")
    bw = _pos_vec(hpbw, "hpbw")
    sr = _pos_vec(scanrate, "scanrate")
    if bw.size > 1 and sr.size > 1 and bw.size != sr.size:
        raise ValueError("hpbw and scanrate must have the same length when both are vectors")
    dwell = bw / sr
    delta = (2 * rr[:, None] / _C) / dwell[None, :]
    out = -10 * np.log10(np.e) * 2 * math.log(2) * delta ** 2
    return _sq(out)


# ---------------------------------------------------------------- detection helpers

def detectability(PD, PFA, N=1, SW="Swerling0"):
    """Detectability factor (single-pulse SNR in dB for noncoherent integration of N pulses), rows follow PD, columns PFA.

    SW is 'Swerling0' to 'Swerling5'; Shnidman's empirical equations give the values (approximation).

    Example: detectability([0.5, 0.9], 1e-6, 4, 'Swerling1')
    """
    pd = _vec(PD, "PD")
    pf = _vec(PFA, "PFA")
    n = scalar(positive(N, "N"), "N")
    name = str(SW).lower()
    if not (name.startswith("swerling") and name[8:] in ("0", "1", "2", "3", "4", "5")):
        raise ValueError("SW must be one of Swerling0 ... Swerling5")
    case = int(name[8:])
    out = np.array([[shnidman(p, f, n, case) for f in pf] for p in pd])
    return _sq(out)


def _snr_nonfluct(pd, pfa, n):
    thr = special.gammainccinv(n, pfa)
    return optimize.brentq(lambda s: stats.ncx2.sf(2 * thr, 2 * n, 2 * n * 10 ** (s / 10)) - pd, -40, 60)


def binaryintloss(PD, PFA, N, M=None, *, nargout=1):
    """Binary (M-of-N) integration loss in dB versus ideal noncoherent integration, plus single-pulse Pd and Pfa.

    For square-law detection of a steady target, the single-pulse Pd and Pfa that give the overall PD and PFA with an
    M-of-N rule are solved exactly; the loss is the difference of the required per-pulse SNRs. M defaults to
    round(0.955*N^0.8). Rows follow PD, columns PFA. Outputs: LB, PDSP, PFASP.

    Example: binaryintloss(0.9, 1e-6, 24, 12)
    """
    pd = _vec(PD, "PD")
    pf = _vec(PFA, "PFA")
    if np.any((pd <= 0) | (pd >= 1)) or np.any((pf <= 0) | (pf >= 1)):
        raise ValueError("PD and PFA must lie strictly between 0 and 1")
    n = scalar(N, "N")
    if n != int(n) or n < 1:
        raise ValueError("N must be a positive integer")
    n = int(n)
    m = int(round(0.955 * n ** 0.8)) if M is None else scalar(M, "M")
    if m != int(m) or not 1 <= m <= n:
        raise ValueError("M must be an integer between 1 and N")
    m = int(m)
    lb = np.zeros((pd.size, pf.size))
    pds = np.zeros_like(lb)
    pfs = np.zeros_like(lb)
    for i, p in enumerate(pd):
        for j, f in enumerate(pf):
            ps = optimize.brentq(lambda q: stats.binom.sf(m - 1, n, q) - p, 1e-12, 1 - 1e-12, xtol=1e-14)
            fs = optimize.brentq(lambda q: stats.binom.sf(m - 1, n, q) - f, 1e-18, 1 - 1e-12, xtol=1e-18)
            pds[i, j], pfs[i, j] = ps, fs
            lb[i, j] = _snr_nonfluct(ps, fs, 1) - _snr_nonfluct(p, f, n)

    return _outputs(nargout, _sq(lb), _sq(pds), _sq(pfs))


def rocinterp(x, y, xq, mode):
    """Interpolate detection curves: mode 'snr-pd', 'pd-snr', 'pfa-pd' or 'pd-pfa' (x, y sample points, xq query points).

    Pd is interpolated on the normal-probability scale against SNR (linear in dB); Pfa/Pd pairs are interpolated in log-log
    scale. Matrices are processed column by column. Returns the interpolated values for xq.

    Example: rocinterp([13.5, 14.5], [0.4, 0.8], [14], 'snr-pd')
    """
    kind = str(mode).lower()
    if kind not in ("snr-pd", "pd-snr", "pfa-pd", "pd-pfa"):
        raise ValueError("mode must be 'snr-pd', 'pd-snr', 'pfa-pd' or 'pd-pfa'")
    xa = np.asarray(real(x, "x"), float)
    ya = np.asarray(real(y, "y"), float)
    q = _vec(xq, "xq")
    xa = xa.reshape(-1, 1) if xa.ndim == 1 else xa
    ya = ya.reshape(-1, 1) if ya.ndim == 1 else ya
    if xa.shape != ya.shape or xa.shape[0] < 2:
        raise ValueError("x and y must have the same size with at least two rows")
    cols = []
    for k in range(xa.shape[1]):
        a, b = xa[:, k], ya[:, k]
        if kind == "snr-pd":
            fa, fb, fq = a, stats.norm.ppf(b), q
        elif kind == "pd-snr":
            fa, fb, fq = stats.norm.ppf(a), b, stats.norm.ppf(q)
        else:
            fa, fb, fq = np.log10(a), np.log10(b), np.log10(q)
        order = np.argsort(fa)
        if np.any(np.diff(fa[order]) == 0):
            raise ValueError("x values must be unique in every column")
        res = np.interp(fq, fa[order], fb[order])
        if kind == "snr-pd":
            res = stats.norm.cdf(res)
        elif kind == "pd-pfa":
            res = 10 ** res
        elif kind == "pfa-pd":
            res = 10 ** res
        cols.append(res)
    out = np.array(cols).T
    return _sq(out[:, 0] if out.shape[1] == 1 else out)


# ---------------------------------------------------------------- earth geometry

def effearthradius(refgrad=-39e-9, *, nargout=1):
    """Effective Earth radius (m) and radius factor k from the refractivity gradient (per metre): k = 1/(1 + a*gradient).

    The geometric radius a is 6371 km; the default gradient gives k close to 4/3. Outputs: Re, k.

    Example: effearthradius(-39e-9)
    """
    g = scalar(refgrad, "refgrad")
    k = 1.0 / (1.0 + _EARTH * g)
    if k <= 0:
        raise ValueError("refgrad is too large (ray curvature exceeds Earth curvature)")
    return _outputs(nargout, _EARTH * k, k)


def _re(re):
    if re is None:
        return effearthradius()
    return scalar(positive(re, "Re"), "Re")


def _model(model):
    m = str(model).lower()
    if m not in ("curved", "flat"):
        raise ValueError("model must be 'Curved' or 'Flat'")
    return m


def horizonrange(H, Re=None, *, SurfaceHeight=0):
    """Distance (m) to the radio horizon for an antenna at height H; adds the leg to a raised surface when SurfaceHeight > 0.

    sqrt(2*Re*H + H^2) with effective Earth radius Re (default 4/3 Earth).

    Example: horizonrange(30)
    """
    h = real(H, "H")
    if np.any(h < 0):
        raise ValueError("H must be nonnegative")
    s = real(SurfaceHeight, "SurfaceHeight")
    if np.any(s < 0):
        raise ValueError("SurfaceHeight must be nonnegative")
    re = _re(Re)
    return ret(np.sqrt(2 * re * h + h ** 2) + np.sqrt(2 * re * s + s ** 2))


def _angles(num, den):
    return ret(np.degrees(np.arcsin(np.clip(num / den, -1.0, 1.0))))


def depressionang(H, R, MODEL="Curved", Re=None, *, TargetHeight=0):
    """Depression angle (degrees below horizontal at the sensor) toward a target at slant range R; sensor height H (m).

    Curved model uses the effective Earth radius Re; target height defaults to a surface target.

    Example: depressionang(300, 1000)
    """
    h, r, t = np.broadcast_arrays(real(H, "H"), positive(R, "R"), real(TargetHeight, "TargetHeight"))
    if _model(MODEL) == "flat":
        return _angles(h - t, r)
    re = _re(Re)
    return _angles((re + h) ** 2 - (re + t) ** 2 + r ** 2, 2 * r * (re + h))


def grazingang(H, R, MODEL="Curved", Re=None, *, TargetHeight=0):
    """Grazing angle (degrees) of the ray at the target for a sensor at height H and slant range R.

    Example: grazingang(300, 1000)
    """
    h, r, t = np.broadcast_arrays(real(H, "H"), positive(R, "R"), real(TargetHeight, "TargetHeight"))
    if _model(MODEL) == "flat":
        return _angles(h - t, r)
    re = _re(Re)
    return _angles((re + h) ** 2 - (re + t) ** 2 - r ** 2, 2 * r * (re + t))


def _method(Method):
    m = str(Method).lower()
    if m not in ("curved", "flat"):
        raise ValueError("Method must be 'Curved' or 'Flat'")
    return m


def height2range(tgtht, anht, el, *, Method="Curved", EffectiveEarthRadius=None):
    """Propagated range (m) to a target at height tgtht seen from height anht with launch elevation el (degrees).

    Curved Earth uses the effective radius; the exponential-atmosphere ray-trace method is not available.

    Example: height2range(1e3, 10, 2)
    """
    t, a, e = np.broadcast_arrays(real(tgtht, "tgtht"), real(anht, "anht"), real(el, "el"))
    if np.any(t < 0) or np.any(a < 0):
        raise ValueError("tgtht and anht must be nonnegative")
    s = np.sin(np.radians(e))
    if _method(Method) == "flat":
        return ret((t - a) / s)
    re = _re(EffectiveEarthRadius)
    ra = re + a
    return ret(-ra * s + np.sqrt((ra * s) ** 2 + (re + t) ** 2 - ra ** 2))


def range2height(r, anht, el, *, Method="Curved", EffectiveEarthRadius=None):
    """Target height (m) above ground for propagated range r, sensor height anht and launch elevation el (degrees).

    Example: range2height(300e3, 10, 0.5)
    """
    rr, a, e = np.broadcast_arrays(real(r, "r"), real(anht, "anht"), real(el, "el"))
    if np.any(rr < 0) or np.any(a < 0):
        raise ValueError("r and anht must be nonnegative")
    s = np.sin(np.radians(e))
    if _method(Method) == "flat":
        return ret(a + rr * s)
    re = _re(EffectiveEarthRadius)
    ra = re + a
    return ret(np.sqrt(ra ** 2 + rr ** 2 + 2 * rr * ra * s) - re)


def height2el(tgtht, anht, R, model="Curved", re=None):
    """Elevation angle (degrees) of a target at height tgtht and range R seen from a sensor at height anht.

    Example: height2el(8e3, 10, 300e3)
    """
    t, a, r = np.broadcast_arrays(real(tgtht, "tgtht"), real(anht, "anht"), positive(R, "R"))
    if _model(model) == "flat":
        return _angles(t - a, r)
    rad = _re(re)
    return _angles((rad + t) ** 2 - (rad + a) ** 2 - r ** 2, 2 * r * (rad + a))


def el2height(el, anht, R, model="Curved", re=None):
    """Target height (m) above ground for elevation el (degrees), sensor height anht and range R.

    Example: el2height(0.5, 10, 300e3)
    """
    return range2height(R, anht, el, Method=_model(model).capitalize(), EffectiveEarthRadius=re)


def height2grndrange(tgtht, anht, el, *, Method="Curved", EffectiveEarthRadius=None):
    """Ground (arc) range in metres to a target at height tgtht for launch elevation el (degrees) from height anht.

    Example: height2grndrange(1e3, 10, 2)
    """
    t, a, e = np.broadcast_arrays(real(tgtht, "tgtht"), real(anht, "anht"), real(el, "el"))
    rng = height2range(t, a, e, Method=Method, EffectiveEarthRadius=EffectiveEarthRadius)
    c = np.cos(np.radians(e))
    if _method(Method) == "flat":
        return ret(rng * c)
    re = _re(EffectiveEarthRadius)
    return ret(re * np.arcsin(np.clip(rng * c / (re + t), -1.0, 1.0)))


def _graz(graz):
    g = scalar(graz, "grazang")
    if not 0 <= g <= 90:
        raise ValueError("grazang must lie in [0, 90] degrees")
    return math.radians(g)


def grnd2slantrange(grndrng, grazang):
    """Slant range (m) from ground-range projection grndrng and grazing angle (degrees): grndrng/cos(grazang).

    Example: grnd2slantrange(1000, 30)
    """
    return ret(positive(grndrng, "grndrng") / math.cos(_graz(grazang)))


def slant2grndrange(slrng, grazang):
    """Ground-range projection (m) of slant range slrng at grazing angle (degrees): slrng*cos(grazang).

    Example: slant2grndrange(2000, 30)
    """
    return ret(positive(slrng, "slrng") * math.cos(_graz(grazang)))


def grnd2slantrngres(grndrngres, grazang):
    """Slant-range resolution (m) from ground-range resolution and grazing angle (degrees); rows follow grndrngres, columns grazang.

    Example: grnd2slantrngres(1, 30)
    """
    g = np.atleast_1d(real(grazang, "grazang")).reshape(-1)
    if np.any((g < 0) | (g > 90)):
        raise ValueError("grazang must lie in [0, 90] degrees")
    out = np.outer(_pos_vec(grndrngres, "grndrngres"), np.cos(np.radians(g)))
    return _sq(out)


def slant2grndrngres(slrngres, grazang):
    """Ground-range resolution (m) from slant-range resolution and grazing angle (degrees, below 90); rows follow slrngres, columns grazang.

    Example: slant2grndrngres(0.866, 30)
    """
    g = np.atleast_1d(real(grazang, "grazang")).reshape(-1)
    if np.any((g < 0) | (g >= 90)):
        raise ValueError("grazang must lie in [0, 90) degrees")
    out = np.outer(_pos_vec(slrngres, "slrngres"), 1 / np.cos(np.radians(g)))
    return _sq(out)


def refractionexp(Ns):
    """Decay exponent (1/km) of the exponential refractivity profile for surface refractivity Ns (N-units).

    Uses the reference-atmosphere relation Rexp = ln(Ns / (Ns - 7.32*exp(0.005577*Ns))).

    Example: refractionexp([200, 313, 450])
    """
    n = real(Ns, "Ns")
    if np.any(n <= 0):
        raise ValueError("Ns must be positive")
    drop = 7.32 * np.exp(0.005577 * n)
    if np.any(drop >= n):
        raise ValueError("Ns is outside the range of the reference atmosphere")
    return ret(np.log(n / (n - drop)))


def surfclutterrcs(NRCS, R, az, el, graz, tau, c=_C):
    """Radar cross section (m^2) of a surface clutter patch; the smaller of the beam-limited and pulse-limited areas times NRCS.

    NRCS in m^2/m^2, R in m, az and el beamwidths and graz grazing angle in degrees, tau pulse width in s.

    Example: surfclutterrcs(1, 1e3, 1, 3, 10, 10e-6)
    """
    nr = scalar(NRCS, "NRCS")
    rr = scalar(positive(R, "R"), "R")
    baz = math.radians(scalar(az, "az"))
    bel = math.radians(scalar(el, "el"))
    g = math.radians(scalar(graz, "graz"))
    tt = scalar(tau, "tau")
    cc = scalar(positive(c, "c"), "c")
    if baz < 0 or bel < 0 or tt < 0 or g <= 0 or g > math.pi / 2:
        raise ValueError("az, el and tau must be nonnegative and graz must lie in (0, 90]")
    beam = rr ** 2 * baz * bel / math.sin(g)
    pulse = rr * baz * (cc * tt / 2) / math.cos(g) if g < math.pi / 2 else math.inf
    return float(nr * min(beam, pulse))
