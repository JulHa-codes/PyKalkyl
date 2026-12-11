"""M34 synthetic-aperture radar commands: imaging geometry relations and the image-SNR range equation."""

import math

import numpy as np

from .comms_util_m28 import positive, real, scalar
from .statistical_learning import _outputs

_K = 1.380649e-23
_C = 299792458.0


def _sq(a):
    a = np.asarray(a)
    return a.item() if a.size == 1 else a


def _pv(value, name):
    return np.atleast_1d(positive(value, name)).reshape(-1)


def _grid(rows, cols):
    return rows[:, None], cols[None, :]


def _cone(angle, name="ConeAngle"):
    a = scalar(angle, name)
    if not 0 < a < 180:
        raise ValueError(f"{name} must lie strictly between 0 and 180 degrees")
    return math.sin(math.radians(a))


def _azb(value):
    return scalar(positive(value, "AzimuthBroadening"), "AzimuthBroadening")


def sarazres(r, lambda_, synlen, *, AzimuthBroadening=1, ConeAngle=90):
    """Azimuth (cross-range) resolution in metres: AzimuthBroadening*lambda*r / (2*synlen*sin(ConeAngle)).

    r and lambda may be vectors (rows follow r, columns follow lambda); synlen is the synthetic aperture length in metres.

    Example: sarazres(10e3, 0.03, 195, AzimuthBroadening=1.3)
    """
    a, b = _grid(_pv(r, "r"), _pv(lambda_, "lambda"))
    length = scalar(positive(synlen, "synlen"), "synlen")
    return _sq(_azb(AzimuthBroadening) * a * b / (2 * length * _cone(ConeAngle)))


def sarintang(lambda_, azres, azb=1):
    """Coherent integration angle in degrees needed for azimuth resolution azres (m): azb*lambda/(2*azres) in radians.

    Rows follow lambda, columns follow azres.

    Example: sarintang(0.03, 1, 1.3)
    """
    a, b = _grid(_pv(lambda_, "lambda"), _pv(azres, "azres"))
    return _sq(np.degrees(_azb(azb) * a / (2 * b)))


def sarinttime(a, b, c=None, d=None, *, AzimuthBroadening=1, ConeAngle=90):
    """Synthetic aperture time in seconds, either sarinttime(v, synlen) or sarinttime(r, lambda, v, azres).

    The first form is synlen/v (rows follow v). The second is AzimuthBroadening*lambda*r / (2*v*azres*sin(ConeAngle)) with
    scalar v and azres (rows follow r, columns follow lambda).

    Example: sarinttime(10e3, 0.03, 100, 1)
    """
    if c is None and d is None:
        v, length = _grid(_pv(a, "v"), _pv(b, "synlen"))
        return _sq(length / v)
    if c is None or d is None:
        raise ValueError("Use sarinttime(v, synlen) or sarinttime(r, lambda, v, azres)")
    rr, lam = _grid(_pv(a, "r"), _pv(b, "lambda"))
    v = scalar(positive(c, "v"), "v")
    res = scalar(positive(d, "azres"), "azres")
    return _sq(_azb(AzimuthBroadening) * lam * rr / (2 * v * res * _cone(ConeAngle)))


def sarlen(a, b=None, c=None, *, AzimuthBroadening=1, CoherentIntegrationAngle=0.1, ConeAngle=90):
    """Synthetic aperture length in metres for three situations: sarlen(v, t), sarlen(r) and sarlen(r, lambda, daz).

    v*t for velocity and time; r*angle/sin(ConeAngle) for a spotlight dwell of CoherentIntegrationAngle degrees; and
    AzimuthBroadening*lambda*r/daz for strip-map mode with antenna width daz.

    Example: sarlen(10e3, 0.05, 3, AzimuthBroadening=1.3)
    """
    if b is None and c is None:
        rr = _pv(a, "r")
        ang = scalar(CoherentIntegrationAngle, "CoherentIntegrationAngle")
        if not 0 <= ang <= 180:
            raise ValueError("CoherentIntegrationAngle must lie in [0, 180] degrees")
        return _sq(rr * math.radians(ang) / _cone(ConeAngle))
    if c is None:
        v, t = _grid(_pv(a, "v"), _pv(b, "t"))
        return _sq(v * t)
    rr, daz = _grid(_pv(a, "r"), _pv(c, "daz"))
    lam = scalar(positive(b, "lambda"), "lambda")
    return _sq(_azb(AzimuthBroadening) * lam * rr / daz)


def sarprf(v, daz, *, RollOff=1, ConeAngle=90):
    """Pulse repetition frequency (Hz) that samples the Doppler band of antenna width daz: RollOff*2*v*sin(ConeAngle)/daz.

    Rows follow v, columns follow daz.

    Example: sarprf(100, 1.5, RollOff=1.2)
    """
    a, b = _grid(_pv(v, "v"), _pv(daz, "daz"))
    roll = scalar(positive(RollOff, "RollOff"), "RollOff")
    return _sq(roll * 2 * a * _cone(ConeAngle) / b)


def sarmaxswath(v, azres, grazang, dcang=90):
    """Upper bound (m) on the unambiguous swath length for platform speed v and azimuth resolution azres.

    Uses the smallest PRF that avoids Doppler aliasing for an antenna of width 2*azres, so the bound is
    c*azres / (2*v*sin(dcang)*cos(grazang)); grazang and dcang in degrees.

    Example: sarmaxswath(100, 1.5, 30)
    """
    a, b = _grid(_pv(v, "v"), _pv(azres, "azres"))
    g = scalar(grazang, "grazang")
    if not 0 <= g < 90:
        raise ValueError("grazang must lie in [0, 90) degrees")
    return _sq(_C * b / (2 * a * _cone(dcang, "dcang") * math.cos(math.radians(g))))


def sarminaperture(r, lambda_, v, grazang, dcang=90):
    """Lower bound on antenna area (m^2) from simultaneous azimuth and swath sampling limits.

    4*v*lambda*r*sin(dcang) / (c*tan(grazang)); rows follow r, columns follow lambda; v scalar; angles in degrees.

    Example: sarminaperture(10e3, 0.018, 100, 30)
    """
    rr, lam = _grid(_pv(r, "r"), _pv(lambda_, "lambda"))
    speed = scalar(positive(v, "v"), "v")
    g = scalar(grazang, "grazang")
    if not 0 < g < 90:
        raise ValueError("grazang must lie strictly between 0 and 90 degrees")
    return _sq(4 * speed * lam * rr * _cone(dcang, "dcang") / (_C * math.tan(math.radians(g))))


def sarchirprate(r, lambda_, v, dcang=90):
    """Azimuth chirp rate (Hz/s) of a point scatterer: 2*v^2*sin(dcang)^2/(lambda*r); rows follow r, columns lambda.

    Example: sarchirprate(10e3, 0.03, 100)
    """
    rr, lam = _grid(_pv(r, "r"), _pv(lambda_, "lambda"))
    speed = scalar(positive(v, "v"), "v")
    return _sq(2 * speed ** 2 * _cone(dcang, "dcang") ** 2 / (lam * rr))


def sarbeamwidth(lambda_, synlen, *, AzimuthBroadening=1, ConeAngle=90, nargout=1):
    """Half-power and first-null azimuth beamwidths (degrees) of a synthetic aperture of length synlen.

    The first-null width is lambda/(2*synlen*sin(ConeAngle)) and the half-power width is that times AzimuthBroadening.
    Rows follow lambda, columns follow synlen. Outputs: synhpbw, synfnbw.

    Example: sarbeamwidth(0.05, 75, AzimuthBroadening=0.9, nargout=2)
    """
    lam, length = _grid(_pv(lambda_, "lambda"), _pv(synlen, "synlen"))
    null = np.degrees(lam / (2 * length * _cone(ConeAngle)))
    return _outputs(nargout, _sq(_azb(AzimuthBroadening) * null), _sq(null))


def sarpointdopbw(v, azres, *, AzimuthBroadening=1, ConeAngle=90):
    """Doppler bandwidth (Hz) of one chirped scatterer: AzimuthBroadening*v*sin(ConeAngle)/azres; rows follow v.

    Example: sarpointdopbw(100, 1)
    """
    a, b = _grid(_pv(v, "v"), _pv(azres, "azres"))
    return _sq(_azb(AzimuthBroadening) * a * _cone(ConeAngle) / b)


def sarscenedopbw(r, lambda_, v, wa, dcang=90):
    """Doppler bandwidth (Hz) of a scene of azimuth extent wa (m) after azimuth dechirping: 2*v*wa*sin(dcang)/(lambda*r).

    Rows follow r, columns follow lambda; v scalar.

    Example: sarscenedopbw(10e3, 0.03, 100, 916)
    """
    rr, lam = _grid(_pv(r, "r"), _pv(lambda_, "lambda"))
    speed = scalar(positive(v, "v"), "v")
    extent = scalar(positive(wa, "wa"), "wa")
    return _sq(2 * speed * extent * _cone(dcang, "dcang") / (lam * rr))


# ---------------------------------------------------------------- image SNR equation

def _two_way_db(x, count, name):
    """Total two-way decibel value from a one-way scalar/column or a [transmit receive] pair."""
    a = np.asarray(real(x, name), float)
    if a.ndim == 2 and a.shape[1] == 2:
        return a.sum(axis=1)
    a = a.reshape(-1)
    if a.size == 2 and count != 2:
        return np.full(count, a.sum())
    return 2 * a


def _ranges(r):
    a = np.asarray(real(r, "r"), float)
    if a.ndim == 2 and a.shape[1] == 2:
        prod = a[:, 0] * a[:, 1]
    else:
        a = a.reshape(-1)
        prod = a * a
    if np.any(prod <= 0):
        raise ValueError("r must be positive")
    return prod


def _gain_pair(gain):
    g = np.atleast_1d(real(gain, "Gain")).reshape(-1)
    if g.size == 1:
        return 2 * g[0]
    if g.size == 2:
        return g.sum()
    raise ValueError("Gain must be a scalar or a [transmit receive] pair")


def _sar_constant(lambda_, tau, rnggain, azgain, rcs, ts, gain, loss, custom):
    lam = scalar(positive(lambda_, "lambda"), "lambda")
    tt = scalar(positive(tau, "tau"), "tau")
    sig = _pv(rcs, "RCS")
    tsys = scalar(positive(ts, "Ts"), "Ts")
    return (10 * np.log10(tt * lam ** 2 * sig / ((4 * np.pi) ** 3 * _K * tsys)) + _gain_pair(gain)
            + scalar(rnggain, "rnggain") + scalar(azgain, "azgain")
            - np.atleast_1d(real(loss, "Loss")).reshape(-1) + np.atleast_1d(real(custom, "CustomFactor")).reshape(-1))


def radareqsarsnr(r, lambda_, pt, tau, rnggain, azgain, *, RCS=1, Ts=290, Gain=20, Loss=0, AtmosphericLoss=0,
                  PropagationFactor=0, CustomFactor=0):
    """SAR image SNR (dB) after range and azimuth processing gains (dB), for a point target.

    r is a column of monostatic ranges (m) or an n-by-2 array of [transmit-to-target, target-to-receiver] ranges. Gain is a
    scalar or [transmit receive] pair; AtmosphericLoss and PropagationFactor are one-way dB values (scalar, column or pairs).
    The conventional radar equation Pt*tau*Gt*Gr*lambda^2*sigma / ((4 pi)^3 k Ts L R1^2 R2^2) is multiplied by both gains.

    Example: radareqsarsnr(50e3, 0.0565, 5e3, 0.05e-6, 29.8, 42.7)
    """
    prod = _ranges(r)
    power = _pv(pt, "Pt")
    const = _sar_constant(lambda_, tau, rnggain, azgain, RCS, Ts, Gain, Loss, CustomFactor)
    n = max(prod.size, power.size, const.size)
    atm = _two_way_db(AtmosphericLoss, n, "AtmosphericLoss")
    prop = _two_way_db(PropagationFactor, n, "PropagationFactor")
    out = 10 * np.log10(power) + const - 20 * np.log10(prod) - atm + prop
    return np.asarray(out, float).reshape(-1)


def radareqsarrng(lambda_, snr, pt, tau, rnggain, azgain, *, RCS=1, Ts=290, Gain=20, Loss=0, CustomFactor=0,
                  UnitStr="m"):
    """Largest SAR detection range for a required image SNR (dB); for bistatic geometry the geometric mean of both legs.

    UnitStr is 'm', 'km', 'mi' or 'nmi'. Same equation as radareqsarsnr without atmospheric or propagation terms.

    Example: radareqsarrng(0.0565, 30, 5e3, 0.05e-6, 29.8, 42.7, Gain=30)
    """
    factors = {"m": 1.0, "km": 1e3, "mi": 1609.344, "nmi": 1852.0}
    key = str(UnitStr).lower()
    if key not in factors:
        raise ValueError("UnitStr must be 'm', 'km', 'mi' or 'nmi'")
    s = np.atleast_1d(real(snr, "snr")).reshape(-1)
    power = _pv(pt, "Pt")
    const = _sar_constant(lambda_, tau, rnggain, azgain, RCS, Ts, Gain, Loss, CustomFactor)
    out = 10 ** ((10 * np.log10(power) + const - s) / 40)
    return np.asarray(out, float).reshape(-1) / factors[key]


def radareqsarpow(r, lambda_, snr, tau, rnggain, azgain, *, RCS=1, Ts=290, Gain=20, Loss=0, AtmosphericLoss=0,
                  PropagationFactor=0, CustomFactor=0):
    """Peak transmit power (W) a SAR needs for image SNR (dB) at range r; same conventions as radareqsarsnr.

    Example: radareqsarpow(50e3, 0.0565, 30, 0.05e-6, 29.8, 42.7, Gain=30)
    """
    prod = _ranges(r)
    s = np.atleast_1d(real(snr, "snr")).reshape(-1)
    const = _sar_constant(lambda_, tau, rnggain, azgain, RCS, Ts, Gain, Loss, CustomFactor)
    n = max(prod.size, s.size, const.size)
    atm = _two_way_db(AtmosphericLoss, n, "AtmosphericLoss")
    prop = _two_way_db(PropagationFactor, n, "PropagationFactor")
    out = 10 ** ((s - const + 20 * np.log10(prod) + atm - prop) / 10)
    return np.asarray(out, float).reshape(-1)
