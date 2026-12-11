"""Time scales, Earth-orientation frames and satellite-constellation layouts for space applications (M34).

Frame changes between the inertial (mean equator and equinox of J2000) and Earth-fixed frames use the 1976
precession, the leading terms of the 1980 nutation series (accuracy about 0.1 arc-second, a few metres at the
Earth's surface), the 1982 sidereal-time polynomial and the equation of the equinoxes.
"""

from datetime import datetime

import numpy as np

from .comms_aero_m28 import ecef2lla as _ecef2lla, lla2ecef as _lla2ecef
from .finance_map_m28 import ecef2aer as _ecef2aer
from .geo_common_m34 import angle_factor, flat_floats, positive_count, real, scalar, shaped
from .mapping_geodesy import wgs84Ellipsoid

ARCSEC = np.pi / 648000.0
EARTH_ROTATION_RATE = 7.2921158553e-5   # rad/s
_J2000 = 2451545.0

# (effective date, TAI - UTC in seconds)
_LEAP_SECONDS = [
    ((1972, 1, 1), 10), ((1972, 7, 1), 11), ((1973, 1, 1), 12), ((1974, 1, 1), 13), ((1975, 1, 1), 14),
    ((1976, 1, 1), 15), ((1977, 1, 1), 16), ((1978, 1, 1), 17), ((1979, 1, 1), 18), ((1980, 1, 1), 19),
    ((1981, 7, 1), 20), ((1982, 7, 1), 21), ((1983, 7, 1), 22), ((1985, 7, 1), 23), ((1988, 1, 1), 24),
    ((1990, 1, 1), 25), ((1991, 1, 1), 26), ((1992, 7, 1), 27), ((1993, 7, 1), 28), ((1994, 7, 1), 29),
    ((1996, 1, 1), 30), ((1997, 7, 1), 31), ((1999, 1, 1), 32), ((2006, 1, 1), 33), ((2009, 1, 1), 34),
    ((2012, 7, 1), 35), ((2015, 7, 1), 36), ((2017, 1, 1), 37),
]
_LEAP_ORDINALS = np.array([datetime(*d).toordinal() for d, _ in _LEAP_SECONDS])
_LEAP_VALUES = np.array([v for _, v in _LEAP_SECONDS], dtype=float)

# IAU 1980 nutation terms: multipliers of (l, l', F, D, Omega), then coefficients in 0.1 milli-arcseconds:
# longitude A + B*T (times sin), obliquity C + D*T (times cos)
_NUTATION = np.array([
    (0, 0, 0, 0, 1, -171996, -174.2, 92025, 8.9), (0, 0, 0, 0, 2, 2062, 0.2, -895, 0.5),
    (-2, 0, 2, 0, 1, 46, 0, -24, 0), (2, 0, -2, 0, 0, 11, 0, 0, 0), (-2, 0, 2, 0, 2, -3, 0, 1, 0),
    (1, -1, 0, -1, 0, -3, 0, 0, 0), (0, -2, 2, -2, 1, -2, 0, 1, 0), (2, 0, -2, 0, 1, 1, 0, 0, 0),
    (0, 0, 2, -2, 2, -13187, -1.6, 5736, -3.1), (0, 1, 0, 0, 0, 1426, -3.4, 54, -0.1),
    (0, 1, 2, -2, 2, -517, 1.2, 224, -0.6), (0, -1, 2, -2, 2, 217, -0.5, -95, 0.3),
    (0, 0, 2, -2, 1, 129, 0.1, -70, 0), (2, 0, 0, -2, 0, 48, 0, 1, 0), (0, 0, 2, -2, 0, -22, 0, 0, 0),
    (0, 2, 0, 0, 0, 17, -0.1, 0, 0), (0, 1, 0, 0, 1, -15, 0, 9, 0), (0, 2, 2, -2, 2, -16, 0.1, 7, 0),
    (0, -1, 0, 0, 1, -12, 0, 6, 0), (-2, 0, 0, 2, 1, -6, 0, 3, 0), (0, -1, 2, -2, 1, -5, 0, 3, 0),
    (2, 0, 0, -2, 1, 4, 0, -2, 0), (0, 1, 2, -2, 1, 4, 0, -2, 0), (1, 0, 0, -1, 0, -4, 0, 0, 0),
    (2, 1, 0, -2, 0, 1, 0, 0, 0), (0, 0, -2, 2, 1, 1, 0, 0, 0), (0, 1, -2, 2, 0, -1, 0, 0, 0),
    (0, 1, 0, 0, 2, 1, 0, 0, 0), (-1, 0, 0, 1, 1, 1, 0, 0, 0), (0, 1, 2, -2, 0, -1, 0, 0, 0),
    (0, 0, 2, 0, 2, -2274, -0.2, 977, -0.5), (1, 0, 0, 0, 0, 712, 0.1, -7, 0),
    (0, 0, 2, 0, 1, -386, -0.4, 200, 0), (1, 0, 2, 0, 2, -301, 0, 129, -0.1), (1, 0, 0, -2, 0, -158, 0, -1, 0),
    (-1, 0, 2, 0, 2, 123, 0, -53, 0), (0, 0, 0, 2, 0, 63, 0, -2, 0), (1, 0, 0, 0, 1, 63, 0.1, -33, 0),
    (-1, 0, 0, 0, 1, -58, -0.1, 32, 0), (-1, 0, 2, 2, 2, -59, 0, 26, 0), (1, 0, 2, 0, 1, -51, 0, 27, 0),
    (0, 0, 2, 2, 2, -38, 0, 16, 0), (2, 0, 0, 0, 0, 29, 0, -1, 0), (1, 0, 2, -2, 2, 29, 0, -12, 0),
    (2, 0, 2, 0, 2, -31, 0, 13, 0), (0, 0, 2, 0, 0, 26, 0, -1, 0), (-1, 0, 2, 0, 1, 21, 0, -10, 0),
    (-1, 0, 0, 2, 1, 16, 0, -8, 0), (1, 0, 0, -2, 1, -13, 0, 7, 0), (-1, 0, 2, 2, 1, -10, 0, 5, 0),
    (1, 1, 0, -2, 0, -7, 0, 0, 0), (0, 1, 2, 0, 2, 7, 0, -3, 0), (0, -1, 2, 0, 2, -7, 0, 3, 0),
    (1, 0, 2, 2, 2, -8, 0, 3, 0), (1, 0, 0, 2, 0, 6, 0, 0, 0), (2, 0, 2, -2, 2, 6, 0, -3, 0),
    (0, 0, 0, 2, 1, -6, 0, 3, 0), (0, 0, 2, 2, 1, -7, 0, 3, 0), (1, 0, 2, -2, 1, 6, 0, -3, 0),
    (0, 0, 0, -2, 1, -5, 0, 3, 0), (1, -1, 0, 0, 0, 5, 0, 0, 0), (2, 0, 2, 0, 1, -5, 0, 3, 0),
    (0, 1, 0, -2, 0, -4, 0, 0, 0), (1, 0, -2, 0, 0, 4, 0, 0, 0), (0, 0, 0, 1, 0, -4, 0, 0, 0),
    (1, 1, 0, 0, 0, -3, 0, 0, 0), (1, 0, 2, 0, 0, 3, 0, 0, 0), (1, -1, 2, 0, 2, -3, 0, 0, 0),
    (-1, -1, 2, 2, 2, -3, 0, 0, 0), (-2, 0, 0, 0, 1, -2, 0, 1, 0), (3, 0, 2, 0, 2, -3, 0, 1, 0),
    (0, -1, 2, 2, 2, -3, 0, 1, 0),
])


# ---- time handling -----------------------------------------------------------------------------

def _one_time(item):
    if isinstance(item, (np.datetime64, datetime)):
        stamp = np.datetime64(item, "us").astype(datetime)
        return stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second + stamp.microsecond * 1e-6
    if isinstance(item, str):
        try:
            stamp = datetime.fromisoformat(item.strip().replace("Z", ""))
        except ValueError:
            raise ValueError("Time strings must look like 2024-05-17T13:45:30.5") from None
        return stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second + stamp.microsecond * 1e-6
    vec = np.asarray(item, dtype=float).ravel()
    if vec.size != 6 or not np.all(np.isfinite(vec)):
        raise ValueError("A time needs six values [year month day hour minute second]")
    return tuple(vec)


def _parse_times(utc):
    """Return an (N, 6) array of calendar fields."""
    if isinstance(utc, (str, np.datetime64, datetime)):
        return np.array([_one_time(utc)], dtype=float)
    if isinstance(utc, (list, tuple)) and any(isinstance(x, (str, datetime, np.datetime64)) for x in utc):
        return np.array([_one_time(x) for x in utc], dtype=float)
    arr = np.asarray(utc)
    if arr.dtype.kind in "biuf":
        if arr.ndim == 1 and arr.size == 6:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != 6:
            raise ValueError("utc must be [year month day hour minute second] or a matrix of such rows")
        return arr.astype(float)
    if arr.dtype.kind == "M":
        return np.array([_one_time(x) for x in arr.ravel()], dtype=float)
    if arr.dtype.kind in "OU":
        return np.array([_one_time(x) for x in arr.ravel()], dtype=float)
    raise ValueError("utc must be date strings or numeric calendar rows")


def _time_scales(utc, dut1=0.0):
    """Two-part Julian dates and TT / UT1 quantities for UTC calendar rows."""
    fields = _parse_times(utc)
    jd0 = np.empty(len(fields))
    leap = np.empty(len(fields))
    for index, (y, mo, d, h, mi, s) in enumerate(fields):
        try:
            ordinal = datetime(int(y), int(mo), int(d)).toordinal()
        except ValueError:
            raise ValueError("The date is not a valid calendar date") from None
        if not (0 <= h < 24 and 0 <= mi < 60 and 0 <= s < 61):
            raise ValueError("The time of day is out of range")
        if ordinal < _LEAP_ORDINALS[0]:
            raise ValueError("Dates before 1972-01-01 are not supported")
        jd0[index] = ordinal + 1721424.5
        leap[index] = _LEAP_VALUES[np.searchsorted(_LEAP_ORDINALS, ordinal, side="right") - 1]
    frac = (fields[:, 3] * 3600 + fields[:, 4] * 60 + fields[:, 5]) / 86400.0
    days_utc = (jd0 - _J2000) + frac
    return {
        "jd0": jd0, "frac": frac, "leap": leap,
        "t_tt": (days_utc + (leap + 32.184) / 86400.0) / 36525.0,
        "days_ut1": days_utc + dut1 / 86400.0,
    }


def _check_dut1(dUT1):
    value = scalar(dUT1, "dUT1")
    if abs(value) >= 1.0:
        raise ValueError("dUT1 must be smaller than one second in magnitude")
    return value


# ---- rotations -------------------------------------------------------------------------------------

def _r1(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(np.shape(a) + (3, 3))
    out[..., 0, 0] = 1
    out[..., 1, 1], out[..., 1, 2], out[..., 2, 1], out[..., 2, 2] = c, s, -s, c
    return out


def _r2(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(np.shape(a) + (3, 3))
    out[..., 1, 1] = 1
    out[..., 0, 0], out[..., 0, 2], out[..., 2, 0], out[..., 2, 2] = c, -s, s, c
    return out


def _r3(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(np.shape(a) + (3, 3))
    out[..., 2, 2] = 1
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = c, s, -s, c
    return out


def _fundamental_arguments(t):
    turn = 1296000.0
    l = 485866.733 + (1325 * turn + 715922.633) * t + 31.310 * t ** 2 + 0.064 * t ** 3
    lp = 1287099.804 + (99 * turn + 1292581.224) * t - 0.577 * t ** 2 - 0.012 * t ** 3
    f = 335778.877 + (1342 * turn + 295263.137) * t - 13.257 * t ** 2 + 0.011 * t ** 3
    d = 1072261.307 + (1236 * turn + 1105601.328) * t - 6.891 * t ** 2 + 0.019 * t ** 3
    om = 450160.280 - (5 * turn + 482890.539) * t + 7.455 * t ** 2 + 0.008 * t ** 3
    return np.stack([l, lp, f, d, om], axis=-1) * ARCSEC


def _nutation(t):
    args = _fundamental_arguments(t) @ _NUTATION[:, :5].T
    dpsi = ((_NUTATION[:, 5] + _NUTATION[:, 6] * t[..., None]) * np.sin(args)).sum(-1) * 1e-4 * ARCSEC
    deps = ((_NUTATION[:, 7] + _NUTATION[:, 8] * t[..., None]) * np.cos(args)).sum(-1) * 1e-4 * ARCSEC
    return dpsi, deps, _fundamental_arguments(t)[..., 4]


def _mean_obliquity(t):
    return (84381.448 - 46.8150 * t - 0.00059 * t ** 2 + 0.001813 * t ** 3) * ARCSEC


def _gmst(days_ut1):
    tu = days_ut1 / 36525.0
    seconds = 67310.54841 + (876600 * 3600 + 8640184.812866) * tu + 0.093104 * tu ** 2 - 6.2e-6 * tu ** 3
    return np.mod(seconds, 86400.0) / 240.0 * np.pi / 180.0 * 1.0  # radians (240 s of time per degree)


def _polar_matrix(polar):
    if polar is None:
        return np.eye(3)
    xp, yp = flat_floats(polar, "PolarMotion", 2) * ARCSEC
    return np.array([[1.0, 0.0, xp], [0.0, 1.0, -yp], [-xp, yp, 1.0]])   # small-angle pole shift


def _eci_to_ecef_matrices(utc, dut1, polar):
    scales = _time_scales(utc, dut1)
    t = scales["t_tt"]
    zeta = (2306.2181 * t + 0.30188 * t ** 2 + 0.017998 * t ** 3) * ARCSEC
    theta = (2004.3109 * t - 0.42665 * t ** 2 - 0.041833 * t ** 3) * ARCSEC
    z = (2306.2181 * t + 1.09468 * t ** 2 + 0.018203 * t ** 3) * ARCSEC
    precession = _r3(-z) @ _r2(theta) @ _r3(-zeta)
    dpsi, deps, omega = _nutation(t)
    eps_mean = _mean_obliquity(t)
    nutation = _r1(-(eps_mean + deps)) @ _r3(-dpsi) @ _r1(eps_mean)
    equinox = dpsi * np.cos(eps_mean) + (0.00264 * np.sin(omega) + 0.000063 * np.sin(2 * omega)) * ARCSEC
    gast = _gmst(scales["days_ut1"]) + equinox
    return _polar_matrix(polar) @ _r3(gast) @ nutation @ precession


def _vectors(value, count, name):
    arr = real(value, name)
    if arr.ndim == 1 and arr.size == 3:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must be a 3-vector or an N-by-3 matrix")
    if count not in (1, len(arr)) and len(arr) != 1:
        raise ValueError(f"{name} and utc must have matching row counts")
    return arr


def _apply(matrices, vec):
    rows = max(len(matrices), len(vec))
    return np.einsum("nij,nj->ni", np.broadcast_to(matrices, (rows, 3, 3)), np.broadcast_to(vec, (rows, 3)))


def _frame_options(dUT1, PolarMotion):
    return _check_dut1(dUT1), PolarMotion


def _squeeze(rows, single):
    return rows[0] if single else rows


def dcmeci2ecef(reduction, utc, dUT1=0.0, PolarMotion=None):
    """Direction cosine matrix that turns inertial (J2000) coordinates into Earth-fixed coordinates.

    reduction is 'IAU-76/FK5' or 'IAU-2000/2006'; both names select the same model here (1976 precession,
    1980 nutation, accurate to about 0.1 arc-second). utc is [Y M D h m s] or a matrix of such rows (or
    ISO strings). dUT1 is UT1-UTC in seconds and PolarMotion optionally [xp, yp] in arc-seconds. Returns a 3x3
    matrix, or an N-by-3-by-3 stack for several epochs.

    Example: dcmeci2ecef("IAU-76/FK5", [2024, 3, 20, 12, 0, 0])
    """
    if not isinstance(reduction, str) or reduction not in ("IAU-76/FK5", "IAU-2000/2006"):
        raise ValueError("reduction must be 'IAU-76/FK5' or 'IAU-2000/2006'")
    dut1, polar = _frame_options(dUT1, PolarMotion)
    matrices = _eci_to_ecef_matrices(utc, dut1, polar)
    return matrices[0] if len(matrices) == 1 else matrices


def eci2ecef(utc, eci, vEci=None, dUT1=0.0, PolarMotion=None):
    """Rotate inertial (J2000) positions, and optionally velocities, into the Earth-fixed frame.

    utc is [Y M D h m s] (or ISO string) for one epoch or a matrix with one row per vector. eci is a 3-vector
    or N-by-3 matrix in metres (any unit works, it is only rotated). With vEci the Earth-fixed velocity
    includes the frame rotation term. Returns the positions, or (positions, velocities).

    Example: eci2ecef([2024, 3, 20, 12, 0, 0], [7000000, 0, 0])
    """
    dut1, polar = _frame_options(dUT1, PolarMotion)
    matrices = _eci_to_ecef_matrices(utc, dut1, polar)
    single = np.asarray(eci).ndim == 1 and len(matrices) == 1
    pos = _vectors(eci, len(matrices), "eci")
    out = _apply(matrices, pos)
    if vEci is None:
        return _squeeze(out, single)
    vel = _vectors(vEci, len(matrices), "vEci")
    if vel.shape != pos.shape:
        raise ValueError("vEci must have the same shape as eci")
    omega = np.array([0.0, 0.0, EARTH_ROTATION_RATE])
    out_v = _apply(matrices, vel) - np.cross(omega, out)
    return _squeeze(out, single), _squeeze(out_v, single)


def ecef2eci(utc, ecef, vEcef=None, dUT1=0.0, PolarMotion=None):
    """Rotate Earth-fixed positions, and optionally velocities, into the inertial (J2000) frame.

    The inverse of eci2ecef, with the same epoch and option conventions. With vEcef the inertial velocity
    adds the frame rotation term back. Returns the positions, or (positions, velocities).

    Example: ecef2eci([2024, 3, 20, 12, 0, 0], [7000000, 0, 0])
    """
    dut1, polar = _frame_options(dUT1, PolarMotion)
    matrices = _eci_to_ecef_matrices(utc, dut1, polar)
    inverse = np.swapaxes(matrices, -1, -2)
    single = np.asarray(ecef).ndim == 1 and len(matrices) == 1
    pos = _vectors(ecef, len(matrices), "ecef")
    out = _apply(inverse, pos)
    if vEcef is None:
        return _squeeze(out, single)
    vel = _vectors(vEcef, len(matrices), "vEcef")
    if vel.shape != pos.shape:
        raise ValueError("vEcef must have the same shape as ecef")
    omega = np.array([0.0, 0.0, EARTH_ROTATION_RATE])
    out_v = _apply(inverse, vel + np.cross(omega, pos))
    return _squeeze(out, single), _squeeze(out_v, single)


def eci2lla(eci, utc, dUT1=0.0, PolarMotion=None):
    """Convert inertial (J2000) positions in metres to WGS 84 [latitude, longitude, altitude].

    utc gives one epoch or one row per position. Returns degrees, degrees and metres (a row per position).

    Example: eci2lla([7000000, 0, 0], [2024, 3, 20, 12, 0, 0])
    """
    ecef = eci2ecef(utc, eci, None, dUT1, PolarMotion)
    lla = _ecef2lla(np.atleast_2d(ecef))
    return lla[0] if np.asarray(eci).ndim == 1 and len(lla) == 1 else lla


def lla2eci(lla, utc, dUT1=0.0, PolarMotion=None):
    """Convert WGS 84 [latitude, longitude, altitude] (degrees, degrees, metres) to inertial (J2000) positions.

    utc gives one epoch or one row per position. Returns metres (a row per position).

    Example: lla2eci([45, 10, 500], [2024, 3, 20, 12, 0, 0])
    """
    rows = _vectors(lla, 1, "lla")
    ecef = _lla2ecef(rows)
    result = ecef2eci(utc, ecef, None, dUT1, PolarMotion)
    return result[0] if np.asarray(lla).ndim == 1 and len(np.atleast_2d(result)) == 1 else result


def eci2aer(eci, utc, lla0, dUT1=0.0, PolarMotion=None):
    """Azimuth, elevation and slant range of inertial (J2000) positions seen from a ground site.

    lla0 is the site [latitude, longitude, altitude] (degrees, degrees, metres, WGS 84); utc gives one epoch
    or one row per position. Azimuth is clockwise from north. Returns (az, el, range) in degrees and metres.

    Example: az, el, rng = eci2aer([7000000, 0, 0], [2024, 3, 20, 12, 0, 0], [0, 0, 0])
    """
    ecef = np.atleast_2d(eci2ecef(utc, eci, None, dUT1, PolarMotion))
    site = flat_floats(lla0, "lla0", 3)
    az, el, rng = _ecef2aer(ecef[:, 0], ecef[:, 1], ecef[:, 2], site[0], site[1], site[2], wgs84Ellipsoid())
    results = [np.asarray(v, dtype=float).reshape(-1) for v in (az, el, rng)]
    if np.asarray(eci).ndim == 1 and results[0].size == 1:
        return tuple(float(v[0]) for v in results)
    return tuple(results)


def siderealTime(jdUT1):
    """Greenwich mean sidereal time, in degrees in [0, 360), for Julian dates on the UT1 scale.

    Uses the 1982 polynomial for the angle between the Greenwich meridian and the mean equinox of date.

    Example: siderealTime(2451545.0)
    """
    jd = real(jdUT1, "jdUT1")
    return shaped(np.degrees(_gmst(jd - _J2000)))


def tdbjuliandate(utc):
    """Julian date on the barycentric dynamical time scale for UTC instants.

    UTC is converted to terrestrial time through the leap-second table (1972 onward) plus 32.184 s, and the
    periodic TDB-TT terms (amplitude 1.7 ms) are added. utc is [Y M D h m s], ISO strings or a matrix.

    Example: tdbjuliandate([2000, 1, 1, 12, 0, 0])
    """
    scales = _time_scales(utc)
    t = scales["t_tt"]
    g = (357.5277233 + 35999.05034 * t) * np.pi / 180.0
    tdb_minus_tt = 0.001657 * np.sin(g + 0.0167 * np.sin(g)) + 0.000014 * np.sin(2 * g)
    jd = (scales["jd0"] - _J2000) + scales["frac"] + (scales["leap"] + 32.184 + tdb_minus_tt) / 86400.0 + _J2000
    return shaped(jd) if len(jd) > 1 else float(jd[0])


def _walker(name, spread, numSats, numPlanes, relativeSpacing, altitude, inclination, RAAN, ArgumentOfLatitude,
            CentralBodyRadius):
    total = positive_count(numSats, "numSats", 1)
    planes = positive_count(numPlanes, "numPlanes", 1)
    if total % planes:
        raise ValueError("numSats must be a multiple of numPlanes")
    phasing = positive_count(relativeSpacing, "relativeSpacing", 0)
    if phasing >= planes:
        raise ValueError("relativeSpacing must be smaller than numPlanes")
    height, incl = scalar(altitude, "altitude"), scalar(inclination, "inclination")
    radius = scalar(CentralBodyRadius, "CentralBodyRadius")
    if radius <= 0 or height <= -radius:
        raise ValueError("The orbit radius must be positive")
    per_plane = total // planes
    raan0, lat0 = scalar(RAAN, "RAAN"), scalar(ArgumentOfLatitude, "ArgumentOfLatitude")
    rows = []
    for plane in range(planes):
        for slot in range(per_plane):
            raan = raan0 + plane * spread / planes
            phase = lat0 + slot * 360.0 / per_plane + plane * phasing * 360.0 / total
            rows.append([radius + height, 0.0, incl, raan % 360.0, 0.0, phase % 360.0])
    return np.array(rows)


def walkerDelta(numSats, numPlanes, relativeSpacing, altitude, inclination, RAAN=0, ArgumentOfLatitude=0,
                CentralBodyRadius=6378137.0):
    """Circular Walker-delta constellation i:T/P/F as Keplerian element rows.

    Planes are spread evenly over 360 degrees of RAAN; satellites share each plane at equal spacing and
    neighbouring planes are phase-shifted by relativeSpacing * 360 / numSats degrees. Returns a matrix with one
    row [semimajor axis, eccentricity, inclination, RAAN, argument of perigee, true anomaly] per satellite
    (metres, degrees); for circular orbits the last column is the argument of latitude.

    Example: walkerDelta(24, 3, 1, 23222000, 56)
    """
    return _walker("delta", 360.0, numSats, numPlanes, relativeSpacing, altitude, inclination, RAAN,
                   ArgumentOfLatitude, CentralBodyRadius)


def walkerStar(numSats, numPlanes, relativeSpacing, altitude, inclination, RAAN=0, ArgumentOfLatitude=0,
               CentralBodyRadius=6378137.0):
    """Circular Walker-star (polar) constellation as Keplerian element rows.

    Like walkerDelta, but the planes are spread over only 180 degrees of RAAN, as for near-polar orbits.
    Returns one row [semimajor axis, eccentricity, inclination, RAAN, argument of perigee, true anomaly]
    per satellite (metres, degrees).

    Example: walkerStar(66, 6, 2, 780000, 86.4)
    """
    return _walker("star", 180.0, numSats, numPlanes, relativeSpacing, altitude, inclination, RAAN,
                   ArgumentOfLatitude, CentralBodyRadius)


def numeric_space_m34():
    return (dcmeci2ecef, eci2ecef, ecef2eci, eci2lla, lla2eci, eci2aer, siderealTime, tdbjuliandate, walkerDelta,
            walkerStar)
