"""Aerospace unit conversions, standard atmospheres, geodesy, time and compressible-flow relations."""

import numpy as np
from scipy.optimize import brentq

from .comms_util_m28 import positive, real, ret, rows3, scalar
from .statistical_learning import _outputs

_A, _F = 6378137.0, 1 / 298.257223563
_E2 = _F * (2 - _F)


def _factory(name, summary, units, example, offset=None):
    key = {k.lower(): v for k, v in units.items()}

    def lookup(unit, label):
        if not isinstance(unit, str):
            raise ValueError(f"{label} must be a unit name")
        u = unit if unit in units else unit.lower() if unit.lower() in key else None
        if u is None:
            raise ValueError(f"Unknown {label} '{unit}'; use one of {', '.join(units)}")
        return units[u] if u in units else key[u]

    def convert(val, inputUnits, outputUnits):
        data = real(val, "Value")
        return ret(data * lookup(inputUnits, "input unit") / lookup(outputUnits, "output unit"))

    convert.__name__ = convert.__qualname__ = name
    convert.__doc__ = (f"{summary}\n\nSupported units: {', '.join(units)}.\n\nExample: {example}")
    return convert


_FT, _IN = 0.3048, 0.0254
convlength = _factory("convlength", "Convert length between ft, m, km, in, mi and naut mi.",
                      {"ft": _FT, "m": 1.0, "km": 1000.0, "in": _IN, "mi": 1609.344, "naut mi": 1852.0},
                      "convlength([1, 100], 'ft', 'm')")
convmass = _factory("convmass", "Convert mass between lbm, kg and slug.",
                    {"lbm": 0.45359237, "kg": 1.0, "slug": 4.4482216152605 / _FT},
                    "convmass(10, 'lbm', 'kg')")
convpres = _factory("convpres", "Convert pressure between psi, Pa, psf and atm.",
                    {"psi": 6894.757293168361, "Pa": 1.0, "psf": 47.88025898033584, "atm": 101325.0},
                    "convpres(1, 'atm', 'psi')")
convforce = _factory("convforce", "Convert force between lbf and N.",
                     {"lbf": 4.4482216152605, "N": 1.0}, "convforce(10, 'lbf', 'N')")
convvel = _factory("convvel", "Convert velocity between ft/s, m/s, km/s, in/s, km/h, mph, kts and ft/min.",
                   {"ft/s": _FT, "m/s": 1.0, "km/s": 1000.0, "in/s": _IN, "km/h": 1 / 3.6,
                    "mph": 0.44704, "kts": 1852 / 3600, "ft/min": _FT / 60},
                   "convvel(100, 'kts', 'm/s')")
convacc = _factory("convacc", "Convert acceleration between ft/s^2, m/s^2, km/s^2, in/s^2, km/h-s, mph/s and g's.",
                   {"ft/s^2": _FT, "m/s^2": 1.0, "km/s^2": 1000.0, "in/s^2": _IN, "km/h-s": 1 / 3.6,
                    "mph/s": 0.44704, "g's": 9.80665}, "convacc(1, \"g's\", 'm/s^2')")
convang = _factory("convang", "Convert angle between deg, rad and rev.",
                   {"deg": np.pi / 180, "rad": 1.0, "rev": 2 * np.pi}, "convang(180, 'deg', 'rad')")
convangvel = _factory("convangvel", "Convert angular velocity between deg/s, rad/s and rpm.",
                      {"deg/s": np.pi / 180, "rad/s": 1.0, "rpm": 2 * np.pi / 60},
                      "convangvel(60, 'rpm', 'rad/s')")
convangacc = _factory("convangacc", "Convert angular acceleration between deg/s^2 and rad/s^2.",
                      {"deg/s^2": np.pi / 180, "rad/s^2": 1.0}, "convangacc(90, 'deg/s^2', 'rad/s^2')")
convdensity = _factory("convdensity", "Convert density between lbm/ft^3, kg/m^3, slug/ft^3 and lbm/in^3.",
                       {"lbm/ft^3": 0.45359237 / _FT ** 3, "kg/m^3": 1.0,
                        "slug/ft^3": 4.4482216152605 / _FT / _FT ** 3, "lbm/in^3": 0.45359237 / _IN ** 3},
                       "convdensity(0.0765, 'lbm/ft^3', 'kg/m^3')")


def convtemp(val, inputUnits, outputUnits):
    """Convert temperature between K, F, C and R.

    Example: convtemp([0, 100], 'C', 'F')
    """
    data = real(val, "Value")
    to_k = {"k": lambda t: t, "c": lambda t: t + 273.15, "f": lambda t: (t + 459.67) / 1.8,
            "r": lambda t: t / 1.8}
    from_k = {"k": lambda t: t, "c": lambda t: t - 273.15, "f": lambda t: t * 1.8 - 459.67,
              "r": lambda t: t * 1.8}
    for unit in (inputUnits, outputUnits):
        if not isinstance(unit, str) or unit.lower() not in to_k:
            raise ValueError("Temperature units must be 'K', 'F', 'C' or 'R'")
    return ret(from_k[outputUnits.lower()](to_k[inputUnits.lower()](data)))


_G0, _R_AIR, _GAMMA = 9.80665, 287.05287, 1.4
_LAYERS = [(0.0, 288.15, -0.0065), (11000.0, 216.65, 0.0), (20000.0, 216.65, 0.001),
           (32000.0, 228.65, 0.0028), (47000.0, 270.65, 0.0), (51000.0, 270.65, -0.0028),
           (71000.0, 214.65, -0.002)]


def _base_pressures():
    pressures = [101325.0]
    for (h0, t0, lapse), (h1, _, _) in zip(_LAYERS[:-1], _LAYERS[1:]):
        if lapse == 0:
            pressures.append(pressures[-1] * np.exp(-_G0 * (h1 - h0) / (_R_AIR * t0)))
        else:
            pressures.append(pressures[-1] * ((t0 + lapse * (h1 - h0)) / t0) ** (-_G0 / (_R_AIR * lapse)))
    return pressures


_BASE_P = _base_pressures()


def _standard(h, top):
    h = np.clip(real(h, "Altitude"), 0, top)
    t, p = np.zeros_like(h), np.zeros_like(h)
    for index, (h0, t0, lapse) in enumerate(_LAYERS):
        upper = _LAYERS[index + 1][0] if index + 1 < len(_LAYERS) else np.inf
        mask = (h >= h0) & (h < upper) if upper != np.inf else h >= h0
        dh = h[mask] - h0
        t[mask] = t0 + lapse * dh
        p[mask] = (_BASE_P[index] * np.exp(-_G0 * dh / (_R_AIR * t0)) if lapse == 0
                   else _BASE_P[index] * (t[mask] / t0) ** (-_G0 / (_R_AIR * lapse)))
    return t, np.sqrt(_GAMMA * _R_AIR * t), p, p / (_R_AIR * t)


def atmosisa(altitude, *, nargout=1):
    """Return International Standard Atmosphere temperature, speed of sound, pressure, density and viscosity.

    Altitude is geopotential height in metres, clamped to 0 through 20000 m; outputs are T (K), a (m/s),
    P (Pa), rho (kg/m^3) and kinematic viscosity nu (m^2/s, Sutherland law).

    Example: T, a, P, rho = atmosisa(11000, nargout=4)
    """
    t, a, p, rho = _standard(altitude, 20000.0)
    nu = 1.458e-6 * t ** 1.5 / (t + 110.4) / rho
    return _outputs(nargout, *(ret(v) for v in (t, a, p, rho, nu)))


def atmoscoesa(altitude, *, nargout=1):
    """Return 1976 COESA temperature, speed of sound, pressure and density up to 84852 m.

    Altitude is geopotential height in metres, clamped to 0 through 84852 m.

    Example: T, a, P, rho = atmoscoesa(30000, nargout=4)
    """
    return _outputs(nargout, *(ret(v) for v in _standard(altitude, 84852.0)))


def _wgs_xyz(lat, h):
    phi = np.radians(lat)
    n = _A / np.sqrt(1 - _E2 * np.sin(phi) ** 2)
    return (n + h) * np.cos(phi), (n * (1 - _E2) + h) * np.sin(phi)


def _xyz_geodetic(p, z):
    phi = np.arctan2(z, p * (1 - _E2))
    for _ in range(60):
        n = _A / np.sqrt(1 - _E2 * np.sin(phi) ** 2)
        phi = np.arctan2(z + _E2 * n * np.sin(phi), p)
    n = _A / np.sqrt(1 - _E2 * np.sin(phi) ** 2)
    c = np.cos(phi)
    h = np.where(np.abs(c) > 1e-9, p / np.where(c == 0, 1, c) - n, np.abs(z) / np.abs(np.sin(phi)) - n * (1 - _E2))
    return phi, h


def geocradius(lat):
    """Return the WGS84 geocentric radius in metres at geodetic latitude in degrees.

    Example: geocradius([0, 45, 90])
    """
    phi = np.radians(real(lat, "Latitude"))
    b = _A * (1 - _F)
    num = (_A ** 2 * np.cos(phi)) ** 2 + (b ** 2 * np.sin(phi)) ** 2
    den = (_A * np.cos(phi)) ** 2 + (b * np.sin(phi)) ** 2
    return ret(np.sqrt(num / den))


def geod2geoc(lat, h):
    """Convert WGS84 geodetic latitude (degrees) at height h (m) to geocentric latitude in degrees.

    Example: geod2geoc(45, 1000)
    """
    lat, h = np.broadcast_arrays(real(lat, "Latitude"), real(h, "Height"))
    p, z = _wgs_xyz(lat, h)
    return ret(np.degrees(np.arctan2(z, p)))


def geoc2geod(lat, r):
    """Convert geocentric latitude (degrees) and radius (m) to WGS84 geodetic latitude in degrees.

    Example: geoc2geod(44.8, 6.37e6)
    """
    lat, r = np.broadcast_arrays(real(lat, "Latitude"), positive(r, "Radius"))
    psi = np.radians(lat)
    phi, _ = _xyz_geodetic(r * np.cos(psi), r * np.sin(psi))
    return ret(np.degrees(phi))


def lla2ecef(p):
    """Convert [latitude longitude altitude] rows (degrees, degrees, m) to WGS84 ECEF rows in metres.

    Example: lla2ecef([45, 10, 100])
    """
    a = rows3(p, "Geodetic positions")
    rho, z = _wgs_xyz(a[:, 0], a[:, 2])
    lon = np.radians(a[:, 1])
    return np.column_stack((rho * np.cos(lon), rho * np.sin(lon), z))


def ecef2lla(p):
    """Convert WGS84 ECEF rows in metres to [latitude longitude altitude] rows in degrees and metres.

    Example: ecef2lla([4510731, 795380, 4487348])
    """
    a = rows3(p, "ECEF positions")
    phi, h = _xyz_geodetic(np.hypot(a[:, 0], a[:, 1]), a[:, 2])
    return np.column_stack((np.degrees(phi), np.degrees(np.arctan2(a[:, 1], a[:, 0])), h))


def _radii(mu0):
    s2 = np.sin(mu0) ** 2
    rn = _A / np.sqrt(1 - _E2 * s2)
    return rn, rn * (1 - _E2) / (1 - _E2 * s2)


def _origin(llo):
    o = real(llo, "Reference location").ravel()
    if o.size != 2:
        raise ValueError("Reference location must be [latitude longitude]")
    return np.radians(o)


def lla2flat(lla, llo, psio, href):
    """Convert geodetic rows to flat-Earth [north east down] rows about a reference location.

    llo is [lat lon] in degrees, psio is the angle in degrees of the flat x-axis east of north, href the
    height of the flat plane in metres; uses the local radii of curvature at llo and down = -altitude - href.

    Example: lla2flat([30.1, -97.4, 100], [30, -97.5], 0, 0)
    """
    a = rows3(lla, "Geodetic positions")
    mu0, l0 = _origin(llo)
    psi = np.radians(scalar(psio, "psio"))
    rn, rm = _radii(mu0)
    dn = (np.radians(a[:, 0]) - mu0) / np.arctan2(1, rm)
    de = (np.radians(a[:, 1]) - l0) / np.arctan2(1, rn * np.cos(mu0))
    return np.column_stack((np.cos(psi) * dn + np.sin(psi) * de, -np.sin(psi) * dn + np.cos(psi) * de,
                            -a[:, 2] - scalar(href, "href")))


def flat2lla(p, llo, psio, href):
    """Convert flat-Earth [north east down] rows back to [latitude longitude altitude] rows (degrees, m).

    Inverse of lla2flat for the same llo, psio and href.

    Example: flat2lla([1000, 2000, -100], [30, -97.5], 0, 0)
    """
    a = rows3(p, "Flat-Earth positions")
    mu0, l0 = _origin(llo)
    psi = np.radians(scalar(psio, "psio"))
    rn, rm = _radii(mu0)
    dn = np.cos(psi) * a[:, 0] - np.sin(psi) * a[:, 1]
    de = np.sin(psi) * a[:, 0] + np.cos(psi) * a[:, 1]
    return np.column_stack((np.degrees(mu0 + np.arctan2(1, rm) * dn),
                            np.degrees(l0 + np.arctan2(1, rn * np.cos(mu0)) * de),
                            -a[:, 2] - scalar(href, "href")))


def leapyear(year):
    """Return whether each Gregorian year is a leap year.

    Example: leapyear([1900, 2000, 2024])
    """
    y = real(year, "Year")
    if np.any(y != np.round(y)):
        raise ValueError("Year must contain integers")
    return ret((y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0)))


def mjuliandate(year, month, day, hour=0, minute=0, second=0):
    """Return the modified Julian date (JD - 2400000.5) for Gregorian calendar dates.

    Example: mjuliandate(2000, 1, 1)
    """
    y, mo, d, h, mi, s = np.broadcast_arrays(*[real(v, "Date component")
                                               for v in (year, month, day, hour, minute, second)])
    if np.any((mo < 1) | (mo > 12)):
        raise ValueError("Month must be from 1 through 12")
    a = np.floor((14 - mo) / 12)
    y2, m2 = y + 4800 - a, mo + 12 * a - 3
    jdn = (np.floor(d) + np.floor((153 * m2 + 2) / 5) + 365 * y2 + np.floor(y2 / 4)
           - np.floor(y2 / 100) + np.floor(y2 / 400) - 32045)
    jd = jdn + (d - np.floor(d)) + (h - 12) / 24 + mi / 1440 + s / 86400
    return ret(jd - 2400000.5)


def _gamma(gamma):
    g = scalar(gamma, "Specific heat ratio")
    if g <= 1:
        raise ValueError("Specific heat ratio must exceed 1")
    return g


def _mach_array(m):
    m = real(m, "Mach number")
    if np.any(m < 0):
        raise ValueError("Mach number must be nonnegative")
    return m


def flowisentropic(gamma, m, flag="mach", *, nargout=1):
    """Return isentropic flow ratios [mach, T/T0, rho/rho0, P/P0, A/A*] for a perfect gas.

    flag says what m is: 'mach' (default), 'temp', 'pres', 'dens' (ratios to stagnation values),
    'sub' or 'sup' (area ratio A/A* for the subsonic or supersonic branch).

    Example: mach, T, rho, P, area = flowisentropic(1.4, 2, nargout=5)
    """
    g, v = _gamma(gamma), real(m, "Value")
    kind = str(flag).lower()
    if kind == "mach":
        mach = _mach_array(v)
    elif kind in ("temp", "pres", "dens"):
        if np.any((v <= 0) | (v > 1)):
            raise ValueError("Stagnation ratios must be in (0, 1]")
        power = {"temp": 1.0, "pres": (g - 1) / g, "dens": g - 1}[kind]
        mach = np.sqrt(2 / (g - 1) * (v ** -power - 1))
    elif kind in ("sub", "sup"):
        if np.any(v < 1):
            raise ValueError("Area ratio must be at least 1")

        def area(mm):
            return (1 / mm) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * mm ** 2)) ** ((g + 1) / (2 * (g - 1)))

        lo, hi = (1e-9, 1.0) if kind == "sub" else (1.0, 1e3)
        mach = np.array([brentq(lambda mm, t=t: area(mm) - t, lo, hi, xtol=1e-14) if t > 1 else 1.0
                         for t in v.ravel()]).reshape(v.shape)
    else:
        raise ValueError("flag must be 'mach', 'temp', 'pres', 'dens', 'sub' or 'sup'")
    t = 1 / (1 + (g - 1) / 2 * mach ** 2)
    with np.errstate(divide="ignore"):
        area_ratio = (1 / mach) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * mach ** 2)) ** ((g + 1) / (2 * (g - 1)))
    values = (mach, t, t ** (1 / (g - 1)), t ** (g / (g - 1)), area_ratio)
    return _outputs(nargout, *(ret(x) for x in values))


def flownormalshock(gamma, m, *, nargout=1):
    """Return normal-shock relations [mach, T2/T1, P2/P1, rho2/rho1, M2, P02/P01, P02/P1] for upstream Mach m.

    Example: mach, T, P, rho, down, P0, P1 = flownormalshock(1.4, 2, nargout=7)
    """
    g, mach = _gamma(gamma), _mach_array(m)
    if np.any(mach < 1):
        raise ValueError("Upstream Mach number must be at least 1")
    m2 = mach ** 2
    p = 1 + 2 * g / (g + 1) * (m2 - 1)
    rho = (g + 1) * m2 / ((g - 1) * m2 + 2)
    down = np.sqrt((1 + (g - 1) / 2 * m2) / (g * m2 - (g - 1) / 2))
    p0 = rho ** (g / (g - 1)) * ((g + 1) / (2 * g * m2 - (g - 1))) ** (1 / (g - 1))
    p1 = p0 * (1 + (g - 1) / 2 * m2) ** (g / (g - 1))
    return _outputs(nargout, *(ret(x) for x in (mach, p / rho, p, rho, down, p0, p1)))


def flowfanno(gamma, m, *, nargout=1):
    """Return Fanno-flow ratios [mach, T/T*, P/P*, rho/rho*, P0/P0*, F/F*, 4fL*/D] for Mach m.

    Example: mach, T, P, rho, P0, F, fld = flowfanno(1.4, 2, nargout=7)
    """
    g, mach = _gamma(gamma), real(m, "Mach number")
    if np.any(mach <= 0):
        raise ValueError("Mach number must be positive")
    s = 1 + (g - 1) / 2 * mach ** 2
    t = (g + 1) / (2 * s)
    p = np.sqrt(t) / mach
    rho = 1 / (mach * np.sqrt(t))
    p0 = (1 / mach) * ((2 / (g + 1)) * s) ** ((g + 1) / (2 * (g - 1)))
    f = (1 + g * mach ** 2) / (mach * np.sqrt(2 * (g + 1) * s))
    fld = (1 - mach ** 2) / (g * mach ** 2) + (g + 1) / (2 * g) * np.log((g + 1) * mach ** 2 / (2 * s))
    return _outputs(nargout, *(ret(x) for x in (mach, t, p, rho, p0, f, fld)))


def flowrayleigh(gamma, m, *, nargout=1):
    """Return Rayleigh-flow ratios [mach, T/T*, P/P*, rho/rho*, P0/P0*, T0/T0*, V/V*] for Mach m.

    Example: mach, T, P, rho, P0, T0, V = flowrayleigh(1.4, 2, nargout=7)
    """
    g, mach = _gamma(gamma), real(m, "Mach number")
    if np.any(mach <= 0):
        raise ValueError("Mach number must be positive")
    m2, d = mach ** 2, 1 + g * mach ** 2
    t = m2 * (1 + g) ** 2 / d ** 2
    p = (1 + g) / d
    p0 = p * ((2 + (g - 1) * m2) / (g + 1)) ** (g / (g - 1))
    t0 = (g + 1) * m2 * (2 + (g - 1) * m2) / d ** 2
    v = (g + 1) * m2 / d
    return _outputs(nargout, *(ret(x) for x in (mach, t, p, d / ((1 + g) * m2), p0, t0, v)))


def flowprandtlmeyer(gamma, m, flag="mach", *, nargout=1):
    """Return Prandtl-Meyer [mach, nu, mu] with angles in degrees for supersonic Mach m.

    flag 'mach' (default) takes a Mach number; 'nu' takes the Prandtl-Meyer angle in degrees.

    Example: mach, nu, mu = flowprandtlmeyer(1.4, 2, nargout=3)
    """
    g = _gamma(gamma)
    k = np.sqrt((g + 1) / (g - 1))

    def nu_of(mm):
        return k * np.arctan(np.sqrt(mm ** 2 - 1) / k) - np.arctan(np.sqrt(mm ** 2 - 1))

    v = real(m, "Value")
    if str(flag).lower() == "mach":
        if np.any(v < 1):
            raise ValueError("Mach number must be at least 1")
        mach = v
    elif str(flag).lower() == "nu":
        top = np.degrees(np.pi / 2 * (k - 1))
        if np.any((v < 0) | (v >= top)):
            raise ValueError(f"Prandtl-Meyer angle must be in [0, {top:.4f}) degrees")
        mach = np.array([brentq(lambda mm, t=t: np.degrees(nu_of(mm)) - t, 1.0, 1e8, xtol=1e-14)
                         for t in v.ravel()]).reshape(v.shape)
    else:
        raise ValueError("flag must be 'mach' or 'nu'")
    return _outputs(nargout, ret(mach), ret(np.degrees(nu_of(mach))), ret(np.degrees(np.arcsin(1 / mach))))


def dcmbody2wind(alpha, beta):
    """Return the direction cosine matrix from body axes to wind axes for angles in radians.

    Example: dcmbody2wind(0.1, 0.05)
    """
    a, b = scalar(alpha, "alpha"), scalar(beta, "beta")
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca * cb, sb, sa * cb], [-ca * sb, cb, -sa * sb], [-sa, 0, ca]])


def dcmbody2stability(alpha):
    """Return the direction cosine matrix from body axes to stability axes for angle of attack in radians.

    Example: dcmbody2stability(0.1)
    """
    a = scalar(alpha, "alpha")
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def dcm2alphabeta(dcm, *, nargout=1):
    """Recover angle of attack and sideslip (radians) from a body-to-wind direction cosine matrix.

    Example: alpha, beta = dcm2alphabeta(dcmbody2wind(0.1, 0.05), nargout=2)
    """
    d = real(dcm, "Direction cosine matrix")
    if d.shape != (3, 3):
        raise ValueError("Direction cosine matrix must be 3-by-3")
    return _outputs(nargout, float(np.arctan2(-d[2, 0], d[2, 2])), float(np.arcsin(np.clip(d[0, 1], -1, 1))))


def quatinterp(p, q, f, method="slerp"):
    """Interpolate between scalar-first quaternion rows p and q at fractions f using slerp, lerp or nlerp.

    Example: quatinterp([1, 0, 0, 0], [0, 0, 0, 1], 0.5)
    """
    a, b = np.atleast_2d(real(p, "p")), np.atleast_2d(real(q, "q"))
    if a.shape[1] != 4 or b.shape[1] != 4:
        raise ValueError("Quaternions must have four columns")
    t = real(f, "Fractions").reshape(-1, 1)
    n = max(len(a), len(b), len(t))
    if any(len(x) not in (1, n) for x in (a, b, t)):
        raise ValueError("Quaternion inputs must have compatible row counts")
    a, b, t = (np.broadcast_to(x, (n, x.shape[1])) for x in (a, b, t))
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    method = str(method).lower()
    if method not in ("slerp", "lerp", "nlerp"):
        raise ValueError("method must be 'slerp', 'lerp' or 'nlerp'")
    dot = np.sum(a * b, axis=1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot)
    if method == "slerp":
        theta = np.arccos(np.clip(dot, -1, 1))
        sin = np.sin(theta)
        small = sin < 1e-9
        w1 = np.where(small, 1 - t, np.sin((1 - t) * theta) / np.where(small, 1, sin))
        w2 = np.where(small, t, np.sin(t * theta) / np.where(small, 1, sin))
        return w1 * a + w2 * b
    out = (1 - t) * a + t * b
    return out / np.linalg.norm(out, axis=1, keepdims=True) if method == "nlerp" else out
