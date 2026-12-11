"""Air data, atmosphere layers, gravity terms, orbit elements and date helpers (M32)."""

import numpy as np
from scipy.optimize import brentq

from .geo_common_m32 import day_number, real, scalar, shaped

_GM = {"earth": 3.986004418e14, "mercury": 2.20320804864179e13, "venus": 3.248585988264598e14,
       "moon": 4.902801076e12, "mars": 4.2828314258067e13, "jupiter": 1.267127678577960e17,
       "saturn": 3.794062606113729e16, "uranus": 5.794549007071873e15, "neptune": 6.836534063879261e15,
       "sun": 1.32712440018e20}
# model: (equatorial radius, [J2, J3, J4], default degree)
_ZONAL = {"earth": (6378.137e3, [1.08262617385222e-3, -2.53241051856772e-6, -1.61989759991697e-6], 4),
          "jupiter": (7.1492e7, [14736e-6, 0.0, -0.00058], 4),
          "saturn": (6.0268e7, [16298e-6, 0.0, -0.001], 4),
          "mars": (3.3962e6, [1960.45e-6, 0.000036], 3),
          "mercury": (2.4397e6, [50.3e-6], 2), "moon": (1.7381e6, [202.7e-6], 2),
          "neptune": (2.4764e7, [3411e-6], 2), "uranus": (2.5559e7, [3343.43e-6], 2),
          "venus": (6.0518e6, [4.458e-6], 2)}
EARTH_RATE = 7.292115e-5


def _vectors(value, name):
    arr = real(value, name)
    if arr.ndim == 1 and arr.size == 3:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be an m-by-3 array or a 3-element vector")
    return arr


def _per_row(value, count, name):
    arr = real(value, name).ravel()
    if arr.size == 1:
        arr = np.full(count, arr[0])
    if arr.size != count:
        raise ValueError(f"{name} needs one value per vector")
    return arr


def _out(array, single):
    return float(array[0]) if single else array


def airspeed(velocities):
    """Euclidean norm of each velocity row.

    Example: airspeed([[3, 4, 12], [1, 0, 0]])
    """
    v = _vectors(velocities, "velocities")
    return _out(np.linalg.norm(v, axis=1), np.asarray(velocities).ndim == 1)


def machnumber(velocities, speed_of_sound):
    """Mach number: velocity-vector magnitude divided by the local speed of sound (same length units).

    Example: machnumber([[200, 0, 0], [100, 100, 0]], [340, 340])
    """
    v = _vectors(velocities, "velocities")
    a = _per_row(speed_of_sound, len(v), "speed_of_sound")
    if np.any(a <= 0):
        raise ValueError("speed_of_sound must be positive")
    return _out(np.linalg.norm(v, axis=1) / a, np.asarray(velocities).ndim == 1)


def dpressure(velocity, rho):
    """Dynamic pressure 0.5 * rho * |V|^2 for each velocity row.

    Example: dpressure([[100, 0, 0]], [1.225])
    """
    v = _vectors(velocity, "velocity")
    d = _per_row(rho, len(v), "rho")
    if np.any(d < 0):
        raise ValueError("rho must be nonnegative")
    return _out(0.5 * d * np.sum(v * v, axis=1), np.asarray(velocity).ndim == 1)


def alphabeta(velocities):
    """Incidence angle atan2(w, u) and sideslip angle asin(v / V) in radians for body-axis velocities [u v w].

    Example: alpha, beta = alphabeta([[84.39, 33.76, 10.13]])
    """
    v = _vectors(velocities, "velocities")
    speed = np.linalg.norm(v, axis=1)
    if np.any(speed == 0):
        raise ValueError("Velocity vectors must be nonzero")
    alpha = np.arctan2(v[:, 2], v[:, 0])
    beta = np.arcsin(np.clip(v[:, 1] / speed, -1, 1))
    single = np.asarray(velocities).ndim == 1
    return _out(alpha, single), _out(beta, single)


# ---- atmosphere ---------------------------------------------------------------------------
_G0, _R_AIR = 9.80665, 287.0531
_LAYERS = [(0.0, 288.15, -0.0065), (11000.0, 216.65, 0.0), (20000.0, 216.65, 0.001), (32000.0, 228.65, 0.0028),
           (47000.0, 270.65, 0.0), (51000.0, 270.65, -0.0028), (71000.0, 214.65, -0.002)]
_TOP = 84852.0


def _layer_pressures():
    pressures = [101325.0]
    for (h0, t0, lapse), (h1, _, _) in zip(_LAYERS[:-1], _LAYERS[1:]):
        if lapse == 0:
            pressures.append(pressures[-1] * np.exp(-_G0 * (h1 - h0) / (_R_AIR * t0)))
        else:
            pressures.append(pressures[-1] * ((t0 + lapse * (h1 - h0)) / t0) ** (-_G0 / (lapse * _R_AIR)))
    return pressures


_LAYER_P = _layer_pressures()


def _pressure_at(h, index):
    h0, t0, lapse = _LAYERS[index]
    if lapse == 0:
        return _LAYER_P[index] * np.exp(-_G0 * (h - h0) / (_R_AIR * t0))
    return _LAYER_P[index] * (1 + lapse * (h - h0) / t0) ** (-_G0 / (lapse * _R_AIR))


def atmospalt(pressure):
    """Pressure altitude (geopotential metres) of a static pressure in Pa on the 1976 standard atmosphere.

    Valid from the 84.852 km level up to 120 kPa (negative altitudes use the troposphere law).

    Example: atmospalt([101325, 22632.06, 5474.9])
    """
    p = real(pressure, "pressure")
    top_p = _pressure_at(_TOP - 1e-9, len(_LAYERS) - 1)
    if np.any(p <= 0) or np.any(p < top_p * 0.999999) or np.any(p > 120000):
        raise ValueError("pressure must lie between the 84.852 km level and 120 kPa")
    out = np.empty(p.shape)
    for idx in np.ndindex(p.shape):
        value = p[idx]
        layer = 0
        for k in range(len(_LAYERS) - 1):
            if value <= _LAYER_P[k + 1] * (1 + 1e-15):
                layer = k + 1
        h0, t0, lapse = _LAYERS[layer]
        if lapse == 0:
            out[idx] = h0 - _R_AIR * t0 / _G0 * np.log(value / _LAYER_P[layer])
        else:
            out[idx] = h0 + t0 / lapse * ((value / _LAYER_P[layer]) ** (-lapse * _R_AIR / _G0) - 1)
    return shaped(out)


def atmoslapse(height, g, heatRatio, characteristicGasConstant, lapseRate, heightTroposphere, heightTropopause,
               density0, pressure0, temperature0, height0=0.0, *, S=110.4, Tref=273.15, muref=1.716e-5,
               nargout=4):
    """Two-layer atmosphere (linear lapse, then isothermal) for any gas; returns T, a, P, rho (nargout=6 adds nu, mu).

    Heights are measured from sea level and must lie in [height0, heightTropopause]; viscosity follows
    Sutherland's law with S, Tref and muref.

    Example: T, a, P, rho = atmoslapse([0, 5000, 15000], 9.80665, 1.4, 287.0531, 0.0065, 11000, 20000, 1.225, 101325, 288.15)
    """
    h = real(height, "height")
    gg, gamma, rgas, lapse, h1, h2, rho0, p0, t0 = (
        scalar(v, n) for v, n in ((g, "g"), (heatRatio, "heatRatio"), (characteristicGasConstant, "gas constant"),
                                  (lapseRate, "lapseRate"), (heightTroposphere, "heightTroposphere"),
                                  (heightTropopause, "heightTropopause"), (density0, "density0"),
                                  (pressure0, "pressure0"), (temperature0, "temperature0")))
    low = scalar(height0, "height0")
    if min(gg, gamma, rgas, rho0, p0, t0) <= 0 or lapse <= 0 or not 0 < h1 <= h2:
        raise ValueError("Physical constants and layer heights must be positive with lapseRate > 0")
    if np.any(h < low) or np.any(h > h2):
        raise ValueError("height must lie between height0 and heightTropopause")
    if nargout not in (4, 6):
        raise ValueError("nargout must be 4 or 6")
    t_tropo = t0 - lapse * h1
    if t_tropo <= 0:
        raise ValueError("The lapse rate drives the temperature below zero")
    expo = gg / (lapse * rgas)
    below = h <= h1
    temp = np.where(below, t0 - lapse * h, t_tropo)
    ratio = np.where(below, temp / t0, 1.0)
    p_tropo, rho_tropo = p0 * (t_tropo / t0) ** expo, rho0 * (t_tropo / t0) ** (expo - 1)
    decay = np.exp(-gg * (h - h1) / (rgas * t_tropo))
    pres = np.where(below, p0 * ratio ** expo, p_tropo * decay)
    dens = np.where(below, rho0 * ratio ** (expo - 1), rho_tropo * decay)
    sound = np.sqrt(gamma * rgas * temp)
    result = [shaped(temp), shaped(sound), shaped(pres), shaped(dens)]
    if nargout == 6:
        mu = muref * (temp / Tref) ** 1.5 * (Tref + S) / (temp + S)
        result += [shaped(mu / dens), shaped(mu)]
    return tuple(result)


# ---- airspeed conversion ----------------------------------------------------------------
_A0, _P0, _RHO0, _GAMMA = 340.294, 101325.0, 1.225, 1.4


def _impact_ratio(mach):
    m2 = mach * mach
    if mach <= 1:
        return (1 + 0.2 * m2) ** 3.5 - 1
    return 166.92158 * mach ** 7 / (7 * m2 - 1) ** 2.5 - 1


def _mach_from_impact(ratio):
    if ratio < 0:
        raise ValueError("Impact pressure ratio must be nonnegative")
    if ratio <= 0.8929:
        return float(np.sqrt(5 * ((ratio + 1) ** (2 / 7) - 1)))
    return brentq(lambda m: _impact_ratio(m) - ratio, 1.0, 60.0, xtol=1e-14, rtol=1e-13)


def correctairspeed(inputAirspeed, speedOfSound, pressure0, inputAirspeedType, outputAirspeedType,
                    method="Equation"):
    """Convert between true (TAS), calibrated (CAS) and equivalent (EAS) airspeed in m/s.

    Uses dry-air compressible-flow equations (gamma 1.4) with sea-level a0 = 340.294 m/s, P0 = 101325 Pa and
    rho0 = 1.225 kg/m^3; pressure0 is the local static pressure. Both method names use the equations.

    Example: correctairspeed([250], [340.294], [101325], "CAS", "TAS")
    """
    kinds = ("TAS", "CAS", "EAS")
    src, dst = str(inputAirspeedType).upper(), str(outputAirspeedType).upper()
    if src not in kinds or dst not in kinds:
        raise ValueError("Airspeed types must be TAS, CAS or EAS")
    if str(method).lower() not in ("equation", "tablelookup"):
        raise ValueError("method must be 'Equation' or 'TableLookup'")
    speed, a, p = np.broadcast_arrays(real(inputAirspeed, "inputAirspeed"), real(speedOfSound, "speedOfSound"),
                                      real(pressure0, "pressure0"))
    if np.any(speed < 0) or np.any(a <= 0) or np.any(p <= 0):
        raise ValueError("Airspeed must be nonnegative; speed of sound and pressure positive")
    out = np.empty(speed.shape)
    for idx in np.ndindex(speed.shape):
        s, ai, pi = speed[idx], a[idx], p[idx]
        if src == "TAS":
            mach = s / ai
        elif src == "EAS":
            mach = s * np.sqrt(_RHO0 / (_GAMMA * pi))
        else:
            qc = _P0 * _impact_ratio(s / _A0)
            mach = _mach_from_impact(qc / pi)
        tas = mach * ai
        if dst == "TAS":
            out[idx] = tas
        elif dst == "EAS":
            out[idx] = mach * np.sqrt(_GAMMA * pi / _RHO0)
        else:
            qc = pi * _impact_ratio(mach)
            out[idx] = _A0 * _mach_from_impact(qc / _P0)
    return shaped(out)


# ---- gravity --------------------------------------------------------------------------------
def _coords(value):
    return _vectors(value, "planet_coordinates")


def gravitycentrifugal(planet_coordinates, model="Earth", *, Custom=None):
    """Centrifugal acceleration omega^2 * (x, y, 0) in m/s^2 for planet-fixed coordinates in metres.

    Earth uses 7.292115e-5 rad/s; any other body needs Custom=<rotation rate in rad/s>. Returns (gx, gy, gz).

    Example: gx, gy, gz = gravitycentrifugal([[6378137, 0, 0], [0, 0, 6356752]])
    """
    xyz = _coords(planet_coordinates)
    if Custom is not None:
        rate = scalar(Custom, "Custom")
    elif str(model).lower() == "earth":
        rate = EARTH_RATE
    else:
        raise ValueError("Only Earth is built in; give the rotation rate with Custom=...")
    w2 = rate * rate
    return w2 * xyz[:, 0], w2 * xyz[:, 1], np.zeros(len(xyz))


def _legendre(s, degree):
    p = [np.ones_like(s), s]
    for n in range(1, degree):
        p.append(((2 * n + 1) * s * p[n] - n * p[n - 1]) / (n + 1))
    return p


def gravityzonal(planetCoord, planetModel="Earth", degreeGravityModel=None, *, Re=None, GM=None, J=None):
    """Zonal-harmonic (J2 to J4) gravitational acceleration without rotation, returned as (gx, gy, gz) in m/s^2.

    Built-in bodies use equatorial radius, GM and J values (default degree 4 Earth/Jupiter/Saturn, 3 Mars, else 2).
    planetModel='Custom' takes Re, GM and a list J = [J2, J3, J4].

    Example: gx, gy, gz = gravityzonal([[7000000, 0, 0], [0, 0, 7000000]])
    """
    xyz = _coords(planetCoord)
    name = str(planetModel).lower()
    if name == "custom":
        if Re is None or GM is None or J is None:
            raise ValueError("Custom needs Re, GM and J")
        radius, mu, coeffs, default = scalar(Re, "Re"), scalar(GM, "GM"), list(real(J, "J").ravel()), 4
        if radius <= 0 or mu <= 0 or len(coeffs) != 3:
            raise ValueError("Re and GM must be positive and J must hold three coefficients")
    elif name in _ZONAL:
        radius, coeffs, default = _ZONAL[name]
        mu = _GM[name]
    else:
        raise ValueError("planetModel must be a known planet or 'Custom'")
    degree = default if degreeGravityModel is None else int(scalar(degreeGravityModel, "degreeGravityModel"))
    if degree not in (2, 3, 4) or degree - 1 > len(coeffs):
        raise ValueError("degreeGravityModel must be 2, 3 or 4 and available for the body")
    r = np.linalg.norm(xyz, axis=1)
    if np.any(r <= 0):
        raise ValueError("Coordinates must not be at the planet centre")
    s = xyz[:, 2] / r
    leg = _legendre(s, degree)
    dleg = [np.zeros_like(s), np.ones_like(s)]
    edge = np.abs(s * s - 1) < 1e-14
    safe = np.where(edge, 1.0, s * s - 1)
    for n in range(2, degree + 1):
        regular = n * (s * leg[n] - leg[n - 1]) / safe
        dleg.append(np.where(edge, n * (n + 1) / 2 * s ** (n + 1), regular))
    dr = -mu / r ** 2
    ds = np.zeros_like(s)
    for n in range(2, degree + 1):
        jn = coeffs[n - 2]
        dr = dr + mu * (n + 1) * jn * radius ** n * r ** (-(n + 2)) * leg[n]
        ds = ds - mu * jn * radius ** n * r ** (-(n + 1)) * dleg[n]
    unit = xyz / r[:, None]
    z_hat = np.array([0.0, 0.0, 1.0])
    grad = dr[:, None] * unit + ds[:, None] * (z_hat[None, :] - s[:, None] * unit) / r[:, None]
    return grad[:, 0], grad[:, 1], grad[:, 2]


def gravitywgs84(h, lat, lon=None, method="TaylorSeries"):
    """Normal gravity (m/s^2, positive downward) of the WGS84 ellipsoid via the Somigliana formula with a height series.

    Only the 'TaylorSeries' method (second order in height) is available; lon is accepted for compatibility.

    Example: gravitywgs84([0, 1000, 10000], [0, 45, 90])
    """
    if str(method).lower() != "taylorseries":
        raise ValueError("Only the 'TaylorSeries' method is available")
    height, latitude = np.broadcast_arrays(real(h, "h"), real(lat, "lat"))
    if np.any(np.abs(latitude) > 90):
        raise ValueError("Latitudes must lie within +-90 degrees")
    a, f, m = 6378137.0, 1 / 298.257223563, 0.00344978650684
    s2 = np.sin(np.deg2rad(latitude)) ** 2
    ge, k, e2 = 9.7803253359, 0.00193185265241, 0.00669437999013
    surface = ge * (1 + k * s2) / np.sqrt(1 - e2 * s2)
    series = 1 - 2 / a * (1 + f + m - 2 * f * s2) * height + 3 / a ** 2 * height ** 2
    return shaped(surface * series)


# ---- orbits and dates ---------------------------------------------------------------------
def _mu(CentralBody, GravitationalParameter):
    if GravitationalParameter is not None:
        value = scalar(GravitationalParameter, "GravitationalParameter")
    elif str(CentralBody).lower() in _GM:
        value = _GM[str(CentralBody).lower()]
    else:
        raise ValueError("CentralBody must be a planet, the Moon or the Sun")
    if value <= 0:
        raise ValueError("GravitationalParameter must be positive")
    return value


def _rotation(raan, incl, argp):
    def z(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def x(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    return z(raan) @ x(incl) @ z(argp)


def keplerian2ijk(a, ecc, incl=0, RAAN=0, argp=0, nu=0, *, CentralBody="Earth", GravitationalParameter=None,
                  truelon=None, arglat=None, lonper=None):
    """Position and velocity (IJK, m and m/s) from classical orbital elements (angles in degrees).

    Handles elliptic and hyperbolic orbits (a < 0 for e > 1); circular or equatorial cases use truelon, arglat or
    lonper. Scalars give 3-vectors, arrays of equal length give 3-by-n matrices.

    Example: r, v = keplerian2ijk(7000000, 0.01, 51.6, 30, 40, 50)
    """
    mu = _mu(CentralBody, GravitationalParameter)
    arrays = np.broadcast_arrays(*(real(v, n) for v, n in ((a, "a"), (ecc, "ecc"), (incl, "incl"), (RAAN, "RAAN"),
                                                          (argp, "argp"), (nu, "nu"))))
    shape = arrays[0].shape
    rs, vs = np.zeros((3,) + shape), np.zeros((3,) + shape)
    for idx in np.ndindex(shape):
        sa, e, i, om, w, f = (float(x[idx]) for x in arrays)
        if e < 0 or e == 1:
            raise ValueError("ecc must be nonnegative and different from 1")
        if (e < 1 and sa <= 0) or (e > 1 and sa >= 0):
            raise ValueError("a must be positive for ellipses and negative for hyperbolas")
        tol = 1e-12
        flat = abs(np.sin(np.deg2rad(i))) < tol
        circular = e < tol
        if circular and flat:
            om, w, f = 0.0, 0.0, (0.0 if truelon is None else scalar(truelon, "truelon"))
        elif circular:
            w, f = 0.0, (0.0 if arglat is None else scalar(arglat, "arglat"))
        elif flat:
            om, w = 0.0, (0.0 if lonper is None else scalar(lonper, "lonper"))
        p = sa * (1 - e * e)
        if p <= 0:
            raise ValueError("Orbit parameter must be positive")
        nu_r = np.deg2rad(f)
        r_pf = p / (1 + e * np.cos(nu_r)) * np.array([np.cos(nu_r), np.sin(nu_r), 0.0])
        v_pf = np.sqrt(mu / p) * np.array([-np.sin(nu_r), e + np.cos(nu_r), 0.0])
        rot = _rotation(np.deg2rad(om), np.deg2rad(i), np.deg2rad(w))
        rs[(slice(None),) + idx] = rot @ r_pf
        vs[(slice(None),) + idx] = rot @ v_pf
    return rs.reshape((3,) + shape) if shape else rs.reshape(3), vs.reshape((3,) + shape) if shape else vs.reshape(3)


def _angle_deg(y, x):
    return float(np.rad2deg(np.arctan2(y, x)) % 360.0)


def _between(u, v, sign_vector):
    cosine = np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)
    angle = np.rad2deg(np.arccos(cosine))
    return angle if sign_vector >= 0 else 360.0 - angle


def ijk2keplerian(rijk, vijk, *, CentralBody="Earth", GravitationalParameter=None, Tolerance=1e-12):
    """Classical orbital elements from IJK state vectors (m, m/s); returns the nine values in degrees.

    Order: a, ecc, incl, RAAN, argp, nu, truelon, arglat, lonper. Angles that are undefined for the orbit
    type (equatorial, circular) or not applicable are NaN. Accepts 3-vectors or 3-by-n matrices.

    Example: a, ecc, incl, RAAN, argp, nu, tl, al, lp = ijk2keplerian([7000000, 1000000, 500000], [-500, 7300, 1200])
    """
    mu = _mu(CentralBody, GravitationalParameter)
    tol = scalar(Tolerance, "Tolerance")
    r_all, v_all = real(rijk, "rijk"), real(vijk, "vijk")
    if r_all.shape != v_all.shape or r_all.shape[0] != 3 or r_all.ndim not in (1, 2):
        raise ValueError("rijk and vijk must be 3-vectors or 3-by-n matrices of equal size")
    single = r_all.ndim == 1
    r_all, v_all = r_all.reshape(3, -1), v_all.reshape(3, -1)
    rows = []
    for k in range(r_all.shape[1]):
        r, v = r_all[:, k], v_all[:, k]
        rn, vn = np.linalg.norm(r), np.linalg.norm(v)
        h = np.cross(r, v)
        hn = np.linalg.norm(h)
        if rn == 0 or hn <= 1e-12 * rn * vn:
            rows.append([np.nan] * 9)
            continue
        node = np.cross([0.0, 0.0, 1.0], h)
        nn = np.linalg.norm(node)
        evec = ((vn * vn - mu / rn) * r - np.dot(r, v) * v) / mu
        e = np.linalg.norm(evec)
        energy = vn * vn / 2 - mu / rn
        if abs(e - 1) < tol:
            raise ValueError("Parabolic orbits are not supported")
        a = -mu / (2 * energy)
        inc = float(np.rad2deg(np.arccos(np.clip(h[2] / hn, -1, 1))))
        equatorial, circular = nn < tol * hn, e < tol
        raan = np.nan if equatorial else _angle_deg(node[1], node[0])
        argp = np.nan if (equatorial or circular) else _between(node, evec, evec[2])
        if circular:
            nu = np.nan
        else:
            nu = _between(evec, r, np.dot(r, v))
        truelon = _angle_deg(r[1], r[0]) if (circular and equatorial) else np.nan
        arglat = _between(node, r, r[2]) if (circular and not equatorial) else np.nan
        lonper = _angle_deg(evec[1], evec[0]) if (equatorial and not circular) else np.nan
        rows.append([a, e, inc, raan, argp, nu, truelon, arglat, lonper])
    table = np.array(rows).T
    return tuple(float(x[0]) for x in table) if single else tuple(table)


def decyear(*args):
    """Decimal year of calendar dates: decyear(year, month, day[, hour, minute, second]) or an m-by-3/m-by-6 array.

    ISO date strings ('2024-07-01' or '2024-07-01T12:30:00') are also accepted; one input gives a float.

    Example: decyear(2024, 7, 1)
    """
    if len(args) == 1:
        first = args[0]
        if isinstance(first, str) or (np.asarray(first).dtype.kind in "US"):
            items = np.atleast_1d(np.asarray(first)).ravel()
            try:
                stamps = np.array([np.datetime64(str(s)) for s in items], dtype="datetime64[s]")
            except ValueError:
                raise ValueError("Use ISO date strings such as 2024-07-01 or 2024-07-01T12:30:00") from None
            single = isinstance(first, str)
            return _decimal(stamps, single)
        table = real(first, "dates")
        table = table[None, :] if table.ndim == 1 else table
        if table.ndim != 2 or table.shape[1] not in (3, 6):
            raise ValueError("dates must have 3 or 6 columns")
        columns, single = [table[:, i] for i in range(table.shape[1])], np.asarray(first).ndim == 1
    elif len(args) in (3, 6):
        parts = np.broadcast_arrays(*(real(a, "date part") for a in args))
        columns, single = [p.ravel() for p in parts], np.asarray(args[0]).ndim == 0
    else:
        raise ValueError("Supply one array/string, three date parts or six date parts")
    while len(columns) < 6:
        columns.append(np.zeros_like(columns[0]))
    y, mo, d, hh, mi, ss = columns
    if np.any((mo < 1) | (mo > 12)) or np.any(d < 1) or np.any(d > 31):
        raise ValueError("Month must be 1-12 and day 1-31")
    year = y.astype(int)
    first = (year - 1970).astype("datetime64[Y]").astype("datetime64[s]")
    stamps = (first.astype("datetime64[M]") + (mo.astype(int) - 1).astype("timedelta64[M]")).astype("datetime64[s]")
    stamps = stamps + ((d - 1) * 86400 + hh * 3600 + mi * 60 + ss).round().astype("int64").astype("timedelta64[s]")
    return _decimal(stamps, single)


def _decimal(stamps, single):
    years = stamps.astype("datetime64[Y]")
    start = years.astype("datetime64[s]").astype("int64")
    end = (years + np.timedelta64(1, "Y")).astype("datetime64[s]").astype("int64")
    value = years.astype(int) + 1970 + (stamps.astype("int64") - start) / (end - start)
    return float(value[0]) if single else value


def dcm2latlon(dcm, action="None", tolerance=None):
    """Geodetic latitude and longitude in degrees from ECEF-to-NED direction cosine matrices (3-by-3 or 3-by-3-by-M).

    action 'Error' rejects matrices that are not orthogonal.

    Example: lat, lon = dcm2latlon([[-0.5, 0, 0.866025403784], [0, 1, 0], [-0.866025403784, 0, -0.5]])
    """
    arr = real(dcm, "dcm")
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.shape[:2] != (3, 3):
        raise ValueError("dcm must be 3-by-3 or 3-by-3-by-M")
    stack = np.moveaxis(arr, 2, 0)
    if str(action).lower() == "error":
        tol = 1e-10 if tolerance is None else scalar(tolerance, "tolerance")
        if np.any(np.abs(stack @ stack.transpose(0, 2, 1) - np.eye(3)) > tol):
            raise ValueError("dcm must be orthogonal")
    lat = np.rad2deg(np.arctan2(-stack[:, 2, 2], np.hypot(stack[:, 2, 0], stack[:, 2, 1])))
    lon = np.rad2deg(np.arctan2(-stack[:, 1, 0], stack[:, 1, 1]))
    return (float(lat[0]), float(lon[0])) if arr.shape[2] == 1 and np.asarray(dcm).ndim == 2 else (lat, lon)


def numeric_aero_m32():
    return (airspeed, machnumber, dpressure, alphabeta, atmospalt, atmoslapse, correctairspeed,
            gravitycentrifugal, gravityzonal, gravitywgs84, keplerian2ijk, ijk2keplerian, decyear, dcm2latlon)
