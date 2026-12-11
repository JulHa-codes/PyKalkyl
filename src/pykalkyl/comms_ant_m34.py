"""M34 antenna array formulas, link budget pieces, orbit geometry, fog attenuation and coordinate transforms."""

import math

import numpy as np

from .comms_util_m28 import number, positive, real, ret, rows3, scalar

_C = 299792458.0
_K = 1.380649e-23
_RE = 6378137.0
_MU_E = 3.986004418e14


# ---------------------------------------------------------------- array geometry and factors

def _unit(az, el):
    a, e = np.deg2rad(az), np.deg2rad(el)
    return np.stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), axis=-1)


def _directions(azimuth, elevation, grid):
    az = real(azimuth, "azimuth").reshape(-1)
    el = real(elevation, "elevation").reshape(-1)
    if grid:
        a, e = np.meshgrid(az, el)
        return _unit(a, e), (el.size, az.size)
    if az.size != el.size:
        if az.size == 1:
            az = np.full(el.size, az[0])
        elif el.size == 1:
            el = np.full(az.size, el[0])
        else:
            raise ValueError("azimuth and elevation must have equal length unless grid is true")
    return _unit(az, el), az.shape


def arrayFactor(positions, freq, azimuth, elevation, weights=None, grid=False):
    """Complex array factor sum_n w_n exp(j k r_n . u) of point sources at N-by-3 positions (metres).

    Directions are azimuth/elevation in degrees, u = [cos(el)cos(az), cos(el)sin(az), sin(el)]. Angles are paired
    (a scalar is broadcast); with grid=True the result has one row per elevation and one column per azimuth.

    Example: arrayFactor([[0, 0, 0], [0.5, 0, 0]], 3e8, [0, 90], 0, [1, 1])
    """
    p = rows3(positions, "positions")
    f = scalar(positive(freq, "freq"), "freq")
    w = np.ones(p.shape[0], complex) if weights is None else number(weights, "weights").reshape(-1)
    if w.size != p.shape[0]:
        raise ValueError("weights must have one entry per element")
    u, shape = _directions(azimuth, elevation, bool(grid))
    k = 2 * np.pi * f / _C
    af = np.exp(1j * k * (u.reshape(-1, 3) @ p.T)) @ w
    return ret(af.reshape(shape))


def phaseShift(positions, freq, azimuth, elevation):
    """Per-element phase shifts in degrees (wrapped to -180..180) that steer the main beam of N-by-3 positions to a direction.

    Applying exp(j*shift) as weights makes arrayFactor peak at the requested azimuth/elevation.

    Example: phaseShift([[0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]], 3e8, 30, 0)
    """
    p = rows3(positions, "positions")
    f = scalar(positive(freq, "freq"), "freq")
    u = _unit(scalar(azimuth, "azimuth"), scalar(elevation, "elevation"))
    ph = -np.rad2deg(2 * np.pi * f / _C * (p @ u))
    return (ph + 180) % 360 - 180


def linearArray(numelements, spacing, axis="y"):
    """Element positions of a uniform linear array centred at the origin along the x, y or z axis.

    Returns a dict with ElementPosition (N-by-3), NumElements and ElementSpacing.

    Example: linearArray(4, 0.5, 'x')
    """
    n = scalar(numelements, "numelements")
    if n != round(n) or n < 1:
        raise ValueError("numelements must be a positive integer")
    d = scalar(positive(spacing, "spacing"), "spacing")
    ax = {"x": 0, "y": 1, "z": 2}.get(str(axis).lower())
    if ax is None:
        raise ValueError("axis must be 'x', 'y' or 'z'")
    n = int(n)
    pos = np.zeros((n, 3))
    pos[:, ax] = (np.arange(n) - (n - 1) / 2) * d
    return {"ElementPosition": pos, "NumElements": n, "ElementSpacing": d}


# ---------------------------------------------------------------- pattern and port measures

def beamwidth(pattern, angles, level=3.0):
    """Width of the main lobe of a sampled one-dimensional pattern in dB, measured level dB below its peak.

    angles must increase; edges are found by linear interpolation. Returns (width, [lower_edge, upper_edge]) in the
    unit of angles; an edge that is not reached inside the sampled range gives NaN.

    Example: beamwidth(-12 * (linspace(-20, 20, 401) / 10) ** 2, linspace(-20, 20, 401))
    """
    p = real(pattern, "pattern").reshape(-1)
    a = real(angles, "angles").reshape(-1)
    if p.size != a.size or p.size < 3 or np.any(np.diff(a) <= 0):
        raise ValueError("pattern and angles must be equally long, increasing and have at least three samples")
    lv = scalar(positive(level, "level"), "level")
    k = int(np.argmax(p))
    target = p[k] - lv

    def edge(step):
        i = k
        while 0 <= i + step < p.size:
            if p[i + step] < target:
                t = (p[i] - target) / (p[i] - p[i + step])
                return a[i] + t * (a[i + step] - a[i])
            i += step
        return float("nan")

    lo, hi = edge(-1), edge(1)
    return float(hi - lo), np.array([lo, hi])


def axialRatio(etheta, ephi):
    """Axial ratio in dB of the polarization ellipse for complex field components (inf for linear, 0 for circular).

    Uses the Stokes quantities S0 = |a|^2+|b|^2 and L = sqrt((|a|^2-|b|^2)^2 + 4 Re(a conj b)^2).

    Example: axialRatio(1, 1j)
    """
    a, b = number(etheta, "etheta"), number(ephi, "ephi")
    s0 = np.abs(a) ** 2 + np.abs(b) ** 2
    lin = np.sqrt((np.abs(a) ** 2 - np.abs(b) ** 2) ** 2 + 4 * np.real(a * np.conj(b)) ** 2)
    if np.any(s0 == 0):
        raise ValueError("Field components must not both be zero")
    with np.errstate(divide="ignore"):
        return ret(10 * np.log10((s0 + lin) / np.maximum(s0 - lin, 0)))


def returnLoss(impedance, z0=50):
    """Return loss in dB, -20 log10|(Z - z0)/(Z + z0)|, of a (complex) input impedance against a real reference.

    Example: returnLoss(75 + 10j, 50)
    """
    z = number(impedance, "impedance")
    ref = scalar(positive(z0, "z0"), "z0")
    with np.errstate(divide="ignore"):
        return ret(-20 * np.log10(np.abs((z - ref) / (z + ref))))


# ---------------------------------------------------------------- orbit geometry and link budget

def slantRangeCircularOrbit(elevation, semimajoraxis, hs=0.0, earthradius=_RE):
    """Distance in metres from a ground station to a satellite on a circular orbit seen at a given elevation (degrees).

    semimajoraxis is the orbit radius from the Earth centre; hs is the station height above the surface. The Earth is a
    sphere of radius earthradius (default 6378137 m).

    Example: slantRangeCircularOrbit(30, 6378137 + 550e3)
    """
    el = np.deg2rad(real(elevation, "elevation"))
    a = scalar(positive(semimajoraxis, "semimajoraxis"), "semimajoraxis")
    rg = scalar(positive(earthradius, "earthradius"), "earthradius") + scalar(hs, "hs")
    if rg <= 0 or a <= rg:
        raise ValueError("semimajoraxis must exceed the station radius")
    if np.any(np.abs(el) > np.pi / 2):
        raise ValueError("elevation must lie between -90 and 90 degrees")
    disc = a ** 2 - (rg * np.cos(el)) ** 2
    return ret(-rg * np.sin(el) + np.sqrt(disc))


def dopplerShiftCircularOrbit(freq, semimajoraxis, elevation, hs=0.0, approaching=True, earthradius=_RE):
    """Doppler shift in hertz of a carrier from a satellite on a circular orbit in the station's plane, at a given elevation.

    The radial speed is v*r_g*cos(el)/a with v = sqrt(mu/a). The shift is positive while the satellite approaches
    (approaching=True) and negative while it recedes.

    Example: dopplerShiftCircularOrbit(2.2e9, 6378137 + 550e3, 10)
    """
    f = positive(freq, "freq")
    a = scalar(positive(semimajoraxis, "semimajoraxis"), "semimajoraxis")
    rg = scalar(positive(earthradius, "earthradius"), "earthradius") + scalar(hs, "hs")
    el = np.deg2rad(real(elevation, "elevation"))
    if a <= rg:
        raise ValueError("semimajoraxis must exceed the station radius")
    if np.any(np.abs(el) > np.pi / 2):
        raise ValueError("elevation must lie between -90 and 90 degrees")
    vr = math.sqrt(_MU_E / a) * rg * np.cos(el) / a
    shift = f * vr / _C
    return ret(shift if approaching else -shift)


def satelliteCNR(eirp, gt, bandwidth, freq=None, distance=None, pathloss=None, otherlosses=0.0):
    """Carrier-to-noise ratio in dB: EIRP (dBW) - path loss + G/T (dB/K) - 10 log10(k B) - other losses (dB).

    Give either pathloss in dB or both freq (Hz) and distance (m), from which free-space loss is derived.

    Example: satelliteCNR(50, 20, 36e6, 12e9, 38000e3)
    """
    p = real(eirp, "eirp")
    g = real(gt, "gt")
    b = scalar(positive(bandwidth, "bandwidth"), "bandwidth")
    if pathloss is not None:
        loss = real(pathloss, "pathloss")
    elif freq is not None and distance is not None:
        loss = 20 * np.log10(4 * np.pi * positive(distance, "distance") * positive(freq, "freq") / _C)
    else:
        raise ValueError("Provide pathloss or both freq and distance")
    other = real(otherlosses, "otherlosses")
    return ret(p - loss + g - 10 * np.log10(_K * b) - other)


def fogpl(range_, freq, temperature=15.0, waterdensity=0.5):
    """Fog or cloud attenuation in dB over a path (range in metres) from a double-Debye water permittivity model.

    freq in hertz (up to 1 THz), temperature in degrees Celsius, waterdensity (liquid water content) in g/m^3.
    Specific attenuation is K_l * waterdensity in dB/km with K_l = 0.819 f_GHz / (eps'' (1 + eta^2)).

    Example: fogpl(1000, 60e9, 15, 0.5)
    """
    r = positive(range_, "range")
    f = scalar(positive(freq, "freq"), "freq") / 1e9
    if f > 1000:
        raise ValueError("freq must not exceed 1 THz")
    t = scalar(temperature, "temperature") + 273.15
    w = scalar(waterdensity, "waterdensity")
    if t <= 0 or w < 0:
        raise ValueError("temperature must be above absolute zero and waterdensity nonnegative")
    th = 300.0 / t
    e0 = 77.66 + 103.3 * (th - 1)
    e1 = 0.0671 * e0
    e2 = 3.52
    fp = 20.20 - 146 * (th - 1) + 316 * (th - 1) ** 2
    fs = 39.8 * fp
    epp = f * (e0 - e1) / (fp * (1 + (f / fp) ** 2)) + f * (e1 - e2) / (fs * (1 + (f / fs) ** 2))
    ep = (e0 - e1) / (1 + (f / fp) ** 2) + (e1 - e2) / (1 + (f / fs) ** 2) + e2
    eta = (2 + ep) / epp
    kl = 0.819 * f / (epp * (1 + eta ** 2))
    return ret(kl * w * r / 1000.0)


# ---------------------------------------------------------------- geometry

_AXES_EYE = np.eye(3)


def _axes(localaxes):
    if localaxes is None:
        return _AXES_EYE
    ax = real(localaxes, "localaxes")
    if ax.shape != (3, 3) or not np.allclose(ax.T @ ax, np.eye(3), atol=1e-8):
        raise ValueError("localaxes must be an orthonormal 3x3 matrix with the local axes as columns")
    return ax


def _cols3(value, label):
    a = real(value, label)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2 or a.shape[0] != 3:
        raise ValueError(f"{label} must be a 3-element column or a 3-by-N matrix")
    return a


def _sph2rect(s):
    az, el, r = np.deg2rad(s[0]), np.deg2rad(s[1]), s[2]
    return np.stack((r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)))


def _rect2sph(x):
    r = np.sqrt(np.sum(x ** 2, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        el = np.where(r > 0, np.arcsin(np.clip(x[2] / np.where(r > 0, r, 1), -1, 1)), 0.0)
    return np.stack((np.rad2deg(np.arctan2(x[1], x[0])), np.rad2deg(el), r))


def _convert_frame(coords, mode, origin, axes, to_local):
    key = str(mode).lower()
    if key not in ("rr", "rs", "sr", "ss"):
        raise ValueError("mode must be 'rr', 'rs', 'sr' or 'ss'")
    x = _cols3(coords, "coordinates")
    o = real(origin, "origin").reshape(-1)
    if o.size != 3:
        raise ValueError("origin must have three elements")
    q = _axes(axes)
    src, dst = key
    cart = _sph2rect(x) if src == "s" else x
    moved = q.T @ (cart - o[:, None]) if to_local else q @ cart + o[:, None]
    out = _rect2sph(moved) if dst == "s" else moved
    return ret(out[:, 0]) if np.ndim(coords) == 1 else out


def global2localcoord(gcoord, mode="rr", localorigin=(0, 0, 0), localaxes=None):
    """Express global coordinates in a local frame; mode 'rr', 'rs', 'sr' or 'ss' (r = rectangular, s = [az; el; range]).

    gcoord is a column or 3-by-N matrix (angles in degrees), localorigin a 3-vector and localaxes an orthonormal matrix
    whose columns are the local axes in global coordinates. The first letter of mode gives the input type.

    Example: global2localcoord([1, 2, 3], 'rr', [1, 1, 1])
    """
    return _convert_frame(gcoord, mode, localorigin, localaxes, True)


def local2globalcoord(lcoord, mode="rr", localorigin=(0, 0, 0), localaxes=None):
    """Express local-frame coordinates in the global frame (inverse of global2localcoord for the same mode letters).

    Example: local2globalcoord([0, 1, 2], 'rr', [1, 1, 1])
    """
    return _convert_frame(lcoord, mode, localorigin, localaxes, False)


def rangeangle(pos, refpos=(0, 0, 0), refaxes=None):
    """Range and azimuth/elevation angles (degrees) of target positions seen from a reference point.

    pos is a 3-vector or 3-by-N matrix, refaxes an optional orthonormal matrix with the reference axes as columns.
    Returns (range, angles) where angles has rows azimuth and elevation.

    Example: rangeangle([[10], [10], [0]])
    """
    x = _cols3(pos, "pos")
    local = global2localcoord(x, "rs", refpos, refaxes)
    local = np.asarray(local).reshape(3, -1)
    if np.ndim(pos) == 1:
        return float(local[2, 0]), local[:2, 0]
    return local[2], local[:2]


def numeric_ant_m34_groups():
    return {
        "Arrays and antenna measures (M34)": (arrayFactor, phaseShift, linearArray, beamwidth, axialRatio, returnLoss),
        "Satellite link and propagation (M34)": (slantRangeCircularOrbit, dopplerShiftCircularOrbit, satelliteCNR,
                                                 fogpl),
        "Coordinate frames (M34)": (global2localcoord, local2globalcoord, rangeangle),
    }
