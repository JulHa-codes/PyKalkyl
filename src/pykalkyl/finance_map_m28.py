"""Mapping utilities: local frames, spherical geometry, ellipsoid arcs and polygons (M28)."""

import numpy as np
from scipy import integrate

from .mapping_geodesy import (
    aer2enu, ecef2enu, ecef2enuv, enu2aer, enu2ecef, enu2ecefv,
)
from .statistical_learning import _outputs


def _real(value, name="Input"):
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be real numeric values")
    return arr.astype(float)


def _shaped(array):
    array = np.asarray(array)
    return array[()] if array.ndim == 0 else array


def _angle_scale(units):
    if not isinstance(units, str):
        raise ValueError("Units must be 'degrees' or 'radians'")
    key = units.lower()
    if key.startswith("deg"):
        return np.pi / 180
    if key.startswith("rad"):
        return 1.0
    raise ValueError("Units must be 'degrees' or 'radians'")


def ecef2aer(X, Y, Z, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert ECEF coordinates to azimuth, elevation and slant range about a local origin.

    spheroid is a referenceEllipsoid/wgs84Ellipsoid dictionary.

    Example: az, elev, rng = ecef2aer(6378137.0 + 100, 0, 0, 0, 0, 0, wgs84Ellipsoid())
    """
    e, n, u = ecef2enu(X, Y, Z, lat0, lon0, h0, spheroid, angleUnit)
    return enu2aer(e, n, u, angleUnit)


def aer2ecef(az, elev, slantRange, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert azimuth, elevation and slant range about a local origin to ECEF coordinates.

    spheroid is a referenceEllipsoid/wgs84Ellipsoid dictionary.

    Example: x, y, z = aer2ecef(30, 10, 1000, 45, 10, 0, wgs84Ellipsoid())
    """
    e, n, u = aer2enu(az, elev, slantRange, angleUnit)
    return enu2ecef(e, n, u, lat0, lon0, h0, spheroid, angleUnit)


def ecef2nedv(U, V, W, lat0, lon0, angleUnit="degrees"):
    """Rotate an ECEF vector into local north, east and down components.

    Example: n, e, d = ecef2nedv(1, 2, 3, 0, 0)
    """
    e, n, u = ecef2enuv(U, V, W, lat0, lon0, angleUnit)
    return n, e, -u


def ned2ecefv(uNorth, vEast, wDown, lat0, lon0, angleUnit="degrees"):
    """Rotate a local north, east, down vector into ECEF components.

    Example: x, y, z = ned2ecefv(3, 2, -1, 0, 0)
    """
    return enu2ecefv(vEast, uNorth, -_real(wDown, "wDown"), lat0, lon0, angleUnit)


# ---- ellipsoids and areas ----------------------------------------------------------------

def _ellipsoid(ellipsoid):
    if ellipsoid is None:
        return 1.0, 0.0
    if isinstance(ellipsoid, dict):
        try:
            return float(ellipsoid["SemimajorAxis"]), float(ellipsoid["Eccentricity"])
        except KeyError:
            raise ValueError("Ellipsoid dictionary needs SemimajorAxis and Eccentricity") from None
    arr = np.asarray(ellipsoid, dtype=float).ravel()
    if arr.size == 1:
        return float(arr[0]), 0.0
    if arr.size != 2 or arr[0] <= 0 or not 0 <= arr[1] < 1:
        raise ValueError("Ellipsoid must be [semimajor, eccentricity] or a spheroid dictionary")
    return float(arr[0]), float(arr[1])


def _authalic_q(sin_phi, e):
    if e == 0:
        return 2 * sin_phi
    es = e * sin_phi
    return (1 - e * e) * (sin_phi / (1 - es * es) - np.log((1 - es) / (1 + es)) / (2 * e))


def areaquad(lat1, lat2, lon1, lon2, ellipsoid=None, units="degrees"):
    """Return the surface area of a latitude-longitude quadrangle.

    ellipsoid is omitted (unit sphere), [semimajor, eccentricity], or a spheroid dictionary; the
    area is in squared ellipsoid length units (exact authalic formula).

    Example: areaquad(0, 90, 0, 90)
    """
    scale = _angle_scale(units)
    p1, p2, l1, l2 = np.broadcast_arrays(*(_real(v, n) * scale for v, n in zip(
        (lat1, lat2, lon1, lon2), ("lat1", "lat2", "lon1", "lon2"))))
    if np.any(np.abs(p1) > np.pi / 2 + 1e-12) or np.any(np.abs(p2) > np.pi / 2 + 1e-12):
        raise ValueError("Latitudes must lie in [-90, 90] degrees")
    a, e = _ellipsoid(ellipsoid)
    dlon = np.where(l2 >= l1, l2 - l1, np.mod(l2 - l1, 2 * np.pi))
    q = _authalic_q(np.sin(p2), e) - _authalic_q(np.sin(p1), e)
    return _shaped(np.abs(a * a * dlon * q / 2))


def _parts(x, y):
    xv, yv = _real(x, "x").ravel(), _real(y, "y").ravel()
    if xv.size != yv.size:
        raise ValueError("x and y must have the same number of elements")
    breaks = np.flatnonzero(np.isnan(xv) | np.isnan(yv))
    pieces = np.split(np.arange(xv.size), breaks)
    parts = []
    for piece in pieces:
        piece = piece[~(np.isnan(xv[piece]) | np.isnan(yv[piece]))]
        if piece.size:
            parts.append((xv[piece], yv[piece]))
    return parts


def areaint(lat, lon, ellipsoid=None, units="degrees"):
    """Return the area enclosed by spherical polygons given by vertices joined by great circles.

    NaN separates parts (one area per part). Open polygons are closed. Ellipsoids use the authalic sphere
    (approximation). A polygon around a pole returns the cap area; otherwise the enclosed area.

    Example: areaint([0, 0, 90], [0, 90, 0])
    """
    scale = _angle_scale(units)
    a, e = _ellipsoid(ellipsoid)
    radius2 = a * a if e == 0 else a * a * _authalic_q(1.0, e) / 2
    areas = []
    for la, lo in _parts(lat, lon):
        phi, lam = la * scale, lo * scale
        if np.any(np.abs(phi) > np.pi / 2 + 1e-12):
            raise ValueError("Latitudes must lie in [-90, 90] degrees")
        if phi[0] != phi[-1] or lam[0] != lam[-1]:
            phi, lam = np.r_[phi, phi[0]], np.r_[lam, lam[0]]
        t1, t2 = np.tan(phi[:-1] / 2), np.tan(phi[1:] / 2)
        dl = np.mod(lam[1:] - lam[:-1] + np.pi, 2 * np.pi) - np.pi
        steps = 2 * np.arctan(np.tan(dl / 2) * (t1 + t2) / (1 + t1 * t2))
        total = abs(steps.sum())
        winding = abs(dl.sum())
        if winding > np.pi:
            total = 2 * np.pi - total
        areas.append(radius2 * total)
    if not areas:
        raise ValueError("Supply at least one polygon part")
    return areas[0] if len(areas) == 1 else np.array(areas)


def ingeoquad(lat, lon, latlim, lonlim):
    """Test whether points lie inside a geographic quadrangle, handling dateline wrap.

    latlim = [south north], lonlim = [west east]; edges are inclusive.

    Example: ingeoquad([10, 50], [175, 0], [0, 20], [170, -170])
    """
    la, lo = np.broadcast_arrays(_real(lat, "lat"), _real(lon, "lon"))
    ll, ml = _real(latlim, "latlim").ravel(), _real(lonlim, "lonlim").ravel()
    if ll.size != 2 or ml.size != 2 or ll[0] > ll[1]:
        raise ValueError("latlim and lonlim must be two-element vectors with south <= north")
    width = ml[1] - ml[0]
    inside_lat = (la >= ll[0]) & (la <= ll[1])
    if width >= 360:
        return _shaped(inside_lat)
    width = np.mod(width, 360)
    offset = np.mod(lo - ml[0], 360)
    inside_lon = (offset <= width + 1e-12) | (np.isclose(offset, 360))
    return _shaped(inside_lat & inside_lon)


def _unit_vector(lat, lon):
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def circcirc(lat1, lon1, rad1, lat2, lon2, rad2, units="degrees"):
    """Intersect two small circles on a sphere given centers and angular radii.

    Returns [newlat, newlon] as 2-by-1 columns for scalar inputs, NaN when the circles do not
    meet (a tangent contact repeats the point). Radii use the same angular units.

    Example: lat, lon = circcirc(0, 0, 60, 0, 90, 60)
    """
    s = _angle_scale(units)
    vals = [float(np.asarray(v).item()) * s for v in (lat1, lon1, rad1, lat2, lon2, rad2)]
    c1, c2 = _unit_vector(vals[0], vals[1]), _unit_vector(vals[3], vals[4])
    r1, r2 = vals[2], vals[5]
    if r1 < 0 or r2 < 0 or r1 > np.pi or r2 > np.pi:
        raise ValueError("Radii must lie between 0 and 180 degrees")
    d = float(c1 @ c2)
    cross = np.cross(c1, c2)
    sin2 = 1 - d * d
    if sin2 < 1e-14:
        return np.full((2, 1), np.nan), np.full((2, 1), np.nan)
    a = (np.cos(r1) - d * np.cos(r2)) / sin2
    b = (np.cos(r2) - d * np.cos(r1)) / sin2
    t2 = (1 - (a * a + b * b + 2 * a * b * d)) / sin2
    if t2 < -1e-12:
        return np.full((2, 1), np.nan), np.full((2, 1), np.nan)
    t = np.sqrt(max(t2, 0))
    base = a * c1 + b * c2
    points = [base + t * cross, base - t * cross]
    lat = np.array([[np.arcsin(np.clip(p[2], -1, 1))] for p in points]) / s
    lon = np.array([[np.arctan2(p[1], p[0])] for p in points]) / s
    return lat, lon


def linecirc(slope, intercept, centerx, centery, radius):
    """Intersect the line y = slope*x + intercept (slope may be Inf, intercept then is x) with a circle.

    Returns [xout, yout] as 1-by-2 rows (NaN when they do not meet; tangency repeats the point).

    Example: x, y = linecirc(0, 0, 0, 0, 1)
    """
    m, b, cx, cy, r = (float(np.asarray(v).item()) for v in (slope, intercept, centerx, centery, radius))
    if r < 0:
        raise ValueError("radius must be nonnegative")
    if np.isinf(m):
        disc = r * r - (b - cx) ** 2
        if disc < 0:
            return np.full((1, 2), np.nan), np.full((1, 2), np.nan)
        root = np.sqrt(disc)
        return np.array([[b, b]]), np.array([[cy - root, cy + root]])
    A = 1 + m * m
    B = 2 * (m * (b - cy) - cx)
    C = cx * cx + (b - cy) ** 2 - r * r
    disc = B * B - 4 * A * C
    if disc < 0:
        return np.full((1, 2), np.nan), np.full((1, 2), np.nan)
    root = np.sqrt(disc)
    xs = np.array([[(-B - root) / (2 * A), (-B + root) / (2 * A)]])
    return xs, m * xs + b


def _sphere_only(ellipsoid):
    a, e = _ellipsoid(ellipsoid)
    if a != 1 or e != 0:
        raise ValueError("Only the unit sphere (omitted ellipsoid) is supported")


def _great_circle_points(lat0, lon0, az, arcs):
    """Points at angular distances arcs along azimuth az from (lat0, lon0); all radians."""
    sin_d, cos_d = np.sin(arcs), np.cos(arcs)
    lat = np.arcsin(np.clip(np.sin(lat0) * cos_d + np.cos(lat0) * sin_d * np.cos(az), -1, 1))
    lon = lon0 + np.arctan2(np.sin(az) * sin_d * np.cos(lat0), cos_d - np.sin(lat0) * np.sin(lat))
    return lat, lon


def _wrap180(angle):
    return np.mod(angle + np.pi, 2 * np.pi) - np.pi


def _npts(npts):
    if isinstance(npts, (bool, np.bool_)) or npts != int(npts) or npts < 2:
        raise ValueError("npts must be an integer of at least 2")
    return int(npts)


def track2(lat1, lon1, lat2, lon2, ellipsoid=None, units="degrees", npts=100):
    """Return npts points along the shorter great circle from the first to the second point.

    Unit sphere only. Returns [lat, lon] as column vectors.

    Example: lat, lon = track2(0, 0, 45, 90, None, "degrees", 5)
    """
    _sphere_only(ellipsoid)
    s = _angle_scale(units)
    p1, l1, p2, l2 = (float(np.asarray(v).item()) * s for v in (lat1, lon1, lat2, lon2))
    n = _npts(npts)
    a, b = _unit_vector(p1, l1), _unit_vector(p2, l2)
    omega = np.arccos(np.clip(a @ b, -1, 1))
    t = np.linspace(0, 1, n)
    if omega < 1e-12:
        pts = np.tile(a, (n, 1))
    elif np.pi - omega < 1e-9:
        raise ValueError("Antipodal endpoints define no unique great circle")
    else:
        pts = (np.sin((1 - t) * omega)[:, None] * a + np.sin(t * omega)[:, None] * b) / np.sin(omega)
    lat = np.arcsin(np.clip(pts[:, 2], -1, 1)) / s
    lon = np.arctan2(pts[:, 1], pts[:, 0]) / s
    lon = np.unwrap(np.deg2rad(lon) if units.lower().startswith("deg") else lon)
    lon = (np.rad2deg(lon) if units.lower().startswith("deg") else lon)
    return lat[:, None], lon[:, None]


def scircle1(lat0, lon0, rad, az=None, ellipsoid=None, units="degrees", npts=100):
    """Return points of a small circle about a center at angular radius rad.

    az is omitted (full circle, azimuth 0 to 360) or [start end] azimuths. Unit sphere only.
    Returns [lat, lon] as column vectors.

    Example: lat, lon = scircle1(0, 0, 10, None, None, "degrees", 5)
    """
    _sphere_only(ellipsoid)
    s = _angle_scale(units)
    p, l, r = (float(np.asarray(v).item()) * s for v in (lat0, lon0, rad))
    if r < 0 or r > np.pi:
        raise ValueError("rad must be between 0 and 180 degrees")
    sweep = np.array([0.0, 2 * np.pi]) if az is None else _real(az, "az").ravel() * s
    if sweep.size != 2:
        raise ValueError("az must be omitted or a two-element [start end] vector")
    azimuths = np.linspace(sweep[0], sweep[1], _npts(npts))
    lat, lon = _great_circle_points(p, l, azimuths, r)
    return lat[:, None] / s, _wrap180(lon)[:, None] / s


def scircle2(lat1, lon1, lat2, lon2, ellipsoid=None, units="degrees", npts=100):
    """Return the small circle centered at the first point and passing through the second.

    Unit sphere only. Returns [lat, lon] as column vectors.

    Example: lat, lon = scircle2(0, 0, 0, 10, None, "degrees", 5)
    """
    _sphere_only(ellipsoid)
    s = _angle_scale(units)
    p1, l1, p2, l2 = (float(np.asarray(v).item()) * s for v in (lat1, lon1, lat2, lon2))
    radius = np.arccos(np.clip(_unit_vector(p1, l1) @ _unit_vector(p2, l2), -1, 1))
    return scircle1(lat1, lon1, radius / s, None, None, units, npts)


def meridianarc(phi1, phi2, ellipsoid):
    """Return the meridian arc length between two geodetic latitudes (degrees).

    ellipsoid is [semimajor, eccentricity] or a spheroid dictionary; the length is in its units.

    Example: meridianarc(0, 90, wgs84Ellipsoid("km"))
    """
    a, e = _ellipsoid(ellipsoid)
    p1, p2 = np.broadcast_arrays(np.deg2rad(_real(phi1, "phi1")), np.deg2rad(_real(phi2, "phi2")))
    if np.any(np.abs(p1) > np.pi / 2 + 1e-12) or np.any(np.abs(p2) > np.pi / 2 + 1e-12):
        raise ValueError("Latitudes must lie in [-90, 90] degrees")

    def arc(lo, hi):
        value, _ = integrate.quad(lambda f: (1 - e * e * np.sin(f) ** 2) ** -1.5, lo, hi,
                                  epsabs=1e-14, epsrel=1e-13)
        return a * (1 - e * e) * value

    out = np.empty(p1.shape)
    for index in np.ndindex(p1.shape):
        out[index] = arc(p1[index], p2[index])
    return _shaped(out)


def rcurve(curvetype, ellipsoid, lat):
    """Return the radius of curvature of an ellipsoid: 'parallel', 'meridian' or 'transverse'.

    ellipsoid is [semimajor, eccentricity] or a spheroid dictionary; lat is in degrees.

    Example: rcurve("meridian", [6378137, 0.0818191908426], 45)
    """
    a, e = _ellipsoid(ellipsoid)
    phi = np.deg2rad(_real(lat, "lat"))
    root = np.sqrt(1 - e * e * np.sin(phi) ** 2)
    kind = str(curvetype).lower()
    if kind == "meridian":
        return _shaped(a * (1 - e * e) / root ** 3)
    if kind == "transverse":
        return _shaped(a / root)
    if kind == "parallel":
        return _shaped(a * np.cos(phi) / root)
    raise ValueError("curvetype must be 'parallel', 'meridian' or 'transverse'")


# ---- planar polygon and polyline helpers -------------------------------------------------

def _orientation(px, py):
    return 0.5 * np.sum(px[:-1] * py[1:] - px[1:] * py[:-1]) + 0.5 * (px[-1] * py[0] - px[0] * py[-1])


def _closed(px, py):
    if px[0] == px[-1] and py[0] == py[-1] and px.size > 1:
        return px[:-1], py[:-1]
    return px, py


def ispolycw(x, y):
    """Test whether polygon parts are clockwise in a planar x (east) / y (north) system.

    NaN separates parts; the result is a logical per part.

    Example: ispolycw([0, 0, 1, 1], [0, 1, 1, 0])
    """
    flags = []
    for px, py in _parts(x, y):
        px, py = _closed(px, py)
        flags.append(_orientation(px, py) < 0)
    if not flags:
        raise ValueError("Supply at least one polygon part")
    return flags[0] if len(flags) == 1 else np.array(flags)


def _reorient(x, y, clockwise):
    out_x, out_y = [], []
    for px, py in _parts(x, y):
        inner_x, inner_y = _closed(px, py)
        if (_orientation(inner_x, inner_y) < 0) != clockwise:
            px, py = px[::-1], py[::-1]
        out_x += [px, [np.nan]]
        out_y += [py, [np.nan]]
    if not out_x:
        raise ValueError("Supply at least one polygon part")
    rx, ry = np.concatenate(out_x[:-1]), np.concatenate(out_y[:-1])
    column = np.asarray(x).ndim == 2 and np.asarray(x).shape[1] == 1
    return (rx[:, None], ry[:, None]) if column else (rx, ry)


def poly2cw(x, y):
    """Reorder each polygon part to clockwise vertex order (planar x east, y north).

    Example: x, y = poly2cw([0, 1, 1, 0], [0, 0, 1, 1])
    """
    return _reorient(x, y, True)


def poly2ccw(x, y):
    """Reorder each polygon part to counterclockwise vertex order (planar x east, y north).

    Example: x, y = poly2ccw([0, 0, 1, 1], [0, 1, 1, 0])
    """
    return _reorient(x, y, False)


def polyxpoly(x1, y1, x2, y2, *, nargout=1):
    """Find intersections between two planar polylines.

    Returns [xi, yi, ii] where ii holds the one-based segment indices (line 1, line 2).
    Parallel and collinear segments are ignored; NaN breaks a line into parts.

    Example: xi, yi, ii = polyxpoly([0, 2], [0, 2], [0, 2], [2, 0], nargout=3)
    """
    ax, ay = _real(x1, "x1").ravel(), _real(y1, "y1").ravel()
    bx, by = _real(x2, "x2").ravel(), _real(y2, "y2").ravel()
    if ax.size != ay.size or bx.size != by.size:
        raise ValueError("Coordinate vectors must have matching lengths")

    def segments(px, py):
        ok = ~(np.isnan(px[:-1]) | np.isnan(py[:-1]) | np.isnan(px[1:]) | np.isnan(py[1:]))
        index = np.flatnonzero(ok)
        return index, px[index], py[index], px[index + 1], py[index + 1]

    ia, a0x, a0y, a1x, a1y = segments(ax, ay)
    ib, b0x, b0y, b1x, b1y = segments(bx, by)
    rx, ry, idx = [], [], []
    for i in range(len(ia)):
        r = np.array([a1x[i] - a0x[i], a1y[i] - a0y[i]])
        sx, sy = b1x - b0x, b1y - b0y
        denom = r[0] * sy - r[1] * sx
        qpx, qpy = b0x - a0x[i], b0y - a0y[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (qpx * sy - qpy * sx) / denom
            u = (qpx * r[1] - qpy * r[0]) / denom
        hit = (denom != 0) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        for j in np.flatnonzero(hit):
            rx.append(a0x[i] + t[j] * r[0])
            ry.append(a0y[i] + t[j] * r[1])
            idx.append((ia[i] + 1, ib[j] + 1))
    xi, yi = np.array(rx, dtype=float)[:, None], np.array(ry, dtype=float)[:, None]
    return _outputs(nargout, xi, yi, np.array(idx, dtype=float).reshape(-1, 2))


def changem(Z, newcode, oldcode):
    """Replace the values listed in oldcode by the corresponding values in newcode.

    Values not listed are unchanged. newcode may be a scalar applied to every old value.

    Example: changem([1, 2, 3, 2], [20, 30], [2, 3])
    """
    data = _real(Z, "Z")
    old = _real(oldcode, "oldcode").ravel()
    new = _real(newcode, "newcode").ravel()
    if new.size == 1:
        new = np.full(old.size, new.item())
    if new.size != old.size:
        raise ValueError("newcode and oldcode must have the same number of elements")
    out = data.copy()
    for o, n in zip(old, new):
        out[data == o] = n
    return _shaped(out)


def interpm(lat, lon, maxdiff, method="gc", units="degrees"):
    """Densify a lat/lon polyline so successive points are at most maxdiff apart.

    method is "gc" (great circle, maxdiff is angular distance) or "lin" (linear in lat and lon,
    maxdiff is the larger coordinate step). NaN separators are kept. Returns [lat, lon] columns.

    Example: lat, lon = interpm([0, 0], [0, 10], 2.5)
    """
    s = _angle_scale(units)
    la, lo = _real(lat, "lat").ravel(), _real(lon, "lon").ravel()
    if la.size != lo.size:
        raise ValueError("lat and lon must have the same number of elements")
    step = float(np.asarray(maxdiff).item())
    if step <= 0 or str(method).lower() not in ("gc", "lin"):
        raise ValueError("maxdiff must be positive and method 'gc' or 'lin'")
    gc = str(method).lower() == "gc"
    out_lat, out_lon = [], []
    for i in range(la.size):
        out_lat.append(la[i])
        out_lon.append(lo[i])
        if i + 1 == la.size or np.isnan([la[i], lo[i], la[i + 1], lo[i + 1]]).any():
            continue
        a, b = _unit_vector(la[i] * s, lo[i] * s), _unit_vector(la[i + 1] * s, lo[i + 1] * s)
        omega = np.arccos(np.clip(a @ b, -1, 1)) / s
        span = omega if gc else max(abs(la[i + 1] - la[i]), abs(lo[i + 1] - lo[i]))
        count = int(np.ceil(span / step - 1e-12)) - 1
        if count < 1:
            continue
        t = np.arange(1, count + 1) / (count + 1)
        if gc:
            w = omega * s
            if w < 1e-12:
                continue
            pts = (np.sin((1 - t) * w)[:, None] * a + np.sin(t * w)[:, None] * b) / np.sin(w)
            mid_lat = np.arcsin(np.clip(pts[:, 2], -1, 1)) / s
            ref = lo[i]
            mid_lon = np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0])) if s != 1 else np.arctan2(pts[:, 1], pts[:, 0])
            full = 360.0 if s != 1 else 2 * np.pi
            mid_lon = ref + np.mod(mid_lon - ref + full / 2, full) - full / 2
        else:
            mid_lat = la[i] + t * (la[i + 1] - la[i])
            mid_lon = lo[i] + t * (lo[i + 1] - lo[i])
        out_lat.extend(mid_lat)
        out_lon.extend(mid_lon)
    return np.array(out_lat)[:, None], np.array(out_lon)[:, None]


# ---- UTM zones ---------------------------------------------------------------------------

_BANDS = "CDEFGHJKLMNPQRSTUVWX"


def _zone_one(lat, lon):
    if not -80 <= lat <= 84:
        raise ValueError("Latitude must lie in [-80, 84] degrees for UTM zones")
    lon = ((lon + 180) % 360) - 180
    zone = int((lon + 180) // 6) + 1
    band = _BANDS[min(int((lat + 80) // 8), 19)]
    if band == "V" and 3 <= lon < 12:
        zone = 32
    if band == "X":
        for low, high, number in ((0, 9, 31), (9, 21, 33), (21, 33, 35), (33, 42, 37)):
            if low <= lon < high:
                zone = number
    return f"{zone}{band}"


def utmzone(lat, lon=None):
    """Return UTM zone designators such as "31N" for coordinates, or zone limits for a designator.

    utmzone(lat, lon) returns zone-number plus latitude-band strings (Norway and Svalbard exceptions
    applied). utmzone("31N") returns [latlim, lonlim] of that grid zone.

    Example: utmzone(40.7, -74.0)
    """
    if lon is None:
        if not isinstance(lat, str) or len(lat) < 2:
            raise ValueError("Supply latitude and longitude, or a zone string such as '31N'")
        text = lat.strip().upper()
        number, band = int(text[:-1]), text[-1]
        if not 1 <= number <= 60 or band not in _BANDS:
            raise ValueError("Invalid UTM zone designator")
        south = _BANDS.index(band) * 8 - 80
        north = 84 if band == "X" else south + 8
        west = -180 + 6 * (number - 1)
        return np.array([south, north], dtype=float), np.array([west, west + 6], dtype=float)
    la, lo = np.broadcast_arrays(_real(lat, "lat"), _real(lon, "lon"))
    if la.ndim == 0:
        return _zone_one(float(la), float(lo))
    out = np.empty(la.shape, dtype=object)
    for index in np.ndindex(la.shape):
        out[index] = _zone_one(float(la[index]), float(lo[index]))
    return out.astype(str)


# ---- units and angles --------------------------------------------------------------------

_LENGTH = {
    "meter": (1.0, ("m", "meter", "meters", "metre", "metres")),
    "kilometer": (1000.0, ("km", "kilometer", "kilometers", "kilometre", "kilometres")),
    "centimeter": (0.01, ("cm", "centimeter", "centimeters")),
    "millimeter": (0.001, ("mm", "millimeter", "millimeters")),
    "nautical mile": (1852.0, ("nm", "nautical mile", "nautical miles", "naut mi")),
    "statute mile": (1609.344, ("sm", "statute mile", "statute miles", "mile", "miles", "mi")),
    "foot": (0.3048, ("ft", "foot", "feet")),
    "survey foot": (1200 / 3937, ("sf", "survey foot", "survey feet", "us survey foot", "us survey feet")),
    "inch": (0.0254, ("in", "inch", "inches")),
    "yard": (0.9144, ("yd", "yard", "yards")),
}
_ANGLE = {"radian": (1.0, ("rad", "radian", "radians")), "degree": (np.pi / 180, ("deg", "degree", "degrees"))}


def _lookup(unit, table):
    key = " ".join(str(unit).lower().split())
    for name, (factor, aliases) in table.items():
        if key == name or key in aliases:
            return name, factor
    return None


def validateLengthUnit(unit):
    """Return the canonical length-unit name for an alias such as "km" or "feet".

    Example: validateLengthUnit("km")
    """
    found = _lookup(unit, _LENGTH)
    if found is None:
        raise ValueError("Unsupported length unit")
    return found[0]


def unitsratio(to, from_):
    """Return the number of `to` units per one `from` unit (lengths, or degrees/radians).

    Example: unitsratio("feet", "meter")
    """
    for table in (_LENGTH, _ANGLE):
        a, b = _lookup(to, table), _lookup(from_, table)
        if a and b:
            return b[1] / a[1]
    raise ValueError("Units must both be supported lengths or both be angle units")


def _to_degrees(units, angles, name):
    found = _lookup(units, _ANGLE)
    if found is None:
        raise ValueError("Units must be 'degrees' or 'radians'")
    return _shaped(_real(angles, name) * found[1] * 180 / np.pi)


def _from_degrees(units, angles, name):
    found = _lookup(units, _ANGLE)
    if found is None:
        raise ValueError("Units must be 'degrees' or 'radians'")
    return _shaped(_real(angles, name) * (np.pi / 180) / found[1])


def toDegrees(angleUnit, angles):
    """Convert angles from degrees or radians to degrees.

    Example: toDegrees("radians", 3.141592653589793)
    """
    return _to_degrees(angleUnit, angles, "angles")


def toRadians(angleUnit, angles):
    """Convert angles from degrees or radians to radians.

    Example: toRadians("degrees", 180)
    """
    return _shaped(_to_degrees(angleUnit, angles, "angles") * np.pi / 180)


def fromDegrees(angleUnit, angles):
    """Convert angles in degrees to degrees or radians.

    Example: fromDegrees("radians", 180)
    """
    return _from_degrees(angleUnit, angles, "angles")


def fromRadians(angleUnit, angles):
    """Convert angles in radians to degrees or radians.

    Example: fromRadians("degrees", 3.141592653589793)
    """
    return _from_degrees(angleUnit, _real(angles, "angles") * 180 / np.pi, "angles")


# ---- NaN-separated vertex lists ----------------------------------------------------------

def _join(parts):
    xs, ys = [], []
    for px, py in parts:
        xs += [px, [np.nan]]
        ys += [py, [np.nan]]
    if not xs:
        return np.array([]), np.array([])
    return np.concatenate(xs[:-1]), np.concatenate(ys[:-1])


def removeExtraNanSeparators(x, y):
    """Remove leading, trailing and repeated NaN separators from paired vertex lists.

    Example: x, y = removeExtraNanSeparators([float("nan"), 1, 2, float("nan"), float("nan"), 3], [float("nan"), 1, 2, float("nan"), float("nan"), 3])
    """
    xv, yv = _real(x, "x").ravel(), _real(y, "y").ravel()
    if xv.size != yv.size or np.any(np.isnan(xv) != np.isnan(yv)):
        raise ValueError("x and y must have the same length and NaN locations")
    return _join(_parts(xv, yv))


def polysplit(x, y):
    """Split NaN-separated vertex lists into lists of parts.

    Example: xs, ys = polysplit([1, 2, float("nan"), 3, 4], [1, 2, float("nan"), 3, 4])
    """
    parts = _parts(x, y)
    return [p[0] for p in parts], [p[1] for p in parts]


def polyjoin(xcells, ycells):
    """Join lists of parts into NaN-separated vertex lists.

    Example: x, y = polyjoin([[1, 2], [3, 4]], [[1, 2], [3, 4]])
    """
    if len(xcells) != len(ycells):
        raise ValueError("xcells and ycells must contain the same number of parts")
    parts = [(_real(a, "x").ravel(), _real(b, "y").ravel()) for a, b in zip(xcells, ycells)]
    if any(p[0].size != p[1].size for p in parts):
        raise ValueError("Matching parts must have the same length")
    x, y = _join(parts)
    return x[:, None], y[:, None]


def closePolygonParts(x, y):
    """Close every polygon part by repeating its first vertex where needed.

    Example: x, y = closePolygonParts([0, 1, 1], [0, 0, 1])
    """
    parts = []
    for px, py in _parts(x, y):
        if px[0] != px[-1] or py[0] != py[-1]:
            px, py = np.r_[px, px[0]], np.r_[py, py[0]]
        parts.append((px, py))
    if not parts:
        raise ValueError("Supply at least one part")
    return _join(parts)


def isShapeMultipart(x, y):
    """Test whether NaN-separated vertex lists contain more than one part.

    Example: isShapeMultipart([1, 2, float("nan"), 3], [1, 2, float("nan"), 3])
    """
    return len(_parts(x, y)) > 1
