"""Spherical-geometry commands: curve intersections, tracks, spheroid descriptions, line utilities (M34)."""

import numpy as np
from scipy import special

from .finance_map_m28 import _ellipsoid
from .geo_common_m34 import (angle_factor, flat_floats, great_circle_points, normalize, positive_count, real,
                             real_nan_array, scalar, shaped, sphere_only, tangent_vector, unit_vector,
                             vector_to_latlon, wrap_pi)


def _wrap_out(lat, lon, k):
    return lat / k, wrap_pi(lon) / k


def _great_circle_normal(lat, lon, az):
    return np.cross(unit_vector(lat, lon), tangent_vector(lat, lon, az))


def _nearest_first(reference, a, b):
    swap = np.sum(reference * b, axis=-1) > np.sum(reference * a, axis=-1)
    first = np.where(swap[..., None], b, a)
    second = np.where(swap[..., None], a, b)
    return first, second


def _pairs_out(first, second, k):
    lat1, lon1 = vector_to_latlon(first)
    lat2, lon2 = vector_to_latlon(second)
    return (shaped(lat1 / k), shaped(wrap_pi(lon1) / k), shaped(lat2 / k), shaped(wrap_pi(lon2) / k))


def _broadcast_deg(names_values, k):
    arrays = [real(v, n) for n, v in names_values]
    return [a * k for a in np.broadcast_arrays(*arrays)]


def gcxgc(lat1, lon1, az1, lat2, lon2, az2, units="degrees"):
    """Intersections of two great circles, each given by a point and a heading.

    Returns (lat_a, lon_a, lat_b, lon_b); the two points are antipodal and the first one is the one closer
    to the first reference point. Coincident circles give NaN.

    Example: gcxgc(0, 0, 45, 0, 90, 135)
    """
    k = angle_factor(units)
    la1, lo1, a1, la2, lo2, a2 = _broadcast_deg(
        [("lat1", lat1), ("lon1", lon1), ("az1", az1), ("lat2", lat2), ("lon2", lon2), ("az2", az2)], k)
    cross = np.cross(_great_circle_normal(la1, lo1, a1), _great_circle_normal(la2, lo2, a2))
    norm = np.linalg.norm(cross, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        direction = np.where(norm > 1e-12, cross / norm, np.nan)
    first, second = _nearest_first(unit_vector(la1, lo1), direction, -direction)
    return _pairs_out(first, second, k)


def gcxsc(lat1, lon1, az1, lat2, lon2, rad2, units="degrees"):
    """Intersections of a great circle (point and heading) with a small circle (center and angular radius).

    Returns (lat_a, lon_a, lat_b, lon_b), the first being the point closer to the great-circle reference
    point; NaN where the circles miss each other or the small circle is centered on the great-circle pole.

    Example: gcxsc(0, 0, 90, 0, 20, 10)
    """
    k = angle_factor(units)
    la1, lo1, a1, la2, lo2, r2 = _broadcast_deg(
        [("lat1", lat1), ("lon1", lon1), ("az1", az1), ("lat2", lat2), ("lon2", lon2), ("rad2", rad2)], k)
    if np.any(r2 < 0) or np.any(r2 > np.pi):
        raise ValueError("rad2 must be between 0 and 180 degrees")
    n = normalize(_great_circle_normal(la1, lo1, a1))
    c = unit_vector(la2, lo2)
    along = np.sum(c * n, axis=-1, keepdims=True)
    in_plane = c - along * n
    s = np.linalg.norm(in_plane, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_phi = np.cos(r2)[..., None] / s
        valid = (s > 1e-12) & (np.abs(cos_phi) <= 1 + 1e-12)
        c_hat = in_plane / s
        cos_phi = np.clip(cos_phi, -1, 1)
        sin_phi = np.sqrt(1 - cos_phi ** 2)
        side = np.cross(n, c_hat)
        pa = np.where(valid, cos_phi * c_hat + sin_phi * side, np.nan)
        pb = np.where(valid, cos_phi * c_hat - sin_phi * side, np.nan)
    first, second = _nearest_first(unit_vector(la1, lo1), pa, pb)
    return _pairs_out(first, second, k)


def scxsc(lat1, lon1, rad1, lat2, lon2, rad2, units="degrees"):
    """Intersections of two small circles, each given by a center and an angular radius.

    Returns (lat_a, lon_a, lat_b, lon_b); the first point lies on the side of the direction c1 x c2 (c1 and
    c2 are the center vectors). NaN where the circles do not intersect.

    Example: scxsc(0, 0, 10, 0, 12, 10)
    """
    k = angle_factor(units)
    la1, lo1, r1, la2, lo2, r2 = _broadcast_deg(
        [("lat1", lat1), ("lon1", lon1), ("rad1", rad1), ("lat2", lat2), ("lon2", lon2), ("rad2", rad2)], k)
    if np.any(r1 < 0) or np.any(r1 > np.pi) or np.any(r2 < 0) or np.any(r2 > np.pi):
        raise ValueError("Radii must be between 0 and 180 degrees")
    c1, c2 = unit_vector(la1, lo1), unit_vector(la2, lo2)
    d = np.sum(c1 * c2, axis=-1)
    w = np.cross(c1, c2)
    cr1, cr2 = np.cos(r1), np.cos(r2)
    with np.errstate(invalid="ignore", divide="ignore"):
        denominator = 1 - d ** 2
        a = (cr1 - d * cr2) / denominator
        b = (cr2 - d * cr1) / denominator
        t2 = (1 - a * cr1 - b * cr2) / denominator
        valid = (denominator > 1e-14) & (t2 >= -1e-12)
        t = np.sqrt(np.clip(t2, 0, None))
        base = a[..., None] * c1 + b[..., None] * c2
        pa = np.where(valid[..., None], base + t[..., None] * w, np.nan)
        pb = np.where(valid[..., None], base - t[..., None] * w, np.nan)
    return _pairs_out(pa, pb, k)


def _isometric(lat):
    if np.any(np.abs(lat) >= np.pi / 2 - 1e-12):
        raise ValueError("Rhumb lines cannot start or end at a pole")
    return np.arcsinh(np.tan(lat))


def rhxrh(lat1, lon1, az1, lat2, lon2, az2, units="degrees"):
    """Intersection of two rhumb lines, each given by a point and a constant heading.

    Works in Mercator coordinates. Because rhumb lines wind around the globe, several intersections can
    exist; the one nearest to the first point is returned. Parallel lines give NaN. Returns (lat, lon).

    Example: rhxrh(0, 0, 45, 0, 30, 135)
    """
    k = angle_factor(units)
    la1, lo1, a1, la2, lo2, a2 = _broadcast_deg(
        [("lat1", lat1), ("lon1", lon1), ("az1", az1), ("lat2", lat2), ("lon2", lon2), ("az2", az2)], k)
    y1, y2 = _isometric(la1), _isometric(la2)
    n1x, n1y, n2x, n2y = np.cos(a1), -np.sin(a1), np.cos(a2), -np.sin(a2)
    c1 = n1x * lo1 + n1y * y1
    c2 = n2x * lo2 + n2y * y2
    det = n1x * n2y - n1y * n2x
    with np.errstate(invalid="ignore", divide="ignore"):
        x0 = (n2y * c1 - n1y * c2) / det
        y0 = (-n2x * c1 + n1x * c2) / det
        dx = (-n1y * n2x * 2 * np.pi) / det
        dy = (n1x * n2x * 2 * np.pi) / det
        norm2 = dx ** 2 + dy ** 2
        step = np.where(norm2 > 1e-24, -np.round(((x0 - lo1) * dx + (y0 - y1) * dy) / norm2), 0.0)
        x = x0 + step * dx
        y = y0 + step * dy
        bad = np.abs(det) < 1e-12
        lat = np.where(bad, np.nan, np.arctan(np.sinh(y)))
        lon = np.where(bad, np.nan, x)
    return shaped(lat / k), shaped(wrap_pi(lon) / k)


def gc2sc(lat, lon, az, units="degrees"):
    """Describe the great circle through a point with a heading as a small circle of radius 90 degrees.

    Returns (center_lat, center_lon, radius); the center is the pole on the left of the direction of travel.

    Example: gc2sc(0, 0, 90)
    """
    k = angle_factor(units)
    la, lo, a = _broadcast_deg([("lat", lat), ("lon", lon), ("az", az)], k)
    cl, co = great_circle_points(la, lo, a - np.pi / 2, np.pi / 2)
    return shaped(cl / k), shaped(wrap_pi(co) / k), shaped(np.full(cl.shape, np.pi / 2 / k))


def ellipse1(lat, lon, elipse, offset=0, az=0, ellipsoid=None, units="degrees", npts=100):
    """Points of an ellipse drawn on the sphere around a center point.

    elipse is [semimajor, eccentricity] with the semimajor axis as an angular arc length in the chosen
    units; az is the heading of the major axis, offset shifts the ellipse center along it (0 puts the center
    on the given point). Distances from the center are exact (azimuthal equidistant construction).
    Returns column vectors (lat, lon) with npts points, the last repeating the first. Unit sphere only.

    Example: lat, lon = ellipse1(10, 20, [5, 0.6], 0, 30, None, "degrees", 9)
    """
    sphere_only(ellipsoid)
    k = angle_factor(units)
    phi0, lam0 = scalar(lat, "lat") * k, scalar(lon, "lon") * k
    pair = flat_floats(elipse, "elipse", 2)
    if pair[0] <= 0 or not 0 <= pair[1] < 1:
        raise ValueError("elipse must be [semimajor > 0, eccentricity in [0, 1)]")
    major = pair[0] * k
    minor = major * np.sqrt(1 - pair[1] ** 2)
    shift = scalar(offset, "offset") * k
    heading = scalar(az, "az") * k
    if abs(phi0) > np.pi / 2 + 1e-12:
        raise ValueError("lat must lie within +-90 degrees")
    if major + abs(shift) >= np.pi:
        raise ValueError("The ellipse must fit within a half sphere")
    t = np.linspace(0, 2 * np.pi, positive_count(npts))
    forward = shift + major * np.cos(t)
    side = minor * np.sin(t)
    plat, plon = great_circle_points(phi0, lam0, heading + np.arctan2(side, forward), np.hypot(forward, side))
    return (plat / k)[:, None], (wrap_pi(plon) / k)[:, None]


def _rhumb_direct(lat1, lon1, az, dist):
    dlat = dist * np.cos(az)
    lat2 = lat1 + dlat
    if np.any(np.abs(lat2) >= np.pi / 2 - 1e-9):
        raise ValueError("The rhumb track reaches a pole")
    dpsi = _isometric(lat2) - _isometric(lat1)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(np.abs(dpsi) > 1e-12, dlat / dpsi, np.cos(lat1))
    return lat2, lon1 + dist * np.sin(az) / q


def _tracktype(value):
    if not isinstance(value, str) or value.lower() not in ("gc", "rh"):
        raise ValueError("tracktype must be 'gc' or 'rh'")
    return value.lower()


def track1(*args, tracktype="gc"):
    """Track from a point along a heading: track1([tracktype,] lat, lon, az, arclen, ellipsoid, units, npts).

    A great-circle ('gc', default) track without arclen is the complete circle; a rhumb ('rh') track needs
    arclen (angular length along the rhumb). Optional trailing arguments are ellipsoid (leave None), units
    ('degrees' or 'radians') and npts (default 100). Returns column vectors (lat, lon).

    Example: lat, lon = track1(0, 0, 90, 30, None, "degrees", 4)
    """
    args = list(args)
    if args and isinstance(args[0], str):
        tracktype = args.pop(0)
    if not 3 <= len(args) <= 7:
        raise TypeError("track1 takes lat, lon, az and optionally arclen, ellipsoid, units, npts")
    if len(args) == 3:
        args.append(None)
    lat, lon, az, arclen = args[:4]
    ellipsoid = args[4] if len(args) > 4 else None
    units = args[5] if len(args) > 5 else "degrees"
    npts = args[6] if len(args) > 6 else 100
    sphere_only(ellipsoid)
    kind = _tracktype(tracktype)
    k = angle_factor(units)
    phi, lam, heading = scalar(lat, "lat") * k, scalar(lon, "lon") * k, scalar(az, "az") * k
    if abs(phi) > np.pi / 2 + 1e-12:
        raise ValueError("lat must lie within +-90 degrees")
    if arclen is None:
        if kind == "rh":
            raise ValueError("A rhumb track needs arclen")
        total = 2 * np.pi
    else:
        total = scalar(arclen, "arclen") * k
        if total < 0:
            raise ValueError("arclen must be nonnegative")
    arcs = np.linspace(0, total, positive_count(npts))
    if kind == "gc":
        plat, plon = great_circle_points(phi, lam, heading, arcs)
    else:
        plat, plon = _rhumb_direct(phi, lam, heading, arcs)
    return (plat / k)[:, None], (wrap_pi(plon) / k)[:, None]


def _slerp_track(p, q, n):
    omega = np.arccos(np.clip(np.dot(p, q), -1, 1))
    t = np.linspace(0, 1, n)
    if omega < 1e-12:
        return np.tile(p, (n, 1))
    if np.pi - omega < 1e-9:
        raise ValueError("Antipodal waypoints define no unique great circle")
    return (np.sin((1 - t) * omega)[:, None] * p + np.sin(t * omega)[:, None] * q) / np.sin(omega)


def track(waypts, tracktype="gc", ellipsoid=None, units="degrees", npts=30):
    """Great-circle or rhumb track through consecutive waypoints given as rows [lat, lon].

    Every leg gets npts points (shared corner points are not repeated); longitudes are continuous across the
    date line. Unit sphere only. Returns column vectors (lat, lon).

    Example: lat, lon = track([[0, 0], [0, 90], [45, 90]], "gc", None, "degrees", 3)
    """
    sphere_only(ellipsoid)
    kind = _tracktype(tracktype)
    k = angle_factor(units)
    pts = real(waypts, "waypts")
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise ValueError("waypts must have at least two rows of [lat, lon]")
    pts = pts * k
    if np.any(np.abs(pts[:, 0]) > np.pi / 2 + 1e-12):
        raise ValueError("Latitudes must lie within +-90 degrees")
    n = positive_count(npts)
    lats, lons = [], []
    for (p1, l1), (p2, l2) in zip(pts[:-1], pts[1:]):
        if kind == "gc":
            vec = _slerp_track(unit_vector(p1, l1), unit_vector(p2, l2), n)
            la, lo = vector_to_latlon(vec)
        else:
            y1, y2 = _isometric(p1), _isometric(p2)
            dl = wrap_pi(l2 - l1)
            t = np.linspace(0, 1, n)
            la = np.arctan(np.sinh(y1 + t * (y2 - y1)))
            lo = l1 + t * dl
        lats.append(la if not lats else la[1:])
        lons.append(lo if not lons else lo[1:])
    lat, lon = np.concatenate(lats), np.unwrap(np.concatenate(lons))
    return (lat / k)[:, None], (lon / k)[:, None]


# ---------------------------------------------------------------------------------------------
# spheroids and radii
# ---------------------------------------------------------------------------------------------

def _axes_from(ellipsoid, b, c, kind):
    if kind == "triaxial":
        axes = flat_floats(ellipsoid, "ellipsoid")
        if axes.size == 1 and b is not None and c is not None:
            axes = np.array([axes[0], scalar(b, "b"), scalar(c, "c")])
        if axes.size != 3 or np.any(axes <= 0):
            raise ValueError("A triaxial radius needs three positive semi-axes")
        return axes
    if isinstance(ellipsoid, dict):
        a, e = _ellipsoid(ellipsoid)
        return a, a * np.sqrt(1 - e * e), e
    flat = flat_floats(ellipsoid, "ellipsoid")
    if flat.size == 1 and b is not None:
        a, minor = float(flat[0]), scalar(b, "b")
        if a <= 0 or minor <= 0 or minor > a:
            raise ValueError("Axes must satisfy 0 < b <= a")
        return a, minor, np.sqrt(1 - (minor / a) ** 2)
    a, e = _ellipsoid(flat)
    return a, a * np.sqrt(1 - e * e), e


def rsphere(type, ellipsoid, b=None, c=None):
    """Radius of a sphere that represents an ellipsoid in a chosen sense.

    type is 'biaxial' (mean of the three semi-axes of a spheroid, (2a + b) / 3), 'triaxial' ((a + b + c) / 3),
    'authalic' (same surface area), 'rectifying' (same meridian length) or 'volume' (same volume). The
    ellipsoid is [semimajor, eccentricity], a spheroid dictionary, or a semimajor axis followed by b (and c).

    Example: rsphere("authalic", [6378137, 0.0818191908426])
    """
    if not isinstance(type, str):
        raise ValueError("type must be a string")
    kind = type.lower()
    if kind not in ("biaxial", "triaxial", "authalic", "rectifying", "volume"):
        raise ValueError("type must be biaxial, triaxial, authalic, rectifying or volume")
    if kind == "triaxial":
        return float(np.mean(_axes_from(ellipsoid, b, c, kind)))
    a, minor, e = _axes_from(ellipsoid, b, c, kind)
    if kind == "biaxial":
        return float((2 * a + minor) / 3)
    if kind == "volume":
        return float((a * a * minor) ** (1 / 3))
    if kind == "rectifying":
        return float(2 * a * special.ellipe(e * e) / np.pi)
    area = 4 * np.pi * a * a if e == 0 else 2 * np.pi * a * a * (1 + (1 - e * e) / e * np.arctanh(e))
    return float(np.sqrt(area / (4 * np.pi)))


def oblateSpheroid(SemimajorAxis=1.0, SemiminorAxis=None, InverseFlattening=None, Eccentricity=None):
    """Describe an oblate spheroid as a dictionary of its shape measures.

    Give SemimajorAxis plus at most one of SemiminorAxis, InverseFlattening or Eccentricity (none gives a
    sphere). The result lists the axes, flattening, third flattening, both eccentricities, mean radius
    ((2a + b) / 3), surface area and volume.

    Example: oblateSpheroid(SemimajorAxis=6378137, InverseFlattening=298.257223563)
    """
    a = scalar(SemimajorAxis, "SemimajorAxis")
    if a <= 0:
        raise ValueError("SemimajorAxis must be positive")
    given = [(n, v) for n, v in (("SemiminorAxis", SemiminorAxis), ("InverseFlattening", InverseFlattening),
                                 ("Eccentricity", Eccentricity)) if v is not None]
    if len(given) > 1:
        raise ValueError("Specify at most one of SemiminorAxis, InverseFlattening and Eccentricity")
    if not given:
        b = a
    else:
        name, raw = given[0]
        try:
            value = float(np.asarray(raw, dtype=float))
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a real scalar") from None
        if np.isnan(value):
            raise ValueError(f"{name} must be a real scalar")
        if name == "SemiminorAxis":
            if not 0 < value <= a:
                raise ValueError("SemiminorAxis must satisfy 0 < b <= a")
            b = value
        elif name == "InverseFlattening":
            if not value >= 1:
                raise ValueError("InverseFlattening must be at least 1 (use inf for a sphere)")
            b = a * (1 - 1 / value)
        else:
            if not 0 <= value < 1:
                raise ValueError("Eccentricity must lie in [0, 1)")
            b = a * np.sqrt(1 - value ** 2)
    e2 = 1 - (b / a) ** 2
    e = float(np.sqrt(e2))
    flattening = (a - b) / a
    area = 4 * np.pi * a * a if e == 0 else 2 * np.pi * a * a * (1 + (1 - e2) / e * np.arctanh(e))
    return {
        "SemimajorAxis": float(a), "SemiminorAxis": float(b),
        "InverseFlattening": float(1 / flattening) if flattening > 0 else float("inf"),
        "Flattening": float(flattening), "ThirdFlattening": float((a - b) / (a + b)),
        "Eccentricity": e, "SecondEccentricity": float(np.sqrt(a * a / (b * b) - 1)),
        "MeanRadius": float((2 * a + b) / 3), "SurfaceArea": float(area),
        "Volume": float(4 / 3 * np.pi * a * a * b),
    }


# ---------------------------------------------------------------------------------------------
# polylines and quadrangles
# ---------------------------------------------------------------------------------------------

def _split_parts(lat, lon):
    la, lo = real_nan_array(lat, "lat").ravel(), real_nan_array(lon, "lon").ravel()
    if la.size != lo.size:
        raise ValueError("lat and lon must have the same number of elements")
    parts, current = [], []
    for point in zip(la, lo):
        if np.isnan(point[0]) or np.isnan(point[1]):
            if current:
                parts.append(np.array(current))
            current = []
        else:
            current.append(point)
    if current:
        parts.append(np.array(current))
    return parts


def _simplify(points, tol):
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        seg = points[hi] - points[lo]
        rel = points[lo + 1:hi] - points[lo]
        length = np.hypot(*seg)
        if length == 0:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        else:
            dist = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / length
        far = int(np.argmax(dist))
        if dist[far] > tol:
            index = lo + 1 + far
            keep[index] = True
            stack += [(lo, index), (index, hi)]
    return points[keep]


def reducem(lat, lon, tol):
    """Simplify a polyline with the Douglas-Peucker rule, treating (lon, lat) as plane coordinates.

    A vertex is dropped when it lies within tol (same units as the coordinates) of the simplified line.
    NaN separates parts and is preserved. Returns the reduced (lat, lon) as vectors.

    Example: lat, lon = reducem([0, 0.01, 0, 0.01, 0], [0, 1, 2, 3, 4], 0.05)
    """
    tolerance = scalar(tol, "tol")
    if tolerance < 0:
        raise ValueError("tol must be nonnegative")
    out_lat, out_lon = [], []
    for part in _split_parts(lat, lon):
        reduced = _simplify(part, tolerance) if len(part) > 2 else part
        if out_lat:
            out_lat.append(np.nan)
            out_lon.append(np.nan)
        out_lat += list(reduced[:, 0])
        out_lon += list(reduced[:, 1])
    return np.array(out_lat), np.array(out_lon)


def _clip_segment(p, q, latlim, lonlim):
    t0, t1 = 0.0, 1.0
    d = q - p
    for index, (low, high) in enumerate((latlim, lonlim)):
        for numerator, denominator in ((low - p[index], d[index]), (p[index] - high, -d[index])):
            if denominator == 0:
                if numerator > 0:
                    return None
            else:
                ratio = numerator / denominator
                if denominator > 0:
                    t0 = max(t0, ratio)
                else:
                    t1 = min(t1, ratio)
                if t0 > t1:
                    return None
    return t0, t1


def maptriml(lat, lon, latlim, lonlim):
    """Clip polylines to a latitude/longitude box, cutting segments exactly at the border.

    latlim and lonlim are [min, max] in the same continuous coordinates as the data (no date-line
    wrapping). NaN separates parts and the pieces that were cut apart. Returns (lat, lon) vectors.

    Example: lat, lon = maptriml([0, 10], [0, 20], [-5, 5], [0, 10])
    """
    la = flat_floats(latlim, "latlim", 2)
    lo = flat_floats(lonlim, "lonlim", 2)
    if la[0] > la[1] or lo[0] > lo[1]:
        raise ValueError("Limits must be given as [min, max]")
    pieces = []
    for part in _split_parts(lat, lon):
        current = []
        if len(part) == 1:
            if la[0] <= part[0, 0] <= la[1] and lo[0] <= part[0, 1] <= lo[1]:
                pieces.append(part)
            continue
        for p, q in zip(part[:-1], part[1:]):
            clipped = _clip_segment(p, q, la, lo)
            if clipped is None:
                if current:
                    pieces.append(np.array(current))
                current = []
                continue
            t0, t1 = clipped
            start, end = p + t0 * (q - p), p + t1 * (q - p)
            if not current:
                current = [start]
            elif t0 > 0:
                pieces.append(np.array(current))
                current = [start]
            current.append(end)
            if t1 < 1:
                pieces.append(np.array(current))
                current = []
        if current:
            pieces.append(np.array(current))
    out_lat, out_lon = [], []
    for piece in pieces:
        if out_lat:
            out_lat.append(np.nan)
            out_lon.append(np.nan)
        out_lat += list(piece[:, 0])
        out_lon += list(piece[:, 1])
    return np.array(out_lat), np.array(out_lon)


def outlinegeoquad(latlim, lonlim, dlat, dlon):
    """Boundary of a latitude/longitude quadrangle sampled at a fixed maximum spacing.

    Starts at the south-west corner and runs east, north, west and south back to the start. The points on
    each edge are equally spaced with a step of at most dlat or dlon (degrees). Longitudes run eastward
    from lonlim[0] to lonlim[1] (date-line crossing allowed) and are returned in [-180, 180).
    Returns column vectors (lat, lon).

    Example: lat, lon = outlinegeoquad([0, 10], [20, 30], 5, 5)
    """
    la = flat_floats(latlim, "latlim", 2)
    lo = flat_floats(lonlim, "lonlim", 2)
    step_lat, step_lon = scalar(dlat, "dlat"), scalar(dlon, "dlon")
    if la[0] >= la[1] or abs(la).max() > 90 or step_lat <= 0 or step_lon <= 0:
        raise ValueError("latlim must be an increasing pair within +-90 and the spacings must be positive")
    span = lo[1] - lo[0]
    span = span % 360.0 if span % 360.0 != 0 or span == 0 else 360.0
    east = lo[0] + span
    n_lon = int(np.ceil(span / step_lon - 1e-12)) + 1
    n_lat = int(np.ceil((la[1] - la[0]) / step_lat - 1e-12)) + 1
    lons = np.linspace(lo[0], east, n_lon)
    lats = np.linspace(la[0], la[1], n_lat)
    out_lat = np.concatenate([np.full(n_lon, la[0]), lats[1:], np.full(n_lon - 1, la[1]), lats[-2::-1]])
    out_lon = np.concatenate([lons, np.full(n_lat - 1, east), lons[-2::-1], np.full(n_lat - 1, lo[0])])
    out_lon = (out_lon + 180.0) % 360.0 - 180.0
    return out_lat[:, None], out_lon[:, None]


def _format_part(value, fmt, ndec):
    if fmt == "degrees":
        return f"{value:.{ndec}f}°"
    unit = 60 if fmt == "degrees2dm" else 3600
    scaled = round(value * unit * 10 ** ndec)
    deg, rest = divmod(scaled, unit * 10 ** ndec)
    if fmt == "degrees2dm":
        minutes = rest / 10 ** ndec
        return f"{int(deg)}°{minutes:0{3 + ndec if ndec else 2}.{ndec}f}'"
    minute, seconds = divmod(rest, 60 * 10 ** ndec)
    sec = seconds / 10 ** ndec
    return f"{int(deg)}°{int(minute):02d}'{sec:0{3 + ndec if ndec else 2}.{ndec}f}\""


def angl2str(angle, dirstr="none", units="degrees", ndec=0):
    """Format angles (given in degrees) as text, with optional hemisphere letters or an explicit sign.

    dirstr is 'none' (keep a minus sign), 'pm' (always show + or -), 'ns' or 'ew' (absolute value plus the
    hemisphere letter). units selects the layout: 'degrees' (12.5), 'degrees2dm' (12 30.0') or
    'degrees2dms'. ndec is the number of decimals of the last component. Returns a string or a list.

    Example: angl2str([-12.5, 40.25], "ns", "degrees2dm", 1)
    """
    if not isinstance(dirstr, str) or dirstr.lower() not in ("none", "pm", "ns", "ew"):
        raise ValueError("dirstr must be 'none', 'pm', 'ns' or 'ew'")
    if not isinstance(units, str) or units.lower() not in ("degrees", "degrees2dm", "degrees2dms"):
        raise ValueError("units must be 'degrees', 'degrees2dm' or 'degrees2dms'")
    digits = positive_count(ndec, "ndec", 0)
    mode, fmt = dirstr.lower(), units.lower()
    values = real(angle, "angle")

    def one(v):
        text = _format_part(abs(v), fmt, digits)
        if mode == "ns":
            return text + ("N" if v >= 0 else "S")
        if mode == "ew":
            return text + ("E" if v >= 0 else "W")
        if mode == "pm":
            return ("+" if v >= 0 else "-") + text
        return ("-" if v < 0 else "") + text

    if values.ndim == 0:
        return one(float(values))
    return [one(float(v)) for v in values.ravel()]


def numeric_sphere_m34():
    return (gcxgc, gcxsc, scxsc, rhxrh, gc2sc, ellipse1, track1, track, rsphere, oblateSpheroid, reducem,
            maptriml, outlinegeoquad, angl2str)
